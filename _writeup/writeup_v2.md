# Optimizing a Transformer Block under Model Parallelism

This is an exercise to see how much we can speed up model parallel training by overlapping computation with communication and memory bound operations.

The code of the main kernels here can be found [here](https://github.com/clu0/parallel-gemm). The development and results here were obtained on a B300 on [runpod](https://www.runpod.io/).

Let's start with a very simple architecture: a Llama 3 70B transformer block. We will run it with Megatron style SP-TP, with TP world size `P`. Here are the forward ops:

<a id="block-diagram"></a>

![Llama 3 70B transformer block forward pass with Megatron style SP-TP, with the per-rank output shape of each op](figs/transformer_block_v1.svg)

The Llama 3 70B shapes are:

| symbol | meaning | value |
|---|---|---|
| `D` | residual dim | 8192 |
| `Q` | Q heads | 64 |
| `K` | KV heads | 8 |
| `H` | head dim | 128 |
| `F` | MLP hidden dim | 28672 |

Let's consider the setting where we train in bf16 with TP `P = 4`, local batch size 1, and seqlen `S = 8192`.

## Sequential implementation

We start with a naive baseline where we run all of the operations sequentially as separate kernels. In the diagram below, we show a trace of the forward pass with the Llama 3 70B shapes.

![Sequential Llama-3-70B block, TP4, S=8192: forward pass of one iteration, kernels on each of the 4 ranks](figs/llama70b_seq_T8192_fwd_large.svg)

On average, the times taken by operations in the forward pass look as follows on a B300 node:

| ops | kind | time (µs) | share | speed of light utilization |
|---|---|---|---|---|
| GEMMs | compute bound | 2159 | 61.3% | 72% (1623 TFLOP/s) |
| flash attention | compute bound | 189 | 5.4% | 65% (1454 TFLOP/s) |
| all-gather / reduce-scatter | comms | 996 | 28.3% | 45% (404 GB/s) |
| memory-bound ops (SwiGLU, RoPE, RMSNorm, residual add) | memory bound | 176 | 5.0% | 54% (4337 GB/s) |

We used the following kernels for the trace above: cuBLAS for GEMMs, FA4 for flash attention, the Quack kernels for RMSNorm and RoPE, and NCCL for the collectives.

The GEMMs and the flash attention kernel are already fairly well optimized. For this writeup, we focus on how to reduce the time of the collectives and the memory-bound operations by overlapping them with the compute bound ops.

## Overlapping collective communications

The collectives that we want to overlap are the reduce-scatters and all-gathers around the attention and MLP blocks. Looking at the [model structure](#block-diagram), the sequential dependency means that we can only overlap these comms with the adjacent matmuls. Specifically, we will overlap:

- attention all-gather with QKV projection,
- attention reduce-scatter with attention out projection,
- MLP all-gather with up and gate projection,
- MLP reduce-scatter with down projection.

The two reusable kernel patterns needed are the AG-GEMM and the GEMM-RS kernels. In this section, we will look at the design of these kernels in detail. A quick calculation below shows that with our model shapes, we should be able to fully overlap comms with compute.

<details>
<summary>Calculation</summary>

The all-gather and reduce-scatter sizes are the same both times, and the matmuls around attention are smaller than the matmuls around MLP, so we just need to show that the attention matmuls are enough to overlap with the all-gather / reduce-scatter.

- For O projection and reduce-scatter:
    - Compute for O projection is `2 * S * Q * H * D / P` FLOPs, which is about 2.75e11 FLOP (note `Q * H = D = 8192`).
        - On B300 the dense bf16 compute throughput is 2.25e15 FLOP/s, so this op takes about 122 µs.
    - Comms for reduce-scatter is `2 * S * D * (P - 1) / P` bytes sent by each GPU, where the leading 2 is bytes per bf16 element. This is about 101 MB.
        - The one-way NVLink bandwidth is 900 GB/s, so the op takes about 112 µs. This is shorter than the GEMM, so the reduce-scatter can theoretically be overlapped with the GEMM.
- For QKV projection, the all-gather one-way payload is the same as that of reduce-scatter, and the matmul FLOPs are strictly more, so it will also be compute bound.

</details>

### GEMM-RS

It turns out there is an excellent ParallelKittens [paper](https://arxiv.org/pdf/2511.13940) and [blog](https://hazyresearch.stanford.edu/blog/2025-11-17-pk) that discuss overlapping compute with NVLink comms, and they address both the GEMM-reduce-scatter and the all-gather-GEMM. Their paper introduces an extra layer of memory abstraction, which maps remote GPU memory and registers them for NVSwitch features; this part we don't use, because since the paper is published the same functions are achieved with [PyTorch symmetric memory](https://docs.pytorch.org/docs/2.15/symmetric_memory.html).

For the GEMM-RS kernel, we use the same design from ParallelKittens. The diagram below shows the kernel design with 2 ranks:

![GEMM-RS on two GPUs: each GPU runs a standard GEMM, then each tile's epilogue atomically adds it into the GPU that owns its rows](figs/gemm_rs_steps.svg)

The kernel for the most part looks like a standard GEMM kernel, except that in each tile's epilogue, we issue TMA instructions to atomically reduce local outputs to the correct remote locations.

There are two notable decisions on the design of this kernel. The first is the transfer mechanism. In this kernel, the transfer to a remote GPU is done via TMA. There are three main ways to transfer memory between GPUs via NVLink:

1. the copy engine
2. the TMA
3. register instructions

If we benchmark these three methods on B300s, we see the following:

![B300, one GPU pair: bandwidth by message size, host-initiated copy-engine copies vs device-initiated TMA](figs/xfer_msg_size.svg)

![B300, one GPU pair: bandwidth by number of SMs issuing the copies, TMA vs register ld/st, with the copy engine's peak](figs/xfer_sms.svg)

The strengths of the copy engine are: it doesn't use any SMs, and it can achieve the highest bandwidth; the weaknesses are: its peak bandwidth is only realized with large payload sizes, and it must be issued from the host side. In the GEMM-RS kernel, the data to be reduce-scattered is produced tile-by-tile, but since copy engine transfers have to be initiated from host, we cannot use the copy engine to overlap the comms in the epilogue. The tiles are also way too small to saturate the copy engine bandwidth.

Between using the TMA and using registers, the TMA's advantage is that it can achieve higher bandwidths using fewer SMs. The one advantage of using register instructions is that we can use the NVLink SHARP reduction, which does the reduction inside the switch directly. This feature is particularly useful for all-reduces. In a standard ring all-reduce, where the total payload size is `T` and there are `P` peers, every peer needs to send and receive `2 * T * (P - 1) / P`. However, with NVLink SHARP, each peer only sends and receives a payload of `T`, which is a factor of `2 * (P-1) / P` faster, because each peer can just send all its data of size `T` to the switch, the switch does the reduction, and sends back a payload of size `T`. The advantage of NVLink SHARP doesn't apply to reduce-scatter though, because we still have to send a payload of size `T * (P - 1) / P`, which is no better than if we just did a ring reduce-scatter (with NVLink we can do reduce-scatter with P2P comms, which sends and receives the same amount of data as ring reduce-scatter). Moreover, if we use NVLink SHARP reduction in the GEMM-RS epilogue, that would introduce extra synchronizations between epilogues on different GPUs, whereas we can avoid the syncs with TMA async atomic adds.

The second important design decision of this kernel is that the comms overlap happens entirely within a single SM. ParallelKittens refers to this as the intra-SM scheme, as opposed to the inter-SM scheme, where there are dedicated SMs for comms and compute. Intra-SM is good for GEMM-RS because the data being reduce-scattered is highly localized: the output of each matmul tile can be reduce-scattered without any dependency on other tiles. As we will see later in the all-gather-GEMM case, it is better to use an inter-SM scheme when multiple SMs depend on the same remote data.

Here are benchmarks for the GEMM-RS kernel, with `S = 8192`, and `TP = 4`, in units of TFLOP/s:

| operation | **ours (fused)** | cuBLAS + NCCL | cuBLAS GEMM alone |
|---|---|---|---|
| O proj + RS | **1216** | 770 | 1374 |
| down proj + RS | **1313** | 1140 | 1361 |

Our kernel has near identical performance to ThunderKittens' GEMM-RS, which is expected since they have the same design.


### AG-GEMM

For the all-gather-GEMM, each rank starts with one shard of one of the input matrices, and needs to gather all shards to complete the matmul. At the start of the kernel, each rank can always start with matmul compute on the local input shard. The compute on the other shards will have to be overlapped with the all-gathers.

#### Multicast all-gather

The all-gather-GEMM kernel from ParallelKittens uses the inter-SM overlapping design, where a small number of SMs are dedicated to running all-gather, and the other SMs run the regular GEMM kernel. The reason is that a single piece of all-gathered data has to be shared by multiple SMs. Moreover, a crucial property of remote GPU data access is that the data goes from remote HBM through the remote L2 cache, the crossbar, NVLink and NVSwitch, to our crossbar, and then it is directly written to the destination via RDMA, without going through local L2 cache. This is shown by the following diagram.

![The NVLink data path, shown in red](figs/nvlink_data_path.png)

*The NVLink data path (shown in red, [source](https://hazyresearch.stanford.edu/blog/2025-09-22-pgl)).*

This means that if we try to do the all-gather with the intra-SM design, each SM will have to all-gather its input row, and the different loads will not hit local L2 cache and will have to go through NVLink, which will be very slow. The better approach is to have a dedicated set of SMs run all-gather and stage the gathered outputs into local HBM. Then each SM that uses the same data will load from local HBM, and those loads will hit local L2 cache.

In the ParallelKittens design, the all-gather is done in separate comms SMs via the TMA, and they also utilize NVSwitch's multicast feature. In the usual ring all-gather design, every peer has to send a payload of `T * (P - 1) / P` and receive a payload of the same size. With multicast, each peer only has to send a payload of `T / P`, its local shard, and the NVSwitch will broadcast that shard to all of its peers. Since this reduces the amount of data that each GPU needs to send, we also need fewer SMs to issue the TMA multicast instructions to achieve full bandwidth. A diagram of how this works is shown below.

![Multicast all-gather: each GPU's comms SM multicasts its slice through the NVSwitch to every GPU](figs/ag_gemm_multicast.svg)

Here the comms SMs iteratively all-gather chunks of their local inputs, as shown by the shaded blocks. These blocks get sent to the NVSwitch and are broadcast to the peers. The all-gather chunk size is set to 256 rows at once, which matches the size of one tile of a 2-SM GEMM exactly. Since we are using the TMA, we are able to get good utilization only with 8 comms SMs. The compute SMs will then iterate through the local input shard, then through the all-gathered input chunks.

Benchmarks for our multicast AG-GEMM kernels are shown below, with `S = 8192`, `TP = 4`, units in TFLOP/s:

| operation | **ours, multicast (comm SMs)** | cuBLAS + NCCL | ThunderKittens (comm SMs) | cuBLAS GEMM alone |
|---|---|---|---|---|
| AG + QKV proj | **1185** (8) | 760 | 1134 (16) | 1254 |
| AG + up & gate proj | **1362** (4) | 1226 | 1214 (8) | 1372 |

The number of comms SMs used in our kernel and ThunderKittens' kernel is swept.

Even though the overall design of our kernel is the same as that from ThunderKittens, we are able to get some noticeable improvements from a few implementation details. For AG + up and gate projection, the compute takes much longer than the comms, so the improvement comes mainly from improving the matmul for this shape, which comes down to these few points. They were found by Opus 5.5.

- The Blackwell GPU has two compute dies, each with its own L2 cache of size 63MiB. Our persistent kernel takes the L2 cache localization into account, and lets SMs in the two partitions work on two disjoint sets of rows of the output, which improves local L2 cache hit rate.
- The multicast all-gather completes row by row, so the ThunderKittens' AG-GEMM kernel walks through the output tiles in roughly row major order. The sharded weight matrix has shape `(N = 14336, K = 8192)`, which is `224MiB` in BF16, and larger than the L2 cache size of `126MiB`, but going through the output tiles in row major order makes the SM waves read in the entire weight matrix over and over, which thrashes L2 cache.

  Instead, for the AG + up and gate kernel, we note that the all-gather will actually finish during the compute on the local input shard, so instead for the compute on the remote shard, we can actually walk through the output tiles in column major order. The remote shards have shape `(M = 6144, K = 8192)`, which is `96MiB`, and much less than the size of the local weight. So this design greatly reduces L2 thrashing by streaming in the weights in column blocks.
- On the B300 node, the power is capped at 1100W. For the up and gate GEMM, which is quite large, we are noticeably getting power throttled. So for our 2-SM GEMM, instead of loading in tiles of size `256x256` and running one matmul instruction, we load in tiles of size `512x256` and let the pair of SMs run two matmul instructions. The downside of this change is that for the pair of SMs, we can only fit a grid of `512x256` FP32 values in TMEM where the tensor core writes to, so if we work on tiles of size `512x256`, we cannot double buffer TMEM, which means that the compute for the next tile cannot start until the epilogue of the previous tile reads the outputs out of TMEM. But the upside of this change is that we reduce the amount of data that we load into SMEM by 25% (reduces half of the weight loads). It turns out for this specific matmul shape, which is power limited, switching to tile size `512x256` was a win.

For AG + QKV projection, the latter two optimizations above no longer apply. In this case, the QKV weights can fit in L2, and also the all-gather for remote input shards doesn't finish before the local input shard compute finishes, so we have to walk the outputs in the same row major order as ThunderKittens. We also use the same `256x256` tiles with double TMEM buffering, which was better. The improvement over the ThunderKittens' kernel is smaller: it comes from still using the compute die aware SM scheduling, as well as some improvements on the collectives. Most notably, the comms SMs in Thunderkittens uses three worker warps, each with a single 64 KiB SMEM buffer, where local data is loaded via TMA to, then the data here is stored with TMA multicast to remote. Instead, our kernel launches four worker warps, which each has three separate 16 KiB buffers. This uses the same amount of SMEM as Thunderkittens, but which enable us to overlap the local TMA loads from HBM to SMEM, and the remote TMA multicast stores from local SMEM to remote HBM. As a result, we are also able to saturate comms bandwidth with fewer SMs, which also gives more SMs for compute.

Note that the compute-die-aware SM scheduling that improves L2 cache locality can only be done with a persistent kernel, and is essentially impossible with Cluster Launch Control (CLC). But CLC is very useful, especially when there might be other streams of comms happening at the same time that require SMs, such as FSDP comms. Perhaps the solution is to have a megakernel that also takes care of the other comms, this requires some further investigation.

#### P2P all-gather

For AG-GEMM, the data being all-gathered exists before the kernel's compute, so we could run the all-gather in much larger chunk sizes. Using large payload sizes means we could use the copy engine instead, which has higher peak bandwidth than the TMA. Moreover, using the copy engine doesn't take up SMs, which frees up resources for the compute. That the copy engine needs to be managed from the host side is also fine, we can simply kick off the transfers in a separate stream before we launch the compute kernel. We could instead organize the compute as follows:

![Async TP: the copy engine pulls shards P2P while the GEMM computes on shards that have arrived](figs/async_tp.svg)

In this diagram, at step 1, we run compute on our local tiles, and at the same time, we pull data from our neighbors in cyclic order for the next chunk. In step 2, we compute on the next chunk and pull the chunk after that from our neighbors. Effectively, we can run an all-gather with P2P comms, and each all-gather chunk size is large enough that we should be able to saturate the copy engine bandwidth. We independently discovered this approach, though it is known in the literature as async TP. It is available in PyTorch [here](https://discuss.pytorch.org/t/distributed-w-torchtitan-introducing-async-tensor-parallelism-in-pytorch/209487), though the PyTorch version is not one fused kernel.

We tried out this design, and here are the benchmark numbers.

The AG-GEMM benchmarks with the copy engine kernel are shown below, again with `S = 8192`, `TP = 4`, and units in TFLOP/s:

| operation | **ours, copy engine** | ours, multicast (comm SMs) | ThunderKittens, multicast (comm SMs) | PyTorch async TP | cuBLAS + NCCL | cuBLAS GEMM alone |
|---|---|---|---|---|---|---|
| AG + QKV proj | **1210** | 1185 (8) | 1134 (16) | 1038 | 760 | 1254 |
| AG + up & gate proj | **1374** | 1362 (4) | 1214 (8) | 1233 | 1226 | 1372 |

As we see, we are able to get a small improvement over our earlier multicast AG-GEMM. The improvement mainly comes from freeing up compute SMs. We can check this by running an ablation where we run the copy engine kernel, but restrict the number of compute SMs to be the same as our multicast AG-GEMM kernel, and we see that the perf is then comparable:

| operation | **ours, copy engine** | ours, copy engine (compute SMs) | ours, multicast (compute SMs) |
|---|---|---|---|
| AG + QKV proj | **1226** | 1202 (140) | 1212 (140) |
| AG + up & gate proj | **1383** | 1369 (144) | 1368 (144) |

In practice though, the need to launch the copy engine transfer from host does restrict how we can combine this kernel with other operations, so there could be reasons to avoid using this.

## Full transformer block

![Llama-3-70B block, TP4, S=8192: one forward pass, sequential (cuBLAS + NCCL) vs fused AG-GEMM / GEMM-RS, kernels on each of the 4 ranks](figs/llama70b_block_seq_vs_fused_T8192_fwd.svg)

With the fused kernels, the forward pass is 1.19x faster than the sequential version (2947 µs vs 3520 µs).

Going back to the initial benchmark, one might think that fusing away the 996 µs of NVLink comms will result in the end to end time being closer to 2500 µs. But without the comms, the tensor cores are busy more of the time, and the new forward pass gets throttled more and runs at a lower clock speed than our naive baseline. We can see this by running an ablation where we rerun our naive implementation, but pretend we don't have to do any of the collectives, and the resulting time is quite close to our fused kernel.

| configuration | forward time | per-GPU average SM clock (min–max over 4 GPUs) |
|---|---|---|
| Sequential | 3520 µs | 1454–1477 MHz |
| **Fused** | **2947 µs** | **1312–1370 MHz** |
| Sequential with collectives removed | 2823 µs | 1261–1294 MHz |

The rough clock cycle measurements are taken by running `nvidia-smi` on a separate process while the benchmarks are running.

## Future directions

There are many other aspects that could be investigated that I may get to in the future, here are some of them:

- Backward pass.
- Reallocation of comms SMs, e.g. in the AG + up and gate kernel, where there is much less comms compared to compute.
- Understanding the specific implementation tradeoffs of different model shapes.
- Interactions with CLC and RDMA comms, specifically for FSDP.
- Overlapping memory bound ops in longer pipelines; interactions with quantization and precision.
- MoE.
- More investigations on power throttling.
