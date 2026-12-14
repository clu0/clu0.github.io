"""Build writeup_v2.html with Pandoc and embed all local figures."""

import base64
import mimetypes
import re
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE / "writeup_v2.md"
TEMPLATE = HERE / "page_template.html"
OUT = HERE.parent / "writeup_v2.html"


def render_markdown(path: Path) -> str:
    result = subprocess.run(
        ["pandoc", "--from=gfm", "--to=html", "--wrap=preserve", str(path)],
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout


def inline_local_images(html: str) -> str:
    """Embed local images (e.g. figs/*.svg) as data URIs so the page is a single self-contained file."""

    def repl(m: re.Match[str]) -> str:
        src = m.group(2)
        if src.startswith(("http:", "https:", "data:")):
            return m.group(0)
        path = SRC.parent / src
        mime = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        data = base64.b64encode(path.read_bytes()).decode("ascii")
        return f'{m.group(1)}data:{mime};base64,{data}{m.group(3)}'

    return re.sub(r'(<img\b[^>]*?\bsrc=")([^"]+)(")', repl, html)


def main() -> None:
    body = inline_local_images(render_markdown(SRC))
    page = TEMPLATE.read_text(encoding="utf-8")
    page = page.replace("__CONTENT__", body, 1)
    OUT.write_text(page, encoding="utf-8")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
