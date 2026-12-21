"""Check course source references and run the Transformer tutorial on CPU."""

import argparse
import ast
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile


def check_sources(directory):
    """Check linked file.py::Class.method references without importing Eole."""
    for page in directory.glob("*.md"):
        for symbol, href in re.findall(r"\[`[^`]+\.py::([\w.]+)`\]\(([^)]+)\)", page.read_text()):
            path = directory / href
            node = ast.parse(path.read_text(), filename=str(path))
            for part in symbol.split("."):
                node = next((child for child in node.body if getattr(child, "name", None) == part), None)
                if node is None:
                    raise RuntimeError(f"{page.name}: cannot find {symbol} in {href}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--update-figures", action="store_true", help="Replace the course plots after a successful run")
    args = parser.parse_args()
    course = Path(__file__).parent / "courses" / "annotated_transformer.md"
    check_sources(course.parent)
    text = course.read_text()
    cells = re.findall(r"^```python\n(.*?)^```$", text, re.MULTILINE | re.DOTALL)
    figures = re.findall(r"!\[[^\]]*\]\((figures/[\w.-]+\.png)\)", text)
    if not cells or not figures:
        raise RuntimeError("Expected Python cells and figures in the Transformer course")
    with tempfile.TemporaryDirectory() as tmp:
        script = Path(tmp) / "course.py"
        script.write_text("\n".join(cells))
        subprocess.run(
            [sys.executable, str(script)],
            cwd=tmp,
            env={**os.environ, "MPLBACKEND": "Agg", "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2"},
            check=True,
        )
        for name in figures:
            if not (Path(tmp) / name).is_file():
                raise RuntimeError(f"Missing course figure: {name}")
        if args.update_figures:
            for name in figures:
                shutil.copyfile(Path(tmp) / name, course.parent / name)


if __name__ == "__main__":
    main()
