"""Build the single submitted notebook (docs/spec.md §12.3, §12.7).

Order: notebooks/00_intro, then src/answerkey/toolkit.py as section "1. Shared toolkit", then
notebooks/01_answer_key to 06_conclusion with their `toolkit-import` cells deleted.
Writes build/Team7_AnswerKey.ipynb; with --execute --html it also runs the notebook in a fresh
kernel (working folder build/) and writes build/Team7_AnswerKey.html.

Usage:
    uv run python scripts/assemble_notebook.py --no-execute                            # CI
    RUN_MODE=cache uv run python scripts/assemble_notebook.py --execute --html         # export
"""
import argparse
import os
import re
import sys
from pathlib import Path

import jupytext
import nbformat

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = ROOT / "notebooks"
TOOLKIT = ROOT / "src" / "answerkey" / "toolkit.py"
BUILD = ROOT / "build"
OUT = BUILD / "Team7_AnswerKey.ipynb"
SECTIONS = ["01_answer_key", "02_structure", "03_benchmark", "04_refute_sensitivity",
            "05_heterogeneity", "06_conclusion"]
TAG = "toolkit-import"
TITLE = "Team 7: Answer Key"
HEADING = re.compile(r"^(#{1,5}) ", re.MULTILINE)


def toolkit_cells():
    """toolkit.py as notebook cells, with every heading one level down so it nests under section 1."""
    cells = jupytext.read(TOOLKIT, fmt="py:percent").cells
    first = cells[0]
    if not (first.cell_type == "markdown" and first.source.startswith("# Shared toolkit")):
        raise SystemExit(f"{TOOLKIT} must start with a '# Shared toolkit' markdown cell")
    for cell in cells:
        cell.metadata = {}
        if cell.cell_type == "markdown":
            cell.source = HEADING.sub(r"#\1 ", cell.source)
    first.source = first.source.replace("## Shared toolkit", "## 1. Shared toolkit", 1)
    return cells


def section_cells(name):
    nb = nbformat.read(NOTEBOOKS / f"{name}.ipynb", as_version=4)
    return [c for c in nb.cells if TAG not in c.metadata.get("tags", [])]


def assemble():
    intro = nbformat.read(NOTEBOOKS / "00_intro.ipynb", as_version=4)
    nb = nbformat.v4.new_notebook(metadata=intro.metadata)
    nb.metadata["title"] = TITLE  # nbconvert uses it as the HTML <title>; it would say "Notebook"
    nb.cells = intro.cells + toolkit_cells() + [c for s in SECTIONS for c in section_cells(s)]
    for i, cell in enumerate(nb.cells):
        cell.id = f"cell-{i:03d}"  # the sources reuse ids; the merged notebook needs unique ones
        if cell.cell_type == "code":
            cell.outputs, cell.execution_count = [], None
    nbformat.validate(nb)
    return nb


def execute(nb):
    from jupyter_client.kernelspec import KernelSpecManager
    from nbclient import NotebookClient

    spec_dir = Path(KernelSpecManager().find_kernel_specs()["python3"])
    if not spec_dir.resolve().is_relative_to(Path(sys.prefix).resolve()):
        raise SystemExit(f"the 'python3' kernel at {spec_dir} is not this environment's; run via `uv run`")
    # The kernel inherits our environment. With MPLBACKEND=Agg (AGENTS.md), figures never reach the HTML.
    os.environ["MPLBACKEND"] = "module://matplotlib_inline.backend_inline"
    NotebookClient(nb, timeout=None, kernel_name="python3",
                   resources={"metadata": {"path": str(BUILD)}}).execute()
    stderr = [i for i, c in enumerate(nb.cells) if c.cell_type == "code"
              and any(o.get("name") == "stderr" for o in c.outputs)]
    if stderr:
        print(f"warning: cells {stderr} wrote to stderr; §12.4 wants no warnings in the HTML")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--execute", action=argparse.BooleanOptionalAction, default=False,
                        help="run the notebook in a fresh kernel (default: --no-execute)")
    parser.add_argument("--html", action="store_true", help="also write the HTML (needs --execute)")
    args = parser.parse_args()
    if args.html and not args.execute:
        parser.error("--html needs --execute")

    nb = assemble()
    BUILD.mkdir(exist_ok=True)
    if args.execute:
        execute(nb)
    nbformat.write(nb, OUT)
    print(f"wrote {OUT.relative_to(ROOT)} ({len(nb.cells)} cells)")
    if args.html:
        from nbconvert import HTMLExporter

        html, _ = HTMLExporter().from_notebook_node(nb)
        out_html = OUT.with_suffix(".html")
        out_html.write_text(html, encoding="utf-8")
        print(f"wrote {out_html.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
