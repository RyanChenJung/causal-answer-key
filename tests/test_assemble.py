"""scripts/assemble_notebook.py builds the submitted notebook in the spec §12.3 order."""
import re
import subprocess
import sys
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parents[1]


def test_assembled_notebook_follows_section_order():
    subprocess.run([sys.executable, "scripts/assemble_notebook.py", "--no-execute"],
                   cwd=ROOT, check=True, capture_output=True)
    nb = nbformat.read(ROOT / "build" / "Team7_AnswerKey.ipynb", as_version=4)
    markdown = "\n".join(c.source for c in nb.cells if c.cell_type == "markdown")
    code = [c for c in nb.cells if c.cell_type == "code"]

    assert nb.cells[0].source.startswith("# Answer Key")
    assert nb.metadata["title"] == "Team 7: Answer Key"  # the HTML <title>
    # Sections 1 to 10 in order, and no other level-2 heading (toolkit headings sit one level down).
    assert re.findall(r"^## (\S+)", markdown, re.MULTILINE) == [f"{n}." for n in range(1, 11)]
    assert not any("toolkit-import" in c.metadata.get("tags", []) for c in nb.cells)
    assert not any(re.search(r"\b(import|from)\s+answerkey\b", c.source) for c in code)
    # Section 0's first code cell sets the warning filters before anything else is imported.
    assert code[0].source.startswith("import warnings\n")
