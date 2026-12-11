"""The final-project notebook (the graded deliverable) must be saved after a full run and contain what the assignment asks for."""
from pathlib import Path

import pytest

nbformat = pytest.importorskip("nbformat")
NB = Path(__file__).resolve().parents[1] / "notebooks" / "final_project.ipynb"


@pytest.fixture(scope="module")
def nb():
    if not NB.exists():
        pytest.skip("notebook not built yet: python scripts/build_notebook.py")
    return nbformat.read(NB, as_version=4)


def test_notebook_was_run_end_to_end_with_outputs_saved(nb):
    code = [c for c in nb.cells if c.cell_type == "code"]
    assert code and all(c.execution_count for c in code), "every code cell must have been executed"
    errors = [o.ename for c in code for o in c.outputs if o.output_type == "error"]
    assert not errors, f"cells ended in errors: {errors}"
    assert sum(len(c.outputs) > 0 for c in code) >= len(code) - 3, "outputs are missing: save the notebook after Run All"


def test_notebook_has_every_part_the_assignment_asks_for(nb):
    text = "\n".join(c.source for c in nb.cells if c.cell_type == "markdown").lower()
    for part in ("the task and the two domains", "the two systems", "evaluation", "two systems, two domains", "error analysis",
                 "both right", "only the non-generative system right", "only the generative system right", "both wrong",
                 "retrieval missed", "bertscore is fooled", "why it worked in domain a"):
        assert part in text, f"missing section or phrase: {part}"
    code = "\n".join(c.source for c in nb.cells if c.cell_type == "code")
    assert "select_examples" in code  # few-shot examples come from the tested domain's training split
