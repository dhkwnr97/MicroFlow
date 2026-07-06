r"""The torch-free-engine fence (`.claude/rules/transport-engine.md`).

The closed-form engine path (`engine` / `features` / `map`) must never import
torch. AutoGluon transitively pulls a CPU torch under `downstream`, so this is
checked in a **fresh subprocess** that imports only the engine path — an
in-process check would be polluted by whatever already imported torch.
"""

from __future__ import annotations

import subprocess
import sys


def test_engine_path_is_torch_free() -> None:
    code = (
        "import sys\n"
        "import microflow.engine\n"
        "import microflow.features\n"
        "import microflow.map\n"
        "assert 'torch' not in sys.modules, "
        "f'engine path imported torch: {[m for m in sys.modules if m==\"torch\"]}'\n"
        "print('ENGINE_TORCH_FREE_OK')\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, f"engine import failed:\n{result.stderr}"
    assert "ENGINE_TORCH_FREE_OK" in result.stdout, result.stdout


def test_concepts_import_without_optional_stack() -> None:
    # The typed boundary must import in a core (no torch / no numpyro) install.
    code = "import microflow.concepts as c; assert len(c.__all__) >= 17; print('CONCEPTS_OK')"
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr
    assert "CONCEPTS_OK" in result.stdout
