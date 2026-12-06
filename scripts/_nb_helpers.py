"""Shared helpers for constructing and executing deterministic Jupyter notebooks."""

import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

import nbformat
from nbclient import NotebookClient
from nbformat import NotebookNode
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

REPO_SLUG = "Joao-Pedro-MB/Math-for-ML"
PAGES_URL = "https://joao-pedro-mb.github.io/Math-for-ML/"


def md(text: str) -> NotebookNode:
    """Create a trimmed Markdown cell."""
    return new_markdown_cell(text.strip() + "\n")


def code(source: str) -> NotebookNode:
    """Create a trimmed Python code cell."""
    return new_code_cell(source.strip() + "\n")


def header_cell(
    *,
    title: str,
    pillar: str,
    rel_path: str,
    coursera_origin: str,
    read_time: str,
    web_lab_tab: str,
    summary: str,
) -> NotebookNode:
    """Build a welcoming top banner with Colab + Live Interactive Lab links."""
    colab_url = f"https://colab.research.google.com/github/{REPO_SLUG}/blob/main/{rel_path}"
    colab_badge = (
        f"[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)]({colab_url})"
    )
    lab_badge = (
        f"[![Interactive Web Lab](https://img.shields.io/badge/Interactive_Lab-Play_Live-2563EB.svg)]"
        f"({PAGES_URL}#{web_lab_tab})"
    )
    return md(
        f"""
# {title}

{colab_badge} {lab_badge}

> **Pillar:** {pillar} · **Estimated time:** {read_time} · **Audience:** All ages (Intuition → Clean Math → Real-World AI)  
> **Coursera Origin:** Upgraded & expanded from Imperial College London's *{coursera_origin}*

{summary}

---
"""
    )


def bootstrap_cell() -> NotebookNode:
    """Universal setup cell: works offline locally AND with 1-click install on Google Colab."""
    return code(
        """
# Works seamlessly offline in this repository AND in 1 click on Google Colab!
import sys
from pathlib import Path

for candidate in (Path.cwd() / "src", Path.cwd().parent / "src", Path.cwd().parent.parent / "src"):
    if candidate.exists() and str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))

try:
    import math_for_ml
except ImportError:
    import subprocess

    subprocess.check_call(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--ignore-requires-python",
            "-q",
            "git+https://github.com/Joao-Pedro-MB/Math-for-ML.git",
        ]
    )
    import math_for_ml

import matplotlib.pyplot as plt
import numpy as np

math_for_ml.plotting.apply_style()
print(f"Environment ready — math_for_ml v{math_for_ml.__version__}, NumPy {np.__version__}")
"""
    )


def build_notebook(cells: list[NotebookNode]) -> NotebookNode:
    """Assemble a clean nbformat v4 notebook with Python 3 kernelspec metadata."""
    nb = new_notebook(cells=cells)
    nb.metadata["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    nb.metadata["language_info"] = {
        "name": "python",
        "file_extension": ".py",
        "mimetype": "text/x-python",
    }
    return nb


def execute_and_save_notebook(nb: NotebookNode, out_path: Path, *, timeout: int = 120) -> None:
    """Execute ``nb`` cleanly in an isolated local kernelspec pointing to ``sys.executable``."""
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="math_for_ml_kernel_") as tmp_dir:
        kdir = Path(tmp_dir) / "kernels" / "math_for_ml_py"
        kdir.mkdir(parents=True)
        kernel_spec: dict[str, Any] = {
            "argv": [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
            "display_name": "Python 3 (Math-for-ML)",
            "language": "python",
        }
        (kdir / "kernel.json").write_text(json.dumps(kernel_spec, indent=2), encoding="utf-8")

        env_backup = {
            "JUPYTER_PATH": os.environ.get("JUPYTER_PATH"),
            "MPLBACKEND": os.environ.get("MPLBACKEND"),
        }
        os.environ["JUPYTER_PATH"] = (
            f"{tmp_dir}:{env_backup['JUPYTER_PATH']}" if env_backup["JUPYTER_PATH"] else tmp_dir
        )
        os.environ["MPLBACKEND"] = "module://matplotlib_inline.backend_inline"
        try:
            client = NotebookClient(
                nb,
                timeout=timeout,
                kernel_name="math_for_ml_py",
                resources={"metadata": {"path": str(out_path.parent)}},
            )
            client.execute()
        finally:
            for key, prev in env_backup.items():
                if prev is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = prev

    # Normalize execution counts and strip volatile timing metadata for clean git diffs
    nb.metadata["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    exec_num = 1
    for cell_idx, cell in enumerate(nb.cells):
        cell["id"] = f"cell-{cell_idx:02d}"
        if cell.cell_type == "code":
            cell.execution_count = exec_num
            exec_num += 1
            cell.metadata.pop("execution", None)
            for output in cell.get("outputs", []):
                if output.get("output_type") == "execute_result":
                    output["execution_count"] = cell.execution_count

    with out_path.open("w", encoding="utf-8") as fh:
        nbformat.write(nb, fh)
