"""Execute a notebook top to bottom in place (like Colab's "Run all") and report errors.

    python scripts/run_notebook.py notebooks/01_calibration_M1.ipynb

The kernel runs with the notebook's folder as working directory. Text outputs and
errors are printed, so a failing cell is easy to spot before pushing.
"""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path

if sys.platform == "win32":   # pyzmq needs the selector event loop on Windows
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

import nbformat  # noqa: E402
from nbclient import NotebookClient  # noqa: E402


def main(path: str) -> int:
    nb = nbformat.read(path, as_version=4)
    client = NotebookClient(nb, timeout=1800, kernel_name="python3",
                            resources={"metadata": {"path": str(Path(path).parent)}})
    failed = False
    try:
        client.execute()
    except Exception as e:  # CellExecutionError: the notebook is still written with outputs
        failed = True
        print(f"FAILED: {type(e).__name__}")
    finally:
        nbformat.write(nb, path)
    for i, c in enumerate(nb.cells):
        if c.cell_type != "code":
            continue
        for o in c.get("outputs", []):
            if o.output_type == "stream":
                print(f"[{i}] {o.text[:2000]}")
            elif o.output_type == "error":
                print(f"[{i}] ERROR {o.ename}: {o.evalue}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
