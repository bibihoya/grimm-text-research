"""Execute the initial notebook in a clean local Jupyter kernel."""

from pathlib import Path
import csv
import hashlib
import os
import sys

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks/01_syntax_pos.ipynb"


def manifest_hashes():
    base = ROOT / "research/grimm_materials"
    with (base / "source_manifest.csv").open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    return {row["local_text"]: hashlib.sha256((base / row["local_text"]).read_bytes()).hexdigest()
            for row in rows}


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    cache = ROOT / ".cache"
    for variable, directory in {
        "MPLCONFIGDIR": cache / "matplotlib",
        "IPYTHONDIR": cache / "ipython",
        "JUPYTER_RUNTIME_DIR": cache / "jupyter",
    }.items():
        directory.mkdir(parents=True, exist_ok=True)
        os.environ[variable] = str(directory)
    local_jupyter = ROOT / ".venv/share/jupyter"
    if local_jupyter.is_dir():
        previous = os.environ.get("JUPYTER_PATH")
        os.environ["JUPYTER_PATH"] = str(local_jupyter) + (os.pathsep + previous if previous else "")
    os.environ["PYTHONUTF8"] = "1"

    import nbformat
    from nbclient import NotebookClient
    from jupyter_client.kernelspec import KernelSpecManager

    before = manifest_hashes()
    notebook = nbformat.read(NOTEBOOK, as_version=4)
    nbformat.validate(notebook)
    kernel = KernelSpecManager().get_kernel_spec("python3")
    print("Kernel:", kernel.argv[0], flush=True)
    client = NotebookClient(
        notebook, timeout=300, kernel_name="python3",
        resources={"metadata": {"path": str(ROOT)}},
        record_timing=True,
    )
    client.execute()
    code_cells = [cell for cell in notebook.cells if cell.cell_type == "code"]
    if any(cell.execution_count is None for cell in code_cells):
        raise RuntimeError("Not all code cells executed")
    errors = [output for cell in code_cells for output in cell.outputs
              if output.output_type == "error"]
    if errors:
        raise RuntimeError(f"Notebook contains {len(errors)} error outputs")
    if before != manifest_hashes():
        raise RuntimeError("Source texts changed during execution")
    nbformat.validate(notebook)
    temporary = NOTEBOOK.with_suffix(".ipynb.part")
    nbformat.write(notebook, temporary)
    temporary.replace(NOTEBOOK)
    print(f"Executed {len(code_cells)} code cells; no errors; source texts unchanged.")
    print("Saved:", NOTEBOOK)


if __name__ == "__main__":
    main()
