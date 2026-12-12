"""Start the System A web app in ONE command:

    python run_webapp.py            # builds the frontend if needed, then serves it
    python run_webapp.py --build    # force a fresh frontend build first

Then open http://127.0.0.1:8000

This runs the code in this folder's src/, even if the venv's editable install points
to another copy of the project. The frontend (web/) is built automatically the first
time, so you do not need to run npm yourself. Set PORT to use a different port.
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
WEB = ROOT / "web"
DIST = WEB / "dist"

os.chdir(ROOT)
sys.path.insert(0, str(ROOT / "src"))


def _run(cmd: list[str]) -> None:
    print(f"\n> {' '.join(cmd)}", flush=True)
    # shell=True on Windows so npm/npm.cmd on PATH is found.
    subprocess.run(cmd, cwd=WEB, check=True, shell=(os.name == "nt"))


def build_frontend(force: bool = False) -> None:
    """Build web/dist with npm. Skips the build if it already exists and force is False."""
    if DIST.is_dir() and (DIST / "index.html").is_file() and not force:
        return
    npm = shutil.which("npm") or shutil.which("npm.cmd")
    if npm is None:
        print(
            "WARNING: npm not found, so the React web app cannot be built.\n"
            "         Install Node.js (https://nodejs.org) to use the full web app;\n"
            "         serving the simple legacy page at / for now.",
            flush=True,
        )
        return
    try:
        if not (WEB / "node_modules").is_dir():
            _run(["npm", "install"])
        _run(["npm", "run", "build"])
    except subprocess.CalledProcessError as exc:
        print(f"WARNING: frontend build failed ({exc}); serving the legacy page instead.", flush=True)


if __name__ == "__main__":
    build_frontend(force="--build" in sys.argv)

    import uvicorn  # noqa: E402  (imported after the build so startup errors surface first)

    port = int(os.environ.get("PORT", "8000"))
    print(f"\nBDLegalRAG is starting at http://127.0.0.1:{port}  (Ctrl+C to stop)", flush=True)
    uvicorn.run("bdlegal.app.api:app", host="127.0.0.1", port=port)
