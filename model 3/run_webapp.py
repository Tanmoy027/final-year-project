"""Start the System A web app: python run_webapp.py  (then open http://127.0.0.1:8000).

Runs the code in this folder's src/, even if the venv's editable install points to
another copy of the project. Build the frontend first: cd web && npm install && npm run build
"""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT / "src"))

import uvicorn  # noqa: E402

if __name__ == "__main__":
    uvicorn.run("bdlegal.app.api:app", host="127.0.0.1", port=int(os.environ.get("PORT", "8000")))
