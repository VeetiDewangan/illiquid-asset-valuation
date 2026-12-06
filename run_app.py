"""Local entry point for the Credence Flask web application."""

from __future__ import annotations

from pathlib import Path
import sys

# Allow direct `python run_app.py` execution without requiring editable install.
_SRC_DIR = Path(__file__).resolve().parent / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from credence.web import create_app

app = create_app()

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
