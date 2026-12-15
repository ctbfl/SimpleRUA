"""Compatibility entry point for archived runs."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from simple_rua.cli import main

if __name__ == "__main__":
    cmd = {"serve": "replay", "build": "export"}
    sys.exit(main([cmd.get(sys.argv[1], sys.argv[1]), *sys.argv[2:]] if len(sys.argv) > 1 else ["--help"]))
