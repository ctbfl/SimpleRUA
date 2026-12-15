"""Run the local scripted MCP example and inspect the measured result."""
import json
import subprocess
from pathlib import Path

root = Path("output")
before = set(root.glob("*-toy_pick_place"))
subprocess.run(["simple-rua", "run", "toy_pick_place", "--output", str(root)], check=True)
run, = set(root.glob("*-toy_pick_place")) - before
result = json.loads((run / "result.json").read_text())
print(f"Target error {result['metrics']['target_error_mm']} mm")
print((run / "video/replay/2x.mp4").resolve())
if result["success"] is not True:
    raise SystemExit("The toy task did not pass.")
