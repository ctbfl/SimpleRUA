"""Compatibility entry point. New scripts should use simple-rua render or run."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from simple_rua.cli import main

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", default="oi_0243")
    parser.add_argument("--codex", action="store_true")
    parser.add_argument("--detach", action="store_true")
    parser.add_argument("--gripper", default="linear140")
    args = parser.parse_args()
    if args.detach and not args.codex:
        parser.error("--detach requires --codex")
    command = ["run" if args.codex else "render", args.task, "--gripper", args.gripper]
    if args.codex:
        command += ["--agent", "codex"]
    if args.detach:
        command.append("--detach")
    sys.exit(main(command))
