"""An external, CPU-only benchmark exercises the actual CLI, MCP and video codecs."""
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

from simple_rua.agents.codex import codex_command
from simple_rua.recording.capture import Recorder

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
RUNTIME = all(importlib.util.find_spec(k) for k in ("numpy", "PIL", "av", "mcp"))


def read(path):
    return json.loads(path.read_text())


@unittest.skipUnless(RUNTIME, "install simple-rua[run]")
class EnvironmentTests(unittest.TestCase):
    def test_external_task_has_no_fixed_goal_or_tool_set(self):
        from examples.planar_arm import make
        from simple_rua.tools.bridge import Bridge
        env = make()
        bridge = Bridge(Path("."), env, lambda *a, **kw: None, shell=True)
        self.assertEqual(bridge.allowed, {"run", "view_image", "get_robot_state", "observe", "move_j"})
        self.assertIn("error", bridge.call("observe_goal", {}))
        self.assertIn("error", bridge.call("evaluate", {}))
        cmd = codex_command(Path("."), env.spec, bridge.allowed)
        self.assertEqual(cmd.count("--image"), 1)
        self.assertNotIn("goal.png", " ".join(cmd))
        self.assertNotIn("panda", " ".join(cmd).lower())
        self.assertIn(env.spec.instruction, cmd[-1])

    def test_environment_owns_the_result_even_on_agent_error(self):
        from examples.planar_arm import make
        from simple_rua.environment import Evaluation, Frame
        env = make()
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "trace").mkdir()
            (root / "video").mkdir()
            with Recorder(root, env.spec) as recorder:
                recorder.append(Frame(0, env.spec.start, {}, Evaluation(True, {"custom": 8})), lambda s: None)
                recorder.append(Frame(1, None, {}), lambda s: None)
                recorder.finish("agent_error", 3)
            result = read(root / "result.json")
            self.assertTrue(result["success"])
            self.assertEqual(result["metrics"], {"custom": 8})
            self.assertEqual(result["exit_code"], 3)

    def test_deadline_during_motion_keeps_the_original_step(self):
        from simple_rua.replay.index import session
        events = [
            dict(event="tool.begin", mono_ns=0, id=2, tool="move_j", arguments={"points": [[1, 2]]}),
            dict(event="motion.begin", mono_ns=100, step=1, tool="move_j"),
            dict(event="agent.exit", mono_ns=300, status="environment_terminated"),
            dict(event="tool.end", mono_ns=301, id=2, error="Environment stopped"),
        ]
        calls, _, _ = session(None, None, events, lambda ns: ns)
        self.assertEqual(calls[0]["step"], 1)
        self.assertTrue(calls[0]["failed"])

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "needs FFmpeg")
    def test_environment_timeout_is_distinct_from_success(self):
        from examples.planar_arm import make
        from simple_rua.runner import run_episode
        with tempfile.TemporaryDirectory() as folder:
            root = run_episode(make(timeout_s=.8), output=folder)
            result = read(root / "result.json")
            self.assertEqual(result["status"], "environment_terminated")
            self.assertEqual(result["reason"], "Time limit")
            self.assertFalse(result["success"])
            self.assertTrue(result["terminated"])
            replay = read(root / "video/replay/index.json")
            self.assertTrue(replay["complete"])
            self.assertTrue(replay["evaluations"][-1]["terminated"])

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "needs FFmpeg")
    def test_external_episode_live_stream_and_replay(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "external"
            source.mkdir()
            shutil.copyfile(EXAMPLES / "planar_arm.py", source / "bench.py")
            path = os.pathsep.join([str(source), *filter(None, sys.path)])
            cmd = [sys.executable, "-B", "-m", "simple_rua.cli", "run", "--env", "bench:make",
                   "--config", '{"seed":42}', "--output", str(root)]
            with subprocess.Popen(cmd, cwd=source, env=dict(os.environ, PYTHONPATH=path),
                                  stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) as p:
                deadline = time.monotonic() + 20
                while p.poll() is None and time.monotonic() < deadline:
                    logs = list(root.glob("*/trace/metrics.jsonl"))
                    if logs and logs[0].stat().st_size:
                        break
                    time.sleep(.05)
                if p.poll() is not None:
                    self.fail(p.stdout.read())
                report, = root.glob("*/trace/metrics.jsonl")
                with report.open() as f:
                    first = json.loads(f.readline())
                self.assertEqual(first["metrics"]["score"], 0)
                self.assertFalse((report.parents[1] / "result.json").exists())
                out, _ = p.communicate(timeout=45)
                self.assertEqual(p.returncode, 0, out)
            run = report.parents[1]
            result = read(run / "result.json")
            self.assertTrue(result["success"])
            self.assertEqual(result["metrics"]["score"], 30)
            self.assertFalse((run / "obs/goal.png").exists())
            self.assertFalse((run / "trace/robot.sock").exists())
            data = read(run / "video/replay/index.json")
            self.assertEqual(data["environment"], "bench:PlanarArm")
            self.assertFalse(data["goal"])
            self.assertFalse(data["gap"])
            self.assertEqual(data["result"], result)
            self.assertEqual({e["metrics"]["score"] for e in data["evaluations"]}, {0, 10, 20, 30})
            self.assertEqual(len(data["motions"]), 3)
            self.assertEqual(len([v for v in data["views"] if v["label"] == "Feedback"]), 3)
            self.assertEqual(data["timing_ms"]["motion_feedback"]["count"], 3)
            self.assertNotIn("observe_goal", [c["name"] for c in data["calls"]])
            self.assertEqual(data["views"][0]["file"], "start.png")
            for f in ("video/scene.mp4", "video/replay/2x.mp4"):
                subprocess.run(["ffmpeg", "-v", "error", "-xerror", "-i", run / f, "-f", "null", "-"],
                               check=True, timeout=30)
