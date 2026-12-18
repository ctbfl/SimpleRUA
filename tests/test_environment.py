"""An external, CPU-only benchmark exercises the actual CLI, MCP and video codecs."""
import asyncio
import base64
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from simple_rua.agents.codex import codex_command
from simple_rua.environment import Evaluation, Event, Frame, MotionResult
from simple_rua.recording.capture import Recorder
from simple_rua.replay.export import build, subtitles
from simple_rua.runner import run_episode
from simple_rua.tools.bridge import Bridge

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
RUNTIME = all(importlib.util.find_spec(k) for k in ("numpy", "PIL", "av", "mcp"))


def read(path):
    return json.loads(path.read_text())


async def handle_stall(call, update):
    await call("get_robot_state")
    result = await call("move_j", points=[[0, 1]])
    if "stalled" in json.loads(result.content[0].text)["error"]:
        observation = await call("observe")
        path = json.loads(observation.content[0].text)["image_path"]
        view = await call("view_image", path=path)
        assert observation.content[1].data == view.content[0].data


async def run_sequence(call, update):
    tools = json.loads((await call("get_robot_spec")).content[0].text)
    assert "joint_limits" in tools
    result = await call("execute", actions=[
        {"tool": "move_j", "points": [[0, 1], [1, 1]]},
        {"tool": "gripper", "width": 0},
    ])
    info = json.loads(result.content[0].text)
    assert set(info) == {"image_path", "state"}
    assert info["image_path"] == "../obs/step-002.png"
    assert info["state"]["width"] == 0
    assert base64.b64decode(result.content[1].data).startswith(b"\x89PNG")


@unittest.skipUnless(RUNTIME, "install simple-rua[run]")
class EnvironmentTests(unittest.TestCase):
    def test_external_task_has_no_fixed_goal_or_tool_set(self):
        from examples.planar_arm import make
        env = make()
        bridge = Bridge(Path("."), env, lambda *a, **kw: None, shell=True)
        self.assertEqual(bridge.allowed, {"run", "view_image", "get_robot_spec", "observe", "move_j"})
        self.assertIn("error", bridge.call("observe_goal", {}))
        self.assertIn("error", bridge.call("evaluate", {}))
        initial = dict(image_path="../obs/start.png", state=env.measure())
        cmd = codex_command(Path("."), env.spec, bridge.allowed, initial)
        self.assertEqual(cmd.count("--image"), 1)
        self.assertNotIn("goal.png", " ".join(cmd))
        self.assertNotIn("panda", " ".join(cmd).lower())
        self.assertIn(env.spec.instruction, cmd[-1])
        self.assertIn(json.dumps(initial), cmd[-1])
        self.assertNotIn("joint_limits", initial["state"])
        self.assertIn("joint_limits", cmd[-1])
        with self.assertRaisesRegex(ValueError, "instruction or a goal"):
            replace(env.spec, instruction="")
        spec = replace(env.spec, instruction=None, goal=env.spec.start)
        cmd = codex_command(Path("."), spec, bridge.allowed | {"observe_goal"}, initial)
        self.assertEqual([cmd[i+1] for i, v in enumerate(cmd) if v == "--image"],
                         ["../obs/goal.png", "../obs/start.png"])
        self.assertNotIn("None", cmd[-1])

    def test_environment_owns_the_result_even_on_agent_error(self):
        from examples.planar_arm import make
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

    def test_motion_feedback_preserves_all_public_fields(self):
        from examples.planar_arm import make
        from simple_rua.agents import scripted
        env = make()
        env.spec = replace(env.spec, fps=1)
        measurements = dict(step=17, motion="rotor", waypoint="A", sampled_tick=8001, state="ready")
        replies = {}

        def execute(tool, arguments):
            if tool == "get_robot_state":
                return {"motion": "stalled"}
            bridge.publish(Frame(8, env.spec.start, measurements))
            bridge.publish(Frame(9, None, {"different": True}))
            return MotionResult(1, 7, "stalled")

        def log(event, **fields):
            if event == "tool.end" and "result" in fields:
                replies[fields["tool"]] = fields["result"]

        env.execute = execute
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "obs").mkdir()
            (root / "trace").mkdir()
            (root / "work").mkdir()
            bridge = Bridge(root, env, log, shell=False)
            with bridge.serve(), patch.dict(os.environ, PYTHONPATH=os.pathsep.join(sys.path)):
                asyncio.run(scripted.main(str(root), __name__ + ":handle_stall", *bridge.allowed))
            self.assertEqual(list(replies), ["get_robot_state", "move_j", "observe", "view_image"])
            reply = replies["move_j"]
            self.assertEqual(reply["data"]["state"], measurements)
            self.assertIn("stalled while moving from the starting pose to waypoint 1", reply["data"]["error"])
            self.assertEqual(replies["observe"]["data"], dict(image_path="../obs/look-3.png", state=measurements))
            self.assertTrue((root / reply["image"]).is_file())
            for name in ("../trace/view-4.png", "../obs/../trace/view-4.png", str(root / reply["image"])):
                self.assertIn("error", bridge.call("view_image", {"path": name}))

    def test_serial_motions_share_one_observation_and_stop_on_failure(self):
        from examples.planar_arm import make
        from simple_rua.agents import scripted
        env = make()
        env.spec = replace(env.spec, fps=1, tools=("move_j", "gripper"))
        calls, events = [], []
        actions = [dict(tool="move_j", points=[[0, 1], [1, 1]]), dict(tool="gripper", width=0)]

        def validate(items):
            self.assertEqual(items, actions)
            self.assertFalse(calls)

        def execute(tool, args):
            if status == "drift" and tool == "gripper":
                raise ValueError("Pose changed after preflight")
            calls.append(tool)
            step = len(calls)
            bridge.publish(Frame(step, env.spec.start, args))
            if status == "stalled":
                return MotionResult(step, step, "stalled", waypoint=2)
            return MotionResult(step, step)

        env.validate_actions, env.execute = validate, execute
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "obs").mkdir()
            (root / "trace").mkdir()
            bridge = Bridge(root, env, lambda e, **kw: events.append(e), shell=False)
            status = "completed"
            with bridge.serve(), patch.dict(os.environ, PYTHONPATH=os.pathsep.join(sys.path)):
                asyncio.run(scripted.main(str(root), __name__ + ":run_sequence", *bridge.allowed))
            self.assertEqual(calls, ["move_j", "gripper"])
            self.assertEqual(events.count("observation"), 1)
            calls.clear()
            bridge = Bridge(root, env, lambda *a, **kw: None, shell=False)
            for bad in ([], [actions[0], {"tool": "run"}], [{"tool": "move_l", "points": [[1]]}]):
                self.assertIn("error", bridge.call("execute", {"actions": bad}))
            self.assertFalse(calls)
            status = "stalled"
            reply = bridge.call("execute", {"actions": actions})
            self.assertEqual(calls, ["move_j"])
            self.assertEqual(reply["data"]["error"], "Action 1 (move_j) stalled while moving from "
                             "waypoint 1 to waypoint 2. No later actions ran.")
            self.assertTrue((root / reply["image"]).exists())
            calls.clear()
            status = "drift"
            reply = bridge.call("execute", {"actions": actions})
            self.assertEqual(calls, ["move_j"])
            self.assertIn("Action 2 (gripper) failed", reply["data"]["error"])
            self.assertIn("Pose changed", reply["data"]["error"])
            self.assertEqual(reply["data"]["state"], {"points": actions[0]["points"]})

    def test_slow_encoder_does_not_block_the_next_observation(self):
        from examples.planar_arm import make
        spec = make().spec
        started, release = threading.Event(), threading.Event()
        seen = []
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "trace").mkdir()
            (root / "video").mkdir()
            with Recorder(root, spec) as recorder:
                convert = recorder.converter.reformat

                def slow(*args, **kwargs):
                    started.set()
                    if not release.wait(3):
                        raise TimeoutError("Encoder blocked the observation thread")
                    return convert(*args, **kwargs)

                with patch.object(recorder, "converter") as converter:
                    converter.reformat.side_effect = slow
                    try:
                        recorder.append(Frame(0, spec.start, {"width": "640px"}), seen.append)
                        self.assertTrue(started.wait(2))
                        recorder.append(Frame(1, None, {"width": 640}), seen.append)
                        self.assertEqual([s.tick for s in seen], [0, 1])
                    finally:
                        release.set()
                    recorder.append(Frame(2, None, {}, gripper_gap_m=.03), seen.append)
                    recorder.finish("finished", 0)
            rows = [json.loads(line) for line in (root / "video/frames.jsonl").read_text().splitlines()]
            self.assertEqual([r.get("gap_mm") for r in rows], [None, None, 30])
            self.assertEqual([r["source_frame"] for r in rows], [0, 0, 0])

    def test_encoder_errors_reach_the_caller(self):
        from examples.planar_arm import make
        spec = make().spec
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "trace").mkdir()
            (root / "video").mkdir()
            with Recorder(root, spec) as recorder, patch.object(recorder, "_encode", side_effect=OSError("disk full")):
                recorder.append(Frame(0, spec.start, {}), lambda s: None)
                with self.assertRaisesRegex(OSError, "disk full"):
                    recorder.finish("finished", 0)
            self.assertFalse((root / "result.json").exists())

    def test_web_replay_survives_export_failure_and_keeps_environment_events_separate(self):
        from examples.planar_arm import make
        env = make()
        env.spec = replace(env.spec, goal=env.spec.start, instruction="Keep the latch closed.")
        payload = dict(source="usb", event="agent.start", tick=999, wall_ns=123)

        def stream(stop):
            yield Event("sensor.ready", 0, payload)
            yield Event("message", 0, {"text": "Sensor ready"})
            yield Event("tool.begin", 0, {})
            yield Event("observation", 0, {})
            yield Frame(0, env.spec.start, {"width": 640}, Evaluation(metrics={"score": 10}, terminated=True))

        env.stream = stream
        with tempfile.TemporaryDirectory() as folder, patch("simple_rua.replay.export.export",
                                                            side_effect=RuntimeError("encoder unavailable")):
            with patch.dict(os.environ, PATH=folder):
                run = run_episode(env, output=folder)
            replay = run / "video/replay"
            data = read(replay / "index.json")
            self.assertEqual(data["result"], read(run / "result.json"))
            self.assertEqual(data["result"]["metrics"], {"score": 10})
            self.assertFalse(data["notes"] or data["calls"] or data["gap"])
            self.assertEqual(data["messages"], [dict(ms=0, text="Sensor ready")])
            self.assertNotIn("usb", json.dumps(data))
            first = json.loads((run / "trace/session.jsonl").read_text().splitlines()[0])
            self.assertEqual((first["source"], first["tick"], first["data"]), ("environment", 0, payload))
            self.assertFalse((replay / "2x.mp4").exists())
            self.assertIn("encoder unavailable", (replay / "export-error.txt").read_text())
            with self.assertRaisesRegex(RuntimeError, "encoder unavailable"):
                build(run)
            path = run / "subtitles.ass"
            subtitles(data, path, 1, 20)
            self.assertIn(env.spec.instruction, path.read_text())
            self.assertIn("score 10", path.read_text())
            self.assertNotIn("Unscored", path.read_text())

    def test_hide_context_only_changes_the_exported_video(self):
        from simple_rua.cli import main

        data = dict(instruction="Hold position", evaluations=[{"score": 1}], goal=True)
        frames = []

        def capture(run, dest, video):
            frames.append(video)
            (dest / "2x.mp4").touch()

        with tempfile.TemporaryDirectory() as folder, patch("simple_rua.replay.export.prepare", return_value=data), \
                patch("simple_rua.replay.export.export", side_effect=capture):
            (Path(folder) / "video").mkdir()
            main(["export", folder, "--hide-context"])
            self.assertEqual(read(Path(folder) / "video/replay/index.json"), data)
            self.assertEqual(frames[-1], dict(instruction="", evaluations=[], goal=True))
            main(["export", folder])
            self.assertEqual(frames[-1], data)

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
