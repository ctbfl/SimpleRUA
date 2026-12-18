"""Offline contract tests for native CLI adapters."""
import base64
from contextlib import ExitStack, redirect_stderr
from io import StringIO
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from simple_rua import cli
from simple_rua.agents import HARNESSES, Harness, Launch, Opening
from simple_rua.agents.dsh import supports_directory_sync
from simple_rua.runner import launch_detached


class NativeAgents(unittest.TestCase):
    def setUp(self):
        self.stack = self.enterContext(ExitStack())
        self.out = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        for name in ("work", "obs", "trace"):
            (self.out / name).mkdir()
        self.opening = Opening("Match the reference", {"width": .14}, ("observe", "view_image"),
                               {"image_path": "../obs/start.png", "state": {"width": .12}}, "../obs/goal.png")
        for image in ("goal.png", "start.png"):
            (self.out / "obs" / image).write_bytes(image.encode())

    def adapter(self, name, url="http://127.0.0.1:1"):
        return HARNESSES[name](self.out, "test", None, stack=self.stack, test_url=url)

    def test_native_inputs(self):
        codex = self.adapter("codex", None).prepare(self.opening)
        self.assertEqual([codex.argv[i+1] for i, v in enumerate(codex.argv) if v == "--image"],
                         list(self.opening.images))
        with patch("simple_rua.agents.codex.codex_argv", side_effect=AssertionError):
            for name in ("claude", "qwen", "dsh", "agy"):
                with self.subTest(name=name):
                    launch = self.adapter(name).prepare(self.opening)
                    self.assertEqual(launch.env["HOME"], str(self.out / "trace/home"))
                    self.assertNotIn("local-fixture", str(launch.argv))
                    if name == "claude":
                        message = json.loads(launch.stdin.read_text())
                        text, *images = message["message"]["content"]
                        self.assertEqual(text["text"], codex.argv[-1])
                        self.assertEqual(message["session_id"], launch.argv[launch.argv.index("--session-id")+1])
                        self.assertEqual([base64.b64decode(b["source"]["data"]) for b in images],
                                         [b"goal.png", b"start.png"])
                    else:
                        self.assertEqual(launch.argv[-1], self.opening.prompt())
                        self.assertEqual(launch.image_delivery, "robot_paths")

    def test_claude_effort(self):
        default = self.adapter("claude").prepare(self.opening)
        self.assertNotIn("--effort", default.argv)
        adapter = HARNESSES["claude"](self.out, "claude-fable-5-2", "high", stack=self.stack,
                                      test_url="http://127.0.0.1:1")
        argv = adapter.prepare(self.opening).argv
        self.assertEqual(argv[argv.index("--effort") + 1], "high")
        with self.assertRaises(ValueError):
            HARNESSES["claude"].options("claude-fable-5-2", "invalid")

    def test_optional_goal(self):
        opening = Opening("Move to a pad", {}, ("observe",), self.opening.initial, None)
        launch = self.adapter("claude").prepare(opening)
        text, image = json.loads(launch.stdin.read_text())["message"]["content"]
        self.assertNotIn("goal.png", text["text"])
        self.assertEqual(base64.b64decode(image["source"]["data"]), b"start.png")

    def test_opencode(self):
        adapter = HARNESSES["opencode"](self.out, "opencode/example", None, stack=self.stack)
        with patch.dict(os.environ, DEEPSEEK_API_KEY="private", OPENCODE_API_KEY="private"):
            launch = adapter.prepare(self.opening)
        self.assertNotIn("DEEPSEEK_API_KEY", launch.env)
        self.assertNotIn("OPENCODE_API_KEY", launch.env)
        self.assertIn("--standalone", launch.argv)
        self.assertEqual(launch.argv[-6:], ["--file", "../obs/goal.png", "--file", "../obs/start.png",
                                           "--", self.opening.prompt(attachments=True)])
        config = json.loads((adapter.home / ".config/opencode/opencode.json").read_text())
        self.assertFalse(config["media"]["image"]["auto_resize"])
        self.assertEqual(config["permissions"], [
            dict(action="*", resource="*", effect="deny"),
            dict(action="robot_observe", resource="*", effect="allow"),
            dict(action="robot_view_image", resource="*", effect="allow"),
        ])
        self.assertEqual(list(config["mcp"]["servers"]), ["robot"])
        self.assertNotIn("providers", config)
        with self.assertRaises(ValueError):
            self.adapter("opencode").prepare(self.opening)
        fixture = HARNESSES["opencode"](self.out, "fixture/vision", None, stack=self.stack,
                                         test_url="http://127.0.0.1:1")
        launch = fixture.prepare(Opening("", {}, ("observe",), self.opening.initial, None))
        self.assertEqual(launch.argv.count("--file"), 1)
        self.assertNotIn("goal.png", launch.argv[-1])
        config = json.loads((fixture.home / ".config/opencode/opencode.json").read_text())
        self.assertEqual(config["providers"]["fixture"]["settings"]["baseURL"], "http://127.0.0.1:1/v1")

    def test_errors_and_messages(self):
        for name in ("claude", "qwen", "dsh", "agy", "codex", "opencode"):
            raw = {"event": "error"} if name == "agy" else {"type": "error"}
            self.assertEqual(list(HARNESSES[name].events(raw)), [dict(event="agent.error", info=raw)])
        content = [{"type": "tool_use"}, {"type": "text", "text": "Done"}]
        for name in ("claude", "qwen"):
            raw = dict(type="assistant", message=dict(content=content))
            self.assertEqual(list(HARNESSES[name].events(raw)), [dict(event="message", text="Done")])
        raw = dict(type="text", part=dict(text="Done"))
        self.assertEqual(list(HARNESSES["opencode"].events(raw)), [dict(event="message", text="Done")])

    def test_options_and_fixture_origin(self):
        HARNESSES["codex"].options(None, "medium")
        for argv in (["--agent", "dsh"], ["--agent", "claude", "--model", "m", "--policy", "x"],
                     ["--agent", "qwen", "--model", "m", "--effort", "medium"]):
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit) as err:
                cli.main(["run", *argv])
            self.assertEqual(err.exception.code, 2)
        with self.assertRaises(ValueError):
            self.adapter("dsh", "http://127.0.0.1:80@invalid.example")

    def test_agent_registration(self):
        class Example(Harness):
            name = "example"

            def prepare(self, opening):
                return Launch(["example", opening.prompt()], self.environment(), "paths")

            @staticmethod
            def events(event):
                yield dict(event="message", text=event["answer"])

        with patch.dict(HARNESSES, {Example.name: Example}), patch("simple_rua.runner.run_episode") as run:
            with patch("simple_rua.cli.factory") as factory:
                cli.main(["run", "--agent", "example", "--model", "demo"])
                self.assertIs(run.call_args.args[0], factory.return_value.return_value)
                self.assertEqual(run.call_args.kwargs["agent"], "example")

    def test_detach_forwards_names_only(self):
        with patch.dict(os.environ, DEEPSEEK_API_KEY="private-value"), patch("subprocess.run") as run:
            launch_detached(self.out, ["run", "--agent", "dsh"], HARNESSES["dsh"].session_env)
            self.assertIn("--setenv=DEEPSEEK_API_KEY", run.call_args.args[0])
            self.assertNotIn("private-value", str(run.call_args))

    def test_dsh_directory_sync(self):
        with patch("os.fsync", side_effect=OSError(22, "Invalid argument")):
            self.assertFalse(supports_directory_sync(self.out))
        with patch("os.fsync", side_effect=OSError(5, "I/O error")), self.assertRaises(OSError):
            supports_directory_sync(self.out)
