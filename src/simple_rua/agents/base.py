"""One harness instance per episode. Only public observations enter prepare()."""
from abc import ABC, abstractmethod
from contextlib import ExitStack
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import subprocess
import sys
from urllib.parse import urlsplit

from simple_rua import PACKAGE


@dataclass(frozen=True)
class Opening:
    instruction: str
    robot: dict
    tools: tuple[str, ...]
    initial: dict
    goal_path: str | None

    @property
    def images(self) -> tuple[str, ...]:
        """Paths relative to work, in presentation order."""
        goal = (self.goal_path,) if self.goal_path else ()
        return (*goal, self.initial["image_path"])

    def prompt(self, *, attachments=False) -> str:
        rules = (
            "Control the robot with the provided tools. Physics continues while you think. "
            "Prefer one primitive at a time. Each motion returns a camera image and its measured state. "
            "Inspect both before deciding what to do next. Use observe only when you need a fresh observation. "
            "Image paths are relative to your work directory. Use run for Python analysis and view_image "
            "to inspect PNGs. Files in ../obs are read-only. Verify the result and report in English."
        )
        if "execute" in self.tools:
            rules += (" Use execute only for actions you can decide together. They run in order and return "
                      "one observation at the end or on a stall.")
        task = ["## Task Specification"]
        if self.instruction:
            task.append(self.instruction)
        if self.goal_path:
            label = "Goal image (first attachment)" if attachments else "Goal image"
            task.append(f"{label}: {self.goal_path}")
        current = "Current camera image (last attachment)" if attachments else "Current camera image"
        return "\n\n".join([
            rules, "\n".join(task),
            "## Robot Specification\n" + json.dumps(self.robot, ensure_ascii=False, allow_nan=False),
            f"## Initial Observation\n{current}\n" + json.dumps(self.initial, ensure_ascii=False, allow_nan=False),
        ])


@dataclass(frozen=True)
class Launch:
    argv: list[str]
    env: dict[str, str] = field(repr=False)
    image_delivery: str
    stdin: Path | None = None


class Harness(ABC):
    name: str
    trace_name = "agent.jsonl"
    model_required = True
    session_env = ()
    efforts = ()

    def __init__(self, out: Path, model: str | None, effort: str | None, *, stack: ExitStack, test_url=None, cli_path=None):
        if test_url is not None:
            url = urlsplit(test_url)
            if not url.port or test_url != f"http://127.0.0.1:{url.port}":
                raise ValueError("Fixture must be a loopback HTTP origin")
        self.model, self.effort = self.options(model, effort)
        self.out = out
        self.cli_path = cli_path or os.environ["PATH"]
        self.stack, self.test_url = stack, test_url
        self.home = out / "trace/home"

    @classmethod
    def options(cls, model, effort):
        if cls.model_required and not model:
            raise ValueError(f"Specify --model for {cls.name}")
        if cls.efforts and effort and effort not in cls.efforts:
            raise ValueError(f"Specify --effort for {cls.name} from {cls.efforts}")
        if not cls.efforts and effort:
            raise ValueError(f"{cls.name} uses its native default effort")
        return model, effort

    def environment(self):
        self.home.mkdir(exist_ok=True)
        return dict(PATH=self.cli_path, HOME=str(self.home), TMPDIR=str(self.out), LANG="C.UTF-8", CI="1",
                    XDG_CONFIG_HOME=str(self.home/".config"), XDG_CACHE_HOME=str(self.home/".cache"))

    def version(self):
        return subprocess.check_output([self.name, "--version"], cwd=self.out / "work",
                                       env=self.environment(), text=True).strip()

    def robot(self, opening: Opening):
        args = ["-B", "-m", "simple_rua.tools.robot", str(self.out), *opening.tools]
        env = dict(TMPDIR=str(self.out), PYTHONDONTWRITEBYTECODE="1", PYTHONPATH=str(PACKAGE.parent))
        return dict(command=sys.executable, args=args, env=env)

    def mcp_config(self, opening: Opening):
        return json.dumps({"mcpServers": {"robot": self.robot(opening)}})

    @abstractmethod
    def prepare(self, opening: Opening) -> Launch:
        """Configure the native session, without starting the process."""

    @staticmethod
    @abstractmethod
    def events(event):
        """Map a native JSONL record to zero or more timeline updates."""

    @staticmethod
    def shutdown_warning(first, info, code):
        return False


def stream_json_events(event):
    """Claude Code and Qwen Code use the same assistant content blocks."""
    if event["type"] in ("error", "turn.failed") or event.get("is_error"):
        yield dict(event="agent.error", info=event)
    elif event["type"] == "assistant":
        for part in event["message"]["content"]:
            if part["type"] == "text":
                yield dict(event="message", text=part["text"])
