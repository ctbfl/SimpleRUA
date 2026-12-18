"""Public boundary between a trusted environment and one SimpleRUA episode.

Create a fresh environment for each episode. Only task instructions, robot
conventions, public state, pixels and execute() responses reach the agent.
"""
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from threading import Event as StopEvent
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from numpy import ndarray

MOTIONS = ("move_j", "move_l", "move_xyzyaw", "gripper")


@dataclass(frozen=True)
class TaskSpec:
    task_id: str
    instruction: str | None
    robot: str | dict                # Public, fixed coordinates, limits and conventions
    start: "ndarray"                 # RGB uint8 H x W x 3, immutable once published
    fps: int
    goal: "ndarray | None" = None
    tools: tuple[str, ...] = (*MOTIONS, "solve_ik")
    policy: str | None = None        # Optional scripted baseline, module:function
    metadata: dict = field(default_factory=dict)  # Recording only

    def __post_init__(self):
        if not self.task_id or not isinstance(self.fps, int) or self.fps <= 0:
            raise ValueError("Expected task_id and a positive fps")
        if not (self.instruction or "").strip() and self.goal is None:
            raise ValueError("Expected an instruction or a goal image")
        unknown = set(self.tools) - {*MOTIONS, "solve_ik"}
        if unknown:
            raise ValueError(f"Unsupported robot tools: {sorted(unknown)}")
        for image in (self.start,) if self.goal is None else (self.start, self.goal):
            if image.ndim != 3 or image.shape[2] != 3 or image.dtype.name != "uint8" or not image.size:
                raise ValueError("Expected a nonempty uint8 RGB image")
        if any(n % 2 for n in self.start.shape[:2]):
            raise ValueError("Video dimensions must be even")

    def get_robot_spec(self):
        return {"description": self.robot} if isinstance(self.robot, str) else self.robot


@dataclass(frozen=True)
class Evaluation:
    """Environment-owned payload. Only terminated requests an early stop."""
    success: bool | None = None
    metrics: dict = field(default_factory=dict)
    terminated: bool = False
    reason: str | None = None

    def __post_init__(self):
        if self.success is not None and not isinstance(self.success, bool):
            raise TypeError("Environment success must be bool or None")
        if not isinstance(self.terminated, bool) or not isinstance(self.metrics, dict):
            raise TypeError("Expected a boolean terminated flag and a metrics dictionary")


@dataclass(frozen=True)
class Frame:
    tick: int
    rgb: "ndarray | None"            # None explicitly reuses the preceding RGB
    state: dict                      # Public robot measurements at this tick
    evaluation: Evaluation | None = None
    step: int = 0
    moving: bool = False
    paused_ns: int = 0               # Cumulative excluded duration on this clock
    wall_ns: int = field(default_factory=time.time_ns)
    mono_ns: int = field(default_factory=time.monotonic_ns)
    gripper_gap_m: float | None = None  # Optional replay measurement, independent of state keys


@dataclass(frozen=True)
class Event:
    kind: str
    tick: int
    data: dict = field(default_factory=dict)
    wall_ns: int = field(default_factory=time.time_ns)
    mono_ns: int = field(default_factory=time.monotonic_ns)


@dataclass(frozen=True)
class MotionResult:
    step: int
    end_tick: int
    motion: str = "completed"
    waypoint: int = 1
    detail: str = ""


class Environment(Protocol):
    spec: TaskSpec

    def stream(self, stop: StopEvent) -> Iterator[Frame | Event]:
        """Advance continuously in real time, yielding samples and timed events."""
        ...

    def execute(self, tool: str, arguments: dict) -> MotionResult | dict:
        """One blocking robot call on a separate thread while stream() advances."""
        ...

    def close(self) -> None:
        """Stop workers and release pending calls, including on agent failure."""
        ...
