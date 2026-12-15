"""External example. A two-link arm, three calibration pads and no goal image."""
import asyncio
import base64
import math
import time
from io import BytesIO
from queue import Empty, Queue
from threading import Event as StopEvent

import numpy as np
from PIL import Image, ImageColor, ImageDraw, ImageFont

from simple_rua.environment import Evaluation, Event, Frame, MotionResult, TaskSpec

ORIGIN, SCALE = np.array([400, 424]), 840
L1, L2 = .24, .20
COLORS = ["#2583eb", "#df8520", "#8a5bdd"]
FPS = 30


def pixel(xy):
    return tuple(np.rint(ORIGIN + xy * [SCALE, -SCALE]).astype(int))


def joint_positions(q):
    angles = np.cumsum(q)
    links = np.stack((np.cos(angles), np.sin(angles)), axis=1)
    return np.cumsum(links * [[L1], [L2]], axis=0)


class PlanarArm:
    def __init__(self, seed, timeout_s):
        self.timeout = timeout_s
        self.q = np.array([.35, 2.7])
        self.commands = Queue()
        self.closed = StopEvent()
        self.pads = np.array([[-.26, .17], [.045, .30], [.29, .20]])
        self.pads += np.random.default_rng(seed).uniform(-.02, .02, self.pads.shape)
        self.board = self.make_board()
        self.spec = TaskSpec(
            task_id="planar_calibration",
            instruction="Hold the arm tip over pads A, B and C in order. Stay within 24 mm of each centre "
                        "for at least 0.4 seconds before moving on.",
            robot="Two planar links, 0.24 m and 0.20 m. Use move_j with [shoulder, elbow] in radians. "
                  "Angles are counterclockwise from +x, elbow relative to the first link. "
                  "Shoulder limits are [-pi,pi], elbow [0,pi]. The camera is orthographic. "
                  "Base pixel (400,424), 840 pixels per metre, +x right and +y up. "
                  "The gridded workspace is marked every 50 mm.",
            start=self.draw(), fps=FPS, tools=("move_j",), policy=f"{__name__}:calibrate",
            metadata=dict(seed=seed, timeout_s=timeout_s))
        self.index = 0
        self.since = None

    def make_board(self):
        board = Image.new("RGB", (800, 480), "#eef3f7")
        pen = ImageDraw.Draw(board)
        for x in range(22, 800, 42):
            pen.line((x, 0, x, 480), fill="#d6e1e9")
        for y in range(4, 480, 42):
            pen.line((0, y, 800, y), fill="#d6e1e9")
        pen.line((0, 424, 800, 424), fill="#a2b6c5", width=2)
        pen.line((400, 0, 400, 480), fill="#a2b6c5", width=2)
        title = ImageFont.load_default(size=20)
        pen.text((24, 18), "PLANAR ARM    /    A    B    C", fill="#264156", font=title)
        for pad, color, label in zip(self.pads, COLORS, "ABC", strict=True):
            x, y = pixel(pad)
            pen.ellipse((x-25, y-25, x+25, y+25), fill="white", outline=color, width=2)
            pen.ellipse((x-20, y-20, x+20, y+20), fill=color)
            pen.text((x, y), label, fill="white", font=title, anchor="mm")
        return board

    def draw(self):
        board = self.board.copy()
        pen = ImageDraw.Draw(board)
        base = tuple(ORIGIN)
        elbow, tip = map(pixel, joint_positions(self.q))
        for start, end, width in [(base, elbow, 32), (elbow, tip, 22)]:
            pen.line((start, end), fill="#223c52", width=width)
            pen.line((start, end), fill="#7893a8", width=width-10)
        for (x, y), r in [(base, 25), (elbow, 18), (tip, 10)]:
            pen.ellipse((x-r, y-r, x+r, y+r), fill="#223c52")
            pen.ellipse((x-r+5, y-r+5, x+r-5, y+r-5), fill="#e7f1f8")
        return np.asarray(board)

    def measure(self):
        return dict(joints=self.q.tolist(), xyz=[*joint_positions(self.q)[1].tolist(), 0.],
                    joint_limits=[[-math.pi, math.pi], [0, math.pi]])

    def evaluate(self, seconds):
        # Entering the next pad early earns nothing. Leaving resets the hold.
        if self.index < len(self.pads):
            distance = np.linalg.norm(joint_positions(self.q)[1] - self.pads[self.index])
            if distance > .024:
                self.since = None
            elif self.since is None:
                self.since = seconds
            elif seconds - self.since >= .4:
                self.index += 1
                self.since = None
        dwell = 0 if self.since is None else round(seconds - self.since, 2)
        expired = self.timeout is not None and seconds >= self.timeout
        return Evaluation(success=self.index == 3, metrics=dict(score=10*self.index, pads=self.index, dwell_s=dwell),
                          terminated=expired, reason="Time limit" if expired else None)

    def execute(self, tool, arguments):
        if tool == "get_robot_state":
            return self.measure()
        if tool != "move_j":
            raise ValueError(f"Unsupported tool {tool}")
        points = np.asarray(arguments["points"], dtype=float)
        if (points.ndim != 2 or len(points) == 0 or points.shape[1] != 2 or
                not np.isfinite(points).all() or (np.abs(points) > math.pi).any() or (points[:, 1] < 0).any()):
            raise ValueError("Expected [shoulder, elbow] rows in [-pi,pi] and [0,pi]")
        if len(points) > 10:
            raise ValueError("Use at most ten waypoints")
        response = Queue()
        self.commands.put((points, response))
        while not self.closed.is_set():
            try:
                return response.get(timeout=.1)
            except Empty:
                continue
        raise RuntimeError("Environment stopped during motion")

    def stream(self, stop):
        start = time.monotonic()
        tick = step = 0
        active = False
        while not stop.wait(max(0, start + tick/FPS - time.monotonic())):
            now = time.monotonic()
            if not active and not self.commands.empty():
                points, response = self.commands.get_nowait()
                step += 1
                yield Event("motion.begin", tick, dict(step=step, tool="move_j", points=points.tolist()))
                index, active, begin, origin = 0, True, now, self.q
            if active:
                target = points[index]
                duration = max(.3, np.max(np.abs(target - origin)) / 1.6)
                u = min(1., (now - begin) / duration)
                self.q = origin + (target - origin) * u*u*(3-2*u)
                if u >= 1:
                    index += 1
                    yield Event("motion.waypoint", tick, dict(step=step, index=index, measured=self.measure()))
                    if index == len(points):
                        active = False
                        yield Event("motion.end", tick, dict(step=step, motion="completed"))
                        response.put(MotionResult(step, tick, waypoint=index))
                    else:
                        begin, origin = now, self.q
            yield Frame(tick, self.draw(), self.measure(), self.evaluate(now-start), step, active)
            tick += 1

    def close(self):
        self.closed.set()


def make(task_id=None, *, seed=7, timeout_s=None):
    if task_id not in (None, "planar_calibration"):
        raise ValueError(f"Unknown calibration task: {task_id!r}")
    return PlanarArm(seed, timeout_s)


async def calibrate(call, update):
    """Locate all three pads in the public observation, then solve planar IK."""
    update("I will locate the three pad centres in the camera image.")
    await call("get_robot_state")
    image = (await call("observe")).content[0]
    pixels = np.asarray(Image.open(BytesIO(base64.b64decode(image.data))).convert("RGB"))
    for label, color in zip("ABC", COLORS, strict=True):
        mask = np.all(pixels == ImageColor.getrgb(color), axis=-1)
        ys, xs = np.nonzero(mask)
        if not len(xs):
            raise RuntimeError(f"Cannot see pad {label}")
        x, y = (xs.mean()-400)/840, (424-ys.mean())/840
        elbow = math.acos((x*x + y*y - L1*L1 - L2*L2) / (2*L1*L2))
        shoulder = math.atan2(y, x) - math.atan2(L2*math.sin(elbow), L1+L2*math.cos(elbow))
        update(f"Moving to {label} and holding the tip still.")
        await call("move_j", points=[[shoulder, elbow]])
        await asyncio.sleep(.55)
    await call("observe")
    update("I visited all three pads in sequence.")
