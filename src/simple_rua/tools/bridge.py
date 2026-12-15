"""Trusted, per-episode control socket. The MCP process never imports an environment."""
import itertools
import json
import os
import socket
import socketserver
import threading
import time
from contextlib import contextmanager
from pathlib import Path

from simple_rua.environment import MOTIONS, MotionResult

from . import sandbox


@contextmanager
def endpoint(root):
    # Keep AF_UNIX paths short even when the output directory is deeply nested.
    fd = os.open(Path(root) / "trace", os.O_DIRECTORY)
    try:
        yield f"/proc/self/fd/{fd}/robot.sock"
    finally:
        os.close(fd)


def request(root, tool, **args):
    with socket.socket(socket.AF_UNIX) as s, endpoint(root) as path:
        s.settimeout(95)
        s.connect(path)
        s.sendall(json.dumps([tool, args], allow_nan=False).encode() + b"\n")
        with s.makefile("rb") as stream:
            reply = json.loads(stream.readline())
    if "error" in reply:
        raise ValueError(reply["error"])
    return reply


class Bridge:
    def __init__(self, root, env, log, shell):
        self.root, self.env, self.log = root, env, log
        self.allowed = {"observe", "get_robot_state", "view_image", *env.spec.tools}
        if env.spec.goal is not None:
            self.allowed.add("observe_goal")
        if shell:
            self.allowed.add("run")
        self.changed = threading.Condition()
        self.max_age = 3_000_000_000 // env.spec.fps
        self.latest = None
        self.closed = False
        self.ids = itertools.count(1)

    def publish(self, sample):
        with self.changed:
            if sample.rgb is not None:
                self.rgb, self.source_tick = sample.rgb, sample.tick
            self.latest = sample
            self.changed.notify_all()

    def observe(self, key, end_tick=0, step=None):
        from PIL import Image
        requested_ns = time.monotonic_ns()

        def fresh():
            return self.closed or (self.latest is not None and self.source_tick >= end_tick and
                                   time.monotonic_ns() - self.latest.mono_ns <= self.max_age)

        with self.changed:
            if not self.changed.wait_for(fresh, timeout=5):
                raise TimeoutError(f"No fresh camera frame after tick {end_tick}")
            if self.closed:
                raise RuntimeError("Episode ended")
            sample, rgb = self.latest, self.rgb
        copied_ns = time.monotonic_ns()
        name = f"step-{step:03}.png" if step else f"look-{sample.tick}.png"
        Image.fromarray(rgb).save(self.root / "obs" / name, compress_level=1)
        self.log("observation", id=key, image=name, sampled_tick=sample.tick, sampled_ns=sample.mono_ns,
                 requested_ns=requested_ns, copied_ns=copied_ns, min_tick=end_tick)
        return name, sample

    def dispatch(self, key, tool, args, meta):
        if tool not in self.allowed:
            raise ValueError(f"Tool unavailable: {tool}")
        if tool == "run":
            return dict(data=sandbox.run(self.root, args["cmd"]))
        if tool == "view_image":
            name = f"view-{key}.png"
            (self.root / "trace" / name).write_bytes(sandbox.read_image(self.root, args["path"]))
            self.log("view", id=key, image=name)
            return dict(image="trace/" + name)
        if tool == "observe_goal":
            return dict(image="obs/goal.png")
        if tool == "observe":
            name, _ = self.observe(key)
            return dict(image="obs/" + name)
        result = self.env.execute(tool, args)
        if tool not in MOTIONS:
            return dict(data=result)
        if not isinstance(result, MotionResult):
            raise TypeError(f"{tool} must return a MotionResult")
        meta["step"] = result.step
        name, sample = self.observe(key, result.end_tick, result.step)
        feedback = dict(state=sample.state, sampled_tick=sample.tick, step=result.step,
                        motion=result.motion, waypoint=result.waypoint)
        return dict(data=feedback, image="obs/" + name)

    def call(self, tool, args):
        key = next(self.ids)
        self.log("tool.begin", id=key, tool=tool, arguments=args)
        meta = {}
        try:
            answer = self.dispatch(key, tool, args, meta)
        except (ValueError, RuntimeError, OSError) as exc:
            self.log("tool.end", id=key, tool=tool, error=str(exc), **meta)
            return dict(error=str(exc))
        self.log("tool.end", id=key, tool=tool, result=answer, **meta)
        return answer

    @contextmanager
    def serve(self):
        bridge = self

        class Handler(socketserver.StreamRequestHandler):
            def handle(self):
                self.connection.settimeout(5)
                tool, args = json.loads(self.rfile.readline(1024 * 1024))
                result = bridge.call(tool, args)
                try:
                    self.wfile.write(json.dumps(result, allow_nan=False).encode() + b"\n")
                except (BrokenPipeError, ConnectionResetError):
                    bridge.log("tool.disconnected", tool=tool)

        with endpoint(self.root) as path, socketserver.UnixStreamServer(path, Handler) as server:
            thread = threading.Thread(target=server.serve_forever, args=(.03,), daemon=True)
            thread.start()
            try:
                yield
            finally:
                with self.changed:
                    self.closed = True
                    self.changed.notify_all()
                server.shutdown()
                thread.join()
                Path(path).unlink()
