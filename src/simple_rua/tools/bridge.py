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
        self.allowed = {"observe", "get_robot_spec", "view_image", *env.spec.tools}
        if callable(getattr(env, "validate_actions", None)):
            self.allowed.add("execute")
        if env.spec.goal is not None:
            self.allowed.add("observe_goal")
        if shell:
            self.allowed.add("run")
        else:
            self.allowed.add("get_robot_state")
        self.changed = threading.Condition()
        self.max_age = 3_000_000_000 // env.spec.fps
        self.latest = None
        self.closed = False
        self.ids = itertools.count(1)

    def publish(self, sample):
        # Repeated video frames have no new pixels. Keep the state that
        # belongs to the rendered image, even if physics has advanced.
        if sample.rgb is None:
            return
        with self.changed:
            self.latest = sample
            self.changed.notify_all()

    def observe(self, key, end_tick=0, step=None, *, initial=None):
        from PIL import Image
        requested_ns = time.monotonic_ns()

        def fresh():
            return self.closed or (self.latest is not None and self.latest.tick >= end_tick and
                                   time.monotonic_ns() - self.latest.mono_ns <= self.max_age)

        if initial is not None:
            sample, name = initial, "start.png"
        else:
            with self.changed:
                if not self.changed.wait_for(fresh, timeout=5):
                    raise TimeoutError(f"No fresh camera frame after tick {end_tick}")
                if self.closed:
                    raise RuntimeError("Episode ended")
                sample = self.latest
            name = f"step-{step:03}.png" if step else f"look-{key}.png"
        copied_ns = time.monotonic_ns()
        Image.fromarray(sample.rgb).save(self.root / "obs" / name, compress_level=1)
        self.log("observation", id=key, image=name, sampled_tick=sample.tick, sampled_ns=sample.mono_ns,
                 requested_ns=requested_ns, copied_ns=copied_ns, min_tick=end_tick)
        return dict(image=f"obs/{name}", data=dict(image_path=f"../obs/{name}", state=sample.state))

    def motions(self, key, actions, meta):
        last = None
        error = None
        for index, action in enumerate(actions, 1):
            name = action["tool"]
            args = {k: v for k, v in action.items() if k != "tool"}
            try:
                result = self.env.execute(name, args)
            except (ValueError, RuntimeError) as exc:
                if last is None:
                    raise
                error = f"Action {index} ({name}) failed. Earlier actions ran. No later actions ran. {exc}"
                break
            if not isinstance(result, MotionResult):
                raise TypeError(f"{name} must return a MotionResult")
            last = result
            meta.update(step=result.step, motion=result.motion, waypoint=result.waypoint)
            if result.motion != "completed":
                error = f"Action {index} ({name}) {result.motion}"
                if "points" in args:
                    target = result.waypoint
                    start = "the starting pose" if target == 1 else f"waypoint {target - 1}"
                    error += f" while moving from {start} to waypoint {target}"
                if result.detail:
                    error += f". {result.detail}"
                error += ". No later actions ran."
                break
        reply = self.observe(key, last.end_tick, last.step)
        if error:
            reply["data"]["error"] = error
            meta["error"] = error
        return reply

    def dispatch(self, key, tool, args, meta):
        if tool not in self.allowed:
            raise ValueError(f"Tool unavailable: {tool}")
        if tool == "run":
            return dict(data=sandbox.run(self.root, args["cmd"]))
        if tool == "get_robot_spec":
            return dict(data=self.env.spec.get_robot_spec())
        if tool == "view_image":
            name = f"view-{key}.png"
            (self.root / "trace" / name).write_bytes(sandbox.read_image(self.root, args["path"]))
            self.log("view", id=key, image=name)
            return dict(image="trace/" + name)
        if tool == "observe_goal":
            return dict(image="obs/goal.png", data=dict(image_path="../obs/goal.png"))
        if tool == "observe":
            return self.observe(key)
        if tool in MOTIONS:
            return self.motions(key, [dict(tool=tool, **args)], meta)
        if tool == "execute":
            actions = args["actions"]
            if not actions:
                raise ValueError("Expected at least one action")
            for i, action in enumerate(actions, 1):
                name = action["tool"]
                if name not in MOTIONS or name not in self.allowed:
                    raise ValueError(f"Action {i}: unavailable motion {name}")
            self.env.validate_actions(actions)
            return self.motions(key, actions, meta)
        return dict(data=self.env.execute(tool, args))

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
