"""Supervise one environment, one agent session and their shared timeline."""
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from datetime import datetime
from pathlib import Path

from . import PACKAGE
from .agents.codex import codex_command
from .environment import Environment, Event
from .recording.capture import Recorder, write_line
from .tools import sandbox
from .tools.bridge import Bridge


def new_folder(output, label):
    slug = re.sub(r"[^\w-]", "-", label)
    out = Path(output).resolve() / (datetime.now().strftime("%y%m%d-%H%M%S-") + slug)
    out.mkdir(parents=True, mode=0o700)
    return out


def save_images(spec, dest, keys=("start", "goal")):
    from PIL import Image
    for key in keys:
        image = getattr(spec, key)
        if image is not None:
            path = dest / f"{key}.png"
            Image.fromarray(image).save(path)
            print(path, flush=True)


def collect(proc, trace, agent, log):
    name = "codex.jsonl" if agent == "codex" else "agent.jsonl"
    with (trace / name).open("x") as stream:
        for line in proc.stdout:
            event = json.loads(line)
            stamp = dict(wall_ns=time.time_ns(), mono_ns=time.monotonic_ns())
            write_line(stream, dict(**stamp, event=event))
            item = event.get("item", {})
            if event["type"] == "message":
                log("message", source=agent, text=event["text"], **stamp)
            elif event["type"] == "item.completed" and item.get("type") == "agent_message":
                log("message", source=agent, text=item["text"], phase=item.get("phase"), **stamp)
            elif event["type"] in {"error", "turn.failed"}:
                log("agent.error", source=agent, info=event, **stamp)
                print(event, file=sys.stderr)
    return proc.wait()


def stop_agent(proc, cleanup):
    if proc.poll() is None:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            proc.wait()
    # An MCP caller can still be waiting for a cancelled motion.
    cleanup.close()
    try:
        proc.wait(timeout=3)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()


def source_path():
    return os.pathsep.join(filter(None, [str(PACKAGE.parent), os.environ.get("PYTHONPATH")]))


@contextmanager
def termination(stop):
    """Let the CLI drain the encoder and close the episode on SIGINT or SIGTERM."""
    received = []
    previous = {}

    def interrupt(signum, frame):
        received.append(signum)
        stop.set()

    if threading.current_thread() is threading.main_thread():
        for signum in (signal.SIGTERM, signal.SIGINT):
            previous[signum] = signal.signal(signum, interrupt)
    try:
        yield received
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler)


def supervise(out, env, agent, policy, model, effort, cleanup):
    spec, trace = env.spec, out / "trace"
    stop, lock = threading.Event(), threading.Lock()
    proc = None
    status = "finished"

    def log(event, *, source="tools", wall_ns=None, mono_ns=None, **fields):
        with lock:
            write_line(events, dict(event=event, source=source, wall_ns=wall_ns or time.time_ns(),
                                    mono_ns=mono_ns or time.monotonic_ns(), **fields))
        if source == "tools" and event == "tool.begin":
            print(f"  robot.{fields['tool']}", flush=True)
        elif source == agent and event == "message":
            print(fields["text"], flush=True)

    bridge = Bridge(out, env, log, shell=agent == "codex")
    if agent == "scripted":
        policy = policy or spec.policy
        if not policy:
            raise ValueError("No scripted policy for this task. Use --agent codex or --policy module:function")
        cmd = [sys.executable, "-uB", "-m", "simple_rua.agents.scripted", str(out), policy, *sorted(bridge.allowed)]
    elif agent == "codex":
        sandbox.check(out)
    else:
        raise ValueError(f"Unknown agent {agent!r}")
    invocation = dict(format=3, agent=agent, model=model, effort=effort, start_ns=time.time_ns(),
                      environment=f"{type(env).__module__}:{type(env).__qualname__}", task=spec.task_id,
                      instruction=spec.instruction or "", robot=spec.get_robot_spec(), tools=sorted(bridge.allowed),
                      goal=spec.goal is not None, metadata=spec.metadata)
    with (trace / "session.jsonl").open("x") as events, (trace / "stderr.log").open("x") as err, \
            Recorder(out, spec) as recorder, ThreadPoolExecutor(1) as pool, termination(stop) as signals, \
            bridge.serve():
        try:
            for sample in env.stream(stop):
                if isinstance(sample, Event):
                    log(sample.kind, tick=sample.tick, source="environment", mono_ns=sample.mono_ns,
                        wall_ns=sample.wall_ns, data=sample.data)
                    continue
                recorder.append(sample, bridge.publish)
                if proc is None:
                    initial = bridge.observe(0, initial=sample)["data"]
                    if agent == "codex":
                        cmd = codex_command(out, spec, bridge.allowed, initial, model, effort)
                    invocation.update(argv=cmd, initial_observation=initial)
                    (trace / "invocation.json").write_text(json.dumps(invocation, indent=2, allow_nan=False))
                if sample.evaluation and sample.evaluation.terminated:
                    status = "environment_terminated"
                    stop.set()
                    break
                if proc is None and not stop.is_set():
                    log("agent.start", source=agent)
                    proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=err,
                                            cwd=out / "work" if agent == "codex" else None,
                                            start_new_session=True, text=True, env=dict(
                                                os.environ, TMPDIR=str(out), PYTHONPATH=source_path()))
                    future = pool.submit(collect, proc, trace, agent, log)
                    future.add_done_callback(lambda _: stop.set())
            if not stop.is_set():
                raise RuntimeError("Environment stream ended without termination or agent exit")
        finally:
            stop.set()
            if proc is not None:
                stop_agent(proc, cleanup)
                try:
                    code = future.result()
                finally:
                    proc.stdout.close()
            else:
                code = None
        if signals:
            status = "interrupted"
            log("interrupt", source="runner", signal=signals[0])
        elif code and status == "finished":
            status = "agent_error"
        log("agent.exit", source=agent, code=code, status=status)
        (trace / "exit.json").write_text(json.dumps(dict(wall_ns=time.time_ns(), code=code, status=status)))
        return recorder.finish(status, code)


def run_episode(env: Environment, *, output=Path("output"), agent="scripted", policy=None,
                model=None, effort=None, run_dir=None):
    """Run a freshly constructed environment. Return the completed run folder."""
    with ExitStack() as cleanup:
        cleanup.callback(env.close)
        out = run_dir or new_folder(output, env.spec.task_id)
        for name in ("work", "obs", "trace", "video"):
            (out / name).mkdir(mode=0o700)
        save_images(env.spec, out / "obs", keys=("goal",))
        result = supervise(out, env, agent, policy, model, effort, cleanup)
    from .replay.export import build
    build(out, require_mp4=False)
    if result["status"] == "agent_error":
        raise RuntimeError(f"Agent exited with {result['exit_code']}. See {out / 'trace/stderr.log'}")
    if result["status"] == "interrupted":
        raise InterruptedError(f"Episode interrupted. Partial replay saved in {out}")
    return out


def launch_detached(out, argv):
    """Run the same CLI in a user service without losing environment options."""
    unit = f"simple-rua-{out.name}"
    log = out / "runner.log"
    env = [f"--setenv={key}" for key in ("PATH", "CODEX_HOME") if key in os.environ]
    subprocess.run([
        "systemd-run", "--user", "--collect", "--quiet", f"--unit={unit}",
        f"--working-directory={Path.cwd()}", f"--setenv=PYTHONPATH={source_path()}",
        f"--property=StandardOutput=append:{log}", "--property=StandardError=inherit",
        *env, sys.executable, "-uB", "-m", "simple_rua.runner", str(out), *argv,
    ], check=True)
    print(f"{unit}.service", log, sep="\n", flush=True)


if __name__ == "__main__":
    from .cli import main
    sys.exit(main(sys.argv[2:], run_dir=Path(sys.argv[1])))
