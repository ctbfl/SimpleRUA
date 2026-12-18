"""Validate recording timestamps and build a replay timeline."""
import base64
import json
import re
import subprocess
import sys
from itertools import pairwise
from statistics import median, quantiles

from simple_rua.environment import MOTIONS as ROBOT_MOTIONS
from simple_rua.recording.clock import task_clock
from simple_rua.recording.trajectory import read_trajectory

MOTIONS = {*ROBOT_MOTIONS, "move_eef", "move_joint"}  # Include archived tools.


def rows(path):
    with path.open() as source:
        for line in source:
            yield json.loads(line)


def fmt(ms):
    cs = (ms + 5) // 10
    return f"{cs//6000:02}:{cs//100%60:02}.{cs%100:02}"


def describe(name, args):
    if name == "execute":
        return " → ".join(a["tool"] for a in args["actions"])
    if name in ("move_j", "move_l", "move_xyzyaw"):
        points = args.get("points")
        if not isinstance(points, list) or not points:
            return "No waypoints"
        return f"{len(points)} waypoint" + ("s" if len(points) != 1 else "")
    if name in ("solve_ik", "move_eef") and all(k in args for k in ("x", "y", "z")):
        xyz = "  ".join(f"{args[k]*1000:g}" for k in "xyz")
        return f"{xyz} mm" + (f"   {args['yaw']:g}°" if args.get("yaw") is not None else "")
    if name == "gripper" and "width" in args:
        return f"Set gap to {args['width']*1000:g} mm"
    if name == "run":
        return "Crop image" if ".crop(" in args.get("cmd", "") else "Shell command"
    return {"view_image": "Inspect image", "observe": "Capture scene", "observe_goal": "Review goal",
            "get_robot_spec": "Read robot specifications", "get_robot_state": "Read arm state",
            "move_joint": "Set joint angles"}.get(name, "")


def packet_times(video):
    """Check actual packet timestamps even on recording hosts without the FFmpeg CLI."""
    try:
        probe = subprocess.check_output([
            "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "packet=pts_time",
            "-of", "csv=p=0", video], text=True)
    except FileNotFoundError:
        import av
        print("ffprobe unavailable. Verifying video timestamps with PyAV.", file=sys.stderr)
        with av.open(str(video)) as movie:
            for packet in movie.demux(video=0):
                if packet.size:
                    yield round(packet.pts * packet.time_base * 1_000_000)
    else:
        for stamp in probe.splitlines():
            yield round(float(stamp) * 1e6)


def frames(run):
    """Read the measured video timeline. Older recordings kept joint data separately."""
    stamps = packet_times(run / "video/scene.mp4")
    old = rows(run / "trace/frames.jsonl") if (run / "trace/frames.jsonl").is_file() else None
    result = []
    for i, (stamp, sample) in enumerate(zip(stamps, rows(run / "video/frames.jsonl"), strict=True)):
        pts = sample["pts_us"]
        if (sample["frame"] != i or abs(stamp - pts) > 1 or
                (i and pts <= result[-1]["pts_us"]) or (not i and pts != 0)):
            raise ValueError(f"Video index mismatch at frame {i}")
        if "source_frame" in sample:
            source = i if sample["rendered"] else (result[-1]["source_frame"] if i else -1)
            if source < 0 or source != sample["source_frame"]:
                raise ValueError(f"Invalid pixel source at frame {i}")
        if "gap_mm" not in sample and old is not None:
            state = next(old)
            if state["mono_ns"] != sample["mono_ns"]:
                raise ValueError(f"Joint sample mismatch at frame {i}")
            sample["gap_mm"] = sum(state["q"][7:])*1000
        result.append(sample)
    if not result:
        raise ValueError("Empty frame index")
    return result


def legacy(trace, dest, events, task_ns):
    """Read archived Codex and Panda traces. New runs log directly at the tool boundary."""
    completed = {e["tick"]: e["step"] for e in events if e["event"] == "motion.end"}
    archive = iter([e["image"] for e in events if e["event"] == "view"])
    calls, notes, by_id = [], [], {}
    views = [dict(ms=0, label="Start", file="start.png")]
    agent_log = trace / "agent.jsonl"
    source = "scripted" if agent_log.exists() else "codex"
    for row in rows(agent_log if source == "scripted" else trace / "codex.jsonl"):
        ev = row["event"]
        item = ev.get("item", {})
        ms = round(task_ns(row["mono_ns"]) / 1e6)
        kind = ev["type"]
        meta = dict(mono_ns=row["mono_ns"], wall_ns=row["wall_ns"], source=source, event=kind)
        if item.get("type") == "agent_message" and kind == "item.completed":
            notes.append(dict(ms=ms, text=item["text"], final=item.get("phase") == "final_answer"))
            meta.update(event="message", text=item["text"], phase=item.get("phase"))
        elif item.get("type") == "mcp_tool_call":
            name, key = item["tool"], item["id"]
            meta.update(id=key, tool=name, status=item["status"])
            if kind == "item.started":
                args = item["arguments"]
                meta["arguments"] = args
                call = dict(ms=ms, name=name, detail=describe(name, args))
                if name in MOTIONS or name == "solve_ik":
                    call["args"] = args
                by_id[key] = call
                calls.append(call)
            elif kind == "item.completed":
                call = by_id[key]
                call.update(done=ms, failed=item["status"] != "completed")
                if name in MOTIONS and item.get("result"):
                    first = item["result"]["content"][0]
                    text = first.get("text", "")
                    if call["failed"]:
                        # A camera timeout can follow a completed motion. The
                        # required tick is its exact end tick, not a time guess.
                        timeout = re.search(r"Camera stalled at tick \d+, need tick (\d+)$", text)
                        if timeout and int(timeout[1]) in completed:
                            call["step"] = meta["step"] = completed[int(timeout[1])]
                            meta["error"] = text
                    elif '"step"' in text:
                        call["step"] = meta["step"] = json.loads(text)["step"]
                if name == "view_image" and not call["failed"]:
                    # The agent may overwrite the same path after each view.
                    saved = next(archive, None)
                    if saved:
                        data = (trace / saved).read_bytes()
                    else:
                        content = item["result"]["content"]
                        data = next((base64.b64decode(x["data"], validate=True)
                                     for x in content if x["type"] == "image"), None)
                    if not data:
                        raise ValueError(f"Missing image for {key} at {ms} ms")
                    filename = f"view-{len(views)}.png"
                    (dest / filename).write_bytes(data)
                    views.append(dict(ms=ms, label=f"View {len(views):02}", file=filename))
        elif kind.startswith(("thread.", "turn.")) or kind == "error":
            meta["info"] = ev
        else:
            continue
        events.append(meta)
    return source, calls, notes, views


def session(trace, dest, events, task_ns):
    calls, notes, by_id = [], [], {}
    views = [dict(ms=0, label="Start", file="start.png")]
    for event in events:
        ms = round(task_ns(event["mono_ns"]) / 1e6)
        kind = event["event"]
        if event.get("source") == "environment" and kind != "motion.begin":
            continue
        if kind == "message":
            notes.append(dict(ms=ms, text=event["text"], final=event.get("phase") == "final_answer"))
        elif kind == "tool.begin":
            name, args = event["tool"], event["arguments"]
            call = dict(ms=ms, name=name, detail=describe(name, args))
            if name in MOTIONS or name in ("execute", "solve_ik"):
                call["args"] = args
            calls.append(call)
            by_id[event["id"]] = call
        elif kind == "motion.begin":
            # The control socket serializes requests. Link when motion starts
            # even if a terminal report cancels the call before its callback.
            motion = event.get("data", event)
            active = [c for c in by_id.values() if c["name"] in (motion["tool"], "execute")]
            if len(active) != 1:
                raise ValueError(f"Expected one active {motion['tool']} at step {motion['step']}")
            call = active[0]
            if call["name"] == "execute":
                steps = call.setdefault("steps", [])
                actions = call["args"]["actions"]
                if len(steps) >= len(actions) or actions[len(steps)]["tool"] != motion["tool"]:
                    raise ValueError(f"Sequence disagrees with motion at step {motion['step']}")
                steps.append(motion["step"])
            call["step"] = motion["step"]
        elif kind == "tool.end":
            call = by_id.pop(event["id"])
            call.update(done=ms, failed="error" in event)
            if "step" in event and call.get("step") != event["step"]:
                raise ValueError(f"Callback disagrees with motion at call {event['id']}")
        elif kind == "view":
            name = event["image"]
            if not re.fullmatch(r"view-\d+\.png", name):
                raise ValueError(f"Invalid view file {name!r}")
            (dest / name).write_bytes((trace / name).read_bytes())
            views.append(dict(ms=ms, label="View", file=name))
    return calls, notes, views


def evaluations(trace, samples):
    """Keep changes exactly where the environment published them."""
    timeline, previous = [], None
    by_tick = {s["tick"]: s for s in samples}
    archive = trace / "trajectory.parquet"
    if archive.is_file():
        reports = (report for _, report in read_trajectory(archive, reports_only=True))
    else:
        reports = rows(trace / "metrics.jsonl")
    for report in reports:
        sample = by_tick.get(report["tick"])
        if (not sample or report["wall_ns"] != sample["wall_ns"] or
                round(report["task_s"] * 1e6) != sample["pts_us"]):
            raise ValueError(f"Evaluation disagrees with camera at tick {report['tick']}")
        payload = {k: report[k] for k in ("success", "metrics", "terminated", "reason")}
        if payload != previous:
            timeline.append(dict(ms=round(sample["pts_us"] / 1000), **payload))
            previous = payload
    return timeline


def prepare(run, dest):
    trace = run / "trace"
    samples = frames(run)
    zero = samples[0]["mono_ns"]
    start = samples[0]["wall_ns"] // 1_000_000
    status = json.loads((trace / "exit.json").read_text())
    modern = (trace / "session.jsonl").is_file()
    events = list(rows(trace / ("session.jsonl" if modern else "panda.jsonl")))
    events.sort(key=lambda e: e["mono_ns"])
    task_ns, pauses = task_clock(events, zero)
    for sample in samples:
        if (task_ns(sample["mono_ns"]) + 500) // 1000 != sample["pts_us"]:
            raise ValueError(f"Task clock disagrees with video at frame {sample['frame']}")
    if modern:
        manifest = json.loads((trace / "invocation.json").read_text())
        source = manifest["agent"]
        calls, notes, views = session(trace, dest, events, task_ns)
    else:
        source, calls, notes, views = legacy(trace, dest, events, task_ns)
    motions, messages = [], []
    # Codex timestamps reflect receipt on stdout, which can lag the physical start.
    # Before callbacks carried step numbers the server executed one motion at a time.
    indexed = {c["step"]: c for c in calls if "step" in c}
    for call in calls:
        if "steps" in call:
            # A stall may leave a suffix of the requested actions unexecuted.
            for step, action in zip(call["steps"], call["args"]["actions"]):
                indexed[step] = dict(name=action["tool"], detail=describe(action["tool"], action))
    unnumbered = iter(c for c in calls if c["name"] in MOTIONS and "step" not in c and not c.get("failed"))
    events.sort(key=lambda e: e["mono_ns"])
    for seq, e in enumerate(events):
        e.setdefault("source", "panda")
        ms = round(task_ns(e["mono_ns"]) / 1e6)
        e.update(t_ms=ms, seq=seq)
        if e["source"] == "environment":
            # Version 2 stored these fields directly on the event.
            payload = e.get("data", e)
            if e["event"] == "message" and isinstance(payload.get("text"), str):
                messages.append(dict(ms=ms, text=payload["text"]))
            if not e["event"].startswith("motion."):
                continue
        else:
            payload = e
        if e["event"] == "motion.begin":
            step = payload["step"]
            call = indexed.get(step) or next(unnumbered, None)
            if call is None or step != len(motions) + 1:
                raise ValueError(f"Cannot match motion #{step} to a tool call")
            call["step"] = step
            points = payload.get("points")
            motions.append(dict(ms=ms, step=step, name=call["name"], target=call["detail"]))
        if e["event"] == "motion.waypoint":
            if not motions or motions[-1]["step"] != payload["step"]:
                raise ValueError(f"Unmatched waypoint at step {payload['step']}")
            m = motions[-1]
            if m["name"] == "gripper":
                continue
            segments = m.setdefault("segments", [])
            index = payload["index"]
            if not points or index != len(segments) + 1 or index > len(points):
                raise ValueError(f"Invalid waypoint index at step {payload['step']}")
            label = f"{index}/{len(points)}"
            if m["name"] != "move_j":
                point = points[index-1]
                label += "  " + " ".join(f"{float(v)*1000:.0f}" for v in point[:3]) + " mm"
                if m["name"] == "move_xyzyaw":
                    label += f" {float(point[3]):g}°"
            segments.append(dict(ms=segments[-1]["end"] if segments else m["ms"], end=ms, target=label))
        if e["event"] == "motion.end":
            if not motions or motions[-1]["step"] != payload["step"]:
                raise ValueError(f"Unmatched motion end #{payload['step']}")
            status_text = payload["motion"] if "motion" in payload else payload["measured"]["motion"]
            motions[-1].update(end=ms, status=status_text)
        if e["event"] == "observation":
            name = e["image"]
            if name.startswith("look-") or (modern and name.startswith("step-")):
                views.append(dict(ms=ms, label="Observation" if name.startswith("look-") else "Feedback", file=name))
    if notes and status.get("code") == 0:
        notes[-1]["final"] = True
    if not (trace / "events.jsonl").exists():
        with (dest / "events.jsonl").open("x") as log:
            for e in events:
                print(json.dumps(e, ensure_ascii=False), file=log)
        (dest / "events.jsonl").replace(trace / "events.jsonl")
    views.sort(key=lambda v: v["ms"])
    fps = samples[0].get("fps", 25)  # Original 25 Hz recordings have no rate field.
    # Process teardown after the final camera sample is outside the task.
    duration = round(samples[-1]["pts_us"]/1000 + 1000/fps)
    if not modern:
        duration = max(duration, events[-1]["t_ms"])
    complete = (status["status"] in {"finished", "environment_terminated"} if modern
                else status.get("code") == 0)
    data = dict(run=run.name, agent=source, start=start, duration=duration, fps=fps, complete=complete,
                calls=calls, notes=notes, messages=messages, motions=motions, views=views, pauses=pauses,
                gap=[[round(s["pts_us"]/1000), max(0, round(s["gap_mm"], 1))]
                     for s in samples if "gap_mm" in s])
    if modern:
        data.update(goal=manifest["goal"], task=manifest["task"], instruction=manifest["instruction"],
                    environment=manifest["environment"], evaluations=evaluations(trace, samples))
    result = run / "result.json"
    if result.is_file():
        data["result"] = json.loads(result.read_text())
    if "published_ns" in samples[0]:
        by_tick = {s["tick"]: s for s in samples}
        observations = [e for e in events if e["event"] == "observation" and e["source"] != "environment"]
        for e in observations:
            sample = by_tick.get(e["sampled_tick"])
            if (sample is None or sample["mono_ns"] != e["sampled_ns"]
                    or samples[sample.get("source_frame", sample["frame"])]["tick"] < e["min_tick"]):
                raise ValueError(f"Observation and recording disagree for {e['image']}")

        def stats(deltas):
            ms = [ns / 1e6 for ns in deltas]
            if not ms:
                return None
            p99 = quantiles(ms, n=100, method="inclusive")[-1] if len(ms) > 1 else ms[0]
            return dict(count=len(ms), median=round(median(ms), 2), p99=round(p99, 2), max=round(max(ms), 2))

        data["timing_ms"] = dict(
            task_pause=stats(p["duration_ms"] * 1_000_000 for p in pauses),
            camera_pause=stats(p["duration_ms"] * 1_000_000 for p in pauses if p["kind"] == "camera"),
            encoder_wait=stats(s["encoder_wait_ns"] for s in samples if "encoder_wait_ns" in s),
            task_frame_interval=stats((b["pts_us"] - a["pts_us"]) * 1000 for a, b in pairwise(samples)),
            frame_interval=stats(b["mono_ns"] - a["mono_ns"] for a, b in pairwise(samples)),
            publish_interval=stats(b["published_ns"] - a["published_ns"] for a, b in pairwise(samples)),
            camera_publish=stats(s["published_ns"] - s["mono_ns"] for s in samples),
            image_age=stats(e["mono_ns"] - e["sampled_ns"] for e in observations),
            observe=stats(e["mono_ns"] - e["requested_ns"] for e in observations
                          if not e["min_tick"] and e["image"] != "start.png"),
            motion_feedback=stats(e["mono_ns"] - e["requested_ns"] for e in observations if e["min_tick"]),
        )
    if "rendered" in samples[0]:
        # Use elapsed wall time here so excluding pauses cannot hide a slow renderer.
        elapsed_ns = samples[-1]["mono_ns"] - zero
        data["camera"] = dict(
            wall_hz=round((len(samples) - 1) * 1e9 / elapsed_ns, 4) if elapsed_ns else None,
            frames=len(samples), rendered=sum(s["rendered"] for s in samples),
            over_budget=sum((s["published_ns"] - s["mono_ns"]) * fps > 1_000_000_000 for s in samples),
        )
        metadata = samples[0].get("metadata", samples[0])
        for key in ("rt_samples", "rt_depth", "physics_hz"):
            if key in metadata:
                data["camera"][key] = metadata[key]
        if "source_frame" in samples[0]:
            data["timing_ms"]["pixel_age"] = stats(
                e["mono_ns"] - samples[by_tick[e["sampled_tick"]]["source_frame"]]["mono_ns"]
                for e in observations
            )
    return data
