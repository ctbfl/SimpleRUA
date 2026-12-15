"""Build an English 2x replay from a recorded run or serve the local replay library."""
import argparse
import base64
import bisect
from datetime import datetime
import json
from pathlib import Path
import re
from statistics import median, quantiles
import subprocess
import tempfile
import textwrap

ROOT = Path(__file__).resolve().parent
MOTIONS = {"move_j", "move_l", "move_xyzyaw", "gripper", "move_eef", "move_joint"}


def rows(path):
    with path.open() as source:
        for line in source:
            yield json.loads(line)


def fmt(ms):
    cs = (ms + 5) // 10
    return f"{cs//6000:02}:{cs//100%60:02}.{cs%100:02}"


def describe(name, args):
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
            "get_robot_state": "Read arm state", "move_joint": "Set joint angles"}.get(name, "")


def frames(run):
    """Read the measured video timeline. Older recordings kept joint data separately."""
    probe = subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "packet=pts_time",
        "-of", "csv=p=0", run / "video/scene.mp4"], text=True)
    old = rows(run / "trace/frames.jsonl")
    result = []
    for i, (stamp, sample) in enumerate(zip(probe.splitlines(), rows(run / "video/frames.jsonl"), strict=True)):
        pts = sample["pts_us"]
        if (sample["frame"] != i or abs(round(float(stamp)*1e6) - pts) > 1 or
                (i and pts <= result[-1]["pts_us"]) or (not i and pts != 0)):
            raise ValueError(f"Video index mismatch at frame {i}")
        if "source_frame" in sample:
            source = i if sample["rendered"] else (result[-1]["source_frame"] if i else -1)
            if source < 0 or source != sample["source_frame"]:
                raise ValueError(f"Invalid pixel source at frame {i}")
        if "gap_mm" not in sample:
            state = next(old)
            if state["mono_ns"] != sample["mono_ns"]:
                raise ValueError(f"Joint sample mismatch at frame {i}")
            sample["gap_mm"] = sum(state["q"][7:])*1000
        result.append(sample)
    if not result:
        raise ValueError("Empty frame index")
    return result


def task_clock(events, zero):
    """Map both endpoints and everything inside each pause to one task instant."""
    starts, ends, excluded = [], [], [0]
    pauses = []
    for e in events:
        if e["event"] == "camera.pause":
            if len(starts) != len(ends):
                raise ValueError("Nested camera pause")
            starts.append(e["mono_ns"])
            pauses.append(dict(ms=round((starts[-1] - zero - excluded[-1]) / 1e6),
                               tick=e["tick"], pending=e["pending"], wall=e["wall_ns"] // 1_000_000))
        elif e["event"] in ("camera.resume", "camera.stop", "camera.timeout"):
            if len(starts) == len(ends) or pauses[-1]["tick"] != e["tick"]:
                raise ValueError(f"Unmatched camera pause at tick {e['tick']}")
            ends.append(e["mono_ns"])
            elapsed = ends[-1] - starts[-1]
            excluded.append(excluded[-1] + elapsed)
            pauses[-1].update(after=e["wall_ns"] // 1_000_000, duration_ms=elapsed / 1e6,
                              outcome=e["event"].split(".")[1])
    if len(starts) != len(ends):
        raise ValueError("Unclosed camera pause")

    def task_ns(mono_ns):
        count = bisect.bisect_right(starts, mono_ns)
        if count:
            mono_ns = max(mono_ns, ends[count-1])
        return max(0, mono_ns - zero - excluded[count])

    return task_ns, pauses


def prepare(run, dest):
    trace = run / "trace"
    samples = frames(run)
    zero = samples[0]["mono_ns"]
    start = samples[0]["wall_ns"] // 1_000_000
    status = json.loads((trace / "exit.json").read_text())
    events = list(rows(trace / "panda.jsonl"))
    task_ns, pauses = task_clock(events, zero)
    for sample in samples:
        if (task_ns(sample["mono_ns"]) + 500) // 1000 != sample["pts_us"]:
            raise ValueError(f"Task clock disagrees with video at frame {sample['frame']}")
    completed = {e["tick"]: e["step"] for e in events if e["event"] == "motion.end"}
    archive = iter([e["image"] for e in events if e["event"] == "view"])
    calls, notes, by_id, motions = [], [], {}, []
    views = [dict(ms=0, label="Start", file="start.png")]
    for row in rows(trace / "codex.jsonl"):
        ev = row["event"]
        item = ev.get("item", {})
        ms = round(task_ns(row["mono_ns"]) / 1e6)
        kind = ev["type"]
        meta = dict(mono_ns=row["mono_ns"], wall_ns=row["wall_ns"], source="codex", event=kind)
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

    # Codex timestamps reflect receipt on stdout, which can lag the physical start.
    # Before callbacks carried step numbers the server executed one motion at a time.
    indexed = {c["step"]: c for c in calls if "step" in c}
    unnumbered = iter(c for c in calls if c["name"] in MOTIONS and "step" not in c and not c.get("failed"))
    events.sort(key=lambda e: e["mono_ns"])
    for seq, e in enumerate(events):
        e.setdefault("source", "panda")
        ms = round(task_ns(e["mono_ns"]) / 1e6)
        e.update(t_ms=ms, seq=seq)
        if e["event"] == "motion.begin":
            step = e["step"]
            call = indexed.get(step) or next(unnumbered, None)
            if call is None or step != len(motions) + 1:
                raise ValueError(f"Cannot match motion #{step} to a tool call")
            call["step"] = step
            points = e.get("points")
            motions.append(dict(ms=ms, step=step, name=call["name"], target=call["detail"]))
        if e["event"] == "motion.waypoint":
            if not motions or motions[-1]["step"] != e["step"]:
                raise ValueError(f"Unmatched waypoint at step {e['step']}")
            m = motions[-1]
            if m["name"] == "gripper":
                continue
            segments = m.setdefault("segments", [])
            if not points or e["index"] != len(segments) + 1 or e["index"] > len(points):
                raise ValueError(f"Invalid waypoint index at step {e['step']}")
            label = f"{e['index']}/{len(points)}"
            if m["name"] != "move_j":
                point = points[e["index"]-1]
                label += "  " + " ".join(f"{float(v)*1000:.0f}" for v in point[:3]) + " mm"
                if m["name"] == "move_xyzyaw":
                    label += f" {float(point[3]):g}°"
            segments.append(dict(ms=segments[-1]["end"] if segments else m["ms"], end=ms, target=label))
        if e["event"] == "motion.end":
            if not motions or motions[-1]["step"] != e["step"]:
                raise ValueError(f"Unmatched motion end #{e['step']}")
            motions[-1].update(end=ms, status=e["measured"]["motion"])
        if e["event"] == "observation" and e["image"].startswith("look-"):
            views.append(dict(ms=ms, label="Observation", file=e["image"]))
    if notes and status.get("code") == 0:
        notes[-1]["final"] = True
    if not (trace / "events.jsonl").exists():
        with (dest / "events.jsonl").open("x") as log:
            for e in events:
                print(json.dumps(e, ensure_ascii=False), file=log)
        (dest / "events.jsonl").replace(trace / "events.jsonl")
    views.sort(key=lambda v: v["ms"])
    fps = samples[0].get("fps", 25)  # Original 25 Hz recordings have no rate field.
    duration = max(round(samples[-1]["pts_us"]/1000 + 1000/fps), events[-1]["t_ms"])
    data = dict(run=run.name, start=start, duration=duration, fps=fps, complete=status.get("code") == 0,
                calls=calls, notes=notes, motions=motions, views=views, pauses=pauses,
                gap=[[round(s["pts_us"]/1000), max(0, round(s["gap_mm"], 1))] for s in samples])
    if "published_ns" in samples[0]:
        by_tick = {s["tick"]: s for s in samples}
        observations = [e for e in events if e["event"] == "observation"]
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
            camera_pause=stats(p["duration_ms"] * 1_000_000 for p in pauses),
            task_frame_interval=stats((b["pts_us"] - a["pts_us"]) * 1000 for a, b in zip(samples, samples[1:])),
            frame_interval=stats(b["mono_ns"] - a["mono_ns"] for a, b in zip(samples, samples[1:])),
            publish_interval=stats(b["published_ns"] - a["published_ns"] for a, b in zip(samples, samples[1:])),
            camera_publish=stats(s["published_ns"] - s["mono_ns"] for s in samples),
            image_age=stats(e["mono_ns"] - e["sampled_ns"] for e in observations),
            observe=stats(e["mono_ns"] - e["requested_ns"] for e in observations if not e["min_tick"]),
            motion_feedback=stats(e["mono_ns"] - e["requested_ns"] for e in observations if e["min_tick"]),
        )
    if "rendered" in samples[0]:
        # Use elapsed wall time here so excluding pauses cannot hide a slow renderer.
        elapsed_ns = samples[-1]["mono_ns"] - zero
        data["camera"] = dict(
            wall_hz=round((len(samples) - 1) * 1e9 / elapsed_ns, 4) if elapsed_ns else None,
            frames=len(samples), rendered=sum(s["rendered"] for s in samples),
            rt_samples=samples[0]["rt_samples"],
            over_budget=sum((s["published_ns"] - s["mono_ns"]) * fps > 1_000_000_000 for s in samples),
        )
        if "source_frame" in samples[0]:
            data["camera"]["rt_depth"] = samples[0]["rt_depth"]
            data["timing_ms"]["pixel_age"] = stats(
                e["mono_ns"] - samples[by_tick[e["sampled_tick"]]["source_frame"]]["mono_ns"]
                for e in observations
            )
    return data


def intervals(items, end):
    for i, (a, data) in enumerate(items):
        b = items[i+1][0] if i+1 < len(items) else end
        if a < b:
            yield a, b, data


def subtitles(d, path, count, end):
    """One output frame per source interval, presented at twice the camera rate."""
    fps = d["fps"]
    white, grey, mint, amber, blue = "F5F8FC", "AFC3D6", "54E5C4", "FFC477", "85BCFF"
    mono = "DejaVu Sans Mono"
    def stamp(n):
        cs = n * 100 // (2 * fps)
        return f"{cs//360000}:{cs//6000%60:02}:{cs//100%60:02}.{cs%100:02}"
    def index(ms):
        return (ms * fps + 999) // 1000
    def bgr(rgb):
        return rgb[4:] + rgb[2:4] + rgb[:2]
    lines = ["""[Script Info]
ScriptType: v4.00+
PlayResX: 1920
PlayResY: 1080
WrapStyle: 2
ScaledBorderAndShadow: yes
YCbCr Matrix: TV.709
[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Base,DejaVu Sans,30,&H00FFFFFF,&H00FFFFFF,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,0,0,4,0,0,0,1
[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text"""]
    def line(a, b, text, z=2):
        if a < b:
            lines.append(f"Dialogue: {z},{stamp(a)},{stamp(b)},Base,,0,0,0,,{text}")
    def label(a, b, x, y, text, size=30, color=white, font="DejaVu Sans", bold=False, align=4):
        safe = str(text).translate(str.maketrans({"\\":"＼", "{":"｛", "}":"｝", "\n":" ", "\r":" "}))
        line(a, b, r"{\an%d\pos(%d,%d)\fn%s\fs%d\b%d\1c&H%s&}%s" %
             (align, x, y, font, size, int(bold), bgr(color), safe))
    def box(x, y, w, h, c, a=0, b=end):
        line(a, b, r"{\an7\pos(%d,%d)\p1\1c&H%s&}m 0 0 l %d 0 %d %d 0 %d" %
             (x, y, bgr(c), w, w, h, h), 0)

    box(0, 0, 1920, 92, "09131E")
    box(0, 992, 1200, 88, "09131E")
    box(32, 27, 7, 32, mint)
    label(0, end, 59, 43, "PANDA", 38, bold=True)
    label(0, end, 222, 44, "2×", 37, mint, bold=True)
    label(0, end, 318, 44, d["run"][:30], 28, grey, mono)
    begin = datetime.fromtimestamp(d["start"]/1000).astimezone()
    label(0, end, 830, 43, begin.strftime("%Y-%m-%d"), 30, grey, mono)
    label(0, end, 1260, 43, begin.tzname(), 24, grey)
    label(0, end, 1400, 43, "Task time", 28, grey)
    label(0, end, 1700, 43, "/ "+fmt(d["duration"]), 31, grey, mono)
    box(0, 86, 1920, 6, "334659")
    previous = None
    stamps = [v[0] for v in d["gap"]]
    wall_points = [(0, d["start"])] + [(p["ms"], p["after"]) for p in d["pauses"]]
    jump = 0
    changes = []
    for n in range(count+1):
        ms = min(d["duration"], round(n * 1000 / fps))
        b = n+1 if n < count else end
        while jump+1 < len(wall_points) and wall_points[jump+1][0] <= ms:
            jump += 1
        at, wall_ms = wall_points[jump]
        wall = datetime.fromtimestamp((wall_ms + ms - at) / 1000)
        label(n, b, 1010, 43, wall.strftime("%H:%M:%S.%f")[:11], 39, white, mono, True)
        label(n, b, 1544, 43, fmt(ms), 34, mint, mono, True)
        gap = d["gap"][bisect.bisect_right(stamps, ms)-1][1]
        if gap != previous:
            changes.append((n, gap))
            previous = gap
        if n % 5 == 0 or n == count:
            box(0, 86, max(1, round(1920*n/count)), 6, mint, n, end if n==count else min(n+5, count))
    label(0, end, 878, 1035, "Finger gap", 28, grey)
    for a, b, gap in intervals(changes, end):
        label(a, b, 1168, 1036, f"{gap:.1f} mm", 33, white, mono, True, 6)

    label(0, end, 1232, 126, "Goal", 31, bold=True)
    for a, b, view in intervals([(index(v["ms"]), v) for v in d["views"]], end):
        label(a, b, 1568, 126, view["label"], 30, bold=True)
        label(a, b, 1888, 127, fmt(view["ms"]), 27, grey, mono, False, 6)
    label(0, end, 1232, 450, "Codex", 35, mint, bold=True)
    label(0, end, 1360, 451, "Public updates", 26, grey)
    notes = [(0, None)] + [(index(n["ms"]), n) for n in d["notes"]]
    for a, b, note in intervals(notes, end):
        if note is None:
            label(a, b, 1232, 520, "Waiting for the first update…", 28, grey)
            continue
        label(a, b, 1888, 450, fmt(note["ms"]), 29, mint, mono, False, 6)
        body = " ".join(note["text"].split())
        wrapped = textwrap.wrap(body, width=48, max_lines=6, placeholder="…")
        for j, s in enumerate(wrapped):
            label(a, b, 1232, 494+j*31, s, 25, white, mono)
    box(1232, 678, 656, 2, "324254")
    label(0, end, 1232, 714, "Tool calls", 30, bold=True)
    box(1216, 752, 688, 49, "20394A")
    box(1216, 752, 5, 49, mint)
    calls = d["calls"]
    steps = [(0, 0)] + [(index(e["ms"]), i+1) for i, e in enumerate(calls)]
    for a, b, i in intervals(steps, end):
        label(a, b, 1394, 714, f"{i} / {len(calls)}", 28, grey, mono)
        c = calls[i-1] if i else {}
        done = min(count, index(c.get("done", d["duration"] if i else 0)))
        label(a, min(done,b), 1888, 714, "Running tool", 25, amber, align=6)
        label(max(a,done), min(count,b), 1888, 714, "Waiting for Codex", 25, grey, align=6)
        for j, call in enumerate(reversed(calls[max(0,i-6):i])):
            name, y = call["name"], 776+j*51
            color = amber if name in MOTIONS else blue if name == "solve_ik" else mint
            label(a, b, 1232, y, fmt(call["ms"]), 27, white if j==0 else grey, mono)
            label(a, b, 1374, y, name[:16], 28, color, mono, j==0)
            detail = f"Motion #{call['step']}" if "step" in call else call["detail"]
            if call.get("failed") and a >= index(call["done"]):
                detail = "Failed"
            label(a, b, 1888, y, detail[:25], 24, white if j==0 else grey, mono, False, 6)
    label(count, end, 1888, 714, "Finished" if d["complete"] else "Interrupted", 26, amber, align=6)
    for a, b, m in intervals([(index(m["ms"]), m) for m in d["motions"]], end):
        stop = min(b, index(m.get("end", d["duration"])))
        label(a, b, 32, 1036, f"#{m['step']:02}  {m['name']}", 30, white, mono, True)
        label(a, stop, 304, 1036, "Moving", 28, amber)
        label(stop, b, 304, 1036, m.get("status", "Interrupted").capitalize(), 26, mint)
        targets = [(index(s["ms"]), s["target"]) for s in m.get("segments", [m])]
        for start, finish, text in intervals(targets, b):
            label(start, finish, 830, 1036, text[:28], 25, white, mono, False, 6)
    path.write_text("\n".join(lines)+"\n")


def export(run, dest, d):
    tmp = dest / "encode"
    tmp.mkdir()
    fps = 2 * d["fps"]
    count = (d["duration"] * d["fps"] + 999) // 1000
    end = count + 5 * fps
    subtitles(d, tmp / "overlay.ass", count, end)

    def scale(source, name):
        subprocess.run(["ffmpeg", "-v", "error", "-i", source, "-vf",
                        "scale=320:240:force_original_aspect_ratio=decrease:flags=lanczos,"
                        "pad=320:240:(ow-iw)/2:(oh-ih)/2:color=0x09131E,setsar=1",
                        "-pix_fmt", "rgb24", "-frames:v", "1", tmp / name], check=True)

    scale(run / "obs/goal.png", "goal.png")
    with (tmp / "images.ffconcat").open("w") as f:
        print("ffconcat version 1.0", file=f)
        views = [((v["ms"] * d["fps"] + 999) // 1000, v["file"]) for v in d["views"]]
        for a, b, name in intervals(views, end):
            source = dest if name.startswith("view-") else run / "obs"
            scale(source / name, f"{a}.png")
            print(f"file {a}.png\noption framerate {fps}\nduration {(b-a)/fps:.9f}", file=f)

    graph = (f"[0:v]settb=1/1000000,setpts=(PTS-STARTPTS)/2,fps={fps}:round=near,"
             f"tpad=stop_mode=clone:stop=-1,trim=end_frame={end},"
             "scale=1200:900:flags=lanczos:out_color_matrix=bt709,setsar=1,"
             "pad=1920:1080:0:92:color=0x101B28[page];"
             "[page][1:v]overlay=1232:156[ref];[ref][2:v]overlay=1568:156,"
             "ass=overlay.ass[out]")
    hw = Path("/dev/nvidia0").exists() and "h264_nvenc" in subprocess.check_output(
        ["ffmpeg", "-hide_banner", "-encoders"], text=True)
    encoder = (["h264_nvenc", "-preset", "p5", "-rc", "vbr", "-cq", "16", "-b:v", "0"] if hw else
               ["libx264", "-preset", "veryfast", "-crf", "17"])
    subprocess.run(["ffmpeg", "-v", "error", "-filter_complex_threads", "6", "-i",
                    run / "video/scene.mp4", "-i", "goal.png", "-safe", "0", "-f", "concat",
                    "-i", "images.ffconcat", "-filter_complex", graph, "-map", "[out]",
                    "-c:v", *encoder, "-pix_fmt", "yuv420p", "-g", str(2 * fps), "-colorspace", "bt709",
                    "-movflags", "+faststart", "2x.mp4"], cwd=tmp, check=True)
    (tmp / "2x.mp4").replace(dest / "2x.mp4")


def build(run):
    run = run.resolve()
    dest = run / "video/replay"
    dest.mkdir(exist_ok=True)
    print(f"Building replay for {run}", flush=True)
    with tempfile.TemporaryDirectory(dir=dest) as folder:
        tmp = Path(folder)
        data = prepare(run, tmp)
        export(run, tmp, data)
        for asset in tmp.glob("view-*.png"):
            asset.replace(dest / asset.name)
        (tmp / "2x.mp4").replace(dest / "2x.mp4")
        (tmp / "index.json").write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")))
        (tmp / "index.json").replace(dest / "index.json")
    print(dest / "2x.mp4", flush=True)


def serve(port):
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from urllib.parse import urlsplit

    library = ROOT / "output"

    def albums():
        return sorted((p for p in library.iterdir() if re.fullmatch(r"[\w-]+", p.name)
                       and not p.is_symlink() and (p / "video/replay/index.json").is_file()),
                      reverse=True)

    class Player(BaseHTTPRequestHandler):
        def do_HEAD(self):
            self.do_GET(head=True)

        def do_GET(self, head=False):
            path = urlsplit(self.path).path
            if self.headers.get("Host", "").split(":")[0] not in {"localhost", "127.0.0.1"}:
                return self.send_error(403)
            if path == "/runs":
                data = json.dumps([p.name for p in albums()]).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                if not head:
                    self.wfile.write(data)
                return
            if path == "/":
                file = ROOT / "replay.html"
            else:
                run, _, name = path[1:].partition("/")
                base = library / run
                if base not in albums():
                    return self.send_error(404)
                if name == "scene.mp4":
                    file = base / "video" / name
                elif re.fullmatch(r"(start|goal|look-\d+)\.png", name):
                    file = base / "obs" / name
                elif re.fullmatch(r"index\.json|2x\.mp4|view-\d+\.png", name):
                    file = base / "video/replay" / name
                else:
                    return self.send_error(404)
                if file.resolve() != file or not file.is_file():
                    return self.send_error(404)

            mime = {".html": "text/html; charset=utf-8", ".json": "application/json",
                    ".png": "image/png", ".mp4": "video/mp4"}
            with file.open("rb") as f:
                size = f.seek(0, 2)
                lo, hi = 0, size-1
                partial = self.headers.get("Range")
                if partial:
                    m = re.fullmatch(r"bytes=(\d*)-(\d*)", partial)
                    if not m or not any(m.groups()):
                        return self.send_error(416)
                    a, b = m.groups()
                    lo = int(a) if a else max(0, size-int(b))
                    hi = min(int(b), hi) if a and b else hi
                    if lo > hi:
                        return self.send_error(416)
                self.send_response(206 if partial else 200)
                if partial:
                    self.send_header("Content-Range", f"bytes {lo}-{hi}/{size}")
                self.send_header("Content-Type", mime[file.suffix])
                self.send_header("Content-Length", str(hi-lo+1))
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("X-Content-Type-Options", "nosniff")
                self.send_header("Cross-Origin-Resource-Policy", "same-origin")
                self.end_headers()
                if not head:
                    f.seek(lo)
                    try:
                        while f.tell() <= hi:
                            self.wfile.write(f.read(min(hi+1-f.tell(), 256*1024)))
                    except (BrokenPipeError, ConnectionResetError):
                        return  # The browser cancelled this range during a seek.

    with ThreadingHTTPServer(("127.0.0.1", port), Player) as server:
        print(f"http://127.0.0.1:{server.server_port}/", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("build").add_argument("run", type=Path)
    commands.add_parser("serve").add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    if args.command == "serve":
        serve(args.port)
    else:
        build(args.run)
