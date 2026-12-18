"""Export an annotated English replay without running the simulator."""
import bisect
import json
import subprocess
import sys
import tempfile
import textwrap
from datetime import datetime
from pathlib import Path

from .index import MOTIONS, fmt, prepare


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
    label(0, end, 59, 43, "SimpleRUA", 30, bold=True)
    label(0, end, 255, 44, "2×", 37, mint, bold=True)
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
        if stamps and ms >= stamps[0]:
            gap = d["gap"][bisect.bisect_right(stamps, ms)-1][1]
            if gap != previous:
                changes.append((n, gap))
                previous = gap
        if n % 5 == 0 or n == count:
            box(0, 86, max(1, round(1920*n/count)), 6, mint, n, end if n==count else min(n+5, count))
    if changes:
        label(changes[0][0], end, 878, 1035, "Finger gap", 28, grey)
        for a, b, gap in intervals(changes, end):
            label(a, b, 1168, 1036, f"{gap:.1f} mm", 33, white, mono, True, 6)

    goal = d.get("goal", True)
    if goal:
        label(0, end, 1232, 126, "Goal", 31, bold=True)
        for i, text in enumerate(textwrap.wrap(d.get("instruction", ""), 57, max_lines=3, placeholder="…")):
            label(0, end, 1232, 354+i*23, text, 21, white, mono)
    else:
        label(0, end, 1232, 126, "Task", 31, bold=True)
        for i, text in enumerate(textwrap.wrap(d["instruction"], 23, max_lines=8, placeholder="…")):
            label(0, end, 1232, 175+i*29, text, 24, white, mono)
    reports = [(index(e["ms"]), e) for e in d.get("evaluations", [])]
    for a, b, report in intervals(reports, end):
        values = [f"{k} {v}" for k, v in report["metrics"].items()]
        if report["success"] is not None:
            values.insert(0, "Success Yes" if report["success"] else "Success No")
        if report.get("reason"):
            values.append(report["reason"])
        for j, text in enumerate(textwrap.wrap("   ".join(values), 52, max_lines=2, placeholder="…")):
            label(a, b, 1232, 424+j*27, text, 23, blue, mono)
    for a, b, view in intervals([(index(v["ms"]), v) for v in d["views"]], end):
        label(a, b, 1568, 126, view["label"], 30, bold=True)
        label(a, b, 1888, 127, fmt(view["ms"]), 27, grey, mono, False, 6)
    agent_y = 442 if goal and not d.get("instruction") and not reports else 493
    label(0, end, 1232, agent_y, "Agent", 35, mint, bold=True)
    label(0, end, 1360, agent_y+1, "Public updates", 26, grey)
    notes = [(0, None)] + [(index(n["ms"]), n) for n in d["notes"]]
    for a, b, note in intervals(notes, end):
        if note is None:
            label(a, b, 1232, agent_y+44, "Waiting for the first update…", 28, grey)
            continue
        label(a, b, 1888, agent_y, fmt(note["ms"]), 29, mint, mono, False, 6)
        body = " ".join(note["text"].split())
        wrapped = textwrap.wrap(body, width=48, max_lines=5, placeholder="…")
        for j, s in enumerate(wrapped):
            label(a, b, 1232, agent_y+39+j*30, s, 25, white, mono)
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
        label(max(a,done), min(count,b), 1888, 714, "Waiting for Agent", 25, grey, align=6)
        for j, call in enumerate(reversed(calls[max(0,i-6):i])):
            name, y = call["name"], 776+j*51
            color = amber if name in MOTIONS or name == "execute" else blue if name == "solve_ik" else mint
            label(a, b, 1232, y, fmt(call["ms"]), 27, white if j==0 else grey, mono)
            label(a, b, 1374, y, name[:16], 28, color, mono, j==0)
            detail = f"Motion #{call['step']}" if "step" in call else call["detail"]
            if len(call.get("steps", [])) > 1:
                detail = f"Motions #{call['steps'][0]}–{call['step']}"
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
    goal = d.get("goal", True)
    height = 180 if goal and d.get("instruction") else 240

    def scale(source, name):
        subprocess.run(["ffmpeg", "-v", "error", "-i", source, "-vf",
                        f"scale=320:{height}:force_original_aspect_ratio=decrease:flags=lanczos,"
                        f"pad=320:{height}:(ow-iw)/2:(oh-ih)/2:color=0x09131E,setsar=1",
                        "-pix_fmt", "rgb24", "-frames:v", "1", tmp / name], check=True)

    if goal:
        scale(run / "obs/goal.png", "goal.png")
    with (tmp / "images.ffconcat").open("w") as f:
        print("ffconcat version 1.0", file=f)
        views = [((v["ms"] * d["fps"] + 999) // 1000, v["file"]) for v in d["views"]]
        for a, b, name in intervals(views, end):
            source = run / "video/replay" if name.startswith("view-") else run / "obs"
            scale(source / name, f"{a}.png")
            print(f"file {a}.png\noption framerate {fps}\nduration {(b-a)/fps:.9f}", file=f)

    inputs = ["-i", run / "video/scene.mp4"]
    if goal:
        inputs.extend(["-i", "goal.png"])
    inputs.extend(["-safe", "0", "-f", "concat", "-i", "images.ffconcat"])
    refs = "[page][1:v]overlay=1232:156[ref];[ref][2:v]" if goal else "[page][1:v]"
    graph = (f"[0:v]settb=1/1000000,setpts=(PTS-STARTPTS)/2,fps={fps}:round=near,"
             f"tpad=stop_mode=clone:stop=-1,trim=end_frame={end},"
             "scale=1200:900:force_original_aspect_ratio=decrease:flags=lanczos:out_color_matrix=bt709,"
             "setsar=1,pad=1200:900:(ow-iw)/2:(oh-ih)/2:color=0x101B28,"
             "pad=1920:1080:0:92:color=0x101B28[page];"
             f"{refs}overlay=1568:156,"
             "ass=overlay.ass[out]")
    hw = Path("/dev/nvidia0").exists() and "h264_nvenc" in subprocess.check_output(
        ["ffmpeg", "-hide_banner", "-encoders"], text=True)
    encoder = (["h264_nvenc", "-preset", "p5", "-rc", "vbr", "-cq", "16", "-b:v", "0"] if hw else
               ["libx264", "-preset", "veryfast", "-crf", "17"])
    subprocess.run(["ffmpeg", "-v", "error", "-filter_complex_threads", "6", *inputs, "-filter_complex", graph, "-map", "[out]",
                    "-c:v", *encoder, "-pix_fmt", "yuv420p", "-g", str(2 * fps), "-colorspace", "bt709",
                    "-movflags", "+faststart", "2x.mp4"], cwd=tmp, check=True)
    (tmp / "2x.mp4").replace(dest / "2x.mp4")


def build(run, *, require_mp4=True, show_context=True):
    run = run.resolve()
    dest = run / "video/replay"
    dest.mkdir(exist_ok=True)
    print(f"Building replay for {run}", flush=True)
    with tempfile.TemporaryDirectory(dir=dest) as folder:
        tmp = Path(folder)
        data = prepare(run, tmp)
        for asset in tmp.glob("view-*.png"):
            asset.replace(dest / asset.name)
        (tmp / "index.json").write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")))
        (tmp / "index.json").replace(dest / "index.json")
        # A failed optional encode must leave the web replay and any prior MP4 intact.
        error = dest / "export-error.txt"
        try:
            # Keep instructions and scores in the replay index even when hidden in the video.
            video = data if show_context else dict(data, instruction="", evaluations=[])
            export(run, tmp, video)
            (tmp / "2x.mp4").replace(dest / "2x.mp4")
        except (OSError, subprocess.CalledProcessError, RuntimeError) as exc:
            error.write_text(f"{type(exc).__name__}: {exc}\n")
            if require_mp4:
                raise
            print(f"2× MP4 export failed for {run}: {exc}. Web replay is available.", file=sys.stderr)
            return
        error.unlink(missing_ok=True)
    print(dest / "2x.mp4", flush=True)
