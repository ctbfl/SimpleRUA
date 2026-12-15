"""Map recorded monotonic timestamps to task time, retaining wall-clock jumps."""
import bisect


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
