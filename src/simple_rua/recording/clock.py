"""Map recorded monotonic timestamps to task time, retaining wall-clock jumps."""
import bisect


def task_clock(events, zero):
    """Map both endpoints and everything inside each pause to one task instant."""
    starts, ends, excluded = [], [], [0]
    pauses = []
    for e in events:
        if e.get("source") not in (None, "environment", "panda"):
            continue
        kind, _, action = e["event"].rpartition(".")
        if not kind:
            continue
        active = len(starts) != len(ends)
        if action == "pause":
            if active:
                raise ValueError(f"Nested {kind} pause")
            data = e.get("data", e)  # Older camera traces have flat fields.
            starts.append(e["mono_ns"])
            pauses.append(dict(ms=round((starts[-1] - zero - excluded[-1]) / 1e6),
                               kind=kind, tick=e["tick"], wall=e["wall_ns"] // 1_000_000,
                               **{k: data[k] for k in ("reason", "pending") if k in data}))
        elif action == "resume" or (active and kind == pauses[-1]["kind"] and action in ("stop", "timeout")):
            if not active or pauses[-1]["kind"] != kind or pauses[-1]["tick"] != e["tick"]:
                raise ValueError(f"Unmatched {e['event']} at tick {e['tick']}")
            ends.append(e["mono_ns"])
            elapsed = ends[-1] - starts[-1]
            excluded.append(excluded[-1] + elapsed)
            pauses[-1].update(after=e["wall_ns"] // 1_000_000, duration_ms=elapsed / 1e6,
                              outcome=action)
    if len(starts) != len(ends):
        raise ValueError(f"Unclosed {pauses[-1]['kind']} pause")

    def task_ns(mono_ns):
        count = bisect.bisect_right(starts, mono_ns)
        if count:
            mono_ns = max(mono_ns, ends[count-1])
        return max(0, mono_ns - zero - excluded[count])

    return task_ns, pauses
