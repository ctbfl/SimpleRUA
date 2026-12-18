"""Optional post-run storage for environments reporting on every camera frame."""
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

REPORT_KEYS = ("task", "tick", "wall_ns", "step", "moving", "success", "terminated", "reason")
CLOCK_KEYS = ("frame", "source_frame", "tick", "task_ns", "wall_ns", "paused_ns")
FORMAT = b"simple-rua.trajectory.v1"


def _records(run):
    """Join the recorder's two closed streams, preserving task time before PTS rounding."""
    result = json.loads((run / "result.json").read_text())
    if result["status"] not in ("finished", "environment_terminated"):
        raise ValueError("Cannot archive an interrupted or failed episode")
    last = None
    source = -1
    with (run / "video/frames.jsonl").open() as frames, (run / "trace/metrics.jsonl").open() as reports:
        for i, (line, data) in enumerate(zip(frames, reports, strict=True)):
            frame, report = json.loads(line), json.loads(data)
            if i == 0:
                origin = frame["mono_ns"]
            if frame["rendered"]:
                source = i
            task_ns = frame["mono_ns"] - origin - frame["paused_ns"]
            if (frame["frame"] != i or source < 0 or frame["source_frame"] != source or
                    frame["tick"] != report["tick"] or
                    frame["wall_ns"] != report["wall_ns"] or report["task"] != result["task"] or
                    frame["pts_us"] != (task_ns + 500) // 1000 or
                    frame["pts_us"] / 1e6 != report["task_s"] or
                    frame["paused_ns"] / 1e9 != report["paused_s"] or
                    (last and last["tick"] >= report["tick"])):
                raise ValueError(f"Video and evaluation disagree at frame {i}")
            yield dict(frame=i, source_frame=frame["source_frame"], task_ns=task_ns,
                       paused_ns=frame["paused_ns"], metrics=report["metrics"] or None,
                       **{k: report[k] for k in REPORT_KEYS})
            last = report
    if not last or any(result[k] != value for k, value in last.items()):
        raise ValueError("Final frame disagrees with the episode result")


def read_trajectory(path, *, reports_only=False):
    """Yield (record, original evaluation report). Replay can skip private columns."""
    import pyarrow.parquet as pq

    columns = [*REPORT_KEYS, "task_ns", "paused_ns", "metrics"] if reports_only else None
    with pq.ParquetFile(path, page_checksum_verification=True) as file:
        if (file.metadata.metadata or {}).get(b"format") != FORMAT:
            raise ValueError(f"Unknown trajectory format in {path}")
        for batch in file.iter_batches(batch_size=2048, columns=columns, use_threads=False):
            for row in batch.to_pylist():
                report = {k: row[k] for k in REPORT_KEYS}
                report.update(task_s=((row["task_ns"] + 500) // 1000) / 1e6,
                              paused_s=row["paused_ns"] / 1e9, metrics=row["metrics"] or {})
                yield row, report


def write_trajectory(run, *, extra=None, verify=None):
    """Publish a verified Parquet file. The caller owns its source logs and cleanup.

    Optional extra is an Arrow table with a matching tick column. The verifier
    receives (index, decoded row) for each staged frame and can raise to abort.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    trace = run / "trace"
    dest = trace / "trajectory.parquet"
    if dest.exists():
        raise FileExistsError(dest)
    table = pa.Table.from_pylist(list(_records(run)))
    if extra is not None:
        if not extra["tick"].equals(table["tick"]):
            raise ValueError("Private trajectory ticks differ from evaluation ticks")
        for name in extra.column_names:
            if name == "tick":
                continue
            if name in table.column_names:
                raise ValueError(f"Duplicate trajectory column {name}")
            table = table.append_column(name, extra[name])
    table = table.replace_schema_metadata({b"format": FORMAT})
    encoding = {k: "DELTA_BINARY_PACKED" for k in CLOCK_KEYS}
    with NamedTemporaryFile(dir=trace, prefix=".trajectory-", suffix=".tmp") as staged:
        pq.write_table(table, staged, compression="zstd", compression_level=3,
                       use_dictionary=["task", "reason", "step"], column_encoding=encoding,
                       write_page_checksum=True)
        staged.flush()
        os.fsync(staged.fileno())
        path = Path(staged.name)
        with (trace / "metrics.jsonl").open() as source:
            for i, ((row, report), line) in enumerate(zip(read_trajectory(path), source, strict=True)):
                if report != json.loads(line):
                    raise ValueError(f"Evaluation round trip failed at frame {i}")
                if verify is not None:
                    verify(i, row)
        os.link(path, dest)  # Atomic and never overwrite a previous archive.
    return dest
