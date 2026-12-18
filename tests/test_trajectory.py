"""The archive API is opt-in and independent of any specific robot."""
from importlib.util import find_spec
import json
from pathlib import Path
import tempfile
import unittest

from simple_rua.recording.trajectory import read_trajectory, write_trajectory
from simple_rua.replay.index import evaluations


@unittest.skipUnless(find_spec("pyarrow"), "install simple-rua[trajectory]")
class TrajectoryTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.run = Path(tmp.name)
        self.trace = self.run / "trace"
        self.trace.mkdir()
        (self.run / "video").mkdir()
        self.frames = []
        self.reports = []
        for i in range(2):
            paused = i * 200_000
            # Include a reused frame, clock pause and a half-microsecond tie.
            self.frames.append(dict(frame=i, source_frame=0, rendered=not i, pts_us=i * 33334,
                                    mono_ns=123 + i * 33333500 + paused, wall_ns=i+100,
                                    tick=i*8, paused_ns=paused))
            self.reports.append(dict(tick=i*8, wall_ns=i+100, task="toy", task_s=i*.033334,
                                     paused_s=paused/1e9, step=i, moving=bool(i), success=None,
                                     metrics={"points": i}, terminated=bool(i), reason="limit" if i else None))
        (self.run / "result.json").write_text(json.dumps(dict(self.reports[-1], status="environment_terminated")))
        for path, rows in [(self.trace/"metrics.jsonl", self.reports), (self.run/"video/frames.jsonl", self.frames)]:
            path.write_text("".join(json.dumps(r)+"\n" for r in rows))

    def test_custom_columns_and_replay(self):
        import pyarrow as pa
        before = evaluations(self.trace, self.frames)
        table = pa.table({"tick": [0, 8], "sensor": [.5, .875]})
        path = write_trajectory(self.run, extra=table)
        self.assertTrue((self.trace/"metrics.jsonl").is_file())
        with self.assertRaises(FileExistsError):
            write_trajectory(self.run)
        rows = list(read_trajectory(path))
        self.assertEqual([m for _, m in rows], self.reports)
        self.assertEqual(rows[-1][0]["sensor"], .875)
        self.assertEqual(rows[-1][0]["task_ns"], 33333500)
        (self.trace / "metrics.jsonl").unlink()
        self.assertEqual(evaluations(self.trace, self.frames), before)

    def test_reject_invalid_or_incomplete_data(self):
        import pyarrow as pa
        for extra in (pa.table({"tick": [0, 9]}), pa.table({"tick": [0, 8], "step": [0, 1]})):
            with self.assertRaises(ValueError):
                write_trajectory(self.run, extra=extra)
        (self.trace / "metrics.jsonl").write_text(json.dumps(self.reports[0])+"\n")
        with self.assertRaises(ValueError):
            write_trajectory(self.run)
        self.assertFalse((self.trace/"trajectory.parquet").exists())

    def test_verification_precedes_publication(self):
        def reject(index, row):
            self.assertFalse((self.trace / "trajectory.parquet").exists())
            if index == 1:
                raise ValueError("rejected")
        with self.assertRaisesRegex(ValueError, "rejected"):
            write_trajectory(self.run, verify=reject)
        self.assertEqual(list(self.trace.iterdir()), [self.trace / "metrics.jsonl"])
