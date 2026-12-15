"""Record the environment's public camera and verbatim evaluation stream."""
import json
import time
from contextlib import ExitStack
from dataclasses import asdict
from fractions import Fraction

from simple_rua.environment import Evaluation


def write_line(file, data):
    print(json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")), file=file, flush=True)


class Recorder(ExitStack):
    def __init__(self, root, spec):
        super().__init__()
        self.root, self.spec = root, spec
        self.current = {}
        self.evaluation = None
        self.count = 0
        self.origin = None
        self.source = -1

    def __enter__(self):
        import av
        dest = self.root / "video"
        options = {"video_track_timescale": "1000000", "movflags": "frag_keyframe+empty_moov+default_base_moof"}
        with ExitStack() as stack:
            self.index = stack.enter_context((dest / "frames.jsonl").open("x"))
            self.reports = stack.enter_context((self.root / "trace/metrics.jsonl").open("x"))
            self.movie = stack.enter_context(av.open(str(dest / "scene.mp4"), "w", options=options))
            h, w = self.spec.start.shape[:2]
            stream = self.movie.add_stream("libx264", rate=self.spec.fps)
            stream.width, stream.height, stream.pix_fmt = w, h, "yuv420p"
            stream.time_base = stream.codec_context.time_base = Fraction(1, 1_000_000)
            stream.options = dict(preset="veryfast", crf="17", tune="zerolatency", bf="0",
                                  g=str(self.spec.fps), threads="3")
            self.stream = stream
            self.converter = av.video.reformatter.VideoReformatter()
            self.movie.start_encoding()
            self.enter_context(stack.pop_all())
        return self

    def append(self, sample, publish):
        import av
        if self.origin is None:
            self.origin = sample.mono_ns
        pts = (sample.mono_ns - self.origin - sample.paused_ns + 500) // 1000
        if self.count == 0:
            if sample.rgb is None or pts != 0:
                raise ValueError("The first frame must contain RGB at task time zero")
        elif pts <= self.pts or sample.tick <= self.current["tick"]:
            raise ValueError(f"Non-increasing video PTS or tick at frame {self.count}")
        self.pts = pts
        if sample.rgb is not None:
            if sample.rgb.shape != self.spec.start.shape or sample.rgb.dtype.name != "uint8":
                raise ValueError(f"Unexpected RGB format at tick {sample.tick}")
            self.source = self.count

        # Callers see pixels and the matching public state before any video work.
        publish(sample)
        published_ns = time.monotonic_ns()
        self.current = dict(task=self.spec.task_id, tick=sample.tick, wall_ns=sample.wall_ns,
                            task_s=pts / 1e6, paused_s=sample.paused_ns / 1e9,
                            step=sample.step, moving=sample.moving)
        if sample.evaluation is not None:
            if not isinstance(sample.evaluation, Evaluation):
                raise TypeError("Expected an environment Evaluation or None")
            self.evaluation = asdict(sample.evaluation)
            write_line(self.reports, {**self.current, **self.evaluation})

        if sample.rgb is not None:
            image = av.VideoFrame.from_ndarray(sample.rgb, format="rgb24")
            self.frame = self.converter.reformat(image, format=self.stream.pix_fmt)
        self.frame.pts, self.frame.time_base = pts, Fraction(1, 1_000_000)
        for packet in self.stream.encode(self.frame):
            self.movie.mux(packet)
        meta = dict(frame=self.count, pts_us=pts, published_ns=published_ns, source_frame=self.source,
                    rendered=sample.rgb is not None, tick=sample.tick, wall_ns=sample.wall_ns,
                    mono_ns=sample.mono_ns, paused_ns=sample.paused_ns)
        if self.count == 0:
            meta.update(fps=self.spec.fps, metadata=self.spec.metadata)
        if sample.state.get("width") is not None:
            meta["gap_mm"] = round(sample.state["width"] * 1000, 3)
        write_line(self.index, meta)
        self.count += 1

    def finish(self, status, code):
        if not self.count:
            raise ValueError("No frames recorded")
        for packet in self.stream.encode():
            self.movie.mux(packet)
        # Agent exit and environment outcome are independent, even on failure.
        result = dict(self.current, **(self.evaluation or {}), status=status, exit_code=code)
        (self.root / "result.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        print(json.dumps(result), flush=True)
        return result
