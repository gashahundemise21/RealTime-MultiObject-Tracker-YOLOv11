"""Score trackers on MOT17 with TrackEval, the official MOTChallenge code.

Every tracker reads the same cached YOLO11 detections, so differences come from tracking only.
"""

import configparser
import contextlib
import io
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from .tracker import Config, Tracker

# Same thresholds and lost-track memory for the baselines, so no tracker gets better settings.
SHARED = Config()
OURS = {
    "ours": Config(),
    "ours, no camera motion": Config(camera_motion=False),
    "ours, no second match": Config(low=1.0),
}
BASELINES = {"ByteTrack": "bytetrack", "BoT-SORT": "botsort"}


def sequence_info(folder):
    parser = configparser.ConfigParser()
    parser.read(Path(folder) / "seqinfo.ini")
    info = parser["Sequence"]
    return float(info["frameRate"]), int(info["seqLength"])


def frame_range(length, half):
    """1-based, inclusive. Settings are chosen on `first`; results are reported on `second`."""
    middle = length // 2
    return {"first": (1, middle), "second": (middle + 1, length), "full": (1, length)}[half]


def cache_detections(folder, target, detector, batch=4):
    if target.exists():
        return
    paths = sorted((folder / "img1").glob("*.jpg"))
    rows = []
    for i in range(0, len(paths), batch):
        images = [cv2.imread(str(p)) for p in paths[i : i + batch]]
        for offset, (boxes, scores, _) in enumerate(detector.batch(images)):
            frames = np.full((len(boxes), 1), i + offset + 1)
            rows.append(np.concatenate([frames, boxes, scores[:, None]], 1))
    target.parent.mkdir(parents=True, exist_ok=True)
    np.save(target, np.concatenate(rows).astype(np.float32))


class Baseline:
    """Ultralytics' ByteTrack or BoT-SORT behind the same interface as `Tracker`."""

    def __init__(self, kind, fps):
        import ultralytics
        from ultralytics.trackers.bot_sort import BOTSORT
        from ultralytics.trackers.byte_tracker import BYTETracker
        from ultralytics.utils import YAML

        path = Path(ultralytics.__file__).parent / "cfg" / "trackers" / f"{kind}.yaml"
        options = YAML.load(path)
        options.update(
            track_high_thresh=SHARED.high,
            track_low_thresh=SHARED.low,
            new_track_thresh=SHARED.new_track,
            track_buffer=round(SHARED.max_lost_seconds * fps),
        )
        self.tracker = {"bytetrack": BYTETracker, "botsort": BOTSORT}[kind](
            SimpleNamespace(**options)
        )

    def rows(self, boxes, scores, image):
        from ultralytics.engine.results import Boxes

        data = np.concatenate([boxes, scores[:, None], np.zeros((len(boxes), 1))], 1)
        result = self.tracker.update(Boxes(data.astype(np.float32), image.shape[:2]), image)
        return [(int(r[4]), r[:4], float(r[5])) for r in result]


class Ours:
    def __init__(self, config, fps):
        self.tracker = Tracker(fps, config)

    def rows(self, boxes, scores, image):
        tracks = self.tracker.update(boxes, scores, image=image)
        return [(t.id, t.box, t.score) for t in tracks]


def run_sequence(job):
    """Run every tracker over one sequence and write MOTChallenge result files."""
    folder, detections, half, output, configs, baselines = job
    cv2.setNumThreads(1)
    fps, length = sequence_info(folder)
    first, last = frame_range(length, half)
    table = np.load(detections)
    trackers = {name: Ours(config, fps) for name, config in configs.items()}
    trackers |= {name: Baseline(kind, fps) for name, kind in baselines.items()}
    lines, seconds = {name: [] for name in trackers}, dict.fromkeys(trackers, 0.0)
    for frame in range(first, last + 1):
        image = cv2.imread(str(folder / "img1" / f"{frame:06}.jpg"))
        rows = table[table[:, 0] == frame]
        for name, tracker in trackers.items():
            start = time.perf_counter()
            result = tracker.rows(rows[:, 1:5], rows[:, 5], image)
            seconds[name] += time.perf_counter() - start
            for track_id, (x1, y1, x2, y2), score in result:
                lines[name].append(
                    f"{frame - first + 1},{track_id},{x1:.2f},{y1:.2f},"
                    f"{x2 - x1:.2f},{y2 - y1:.2f},{score:.3f},-1,-1,-1"
                )
    for name, content in lines.items():
        path = output / "trackers" / name / "data" / f"{folder.name}.txt"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(content) + "\n")
    truth = np.loadtxt(folder / "gt" / "gt.txt", delimiter=",")
    truth = truth[(truth[:, 0] >= first) & (truth[:, 0] <= last)]
    truth[:, 0] -= first - 1
    path = output / "gt" / folder.name / "gt" / "gt.txt"
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(path, truth, delimiter=",", fmt="%g")
    return folder.name, last - first + 1, seconds


def score(output, lengths, names):
    for alias, kind in (("float", float), ("int", int), ("bool", bool)):
        if alias not in np.__dict__:  # TrackEval still uses names removed in NumPy 1.24
            setattr(np, alias, kind)
    with contextlib.redirect_stdout(io.StringIO()):
        import trackeval

        config = trackeval.Evaluator.get_default_eval_config()
        config.update(
            PRINT_CONFIG=False,
            PRINT_RESULTS=False,
            TIME_PROGRESS=False,
            PLOT_CURVES=False,
            OUTPUT_SUMMARY=False,
            OUTPUT_DETAILED=False,
            OUTPUT_EMPTY_CLASSES=False,
            BREAK_ON_ERROR=True,
            LOG_ON_ERROR=None,
        )
        dataset = trackeval.datasets.MotChallenge2DBox(
            dict(
                GT_FOLDER=str(output / "gt"),
                TRACKERS_FOLDER=str(output / "trackers"),
                TRACKERS_TO_EVAL=names,
                SEQ_INFO=lengths,
                SKIP_SPLIT_FOL=True,
                PRINT_CONFIG=False,
            )
        )
        metrics = [
            trackeval.metrics.HOTA(),
            trackeval.metrics.CLEAR({"PRINT_CONFIG": False}),
            trackeval.metrics.Identity({"PRINT_CONFIG": False}),
        ]
        results, _ = trackeval.Evaluator(config).evaluate([dataset], metrics)
    table = {}
    for name in names:
        sequences = results["MotChallenge2DBox"][name]

        def summary(key, sequences=sequences):
            r = sequences[key]["pedestrian"]
            return {
                "HOTA": round(100 * float(np.mean(r["HOTA"]["HOTA"])), 2),
                "DetA": round(100 * float(np.mean(r["HOTA"]["DetA"])), 2),
                "AssA": round(100 * float(np.mean(r["HOTA"]["AssA"])), 2),
                "MOTA": round(100 * float(r["CLEAR"]["MOTA"]), 2),
                "IDF1": round(100 * float(r["Identity"]["IDF1"]), 2),
                "IDSW": int(r["CLEAR"]["IDSW"]),
            }

        table[name] = summary("COMBINED_SEQ")
        table[name]["sequences"] = {k: summary(k) for k in lengths}
    return table


def evaluate(root, detections, half="second", configs=None, baselines=None, workers=4):
    folders = sorted(p.parent for p in Path(root).glob("*/seqinfo.ini"))
    if not folders:
        raise FileNotFoundError(f"no MOT17 sequences in {root}")
    configs = OURS if configs is None else configs
    baselines = BASELINES if baselines is None else baselines
    with tempfile.TemporaryDirectory() as temporary:
        output = Path(temporary)
        jobs = [
            (f, Path(detections) / f"{f.name}.npy", half, output, configs, baselines)
            for f in folders
        ]
        with ProcessPoolExecutor(workers) as pool:
            done = list(pool.map(run_sequence, jobs))
        names = [*configs, *baselines]
        table = score(output, {name: frames for name, frames, _ in done}, names)
    frames = sum(n for _, n, _ in done)
    for name in names:
        table[name]["ms_per_frame"] = round(1000 * sum(s[name] for *_, s in done) / frames, 2)
    return table, frames
