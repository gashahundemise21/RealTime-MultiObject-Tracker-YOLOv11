"""Compare line-crossing counts with counts computed from MOT17's hand-labelled tracks.

Uses the three sequences filmed by a fixed camera, since a line has no fixed place otherwise.
"""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from mot_tracker.analytics import LineCounter
from mot_tracker.evaluate import sequence_info
from mot_tracker.tracker import Tracker

LINES = {
    "MOT17-02-FRCNN": ((960, 0), (960, 1080)),
    "MOT17-04-FRCNN": ((60, 600), (1480, 600)),
    "MOT17-09-FRCNN": ((960, 0), (960, 1080)),
}

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--data", type=Path, default=Path("data/MOT17"))
parser.add_argument("--detections", type=Path, default=Path("data/detections"))
parser.add_argument("--output", type=Path, default=Path("results/counting.json"))
args = parser.parse_args()

report = {}
for name, line in LINES.items():
    fps, length = sequence_info(args.data / name)
    truth = np.loadtxt(args.data / name / "gt" / "gt.txt", delimiter=",")
    truth = truth[(truth[:, 6] == 1) & (truth[:, 7] == 1)]  # counted pedestrians only
    counter = LineCounter(*line)
    for frame in range(1, length + 1):
        counter.update(
            SimpleNamespace(id=int(r[1]), foot=(r[2] + r[4] / 2, r[3] + r[5]), class_id=0)
            for r in truth[truth[:, 0] == frame]
        )
    report[name] = {"truth": counter.totals}
    for folder in sorted(args.detections.iterdir()):
        table = np.load(folder / f"{name}.npy")
        tracker, counter = Tracker(fps), LineCounter(*line)
        for frame in range(1, length + 1):
            rows = table[table[:, 0] == frame]
            counter.update(tracker.update(rows[:, 1:5], rows[:, 5]))
        report[name][folder.name] = counter.totals
    print(name, json.dumps(report[name]))
args.output.write_text(json.dumps(report, indent=2) + "\n")
