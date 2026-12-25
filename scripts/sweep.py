"""Try tracker settings on the FIRST half of each MOT17 sequence (never the reported half)."""

from dataclasses import replace
from pathlib import Path

from mot_tracker.evaluate import evaluate
from mot_tracker.tracker import Config

BASE = Config()
CHANGES = [
    {},
    {"high": 0.4, "new_track": 0.5},
    {"high": 0.3, "new_track": 0.4},
    {"high": 0.25, "new_track": 0.25},
    {"new_track": 0.7},
    {"max_lost_seconds": 2.0},
    {"max_lost_seconds": 0.5},
    {"first_iou": 0.1},
    {"first_iou": 0.3},
    {"second_iou": 0.3},
]

if __name__ == "__main__":
    configs = {str(change): replace(BASE, **change) for change in CHANGES}
    table, _ = evaluate(
        Path("data/MOT17"), Path("data/detections/yolo11m-1280"), "first", configs, {}
    )
    for name, r in sorted(table.items(), key=lambda item: -item[1]["HOTA"]):
        print(f"HOTA {r['HOTA']:.2f}  MOTA {r['MOTA']:.2f}  IDF1 {r['IDF1']:.2f}  {name}")
