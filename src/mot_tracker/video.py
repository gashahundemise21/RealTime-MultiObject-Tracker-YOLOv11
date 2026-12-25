"""Track a video file, camera or image folder; draw the result and count."""

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .analytics import LineCounter, SpeedEstimator, Zone
from .detector import GROUPS
from .tracker import Tracker


def frames(source, fps=30.0):
    """Return (fps, iterator of BGR frames) for a file, a camera index or an image folder."""
    path = Path(str(source))
    if path.is_dir():
        paths = sorted(p for p in path.iterdir() if p.suffix.lower() in {".jpg", ".png"})
        if not paths:
            raise ValueError(f"no images in {path}")
        return fps, (cv2.imread(str(p)) for p in paths)
    capture = cv2.VideoCapture(int(source) if str(source).isdigit() else str(source))
    if not capture.isOpened():
        raise ValueError(f"cannot open {source}")

    def read():
        try:
            while True:
                ok, frame = capture.read()
                if not ok:
                    return
                yield frame
        finally:
            capture.release()

    return capture.get(cv2.CAP_PROP_FPS) or fps, read()


def colour(track_id):
    hue = np.uint8([[[(track_id * 47) % 180, 200, 255]]])
    return tuple(int(v) for v in cv2.cvtColor(hue, cv2.COLOR_HSV2BGR)[0, 0])


def label(image, text, origin, background, scale=0.5):
    (width, height), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    x, y = int(origin[0]), max(int(origin[1]), height + base)
    cv2.rectangle(image, (x, y - height - base), (x + width + 4, y + 2), background, -1)
    cv2.putText(
        image,
        text,
        (x + 2, y - base // 2),
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        (0, 0, 0),
        1,
        cv2.LINE_AA,
    )


@dataclass
class Scene:
    """Optional analytics for a fixed camera."""

    lines: list[LineCounter] = field(default_factory=list)
    zones: list[Zone] = field(default_factory=list)
    speed: SpeedEstimator | None = None

    def update(self, tracks):
        for item in (*self.lines, *self.zones):
            item.update(tracks)

    def summary(self, names):
        return {
            "lines": [
                {d: {names[c]: n for c, n in counts.items()} for d, counts in line.counts.items()}
                for line in self.lines
            ],
            "zones": [
                {
                    "now": len(z.inside),
                    "seconds": {str(i): round(z.seconds(i), 2) for i in sorted(z.frames)},
                }
                for z in self.zones
            ],
        }


def draw(image, tracks, names, scene, fps=None):
    out = image.copy()
    for zone in scene.zones:
        layer = out.copy()
        cv2.fillPoly(layer, [zone.polygon.astype(np.int32)], (0, 200, 255))
        out = cv2.addWeighted(layer, 0.2, out, 0.8, 0)
        label(out, f"zone: {len(zone.inside)}", zone.polygon[0], (0, 200, 255), 0.8)
    for track in tracks:
        tint = colour(track.id)
        x1, y1, x2, y2 = track.box.astype(int)
        cv2.rectangle(out, (x1, y1), (x2, y2), tint, 2)
        trail = np.array([h[1:] for h in track.history], np.int32).reshape(-1, 1, 2)
        cv2.polylines(out, [trail], False, tint, 2, cv2.LINE_AA)
        text = f"{names[track.class_id]} {track.id}"
        if scene.speed and (value := scene.speed.kmh(track)) is not None:
            text += f" {value:.0f} km/h"
        label(out, text, (x1, y1), tint)
    for line in scene.lines:
        start, end = (tuple(int(v) for v in p) for p in (line.start, line.end))
        cv2.line(out, start, end, (0, 0, 255), 3, cv2.LINE_AA)
        totals = line.totals
        label(out, f"in {totals['in']}  out {totals['out']}", start, (120, 120, 255), 0.8)
    if fps:
        label(out, f"{len(tracks)} tracked   {fps:.0f} FPS", (8, 28), (255, 255, 255), 0.7)
    return out


def run(source, detector, scene_factory, output=None, show=False, limit=None, config=None):
    """Track `source`. Returns a summary with counts and the time spent per stage."""
    fps, stream = frames(source)
    tracker = Tracker(fps, config, GROUPS)
    scene, writer = scene_factory(fps), None
    detect, track_time, count, ids, smooth = [], [], 0, set(), None
    try:
        for image in stream:
            if limit and count >= limit:
                break
            start = time.perf_counter()
            boxes, scores, classes = detector(image)
            middle = time.perf_counter()
            tracks = tracker.update(boxes, scores, classes, image)
            scene.update(tracks)
            end = time.perf_counter()
            detect.append(middle - start)
            track_time.append(end - middle)
            ids.update(t.id for t in tracks)
            count += 1
            if output or show:
                now = 1 / (end - start)
                smooth = now if smooth is None else 0.9 * smooth + 0.1 * now
                drawn = draw(image, tracks, detector.names, scene, smooth)
            if output:
                if writer is None:
                    Path(output).parent.mkdir(parents=True, exist_ok=True)
                    writer = cv2.VideoWriter(
                        str(output),
                        cv2.VideoWriter_fourcc(*"mp4v"),
                        fps,
                        (image.shape[1], image.shape[0]),
                    )
                    if not writer.isOpened():
                        raise OSError(f"cannot write {output}")
                writer.write(drawn)
            if show:
                cv2.imshow("mot-tracker (q to quit)", drawn)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        if writer is not None:
            writer.release()
        if show:
            cv2.destroyAllWindows()
    if not count:
        raise ValueError(f"no frames in {source}")
    # Skip the first frames, when the network is still warming up.
    warm = min(10, count - 1)
    detect_ms, track_ms = (1000 * float(np.median(v[warm:])) for v in (detect, track_time))
    return {
        "frames": count,
        "unique_tracks": len(ids),
        "detect_ms": round(detect_ms, 1),
        "track_ms": round(track_ms, 1),
        "fps": round(1000 / (detect_ms + track_ms), 1),
        **scene.summary(detector.names),
    }


def load_calibration(path):
    """JSON file with "image" and "ground" keys: four matching points each, ground in metres."""
    data = json.loads(Path(path).read_text())
    return data["image"], data["ground"]
