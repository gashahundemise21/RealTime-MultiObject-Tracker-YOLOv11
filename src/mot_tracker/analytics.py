"""Turn tracks into numbers: line crossings, zone occupancy and ground speed."""

from collections import Counter

import cv2
import numpy as np


def _side(a, b, p):
    return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])


class LineCounter:
    """Counts each track at most once per direction as its foot point crosses a segment.

    The point must get `margin` pixels past the line, so jitter on the line is not counted.
    """

    def __init__(self, start, end, margin: float = 5.0):
        self.start, self.end = tuple(map(float, start)), tuple(map(float, end))
        self.length = float(np.hypot(self.end[0] - self.start[0], self.end[1] - self.start[1]))
        if self.length == 0:
            raise ValueError("a line needs two different points")
        self.margin = margin
        self.settled = {}  # track id -> (side, last point clearly on that side)
        self.counted = set()
        self.counts = {"in": Counter(), "out": Counter()}

    def update(self, tracks):
        for track in tracks:
            point = track.foot
            distance = _side(self.start, self.end, point) / self.length
            if abs(distance) < self.margin:
                continue
            side = 1 if distance > 0 else -1
            old = self.settled.get(track.id)
            self.settled[track.id] = (side, point)
            if old is None or old[0] == side:
                continue
            a, b = _side(old[1], point, self.start), _side(old[1], point, self.end)
            direction = "in" if side > 0 else "out"
            # a * b < 0: the path passed between the end points, not around them
            if a * b < 0 and (track.id, direction) not in self.counted:
                self.counted.add((track.id, direction))
                self.counts[direction][track.class_id] += 1

    @property
    def totals(self):
        return {name: sum(counter.values()) for name, counter in self.counts.items()}


class Zone:
    """Who is inside a polygon now, and how long each track has spent there."""

    def __init__(self, polygon, fps: float):
        self.polygon = np.asarray(polygon, np.float32).reshape(-1, 2)
        if len(self.polygon) < 3:
            raise ValueError("a zone needs at least three points")
        self.fps, self.inside, self.frames = fps, set(), Counter()

    def update(self, tracks):
        self.inside = {
            t.id for t in tracks if cv2.pointPolygonTest(self.polygon, t.foot, False) >= 0
        }
        self.frames.update(self.inside)

    def seconds(self, track_id):
        return self.frames[track_id] / self.fps


class SpeedEstimator:
    """Ground speed from four image points whose real positions are known, in metres.

    Without this calibration pixels cannot be converted to km/h, so no speed is reported.
    """

    def __init__(self, image_points, ground_points, fps: float, window: float = 1.0):
        source = np.asarray(image_points, np.float32).reshape(4, 2)
        target = np.asarray(ground_points, np.float32).reshape(4, 2)
        self.homography = cv2.getPerspectiveTransform(source, target)
        if not np.isfinite(self.homography).all() or abs(np.linalg.det(self.homography)) < 1e-12:
            raise ValueError("calibration points must not lie on one line")
        self.fps, self.window = fps, window

    def kmh(self, track):
        """Speed from a straight-line fit over the last `window` seconds, or None if too short."""
        history = np.array(
            [h for h in track.history if track.history[-1][0] - h[0] <= self.window * self.fps]
        )
        if len(history) < 3 or history[-1, 0] - history[0, 0] < self.window * self.fps / 2:
            return None
        points = history[:, 1:].reshape(-1, 1, 2)
        ground = cv2.perspectiveTransform(points, self.homography)[:, 0]
        slope = np.polyfit((history[:, 0] - history[0, 0]) / self.fps, ground, 1)[0]
        return float(np.hypot(*slope) * 3.6)
