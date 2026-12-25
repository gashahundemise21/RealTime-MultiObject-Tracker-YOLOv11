"""Online multi-object tracker.

Two-stage matching follows ByteTrack (Zhang et al., ECCV 2022): confident detections are matched
first, then weak ones are used to keep existing tracks alive through occlusion. Camera-motion
compensation follows the idea in BoT-SORT (Aharon et al., 2022).
"""

from collections import Counter
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment

from . import kalman
from .camera import CameraMotion


@dataclass(frozen=True)
class Config:
    high: float = 0.25  # detections above this take part in the first match
    low: float = 0.1  # weaker ones are ignored
    new_track: float = 0.25  # confidence needed to start a track
    first_iou: float = 0.2  # minimum IoU x confidence in the first match
    second_iou: float = 0.5  # minimum IoU when matching weak detections
    confirm_iou: float = 0.3  # minimum IoU x confidence to confirm a new track
    max_lost_seconds: float = 1.0
    camera_motion: bool = True


@dataclass
class Track:
    id: int
    mean: np.ndarray
    covariance: np.ndarray
    score: float
    votes: Counter
    last_frame: int
    confirmed: bool = False
    lost: bool = False
    history: list = field(default_factory=list)  # (frame, foot x, foot y)

    @property
    def class_id(self) -> int:
        return self.votes.most_common(1)[0][0]  # one wrong frame does not change the class

    @property
    def box(self) -> np.ndarray:
        cx, cy, w, h = self.mean[:4]
        return np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])

    @property
    def foot(self) -> tuple[float, float]:
        """Bottom centre: where the object touches the ground."""
        return float(self.mean[0]), float(self.mean[1] + self.mean[3] / 2)


def iou_matrix(a, b):
    a, b = np.asarray(a, float).reshape(-1, 4), np.asarray(b, float).reshape(-1, 4)
    top_left = np.maximum(a[:, None, :2], b[None, :, :2])
    bottom_right = np.minimum(a[:, None, 2:], b[None, :, 2:])
    overlap = np.clip(bottom_right - top_left, 0, None).prod(2)
    area_a, area_b = (a[:, 2:] - a[:, :2]).prod(1), (b[:, 2:] - b[:, :2]).prod(1)
    return overlap / np.maximum(area_a[:, None] + area_b[None] - overlap, 1e-9)


def match(similarity, minimum):
    """Best one-to-one assignment; pairs below `minimum` are never made."""
    if not similarity.size:
        return []
    gated = np.where(similarity >= minimum, similarity, 0.0)
    pairs = zip(*linear_sum_assignment(-gated), strict=True)
    return [(i, j) for i, j in pairs if similarity[i, j] >= minimum]


def to_centre(boxes):
    return np.concatenate([(boxes[:, :2] + boxes[:, 2:]) / 2, boxes[:, 2:] - boxes[:, :2]], 1)


class Tracker:
    """Call `update` once per frame.

    `groups` maps class id -> group. Objects only match within a group, so a person never becomes
    a car, but a van that flickers between "car" and "truck" keeps its identity.
    """

    def __init__(self, fps: float = 30.0, config: Config | None = None, groups=None):
        self.config = config or Config()
        self.groups = groups or {}
        self.max_lost = max(1, round(self.config.max_lost_seconds * fps))
        self.history_length = max(2, round(2 * fps))
        self.camera = CameraMotion() if self.config.camera_motion else None
        self.tracks: list[Track] = []
        self.frame, self.next_id = 0, 1

    def _group(self, class_id):
        return self.groups.get(int(class_id), int(class_id))

    def _similarity(self, tracks, boxes, scores, classes, fuse):
        result = iou_matrix([t.box for t in tracks], boxes)
        if fuse:
            result = result * scores[None]
        rows = np.array([self._group(t.class_id) for t in tracks]).reshape(-1, 1)
        columns = np.array([self._group(c) for c in classes]).reshape(1, -1)
        return np.where(rows == columns, result, -1.0)

    def _apply(self, pairs, boxes, scores, classes):
        if not pairs:
            return
        tracks, rows = [t for t, _ in pairs], [j for _, j in pairs]
        means, covariances = kalman.update(
            np.stack([t.mean for t in tracks]),
            np.stack([t.covariance for t in tracks]),
            to_centre(boxes[rows]),
        )
        for track, j, mean, covariance in zip(tracks, rows, means, covariances, strict=True):
            track.mean, track.covariance = mean, covariance
            track.score, track.last_frame = float(scores[j]), self.frame
            track.votes[int(classes[j])] += 1
            track.confirmed, track.lost = True, False

    def update(self, boxes, scores, classes=None, image=None) -> list[Track]:
        """boxes: N x (x1, y1, x2, y2). Returns the confirmed tracks seen in this frame."""
        cfg = self.config
        self.frame += 1
        boxes = np.asarray(boxes, float).reshape(-1, 4)
        scores = np.asarray(scores, float).reshape(-1)
        classes = np.zeros(len(boxes), int) if classes is None else np.asarray(classes, int)
        if not len(boxes) == len(scores) == len(classes):
            raise ValueError("boxes, scores and classes must have the same length")

        if self.tracks:
            means = np.stack([t.mean for t in self.tracks])
            means[[t.lost for t in self.tracks], 6:8] = 0  # a hidden object keeps its size
            means, covs = kalman.predict(means, np.stack([t.covariance for t in self.tracks]))
        if self.camera is not None and image is not None:
            affine = self.camera(image, boxes[scores >= cfg.high])
            if self.tracks:
                means, covs = kalman.apply_affine(means, covs, affine)
        for i, track in enumerate(self.tracks):
            track.mean, track.covariance = means[i], covs[i]

        high = np.flatnonzero(scores >= cfg.high)
        low = np.flatnonzero((scores >= cfg.low) & (scores < cfg.high))

        def associate(tracks, detections, minimum, fuse=True):
            similarity = self._similarity(
                tracks, boxes[detections], scores[detections], classes[detections], fuse
            )
            pairs = [(tracks[i], detections[j]) for i, j in match(similarity, minimum)]
            self._apply(pairs, boxes, scores, classes)
            used_tracks, used = {t.id for t, _ in pairs}, {j for _, j in pairs}
            return (
                [t for t in tracks if t.id not in used_tracks],
                np.array([j for j in detections if j not in used], int),
            )

        confirmed = [t for t in self.tracks if t.confirmed]
        tentative = [t for t in self.tracks if not t.confirmed]
        left, high = associate(confirmed, high, cfg.first_iou)
        # Weak detections may only extend tracks that were visible in the previous frame.
        missing, _ = associate([t for t in left if not t.lost], low, cfg.second_iou, fuse=False)
        for track in missing:
            track.lost = True
        rejected, high = associate(tentative, high, cfg.confirm_iou)

        dropped = {t.id for t in rejected}
        self.tracks = [
            t
            for t in self.tracks
            if t.id not in dropped and self.frame - t.last_frame <= self.max_lost
        ]
        self._start(high[scores[high] >= cfg.new_track], boxes, scores, classes)
        self._remove_duplicates()

        visible = [t for t in self.tracks if t.confirmed and not t.lost]
        for track in visible:
            track.history.append((self.frame, *track.foot))
            del track.history[: -self.history_length]
        return visible

    def _start(self, rows, boxes, scores, classes):
        if not len(rows):
            return
        for j, mean, cov in zip(rows, *kalman.initiate(to_centre(boxes[rows])), strict=True):
            votes = Counter([int(classes[j])])
            # Later tracks must be seen twice; that filters one-frame false detections.
            first = self.frame == 1
            self.tracks.append(
                Track(self.next_id, mean, cov, float(scores[j]), votes, self.frame, first)
            )
            self.next_id += 1

    def _remove_duplicates(self):
        """If a lost track sits on top of a visible one, they are the same object."""
        visible = [t for t in self.tracks if t.confirmed and not t.lost]
        lost = [t for t in self.tracks if t.lost]
        if visible and lost:
            covered = iou_matrix([t.box for t in lost], [t.box for t in visible]).max(1) > 0.85
            drop = {t.id for t, c in zip(lost, covered, strict=True) if c}
            self.tracks = [t for t in self.tracks if t.id not in drop]
