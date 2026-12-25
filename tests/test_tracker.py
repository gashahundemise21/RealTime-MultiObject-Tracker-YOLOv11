"""Fast tests: no dataset, no weights, no network."""

import cv2
import numpy as np
import pytest

from mot_tracker import kalman
from mot_tracker.analytics import LineCounter, SpeedEstimator, Zone
from mot_tracker.camera import CameraMotion
from mot_tracker.cli import build_parser
from mot_tracker.evaluate import frame_range
from mot_tracker.tracker import Config, Tracker, iou_matrix, match
from mot_tracker.video import frames

STILL = Config(camera_motion=False)


def box(cx, cy, w=40, h=80):
    return [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]


def ids(tracks):
    return sorted(t.id for t in tracks)


def test_iou_known_values():
    result = iou_matrix([[0, 0, 10, 10]], [[0, 0, 10, 10], [5, 0, 15, 10], [20, 20, 30, 30]])
    np.testing.assert_allclose(result, [[1, 1 / 3, 0]])


def test_match_is_globally_best_and_gated():
    assert sorted(match(np.array([[0.9, 0.8], [0.8, 0.1]]), 0.2)) == [(0, 1), (1, 0)]
    assert match(np.array([[0.1]]), 0.2) == []
    assert match(np.zeros((0, 3)), 0.2) == []


def test_kalman_learns_velocity():
    mean, cov = kalman.initiate(np.array([[0.0, 0, 40, 80]]))
    for step in range(1, 40):
        mean, cov = kalman.predict(mean, cov)
        mean, cov = kalman.update(mean, cov, np.array([[5.0 * step, 0, 40, 80]]))
    assert mean[0, 4] == pytest.approx(5, abs=0.2)
    np.testing.assert_allclose(cov, cov.transpose(0, 2, 1), atol=1e-9)
    assert np.linalg.eigvalsh(cov[0]).min() > 0


def test_identity_survives_an_occlusion():
    tracker = Tracker(30, STILL)
    seen = set()
    for i in range(60):
        hidden = 25 <= i < 40
        tracks = tracker.update([] if hidden else [box(100 + 4 * i, 200)], [] if hidden else [0.9])
        assert len(tracks) == (0 if hidden else 1)
        seen.update(ids(tracks))
    assert seen == {1}


def test_track_is_dropped_after_the_time_limit():
    tracker = Tracker(30, STILL)
    tracker.update([box(100, 100)], [0.9])
    for _ in range(31):
        tracker.update([], [])
    assert tracker.tracks == []


def test_people_crossing_keep_their_ids():
    tracker = Tracker(30, STILL)
    for i in range(80):
        left, right = box(100 + 5 * i, 200), box(500 - 5 * i, 215)
        tracks = tracker.update([left, right], [0.9, 0.9])
        if i == 0:
            start = {t.id: t.mean[0] for t in tracks}
    end = {t.id: t.mean[0] for t in tracks}
    assert start.keys() == end.keys()
    assert all((start[k] < 300) == (end[k] > 300) for k in start)


def test_weak_detections_extend_but_never_start_tracks():
    tracker = Tracker(30, STILL)
    assert tracker.update([box(100, 100)], [0.2]) == []
    tracker.update([box(100, 100)], [0.9])
    tracks = tracker.update([box(100, 100)], [0.9])
    assert len(tracker.update([box(101, 100)], [0.2])) == len(tracks) == 1


def test_one_frame_false_detection_is_never_reported():
    tracker = Tracker(30, STILL)
    tracker.update([], [])
    assert tracker.update([box(300, 300)], [0.9]) == []
    assert tracker.update([], []) == []
    assert tracker.tracks == []


def test_class_groups():
    groups = {2: 100, 7: 100}
    tracker = Tracker(30, STILL, groups)
    for class_id in (2, 2, 7, 2):  # a van flickering between car and truck
        tracks = tracker.update([box(100, 100)], [0.9], [class_id])
    assert ids(tracks) == [1] and tracks[0].class_id == 2
    assert tracker.update([box(100, 100)], [0.9], [0]) == []  # a person is not that van


def test_empty_and_invalid_input():
    tracker = Tracker()
    assert tracker.update([], []) == []
    with pytest.raises(ValueError):
        tracker.update([box(1, 1)], [])


def textured(shift=(0, 0)):
    noise = np.random.default_rng(0).integers(0, 255, (60, 80), np.uint8)
    image = cv2.resize(noise, (960, 720), interpolation=cv2.INTER_CUBIC)
    matrix = np.float32([[1, 0, shift[0]], [0, 1, shift[1]]])
    return cv2.cvtColor(cv2.warpAffine(image, matrix, (960, 720)), cv2.COLOR_GRAY2BGR)


def test_camera_motion_recovers_a_pan():
    camera = CameraMotion()
    np.testing.assert_allclose(camera(textured()), np.eye(2, 3))
    affine = camera(textured((14, -6)))
    np.testing.assert_allclose(affine, [[1, 0, 14], [0, 1, -6]], atol=0.5)


def test_camera_motion_with_a_blank_image():
    camera = CameraMotion()
    blank = np.zeros((100, 100, 3), np.uint8)
    camera(blank)
    np.testing.assert_allclose(camera(blank), np.eye(2, 3))


def walk(points, **kwargs):
    """Tracks for one object whose foot follows `points`."""
    tracker = Tracker(30, STILL)
    for x, y in points:
        yield tracker.update([box(x, y - 40)], [0.9])


def test_line_counts_each_direction_once():
    line = LineCounter((0, 200), (400, 200))
    path = [(200, y) for y in (*range(150, 260, 4), *range(260, 150, -4), *range(150, 260, 4))]
    for tracks in walk(path):
        line.update(tracks)
    assert line.totals == {"in": 1, "out": 1}


def test_line_ignores_jitter_and_paths_around_the_end():
    line = LineCounter((0, 200), (100, 200))
    for tracks in walk([(50, 200 + (-1) ** i * 3) for i in range(30)]):
        line.update(tracks)
    for tracks in walk([(300, y) for y in range(150, 260, 4)]):
        line.update(tracks)
    assert line.totals == {"in": 0, "out": 0}


def test_zone_occupancy_and_dwell_time():
    zone = Zone([(0, 0), (400, 0), (400, 400), (0, 400)], fps=30)
    for tracks in walk([(200, 200)] * 60):
        zone.update(tracks)
    assert zone.inside == {1} and zone.seconds(1) == pytest.approx(2.0)


def test_speed_in_kmh():
    corners = [(0, 0), (1000, 0), (1000, 1000), (0, 1000)]
    metres = [(0, 0), (50, 0), (50, 50), (0, 50)]  # 20 px per metre
    speed = SpeedEstimator(corners, metres, fps=30)
    steps = list(walk([(100 + 6 * i, 500) for i in range(90)]))  # 9 m/s
    assert speed.kmh(steps[-1][0]) == pytest.approx(32.4, rel=0.03)
    assert speed.kmh(next(walk([(1, 100)]))[0]) is None
    with pytest.raises(ValueError):
        SpeedEstimator([(0, 0), (1, 1), (2, 2), (3, 3)], metres, 30)


def test_halves_do_not_overlap():
    assert frame_range(525, "first") == (1, 262)
    assert frame_range(525, "second") == (263, 525)


def test_cli_and_sources(tmp_path):
    args = build_parser().parse_args(["track", "0", "--line", "1,2,3,4", "--zone", "0,0,9,0,9,9"])
    assert args.line == [[(1, 2), (3, 4)]] and len(args.zone[0]) == 3
    with pytest.raises(SystemExit):
        build_parser().parse_args(["track", "0", "--line", "1,2,3"])
    with pytest.raises(ValueError):
        frames(tmp_path / "missing.mp4")
    cv2.imwrite(str(tmp_path / "1.png"), np.zeros((4, 4, 3), np.uint8))
    assert len(list(frames(tmp_path)[1])) == 1
