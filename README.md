# Real-Time Multi-Object Tracker (YOLO11)

Follows people and vehicles through video, keeps their identities through occlusion, and counts
line crossings, zone occupancy and ground speed. YOLO11 does the detection. The tracker itself
(Kalman filter, matching, camera-motion compensation, analytics) is written from scratch in NumPy,
SciPy and OpenCV.

![Pedestrians tracked on a busy street with a counting line and a zone](docs/demo.gif)

| | |
|---|---|
| Live speed, YOLO11n on an Apple M1 laptop, 1080p video | **53 FPS** |
| HOTA on MOT17 against BoT-SORT / ByteTrack, same detections | **50.1** vs 50.3 / 49.1 |
| Tracking time per frame against BoT-SORT | **5.1 ms** vs 8.9 ms |

## Quick start

```bash
git clone https://github.com/gashahundemise21/RealTime-MultiObject-Tracker-YOLOv11
cd RealTime-MultiObject-Tracker-YOLOv11
python -m venv .venv && source .venv/bin/activate
pip install -e .

mot-tracker track 0 --show                               # webcam
mot-tracker track street.mp4 --output out.mp4            # annotated video
mot-tracker track street.mp4 --classes vehicle \
    --line 100,600,1800,600 --zone 0,0,900,0,900,1080,0,1080 --output out.mp4
```

The command prints a JSON summary: counts per class and direction, time spent in each zone, and speed.

**Ground speed** needs a calibration file with four image points and their real positions in metres:
`{"image": [[..], ..], "ground": [[0, 0], [7, 0], [7, 20], [0, 20]]}`, passed with `--calibration`.
Without it no speed is shown, because pixels alone cannot give km/h.

Use the tracker with any detector:

```python
from mot_tracker.tracker import Tracker

tracker = Tracker(fps=30)
for frame, boxes, scores, classes in my_detections:  # boxes are x1, y1, x2, y2
    for track in tracker.update(boxes, scores, classes, image=frame):
        print(track.id, track.box)
```

## Tracking accuracy

MOT17, scored with [TrackEval](https://github.com/JonathonLuiten/TrackEval), the official
MOTChallenge code. Every tracker reads the **same cached detections** with the same confidence
thresholds and lost-track memory. Settings were chosen on the first half of each training video;
these results are from the **second half** (2,659 frames).

**YOLO11m, 1280 px input**

| Tracker | HOTA | AssA | MOTA | IDF1 | ID switches | Time per frame |
|---|---|---|---|---|---|---|
| **This tracker** | 50.1 | 55.1 | 45.9 | 58.7 | 250 | 5.1 ms |
| — without camera motion | 49.4 | 54.0 | 45.9 | 57.5 | 313 | 0.5 ms |
| — without second match | 50.0 | 56.1 | 46.1 | 59.2 | 228 | 4.9 ms |
| BoT-SORT (Ultralytics) | 50.3 | 55.5 | 45.9 | 59.2 | 242 | 8.9 ms |
| ByteTrack (Ultralytics) | 49.1 | 54.4 | 45.0 | 57.1 | 310 | 1.1 ms |

**YOLO11n, 640 px input** (the 53 FPS setup)

| Tracker | HOTA | AssA | MOTA | IDF1 | ID switches | Time per frame |
|---|---|---|---|---|---|---|
| **This tracker** | 40.8 | 52.6 | 34.8 | 48.1 | 135 | 5.0 ms |
| — without camera motion | 40.4 | 52.3 | 34.2 | 47.4 | 162 | 0.4 ms |
| — without second match | 40.0 | 52.5 | 33.7 | 46.9 | 138 | 4.8 ms |
| BoT-SORT (Ultralytics) | 40.8 | 52.5 | 34.8 | 48.0 | 131 | 8.6 ms |
| ByteTrack (Ultralytics) | 39.7 | 51.6 | 33.6 | 46.8 | 185 | 0.7 ms |

What this shows:

- The tracker is level with BoT-SORT (0.2 HOTA behind with one detector, equal with the other) and
  about 1 HOTA ahead of ByteTrack.
- Camera-motion compensation helps with both detectors.
- The second match helps the small detector. With the large one its effect is mixed: slightly better
  HOTA, slightly worse MOTA and IDF1.
- Detection is the bottleneck: changing the detector moves HOTA by 9 points, changing the tracker
  by 1.

These are not comparable with the MOT17 leaderboard. Entries there are scored on the hidden test set
and usually use detectors trained on MOT17 and CrowdHuman. YOLO11 here has only seen COCO.

## Counting accuracy

Line crossings compared with counts from the hand-labelled tracks, full length of the three
fixed-camera videos (in / out):

| Video | Truth | YOLO11m 1280 | YOLO11n 640 |
|---|---|---|---|
| MOT17-04, street seen from above | 8 / 5 | **8 / 5** | 8 / 4 |
| MOT17-09, eye level, shopping street | 1 / 10 | 3 / 9 | 3 / 9 |
| MOT17-02, eye level, crowded square | 5 / 16 | 3 / 12 | 1 / 9 |

A high camera makes counting reliable. At eye level people hide each other, and counts suffer.

## Live speed

Median over MOT17-09 (1080p, first 150 frames), Apple M1 GPU for detection and CPU for tracking,
excluding video decoding and drawing.

| Detector | Detection | Tracking | FPS |
|---|---|---|---|
| YOLO11n, 640 px | 15.0 ms | 3.8 ms | **53** |
| YOLO11s, 640 px | 20.8 ms | 3.9 ms | 41 |
| YOLO11m, 1280 px | 160.7 ms | 11.2 ms | 6 |

## Limitations

- No appearance model: someone who leaves for more than a second comes back with a new ID.
- Lines and zones are fixed in the image, so they only make sense with a fixed camera.
- Accuracy is measured for pedestrians only. MOT17 does not score vehicles, and vehicle tracking and
  speed are covered by synthetic tests, not by real measurements.

## Reproduce

```bash
pip install -e ".[eval,dev]"
mot-tracker download                                     # one copy of the images, not the full 5.9 GB
mot-tracker detect --weights yolo11m.pt --size 1280
mot-tracker evaluate --weights yolo11m.pt --size 1280 --output results/yolo11m-1280.json
mot-tracker detect && mot-tracker evaluate --output results/yolo11n-640.json
python scripts/check_counting.py
pytest
```

Raw numbers are in [`results/`](results) and design decisions in [docs/DESIGN.md](docs/DESIGN.md).

## Licences

Code: AGPL-3.0, as required by Ultralytics YOLO11. [MOT17](https://motchallenge.net/data/MOT17/)
(Milan et al., 2016) is CC BY-NC-SA 3.0, for non-commercial use, and is not included. `docs/demo.gif`
is adapted from sequence MOT17-04 under the same licence.
