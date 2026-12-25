# Design notes

## One frame, step by step

1. YOLO11 returns boxes, confidences and classes.
2. The Kalman filter predicts where each known track should be now.
3. Optical flow on the background estimates how the camera moved, and the predictions are shifted.
4. **First match:** detections with confidence of at least 0.25 against all tracks, by IoU x confidence.
5. **Second match:** weaker detections (0.1 to 0.25) against tracks that are still unmatched.
6. Unmatched strong detections start new tracks. A new track is reported once it is seen twice.
7. Tracks unseen for more than one second are deleted.

## Decisions

**Why a Kalman filter?** It smooths noisy boxes and predicts through short gaps. The state is the box
centre, width, height and their velocities. Noise scales with box height, because near people move
more pixels per frame than distant ones. While a track is hidden its size velocity is set to zero;
otherwise boxes grow or shrink without limit.

**Why the Hungarian algorithm?** Greedy matching takes the best pair first and can force a bad pair
later. The Hungarian algorithm finds the best total assignment. Pairs below the minimum are removed
before solving, so an impossible pair cannot influence the rest.

**Why keep weak detections?** A half-hidden person often scores 0.2. Throwing that box away breaks the
track. Allowing it only to *extend* a track, never to start one, limits false tracks (ByteTrack's idea).

**Why compensate for camera motion?** When the camera pans, every box shifts and IoU drops. Corner
points outside the detected people are tracked with Lucas-Kanade flow, and RANSAC fits rotation, scale
and shift. If fewer than half of the points agree, the tracker assumes no motion.

**Why class groups?** Detectors flicker between "car" and "truck". Those classes share a group, so the
identity survives, and the reported class is the majority vote over the track's life.

**Why count with a margin?** A person standing on the line jitters across it. A crossing only counts
once the foot point is clearly past the line, and only if the path went between the line's ends.

**Why the foot point?** It is where the person touches the ground, so it is the right point for zones
and for the ground-plane homography used for speed.

**Why HOTA?** MOTA is dominated by detection quality. HOTA balances detection (DetA) and keeping
identities (AssA), which is the part a tracker controls.
