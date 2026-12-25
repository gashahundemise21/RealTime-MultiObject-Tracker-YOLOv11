"""Estimate how the camera moved between two frames from sparse optical flow."""

import cv2
import numpy as np

IDENTITY = np.eye(2, 3)


class CameraMotion:
    def __init__(self, width: int = 480):
        self.width, self.previous, self.points = width, None, None

    def __call__(self, frame, boxes=()):
        """BGR frame -> 2x3 matrix mapping last frame's pixels to this frame's pixels.

        `boxes` (x1, y1, x2, y2) are masked out: moving objects say nothing about the camera.
        """
        scale = min(1.0, self.width / frame.shape[1])
        grey = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        grey = cv2.resize(grey, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        affine = IDENTITY.copy()
        if self.points is not None and len(self.points) >= 10 and self.previous.shape == grey.shape:
            moved, found, _ = cv2.calcOpticalFlowPyrLK(self.previous, grey, self.points, None)
            found = found.ravel().astype(bool)
            if found.sum() >= 10:
                estimate, inliers = cv2.estimateAffinePartial2D(
                    self.points[found], moved[found], method=cv2.RANSAC, ransacReprojThreshold=2.0
                )
                # With few agreeing points, "no motion" is a safer guess than a wild one.
                if estimate is not None and inliers.mean() > 0.5:
                    affine = estimate
                    affine[:, 2] /= scale
        mask = np.full(grey.shape, 255, np.uint8)
        for x1, y1, x2, y2 in np.asarray(boxes, float).reshape(-1, 4) * scale:
            mask[max(0, int(y1)) : max(0, int(y2) + 1), max(0, int(x1)) : max(0, int(x2) + 1)] = 0
        self.points = cv2.goodFeaturesToTrack(grey, 300, 0.01, 8, mask=mask)
        self.previous = grey
        return affine
