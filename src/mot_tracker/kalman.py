"""Constant-velocity Kalman filter over boxes, vectorised across tracks.

State: centre x, centre y, width, height, and the velocity of each. Noise scales with the box
height, because a person 400 px tall moves more pixels per frame than one 40 px tall.
"""

import numpy as np

POSITION, VELOCITY = 1 / 20, 1 / 160
MOTION = np.eye(8)
MOTION[:4, 4:] = np.eye(4)


def _diagonal(variances):
    out = np.zeros((*variances.shape, variances.shape[-1]))
    index = np.arange(variances.shape[-1])
    out[..., index, index] = variances
    return out


def initiate(boxes):
    """boxes: N x (cx, cy, w, h) -> means N x 8, covariances N x 8 x 8."""
    means = np.concatenate([boxes, np.zeros_like(boxes)], 1)
    height = boxes[:, 3:4]
    std = np.concatenate(
        [np.repeat(2 * POSITION * height, 4, 1), np.repeat(10 * VELOCITY * height, 4, 1)], 1
    )
    return means, _diagonal(std**2)


def predict(means, covariances):
    height = means[:, 3:4]
    std = np.concatenate(
        [np.repeat(POSITION * height, 4, 1), np.repeat(VELOCITY * height, 4, 1)], 1
    )
    return means @ MOTION.T, MOTION @ covariances @ MOTION.T + _diagonal(std**2)


def update(means, covariances, boxes):
    noise = _diagonal(np.repeat((POSITION * means[:, 3:4]) ** 2, 4, 1))
    innovation = covariances[:, :4, :4] + noise
    gain = np.linalg.solve(innovation, covariances[:, :4, :]).transpose(0, 2, 1)
    residual = (boxes - means[:, :4])[..., None]
    new_means = means + (gain @ residual)[..., 0]
    return new_means, covariances - gain @ innovation @ gain.transpose(0, 2, 1)


def apply_affine(means, covariances, affine):
    """Move the states by a 2x3 camera-motion matrix (rotation, uniform scale, shift)."""
    linear, shift = affine[:, :2], affine[:, 2]
    transform = np.zeros((8, 8))
    transform[:2, :2] = transform[4:6, 4:6] = linear
    transform[2:4, 2:4] = transform[6:8, 6:8] = np.eye(2) * np.sqrt(abs(np.linalg.det(linear)))
    means = means @ transform.T
    means[:, :2] += shift
    return means, transform @ covariances @ transform.T
