"""Lightweight RGB-D view container compatible with the Bayesian-RUA core.

This is a self-contained subset of Fast-RUA's ``DepthView`` (camera picture, calibrated depth,
optional uncalibrated raw depth, robot mask and camera model).  It is used by
``BayesianDepthCalibrator`` and by the unit tests; full harness implementations can pass any
object exposing the same attributes (``image``, ``depth``, ``camera``, ``robot``, ``step`` and
optionally ``raw_depth``).
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .geometry import Camera

#: Depth readings (m) outside this range are treated as invalid.
NEAR, FAR = 0.02, 8.0
#: Depth readings of a pixel are the median of this window (pixels) on the pixel's surface.
WINDOW = 5
#: Minimum outline pixel count kept after erosion.
MIN_PIXELS = 12
#: Points of one outline farther than this (m, or OUTLIER_MADS deviations) from its median
#: depth are background seen past the object's edge.
OUTLIER_M = 0.04
OUTLIER_MADS = 4.0
#: Ring band around an outline (pixels out from the outline).
RING_GAP, RING_PX = 2, 6


@dataclass
class DepthView:
    """One camera's RGB-D pictures at one simulation step."""

    cam: str
    image: np.ndarray  # RGB uint8 (H, W, 3)
    depth: np.ndarray  # float32 (H, W): metres along the optical axis
    camera: Camera
    robot: np.ndarray  # bool (H, W): the robot's own pixels
    step: int = 0
    frame_id: str = ""
    raw_depth: np.ndarray | None = None  # uncalibrated sensor depth before calibration

    def valid(self) -> np.ndarray:
        d = self.depth
        return np.isfinite(d) & (d > NEAR) & (d < FAR)

    def back_project(self, xs: np.ndarray, ys: np.ndarray, depth: np.ndarray) -> np.ndarray:
        cam = self.camera
        local = np.stack(
            [(xs - cam.cx) / cam.fx * depth, -(ys - cam.cy) / cam.fy * depth, -depth], axis=1
        )
        return local @ cam.pose[:3, :3].T + cam.pose[:3, 3]

    def points(self, pixels: np.ndarray, *, robot_too: bool = False) -> np.ndarray:
        """World points (N, 3) of an outline's pixels that have depth, background past the edge left out."""
        m = np.asarray(pixels, bool) & self.valid()
        if not robot_too:
            m &= ~self.robot
        inner = cv2.erode(m.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        if np.count_nonzero(inner) >= max(MIN_PIXELS, 0.3 * np.count_nonzero(m)):
            m = inner
        ys, xs = np.nonzero(m)
        if not len(xs):
            return np.zeros((0, 3))
        d = self.depth[ys, xs].astype(float)
        mid = float(np.median(d))
        mad = 1.4826 * float(np.median(np.abs(d - mid)))
        keep = np.abs(d - mid) <= max(OUTLIER_M, OUTLIER_MADS * mad)
        return self.back_project(xs[keep].astype(float), ys[keep].astype(float), d[keep])

    def ring(self, pixels: np.ndarray) -> np.ndarray:
        """World points (N, 3) of the band of pixels around an outline (RING_GAP to
        RING_GAP + RING_PX pixels out), the robot left out."""
        m = np.asarray(pixels, bool).astype(np.uint8)
        near = cv2.dilate(m, np.ones((2 * RING_GAP + 1,) * 2, np.uint8)).astype(bool)
        far = cv2.dilate(m, np.ones((2 * (RING_GAP + RING_PX) + 1,) * 2, np.uint8)).astype(bool)
        ys, xs = np.nonzero(far & ~near & self.valid() & ~self.robot)
        return self.back_project(
            xs.astype(float), ys.astype(float), self.depth[ys, xs].astype(float)
        )

    def depth_at(self, xy, *, robot_too: bool = False) -> float | None:
        """Depth (m) at a pixel: median of readings in a small window within 2 cm of the
        pixel's own reading (so an edge does not mix two surfaces)."""
        h, w = self.depth.shape
        xi, yi = int(round(float(xy[0]))), int(round(float(xy[1])))
        if not (0 <= xi < w and 0 <= yi < h):
            return None
        r = WINDOW // 2
        rows = slice(max(0, yi - r), min(h, yi + r + 1))
        cols = slice(max(0, xi - r), min(w, xi + r + 1))
        d = self.depth[rows, cols]
        ok = self.valid()[rows, cols]
        if not (robot_too or self.robot[yi, xi]):
            ok &= ~self.robot[rows, cols]
        if not np.count_nonzero(ok):
            return None
        if ok[yi - rows.start, xi - cols.start]:
            ok &= np.abs(d - self.depth[yi, xi]) < 0.02
        return float(np.median(d[ok]))

    def raw_depth_at(self, xy, *, robot_too: bool = False) -> float | None:
        """Depth (m) at a pixel from the raw (uncalibrated) sensor depth map when available."""
        if self.raw_depth is None:
            return self.depth_at(xy, robot_too=robot_too)
        raw = self.raw_depth
        h, w = raw.shape
        xi, yi = int(round(float(xy[0]))), int(round(float(xy[1])))
        if not (0 <= xi < w and 0 <= yi < h):
            return None
        r = WINDOW // 2
        rows = slice(max(0, yi - r), min(h, yi + r + 1))
        cols = slice(max(0, xi - r), min(w, xi + r + 1))
        d = raw[rows, cols]
        ok = np.isfinite(d) & (d > NEAR) & (d < FAR)
        if not (robot_too or self.robot[yi, xi]):
            ok &= ~self.robot[rows, cols]
        if not np.count_nonzero(ok):
            return None
        if ok[yi - rows.start, xi - cols.start]:
            ok &= np.abs(d - raw[yi, xi]) < 0.02
        return float(np.median(d[ok]))
