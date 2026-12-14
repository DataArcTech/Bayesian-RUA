"""Minimal self-contained pinhole camera geometry utilities for Bayesian-RUA.

Extracted from the Fast-RUA harness camera model so that the Bayesian epistemic control core
has no dependency on the full simulator harness.  Conventions match MuJoCo/OpenGL:

- A camera looks along its own ``-z`` axis with ``+y`` pointing up the picture.
- ``pose`` is a 4x4 camera-to-world transform.
- Pixel ``(0, 0)`` is the top-left pixel centre; the optical axis passes through
  ``((width - 1) / 2, (height - 1) / 2)`` when no explicit intrinsic matrix is supplied.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Camera:
    """Pinhole camera model in the world frame."""

    name: str
    focal: float
    pose: np.ndarray  # 4x4 camera-to-world
    width: int = 640
    height: int = 480
    #: Optional full intrinsic matrix; without it fx = fy = focal and the optical axis
    #: passes through the centre of the image.
    k: np.ndarray | None = field(default=None, kw_only=True)

    def __post_init__(self) -> None:
        if self.k is not None:
            self.k = np.asarray(self.k, float)

    @classmethod
    def from_cv(cls, name: str, k, t_world_camera, width: int, height: int) -> "Camera":
        """Build a camera from OpenCV-style intrinsics ``k`` and camera-to-world pose with
        the camera's x right, y down and z forward."""
        k = np.asarray(k, float)
        pose = np.asarray(t_world_camera, float) @ np.diag([1.0, -1.0, -1.0, 1.0])
        return cls(name, float(k[0, 0]), pose, width, height, k=k)

    @property
    def fx(self) -> float:
        return self.focal if self.k is None else float(self.k[0, 0])

    @property
    def fy(self) -> float:
        return self.focal if self.k is None else float(self.k[1, 1])

    @property
    def cx(self) -> float:
        return (self.width - 1) / 2.0 if self.k is None else float(self.k[0, 2])

    @property
    def cy(self) -> float:
        return (self.height - 1) / 2.0 if self.k is None else float(self.k[1, 2])

    @property
    def position(self) -> np.ndarray:
        return self.pose[:3, 3]

    @property
    def axis(self) -> np.ndarray:
        """Unit vector the camera looks along (world)."""
        return -self.pose[:3, 2]

    def to_camera(self, points) -> np.ndarray:
        p = np.asarray(points, float).reshape(-1, 3)
        return (p - self.pose[:3, 3]) @ self.pose[:3, :3]

    def project(self, points) -> tuple[np.ndarray, np.ndarray]:
        """Project world points to ``(pixels (N, 2) as (x, y), depth (N,))``."""
        local = self.to_camera(points)
        depth = -local[:, 2]
        safe = np.where(np.abs(depth) < 1e-9, 1e-9, depth)
        x = self.fx * local[:, 0] / safe + self.cx
        y = -self.fy * local[:, 1] / safe + self.cy
        return np.stack([x, y], axis=1), depth

    def pixel(self, point) -> tuple[float, float] | None:
        """Pixel of one world point, or None when it is behind the camera or out of frame."""
        px, depth = self.project(point)
        if depth[0] <= 1e-6:
            return None
        x, y = float(px[0, 0]), float(px[0, 1])
        if not (-0.5 <= x <= self.width - 0.5 and -0.5 <= y <= self.height - 0.5):
            return None
        return (x, y)

    def rays(self, pixels) -> np.ndarray:
        """Unit world directions of the rays through pixels ``(N, 2)`` as ``(x, y)``."""
        px = np.asarray(pixels, float).reshape(-1, 2)
        local = np.stack(
            [
                (px[:, 0] - self.cx) / self.fx,
                -(px[:, 1] - self.cy) / self.fy,
                -np.ones(len(px)),
            ],
            axis=1,
        )
        world = local @ self.pose[:3, :3].T
        return world / np.linalg.norm(world, axis=1, keepdims=True)

    def ray(self, pixel) -> tuple[np.ndarray, np.ndarray]:
        return self.position.copy(), self.rays([pixel])[0]

    def on_plane(self, pixels, z: float) -> np.ndarray:
        """Where the rays through pixels meet the horizontal plane at height ``z`` (NaN if not)."""
        d = self.rays(pixels)
        o = self.position
        with np.errstate(divide="ignore", invalid="ignore"):
            t = (z - o[2]) / d[:, 2]
        t = np.where((t > 0) & np.isfinite(t), t, np.nan)
        return o + d * t[:, None]


def triangulate(o1, d1, o2, d2) -> tuple[np.ndarray, float, float]:
    """Midpoint of the closest approach of two rays, the gap between them (m) and the angle
    between them (degrees)."""
    o1, d1, o2, d2 = (np.asarray(v, float) for v in (o1, d1, o2, d2))
    w = o1 - o2
    a, b, c = d1 @ d1, d1 @ d2, d2 @ d2
    d, e = d1 @ w, d2 @ w
    den = a * c - b * b
    if abs(den) < 1e-12:
        t1, t2 = 0.0, e / c
    else:
        t1 = (b * e - c * d) / den
        t2 = (a * e - b * d) / den
    p1, p2 = o1 + t1 * d1, o2 + t2 * d2
    angle = math.degrees(math.acos(max(-1.0, min(1.0, float(b / math.sqrt(a * c))))))
    return (p1 + p2) / 2.0, float(np.linalg.norm(p1 - p2)), angle
