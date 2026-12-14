"""Unit tests for Bayesian-RUA (MDA / BED / Local BO / Depth Calibrator)."""

from __future__ import annotations

import math
import numpy as np

from bayesian_rua.mda import (
    BayesianDepthCalibrator,
    BayesianGraspOffsetOptimizer,
    BayesianMDAController,
    CellEvidence,
    HYPOTHESES,
    PerceptionPerturber,
)
from bayesian_rua.geometry import Camera


def _make_camera(name: str, eye: np.ndarray, target: np.ndarray, fx: float = 400.0, size: int = 512) -> Camera:
    """Build a MuJoCo-style pinhole camera (looks along -z, +y up) at ``eye`` pointing to ``target``."""
    forward = target - eye
    forward = forward / np.linalg.norm(forward)
    z_axis = -forward  # camera looks along -z
    up = np.array([0.0, 0.0, 1.0])
    if abs(float(np.dot(z_axis, up))) > 0.98:
        up = np.array([1.0, 0.0, 0.0])
    x_axis = np.cross(up, z_axis)
    x_axis /= np.linalg.norm(x_axis)
    y_axis = np.cross(z_axis, x_axis)
    pose = np.eye(4)
    pose[:3, 0] = x_axis
    pose[:3, 1] = y_axis
    pose[:3, 2] = z_axis
    pose[:3, 3] = eye
    return Camera(name, fx, pose, size, size)


def test_depth_calibrator_recovers_systematic_bias():
    true_pt = np.array([0.55, 0.02, 0.04])
    cam1 = _make_camera("agentview", np.array([1.15, 0.0, 0.55]), true_pt)
    cam2 = _make_camera("wrist", np.array([0.48, 0.14, 0.30]), true_pt)

    px1 = cam1.pixel(true_pt)
    px2 = cam2.pixel(true_pt)
    assert px1 is not None and px2 is not None

    true_d1 = float((true_pt - cam1.pose[:3, 3]) @ (-cam1.pose[:3, 2]))
    true_d2 = float((true_pt - cam2.pose[:3, 3]) @ (-cam2.pose[:3, 2]))
    injected_bias = 0.035  # +3.5 cm depth bias

    cal = BayesianDepthCalibrator()
    res = cal.update_from_two_views(
        "agentview", cam1, px1, true_d1 + injected_bias,
        "wrist", cam2, px2, true_d2 + injected_bias,
    )
    assert res["valid"] is True
    assert res["angle_deg"] > 20.0
    assert np.linalg.norm(np.asarray(res["p_ray"]) - true_pt) < 1e-3
    assert cal.has_confident_bias("agentview")
    mu, std = cal.bias_estimate("agentview")
    assert abs(mu - injected_bias) < 0.004
    assert std < 0.01

    # Verify depth correction removes almost all bias
    noisy_img = np.full((32, 32), true_d1 + injected_bias, dtype=np.float32)
    fixed = cal.correct_depth(noisy_img, cam="agentview")
    assert abs(float(fixed[0, 0]) - true_d1) < 0.004


def test_grasp_offset_bo_avoids_failed_points():
    opt = BayesianGraspOffsetOptimizer()
    opt.observe("mug", np.array([0.0, 0.0, 0.0]), -1.0)
    sug1, _ = opt.suggest("mug", prefer_lower_z=True)
    assert np.linalg.norm(sug1) > 0.005
    assert sug1[2] <= 0.0  # should prefer downward z after empty grasp

    opt.observe("mug", sug1, -1.0)
    sug2, _ = opt.suggest("mug", prefer_lower_z=True)
    assert np.linalg.norm(sug2 - sug1) > 0.005


def test_mda_belief_update_eig_and_m_open():
    ctrl = BayesianMDAController(active_probe=True)
    assert ctrl.belief[0] > 0.65

    # Empty close -> posterior should shift sharply away from nominal toward depth_bias / grasp_offset
    ev1 = CellEvidence(gripper_close_calls=1, gripper_empty_close=1, measure_single_view=1)
    u1 = ctrl.update_belief(ev1)
    assert u1["belief"]["nominal"] < 0.25
    assert u1["belief"]["depth_bias"] + u1["belief"]["grasp_offset"] > 0.60

    eig_probe = ctrl.expected_information_gain("active_viewpoint_triangulate")
    assert eig_probe > 0.1

    act, scores = ctrl.select_intervention(allow_active_probe=True, m_open=False)
    assert act in ("active_viewpoint_triangulate", "bayesian_offset_probe")
    assert scores[act]["eig_bits"] >= 0.0

    # Repeated unexplained failures trigger M-open
    ev2 = CellEvidence(gripper_close_calls=1, gripper_empty_close=1, repeated_target_fail=True)
    u2 = ctrl.update_belief(ev2)
    assert u2["m_open"] is True
    assert ctrl.m_open_count >= 1


def test_perception_perturber_determinism_and_noop():
    noop = PerceptionPerturber()
    assert not noop.active
    arr = np.full((16, 16), 0.75, dtype=np.float32)
    assert np.array_equal(noop.perturb_depth(arr, cam="agentview", step=0), arr)

    p = PerceptionPerturber(depth_bias_m=0.03, depth_noise_m=0.005, sam3_drop_prob=0.5, episode_seed=7, task_name="t0")
    assert p.active
    out1 = p.perturb_depth(arr, cam="agentview", step=3)
    out2 = p.perturb_depth(arr, cam="agentview", step=3)
    assert np.array_equal(out1, out2)
    assert abs(float(out1.mean()) - 0.78) < 0.003


def test_raw_depth_prevents_double_subtraction():
    from bayesian_rua.depth_view import DepthView

    true_pt = np.array([0.55, 0.02, 0.04])
    cam1 = _make_camera("agentview", np.array([1.15, 0.0, 0.55]), true_pt)
    cam2 = _make_camera("wrist", np.array([0.48, 0.14, 0.30]), true_pt)
    px1 = cam1.pixel(true_pt)
    px2 = cam2.pixel(true_pt)
    true_d1 = float((true_pt - cam1.pose[:3, 3]) @ (-cam1.pose[:3, 2]))
    true_d2 = float((true_pt - cam2.pose[:3, 3]) @ (-cam2.pose[:3, 2]))
    bias = 0.035

    cal = BayesianDepthCalibrator()
    img = np.zeros((512, 512, 3), dtype=np.uint8)
    rob = np.zeros((512, 512), dtype=bool)
    raw1 = np.full((512, 512), true_d1 + bias, dtype=np.float32)
    raw2 = np.full((512, 512), true_d2 + bias, dtype=np.float32)

    for _ in range(3):
        v1 = DepthView("agentview", img, cal.correct_depth(raw1, cam="agentview"), cam1, rob, raw_depth=raw1)
        v2 = DepthView("wrist", img, cal.correct_depth(raw2, cam="wrist"), cam2, rob, raw_depth=raw2)
        cal.update_from_two_views("agentview", cam1, px1, v1.raw_depth_at(px1),
                                  "wrist", cam2, px2, v2.raw_depth_at(px2))

    mu, _ = cal.bias_estimate("agentview")
    assert abs(mu - bias) < 0.002
    assert abs(float(v1.depth_at(px1)) - true_d1) < 0.003


def test_bayesian_mixture_calibrator_from_rendered_plane():
    from bayesian_rua.depth_view import DepthView

    # Build a textured horizontal plane at z=0.0 viewed by two cameras with realistic parallax
    cam_w = _make_camera("wrist", np.array([0.50, 0.05, 0.35]), np.array([0.55, 0.0, 0.0]), fx=260.0, size=128)
    cam_a = _make_camera("agentview", np.array([1.10, 0.0, 0.55]), np.array([0.55, 0.0, 0.0]), fx=260.0, size=128)

    def render_plane(cam: Camera, bias_m: float):
        h, w = cam.height, cam.width
        ys, xs = np.mgrid[0:h, 0:w]
        ux = (xs - cam.cx) / cam.fx
        uy = -(ys - cam.cy) / cam.fy
        uz = -np.ones_like(ux)
        rays = np.stack([ux, uy, uz], axis=-1) @ cam.pose[:3, :3].T
        o = cam.pose[:3, 3]
        t = (0.0 - o[2]) / np.where(np.abs(rays[..., 2]) > 1e-6, rays[..., 2], -1e-6)
        pts = o + rays * t[..., None]
        # True optical-axis depth = t (since uz = -1 in camera frame)
        d = np.where((t > 0.05) & (t < 3.0), t + bias_m, 0.0).astype(np.float32)
        # Deterministic textured checkerboard pattern on the table
        pat = ((np.sin(pts[..., 0] * 35.0) * np.cos(pts[..., 1] * 35.0)) * 0.5 + 0.5)
        img = np.stack([
            (80 + 140 * pat).astype(np.uint8),
            (100 + 100 * (np.sin(pts[..., 0] * 20.0 + 1.0) * 0.5 + 0.5)).astype(np.uint8),
            (120 + 90 * (np.cos(pts[..., 1] * 25.0) * 0.5 + 0.5)).astype(np.uint8),
        ], axis=-1)
        rob = np.zeros((h, w), dtype=bool)
        return DepthView(cam.name, img, d, cam, rob, step=0, raw_depth=d)

    # 1. Clean (0.0 cm bias) -> should NOT trigger confident bias
    cal_clean = BayesianDepthCalibrator()
    r0 = cal_clean.calibrate_from_views({"wrist": render_plane(cam_w, 0.0), "agentview": render_plane(cam_a, 0.0)})
    assert r0["valid"] is True
    assert abs(r0["mu_cm"]) < 0.5
    assert not cal_clean.has_confident_bias()

    # 2. Biased (+3.5 cm bias) -> should recover +3.5 cm within 0.4 cm and trigger confident bias
    cal_bias = BayesianDepthCalibrator()
    r1 = cal_bias.calibrate_from_views({"wrist": render_plane(cam_w, 0.035), "agentview": render_plane(cam_a, 0.035)})
    assert r1["valid"] is True
    assert abs(r1["mu_cm"] - 3.5) < 0.4
    assert cal_bias.has_confident_bias()
