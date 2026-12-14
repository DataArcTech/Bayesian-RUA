"""Bayesian-RUA (Phase 1): Principled MDA / BED + In-Episode Local BO for Robot-Use Agents.

Implements four strictly non-privileged, single-episode components:
1. PerceptionPerturber: deterministic seeded RGB-D bias / noise / SAM3 dropout injector for
   controlled stress-testing of perception robustness (no-op when all parameters are 0).
2. BayesianDepthCalibrator: conjugate Gaussian posterior over systematic RGB-D depth bias
   updated from depth-free two-view ray triangulation (immune to depth bias).
3. BayesianGraspOffsetOptimizer: lightweight RBF Gaussian Process + UCB over local 3D grasp
   offsets (dx, dy, dz) so failed grasps systematically explore better offsets instead of looping.
4. BayesianMDAController: discrete Bayesian belief over competing failure hypotheses
   (nominal, depth_bias, occlusion, grasp_offset, kinematic_block), exact Expected Information
   Gain (BED) + Expected Task Gain (BO) − Cost intervention selection, M-open PPC surprise
   escalation, and active wrist-viewpoint verification.
"""

from __future__ import annotations

import hashlib
import math
import re
import time
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

from .geometry import triangulate


HYPOTHESES: tuple[str, ...] = (
    "nominal",
    "depth_bias",
    "occlusion",
    "grasp_offset",
    "kinematic_block",
)

# Prior distribution over competing physical/perception failure modes at episode / subgoal start.
DEFAULT_PRIOR = np.array([0.70, 0.08, 0.08, 0.08, 0.06], dtype=np.float64)

# Candidate single-episode interventions evaluated by the unified BO + BED objective:
#   U(a) = E[Delta R | a, P_t] + lambda_eig * I(H; Y_a | P_t) - gamma_cost * C(a)
INTERVENTIONS: tuple[str, ...] = (
    "continue",
    "active_viewpoint_triangulate",
    "bayesian_offset_probe",
    "kinematic_escape",
    "m_open_replan",
)


def _entropy_bits(probs: np.ndarray) -> float:
    p = np.asarray(probs, dtype=np.float64)
    p = p[p > 1e-12]
    return float(-np.sum(p * np.log2(p)))


def _normalize(probs: np.ndarray) -> np.ndarray:
    p = np.maximum(np.asarray(probs, dtype=np.float64), 1e-9)
    return p / float(p.sum())


def _deterministic_seed(*parts: Any) -> int:
    h = hashlib.sha256(":".join(str(x) for x in parts).encode("utf-8")).digest()
    return int.from_bytes(h[:4], "little")


# --------------------------------------------------------------------------------------------------
# 1. Deterministic Perception Stress-Test Perturber (identical for Baseline & Bayesian-RUA)
# --------------------------------------------------------------------------------------------------


@dataclass
class PerceptionPerturber:
    """Injects realistic RGB-D depth bias, Gaussian depth noise, and SAM3 mask dropout.

    All perturbations are deterministically seeded from (episode_seed, step, cam) so paired
    evaluations of Baseline and Bayesian-RUA face identical physical sensor errors.
    """

    depth_bias_m: float = 0.0
    depth_noise_m: float = 0.0
    sam3_drop_prob: float = 0.0
    episode_seed: int = 0
    task_name: str = ""

    @property
    def active(self) -> bool:
        return (
            abs(self.depth_bias_m) > 1e-9
            or self.depth_noise_m > 1e-9
            or self.sam3_drop_prob > 1e-9
        )

    def perturb_depth(self, depth: np.ndarray, *, cam: str, step: int) -> np.ndarray:
        if abs(self.depth_bias_m) <= 1e-9 and self.depth_noise_m <= 1e-9:
            return depth
        out = np.asarray(depth, dtype=np.float32).copy()
        valid = np.isfinite(out) & (out > 0.02) & (out < 8.0)
        if not np.any(valid):
            return out
        if abs(self.depth_bias_m) > 1e-9:
            # Systematic optical-axis bias (mimics calibration drift / reflective stereo offset).
            # Apply slightly stronger bias on external view than close-up wrist view if both exist,
            # or uniform optical-axis offset when specified.
            out[valid] += np.float32(self.depth_bias_m)
        if self.depth_noise_m > 1e-9:
            rng = np.random.default_rng(_deterministic_seed(self.task_name, self.episode_seed, cam, step, "depth"))
            noise = rng.normal(0.0, self.depth_noise_m, size=int(np.count_nonzero(valid))).astype(np.float32)
            out[valid] += noise
        out[valid] = np.clip(out[valid], 0.025, 7.99)
        return out

    def filter_sam3_segments(self, segments: list, *, cam: str, step: int, prompt_key: str) -> list:
        if self.sam3_drop_prob <= 1e-9 or not segments:
            return segments
        rng = np.random.default_rng(
            _deterministic_seed(self.task_name, self.episode_seed, cam, step, prompt_key, "sam3")
        )
        # Drop detections on distant external cameras with probability sam3_drop_prob
        # (simulates partial occlusion / glare on fixed cameras while wrist re-inspection can recover).
        if cam in ("agentview", "head", "left", "right"):
            if float(rng.random()) < self.sam3_drop_prob:
                return []
        return segments


# --------------------------------------------------------------------------------------------------
# 2. Conjugate Bayesian 3D Depth-Bias Calibrator (Cross-View Ray Triangulation vs Depth)
# --------------------------------------------------------------------------------------------------


class BayesianDepthCalibrator:
    """Maintains an online conjugate Gaussian posterior over per-camera optical-axis depth bias
    and world-frame 3D residual:
        b_cam ~ Normal(mu, sigma^2)

    Updated strictly from depth-free two-view stereo ray triangulation (agentview + wrist)
    versus RGB-D depth back-projection of the same object. Zero privileged ground truth.
    """

    def __init__(
        self,
        *,
        prior_std_m: float = 0.04,
        obs_std_m: float = 0.008,
        min_parallax_deg: float = 10.0,
        max_ray_gap_m: float = 0.025,
    ):
        self.prior_std_m = float(prior_std_m)
        self.obs_std_m = float(obs_std_m)
        self.min_parallax_deg = float(min_parallax_deg)
        self.max_ray_gap_m = float(max_ray_gap_m)

        # Scalar optical-axis depth bias posterior per camera: mu (m), var (m^2)
        self._mu: dict[str, float] = {}
        self._var: dict[str, float] = {}
        self._n: dict[str, int] = {}
        # Also track a global shared bias posterior (for cameras sharing depth sensor bias)
        self.global_mu: float = 0.0
        self.global_var: float = prior_std_m ** 2
        self.global_n: int = 0
        self.calibrated_steps: set[int] = set()
        self.history: list[dict[str, Any]] = []

    def _ensure_cam(self, cam: str) -> None:
        if cam not in self._mu:
            self._mu[cam] = 0.0
            self._var[cam] = self.prior_std_m ** 2
            self._n[cam] = 0

    def bias_estimate(self, cam: str | None = None) -> tuple[float, float]:
        """Return (posterior_mean_bias_m, posterior_std_m) along the optical axis.
        Positive bias means depth readings are TOO LARGE (too far) by +mu metres."""
        if cam is not None and self._n.get(cam, 0) >= 1:
            return self._mu[cam], math.sqrt(self._var[cam])
        return self.global_mu, math.sqrt(self.global_var)

    def has_confident_bias(self, cam: str | None = None, min_bias_m: float = 0.012, min_snr: float = 2.0) -> bool:
        mu, std = self.bias_estimate(cam)
        return abs(mu) >= min_bias_m and abs(mu) / max(std, 1e-6) >= min_snr

    def calibrate_from_views(
        self,
        views: dict[str, Any],
        *,
        src_cam: str | None = None,
        dst_cam: str | None = None,
        n_samples: int = 1000,
    ) -> dict[str, Any]:
        """Exact 1D Bayesian Inlier-Outlier Mixture Grid Posterior over systematic depth bias b:
            P(b | I_1, I_2, D_1^raw, D_2^raw) proportional to P(b) * prod_i [(1-pi)*exp(-e_d^2/2s_d^2 - e_c^2/2s_c^2) + pi*p_out]

        Automatically selects the optimal multi-view camera pair (e.g., ('left', 'right') on RoboCasa
        or ('wrist', 'agentview') on LIBERO). Uses only calibrated cameras + raw RGB-D frames
        (zero simulator privilege). Runs in ~40-70 ms in vectorized NumPy and fuses into the online
        conjugate Gaussian posterior.
        """
        if src_cam is None or dst_cam is None:
            if "left" in views and "right" in views:
                src_cam, dst_cam = "left", "right"
            elif "wrist" in views and "agentview" in views:
                src_cam, dst_cam = "wrist", "agentview"
            else:
                cam_list = list(views.keys())
                if len(cam_list) < 2:
                    return {"valid": False, "reason": "missing_cams"}
                src_cam, dst_cam = cam_list[0], cam_list[1]
        if src_cam not in views or dst_cam not in views:
            return {"valid": False, "reason": "missing_cams"}
        v1, v2 = views[src_cam], views[dst_cam]
        step = int(getattr(v1, "step", -1))
        if step >= 0 and step in self.calibrated_steps:
            return {"valid": False, "reason": "already_calibrated_step"}

        d1_src = v1.raw_depth if getattr(v1, "raw_depth", None) is not None else v1.depth
        d2_src = v2.raw_depth if getattr(v2, "raw_depth", None) is not None else v2.depth
        if d1_src is None or d2_src is None:
            return {"valid": False, "reason": "no_depth"}

        t0 = time.monotonic()
        # 5x5 median denoising suppresses pixel-wise Gaussian noise while preserving systematic bias
        d1 = cv2.medianBlur(np.nan_to_num(np.asarray(d1_src, np.float32), nan=0.0), 5)
        d2 = cv2.medianBlur(np.nan_to_num(np.asarray(d2_src, np.float32), nan=0.0), 5)
        img1 = cv2.GaussianBlur(np.asarray(v1.image, np.float32) / 255.0, (5, 5), 1.0)
        img2 = cv2.GaussianBlur(np.asarray(v2.image, np.float32) / 255.0, (5, 5), 1.0)
        rob1 = np.asarray(v1.robot, bool)
        rob2 = np.asarray(v2.robot, bool)
        c1, c2 = v1.camera, v2.camera

        valid = (~rob1) & np.isfinite(d1) & (d1 > 0.05) & (d1 < 3.5)
        ys, xs = np.nonzero(valid)
        if len(xs) < 40:
            return {"valid": False, "reason": "too_few_valid_pixels"}
        if len(xs) > n_samples:
            idx = np.linspace(0, len(xs) - 1, n_samples, dtype=int)
            ys, xs = ys[idx], xs[idx]

        d1_raw = d1[ys, xs].astype(np.float64)
        col1 = img1[ys, xs]
        ux = (xs - c1.cx) / c1.fx
        uy = -(ys - c1.cy) / c1.fy
        uz = -np.ones_like(ux)
        ray_world = np.stack([ux, uy, uz], axis=1) @ c1.pose[:3, :3].T
        o1 = c1.pose[:3, 3]
        R2, t2 = c2.pose[:3, :3], c2.pose[:3, 3]
        h2, w2 = img2.shape[:2]

        grid = np.linspace(-0.08, 0.08, 81)  # 2 mm grid
        logp = -0.5 * (grid / 0.05) ** 2     # N(0, 5cm^2) prior
        sig_d, sig_c, p_out = 0.008, 0.08, 0.03
        scale = min(1.0, 150.0 / max(len(xs), 1))

        inlier_fracs = []
        for k, b in enumerate(grid):
            d_hyp = d1_raw - b
            X = o1 + ray_world * d_hyp[:, None]
            local2 = (X - t2) @ R2
            z2 = -local2[:, 2]
            iu = np.rint(local2[:, 0] / np.maximum(z2, 1e-6) * c2.fx + c2.cx).astype(int)
            iv = np.rint(-local2[:, 1] / np.maximum(z2, 1e-6) * c2.fy + c2.cy).astype(int)
            ok = (d_hyp > 0.04) & (z2 > 0.05) & (iu >= 1) & (iu < w2 - 1) & (iv >= 1) & (iv < h2 - 1)
            lik = np.full(len(xs), p_out, dtype=np.float64)
            if np.any(ok):
                iu_o, iv_o = iu[ok], iv[ok]
                vis = (~rob2[iv_o, iu_o]) & (d2[iv_o, iu_o] > 0.05) & (d2[iv_o, iu_o] < 4.0)
                idx_ok = np.nonzero(ok)[0][vis]
                if len(idx_ok):
                    iu_v, iv_v = iu[idx_ok], iv[idx_ok]
                    d_err = (d2[iv_v, iu_v].astype(np.float64) - b) - z2[idx_ok]
                    c_err = np.linalg.norm(col1[idx_ok] - img2[iv_v, iu_v], axis=1)
                    inl = np.exp(-0.5 * (d_err / sig_d) ** 2 - 0.5 * (c_err / sig_c) ** 2)
                    lik[idx_ok] = (1.0 - p_out) * inl + p_out
            logp[k] += scale * float(np.sum(np.log(lik)))
            inlier_fracs.append(float(np.mean(lik > 0.35)))

        logp -= float(np.max(logp))
        post = np.exp(logp)
        post /= float(np.sum(post))
        mu = float(np.sum(post * grid))
        var = float(np.sum(post * (grid - mu) ** 2))
        std = math.sqrt(max(var, 1e-8))
        best_inl = max(inlier_fracs) if inlier_fracs else 0.0
        dt_ms = round((time.monotonic() - t0) * 1000.0, 1)

        info: dict[str, Any] = {
            "valid": bool(best_inl >= 0.025 and std <= 0.015),
            "method": "bayesian_mixture_warp",
            "step": step,
            "mu_cm": round(100.0 * mu, 2),
            "std_cm": round(100.0 * std, 2),
            "inlier_frac": round(best_inl, 3),
            "ms": dt_ms,
        }
        if step >= 0:
            self.calibrated_steps.add(step)
        if not info["valid"]:
            self.history.append(info)
            return info

        # Fuse measurement (mu, obs_var) into conjugate Gaussian posterior (floor std at 2 mm)
        obs_var = max(var, 0.0025 ** 2)
        prec_obs = 1.0 / obs_var
        g_prior = 1.0 / self.global_var
        self.global_var = 1.0 / (g_prior + prec_obs)
        self.global_mu = self.global_var * (g_prior * self.global_mu + prec_obs * mu)
        self.global_n += 1

        for cam in views.keys():
            self._ensure_cam(cam)
            c_prior = 1.0 / self._var[cam]
            self._var[cam] = 1.0 / (c_prior + prec_obs)
            self._mu[cam] = self._var[cam] * (c_prior * self._mu[cam] + prec_obs * mu)
            self._n[cam] += 1

        info["post_mu_cm"] = round(100.0 * self.global_mu, 2)
        info["post_std_cm"] = round(100.0 * math.sqrt(self.global_var), 2)
        self.history.append(info)
        return info

    def update_from_two_views(
        self,
        cam1: str,
        camera1: Any,
        px1: tuple[float, float],
        depth1_m: float | None,
        cam2: str,
        camera2: Any,
        px2: tuple[float, float],
        depth2_m: float | None,
    ) -> dict[str, Any]:
        """Triangulate the 3D point from two RGB camera rays (depth-free!) and update the
        Gaussian posterior on each camera's optical-axis depth bias."""
        (o1, d1) = camera1.ray(px1)
        (o2, d2) = camera2.ray(px2)
        p_ray, gap_m, angle_deg = triangulate(o1, d1, o2, d2)

        in_front = float((p_ray - o1) @ d1) > 0.02 and float((p_ray - o2) @ d2) > 0.02
        valid = in_front and angle_deg >= self.min_parallax_deg and gap_m <= self.max_ray_gap_m
        info: dict[str, Any] = {
            "valid": valid,
            "p_ray": tuple(round(float(v), 4) for v in p_ray),
            "gap_mm": round(1000.0 * float(gap_m), 2),
            "angle_deg": round(float(angle_deg), 1),
            "updates": {},
        }
        if not valid:
            return info

        # True optical-axis distance along camera -z axis for each view
        obs_var = self.obs_std_m ** 2 + (0.5 * float(gap_m)) ** 2
        for cam, camera, d_meas in ((cam1, camera1, depth1_m), (cam2, camera2, depth2_m)):
            if d_meas is None or not math.isfinite(d_meas):
                continue
            # Camera optical axis in world frame is -pose[:3, 2]
            optical_axis = -camera.pose[:3, 2]
            d_ray = float((p_ray - camera.pose[:3, 3]) @ optical_axis)
            if d_ray <= 0.02:
                continue
            # Observed bias = measured_depth - true_ray_depth
            y_bias = float(d_meas) - d_ray
            if abs(y_bias) > 0.25:
                # Extreme outlier (wrong mask correspondence) — skip update
                continue

            self._ensure_cam(cam)
            prec_prior = 1.0 / self._var[cam]
            prec_obs = 1.0 / obs_var
            new_var = 1.0 / (prec_prior + prec_obs)
            new_mu = new_var * (prec_prior * self._mu[cam] + prec_obs * y_bias)
            self._mu[cam] = new_mu
            self._var[cam] = new_var
            self._n[cam] += 1

            # Update shared/global posterior (hierarchical pooling across cameras)
            g_prior = 1.0 / self.global_var
            self.global_var = 1.0 / (g_prior + prec_obs)
            self.global_mu = self.global_var * (g_prior * self.global_mu + prec_obs * y_bias)
            self.global_n += 1

            info["updates"][cam] = {
                "d_meas": round(float(d_meas), 4),
                "d_ray": round(d_ray, 4),
                "y_bias_cm": round(100.0 * y_bias, 2),
                "post_mu_cm": round(100.0 * new_mu, 2),
                "post_std_cm": round(100.0 * math.sqrt(new_var), 2),
            }

        self.history.append(info)
        return info

    def correct_depth(self, depth: np.ndarray, *, cam: str) -> np.ndarray:
        """Apply adaptive edge-preserving median denoising when high pixel-wise sensor noise is
        detected (non-privileged local MAD > 2.5 mm), and subtract posterior-estimated systematic
        depth bias when confidently detected."""
        arr = np.asarray(depth, dtype=np.float32)
        valid = np.isfinite(arr) & (arr > 0.02) & (arr < 8.0)
        if not np.any(valid):
            return depth

        # Non-privileged sensor noise estimate via 3x3 local median residual MAD
        filled = np.where(valid, arr, 0.0).astype(np.float32)
        med3 = cv2.medianBlur(filled, 3)
        diff = np.abs(arr[valid] - med3[valid])
        noise_mad = 1.4826 * float(np.median(diff)) if len(diff) > 100 else 0.0
        has_bias = self.has_confident_bias(cam)

        if noise_mad < 0.0025 and not has_bias:
            return depth

        out = arr.copy()
        if noise_mad >= 0.0025:
            ok3 = valid & (med3 > 0.02) & (med3 < 8.0)
            out[ok3] = med3[ok3]
        if has_bias:
            mu, _ = self.bias_estimate(cam)
            out[valid] = np.clip(out[valid] - np.float32(mu), 0.025, 7.99)
        return out

    def summary(self) -> dict[str, Any]:
        return {
            "global_mu_cm": round(100.0 * self.global_mu, 2),
            "global_std_cm": round(100.0 * math.sqrt(self.global_var), 2),
            "global_n": self.global_n,
            "per_cam": {
                c: {
                    "mu_cm": round(100.0 * self._mu[c], 2),
                    "std_cm": round(100.0 * math.sqrt(self._var[c]), 2),
                    "n": self._n[c],
                }
                for c in sorted(self._mu)
            },
        }


# --------------------------------------------------------------------------------------------------
# 3. In-Episode Local BO (RBF Gaussian Process + UCB) over 3D Grasp Offsets
# --------------------------------------------------------------------------------------------------


class BayesianGraspOffsetOptimizer:
    """Lightweight RBF Gaussian Process + UCB over 3D grasp offsets (dx, dy, dz) in metres.

    Conditions on failed/slipped grasp attempts around a target so the agent systematically
    probes high-UCB unexplored offsets rather than repeating the exact same failing coordinates.
    """

    def __init__(
        self,
        *,
        lengthscale: float = 0.018,
        noise_var: float = 0.04,
        beta: float = 2.0,
    ):
        self.lengthscale = float(lengthscale)
        self.noise_var = float(noise_var)
        self.beta = float(beta)
        self._obs: dict[str, list[tuple[np.ndarray, float]]] = {}
        # Compact deterministic candidate grid around nominal (0, 0, 0):
        # prioritizes slight z-down adjustments and small lateral shifts (<= 2.5 cm)
        grid = []
        for dz in (-0.015, -0.008, 0.0, 0.010):
            for dx in (-0.020, -0.010, 0.0, 0.010, 0.020):
                for dy in (-0.020, -0.010, 0.0, 0.010, 0.020):
                    if dx == 0.0 and dy == 0.0 and dz == 0.0:
                        continue
                    if math.hypot(dx, dy) <= 0.025:
                        grid.append((dx, dy, dz))
        self._candidates = np.asarray(grid, dtype=np.float64)

    def _kernel(self, A: np.ndarray, B: np.ndarray) -> np.ndarray:
        diff = A[:, None, :] - B[None, :, :]
        sq = np.sum(diff * diff, axis=-1)
        return np.exp(-0.5 * sq / (self.lengthscale ** 2))

    def observe(self, target_key: str, offset_xyz: np.ndarray, reward: float) -> None:
        self._obs.setdefault(target_key, []).append((np.asarray(offset_xyz, dtype=np.float64), float(reward)))

    def suggest(self, target_key: str, *, prefer_lower_z: bool = False) -> tuple[np.ndarray, float]:
        """Return (best_offset_xyz, ucb_score)."""
        obs = self._obs.get(target_key, [])
        C = self._candidates
        # Mild physical prior: small offsets near center are preferred unless ruled out;
        # if empty grasp above object, slight downward z gets a small prior boost.
        prior_mean = -2.0 * np.linalg.norm(C, axis=1)
        if prefer_lower_z:
            prior_mean = prior_mean + np.where(C[:, 2] < 0.0, 0.12, -0.05)

        if not obs:
            idx = int(np.argmax(prior_mean))
            return C[idx].copy(), float(prior_mean[idx])

        X = np.stack([x for x, _ in obs], axis=0)
        y = np.asarray([r for _, r in obs], dtype=np.float64)
        y_centered = y - (-2.0 * np.linalg.norm(X, axis=1))

        K = self._kernel(X, X) + self.noise_var * np.eye(len(X))
        K_s = self._kernel(C, X)
        alpha = np.linalg.solve(K, y_centered)
        mean = prior_mean + K_s @ alpha
        v = np.linalg.solve(K, K_s.T)
        var = np.maximum(1.0 - np.sum(K_s.T * v, axis=0), 1e-6)
        ucb = mean + math.sqrt(self.beta) * np.sqrt(var)

        # Penalize candidates within 5 mm of any previously failed point
        dists = np.linalg.norm(C[:, None, :] - X[None, :, :], axis=-1).min(axis=1)
        ucb = np.where(dists < 0.005, ucb - 10.0, ucb)

        idx = int(np.argmax(ucb))
        return C[idx].copy(), float(ucb[idx])

    def count(self, target_key: str) -> int:
        return len(self._obs.get(target_key, []))


# --------------------------------------------------------------------------------------------------
# 4. Bayesian MDA / BED Controller
# --------------------------------------------------------------------------------------------------


@dataclass
class CellEvidence:
    """Strictly observable signals parsed from one executed Python cell."""

    measure_calls: int = 0
    measure_not_found: int = 0
    measure_single_view: int = 0
    measure_low_score: int = 0
    measure_warnings: list[str] = field(default_factory=list)
    last_measured_label: str | None = None
    last_measured_center: tuple[float, float, float] | None = None
    last_measured_views: list[str] = field(default_factory=list)
    goto_calls: int = 0
    goto_blocked: int = 0
    goto_not_executed: int = 0
    goto_stalled: int = 0
    last_goto_target: tuple[float, float, float] | None = None
    gripper_close_calls: int = 0
    gripper_empty_close: int = 0
    gripper_held: int = 0
    dropped_or_slipped: int = 0
    repeated_target_fail: bool = False
    python_error: bool = False


class BayesianMDAController:
    """Model Discovery Agent + Bayesian Experiment Design controller for single-episode RUA."""

    # Observation likelihood matrix P(Y_a = outcome | H_k) for BED EIG computation.
    # Rows correspond to HYPOTHESES: (nominal, depth_bias, occlusion, grasp_offset, kinematic_block).
    _PROBE_LIKELIHOODS: dict[str, np.ndarray] = {
        # active_viewpoint_triangulate -> outcomes: (agree_ok, depth_discrepancy, new_object_revealed)
        "active_viewpoint_triangulate": np.array([
            [0.88, 0.07, 0.05],  # nominal
            [0.10, 0.85, 0.05],  # depth_bias
            [0.15, 0.10, 0.75],  # occlusion
            [0.75, 0.15, 0.10],  # grasp_offset
            [0.80, 0.10, 0.10],  # kinematic_block
        ], dtype=np.float64),
        # bayesian_offset_probe -> outcomes: (grasp_succeeds, still_empty, blocked_contact)
        "bayesian_offset_probe": np.array([
            [0.85, 0.10, 0.05],  # nominal
            [0.20, 0.70, 0.10],  # depth_bias
            [0.15, 0.75, 0.10],  # occlusion
            [0.75, 0.15, 0.10],  # grasp_offset
            [0.10, 0.15, 0.75],  # kinematic_block
        ], dtype=np.float64),
        # kinematic_escape -> outcomes: (path_clear, still_blocked)
        "kinematic_escape": np.array([
            [0.90, 0.10],  # nominal
            [0.60, 0.40],  # depth_bias
            [0.50, 0.50],  # occlusion
            [0.70, 0.30],  # grasp_offset
            [0.80, 0.20],  # kinematic_block
        ], dtype=np.float64),
        # m_open_replan -> outcomes: (new_strategy_works, fail)
        "m_open_replan": np.array([
            [0.50, 0.50],
            [0.55, 0.45],
            [0.65, 0.35],
            [0.60, 0.40],
            [0.75, 0.25],
        ], dtype=np.float64),
        "continue": np.array([
            [0.90, 0.10],
            [0.20, 0.80],
            [0.15, 0.85],
            [0.30, 0.70],
            [0.15, 0.85],
        ], dtype=np.float64),
    }

    # Expected immediate task-progress gain E[Delta R | a, H_k]
    _EXPECTED_GAIN: dict[str, np.ndarray] = {
        "continue": np.array([0.85, 0.10, 0.05, 0.20, 0.05]),
        "active_viewpoint_triangulate": np.array([0.10, 0.88, 0.82, 0.25, 0.10]),
        "bayesian_offset_probe": np.array([0.20, 0.25, 0.10, 0.85, 0.15]),
        "kinematic_escape": np.array([0.05, 0.10, 0.15, 0.15, 0.85]),
        "m_open_replan": np.array([0.05, 0.35, 0.45, 0.40, 0.55]),
    }

    # Action step / latency cost C(a)
    _ACTION_COST: dict[str, float] = {
        "continue": 0.0,
        "active_viewpoint_triangulate": 0.22,
        "bayesian_offset_probe": 0.12,
        "kinematic_escape": 0.14,
        "m_open_replan": 0.25,
    }

    def __init__(
        self,
        *,
        active_probe: bool = True,
        lambda_eig: float = 0.65,
        gamma_cost: float = 0.55,
        max_active_probes: int = 3,
        emit_state: bool = False,
        log=None,
    ):
        self.active_probe = bool(active_probe)
        self.lambda_eig = float(lambda_eig)
        self.gamma_cost = float(gamma_cost)
        self.max_active_probes = int(max_active_probes)
        self.emit_state = bool(emit_state)
        self.log = log or (lambda event: None)

        self.belief: np.ndarray = DEFAULT_PRIOR.copy()
        self.calibrator = BayesianDepthCalibrator()
        self.offset_opt = BayesianGraspOffsetOptimizer()

        self.active_probes_used: int = 0
        self.interventions_triggered: dict[str, int] = {}
        self.m_open_count: int = 0
        self.consecutive_failures: int = 0
        self.failed_targets: list[tuple[float, float, float]] = []
        self.last_target_label: str | None = None
        self.last_target_center: tuple[float, float, float] | None = None
        self.verified_labels: set[str] = set()
        self.turn_history: list[dict[str, Any]] = []

    def belief_dict(self) -> dict[str, float]:
        return {h: round(float(p), 4) for h, p in zip(HYPOTHESES, self.belief)}

    def entropy(self) -> float:
        return _entropy_bits(self.belief)

    def format_state_line(self) -> str:
        """Compact, strictly non-privileged posterior state telemetry for Phase-2 native belief policies."""
        mu_m, std_m = self.calibrator.bias_estimate()
        b = self.belief
        return (
            f"[BayesState] bias={mu_m*100:+.2f}±{std_m*100:.2f}cm(n={self.calibrator.global_n}) "
            f"P(nom={b[0]:.2f},bias={b[1]:.2f},occ={b[2]:.2f},off={b[3]:.2f},blk={b[4]:.2f}) "
            f"H={self.entropy():.2f}b fail_streak={self.consecutive_failures}"
        )

    def _with_state(self, note: str | None) -> str | None:
        if not self.emit_state:
            return note
        st = self.format_state_line()
        return f"{st}\n{note}" if note else st

    def expected_information_gain(self, action: str, belief: np.ndarray | None = None) -> float:
        """Exact conditional mutual information I(H; Y_a | P_t) in bits."""
        p_h = self.belief if belief is None else belief
        lik = self._PROBE_LIKELIHOODS[action]  # shape (|H|, |Y|)
        p_y = p_h @ lik
        h_y = _entropy_bits(p_y)
        h_y_given_h = float(sum(float(p_h[k]) * _entropy_bits(lik[k]) for k in range(len(HYPOTHESES))))
        return max(0.0, h_y - h_y_given_h)

    def select_intervention(self, *, allow_active_probe: bool = True, m_open: bool = False) -> tuple[str, dict[str, Any]]:
        """Select a* = argmax_a [ E[Delta R | a, P_t] + lambda * I(H; Y_a | P_t) - gamma * C(a) ]."""
        scores: dict[str, dict[str, float]] = {}
        for act in INTERVENTIONS:
            if act == "active_viewpoint_triangulate" and not allow_active_probe:
                continue
            exp_gain = float(self.belief @ self._EXPECTED_GAIN[act])
            eig = self.expected_information_gain(act)
            cost = self._ACTION_COST[act]
            if act == "m_open_replan" and m_open:
                exp_gain += 0.45
            util = exp_gain + self.lambda_eig * eig - self.gamma_cost * cost
            scores[act] = {
                "utility": round(util, 4),
                "exp_gain": round(exp_gain, 4),
                "eig_bits": round(eig, 4),
                "cost": cost,
            }
        best = max(scores, key=lambda a: scores[a]["utility"])
        return best, scores

    def update_belief(self, ev: CellEvidence) -> dict[str, Any]:
        """Exact discrete Bayesian update P(H_k | D_t) proportional to P(e_t | H_k) * P(H_k | D_{t-1})."""
        # Small transition mixing toward prior keeps belief responsive across subgoal switches.
        prior = _normalize(0.82 * self.belief + 0.18 * DEFAULT_PRIOR)
        lik = np.ones(len(HYPOTHESES), dtype=np.float64)

        # Only treat as severe occlusion when ALL measures in the cell failed (complete blackout).
        # Partial misses alongside valid detections are often auxiliary synonym probes on strong models.
        severe_not_found = ev.measure_calls > 0 and ev.measure_not_found >= ev.measure_calls
        # Perception evidence
        if severe_not_found:
            lik *= np.array([0.08, 0.20, 0.85, 0.15, 0.10])
        elif ev.measure_not_found > 0:
            # Mild evidence (could just be a synonym probe alongside successful measures)
            lik *= np.array([0.55, 0.55, 0.70, 0.45, 0.35])
        if ev.measure_single_view > 0:
            lik *= np.array([0.60, 0.72, 0.65, 0.45, 0.35])
        if ev.measure_low_score > 0 or ev.measure_warnings:
            lik *= np.array([0.25, 0.65, 0.75, 0.35, 0.25])

        # Motion / grasp evidence
        if ev.gripper_empty_close > 0:
            # Closed empty -> strongly rules out nominal; points to depth_bias or grasp_offset!
            lik *= np.array([0.05, 0.78, 0.35, 0.82, 0.15])
        if ev.dropped_or_slipped > 0:
            lik *= np.array([0.08, 0.45, 0.20, 0.85, 0.35])
        if ev.goto_blocked > 0 or ev.goto_stalled > 0 or ev.goto_not_executed > 0:
            lik *= np.array([0.10, 0.35, 0.25, 0.40, 0.88])
        if ev.repeated_target_fail:
            lik *= np.array([0.03, 0.80, 0.55, 0.70, 0.55])

        # Clean success evidence pulls belief back toward nominal
        has_failure = bool(
            severe_not_found
            or ev.gripper_empty_close
            or ev.dropped_or_slipped
            or ev.goto_blocked
            or ev.goto_stalled
            or ev.goto_not_executed
        )
        if ev.gripper_held > 0 and not has_failure:
            lik *= np.array([0.92, 0.12, 0.12, 0.10, 0.10])
        elif not has_failure and ev.measure_calls > 0 and ev.measure_single_view == 0 and not ev.measure_warnings:
            lik *= np.array([0.85, 0.25, 0.20, 0.45, 0.45])

        marginal = float(np.dot(prior, lik))
        surprise = float(-math.log(max(marginal, 1e-12)))
        self.belief = _normalize(prior * lik)

        if has_failure:
            self.consecutive_failures += 1
        elif ev.gripper_held > 0:
            self.consecutive_failures = 0

        # Posterior Predictive Check (PPC) -> M-open trigger when repeated failures resist explanation
        m_open = bool(self.consecutive_failures >= 3 or (self.consecutive_failures >= 2 and ev.repeated_target_fail))
        if m_open:
            self.m_open_count += 1

        return {
            "belief": self.belief_dict(),
            "entropy_bits": round(self.entropy(), 3),
            "ppc_surprise": round(surprise, 3),
            "has_failure": has_failure,
            "m_open": m_open,
        }

    def parse_cell_evidence(self, calls: list[dict], output: str, error: str | None, host: Any) -> CellEvidence:
        """Extract strictly observable evidence from cell execution results and ArmHost state."""
        ev = CellEvidence(python_error=bool(error))
        low_out = ((output or "") + "\n" + (error or "")).lower()

        for c in calls:
            name = c.get("name", "")
            if name == "measure":
                ev.measure_calls += 1
            elif name in ("goto", "arc", "push_arc"):
                ev.goto_calls += 1
            elif name == "gripper":
                ev.gripper_close_calls += 1

        if "not found" in low_out or "outlined no object" in low_out or "no '" in low_out:
            ev.measure_not_found += 1
            m_lbl = re.search(r"no '([^']+)' outlined", low_out)
            if m_lbl and not ev.last_measured_label:
                ev.last_measured_label = m_lbl.group(1)
                self.last_target_label = m_lbl.group(1)
        if "1 view (" in low_out or "seen by agentview only" in low_out or "seen by wrist only" in low_out:
            ev.measure_single_view += 1
        if "only " in low_out and "depth points" in low_out:
            ev.measure_warnings.append("sparse_depth")
        if "depth picture sees through it" in low_out or "lie level with the surface" in low_out:
            ev.measure_warnings.append("flush_depth")

        if "not executed" in low_out or "notexecuted" in low_out:
            ev.goto_not_executed += 1
        if "blocked" in low_out or "pressing on something" in low_out or "jammed" in low_out:
            ev.goto_blocked += 1
        if "stopped short" in low_out or "stalled" in low_out or "at the end of its travel" in low_out:
            ev.goto_stalled += 1
        if "slipped out" in low_out or "turned or slid in them" in low_out or "came out as the fingers" in low_out:
            ev.dropped_or_slipped += 1

        # Check ArmHost's latest strictly observable proprioception & measured Things
        if host is not None:
            if getattr(host, "dropped", False):
                ev.dropped_or_slipped += 1
            if ev.gripper_close_calls > 0:
                if getattr(host, "grip_goal", 1.0) <= 0.15:
                    if getattr(host, "holding", None) is False:
                        ev.gripper_empty_close += 1
                    elif getattr(host, "holding", None) is True:
                        ev.gripper_held += 1
            if ev.goto_calls > 0 or ev.gripper_empty_close > 0:
                tcp = host._tcp()
                p = tuple(round(float(v), 4) for v in tcp[:3, 3])
                ev.last_goto_target = p
                if ev.gripper_empty_close > 0 or ev.goto_blocked > 0 or ev.dropped_or_slipped > 0:
                    for prev in self.failed_targets[-4:]:
                        if float(np.linalg.norm(np.asarray(p) - np.asarray(prev))) < 0.03:
                            ev.repeated_target_fail = True
                            break
                    self.failed_targets.append(p)

            scene = getattr(host, "scene", None)
            if scene is not None and ev.measure_calls > 0:
                things = scene.things()
                if things:
                    latest = max(things, key=lambda t: (t.step, t.id))
                    if latest.found and latest.center_xyz is not None:
                        ev.last_measured_label = latest.label
                        ev.last_measured_center = tuple(float(v) for v in latest.center_xyz)
                        ev.last_measured_views = list(latest.views or [])
                        self.last_target_label = latest.label
                        self.last_target_center = ev.last_measured_center
                        if len(ev.last_measured_views) <= 1:
                            ev.measure_single_view = max(ev.measure_single_view, 1)
                        if latest.warning:
                            ev.measure_warnings.append(str(latest.warning)[:80])
                        scores = [float(m.score) for m in (latest.masks or {}).values()]
                        if scores and max(scores) < 0.45:
                            ev.measure_low_score += 1

        return ev

    def _raw_depth(self, view: Any, px: tuple[float, float]) -> float | None:
        fn = getattr(view, "raw_depth_at", None) or getattr(view, "depth_at", None)
        return None if fn is None else fn(px)

    def initial_calibrate(self, host: Any) -> dict[str, Any] | None:
        """Zero-step Bayesian cross-view depth calibration at episode start (Step 0).
        Runs BEFORE Turn 1 so any systematic RGB-D depth bias is corrected before the first measure()."""
        if host is None:
            return None
        views = host.views()
        res = self.calibrator.calibrate_from_views(views)
        if res.get("valid"):
            if hasattr(host, "invalidate_views"):
                host.invalidate_views()
            self.log({"kind": "bayesian_init_calibrate", **res, "calibrator": self.calibrator.summary()})
        return res

    def _try_passive_two_view_calibrate(self, host: Any) -> str | None:
        """Zero-step passive Bayesian mixture depth calibration on new views (immune to hollow-object
        centroid bias). Only emits a note if a confident new bias was just discovered."""
        if host is None:
            return None
        had_bias = self.calibrator.has_confident_bias()
        views = host.views()
        res = self.calibrator.calibrate_from_views(views)
        if not res.get("valid"):
            return None
        if hasattr(host, "invalidate_views"):
            host.invalidate_views()
        if self.calibrator.has_confident_bias() and not had_bias:
            self.belief = _normalize(self.belief * self._PROBE_LIKELIHOODS["active_viewpoint_triangulate"][:, 1])
            bias_mu, bias_std = self.calibrator.bias_estimate()
            self.log({"kind": "bayesian_passive_calibrate", **res, "calibrator": self.calibrator.summary()})
            return (
                f"[Bayes-MDA] Cross-view Bayesian calibration detected systematic depth bias "
                f"({bias_mu*100:+.1f}±{bias_std*100:.1f} cm, inlier={res['inlier_frac']:.2f}); "
                f"all future depth/measure calls are auto-calibrated — re-measure before grasping."
            )
        return None

    def _run_active_viewpoint_verify(self, host: Any, attach_fn: Any) -> str | None:
        """Execute a safe, budget-accounted active wrist viewpoint probe + 2-view stereo triangulation
        (pure RGB rays -> immune to RGB-D depth bias!), update BayesianDepthCalibrator, and return
        a concise 2-line diagnostic note."""
        if not self.active_probe or self.active_probes_used >= self.max_active_probes:
            return None
        if host is None or getattr(host, "scene", None) is None:
            return None
        if getattr(host, "holding", False):
            return None  # Never move away while holding an object
        if self.last_target_label is None:
            return None

        label = self.last_target_label
        scene = host.scene

        # Try candidate hover viewpoints around the target (or workspace center if target was occluded)
        if self.last_target_center is not None:
            cx, cy, cz = self.last_target_center
            candidates = [
                (cx, cy, max(cz + 0.22, 0.22), 85.0, 0.0),
                (cx - 0.06, cy + 0.05, max(cz + 0.20, 0.20), 75.0, 0.0),
                (cx - 0.06, cy - 0.05, max(cz + 0.20, 0.20), 75.0, 0.0),
            ]
        else:
            tcp = host._tcp()[:3, 3]
            candidates = [
                (float(tcp[0]) + 0.08, float(tcp[1]), max(float(tcp[2]), 0.25), 75.0, 0.0),
                (float(tcp[0]), float(tcp[1]), max(float(tcp[2]), 0.25), 80.0, 0.0),
            ]
        moved = False
        for px, py, pz, pitch, yaw in candidates:
            try:
                chk = host._goto((px, py, pz), pitch=pitch, yaw=yaw, roll=0.0, dry_run=True)
                if chk.reached:
                    host._goto((px, py, pz), pitch=pitch, yaw=yaw, roll=0.0, dry_run=False)
                    moved = True
                    break
            except Exception:
                continue

        if not moved and self.last_target_center is not None:
            return None

        self.active_probes_used += 1
        views = host.views()
        # Update Bayesian mixture depth calibrator at this new high-parallax viewpoint first!
        cal_res = self.calibrator.calibrate_from_views(views)
        if cal_res.get("valid") and hasattr(host, "invalidate_views"):
            host.invalidate_views()
            views = host.views()
        if "wrist" in views and attach_fn is not None:
            attach_fn("bayes_probe_wrist", views["wrist"].image, f"wrist (Bayes-MDA active verification of '{label}')")

        ext_cams = [c for c in ("agentview", "left", "right", "head") if c in views]
        if not ext_cams or "wrist" not in views:
            return f"[Bayes-MDA] Moved wrist to inspect '{label}'; only {list(views)} available."

        # Pure-RGB SAM3 detection on wrist (immune to external occlusion/drop) + primary external view
        try:
            segs_a = scene.segment(views[ext_cams[0]], text=label, min_score=0.20, max_masks=4)
            segs_w = scene.segment(views["wrist"], text=label, min_score=0.20, max_masks=4)
        except Exception:
            return f"[Bayes-MDA] Active viewpoint moved over '{label}'; check wrist image."

        if segs_w:
            best_w = max(segs_w, key=lambda s: float(s.score))
            pts_w = views["wrist"].points(best_w.mask)
            if len(pts_w) >= 10:
                c_w = np.median(pts_w, axis=0)
                lo_z, hi_z = np.percentile(pts_w[:, 2], [3.0, 97.0])
                prev_c = self.last_target_center or tuple(float(v) for v in c_w)
                delta_cm = 100.0 * float(np.linalg.norm(c_w - np.asarray(prev_c)))
                self.last_target_center = tuple(round(float(v), 4) for v in c_w)
                self.verified_labels.add(label)
                outcome_col = 2 if not segs_a else (1 if delta_cm >= 1.5 else 0)
                self.belief = _normalize(self.belief * self._PROBE_LIKELIHOODS["active_viewpoint_triangulate"][:, outcome_col])
                bias_mu, bias_std = self.calibrator.bias_estimate()
                bias_note = (
                    f", depth bias calibrated {bias_mu*100:+.1f}±{bias_std*100:.1f}cm"
                    if self.calibrator.has_confident_bias() else ""
                )
                self.log({"kind": "bayesian_active_verify", "label": label, "wrist_center": self.last_target_center,
                          "agentview_found": bool(segs_a), "delta_cm": round(delta_cm, 2),
                          "calibrator": self.calibrator.summary()})
                prefix = "rescued occluded" if not segs_a else "close-up wrist verified"
                return (
                    f"[Bayes-MDA] Active wrist probe {prefix} '{label}' (score {best_w.score:.2f}{bias_note}): "
                    f"calibrated center=({c_w[0]:.3f}, {c_w[1]:.3f}, {c_w[2]:.3f}), z=[{lo_z:.3f}, {hi_z:.3f}]; "
                    f"inspect attached wrist photo."
                )

        return (
            f"[Bayes-MDA] Active wrist verification for '{label}': not outlined in wrist "
            f"(inspect attached wrist photo or localize by pixel robot.measure(('wrist', (u, v))))."
        )

    def post_cell(
        self,
        *,
        turn: int,
        calls: list[dict],
        output: str,
        error: str | None,
        host: Any,
        attach_fn: Any = None,
    ) -> str | None:
        """Run Bayesian belief update + unified BO/BED decision after one executed cell.
        Returns a concise diagnostic string to append to the tool result, or None on nominal fast path."""
        ev = self.parse_cell_evidence(calls, output, error, host)
        # Zero-step passive 2-view stereo calibration whenever a measurement already spans both cameras
        passive_note = None
        if ev.measure_calls > 0 and host is not None:
            passive_note = self._try_passive_two_view_calibrate(host)
        upd = self.update_belief(ev)
        p_nom = float(self.belief[0])
        m_open = bool(upd["m_open"])

        if passive_note is not None and not upd["has_failure"]:
            self.interventions_triggered["passive_stereo_calibrate"] = (
                self.interventions_triggered.get("passive_stereo_calibrate", 0) + 1
            )
            self.turn_history.append({"turn": turn, "action": "passive_stereo_calibrate", **upd})
            return self._with_state(passive_note)

        # Record failed grasp offset into local BO optimizer
        if (ev.gripper_empty_close > 0 or ev.dropped_or_slipped > 0) and ev.last_goto_target is not None:
            key = self.last_target_label or "active_target"
            base = np.asarray(self.last_target_center or ev.last_goto_target, dtype=np.float64)
            offset = np.asarray(ev.last_goto_target, dtype=np.float64) - base
            reward = -1.0 if ev.gripper_empty_close > 0 else -0.5
            self.offset_opt.observe(key, offset, reward)

        # Adaptive Fast Path: zero overhead when nominal and no anomaly occurred!
        # Never waste active motion steps on speculative Turn-1 synonym misses or clean episodes
        # where Step-0 Bayesian calibration already verified depth and no physical failure happened.
        steps_left = host._left() if host is not None and hasattr(host, "_left") else None
        budget_ok = steps_left is None or steps_left > 140
        complete_miss = ev.measure_calls > 0 and ev.measure_not_found >= ev.measure_calls
        physical_fail = ev.gripper_empty_close > 0 or ev.dropped_or_slipped > 0
        needs_check = (
            upd["has_failure"]
            or p_nom < 0.45
        )
        if not needs_check:
            self.turn_history.append({"turn": turn, "action": "fast_path", **upd})
            return self._with_state(None)

        can_probe = (
            self.active_probe
            and budget_ok
            and self.active_probes_used < min(self.max_active_probes, 1)
            and self.last_target_label is not None
            and (self.last_target_center is not None or complete_miss or physical_fail)
            and not bool(getattr(host, "holding", False))
            and (physical_fail or complete_miss)
        )
        action, scores = self.select_intervention(allow_active_probe=can_probe, m_open=m_open)
        self.interventions_triggered[action] = self.interventions_triggered.get(action, 0) + 1

        record = {
            "turn": turn,
            "action": action,
            "scores": scores,
            **upd,
        }
        self.turn_history.append(record)
        self.log({"kind": "bayesian_mda", **record})

        if action == "continue":
            return self._with_state(None)

        if action == "active_viewpoint_triangulate":
            note = self._run_active_viewpoint_verify(host, attach_fn)
            if note:
                return self._with_state(note)
            # Fallback if viewpoint probe couldn't execute
            action = "bayesian_offset_probe"

        if action == "bayesian_offset_probe":
            key = self.last_target_label or "active_target"
            base = np.asarray(self.last_target_center or ev.last_goto_target or (0.0, 0.0, 0.0), dtype=np.float64)
            off, _ = self.offset_opt.suggest(key, prefer_lower_z=bool(ev.gripper_empty_close > 0))
            sug = base + off
            top_h = HYPOTHESES[int(np.argmax(self.belief))]
            return self._with_state(
                f"[Bayes-BO] Posterior favors '{top_h}' (P={self.belief.max():.2f}, H={self.entropy():.2f}b). "
                f"Avoid repeating failed grasp; GP-UCB suggests trying offset ({off[0]*100:+.1f}, {off[1]*100:+.1f}, "
                f"{off[2]*100:+.1f}) cm -> target ({sug[0]:.3f}, {sug[1]:.3f}, {sug[2]:.3f}) and checking wrist view."
            )

        if action == "kinematic_escape":
            return self._with_state(
                f"[Bayes-MDA] High kinematic/contact block probability (P={self.belief[4]:.2f}). "
                f"Lift +6 cm or call robot.home(), inspect with robot.look('all'), and approach from a clearer pitch/side."
            )

        if action == "m_open_replan":
            return self._with_state(
                f"[Bayes-MDA M-open] {self.consecutive_failures} consecutive failures (PPC surprise={upd['ppc_surprise']:.2f}): "
                f"current strategy/perception assumption is likely invalid. Do NOT repeat the same call; "
                f"re-observe with robot.look('all', grid=True), re-localize by pixel robot.measure((cam, (u, v))), "
                f"or change approach direction/order."
            )

        return self._with_state(None)

    def summary(self) -> dict[str, Any]:
        return {
            "final_belief": self.belief_dict(),
            "final_entropy_bits": round(self.entropy(), 3),
            "active_probes_used": self.active_probes_used,
            "interventions": dict(self.interventions_triggered),
            "m_open_triggers": self.m_open_count,
            "calibrator": self.calibrator.summary(),
            "turns_tracked": len(self.turn_history),
        }
