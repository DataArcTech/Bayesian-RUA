"""Standalone direct LIBERO-PRO backend + Plug-and-Play Bayesian-RUA Phase 1 middleware.

Implements the exact ``pyrualean._backend.Backend`` contract for ``LiberoRobot`` directly on
top of ``liberopro`` + ``robosuite`` + ``Sam3Client`` (no RPent / closed API dependency), while
sharing the identical deterministic ``PerceptionPerturber`` and ``BayesianDepthCalibrator`` /
``BayesianGraspOffsetOptimizer`` / ``BayesianMDAController`` modules from ``bayesian_rua.mda``.
"""

from __future__ import annotations

import base64
import contextlib
import io
import math
import os
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import httpx
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation as SciRot

# Ensure the Bayesian-RUA core package is importable.
#   Recommended: `pip install -e .` from the Bayesian-RUA repository root,
#   or set BAYESIAN_RUA_ROOT / add the repository root to PYTHONPATH.
for _cand in (
    os.environ.get("BAYESIAN_RUA_ROOT"),
    str(Path(__file__).resolve().parents[2]),
):
    if _cand and os.path.isdir(_cand) and _cand not in sys.path:
        sys.path.insert(0, _cand)

from bayesian_rua.mda import (  # noqa: E402
    BayesianMDAController,
    CellEvidence,
    PerceptionPerturber,
)
try:  # Prefer the vendored client; fall back to an external Fast-RUA checkout if present.
    from bayesian_rua.sam3_client import Sam3Client  # noqa: E402
except ImportError:  # pragma: no cover
    from rua_harness.vision.sam3_client import Sam3Client  # noqa: E402

from ..prompt import TaskCard  # noqa: E402

GRIP_SITE = "gripper0_right_grip_site"
FINGER_JOINTS = ("gripper0_right_finger_joint1", "gripper0_right_finger_joint2")
ROBOT_PREFIXES = ("robot0_", "gripper0_", "mount0_")
SETTLE_STEPS = 15
SETTLE_ACTION = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0], dtype=np.float64)

CAM_MAP = {
    "agentview": "agentview",
    "wrist": "robot0_eye_in_hand",
}

SUITE_HORIZONS = {
    "libero_spatial": 1000,
    "libero_object": 1000,
    "libero_goal": 1000,
    "libero_10": 1200,
    "libero_90": 1000,
}

PERTURBATION_PRESETS: dict[str, tuple[float, float, float]] = {
    "clean": (0.0, 0.0, 0.0),
    "noisy": (0.035, 0.008, 0.25),
    "noisy_neg": (-0.035, 0.008, 0.25),
    "hard_drift": (0.060, 0.010, 0.30),
    "hard_drift_neg": (-0.060, 0.010, 0.30),
    "noisy_signed": (0.035, 0.008, 0.25),
    "hard_drift_signed": (0.060, 0.010, 0.30),
}


def _wrap_pi(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def _horizon_for_suite(suite: str) -> int:
    for prefix, steps in SUITE_HORIZONS.items():
        if suite.startswith(prefix):
            return steps
    return 500


@dataclass
class _PinholeCam:
    """Minimal camera object compatible with ``BayesianDepthCalibrator.calibrate_from_views``."""

    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    pose: np.ndarray  # 4x4 camera-to-world (OpenGL convention: +x right, +y up, -z optical axis)

    def ray(self, px: tuple[float, float]) -> tuple[np.ndarray, np.ndarray]:
        u, v = float(px[0]), float(px[1])
        d_cam = np.array([(u - self.cx) / self.fx, -(v - self.cy) / self.fy, -1.0], dtype=np.float64)
        d_world = self.pose[:3, :3] @ d_cam
        n = float(np.linalg.norm(d_world))
        return self.pose[:3, 3].copy(), (d_world / max(n, 1e-12))


@dataclass
class _CalibView:
    """Minimal view object compatible with ``BayesianDepthCalibrator.calibrate_from_views``."""

    image: np.ndarray
    depth: np.ndarray
    raw_depth: np.ndarray
    camera: _PinholeCam
    robot: np.ndarray
    step: int = 0


@dataclass
class _StepSnapshot:
    step: int
    env_steps: int
    state: dict[str, Any]
    terminated: bool
    truncated: bool
    rgb_high: dict[str, np.ndarray]
    rgb_low: dict[str, np.ndarray]
    depth_raw: dict[str, np.ndarray]
    depth_used: dict[str, np.ndarray]
    world_high: dict[str, np.ndarray]
    world_low: dict[str, np.ndarray]
    cam_meta: dict[str, dict[str, Any]]
    robot_mask: dict[str, np.ndarray]
    extra_artifacts: dict[str, bytes]


class DirectLiberoBackend:
    """Standalone LIBERO-PRO backend for PyRUA-Lean's official ``LiberoRobot``."""

    def __init__(
        self,
        *,
        suite: str,
        task_index: int,
        seed: int = 0,
        sam3_url: str = "http://127.0.0.1:18300",
        pi05_url: str | None = "http://127.0.0.1:18310",
        high_res: int = 512,
        low_res: int = 256,
        max_episode_steps: int | None = None,
        perturber: PerceptionPerturber | None = None,
        bayesian_enabled: bool = False,
        out_dir: Path | None = None,
    ) -> None:
        self.suite = str(suite)
        self.task_index = int(task_index)
        self.seed = int(seed)
        self.high_res = int(high_res)
        self.low_res = int(low_res)
        self.horizon = int(max_episode_steps or _horizon_for_suite(self.suite))
        self.out_dir = Path(out_dir) if out_dir else None
        self.sam3 = Sam3Client(sam3_url, timeout_s=30.0)
        self.pi05_url = pi05_url
        self._pi05_http = (
            httpx.Client(base_url=pi05_url.rstrip("/"), timeout=60.0, trust_env=False)
            if pi05_url
            else None
        )
        self.perturber = perturber or PerceptionPerturber(
            episode_seed=self.seed, task_name=f"{self.suite}:{self.task_index}"
        )

        # Plug-and-play Bayesian-RUA Phase 1 components (zero-training, non-privileged)
        self.bayesian_enabled = bool(bayesian_enabled)
        self.mda = BayesianMDAController(active_probe=True, emit_state=False)
        self.calibrator = self.mda.calibrator
        self.gp_offset = self.mda.offset_opt
        self.bayesian_trace: dict[str, Any] = {
            "enabled": self.bayesian_enabled,
            "perturbation": {
                "depth_bias_m": self.perturber.depth_bias_m,
                "depth_noise_m": self.perturber.depth_noise_m,
                "sam3_drop_prob": self.perturber.sam3_drop_prob,
            },
            "calibration_events": [],
            "mda_events": [],
            "segment_fallbacks": 0,
            "grasp_misses": 0,
            "depth_bias_est_cm": 0.0,
            "depth_bias_std_cm": 4.0,
            "calibrated": False,
        }

        self._cancel_event = threading.Event()
        self._steps_used = 0
        self._success = False
        self._truncated = False
        self._snapshots: list[_StepSnapshot] = []
        self._seg_counter = 0
        self._last_grasp_xyz: tuple[float, float, float] | None = None

        self._boot_env()
        self._record_snapshot()

    # -- environment lifecycle --------------------------------------------------

    def _boot_env(self) -> None:
        from liberopro.liberopro import benchmark, get_libero_path
        from liberopro.liberopro.envs import OffScreenRenderEnv
        from robosuite.utils.errors import RandomizationError

        suites = benchmark.get_benchmark_dict()
        if self.suite not in suites:
            raise ValueError(f"Unknown LIBERO-PRO suite: {self.suite!r}")
        bench = suites[self.suite]()
        if not 0 <= self.task_index < bench.n_tasks:
            raise ValueError(f"{self.suite} has tasks 0..{bench.n_tasks - 1}, got {self.task_index}")
        self.task_info = bench.get_task(self.task_index)
        self.task_language = str(self.task_info.language).strip()
        self.init_states = bench.get_task_init_states(self.task_index)
        bddl = os.path.join(
            get_libero_path("bddl_files"),
            self.task_info.problem_folder,
            self.task_info.bddl_file,
        )

        self.env = OffScreenRenderEnv(
            has_offscreen_renderer=True,
            gripper_types="default",
            bddl_file_name=bddl,
            camera_names=list(CAM_MAP.values()),
            camera_heights=self.high_res,
            camera_widths=self.high_res,
            camera_depths=False,
            use_camera_obs=False,
            horizon=self.horizon + SETTLE_STEPS + 10,
            hard_reset=False,
        )
        rs = self.env.env
        np.random.seed(self.seed)
        self.env.seed(self.seed)
        for _ in range(20):
            try:
                rs.reset()
                break
            except RandomizationError:
                continue
        else:
            raise RuntimeError("LIBERO failed to reset after 20 attempts")
        init_idx = self.seed % len(self.init_states)
        self.env.set_init_state(self.init_states[init_idx])
        self.sim = rs.sim
        self.model = self.sim.model._model
        self.data = self.sim.data._data
        for _ in range(SETTLE_STEPS):
            self.env.step(SETTLE_ACTION)

        self._site_id = self.model.site(GRIP_SITE).id
        self._finger_qpos = [int(self.model.jnt_qposadr[self.model.joint(j).id]) for j in FINGER_JOINTS]
        self._cam_ids = {k: self.model.camera(v).id for k, v in CAM_MAP.items()}
        self._robot_geom_ids = self._find_robot_geoms()
        self._object_names = self._discover_object_names()

    def _find_robot_geoms(self) -> set[int]:
        import mujoco

        ids: set[int] = set()
        for g in range(self.model.ngeom):
            bname = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, int(self.model.geom_bodyid[g])) or ""
            if bname.startswith(ROBOT_PREFIXES):
                ids.add(g)
        return ids

    def _discover_object_names(self) -> list[str]:
        rs = self.env.env
        names: list[str] = []
        for attr in ("objects_dict", "fixtures_dict"):
            d = getattr(rs, attr, None)
            if isinstance(d, dict):
                names.extend(str(k) for k in d.keys())
        if not names:
            import mujoco

            for b in range(self.model.nbody):
                bn = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, b) or ""
                if bn and bn != "world" and not bn.startswith(ROBOT_PREFIXES) and not bn.startswith(("floor", "wall", "table")):
                    names.append(bn)
        return sorted(set(names))

    def close(self) -> None:
        with contextlib.suppress(Exception):
            self.env.close()
        if self._pi05_http is not None:
            with contextlib.suppress(Exception):
                self._pi05_http.close()

    # -- Backend protocol -------------------------------------------------------

    def solved(self) -> bool:
        return bool(self._success)

    def env_steps(self) -> int | None:
        return int(self._steps_used)

    def cancel(self) -> None:
        self._cancel_event.set()

    def artifact(self, name: str, step: int = -1) -> bytes:
        snap = self._snap(step)
        if name in snap.extra_artifacts:
            return snap.extra_artifacts[name]
        if name == "agentview_high.png":
            return self._encode_png(snap.rgb_high["agentview"])
        if name == "agentview.png":
            return self._encode_png(snap.rgb_low["agentview"])
        if name == "wrist_high.png":
            return self._encode_png(snap.rgb_high["wrist"])
        if name == "wrist.png":
            return self._encode_png(snap.rgb_low["wrist"])
        if name == "agentview_world_high.npz":
            return self._encode_npz(snap.world_high["agentview"])
        if name == "agentview_world.npz":
            return self._encode_npz(snap.world_low["agentview"])
        if name == "wrist_world_high.npz":
            return self._encode_npz(snap.world_high["wrist"])
        if name == "wrist_world.npz":
            return self._encode_npz(snap.world_low["wrist"])
        if name == "agentview_depth.npz":
            return self._encode_npz(snap.depth_used["agentview"])
        if name == "wrist_depth.npz":
            return self._encode_npz(snap.depth_used["wrist"])
        raise FileNotFoundError(f"Unknown artifact {name!r} at step {step}")

    def dump_card(self, out_dir: Path) -> TaskCard:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        snap = self._snap(0)
        images: dict[str, str] = {}
        for cam in ("agentview", "wrist"):
            fname = f"{cam}_high.png"
            path = out_dir / fname
            path.write_bytes(self._encode_png(snap.rgb_high[cam]))
            images[fname] = str(path)
        q0, q1 = snap.state["robot0_gripper_qpos"][:2]
        card = TaskCard(
            suite=self.suite,
            task=self.task_index,
            seed=self.seed,
            task_language=self.task_language,
            object_names=list(snap.state["object_names"]),
            eef_pos=list(snap.state["robot0_eef_pos"]),
            eef_quat=list(snap.state["robot0_eef_quat"]),
            gripper_opening=float(abs(q0) + abs(q1)),
            images=images,
            max_env_steps=self.horizon,
            robot="libero",
        )
        (out_dir / "card.json").write_text(card.to_json() + "\n", encoding="utf-8")
        return card

    # -- low-level kinematics & rendering ---------------------------------------

    def _eef_pos_mat(self) -> tuple[np.ndarray, np.ndarray]:
        pos = np.asarray(self.data.site_xpos[self._site_id], dtype=np.float64).copy()
        mat = np.asarray(self.data.site_xmat[self._site_id], dtype=np.float64).reshape(3, 3).copy()
        return pos, mat

    def _eef_yaw_pitch(self) -> tuple[float, float]:
        _, m = self._eef_pos_mat()
        yaw = math.atan2(float(m[1, 0]), float(m[0, 0]))
        pitch = math.atan2(float(m[1, 2]), float(-m[2, 2]))
        return yaw, pitch

    def _gripper_qpos(self) -> tuple[float, float]:
        return (
            float(self.data.qpos[self._finger_qpos[0]]),
            float(self.data.qpos[self._finger_qpos[1]]),
        )

    def _gripper_opening(self) -> float:
        q0, q1 = self._gripper_qpos()
        return abs(q0) + abs(q1)

    def _state_dict(self) -> dict[str, Any]:
        pos, mat = self._eef_pos_mat()
        quat_xyzw = SciRot.from_matrix(mat).as_quat()
        q0, q1 = self._gripper_qpos()
        return {
            "robot0_eef_pos": [float(v) for v in pos],
            "robot0_eef_quat": [float(v) for v in quat_xyzw],
            "robot0_gripper_qpos": [q0, q1],
            "object_names": list(self._object_names),
        }

    def _gl_to_metric_depth(self, depth_gl: np.ndarray) -> np.ndarray:
        extent = float(self.model.stat.extent)
        near = float(self.model.vis.map.znear) * extent
        far = float(self.model.vis.map.zfar) * extent
        d = np.clip(np.asarray(depth_gl, dtype=np.float32), 0.0, 0.999999)
        z = near / (1.0 - d * (1.0 - near / far))
        z = np.where((d >= 0.9999) | ~np.isfinite(z), 0.0, z)
        return z.astype(np.float32)

    def _camera_model(self, cam_name: str, height: int, width: int) -> _PinholeCam:
        cid = self._cam_ids[cam_name]
        fovy_deg = float(self.model.cam_fovy[cid])
        fy = 0.5 * float(height) / math.tan(0.5 * math.radians(fovy_deg))
        fx = fy
        cx = 0.5 * float(width)
        cy = 0.5 * float(height)
        pose = np.eye(4, dtype=np.float64)
        pose[:3, :3] = np.asarray(self.data.cam_xmat[cid], dtype=np.float64).reshape(3, 3)
        pose[:3, 3] = np.asarray(self.data.cam_xpos[cid], dtype=np.float64)
        return _PinholeCam(width=width, height=height, fx=fx, fy=fy, cx=cx, cy=cy, pose=pose)

    def _render_robot_mask(self, cam_name: str, height: int, width: int) -> np.ndarray:
        mj_cam = CAM_MAP[cam_name]
        seg = self.sim.render(width=width, height=height, camera_name=mj_cam, segmentation=True)
        seg = np.asarray(seg)[::-1]
        # robosuite returns (H, W, 2): [:, :, 0] is objtype, [:, :, 1] is geom_id (mjOBJ_GEOM == 5)
        if seg.ndim == 3 and seg.shape[2] >= 2:
            is_geom = seg[:, :, 0] == 5
            geom_ids = seg[:, :, 1]
            mask = np.zeros((height, width), dtype=bool)
            if self._robot_geom_ids:
                mask = is_geom & np.isin(geom_ids, list(self._robot_geom_ids))
            return mask
        return np.zeros((height, width), dtype=bool)

    def _depth_to_world_map(self, depth: np.ndarray, cam: _PinholeCam) -> np.ndarray:
        h, w = depth.shape
        u = np.arange(w, dtype=np.float32)[None, :]
        v = np.arange(h, dtype=np.float32)[:, None]
        z = np.asarray(depth, dtype=np.float32)
        valid = np.isfinite(z) & (z > 0.02) & (z < 7.9)
        x_cam = (u - np.float32(cam.cx)) / np.float32(cam.fx) * z
        y_cam = -(v - np.float32(cam.cy)) / np.float32(cam.fy) * z
        z_cam = -z
        pts_cam = np.stack([x_cam, y_cam, z_cam], axis=-1)  # (H, W, 3)
        R = cam.pose[:3, :3].astype(np.float32)
        t = cam.pose[:3, 3].astype(np.float32)
        world = pts_cam @ R.T + t
        world[~valid] = 0.0
        return world.astype(np.float32)

    def _record_snapshot(self) -> _StepSnapshot:
        step_idx = len(self._snapshots)
        rgb_high: dict[str, np.ndarray] = {}
        rgb_low: dict[str, np.ndarray] = {}
        depth_raw: dict[str, np.ndarray] = {}
        depth_used: dict[str, np.ndarray] = {}
        world_high: dict[str, np.ndarray] = {}
        world_low: dict[str, np.ndarray] = {}
        cam_meta: dict[str, dict[str, Any]] = {}
        robot_mask: dict[str, np.ndarray] = {}
        cams_high: dict[str, _PinholeCam] = {}

        for cam_name, mj_cam in CAM_MAP.items():
            rgb, depth_gl = self.sim.render(
                width=self.high_res,
                height=self.high_res,
                camera_name=mj_cam,
                depth=True,
            )
            rgb = np.ascontiguousarray(rgb[::-1], dtype=np.uint8)
            z_clean = self._gl_to_metric_depth(depth_gl[::-1])
            z_obs = self.perturber.perturb_depth(z_clean, cam=cam_name, step=step_idx)
            cam_h = self._camera_model(cam_name, self.high_res, self.high_res)
            rmask = self._render_robot_mask(cam_name, self.high_res, self.high_res)

            rgb_high[cam_name] = rgb
            rgb_low[cam_name] = cv2.resize(rgb, (self.low_res, self.low_res), interpolation=cv2.INTER_AREA)
            depth_raw[cam_name] = z_obs
            robot_mask[cam_name] = rmask
            cams_high[cam_name] = cam_h
            cam_meta[cam_name] = {
                "camera": cam_name,
                "image_size": [self.high_res, self.high_res],
                "fx": cam_h.fx,
                "fy": cam_h.fy,
                "cx": cam_h.cx,
                "cy": cam_h.cy,
                "pose_world": cam_h.pose.tolist(),
            }

        # Bayesian-RUA Step-0 (or first overlapping step) two-view 1D mixture depth calibration
        if self.bayesian_enabled and self.calibrator.global_n == 0:
            views = {
                c: _CalibView(
                    image=rgb_high[c],
                    depth=depth_raw[c],
                    raw_depth=depth_raw[c],
                    camera=cams_high[c],
                    robot=robot_mask[c],
                    step=step_idx,
                )
                for c in ("agentview", "wrist")
            }
            cinfo = self.calibrator.calibrate_from_views(views, n_samples=1500)
            self.bayesian_trace["calibration_events"].append(cinfo)
            mu_m, std_m = self.calibrator.bias_estimate("agentview")
            self.bayesian_trace["depth_bias_est_cm"] = round(100.0 * mu_m, 2)
            self.bayesian_trace["depth_bias_std_cm"] = round(100.0 * std_m, 2)
            self.bayesian_trace["calibrated"] = bool(self.calibrator.global_n > 0)

        for cam_name in ("agentview", "wrist"):
            z_use = (
                self.calibrator.correct_depth(depth_raw[cam_name], cam=cam_name)
                if self.bayesian_enabled
                else depth_raw[cam_name]
            )
            depth_used[cam_name] = z_use
            wh = self._depth_to_world_map(z_use, cams_high[cam_name])
            world_high[cam_name] = wh
            # Downsample world map via nearest-neighbor to avoid interpolating across depth edges
            stride_r = np.linspace(0, self.high_res - 1, self.low_res).astype(int)
            stride_c = np.linspace(0, self.high_res - 1, self.low_res).astype(int)
            world_low[cam_name] = wh[np.ix_(stride_r, stride_c)]

        snap = _StepSnapshot(
            step=step_idx,
            env_steps=self._steps_used,
            state=self._state_dict(),
            terminated=bool(self._success),
            truncated=bool(self._truncated),
            rgb_high=rgb_high,
            rgb_low=rgb_low,
            depth_raw=depth_raw,
            depth_used=depth_used,
            world_high=world_high,
            world_low=world_low,
            cam_meta=cam_meta,
            robot_mask=robot_mask,
            extra_artifacts={},
        )
        self._snapshots.append(snap)
        return snap

    def _snap(self, step: int = -1) -> _StepSnapshot:
        if not self._snapshots:
            raise RuntimeError("No snapshots recorded")
        if step < 0:
            return self._snapshots[step]
        if 0 <= step < len(self._snapshots):
            return self._snapshots[step]
        raise IndexError(f"Step {step} out of range (0..{len(self._snapshots) - 1})")

    def _envelope(self, snap: _StepSnapshot, result: dict[str, Any] | None = None) -> dict[str, Any]:
        env: dict[str, Any] = {
            "step": snap.step,
            "task_language": self.task_language,
            "state": snap.state,
            "terminated": snap.terminated,
            "truncated": snap.truncated,
        }
        if result is not None:
            env["log"] = {"result": result}
        return env

    @staticmethod
    def _encode_png(rgb: np.ndarray) -> bytes:
        buf = io.BytesIO()
        Image.fromarray(rgb).save(buf, format="PNG")
        return buf.getvalue()

    @staticmethod
    def _encode_npz(arr: np.ndarray) -> bytes:
        buf = io.BytesIO()
        np.savez(buf, array=arr)
        return buf.getvalue()

    # -- low-level simulation step ----------------------------------------------

    def _step_sim(self, action: np.ndarray) -> bool:
        if self._success or self._truncated or self._cancel_event.is_set():
            return False
        self.env.step(np.asarray(action, dtype=np.float64))
        self._steps_used += 1
        if bool(self.env.check_success()):
            self._success = True
        if self._steps_used >= self.horizon and not self._success:
            self._truncated = True
        return not (self._success or self._truncated)

    # -- Backend.execute_tool dispatch ------------------------------------------

    def execute_tool(self, name: str, input_dict: dict[str, Any]) -> dict[str, Any]:
        args = dict(input_dict or {})
        if name == "view_env_state":
            snap = self._snap(int(args.get("step", -1)))
            return self._envelope(snap)
        if name == "view_camera_meta":
            snap = self._snap(int(args.get("step", -1)))
            cam = str(args.get("camera", "agentview"))
            return {"camera_meta": snap.cam_meta.get(cam, {})}
        if name == "segment":
            return self._tool_segment(args)
        if name == "back_project":
            return self._tool_back_project(args)
        if name == "region_center":
            return self._tool_region_center(args)
        if name == "move_to":
            return self._tool_move_to(args)
        if name == "move_pose":
            return self._tool_move_pose(args)
        if name == "rotate_wrist":
            return self._tool_rotate(args, axis="yaw")
        if name == "rotate_pitch":
            return self._tool_rotate(args, axis="pitch")
        if name == "set_gripper":
            return self._tool_set_gripper(args)
        if name == "release":
            return self._tool_release(args)
        if name == "pi0_pick":
            return self._tool_pi0_pick(args)
        if name == "pi0_doubled":
            return self._tool_pi0_doubled(args)
        return {"error": f"Unsupported tool {name!r}"}

    # -- perception tools -------------------------------------------------------

    def _extract_world_from_mask(
        self, mask: np.ndarray, world_map: np.ndarray
    ) -> tuple[list[float] | None, str | None]:
        ys, xs = np.nonzero(mask)
        if len(xs) == 0:
            return None, "empty mask"
        pts = world_map[ys, xs]
        valid = np.isfinite(pts).all(axis=1) & (np.linalg.norm(pts, axis=1) > 1e-4)
        pts = pts[valid]
        if len(pts) < 5:
            return None, "too few valid depth pixels in mask"
        med = np.median(pts, axis=0)
        return [float(med[0]), float(med[1]), float(med[2])], None

    def _run_sam3_query(
        self,
        snap: _StepSnapshot,
        cam: str,
        prompt: str | None,
        point: list[int] | None,
        min_score: float,
    ) -> list[Any]:
        rgb = snap.rgb_high[cam]
        if prompt is not None:
            segs = self.sam3.segment(rgb, text=prompt, min_score=min_score)
            prompt_key = prompt
        else:
            assert point is not None
            # LiberoRobot passes (row, col); Sam3Client expects (x=col, y=row)
            segs = self.sam3.segment(rgb, points=[(int(point[1]), int(point[0]))], min_score=min_score)
            prompt_key = f"pt:{point[0]},{point[1]}"
        return self.perturber.filter_sam3_segments(segs, cam=cam, step=snap.step, prompt_key=prompt_key)

    def _tool_segment(self, args: dict[str, Any]) -> dict[str, Any]:
        cam = str(args.get("camera", "agentview"))
        step = int(args.get("step", -1))
        min_score = float(args.get("min_score", 0.2))
        prompt = args.get("prompt")
        point = args.get("point")
        snap = self._snap(step)

        if cam not in CAM_MAP:
            return {"found": False, "camera": cam, "step": snap.step, "error": f"Unknown camera {cam!r}"}

        segs = self._run_sam3_query(snap, cam, prompt, point, min_score)

        # Bayesian-RUA Phase 1: failure-gated MDA/BED active viewpoint fallback on SAM3 miss.
        # Strict read-only invariant: NEVER step the simulator (would alter grip/physics) and
        # ONLY accept a wrist-camera detection if high-confidence (>= 0.72) so we never inject
        # false-positive table-edge masks when the target is outside wrist FOV.
        used_cam = cam
        if not segs and self.bayesian_enabled and prompt is not None and cam == "agentview":
            ev = CellEvidence(
                measure_calls=1,
                measure_not_found=1,
                last_measured_label=str(prompt),
                last_measured_views=[cam],
            )
            upd = self.mda.update_belief(ev)
            action, scores = self.mda.select_intervention(allow_active_probe=True)
            eig_bits = float(scores.get(action, {}).get("eig", 0.0))
            self.bayesian_trace["mda_events"].append(
                {
                    "step": snap.step,
                    "event": "segment_miss",
                    "prompt": prompt,
                    "action": action,
                    "eig_bits": round(eig_bits, 3),
                    "belief": upd.get("belief"),
                }
            )
            # Non-privileged high-confidence cross-camera check (wrist camera is immune to fixed-cam glare)
            wrist_segs = self._run_sam3_query(snap, "wrist", prompt, None, max(0.72, min_score))
            if wrist_segs and float(wrist_segs[0].score) >= 0.72:
                segs = wrist_segs
                used_cam = "wrist"
                self.bayesian_trace["segment_fallbacks"] += 1

        if not segs:
            return {
                "found": False,
                "world_xyz": None,
                "score": None,
                "box": None,
                "camera": used_cam,
                "step": snap.step,
                "overlay_artifact": None,
                "error": "No mask found",
            }

        best = segs[0]
        world_xyz, werr = self._extract_world_from_mask(best.mask, snap.world_high[used_cam])
        # Save visual overlay artifact
        self._seg_counter += 1
        overlay_name = f"segment_{snap.step}_{self._seg_counter}.png"
        ov = snap.rgb_high[used_cam].copy()
        ov[best.mask] = (0.55 * ov[best.mask] + 0.45 * np.array([30, 230, 80])).astype(np.uint8)
        snap.extra_artifacts[overlay_name] = self._encode_png(ov)

        if self.bayesian_enabled:
            self.mda.update_belief(
                CellEvidence(
                    measure_calls=1,
                    measure_not_found=0 if world_xyz is not None else 1,
                    last_measured_label=str(prompt or ""),
                    last_measured_views=[used_cam],
                )
            )

        return {
            "found": world_xyz is not None,
            "world_xyz": world_xyz,
            "score": float(best.score),
            "box": [int(v) for v in best.box],
            "camera": used_cam,
            "step": snap.step,
            "overlay_artifact": overlay_name,
            "world_error": werr,
        }

    def _tool_back_project(self, args: dict[str, Any]) -> dict[str, Any]:
        row = int(args["row"])
        col = int(args["col"])
        cam = str(args.get("camera", "agentview"))
        res = str(args.get("resolution", "high"))
        step = int(args.get("step", -1))
        snap = self._snap(step)
        wmap = snap.world_high[cam] if res == "high" else snap.world_low[cam]
        h, w = wmap.shape[:2]
        if not (0 <= row < h and 0 <= col < w):
            return {"error": f"pixel ({row}, {col}) out of bounds for {h}x{w}"}
        xyz = wmap[row, col]
        if not np.isfinite(xyz).all() or float(np.linalg.norm(xyz)) < 1e-4:
            return {"error": f"invalid depth at pixel ({row}, {col})"}
        return {
            "world_xyz": [float(xyz[0]), float(xyz[1]), float(xyz[2])],
            "pixel": [row, col],
            "camera": cam,
            "resolution": res,
            "step": snap.step,
            "image_size": [h, w],
        }

    def _tool_region_center(self, args: dict[str, Any]) -> dict[str, Any]:
        r0, r1 = int(args["row_range"][0]), int(args["row_range"][1])
        c0, c1 = int(args["col_range"][0]), int(args["col_range"][1])
        cam = str(args.get("camera", "agentview"))
        res = str(args.get("resolution", "high"))
        z_min = args.get("z_min")
        z_max = args.get("z_max")
        step = int(args.get("step", -1))
        snap = self._snap(step)
        wmap = snap.world_high[cam] if res == "high" else snap.world_low[cam]
        h, w = wmap.shape[:2]
        r0, r1 = max(0, min(r0, r1)), min(h, max(r0, r1))
        c0, c1 = max(0, min(c0, c1)), min(w, max(c0, c1))
        patch = wmap[r0:r1, c0:c1].reshape(-1, 3)
        valid = np.isfinite(patch).all(axis=1) & (np.linalg.norm(patch, axis=1) > 1e-4)
        if z_min is not None:
            valid &= patch[:, 2] >= float(z_min)
        if z_max is not None:
            valid &= patch[:, 2] <= float(z_max)
        pts = patch[valid]
        if len(pts) < 5:
            return {"error": f"too few valid pixels ({len(pts)}) in window [{r0}:{r1}, {c0}:{c1}]"}
        lo = np.percentile(pts, 5, axis=0)
        hi = np.percentile(pts, 95, axis=0)
        center = 0.5 * (lo + hi)
        extent = hi - lo
        return {
            "world_xyz": [float(center[0]), float(center[1]), float(center[2])],
            "extent_xyz": [float(extent[0]), float(extent[1]), float(extent[2])],
            "n_pixels": int(len(pts)),
            "camera": cam,
            "resolution": res,
            "step": snap.step,
        }

    # -- OSC servo motion primitives --------------------------------------------

    def _tool_move_to(self, args: dict[str, Any]) -> dict[str, Any]:
        target = np.asarray(args["xyz"], dtype=np.float64)
        gripper = float(args.get("gripper", -1.0))
        tol = float(args.get("tol", 0.012))
        step_clip = float(args.get("step_clip", 0.025))
        max_steps = int(args.get("max_steps", 80))
        target_yaw = args.get("target_yaw")
        yaw_step_clip = float(args.get("yaw_step_clip", 0.10))
        action_scale = float(args.get("action_scale", 0.05))

        steps = 0
        for _ in range(max_steps):
            pos, _ = self._eef_pos_mat()
            err = target - pos
            dist = float(np.linalg.norm(err))
            yaw_ok = True
            rz = 0.0
            if target_yaw is not None:
                cur_yaw, _ = self._eef_yaw_pitch()
                yerr = _wrap_pi(float(target_yaw) - cur_yaw)
                yaw_ok = abs(yerr) <= 0.03
                rz = float(np.clip(yerr, -yaw_step_clip, yaw_step_clip) / 0.5)
            if dist <= tol and yaw_ok:
                break
            # Compensate robosuite OSC_POSE spring-damper lag (kd/kp ~ 0.16s at 20 Hz)
            # so per-step physical travel matches step_clip cleanly without overshoot.
            osc_gain = 4.0
            cmd_mag = min(dist * osc_gain, step_clip * osc_gain, action_scale)
            dpos = err * (cmd_mag / max(dist, 1e-9))
            act = np.zeros(7, dtype=np.float64)
            act[:3] = np.clip(dpos / max(action_scale, 1e-4), -1.0, 1.0)
            act[5] = np.clip(rz, -1.0, 1.0)
            act[6] = gripper
            steps += 1
            if not self._step_sim(act):
                break

        final_pos, _ = self._eef_pos_mat()
        final_dist = float(np.linalg.norm(target - final_pos))
        snap = self._record_snapshot()
        res = {
            "target_xyz": [float(v) for v in target],
            "final_eef_pos": [float(v) for v in final_pos],
            "final_dist_m": final_dist,
            "steps_used": steps,
            "max_steps": max_steps,
            "terminated": snap.terminated,
            "truncated": snap.truncated,
        }
        return self._envelope(snap, res)

    def _tool_move_pose(self, args: dict[str, Any]) -> dict[str, Any]:
        target = np.asarray(args["xyz"], dtype=np.float64)
        target_pitch = args.get("target_pitch")
        target_yaw = args.get("target_yaw")
        gripper = float(args.get("gripper", -1.0))
        tol = float(args.get("tol", 0.015))
        step_clip = float(args.get("step_clip", 0.025))
        max_steps = int(args.get("max_steps", 80))
        action_scale = float(args.get("action_scale", 0.05))

        steps = 0
        for _ in range(max_steps):
            pos, _ = self._eef_pos_mat()
            cur_yaw, cur_pitch = self._eef_yaw_pitch()
            err = target - pos
            dist = float(np.linalg.norm(err))
            rx = 0.0
            rz = 0.0
            ori_ok = True
            if target_pitch is not None:
                perr = _wrap_pi(float(target_pitch) - cur_pitch)
                ori_ok = ori_ok and abs(perr) <= 0.04
                rx = float(np.clip(perr, -0.10, 0.10) / 0.5)
            if target_yaw is not None:
                yerr = _wrap_pi(float(target_yaw) - cur_yaw)
                ori_ok = ori_ok and abs(yerr) <= 0.04
                rz = float(np.clip(yerr, -0.10, 0.10) / 0.5)
            if dist <= tol and ori_ok:
                break
            osc_gain = 4.0
            cmd_mag = min(dist * osc_gain, step_clip * osc_gain, action_scale)
            dpos = err * (cmd_mag / max(dist, 1e-9))
            act = np.zeros(7, dtype=np.float64)
            act[:3] = np.clip(dpos / max(action_scale, 1e-4), -1.0, 1.0)
            act[3] = np.clip(rx, -1.0, 1.0)
            act[5] = np.clip(rz, -1.0, 1.0)
            act[6] = gripper
            steps += 1
            if not self._step_sim(act):
                break

        final_pos, _ = self._eef_pos_mat()
        _, final_pitch = self._eef_yaw_pitch()
        final_dist = float(np.linalg.norm(target - final_pos))
        snap = self._record_snapshot()
        res = {
            "final_eef_pos": [float(v) for v in final_pos],
            "final_dist_m": final_dist,
            "final_pitch": float(final_pitch),
            "steps_used": steps,
            "terminated": snap.terminated,
            "truncated": snap.truncated,
        }
        return self._envelope(snap, res)

    def _tool_rotate(self, args: dict[str, Any], *, axis: str) -> dict[str, Any]:
        gripper = float(args.get("gripper", 1.0))
        max_steps = int(args.get("max_steps", 40))
        tol = float(args.get("tol", 0.02))
        step_clip = float(args.get("step_clip", 0.10))

        hold_pos, _ = self._eef_pos_mat()
        cur_yaw, cur_pitch = self._eef_yaw_pitch()
        start_val = cur_yaw if axis == "yaw" else cur_pitch
        if f"target_{axis}" in args and args[f"target_{axis}"] is not None:
            target_val = float(args[f"target_{axis}"])
        else:
            target_val = _wrap_pi(start_val + float(args.get(f"delta_{axis}", 0.0)))

        steps = 0
        for _ in range(max_steps):
            pos, _ = self._eef_pos_mat()
            y, p = self._eef_yaw_pitch()
            cur = y if axis == "yaw" else p
            err = _wrap_pi(target_val - cur)
            if abs(err) <= tol:
                break
            act = np.zeros(7, dtype=np.float64)
            act[:3] = np.clip((hold_pos - pos) / 0.05, -0.5, 0.5)
            rot_cmd = float(np.clip(err, -step_clip, step_clip) / 0.5)
            act[5 if axis == "yaw" else 3] = np.clip(rot_cmd, -1.0, 1.0)
            act[6] = gripper
            steps += 1
            if not self._step_sim(act):
                break

        y_f, p_f = self._eef_yaw_pitch()
        final_val = y_f if axis == "yaw" else p_f
        final_err = _wrap_pi(target_val - final_val)
        snap = self._record_snapshot()
        res = {
            f"start_{axis}": float(start_val),
            f"target_{axis}": float(target_val),
            f"final_{axis}": float(final_val),
            "final_err": float(final_err),
            "steps_used": steps,
            "terminated": snap.terminated,
            "truncated": snap.truncated,
        }
        return self._envelope(snap, res)

    def _tool_set_gripper(self, args: dict[str, Any]) -> dict[str, Any]:
        gripper = float(args.get("gripper", 1.0))
        steps = max(1, int(args.get("steps", 5)))
        hold_pos, _ = self._eef_pos_mat()
        used = 0
        for _ in range(steps):
            pos, _ = self._eef_pos_mat()
            act = np.zeros(7, dtype=np.float64)
            act[:3] = np.clip((hold_pos - pos) / 0.05, -0.3, 0.3)
            act[6] = gripper
            used += 1
            if not self._step_sim(act):
                break
        snap = self._record_snapshot()

        # Bayesian-RUA failure-gated grasp monitoring (zero overhead when grasp succeeds)
        if self.bayesian_enabled and gripper > 0.5:
            opening = self._gripper_opening()
            if opening < 0.006:
                self.bayesian_trace["grasp_misses"] += 1
                upd = self.mda.update_belief(
                    CellEvidence(gripper_close_calls=1, gripper_empty_close=1)
                )
                self.gp_offset.observe(self.mda.last_target_label or "default", np.zeros(3), reward=0.0)
                self.bayesian_trace["mda_events"].append(
                    {
                        "step": snap.step,
                        "event": "grasp_empty_close",
                        "opening": round(float(opening), 4),
                        "belief": upd.get("belief"),
                    }
                )
            else:
                self.mda.update_belief(CellEvidence(gripper_close_calls=1, gripper_held=1))

        res = {
            "gripper": gripper,
            "steps": used,
            "terminated": snap.terminated,
            "truncated": snap.truncated,
        }
        return self._envelope(snap, res)

    def _tool_release(self, args: dict[str, Any]) -> dict[str, Any]:
        max_steps = max(1, int(args.get("max_steps", 20)))
        start_open = self._gripper_opening()
        peak_open = start_open
        hold_pos, _ = self._eef_pos_mat()
        used = 0
        for _ in range(max_steps):
            pos, _ = self._eef_pos_mat()
            act = np.zeros(7, dtype=np.float64)
            act[:3] = np.clip((hold_pos - pos) / 0.05, -0.3, 0.3)
            act[6] = -1.0
            used += 1
            cont = self._step_sim(act)
            peak_open = max(peak_open, self._gripper_opening())
            if not cont:
                break
        final_open = self._gripper_opening()
        snap = self._record_snapshot()
        res = {
            "steps_used": used,
            "start_gripper_opening": float(start_open),
            "peak_gripper_opening": float(peak_open),
            "final_gripper_opening": float(final_open),
            "terminated": snap.terminated,
            "truncated": snap.truncated,
        }
        return self._envelope(snap, res)

    # -- frozen Pi0.5 VLA primitives (open-weight RLinf-Pi05-LIBERO-130-fullshot-SFT) --

    def _pi05_chunk(self, prompt: str, chunk_steps: int = 5) -> None:
        if self._pi05_http is None:
            raise RuntimeError("Pi0.5 server URL not configured")
        rgb_a = np.ascontiguousarray(self.sim.render(256, 256, camera_name="agentview")[::-1, ::-1])
        rgb_w = np.ascontiguousarray(self.sim.render(256, 256, camera_name="robot0_eye_in_hand")[::-1, ::-1])
        pos, mat = self._eef_pos_mat()
        rotvec = SciRot.from_matrix(mat).as_rotvec()
        q0, q1 = self._gripper_qpos()
        st = np.concatenate([pos, rotvec, [q0, q1]]).astype(np.float32)

        resp = self._pi05_http.post(
            "/predict",
            json={
                "main_image_b64": base64.b64encode(self._encode_png(rgb_a)).decode("ascii"),
                "wrist_image_b64": base64.b64encode(self._encode_png(rgb_w)).decode("ascii"),
                "state": st.tolist(),
                "prompt": str(prompt),
                "num_steps": 5,
                "use_quantiles": True,
                "discrete_state_input": False,
                "apply_absolute_actions": False,
            },
        )
        resp.raise_for_status()
        actions = resp.json()["actions"]
        for act in actions[:chunk_steps]:
            if not self._step_sim(np.asarray(act, dtype=np.float64)):
                break

    def _tool_pi0_pick(self, args: dict[str, Any]) -> dict[str, Any]:
        prompt = str(args["prompt"])
        max_chunks = max(1, int(args.get("max_chunks", 24)))
        lift_thresh = float(args.get("lift_thresh", 0.05))
        gripper_closed_thresh = float(args.get("gripper_closed_thresh", 0.06))
        gripper_open_thresh = float(args.get("gripper_open_thresh", 0.0))
        descent_thresh = float(args.get("descent_thresh", 0.10))

        start_z = float(self._eef_pos_mat()[0][2])
        peak_z = start_z
        min_z = start_z
        post_min_peak_z = start_z
        min_grip = self._gripper_opening()
        last_grip = min_grip
        descent_done = False
        success = False
        chunks_used = 0

        for c in range(max_chunks):
            self._pi05_chunk(prompt, chunk_steps=5)
            chunks_used = c + 1
            z = float(self._eef_pos_mat()[0][2])
            grip = self._gripper_opening()
            peak_z = max(peak_z, z)
            if z < min_z:
                min_z = z
                post_min_peak_z = z
            else:
                post_min_peak_z = max(post_min_peak_z, z)
            if (start_z - min_z) >= descent_thresh:
                descent_done = True
            min_grip = min(min_grip, grip)
            last_grip = grip
            ascended = (post_min_peak_z - min_z) >= lift_thresh
            closed = gripper_open_thresh <= grip < gripper_closed_thresh
            if descent_done and ascended and closed:
                success = True
                break
            if self._success or self._truncated or self._cancel_event.is_set():
                success = bool(self._success)
                break

        snap = self._record_snapshot()
        if self.bayesian_enabled:
            if not success and not snap.terminated:
                self.bayesian_trace["grasp_misses"] += 1
                self.mda.update_belief(CellEvidence(gripper_close_calls=1, gripper_empty_close=1))
            else:
                self.mda.update_belief(CellEvidence(gripper_close_calls=1, gripper_held=1))

        res = {
            "name": "pick",
            "instruction": prompt,
            "success": bool(success),
            "chunks_used": chunks_used,
            "max_chunks": max_chunks,
            "peak_lift_m": float(post_min_peak_z - min_z),
            "min_gripper_opening": float(min_grip),
            "final_gripper_opening": float(last_grip),
            "terminated": snap.terminated,
            "truncated": snap.truncated,
            "diagnostics": {
                "start_eef_z": round(start_z, 4),
                "peak_eef_z": round(peak_z, 4),
                "min_eef_z": round(min_z, 4),
                "post_min_peak_z": round(post_min_peak_z, 4),
                "descent_m": round(start_z - min_z, 4),
                "post_min_ascent_m": round(post_min_peak_z - min_z, 4),
                "descent_done": descent_done,
            },
        }
        return self._envelope(snap, res)

    def _tool_pi0_doubled(self, args: dict[str, Any]) -> dict[str, Any]:
        prompt = str(args["prompt"])
        max_chunks = max(1, int(args.get("max_chunks", 20)))
        chunks_used = 0
        for c in range(max_chunks):
            self._pi05_chunk(prompt, chunk_steps=5)
            chunks_used = c + 1
            if self._success or self._truncated or self._cancel_event.is_set():
                break
        snap = self._record_snapshot()
        res = {
            "success": snap.terminated,
            "chunks_used": chunks_used,
            "max_chunks": max_chunks,
            "terminated": snap.terminated,
            "truncated": snap.truncated,
        }
        return self._envelope(snap, res)
