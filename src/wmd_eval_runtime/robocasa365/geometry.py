import os

import gymnasium as gym
import numpy as np


ROBO_RAYROPE_CAMERA_NAMES = (
    "robot0_agentview_left",
    "robot0_agentview_right",
    "robot0_eye_in_hand",
)
ROBO_RAYROPE_K_KEY = "robo_rayrope_K"
ROBO_RAYROPE_T_KEY = "robo_rayrope_T_base_cam"


class RoboRayRoPEGeometryWrapper(gym.ObservationWrapper):

    def __init__(
        self,
        env,
        *,
        camera_names: tuple[str, ...] = ROBO_RAYROPE_CAMERA_NAMES,
        strict: bool | None = None,
    ):
        super().__init__(env)
        self.camera_names = tuple(camera_names)
        self.strict = (
            os.environ.get("WMD_ROBO_RAYROPE_GEOM_STRICT", "0").lower()
            in {"1", "true", "yes"}
            if strict is None
            else strict
        )
        self._warned_fallback = False
        self._base_body_names = (
            "mobilebase0_base",
            "mobilebase0_support",
            "robot0_base",
            "robot0_base_link",
            "robot0_link0",
            "base",
        )

        if isinstance(self.observation_space, gym.spaces.Dict):
            spaces = dict(self.observation_space.spaces)
            n_cam = len(self.camera_names)
            spaces[ROBO_RAYROPE_K_KEY] = gym.spaces.Box(
                low=-np.inf,
                high=np.inf,
                shape=(n_cam, 3, 3),
                dtype=np.float32,
            )
            spaces[ROBO_RAYROPE_T_KEY] = gym.spaces.Box(
                low=-np.inf,
                high=np.inf,
                shape=(n_cam, 4, 4),
                dtype=np.float32,
            )
            self.observation_space = gym.spaces.Dict(spaces)

    def observation(self, observation):
        K, T_base_cam = self._compute_geometry(observation)
        observation = dict(observation)
        observation[ROBO_RAYROPE_K_KEY] = K
        observation[ROBO_RAYROPE_T_KEY] = T_base_cam
        return observation

    def _unwrap_candidates(self):
        cur = self.env
        visited = set()
        while cur is not None and id(cur) not in visited:
            visited.add(id(cur))
            yield cur
            inner = getattr(cur, "env", None)
            if inner is not None and inner is not cur:
                cur = inner
                continue
            unwrapped = getattr(cur, "unwrapped", None)
            if unwrapped is not None and unwrapped is not cur:
                cur = unwrapped
                continue
            break

    def _find_sim(self):
        for candidate in self._unwrap_candidates():
            try:
                sim = getattr(candidate, "sim", None)
            except Exception:
                sim = None
            if sim is not None:
                return sim
            try:
                inner_env = getattr(candidate, "env", None)
                sim = getattr(inner_env, "sim", None) if inner_env is not None else None
            except Exception:
                sim = None
            if sim is not None:
                return sim
        raise RuntimeError("Could not find a MuJoCo sim object under the RoboCasa gym wrapper")

    def _camera_size(self, observation, camera_name: str) -> tuple[int, int]:
        for key in (f"video.{camera_name}", f"{camera_name}_image"):
            value = observation.get(key) if isinstance(observation, dict) else None
            if hasattr(value, "shape") and len(value.shape) >= 2:
                return int(value.shape[0]), int(value.shape[1])

        for candidate in self._unwrap_candidates():
            widths = getattr(candidate, "camera_widths", None)
            heights = getattr(candidate, "camera_heights", None)
            names = getattr(candidate, "camera_names", None)
            if widths is None or heights is None:
                continue
            names = list(names) if names is not None else list(self.camera_names)
            try:
                idx = names.index(camera_name)
            except ValueError:
                idx = 0

            def select(value):
                if isinstance(value, (list, tuple, np.ndarray)):
                    return value[idx if idx < len(value) else 0]
                return value

            return int(select(heights)), int(select(widths))
        return 256, 256

    def _base_pose_world(self, sim) -> np.ndarray:
        for body_name in self._base_body_names:
            try:
                body_id = sim.model.body_name2id(body_name)
            except Exception:
                continue
            T_world_base = np.eye(4, dtype=np.float64)
            T_world_base[:3, 3] = np.asarray(sim.data.body_xpos[body_id], dtype=np.float64)
            T_world_base[:3, :3] = np.asarray(
                sim.data.body_xmat[body_id], dtype=np.float64
            ).reshape(3, 3)
            return T_world_base
        return np.eye(4, dtype=np.float64)

    def _fallback_geometry(self, observation) -> tuple[np.ndarray, np.ndarray]:
        K_all = []
        T_all = []
        for camera_name in self.camera_names:
            height, width = self._camera_size(observation, camera_name)
            fovy = 45.0
            focal = 0.5 * float(height) / np.tan(fovy * np.pi / 360.0)
            K_all.append(
                np.array(
                    [
                        [focal, 0.0, width / 2.0],
                        [0.0, focal, height / 2.0],
                        [0.0, 0.0, 1.0],
                    ],
                    dtype=np.float32,
                )
            )
            T_all.append(np.eye(4, dtype=np.float32))
        return np.stack(K_all, axis=0), np.stack(T_all, axis=0)

    def _compute_geometry(self, observation) -> tuple[np.ndarray, np.ndarray]:
        try:
            from robosuite.utils.camera_utils import (
                get_camera_extrinsic_matrix,
                get_camera_intrinsic_matrix,
            )

            sim = self._find_sim()
            T_world_to_base = np.linalg.inv(self._base_pose_world(sim))
            K_all = []
            T_all = []
            for camera_name in self.camera_names:
                height, width = self._camera_size(observation, camera_name)
                K_all.append(
                    get_camera_intrinsic_matrix(
                        sim,
                        camera_name,
                        camera_height=height,
                        camera_width=width,
                    ).astype(np.float32)
                )
                T_world_cam = get_camera_extrinsic_matrix(sim, camera_name).astype(np.float64)
                T_all.append((T_world_to_base @ T_world_cam).astype(np.float32))
            return np.stack(K_all, axis=0), np.stack(T_all, axis=0)
        except Exception as exc:
            if self.strict:
                raise
            if not self._warned_fallback:
                print(f"[Robo-RayRoPE] Geometry fallback is active: {exc}")
                self._warned_fallback = True
            return self._fallback_geometry(observation)

