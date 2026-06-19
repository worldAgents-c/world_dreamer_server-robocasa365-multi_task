# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# This file has been modified from the original NVIDIA Isaac GR00T N1.7.
# Original source: https://github.com/NVIDIA/Isaac-GR00T

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass, field
import os
from pathlib import Path
import random
import re
import time
from typing import Any
import uuid

import gymnasium as gym
import numpy as np
from tqdm import tqdm

from wmd_eval_runtime.robocasa365.geometry import RoboRayRoPEGeometryWrapper
from wmd_eval_runtime.robocasa365.wrappers.multistep import MultiStepWrapper
from wmd_eval_runtime.transport import PolicyClient


@dataclass(frozen=True)
class RecordingSpec:
    video_dir: str | None = None
    steps_per_render: int = 2
    max_episode_steps: int = 720
    fps: int = 20
    codec: str = "h264"
    input_pix_fmt: str = "rgb24"
    crf: int = 22
    thread_type: str = "FRAME"
    thread_count: int = 1
    overlay_text: bool = True


@dataclass(frozen=True)
class TemporalSpec:
    video_delta_indices: np.ndarray = field(default_factory=lambda: np.array([0]))
    state_delta_indices: np.ndarray | None = field(default_factory=lambda: np.array([0]))
    n_action_steps: int = 8
    max_episode_steps: int = 720
    terminate_on_success: bool = True


@dataclass(frozen=True)
class RolloutSpec:
    env_name: str
    split: str
    n_episodes: int
    n_envs: int
    seed: int
    verbose: bool
    recording: RecordingSpec
    temporal: TemporalSpec


@dataclass
class EpisodeLedger:
    video_dir: Path | None
    max_episode_by_env: dict[int, int]
    successes: list[bool]

    VIDEO_RE = re.compile(
        r".*_env(?P<env>\d+)-episode_(?P<episode>\d+)-(?P<status>success|failure)\.mp4$"
    )

    @classmethod
    def open(cls, video_dir: str | None, n_envs: int) -> "EpisodeLedger":
        root = Path(video_dir) if video_dir else None
        max_episode_by_env = {idx: -1 for idx in range(n_envs)}
        recovered: list[tuple[int, int, bool]] = []

        if root is None or not root.exists():
            return cls(root, max_episode_by_env, [])

        for video in root.glob("*.mp4"):
            match = cls.VIDEO_RE.match(video.name)
            if match is None:
                try:
                    video.unlink()
                    print(f"[i] removed incomplete video: {video.name}")
                except OSError as exc:
                    print(f"[warn] could not remove incomplete video {video.name}: {exc}")
                continue

            env_idx = int(match.group("env"))
            episode_idx = int(match.group("episode"))
            if 0 <= env_idx < n_envs:
                max_episode_by_env[env_idx] = max(max_episode_by_env[env_idx], episode_idx)
                recovered.append((episode_idx, env_idx, match.group("status") == "success"))
            else:
                print(f"[warn] ignoring video from env index {env_idx}: {video.name}")

        recovered.sort(key=lambda item: (item[0], item[1]))
        return cls(root, max_episode_by_env, [item[2] for item in recovered])

    def csv_path(self) -> Path | None:
        return None if self.video_dir is None else self.video_dir / "simulation_results.csv"

    def completed_count(self) -> int:
        return len(self.successes)

    def starting_episode_ids(self, per_env_targets: list[int]) -> tuple[list[int], int]:
        starts: list[int] = []
        accepted_existing = 0
        for env_idx, target in enumerate(per_env_targets):
            already = max(0, self.max_episode_by_env.get(env_idx, -1) + 1)
            accepted = min(already, target)
            starts.append(accepted)
            accepted_existing += accepted
        return starts, accepted_existing

    def write_row(
        self,
        *,
        env_name: str,
        env_idx: int,
        episode_idx: int,
        success: bool,
        reward: float,
        steps: int,
    ) -> None:
        csv_path = self.csv_path()
        if csv_path is None:
            return

        csv_path.parent.mkdir(parents=True, exist_ok=True)
        rows: list[dict[str, str]] = []
        if csv_path.exists():
            with csv_path.open("r", encoding="utf-8", newline="") as f:
                rows = list(csv.DictReader(f))

        filtered = [
            row
            for row in rows
            if not (
                int(row.get("env_idx", -1)) == env_idx
                and int(row.get("episode_idx", -1)) == episode_idx
            )
        ]
        status = "success" if success else "failure"
        filtered.append(
            {
                "env_idx": str(env_idx),
                "episode_idx": str(episode_idx),
                "success": str(int(success)),
                "reward": str(float(reward)),
                "steps": str(int(steps)),
                "video_path": (
                    f"{env_name.replace('/', '_')}_env{env_idx:02d}"
                    f"-episode_{episode_idx}-{status}.mp4"
                ),
            }
        )
        with csv_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=["env_idx", "episode_idx", "success", "reward", "steps", "video_path"],
                lineterminator="\n",
            )
            writer.writeheader()
            writer.writerows(filtered)


def _per_env_targets(total_episodes: int, n_envs: int) -> list[int]:
    base = total_episodes // n_envs
    remainder = total_episodes % n_envs
    return [base + int(idx < remainder) for idx in range(n_envs)]


def _as_success(value: Any) -> bool:
    if isinstance(value, np.ndarray):
        return bool(np.any(value))
    if isinstance(value, (list, tuple)):
        return bool(np.any(value))
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return bool(value)
    raise ValueError(f"unsupported success value type: {type(value)}")


def _field(config: Any, name: str) -> Any:
    return config[name] if isinstance(config, dict) else getattr(config, name)


def _make_base_env(env_name: str, split: str, seed: int) -> gym.Env:
    if not env_name.startswith("robocasa/"):
        raise ValueError(f"expected env name 'robocasa/<task>', got: {env_name}")

    import robocasa  # noqa: F401
    import robosuite  # noqa: F401

    os.environ["MUJOCO_GL"] = "egl"
    os.environ["PYOPENGL_PLATFORM"] = "egl"
    return RoboRayRoPEGeometryWrapper(gym.make(env_name, split=split, seed=seed))


def _build_env_factory(
    spec: RolloutSpec,
    env_idx: int,
    start_episode_id: int,
):
    def factory() -> gym.Env:
        env_seed = spec.seed + env_idx
        random.seed(env_seed)
        np.random.seed(env_seed)
        print(
            f"[i] create {spec.env_name} env={env_idx} "
            f"seed={env_seed} start_episode={start_episode_id}"
        )

        env = _make_base_env(spec.env_name, spec.split, env_seed)
        if spec.recording.video_dir is not None:
            from wmd_eval_runtime.robocasa365.wrappers.video_recording import (
                VideoRecorder,
                VideoRecordingWrapper,
            )

            recorder = VideoRecorder.create_h264(
                fps=spec.recording.fps,
                codec=spec.recording.codec,
                input_pix_fmt=spec.recording.input_pix_fmt,
                crf=spec.recording.crf,
                thread_type=spec.recording.thread_type,
                thread_count=spec.recording.thread_count,
            )
            env = VideoRecordingWrapper(
                env,
                recorder,
                video_dir=Path(spec.recording.video_dir),
                steps_per_render=spec.recording.steps_per_render,
                max_episode_steps=spec.recording.max_episode_steps,
                overlay_text=spec.recording.overlay_text,
                name_prefix=f"{spec.env_name.replace('/', '_')}_env{env_idx:02d}",
                base_seed=env_seed,
                seed_stride=100000,
                start_episode_id=start_episode_id - 1,
            )

        return MultiStepWrapper(
            env,
            video_delta_indices=spec.temporal.video_delta_indices,
            state_delta_indices=spec.temporal.state_delta_indices,
            n_action_steps=spec.temporal.n_action_steps,
            max_episode_steps=spec.temporal.max_episode_steps,
            terminate_on_success=spec.temporal.terminate_on_success,
        )

    return factory


class RoboCasa365Runner:
    def __init__(self, spec: RolloutSpec, policy: Any):
        self.spec = spec
        self.policy = policy
        self.per_env_targets = _per_env_targets(spec.n_episodes, spec.n_envs)
        self.ledger = EpisodeLedger.open(spec.recording.video_dir, spec.n_envs)
        self.start_episode_ids, self.completed = self.ledger.starting_episode_ids(
            self.per_env_targets
        )
        self.successes = list(self.ledger.successes[: self.completed])
        self.episode_infos: dict[str, list[Any]] = {}

    def run(self) -> tuple[str, list[bool], dict[str, list[Any]]]:
        started_at = time.time()
        if self.completed >= self.spec.n_episodes:
            print("[i] requested episodes already exist")
            return self.spec.env_name, self.successes[: self.spec.n_episodes], {}

        env = self._open_vector_env()
        try:
            results = self._rollout(env)
        finally:
            env.reset()
            env.close()

        elapsed = time.time() - started_at
        print(f"Collecting {self.spec.n_episodes} episodes took {elapsed} seconds")
        self._write_summary(elapsed)
        return results

    def _open_vector_env(self):
        factories = [
            _build_env_factory(self.spec, idx, self.start_episode_ids[idx])
            for idx in range(self.spec.n_envs)
        ]
        if self.spec.n_envs == 1:
            return gym.vector.SyncVectorEnv(factories)
        return gym.vector.AsyncVectorEnv(factories, shared_memory=False, context="spawn")

    def _rollout(self, env) -> tuple[str, list[bool], dict[str, list[Any]]]:
        observations, _ = env.reset()
        self.policy.reset()

        current_rewards = [0.0 for _ in range(self.spec.n_envs)]
        current_lengths = [0 for _ in range(self.spec.n_envs)]
        current_successes = [False for _ in range(self.spec.n_envs)]
        next_episode_idx = self.start_episode_ids[:]
        reset_mask = [True for _ in range(self.spec.n_envs)]
        session_ids = [
            f"{self.spec.env_name}_env{idx}_{uuid.uuid4().hex[:8]}"
            for idx in range(self.spec.n_envs)
        ]
        print(f"[i] session ids: {session_ids}")

        pbar = tqdm(total=self.spec.n_episodes, initial=self.completed, desc="Episodes")
        step_idx = 0
        while self.completed < self.spec.n_episodes:
            if all(next_episode_idx[idx] >= self.per_env_targets[idx] for idx in range(self.spec.n_envs)):
                break

            options = {"reset_session": reset_mask, "session_ids": session_ids}
            if self.spec.verbose:
                self._print_step_debug(step_idx, observations, options)

            actions, _ = self.policy.get_action(observations, options=options)
            reset_mask = [False for _ in range(self.spec.n_envs)]

            next_obs, rewards, terminations, truncations, infos = env.step(actions)
            for env_idx in range(self.spec.n_envs):
                current_rewards[env_idx] += float(rewards[env_idx])
                current_lengths[env_idx] += 1
                current_successes[env_idx] |= self._step_success(infos, env_idx)

                episode_done = bool(terminations[env_idx] or truncations[env_idx])
                if not episode_done:
                    continue
                if next_episode_idx[env_idx] >= self.per_env_targets[env_idx]:
                    continue

                success = self._final_success(infos, env_idx, current_successes[env_idx])
                is_valid = self._collect_optional_infos(infos, env_idx)
                if is_valid:
                    self.successes.append(success)
                    self.ledger.write_row(
                        env_name=self.spec.env_name,
                        env_idx=env_idx,
                        episode_idx=next_episode_idx[env_idx],
                        success=success,
                        reward=current_rewards[env_idx],
                        steps=current_lengths[env_idx],
                    )
                    self.completed += 1
                    pbar.update(1)

                next_episode_idx[env_idx] += 1
                current_rewards[env_idx] = 0.0
                current_lengths[env_idx] = 0
                current_successes[env_idx] = False
                reset_mask[env_idx] = True

            observations = next_obs
            step_idx += 1

        pbar.close()
        if len(self.successes) < self.spec.n_episodes:
            raise AssertionError(
                f"Expected at least {self.spec.n_episodes} episodes, got {len(self.successes)}"
            )
        return self.spec.env_name, self.successes[: self.spec.n_episodes], self.episode_infos

    def _step_success(self, infos: dict[str, Any], env_idx: int) -> bool:
        if "success" not in infos:
            return False
        return _as_success(infos["success"][env_idx])

    def _final_success(self, infos: dict[str, Any], env_idx: int, fallback: bool) -> bool:
        final_info = infos.get("final_info")
        if final_info is None or final_info[env_idx] is None:
            return bool(fallback)
        if "success" not in final_info[env_idx]:
            return bool(fallback)
        return bool(fallback) or _as_success(final_info[env_idx]["success"])

    def _collect_optional_infos(self, infos: dict[str, Any], env_idx: int) -> bool:
        is_valid = True
        if "task_progress" in infos:
            self.episode_infos.setdefault("task_progress", []).append(infos["task_progress"][env_idx][-1])
        if "q_score" in infos:
            self.episode_infos.setdefault("q_score", []).append(np.max(infos["q_score"][env_idx]))
        if "valid" in infos:
            is_valid = bool(np.all(infos["valid"][env_idx]))
            self.episode_infos.setdefault("valid", []).append(is_valid)
        return is_valid

    def _write_summary(self, elapsed: float) -> None:
        if self.spec.recording.video_dir is None:
            return
        root = Path(self.spec.recording.video_dir)
        root.mkdir(parents=True, exist_ok=True)
        rate = float(np.mean(self.successes[: self.spec.n_episodes])) if self.successes else 0.0
        (root / "summary.txt").write_text(
            f"Collecting {self.spec.n_episodes} episodes took {elapsed:.2f} seconds\n"
            f"Success rate: {rate:.2f}\n",
            encoding="utf-8",
        )

    @staticmethod
    def _print_step_debug(step_idx: int, observations: Any, options: dict[str, Any]) -> None:
        print(f"\n[client] step={step_idx} options={options}")
        if not isinstance(observations, dict):
            print(f"[client] observation type={type(observations)}")
            return
        for key, value in observations.items():
            shape = getattr(value, "shape", None)
            if shape is not None:
                print(f"[client] obs[{key}] shape={shape} dtype={getattr(value, 'dtype', None)}")
            else:
                print(f"[client] obs[{key}] type={type(value)}")


def create_sim_policy(
    model_path: str,
    policy_client_host: str = "",
    policy_client_port: int | None = None,
) -> Any:
    if policy_client_host and policy_client_port:
        return PolicyClient(host=policy_client_host, port=policy_client_port)
    raise ValueError(
        "RoboCasa365 evaluation connects to a running policy server. "
        "Use --policy-client-host and --policy-client-port."
    )


def run_sim_policy(
    env_name: str,
    n_episodes: int,
    max_episode_steps: int,
    model_path: str = "",
    policy_client_host: str = "",
    policy_client_port: int | None = None,
    n_envs: int = 8,
    n_action_steps: int = 8,
    video_dir: str | None = None,
    seed: int = 42,
    robocasa_split: str = "pretrain",
    verbose: bool = False,
):
    if video_dir is None:
        token = Path(model_path).name if model_path else env_name.replace("/", "_")
        video_dir = f"/tmp/robocasa365_eval_{token}_ac{n_action_steps}_{uuid.uuid4().hex[:8]}"

    policy = create_sim_policy(model_path, policy_client_host, policy_client_port)
    modality_configs = policy.get_modality_config()
    video_delta_indices = np.asarray(_field(modality_configs["video"], "delta_indices"))
    state_delta_indices = (
        np.asarray(_field(modality_configs["state"], "delta_indices"))
        if "state" in modality_configs
        else None
    )

    print(f"Using video_delta_indices: {video_delta_indices}")
    if state_delta_indices is not None:
        print(f"Using state_delta_indices: {state_delta_indices}")

    spec = RolloutSpec(
        env_name=env_name,
        split=robocasa_split,
        n_episodes=max(n_episodes, n_envs),
        n_envs=n_envs,
        seed=seed,
        verbose=verbose,
        recording=RecordingSpec(video_dir=video_dir, max_episode_steps=max_episode_steps),
        temporal=TemporalSpec(
            video_delta_indices=video_delta_indices,
            state_delta_indices=state_delta_indices,
            n_action_steps=n_action_steps,
            max_episode_steps=max_episode_steps,
            terminate_on_success=True,
        ),
    )
    results = RoboCasa365Runner(spec, policy).run()
    print("Video saved to: ", spec.recording.video_dir)
    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-episode-steps", "--max_episode_steps", dest="max_episode_steps", type=int, default=504)
    parser.add_argument("--n-episodes", "--n_episodes", dest="n_episodes", type=int, default=50)
    parser.add_argument("--model-path", "--model_path", dest="model_path", type=str, default="")
    parser.add_argument("--policy-client-host", "--policy_client_host", dest="policy_client_host", type=str, default="")
    parser.add_argument("--policy-client-port", "--policy_client_port", dest="policy_client_port", type=int, default=None)
    parser.add_argument("--env-name", "--env_name", dest="env_name", type=str, default="robocasa/CloseFridge")
    parser.add_argument("--n-envs", "--n_envs", dest="n_envs", type=int, default=8)
    parser.add_argument("--n-action-steps", "--n_action_steps", dest="n_action_steps", type=int, default=8)
    parser.add_argument("--video-dir", "--video_dir", dest="video_dir", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--robocasa-split",
        "--robocasa_split",
        dest="robocasa_split",
        type=str,
        default="pretrain",
        choices=["pretrain", "target"],
    )
    parser.add_argument("--verbose", action="store_true", default=False)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    using_local_model = bool(args.model_path)
    using_server = bool(args.policy_client_host and args.policy_client_port is not None)
    if using_local_model == using_server:
        raise ValueError("provide exactly one policy source: --model-path or --policy-client-host/--policy-client-port")

    results = run_sim_policy(
        env_name=args.env_name,
        n_episodes=args.n_episodes,
        max_episode_steps=args.max_episode_steps,
        model_path=args.model_path,
        policy_client_host=args.policy_client_host,
        policy_client_port=args.policy_client_port,
        n_envs=args.n_envs,
        n_action_steps=args.n_action_steps,
        video_dir=args.video_dir,
        seed=args.seed,
        robocasa_split=args.robocasa_split,
        verbose=args.verbose,
    )
    print("results: ", results)
    print("success rate: ", np.mean(results[1]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
