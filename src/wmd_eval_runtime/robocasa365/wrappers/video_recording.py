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

import os
from pathlib import Path
import random

import av
import cv2
import gymnasium as gym
import numpy as np
from wmd_eval_runtime.robocasa365.video_time import get_accumulate_timestamp_idxs


class VideoRecorder:
    def __init__(
        self,
        fps,
        codec,
        input_pix_fmt,
        **kwargs,
    ):

        self.fps = fps
        self.codec = codec
        self.input_pix_fmt = input_pix_fmt
        self.kwargs = kwargs
        self._reset_state()

    def _reset_state(self):
        self.container = None
        self.stream = None
        self.shape = None
        self.dtype = None
        self.start_time = None
        self.next_global_idx = 0

    @classmethod
    def create_h264(
        cls,
        fps,
        codec="h264",
        input_pix_fmt="rgb24",
        output_pix_fmt="yuv420p",
        crf=18,
        profile="high",
        **kwargs,
    ):
        obj = cls(
            fps=fps,
            codec=codec,
            input_pix_fmt=input_pix_fmt,
            pix_fmt=output_pix_fmt,
            options={"crf": str(crf), "profile:v": "high"},
            **kwargs,
        )
        return obj

    def __del__(self):
        self.stop()

    def is_ready(self):
        return self.stream is not None

    def start(self, file_path, start_time=None):
        if self.is_ready():
            self.stop()

        self.container = av.open(file_path, mode="w")
        self.stream = self.container.add_stream(self.codec, rate=self.fps)
        codec_context = self.stream.codec_context
        for k, v in self.kwargs.items():
            setattr(codec_context, k, v)
        self.start_time = start_time

    def write_frame(self, img: np.ndarray, frame_time=None):
        if not self.is_ready():
            raise RuntimeError("Must run start() before writing!")

        n_repeats = 1
        if self.start_time is not None:
            local_idxs, global_idxs, self.next_global_idx = get_accumulate_timestamp_idxs(
                timestamps=[frame_time],
                start_time=self.start_time,
                dt=1 / self.fps,
                next_global_idx=self.next_global_idx,
            )
            n_repeats = len(local_idxs)

        if self.shape is None:
            self.shape = img.shape
            self.dtype = img.dtype
            h, w, c = img.shape
            self.stream.width = w
            self.stream.height = h
        assert img.shape == self.shape
        assert img.dtype == self.dtype

        frame = av.VideoFrame.from_ndarray(img, format=self.input_pix_fmt)
        for i in range(n_repeats):
            for packet in self.stream.encode(frame):
                self.container.mux(packet)

    def stop(self):
        if not self.is_ready():
            return

        for packet in self.stream.encode():
            self.container.mux(packet)

        self.container.close()

        self._reset_state()


class VideoRecordingWrapper(gym.Wrapper):
    def __init__(
        self,
        env,
        video_recorder: VideoRecorder,
        mode="rgb_array",
        video_dir: Path | None = None,
        steps_per_render=1,
        max_episode_steps=720,
        overlay_text=True,
        **kwargs,
    ):
        super().__init__(env)

        if video_dir is not None:
            video_dir.mkdir(parents=True, exist_ok=True)

        self.mode = mode
        self.render_kwargs = kwargs
        self.steps_per_render = steps_per_render
        self.max_episode_steps = max_episode_steps
        self.video_dir = video_dir
        self.video_recorder = video_recorder
        self.file_path = None
        self.overlay_text = overlay_text

        self.step_count = 0

        self.is_success = False

        self.episode_id = kwargs.get("start_episode_id", -1)
        self.name_prefix = kwargs.get("name_prefix", "episode")
        self.base_seed = kwargs.get("base_seed", None)
        self.seed_stride = int(kwargs.get("seed_stride", 100000))

    def _resize_frames_to_common_height(self, frames):
        if not frames:
            return frames

        target_height = min(frame.shape[0] for frame in frames)
        target_height = target_height - (target_height % 2)

        resized_frames = []
        for frame in frames:
            if frame.shape[0] != target_height:
                h, w = frame.shape[:2]
                new_width = int(w * target_height / h)
                new_width = new_width - (new_width % 2)

                resized_frame = cv2.resize(
                    frame, (new_width, target_height), interpolation=cv2.INTER_LINEAR
                )
                resized_frames.append(resized_frame)
            else:
                resized_frames.append(frame)

        return resized_frames

    def reset(self, **kwargs):
        if kwargs.get("seed", None) is None and self.base_seed is not None:
            try:
                base_seed_int = int(self.base_seed)
                ep_id_int = int(self.episode_id)
                episode_seed = base_seed_int * self.seed_stride + ep_id_int
                kwargs["seed"] = episode_seed
                random.seed(episode_seed)
                np.random.seed(episode_seed)
                try:
                    unwrapped = getattr(self.env, "unwrapped", None)
                    robosuite_env = None
                    if unwrapped is not None and hasattr(unwrapped, "env"):
                        robosuite_env = unwrapped.env
                    elif unwrapped is not None:
                        robosuite_env = unwrapped

                    if robosuite_env is not None:
                        if hasattr(robosuite_env, "seed"):
                            robosuite_env.seed = episode_seed
                        if hasattr(robosuite_env, "rng"):
                            robosuite_env.rng = np.random.default_rng(episode_seed)
                except Exception:
                    pass
            except (TypeError, ValueError):
                pass

        result = super().reset(**kwargs)
        previous_step_count = self.step_count
        self.frames = list()
        self.step_count = 1
        self.video_recorder.stop()

        if self.video_dir is not None and self.file_path is not None and self.file_path.exists():
            original_filestem = self.file_path.stem
            new_filestem = f"{original_filestem}-"
            new_filestem += "success" if self.is_success else "failure"

            new_file_path = self.video_dir / f"{new_filestem}.mp4"
            if previous_step_count >= self.max_episode_steps or self.is_success:
                os.rename(self.file_path, new_file_path)
            else:
                print(
                    f"Skipping video recording for unfinished episode {previous_step_count} / {self.max_episode_steps}"
                )
                os.remove(self.file_path)

        self.is_success = False

        if self.video_dir is not None:
            self.episode_id += 1
            filename = f"{self.name_prefix}-episode_{self.episode_id}.mp4"
            self.file_path = self.video_dir / filename
        return result

    def step(self, action):
        result = super().step(action)
        self.step_count += 1
        if self.file_path is not None and ((self.step_count % self.steps_per_render) == 0):
            if not self.video_recorder.is_ready():
                self.video_recorder.start(self.file_path)

            obs = result[0]
            video_frames = []
            for k, v in obs.items():
                if "video" in k:
                    video_frames.append(v)

            assert len(video_frames) > 0, "No video frame found in the observation"

            if len(video_frames) > 1:
                video_frames = self._resize_frames_to_common_height(video_frames)

            if len(video_frames) == 1:
                frame = video_frames[0]
            else:
                frame = np.concatenate(video_frames, axis=1)
            assert frame.dtype == np.uint8

            if self.overlay_text:
                auto_language_key = [
                    k
                    for k in result[0].keys()
                    if k.startswith("annotation.") or k.startswith("language.")
                ][0]
                language = result[0][auto_language_key]
                language = language + " (" + str(int(result[-1]["success"])) + ")"
                font = cv2.FONT_HERSHEY_SIMPLEX
                font_thickness = 2
                font_color = (255, 255, 255)
                padding = 5

                target_width = frame.shape[1] - 2 * padding
                font_scale = 1.0

                text_size = cv2.getTextSize(language, font, font_scale, font_thickness)[0]
                if text_size[0] > target_width:
                    while text_size[0] > target_width and font_scale > 0.1:
                        font_scale *= 0.9
                        text_size = cv2.getTextSize(language, font, font_scale, font_thickness)[0]
                else:
                    while text_size[0] < target_width and font_scale < 2.0:
                        font_scale *= 1.1
                        text_size = cv2.getTextSize(language, font, font_scale, font_thickness)[0]
                    font_scale *= 0.9

                text_x = padding
                text_y = frame.shape[0] - 20

                cv2.rectangle(
                    frame,
                    (text_x - padding, text_y - text_size[1] - padding),
                    (text_x + text_size[0] + padding, text_y + padding),
                    (0, 0, 0),
                    -1,
                )

                cv2.putText(
                    frame, language, (text_x, text_y), font, font_scale, font_color, font_thickness
                )

            self.video_recorder.write_frame(frame)

        info = result[-1]
        self.is_success |= info["success"]

        return result

    def render(self, mode="rgb_array", **kwargs):
        if self.video_recorder.is_ready():
            self.video_recorder.stop()
        return self.file_path
