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

from typing import Any


class BasePolicy:
    def __init__(self, *, strict: bool = True):
        self.strict = bool(strict)

    def check_observation(self, observation: dict[str, Any]) -> None:
        self._missing("check_observation")

    def check_action(self, action: dict[str, Any]) -> None:
        self._missing("check_action")

    def _get_action(
        self, observation: dict[str, Any], options: dict[str, Any] | None = None
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        self._missing("_get_action")

    def get_action(
        self, observation: dict[str, Any], options: dict[str, Any] | None = None
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        return self._checked_step(observation, options)

    def _checked_step(
        self,
        observation: dict[str, Any],
        options: dict[str, Any] | None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        if self.strict:
            self.check_observation(observation)
        action, metadata = self._get_action(observation, options)
        if self.strict:
            self.check_action(action)
        return action, metadata

    def reset(self, options: dict[str, Any] | None = None) -> dict[str, Any]:
        self._missing("reset")

    @staticmethod
    def _missing(name: str):
        raise NotImplementedError(f"Policy subclass must implement {name}()")


class PolicyWrapper(BasePolicy):
    def __init__(self, policy: BasePolicy, *, strict: bool = True):
        super().__init__(strict=strict)
        self.policy = policy

    def reset(self, options: dict[str, Any] | None = None) -> dict[str, Any]:
        return self.policy.reset(options)
