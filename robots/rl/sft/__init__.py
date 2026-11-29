# Copyright 2026 The RPent Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Standalone rollout, trajectory collection, and verified SFT export package."""

from __future__ import annotations

from robots.rl.sft.export import (
    CleanChain,
    ExportFormat,
    HistoryMode,
    convert_trajectory,
    convert_trajectory_to_samples,
    discover_trajectory_files,
)
from robots.rl.sft.llm_client import (
    FAILOVER_LLM_STATUS,
    RETRYABLE_LLM_STATUS,
    CompactionTokenCounter,
    ContextLengthExceededError,
    EndpointPool,
    ProviderMode,
    detect_provider,
    parse_model_urls,
    split_inline_thinking,
)
from robots.rl.sft.rollout import InfraEpisodeError, run_episode
from robots.rl.sft.schedule import (
    build_episode_schedule,
    parse_shard_spec,
    sanitize_episode_key,
)
from robots.rl.sft.verify import (
    render_ms_swift_row_with_qwen3_5_template,
    verify_exported_samples,
)

__all__ = [
    "CleanChain",
    "CompactionTokenCounter",
    "ContextLengthExceededError",
    "EndpointPool",
    "ExportFormat",
    "FAILOVER_LLM_STATUS",
    "HistoryMode",
    "InfraEpisodeError",
    "ProviderMode",
    "RETRYABLE_LLM_STATUS",
    "build_episode_schedule",
    "convert_trajectory",
    "convert_trajectory_to_samples",
    "detect_provider",
    "discover_trajectory_files",
    "parse_model_urls",
    "parse_shard_spec",
    "render_ms_swift_row_with_qwen3_5_template",
    "run_episode",
    "sanitize_episode_key",
    "split_inline_thinking",
    "verify_exported_samples",
]
