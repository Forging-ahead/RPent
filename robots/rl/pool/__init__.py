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

"""Modular warm GPU simulator pool server, router, VRAM monitor, and worker host."""

from robots.rl.pool.http_app import (
    ExecuteRequest,
    OpenRequest,
    _encode_image_response,
    _wants_binary,
    create_app,
    create_router_app,
)
from robots.rl.pool.manager import SimPoolManager, _WorkerHandle
from robots.rl.pool.router import SimPoolRouter
from robots.rl.pool.vram import (
    _OOM_ERROR_TOKENS,
    SimPoolCapacityError,
    _GpuVramMonitor,
    _is_retryable_open_http_error,
    _PendingVramTracker,
    _VramReservation,
    is_oom_or_crash_error,
)
from robots.rl.pool.worker import (
    _async_recv,
    _async_send,
    _configure_worker_gpu,
    _preload_simulator,
    _recv_exact,
    _recv_msg,
    _run_worker,
    _send_msg,
    _WorkerSessionHost,
)

__all__ = [
    "ExecuteRequest",
    "OpenRequest",
    "SimPoolCapacityError",
    "SimPoolManager",
    "SimPoolRouter",
    "_GpuVramMonitor",
    "_OOM_ERROR_TOKENS",
    "_PendingVramTracker",
    "_VramReservation",
    "_WorkerHandle",
    "_WorkerSessionHost",
    "_async_recv",
    "_async_send",
    "_configure_worker_gpu",
    "_encode_image_response",
    "_is_retryable_open_http_error",
    "_preload_simulator",
    "_recv_exact",
    "_recv_msg",
    "_run_worker",
    "_send_msg",
    "_wants_binary",
    "create_app",
    "create_router_app",
    "is_oom_or_crash_error",
]
