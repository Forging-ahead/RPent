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

"""Run independent BEHAVIOR VLA-tool sessions on shared RLinf pipeline stages."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import ExitStack
from functools import partial
from pathlib import Path
from threading import Condition, Event, Thread
from typing import Any

import numpy as np

from components.models.openpi.client import Pi05VLAClient
from rpent.utils.logging import get_logger
from rpent.utils.rpc import RpcClient, make_rpc_client
from rpent.utils.rpc.http_rpc import HttpRpcServer

logger = get_logger("behavior.evaluation")


def _row(batch: Any, index: int) -> Any:
    """Keep the singleton batch dimension expected by the per-session clients."""
    if isinstance(batch, dict):
        return {key: _row(value, index) for key, value in batch.items()}
    return batch[index : index + 1]


class BehaviorEvaluation:
    """Coordinate the existing vla.predict and env.chunk_step RPCs in stage order."""

    def __init__(
        self, env: RpcClient, model: Pi05VLAClient, instance_ids: list[int], stages: int
    ) -> None:
        if stages < 1 or not instance_ids or len(instance_ids) % stages:
            raise ValueError("Each stage must have the same positive number of rows.")
        self.env = env
        self.model = model
        self.instance_ids = instance_ids
        self.width = len(instance_ids) // stages
        self.stages = [
            range(i, i + self.width) for i in range(0, len(instance_ids), self.width)
        ]
        self.initial = []
        self.obs = []
        self.ended = [False] * len(instance_ids)
        self.pending: dict[int, tuple[str, Any, Future]] = {}
        self.changed = Condition()
        self.failure: Exception | None = None
        self.closed = Event()

    def reset(self) -> None:
        for stage, slots in enumerate(self.stages):
            obs, info = self.env.call(
                "env.reset_batch",
                kwargs={
                    "stage": stage,
                    "instance_ids": [self.instance_ids[s] for s in slots],
                },
                timeout_s=600,
            )
            self.obs.append(obs)
            self.initial.extend(
                (_row(obs, i), _row(info, i)) for i in range(self.width)
            )

    def abort(self, exc: Exception) -> None:
        with self.changed:
            self.failure = exc
            for _, _, reply in self.pending.values():
                if not reply.done():
                    reply.set_exception(exc)
            self.changed.notify_all()

    def dispatch(self, slot: int, method: str, args: tuple, kwargs: dict) -> Any:
        if kwargs.get("slot", slot) != slot:
            raise ValueError("Endpoint and environment slot differ.")
        if method == "healthz":
            return {"status": "ok"}
        if method == "shutdown":
            self.closed.set()
            self.abort(RuntimeError("Evaluation closed."))
            return {"ok": True}
        if method == "env.get_scene_state":
            return self.env.call(method, kwargs={"slot": slot}, timeout_s=120)
        if method in ("env.get_env_meta", "env.get_task_language"):
            return self.env.call(method)
        if method == "env.reset":
            if (
                kwargs.get("instance_id") != self.instance_ids[slot]
                or slot in self.pending
            ):
                raise ValueError("This endpoint serves one evaluation episode.")
            return self.initial[slot]
        if method not in ("vla.predict", "env.chunk_step"):
            raise ValueError(f"Unsupported evaluation RPC {method}.")
        if method == "vla.predict" and len(args) > 1 and args[1]:
            raise ValueError(
                "Batched BEHAVIOR evaluation uses the default VLA options."
            )
        if kwargs.get("return_all_frames"):
            raise ValueError("BEHAVIOR evaluation returns the final block observation.")
        with self.changed:
            if self.failure:
                raise self.failure
            if self.ended[slot] or (
                slot in self.pending and not self.pending[slot][2].done()
            ):
                raise RuntimeError(
                    f"Slot {slot} ended or already has a pending request."
                )
            result = Future()
            self.pending[slot] = (method, args[0], result)
            self.changed.notify_all()
        try:
            # Fail the group before the normal per-session 120s RPC deadline.
            return result.result(timeout=110)
        except TimeoutError:
            exc = TimeoutError(f"Timed out waiting for {method} peers for slot {slot}.")
            self.abort(exc)
            raise exc from None

    def _requests(self, slots: range, method: str) -> dict:
        active = [s for s in slots if not self.ended[s]]
        with self.changed:
            arrived = self.changed.wait_for(
                lambda: (
                    self.failure
                    or all(
                        s in self.pending and not self.pending[s][2].done()
                        for s in active
                    )
                ),
                timeout=600,
            )
            if self.failure:
                raise self.failure
            if not arrived:
                raise TimeoutError(f"Missing {method} request for stage slots {slots}.")
            requests = {}
            for s in active:
                requested, value, reply = self.pending[s]
                if requested != method:
                    raise RuntimeError(
                        f"Expected {method} in slot {s}, received {requested}."
                    )
                requests[s] = (value, reply)
            return requests

    def _predict(self, stage: int, slots: range) -> np.ndarray:
        requests = self._requests(slots, "vla.predict")
        # Completed sessions stop requesting tools. Keep their native env rows in
        # the policy batch and simulator clock until the entire evaluation ends.
        rows = [
            requests[s][0] if s in requests else _row(self.obs[stage], i)
            for i, s in enumerate(slots)
        ]
        inputs = {
            k: np.concatenate([row[k] for row in rows])
            for k in ("states", "main_images", "wrist_images")
        }
        inputs["task_descriptions"] = [row["task_descriptions"][0] for row in rows]
        actions = self.model.predict_batch(inputs)
        for s, (_, reply) in requests.items():
            i = s - slots.start
            reply.set_result(actions[i : i + 1])
        return actions

    def run(self) -> None:
        with ThreadPoolExecutor(max_workers=1) as policy:
            try:
                while not all(self.ended):
                    predictions = [
                        policy.submit(self._predict, stage, slots)
                        for stage, slots in enumerate(self.stages)
                    ]
                    for stage, slots in enumerate(self.stages):
                        actions = predictions[stage].result()
                        requests = self._requests(slots, "env.chunk_step")
                        for s, (submitted, _) in requests.items():
                            if not np.array_equal(actions[s - slots.start], submitted):
                                raise ValueError(
                                    "Evaluation requires the predicted VLA block."
                                )
                        obs, rewards, terms, truncs, info = self.env.call(
                            "env.chunk_step_batch",
                            kwargs={"stage": stage, "actions": actions},
                            timeout_s=120,
                        )
                        self.obs[stage] = obs
                        for s, (_, reply) in requests.items():
                            i = s - slots.start
                            term, trunc = bool(terms[i].any()), bool(truncs[i].any())
                            self.ended[s] = term or trunc
                            reply.set_result(
                                (
                                    _row(obs, i),
                                    float(rewards[i].sum()),
                                    term,
                                    trunc,
                                    _row(info, i),
                                )
                            )
            except Exception as exc:
                self.abort(exc)
                raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env-endpoint", required=True)
    parser.add_argument("--vla-endpoint", required=True)
    parser.add_argument("--instance-ids", type=int, nargs="+", required=True)
    parser.add_argument("--stages", type=int, default=2)
    parser.add_argument("--endpoints-file", type=Path, required=True)
    args = parser.parse_args()
    evaluation = BehaviorEvaluation(
        make_rpc_client(args.env_endpoint),
        Pi05VLAClient(make_rpc_client(args.vla_endpoint), embodiment="behavior"),
        args.instance_ids,
        args.stages,
    )
    evaluation.reset()
    endpoints = []
    with ExitStack() as cleanup:
        for slot in range(len(args.instance_ids)):
            server = HttpRpcServer(("127.0.0.1", 0), partial(evaluation.dispatch, slot))
            cleanup.callback(server.server_close)
            Thread(target=server.serve_forever, daemon=True).start()
            cleanup.callback(server.shutdown)
            endpoints.append(f"http://127.0.0.1:{server.server_port}")
        temp = args.endpoints_file.with_suffix(".tmp")
        temp.write_text(json.dumps(endpoints))
        temp.replace(args.endpoints_file)
        logger.info(
            "Ready for instances %s in %s stages", args.instance_ids, args.stages
        )
        evaluation.run()
        logger.info("All %d episodes ended", len(args.instance_ids))
        evaluation.closed.wait()


if __name__ == "__main__":
    main()
