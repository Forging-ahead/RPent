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

from unittest.mock import Mock

import numpy as np
import pytest

from robots.behavior.env_client import BehaviorEnvClient
from robots.behavior.env_server import BehaviorEnvFacade
from robots.behavior.toolkit import BehaviorToolkit
from rpent.dashboard.events import NullDashboardEventSink
from rpent.memory import MemoryManager
from rpent.robots.components.pi05_vla_client import Pi05VLAClient


def test_toolkit_dispatches_vla_through_env_rpc_and_records_observation(
    tmp_path, monkeypatch
):
    """Use the registered tool with one action route and the shared step store."""
    monkeypatch.setattr("rpent.utils.logging._output_dir", tmp_path / "run")
    image = np.zeros((1, 2, 2, 3), np.uint8)
    obs = {
        "main_images": image,
        "wrist_images": np.stack([image, image], axis=1),
        "states": np.zeros((1, 61), np.float32),
        "task_descriptions": ["turn on the radio"],
    }
    initial = {
        "episode": {"episode_length": np.array([0]), "success_once": np.array([False])}
    }
    final = {
        "episode": {"episode_length": np.array([1]), "success_once": np.array([True])}
    }
    native = Mock()
    native.reset.return_value = {**obs, "main_depths": np.zeros((1, 2, 2))}, initial
    native.chunk_step.return_value = (
        [None, obs],
        np.array([[0, 1]]),
        np.array([[False, False]]),
        np.array([[False, True]]),
        [{}, final],
    )
    facade = BehaviorEnvFacade([native], env_config=tmp_path)
    rpc = Mock()
    rpc.call.side_effect = lambda method, args=(), kwargs=None, **opts: (
        facade._dispatch(method, args, kwargs or {})
    )
    env = BehaviorEnvClient(rpc, expected_meta={"env_config": str(tmp_path)})
    model_rpc = Mock()
    model_rpc.call.return_value = np.arange(46, dtype=np.float32).reshape(1, 2, 23)
    model = Pi05VLAClient(model_rpc, embodiment="behavior")
    toolkit = BehaviorToolkit(
        env=env,
        model=model,
        output_dir=tmp_path / "run",
        dashboard_events=NullDashboardEventSink(),
        memory=MemoryManager(tmp_path / "memory"),
    )

    assert [declaration.name for declaration in toolkit.list_tools()] == ["vla_act"]
    result = toolkit.execute_tool("vla_act", {})
    assert not result.is_error and result.data["episode_length"] == 1
    assert result.data["truncated"] and not result.data["terminated"]
    assert len(result.images) == 3 and toolkit.solved()
    wire = model_rpc.call.call_args.kwargs["args"][0]
    assert set(wire) == set(obs)
    for key in obs:
        np.testing.assert_array_equal(wire[key], obs[key])
    np.testing.assert_array_equal(
        native.chunk_step.call_args.args[0], model_rpc.call.return_value
    )
    assert toolkit.state.get(-1).command == {"action": "vla_act"}
    assert toolkit.execute_tool("vla_act", {}).is_error
    native.chunk_step.assert_called_once()


def test_unknown_execution_is_never_replayed(tmp_path):
    env = Mock()
    env.reset.return_value = ({}, {})
    env.chunk_step.side_effect = TimeoutError("unknown execution")
    facade = BehaviorEnvFacade([env], env_config=tmp_path)
    facade.reset()
    actions = np.zeros((2, 23))
    with pytest.raises(TimeoutError):
        facade.chunk_step(actions)
    with pytest.raises(RuntimeError):
        facade.chunk_step(actions)
    env.chunk_step.assert_called_once()


def test_shared_rpc_routes_each_round_to_its_own_slot(tmp_path):
    envs = [Mock(task_description="turn on the radio") for _ in range(2)]
    for native in envs:
        native.reset.side_effect = lambda *, instance_ids: ({"id": instance_ids[0]}, {})
        native.chunk_step.return_value = (
            [{}], np.zeros((1, 1)), np.zeros((1, 1)), np.zeros((1, 1)), [{}]
        )
    facade = BehaviorEnvFacade(envs, env_config=tmp_path)
    rpc = Mock()
    rpc.call.side_effect = lambda method, args=(), kwargs=None, **opts: facade._dispatch(
        method, args, kwargs or {}
    )

    for instances in [(301, 302), (303, 304)]:
        clients = [
            BehaviorEnvClient(
                rpc,
                expected_meta={"env_config": str(tmp_path)},
                slot=slot,
                instance_id=instance,
            )
            for slot, instance in enumerate(instances)
        ]
        assert [client.last_obs["id"] for client in clients] == list(instances)
        clients[1].chunk_step(np.ones((1, 23)))

    envs[0].chunk_step.assert_not_called()
    assert envs[1].chunk_step.call_count == 2
    assert [native.reset.call_count for native in envs] == [2, 2]
