# Copyright (c) 2026 Huawei Technologies Co., Ltd
# All rights reserved.
#
# Licensed under the BSD 3-Clause License (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# https://opensource.org/licenses/BSD-3-Clause
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""NPU coverage for SimpleElasticAgent._exit_barrier.

_exit_barrier is the terminal-state synchronization used by the elastic agent
after the local worker group finishes. It only talks to the rendezvous store,
so the cases below drive the real implementation with a mocked store barrier.
"""

from typing import Any
from unittest import mock

from torch.distributed.elastic.agent.server.api import (
    _TERMINAL_STATE_SYNC_ID,
    RunResult,
    SimpleElasticAgent,
    WorkerGroup,
    WorkerSpec,
    WorkerState,
)
from torch.distributed.elastic.multiprocessing import SignalException
from torch_npu.testing.testcase import TestCase, run_tests


def _noop() -> None:
    pass


class _TestSimpleElasticAgent(SimpleElasticAgent):
    """Minimal concrete agent: _exit_barrier only needs spec, store and group."""

    def _start_workers(self, worker_group: WorkerGroup) -> dict[int, Any]:
        return {worker.local_rank: worker.local_rank for worker in worker_group.workers}

    def _stop_workers(
        self, worker_group: WorkerGroup, *args: Any, **kwargs: Any
    ) -> None:
        pass

    def _monitor_workers(self, worker_group: WorkerGroup) -> RunResult:
        return RunResult(state=WorkerState.HEALTHY)

    def _shutdown(self, *args: Any, **kwargs: Any) -> None:
        pass


class TestSimpleElasticAgentExitBarrier(TestCase):
    def _make_agent(
        self,
        exit_barrier_timeout: float = 7,
        group_world_size: int = 1,
        state: WorkerState = WorkerState.INIT,
    ) -> _TestSimpleElasticAgent:
        rdzv_handler = mock.Mock()
        rdzv_handler.num_nodes_waiting.return_value = 0
        spec = WorkerSpec(
            role="trainer",
            local_world_size=1,
            entrypoint=_noop,
            args=(),
            rdzv_handler=rdzv_handler,
            max_restarts=0,
            monitor_interval=0.01,
        )
        agent = _TestSimpleElasticAgent(spec, exit_barrier_timeout=exit_barrier_timeout)
        worker_group = WorkerGroup(spec)
        worker_group.group_world_size = group_world_size
        worker_group.state = state
        agent._worker_group = worker_group
        return agent

    @mock.patch("torch.distributed.elastic.agent.server.api.store_util.barrier")
    def test_exit_barrier_waits_on_worker_group_world_size(self, barrier_mock) -> None:
        agent = self._make_agent(
            exit_barrier_timeout=7,
            group_world_size=3,
            state=WorkerState.SUCCEEDED,
        )
        agent._store = mock.sentinel.store

        agent._exit_barrier()

        barrier_mock.assert_called_once_with(
            store=mock.sentinel.store,
            world_size=3,
            key_prefix=_TERMINAL_STATE_SYNC_ID,
            barrier_timeout=7,
        )

    @mock.patch("torch.distributed.elastic.agent.server.api.store_util.barrier")
    def test_exit_barrier_reraises_signal_exception(self, barrier_mock) -> None:
        agent = self._make_agent(group_world_size=1)
        agent._store = mock.sentinel.store
        barrier_mock.side_effect = SignalException("terminated", sigval=15)

        with self.assertRaises(SignalException):
            agent._exit_barrier()

    @mock.patch("torch.distributed.elastic.agent.server.api.logger")
    @mock.patch("torch.distributed.elastic.agent.server.api.store_util.barrier")
    def test_exit_barrier_swallows_non_signal_exception(
        self, barrier_mock, _logger_mock
    ) -> None:
        agent = self._make_agent(group_world_size=1)
        agent._store = mock.sentinel.store
        barrier_mock.side_effect = RuntimeError("store unavailable")

        agent._exit_barrier()

    @mock.patch("torch.distributed.elastic.agent.server.api.store_util.barrier")
    def test_exit_barrier_flag_visible_during_wait(self, barrier_mock) -> None:
        agent = self._make_agent(group_world_size=1)
        agent._store = mock.sentinel.store
        if not hasattr(agent, "_in_exit_barrier"):
            self.skipTest("_in_exit_barrier is not tracked on this branch")
        observed = []
        barrier_mock.side_effect = lambda **kwargs: observed.append(
            agent._in_exit_barrier
        )

        agent._exit_barrier()

        self.assertEqual([True], observed)
        self.assertFalse(agent._in_exit_barrier)

    @mock.patch("torch.distributed.elastic.agent.server.api.logger")
    @mock.patch("torch.distributed.elastic.agent.server.api.store_util.barrier")
    def test_exit_barrier_flag_cleared_after_failure(
        self, barrier_mock, _logger_mock
    ) -> None:
        agent = self._make_agent(group_world_size=1)
        agent._store = mock.sentinel.store
        if not hasattr(agent, "_in_exit_barrier"):
            self.skipTest("_in_exit_barrier is not tracked on this branch")
        barrier_mock.side_effect = RuntimeError("store unavailable")

        agent._exit_barrier()

        self.assertFalse(agent._in_exit_barrier)


if __name__ == "__main__":
    run_tests()
