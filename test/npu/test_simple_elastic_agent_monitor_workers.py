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

"""NPU coverage for LocalElasticAgent._monitor_workers.

SimpleElasticAgent._monitor_workers is abstract; the implementation that the
elastic agent actually runs is LocalElasticAgent._monitor_workers. The cases
below drive that implementation with a mocked process context, so no worker
process, rendezvous store or device operator is started.
"""

from unittest import mock

from torch.distributed.elastic.agent.server.api import (
    WorkerSpec,
    WorkerState,
)
from torch.distributed.elastic.agent.server.local_elastic_agent import LocalElasticAgent
from torch.distributed.elastic.multiprocessing.api import RunProcsResult
from torch_npu.testing.testcase import TestCase, run_tests


def _noop() -> None:
    pass


class TestLocalElasticAgentMonitorWorkers(TestCase):
    def _make_agent(self, local_world_size: int = 2) -> LocalElasticAgent:
        rdzv_handler = mock.Mock()
        rdzv_handler.num_nodes_waiting.return_value = 0
        spec = WorkerSpec(
            role="trainer",
            local_world_size=local_world_size,
            entrypoint=_noop,
            args=(),
            rdzv_handler=rdzv_handler,
            max_restarts=0,
            monitor_interval=0.01,
        )
        agent = LocalElasticAgent(spec, logs_specs=mock.Mock(), exit_barrier_timeout=7)
        agent._pcontext = mock.Mock()
        if hasattr(agent, "_uninterruptible_state_timeout"):
            agent._uninterruptible_state_timeout = 0
        worker_group = agent.get_worker_group()
        self.assertEqual(
            local_world_size,
            len(worker_group.workers),
            "local workers must be assigned before monitoring",
        )
        for local_rank, worker in enumerate(worker_group.workers):
            worker.id = 100 + local_rank
            worker.local_rank = local_rank
            worker.global_rank = 10 + local_rank
        return agent

    def test_monitor_workers_reports_healthy_while_running(self) -> None:
        agent = self._make_agent()
        agent._pcontext.pids.return_value = {0: 100, 1: 101}
        agent._pcontext.wait.return_value = None

        result = agent._monitor_workers(agent.get_worker_group())

        self.assertEqual(WorkerState.HEALTHY, result.state)
        agent._pcontext.wait.assert_called_once_with(0)

    def test_monitor_workers_reports_unknown_on_pid_mismatch(self) -> None:
        agent = self._make_agent()
        agent._pcontext.pids.return_value = {0: 100}

        result = agent._monitor_workers(agent.get_worker_group())

        self.assertEqual(WorkerState.UNKNOWN, result.state)
        agent._pcontext.wait.assert_not_called()

    def test_monitor_workers_maps_failure_to_global_rank(self) -> None:
        agent = self._make_agent()
        agent._pcontext.pids.return_value = {0: 100, 1: 101}
        failure = mock.sentinel.failure
        agent._pcontext.wait.return_value = RunProcsResult(failures={1: failure})

        result = agent._monitor_workers(agent.get_worker_group())

        self.assertEqual(WorkerState.FAILED, result.state)
        self.assertEqual({11: failure}, result.failures)

    def test_monitor_workers_maps_return_value_to_global_rank(self) -> None:
        agent = self._make_agent()
        agent._pcontext.pids.return_value = {0: 100, 1: 101}
        agent._pcontext.wait.return_value = RunProcsResult(
            return_values={0: "rank0", 1: "rank1"}
        )

        result = agent._monitor_workers(agent.get_worker_group())

        self.assertEqual(WorkerState.SUCCEEDED, result.state)
        self.assertEqual({10: "rank0", 11: "rank1"}, result.return_values)


if __name__ == "__main__":
    run_tests()
