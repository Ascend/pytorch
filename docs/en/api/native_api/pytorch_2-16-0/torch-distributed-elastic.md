# torch.distributed.elastic

> [!NOTE]
>
> - If an API has "Constraints & Notes", it means that the support level of the API on the Ascend NPU differs from the native version. Refer to the specific notes to ensure compatibility with the Ascend NPU platform.
> - Some APIs exist in the [PyTorch Community Documentation](https://docs.pytorch.org/docs/2.16/) but are not included in this support list. These APIs have not been verified yet. Use them with caution. We will continue the verification work and update the document upon completion.
> - Product support scope: This document only provides verified product information. Unverified products are temporarily excluded.
> - The modules listed in this directory are consistent with the native documentation. For module-related notes, refer to the native documentation [LINK](https://docs.pytorch.org/docs/2.16/distributed/elastic.html).

<div style="border:1px solid #d1d5da;margin:10px 0;padding:16px 20px;background-color:#f3f4f5;border-radius:.25rem">
<div style="margin: 8px 0"><font size="5"><b>Contents</b></font></div>

<!-- npu="910b,A3" id442 -->
- [torchrun (Elastic Launch)](#torchrun-elastic-launch)
<!-- end id442 -->
- [Elastic Agent](#elastic-agent)
- [Multiprocessing](#multiprocessing)
- [Error Propagation](#error-propagation)
- [Rendezvous](#rendezvous)
- [Expiration Timers](#expiration-timers)
- [Metrics](#metrics)
- [Events](#events)
<!-- npu="910b,A3" id431 -->
- [Control Plane](#control-plane)
<!-- end id431 -->

</div>

<div style="display:none;">

## &#8203;torch.distributed.elastic

</div>

<!-- npu="910b,A3" id443 -->
## torchrun (Elastic Launch)

### torch.distributed.run.main

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.run.main](https://docs.pytorch.org/docs/2.16/generated/torch.distributed.run.main.html)

**Support Status**:

<!-- npu="910b" id439 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id439 -->
<!-- npu="A3" id440 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id440 -->
<!-- npu="950" id441 -->
- <term>Ascend 950DT products</term>: Not Supported
<!-- end id441 -->

</div>

<!-- end id443 -->
## Elastic Agent

### <code><i>class</i></code> torch.distributed.elastic.agent.server.ElasticAgent

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.elastic.agent.server.ElasticAgent](https://docs.pytorch.org/docs/2.16/distributed/elastic/agent.html#torch.distributed.elastic.agent.server.ElasticAgent)

**Support Status**:

<!-- npu="910b" id1 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id2 -->
<!-- npu="950" id3 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id3 -->

<a class="method_anchor" id="torch_distributed_elastic_agent_server_ElasticAgent_get_worker_group"></a>

> <font size="3">get_worker_group()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.elastic.agent.server.ElasticAgent.get_worker_group](https://docs.pytorch.org/docs/2.16/distributed/elastic/agent.html#torch.distributed.elastic.agent.server.ElasticAgent.get_worker_group)

**Support Status**:

<!-- npu="910b" id4 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id4 -->
<!-- npu="A3" id5 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id5 -->
<!-- npu="950" id6 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id6 -->

</div>

<a class="method_anchor" id="torch_distributed_elastic_agent_server_ElasticAgent_run"></a>

> <font size="3">run()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.elastic.agent.server.ElasticAgent.run](https://docs.pytorch.org/docs/2.16/distributed/elastic/agent.html#torch.distributed.elastic.agent.server.ElasticAgent.run)

**Support Status**:

<!-- npu="910b" id7 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id7 -->
<!-- npu="A3" id8 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id8 -->
<!-- npu="950" id9 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id9 -->

</div>

</div>

### <code><i>class</i></code> torch.distributed.elastic.agent.server.WorkerSpec

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.elastic.agent.server.WorkerSpec](https://docs.pytorch.org/docs/2.16/distributed/elastic/agent.html#torch.distributed.elastic.agent.server.WorkerSpec)

**Support Status**:

<!-- npu="910b" id10 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id10 -->
<!-- npu="A3" id11 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id11 -->
<!-- npu="950" id12 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id12 -->

<a class="method_anchor" id="torch_distributed_elastic_agent_server_WorkerSpec_get_entrypoint_name"></a>

> <font size="3">get_entrypoint_name()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.elastic.agent.server.WorkerSpec.get_entrypoint_name](https://docs.pytorch.org/docs/2.16/distributed/elastic/agent.html#torch.distributed.elastic.agent.server.WorkerSpec.get_entrypoint_name)

**Support Status**:

<!-- npu="910b" id13 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id13 -->
<!-- npu="A3" id14 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id14 -->
<!-- npu="950" id15 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id15 -->

</div>

</div>

### <code><i>class</i></code> torch.distributed.elastic.agent.server.WorkerState

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.elastic.agent.server.WorkerState](https://docs.pytorch.org/docs/2.16/distributed/elastic/agent.html#torch.distributed.elastic.agent.server.WorkerState)

**Support Status**:

<!-- npu="910b" id16 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id16 -->
<!-- npu="A3" id17 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id17 -->
<!-- npu="950" id18 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id18 -->

<a class="method_anchor" id="torch_distributed_elastic_agent_server_WorkerState_is_running"></a>

> <font size="3">is_running()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.elastic.agent.server.WorkerState.is_running](https://docs.pytorch.org/docs/2.16/distributed/elastic/agent.html#torch.distributed.elastic.agent.server.WorkerState.is_running)

**Support Status**:

<!-- npu="910b" id19 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id19 -->
<!-- npu="A3" id20 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id20 -->
<!-- npu="950" id21 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id21 -->

</div>

</div>

### <code><i>class</i></code> torch.distributed.elastic.agent.server.Worker

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.elastic.agent.server.Worker](https://docs.pytorch.org/docs/2.16/distributed/elastic/agent.html#torch.distributed.elastic.agent.server.Worker)

**Support Status**:

<!-- npu="910b" id22 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id22 -->
<!-- npu="A3" id23 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id23 -->
<!-- npu="950" id24 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id24 -->

</div>

### <code><i>class</i></code> torch.distributed.elastic.agent.server.WorkerGroup

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.elastic.agent.server.WorkerGroup](https://docs.pytorch.org/docs/2.16/distributed/elastic/agent.html#torch.distributed.elastic.agent.server.WorkerGroup)

**Support Status**:

<!-- npu="910b" id25 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id25 -->
<!-- npu="A3" id26 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id26 -->
<!-- npu="950" id27 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id27 -->

</div>

### <code><i>class</i></code> torch.distributed.elastic.agent.server.local_elastic_agent.LocalElasticAgent

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.elastic.agent.server.local_elastic_agent.LocalElasticAgent](https://docs.pytorch.org/docs/2.16/distributed/elastic/agent.html#torch.distributed.elastic.agent.server.local_elastic_agent.LocalElasticAgent)

**Support Status**:

<!-- npu="910b" id28 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id28 -->
<!-- npu="A3" id29 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id29 -->
<!-- npu="950" id30 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id30 -->

</div>

### <code><i>class</i></code> torch.distributed.elastic.agent.server.SimpleElasticAgent

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.elastic.agent.server.SimpleElasticAgent](https://docs.pytorch.org/docs/2.16/distributed/elastic/agent.html#torch.distributed.elastic.agent.server.SimpleElasticAgent)

**Support Status**:

<!-- npu="910b" id31 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id31 -->
<!-- npu="A3" id32 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id32 -->
<!-- npu="950" id33 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id33 -->

<a class="method_anchor" id="torch_distributed_elastic_agent_server_SimpleElasticAgent__assign_worker_ranks"></a>

> <font size="3">_assign_worker_ranks()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.elastic.agent.server.SimpleElasticAgent._assign_worker_ranks](https://docs.pytorch.org/docs/2.16/distributed/elastic/agent.html#torch.distributed.elastic.agent.server.SimpleElasticAgent._assign_worker_ranks)

**Support Status**:

<!-- npu="910b" id34 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id34 -->
<!-- npu="A3" id35 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id35 -->
<!-- npu="950" id36 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id36 -->

</div>

<a class="method_anchor" id="torch_distributed_elastic_agent_server_SimpleElasticAgent__exit_barrier"></a>

> <font size="3">_exit_barrier()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.elastic.agent.server.SimpleElasticAgent._exit_barrier](https://docs.pytorch.org/docs/2.16/distributed/elastic/agent.html#torch.distributed.elastic.agent.server.SimpleElasticAgent._exit_barrier)

**Support Status**:

<!-- npu="910b" id37 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id37 -->
<!-- npu="A3" id38 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id38 -->
<!-- npu="950" id39 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id39 -->

</div>

<a class="method_anchor" id="torch_distributed_elastic_agent_server_SimpleElasticAgent__initialize_workers"></a>

> <font size="3">_initialize_workers()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.elastic.agent.server.SimpleElasticAgent._initialize_workers](https://docs.pytorch.org/docs/2.16/distributed/elastic/agent.html#torch.distributed.elastic.agent.server.SimpleElasticAgent._initialize_workers)

**Support Status**:

<!-- npu="910b" id40 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id40 -->
<!-- npu="A3" id41 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id41 -->
<!-- npu="950" id42 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id42 -->

</div>

<a class="method_anchor" id="torch_distributed_elastic_agent_server_SimpleElasticAgent__monitor_workers"></a>

> <font size="3">_monitor_workers()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.elastic.agent.server.SimpleElasticAgent._monitor_workers](https://docs.pytorch.org/docs/2.16/distributed/elastic/agent.html#torch.distributed.elastic.agent.server.SimpleElasticAgent._monitor_workers)

**Support Status**:

<!-- npu="910b" id43 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id43 -->
<!-- npu="A3" id44 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id44 -->
<!-- npu="950" id45 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id45 -->

</div>

<a class="method_anchor" id="torch_distributed_elastic_agent_server_SimpleElasticAgent__rendezvous"></a>

> <font size="3">_rendezvous()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.elastic.agent.server.SimpleElasticAgent._rendezvous](https://docs.pytorch.org/docs/2.16/distributed/elastic/agent.html#torch.distributed.elastic.agent.server.SimpleElasticAgent._rendezvous)

**Support Status**:

<!-- npu="910b" id46 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id46 -->
<!-- npu="A3" id47 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id47 -->
<!-- npu="950" id48 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id48 -->

</div>

<a class="method_anchor" id="torch_distributed_elastic_agent_server_SimpleElasticAgent__restart_workers"></a>

> <font size="3">_restart_workers()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.elastic.agent.server.SimpleElasticAgent._restart_workers](https://docs.pytorch.org/docs/2.16/distributed/elastic/agent.html#torch.distributed.elastic.agent.server.SimpleElasticAgent._restart_workers)

**Support Status**:

<!-- npu="910b" id49 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id49 -->
<!-- npu="A3" id50 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id50 -->
<!-- npu="950" id51 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id51 -->

</div>

<a class="method_anchor" id="torch_distributed_elastic_agent_server_SimpleElasticAgent__shutdown"></a>

> <font size="3">_shutdown()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.elastic.agent.server.SimpleElasticAgent._shutdown](https://docs.pytorch.org/docs/2.16/distributed/elastic/agent.html#torch.distributed.elastic.agent.server.SimpleElasticAgent._shutdown)

**Support Status**:

<!-- npu="910b" id52 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id52 -->
<!-- npu="A3" id53 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id53 -->
<!-- npu="950" id54 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id54 -->

</div>

<a class="method_anchor" id="torch_distributed_elastic_agent_server_SimpleElasticAgent__start_workers"></a>

> <font size="3">_start_workers()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.elastic.agent.server.SimpleElasticAgent._start_workers](https://docs.pytorch.org/docs/2.16/distributed/elastic/agent.html#torch.distributed.elastic.agent.server.SimpleElasticAgent._start_workers)

**Support Status**:

<!-- npu="910b" id55 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id55 -->
<!-- npu="A3" id56 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id56 -->
<!-- npu="950" id57 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id57 -->

</div>

<a class="method_anchor" id="torch_distributed_elastic_agent_server_SimpleElasticAgent__stop_workers"></a>

> <font size="3">_stop_workers()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.elastic.agent.server.SimpleElasticAgent._stop_workers](https://docs.pytorch.org/docs/2.16/distributed/elastic/agent.html#torch.distributed.elastic.agent.server.SimpleElasticAgent._stop_workers)

**Support Status**:

<!-- npu="910b" id58 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id58 -->
<!-- npu="A3" id59 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id59 -->
<!-- npu="950" id60 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id60 -->

</div>

</div>

### <code><i>class</i></code> torch.distributed.elastic.agent.server.api.RunResult

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.elastic.agent.server.api.RunResult](https://docs.pytorch.org/docs/2.16/distributed/elastic/agent.html#torch.distributed.elastic.agent.server.api.RunResult)

**Support Status**:

<!-- npu="910b" id61 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id61 -->
<!-- npu="A3" id62 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id62 -->
<!-- npu="950" id63 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id63 -->

</div>

<!-- npu="910b,A3" id363 -->
### torch.distributed.elastic.agent.server.health_check_server.create_healthcheck_server

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.elastic.agent.server.health_check_server.create_healthcheck_server](https://docs.pytorch.org/docs/2.16/distributed/elastic/agent.html#torch.distributed.elastic.agent.server.health_check_server.create_healthcheck_server)

**Support Status**:
<!-- end id363 -->

<!-- npu="910b" id64 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id64 -->
<!-- npu="A3" id65 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id65 -->

<!-- npu="910b,A3" id364 -->
</div>
<!-- end id364 -->

<!-- npu="910b,A3" id433 -->
<!-- npu="910b,A3" id365 -->
### <code><i>class</i></code> torch.distributed.elastic.agent.server.health_check_server.HealthCheckServer
<!-- end id365 -->

<div style="margin-left: 2em">

<!-- npu="910b,A3" id366 -->
**Native Documentation**: [torch.distributed.elastic.agent.server.health_check_server.HealthCheckServer](https://docs.pytorch.org/docs/2.16/distributed/elastic/agent.html#torch.distributed.elastic.agent.server.health_check_server.HealthCheckServer)

**Support Status**:
<!-- end id366 -->

<!-- npu="910b" id67 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id67 -->
<!-- npu="A3" id68 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id68 -->

<!-- npu="910b,A3" id367 -->
<a class="method_anchor" id="torch_distributed_elastic_agent_server_health_check_server_HealthCheckServer_start"></a>

> <font size="3">start()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.elastic.agent.server.health_check_server.HealthCheckServer.start](https://docs.pytorch.org/docs/2.16/distributed/elastic/agent.html#torch.distributed.elastic.agent.server.health_check_server.HealthCheckServer.start)

**Support Status**:
<!-- end id367 -->

<!-- npu="910b" id70 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id70 -->
<!-- npu="A3" id71 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id71 -->

<!-- npu="910b,A3" id368 -->
</div>
<!-- end id368 -->

<!-- npu="910b,A3" id369 -->
<a class="method_anchor" id="torch_distributed_elastic_agent_server_health_check_server_HealthCheckServer_stop"></a>

> <font size="3">stop()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.elastic.agent.server.health_check_server.HealthCheckServer.stop](https://docs.pytorch.org/docs/2.16/distributed/elastic/agent.html#torch.distributed.elastic.agent.server.health_check_server.HealthCheckServer.stop)

**Support Status**:
<!-- end id369 -->

<!-- npu="910b" id73 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id73 -->
<!-- npu="A3" id74 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id74 -->

<!-- npu="910b,A3" id370 -->
</div>
<!-- end id370 -->

</div>
<!-- end id433 -->

## Multiprocessing

### torch.distributed.elastic.multiprocessing.start_processes

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.elastic.multiprocessing.start_processes](https://docs.pytorch.org/docs/2.16/distributed/elastic/multiprocessing.html#torch.distributed.elastic.multiprocessing.start_processes)

**Support Status**:

<!-- npu="910b" id76 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id76 -->
<!-- npu="A3" id77 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id77 -->
<!-- npu="950" id78 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id78 -->

</div>

### <code><i>class</i></code> torch.distributed.elastic.multiprocessing.api.PContext

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.elastic.multiprocessing.api.PContext](https://docs.pytorch.org/docs/2.16/distributed/elastic/multiprocessing.html#torch.distributed.elastic.multiprocessing.api.PContext)

**Support Status**:

<!-- npu="910b" id79 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id79 -->
<!-- npu="A3" id80 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id80 -->
<!-- npu="950" id81 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id81 -->

</div>

### <code><i>class</i></code> torch.distributed.elastic.multiprocessing.api.MultiprocessContext

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.elastic.multiprocessing.api.MultiprocessContext](https://docs.pytorch.org/docs/2.16/distributed/elastic/multiprocessing.html#torch.distributed.elastic.multiprocessing.api.MultiprocessContext)

**Support Status**:

<!-- npu="910b" id82 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id82 -->
<!-- npu="A3" id83 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id83 -->
<!-- npu="950" id84 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id84 -->

</div>

### <code><i>class</i></code> torch.distributed.elastic.multiprocessing.api.SubprocessContext

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.elastic.multiprocessing.api.SubprocessContext](https://docs.pytorch.org/docs/2.16/distributed/elastic/multiprocessing.html#torch.distributed.elastic.multiprocessing.api.SubprocessContext)

**Support Status**:

<!-- npu="910b" id85 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id85 -->
<!-- npu="A3" id86 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id86 -->
<!-- npu="950" id87 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id87 -->

</div>

### <code><i>class</i></code> torch.distributed.elastic.multiprocessing.api.RunProcsResult

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.elastic.multiprocessing.api.RunProcsResult](https://docs.pytorch.org/docs/2.16/distributed/elastic/multiprocessing.html#torch.distributed.elastic.multiprocessing.api.RunProcsResult)

**Support Status**:

<!-- npu="910b" id88 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id88 -->
<!-- npu="A3" id89 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id89 -->
<!-- npu="950" id90 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id90 -->

</div>

<!-- npu="910b,A3" id434 -->
<!-- npu="910b,A3" id371 -->
### <code><i>class</i></code> torch.distributed.elastic.multiprocessing.api.DefaultLogsSpecs
<!-- end id371 -->

<div style="margin-left: 2em">

<!-- npu="910b,A3" id372 -->
**Native Documentation**: [torch.distributed.elastic.multiprocessing.api.DefaultLogsSpecs](https://docs.pytorch.org/docs/2.16/distributed/elastic/multiprocessing.html#torch.distributed.elastic.multiprocessing.api.DefaultLogsSpecs)

**Support Status**:
<!-- end id372 -->

<!-- npu="910b" id91 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id91 -->
<!-- npu="A3" id92 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id92 -->

<!-- npu="910b,A3" id373 -->
<a class="method_anchor" id="torch_distributed_elastic_multiprocessing_api_DefaultLogsSpecs_reify"></a>

> <font size="3">reify()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.elastic.multiprocessing.api.DefaultLogsSpecs.reify](https://docs.pytorch.org/docs/2.16/distributed/elastic/multiprocessing.html#torch.distributed.elastic.multiprocessing.api.DefaultLogsSpecs.reify)

**Support Status**:
<!-- end id373 -->

<!-- npu="910b" id94 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id94 -->
<!-- npu="A3" id95 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id95 -->

<!-- npu="910b,A3" id374 -->
</div>
<!-- end id374 -->

</div>
<!-- end id434 -->

<!-- npu="910b,A3" id375 -->
### <code><i>class</i></code> torch.distributed.elastic.multiprocessing.api.LogsDest

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.elastic.multiprocessing.api.LogsDest](https://docs.pytorch.org/docs/2.16/distributed/elastic/multiprocessing.html#torch.distributed.elastic.multiprocessing.api.LogsDest)

**Support Status**:
<!-- end id375 -->

<!-- npu="910b" id97 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id97 -->
<!-- npu="A3" id98 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id98 -->

<!-- npu="910b,A3" id376 -->
</div>
<!-- end id376 -->

<!-- npu="910b,A3" id435 -->
<!-- npu="910b,A3" id377 -->
### <code><i>class</i></code> torch.distributed.elastic.multiprocessing.api.LogsSpecs
<!-- end id377 -->

<div style="margin-left: 2em">

<!-- npu="910b,A3" id378 -->
**Native Documentation**: [torch.distributed.elastic.multiprocessing.api.LogsSpecs](https://docs.pytorch.org/docs/2.16/distributed/elastic/multiprocessing.html#torch.distributed.elastic.multiprocessing.api.LogsSpecs)

**Support Status**:
<!-- end id378 -->

<!-- npu="910b" id100 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id100 -->
<!-- npu="A3" id101 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id101 -->

<!-- npu="910b,A3" id379 -->
<a class="method_anchor" id="torch_distributed_elastic_multiprocessing_api_LogsSpecs_reify"></a>

> <font size="3">reify()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.elastic.multiprocessing.api.LogsSpecs.reify](https://docs.pytorch.org/docs/2.16/distributed/elastic/multiprocessing.html#torch.distributed.elastic.multiprocessing.api.LogsSpecs.reify)

**Support Status**:
<!-- end id379 -->

<!-- npu="910b" id103 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id103 -->
<!-- npu="A3" id104 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id104 -->

<!-- npu="910b,A3" id380 -->
</div>
<!-- end id380 -->

</div>
<!-- end id435 -->

### <code><i>class</i></code> torch.distributed.elastic.multiprocessing.api.Std

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.elastic.multiprocessing.api.Std](https://docs.pytorch.org/docs/2.16/distributed/elastic/multiprocessing.html#torch.distributed.elastic.multiprocessing.api.Std)

**Support Status**:

<!-- npu="910b" id444 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id444 -->
<!-- npu="A3" id445 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id445 -->
<!-- npu="950" id446 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id446 -->

</div>

### <code><i>class</i></code> torch.distributed.elastic.multiprocessing.api.SignalException

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.elastic.multiprocessing.api.SignalException](https://docs.pytorch.org/docs/2.16/distributed/elastic/multiprocessing.html#torch.distributed.elastic.multiprocessing.api.SignalException)

**Support Status**:

<!-- npu="910b" id447 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id447 -->
<!-- npu="A3" id448 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id448 -->
<!-- npu="950" id449 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id449 -->

</div>

## Error Propagation

### torch.distributed.elastic.multiprocessing.errors.record

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.elastic.multiprocessing.errors.record](https://docs.pytorch.org/docs/2.16/distributed/elastic/errors.html#torch.distributed.elastic.multiprocessing.errors.record)

**Support Status**:

<!-- npu="910b" id106 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id106 -->
<!-- npu="A3" id107 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id107 -->
<!-- npu="950" id108 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id108 -->

</div>

### <code><i>class</i></code> torch.distributed.elastic.multiprocessing.errors.ChildFailedError

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.elastic.multiprocessing.errors.ChildFailedError](https://docs.pytorch.org/docs/2.16/distributed/elastic/errors.html#torch.distributed.elastic.multiprocessing.errors.ChildFailedError)

**Support Status**:

<!-- npu="910b" id109 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id109 -->
<!-- npu="A3" id110 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id110 -->
<!-- npu="950" id111 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id111 -->

</div>

### <code><i>class</i></code> torch.distributed.elastic.multiprocessing.errors.ErrorHandler

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.elastic.multiprocessing.errors.ErrorHandler](https://docs.pytorch.org/docs/2.16/distributed/elastic/errors.html#torch.distributed.elastic.multiprocessing.errors.ErrorHandler)

**Support Status**:

<!-- npu="910b" id112 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id112 -->
<!-- npu="A3" id113 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id113 -->
<!-- npu="950" id114 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id114 -->

</div>

### <code><i>class</i></code> torch.distributed.elastic.multiprocessing.errors.ProcessFailure

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.elastic.multiprocessing.errors.ProcessFailure](https://docs.pytorch.org/docs/2.16/distributed/elastic/errors.html#torch.distributed.elastic.multiprocessing.errors.ProcessFailure)

**Support Status**:

<!-- npu="910b" id115 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id115 -->
<!-- npu="A3" id116 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id116 -->
<!-- npu="950" id117 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id117 -->

</div>

## Rendezvous

### <code><i>class</i></code> torch.distributed.elastic.rendezvous.RendezvousParameters

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.elastic.rendezvous.RendezvousParameters](https://docs.pytorch.org/docs/2.16/distributed/elastic/rendezvous.html#torch.distributed.elastic.rendezvous.RendezvousParameters)

**Support Status**:

<!-- npu="910b" id118 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id118 -->
<!-- npu="A3" id119 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id119 -->
<!-- npu="950" id120 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id120 -->

<a class="method_anchor" id="torch_distributed_elastic_rendezvous_RendezvousParameters_get"></a>

> <font size="3">get()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.elastic.rendezvous.RendezvousParameters.get](https://docs.pytorch.org/docs/2.16/distributed/elastic/rendezvous.html#torch.distributed.elastic.rendezvous.RendezvousParameters.get)

**Support Status**:

<!-- npu="910b" id121 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id121 -->
<!-- npu="A3" id122 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id122 -->
<!-- npu="950" id123 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id123 -->

</div>

<a class="method_anchor" id="torch_distributed_elastic_rendezvous_RendezvousParameters_get_as_bool"></a>

> <font size="3">get_as_bool()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.elastic.rendezvous.RendezvousParameters.get_as_bool](https://docs.pytorch.org/docs/2.16/distributed/elastic/rendezvous.html#torch.distributed.elastic.rendezvous.RendezvousParameters.get_as_bool)

**Support Status**:

<!-- npu="910b" id124 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id124 -->
<!-- npu="A3" id125 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id125 -->
<!-- npu="950" id126 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id126 -->

</div>

<a class="method_anchor" id="torch_distributed_elastic_rendezvous_RendezvousParameters_get_as_int"></a>

> <font size="3">get_as_int()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.elastic.rendezvous.RendezvousParameters.get_as_int](https://docs.pytorch.org/docs/2.16/distributed/elastic/rendezvous.html#torch.distributed.elastic.rendezvous.RendezvousParameters.get_as_int)

**Support Status**:

<!-- npu="910b" id127 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id127 -->
<!-- npu="A3" id128 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id128 -->
<!-- npu="950" id129 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id129 -->

</div>

</div>

### <code><i>class</i></code> torch.distributed.elastic.rendezvous.RendezvousHandlerRegistry

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.elastic.rendezvous.RendezvousHandlerRegistry](https://docs.pytorch.org/docs/2.16/distributed/elastic/rendezvous.html#torch.distributed.elastic.rendezvous.RendezvousHandlerRegistry)

**Support Status**:

<!-- npu="910b" id130 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id130 -->
<!-- npu="A3" id131 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id131 -->
<!-- npu="950" id132 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id132 -->

</div>

### torch.distributed.elastic.rendezvous.registry.get_rendezvous_handler

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.elastic.rendezvous.registry.get_rendezvous_handler](https://docs.pytorch.org/docs/2.16/distributed/elastic/rendezvous.html#torch.distributed.elastic.rendezvous.registry.get_rendezvous_handler)

**Support Status**:

<!-- npu="910b" id133 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id133 -->
<!-- npu="A3" id134 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id134 -->
<!-- npu="950" id135 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id135 -->

</div>

<!-- npu="910b,A3" id381 -->
### <code><i>class</i></code> torch.distributed.elastic.rendezvous.api.RendezvousError

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.elastic.rendezvous.api.RendezvousError](https://docs.pytorch.org/docs/2.16/distributed/elastic/rendezvous.html#torch.distributed.elastic.rendezvous.api.RendezvousError)

**Support Status**:
<!-- end id381 -->

<!-- npu="910b" id136 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id136 -->
<!-- npu="A3" id137 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id137 -->

<!-- npu="910b,A3" id382 -->
</div>
<!-- end id382 -->

<!-- npu="910b,A3" id383 -->
### <code><i>class</i></code> torch.distributed.elastic.rendezvous.api.RendezvousGracefulExitError

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.elastic.rendezvous.api.RendezvousGracefulExitError](https://docs.pytorch.org/docs/2.16/distributed/elastic/rendezvous.html#torch.distributed.elastic.rendezvous.api.RendezvousGracefulExitError)

**Support Status**:
<!-- end id383 -->

<!-- npu="910b" id139 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id139 -->
<!-- npu="A3" id140 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id140 -->

<!-- npu="910b,A3" id384 -->
</div>
<!-- end id384 -->

### torch.distributed.elastic.rendezvous.dynamic_rendezvous.create_handler

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.elastic.rendezvous.dynamic_rendezvous.create_handler](https://docs.pytorch.org/docs/2.16/distributed/elastic/rendezvous.html#torch.distributed.elastic.rendezvous.dynamic_rendezvous.create_handler)

**Support Status**:

<!-- npu="910b" id142 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id142 -->
<!-- npu="A3" id143 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id143 -->
<!-- npu="950" id144 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id144 -->

</div>

### torch.distributed.elastic.rendezvous.c10d_rendezvous_backend.create_backend

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.elastic.rendezvous.c10d_rendezvous_backend.create_backend](https://docs.pytorch.org/docs/2.16/distributed/elastic/rendezvous.html#torch.distributed.elastic.rendezvous.c10d_rendezvous_backend.create_backend)

**Support Status**:

<!-- npu="910b" id145 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id145 -->
<!-- npu="A3" id146 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id146 -->
<!-- npu="950" id147 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id147 -->

</div>

<!-- npu="910b,A3" id385 -->
### torch.distributed.elastic.rendezvous.etcd_rendezvous_backend.create_backend

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.elastic.rendezvous.etcd_rendezvous_backend.create_backend](https://docs.pytorch.org/docs/2.16/distributed/elastic/rendezvous.html#torch.distributed.elastic.rendezvous.etcd_rendezvous_backend.create_backend)

**Support Status**:
<!-- end id385 -->

<!-- npu="910b" id148 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id148 -->
<!-- npu="A3" id149 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id149 -->

<!-- npu="910b,A3" id386 -->
</div>
<!-- end id386 -->

<!-- npu="910b,A3" id387 -->
### <code><i>class</i></code> torch.distributed.elastic.rendezvous.etcd_rendezvous.EtcdRendezvousHandler

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.elastic.rendezvous.etcd_rendezvous.EtcdRendezvousHandler](https://docs.pytorch.org/docs/2.16/distributed/elastic/rendezvous.html#torch.distributed.elastic.rendezvous.etcd_rendezvous.EtcdRendezvousHandler)

**Support Status**:
<!-- end id387 -->

<!-- npu="910b" id151 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id151 -->
<!-- npu="A3" id152 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id152 -->

<!-- npu="910b,A3" id388 -->
</div>
<!-- end id388 -->

<!-- npu="910b,A3" id436 -->
<!-- npu="910b,A3" id389 -->
### <code><i>class</i></code> torch.distributed.elastic.rendezvous.etcd_store.EtcdStore
<!-- end id389 -->

<div style="margin-left: 2em">

<!-- npu="910b,A3" id390 -->
**Native Documentation**: [torch.distributed.elastic.rendezvous.etcd_store.EtcdStore](https://docs.pytorch.org/docs/2.16/distributed/elastic/rendezvous.html#torch.distributed.elastic.rendezvous.etcd_store.EtcdStore)

**Support Status**:
<!-- end id390 -->

<!-- npu="910b" id154 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id154 -->
<!-- npu="A3" id155 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id155 -->

<!-- npu="910b,A3" id391 -->
<a class="method_anchor" id="torch_distributed_elastic_rendezvous_etcd_store_EtcdStore_add"></a>

> <font size="3">add()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.elastic.rendezvous.etcd_store.EtcdStore.add](https://docs.pytorch.org/docs/2.16/distributed/elastic/rendezvous.html#torch.distributed.elastic.rendezvous.etcd_store.EtcdStore.add)

**Support Status**:
<!-- end id391 -->

<!-- npu="910b" id157 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id157 -->
<!-- npu="A3" id158 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id158 -->

<!-- npu="910b,A3" id392 -->
</div>
<!-- end id392 -->

<!-- npu="910b,A3" id393 -->
<a class="method_anchor" id="torch_distributed_elastic_rendezvous_etcd_store_EtcdStore_check"></a>

> <font size="3">check()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.elastic.rendezvous.etcd_store.EtcdStore.check](https://docs.pytorch.org/docs/2.16/distributed/elastic/rendezvous.html#torch.distributed.elastic.rendezvous.etcd_store.EtcdStore.check)

**Support Status**:
<!-- end id393 -->

<!-- npu="910b" id160 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id160 -->
<!-- npu="A3" id161 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id161 -->

<!-- npu="910b,A3" id394 -->
</div>
<!-- end id394 -->

<!-- npu="910b,A3" id395 -->
<a class="method_anchor" id="torch_distributed_elastic_rendezvous_etcd_store_EtcdStore_get"></a>

> <font size="3">get()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.elastic.rendezvous.etcd_store.EtcdStore.get](https://docs.pytorch.org/docs/2.16/distributed/elastic/rendezvous.html#torch.distributed.elastic.rendezvous.etcd_store.EtcdStore.get)

**Support Status**:
<!-- end id395 -->

<!-- npu="910b" id163 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id163 -->
<!-- npu="A3" id164 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id164 -->

<!-- npu="910b,A3" id396 -->
</div>
<!-- end id396 -->

<!-- npu="910b,A3" id397 -->
<a class="method_anchor" id="torch_distributed_elastic_rendezvous_etcd_store_EtcdStore_set"></a>

> <font size="3">set()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.elastic.rendezvous.etcd_store.EtcdStore.set](https://docs.pytorch.org/docs/2.16/distributed/elastic/rendezvous.html#torch.distributed.elastic.rendezvous.etcd_store.EtcdStore.set)

**Support Status**:
<!-- end id397 -->

<!-- npu="910b" id166 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id166 -->
<!-- npu="A3" id167 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id167 -->

<!-- npu="910b,A3" id398 -->
</div>
<!-- end id398 -->

<!-- npu="910b,A3" id399 -->
<a class="method_anchor" id="torch_distributed_elastic_rendezvous_etcd_store_EtcdStore_wait"></a>

> <font size="3">wait()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.elastic.rendezvous.etcd_store.EtcdStore.wait](https://docs.pytorch.org/docs/2.16/distributed/elastic/rendezvous.html#torch.distributed.elastic.rendezvous.etcd_store.EtcdStore.wait)

**Support Status**:
<!-- end id399 -->

<!-- npu="910b" id169 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id169 -->
<!-- npu="A3" id170 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id170 -->

<!-- npu="910b,A3" id400 -->
</div>
<!-- end id400 -->

</div>
<!-- end id436 -->

### <code><i>class</i></code> torch.distributed.elastic.rendezvous.RendezvousHandler

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.elastic.rendezvous.RendezvousHandler](https://docs.pytorch.org/docs/2.16/distributed/elastic/rendezvous.html#torch.distributed.elastic.rendezvous.RendezvousHandler)

**Support Status**:

<!-- npu="910b" id175 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id175 -->
<!-- npu="A3" id176 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id176 -->
<!-- npu="950" id177 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id177 -->

<a class="method_anchor" id="torch_distributed_elastic_rendezvous_RendezvousHandler_get_backend"></a>

> <font size="3">get_backend()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.elastic.rendezvous.RendezvousHandler.get_backend](https://docs.pytorch.org/docs/2.16/distributed/elastic/rendezvous.html#torch.distributed.elastic.rendezvous.RendezvousHandler.get_backend)

**Support Status**:

<!-- npu="910b" id178 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id178 -->
<!-- npu="A3" id179 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id179 -->
<!-- npu="950" id180 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id180 -->

</div>

<a class="method_anchor" id="torch_distributed_elastic_rendezvous_RendezvousHandler_get_run_id"></a>

> <font size="3">get_run_id()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.elastic.rendezvous.RendezvousHandler.get_run_id](https://docs.pytorch.org/docs/2.16/distributed/elastic/rendezvous.html#torch.distributed.elastic.rendezvous.RendezvousHandler.get_run_id)

**Support Status**:

<!-- npu="910b" id181 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id181 -->
<!-- npu="A3" id182 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id182 -->
<!-- npu="950" id183 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id183 -->

</div>

<a class="method_anchor" id="torch_distributed_elastic_rendezvous_RendezvousHandler_is_closed"></a>

> <font size="3">is_closed()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.elastic.rendezvous.RendezvousHandler.is_closed](https://docs.pytorch.org/docs/2.16/distributed/elastic/rendezvous.html#torch.distributed.elastic.rendezvous.RendezvousHandler.is_closed)

**Support Status**:

<!-- npu="910b" id184 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id184 -->
<!-- npu="A3" id185 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id185 -->
<!-- npu="950" id186 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id186 -->

</div>

<a class="method_anchor" id="torch_distributed_elastic_rendezvous_RendezvousHandler_next_rendezvous"></a>

> <font size="3">next_rendezvous()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.elastic.rendezvous.RendezvousHandler.next_rendezvous](https://docs.pytorch.org/docs/2.16/distributed/elastic/rendezvous.html#torch.distributed.elastic.rendezvous.RendezvousHandler.next_rendezvous)

**Support Status**:

<!-- npu="910b" id187 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id187 -->
<!-- npu="A3" id188 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id188 -->
<!-- npu="950" id189 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id189 -->

</div>

<a class="method_anchor" id="torch_distributed_elastic_rendezvous_RendezvousHandler_num_nodes_waiting"></a>

> <font size="3">num_nodes_waiting()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.elastic.rendezvous.RendezvousHandler.num_nodes_waiting](https://docs.pytorch.org/docs/2.16/distributed/elastic/rendezvous.html#torch.distributed.elastic.rendezvous.RendezvousHandler.num_nodes_waiting)

**Support Status**:

<!-- npu="910b" id190 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id190 -->
<!-- npu="A3" id191 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id191 -->
<!-- npu="950" id192 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id192 -->

</div>

<a class="method_anchor" id="torch_distributed_elastic_rendezvous_RendezvousHandler_set_closed"></a>

> <font size="3">set_closed()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.elastic.rendezvous.RendezvousHandler.set_closed](https://docs.pytorch.org/docs/2.16/distributed/elastic/rendezvous.html#torch.distributed.elastic.rendezvous.RendezvousHandler.set_closed)

**Support Status**:

<!-- npu="910b" id193 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id193 -->
<!-- npu="A3" id194 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id194 -->
<!-- npu="950" id195 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id195 -->

</div>

<a class="method_anchor" id="torch_distributed_elastic_rendezvous_RendezvousHandler_shutdown"></a>

> <font size="3">shutdown()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.elastic.rendezvous.RendezvousHandler.shutdown](https://docs.pytorch.org/docs/2.16/distributed/elastic/rendezvous.html#torch.distributed.elastic.rendezvous.RendezvousHandler.shutdown)

**Support Status**:

<!-- npu="910b" id196 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id196 -->
<!-- npu="A3" id197 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id197 -->
<!-- npu="950" id198 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id198 -->

</div>

<!-- npu="910b,A3" id401 -->
<a class="method_anchor" id="torch_distributed_elastic_rendezvous_RendezvousHandler_use_agent_store"></a>

> <font size="3">use_agent_store()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.elastic.rendezvous.RendezvousHandler.use_agent_store](https://docs.pytorch.org/docs/2.16/distributed/elastic/rendezvous.html#torch.distributed.elastic.rendezvous.RendezvousHandler.use_agent_store)

**Support Status**:
<!-- end id401 -->

<!-- npu="910b" id199 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id199 -->
<!-- npu="A3" id200 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id200 -->

<!-- npu="910b,A3" id402 -->
</div>
<!-- end id402 -->

</div>

<!-- npu="910b,A3" id403 -->
### <code><i>class</i></code> torch.distributed.elastic.rendezvous.RendezvousInfo

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.elastic.rendezvous.RendezvousInfo](https://docs.pytorch.org/docs/2.16/distributed/elastic/rendezvous.html#torch.distributed.elastic.rendezvous.RendezvousInfo)

**Support Status**:
<!-- end id403 -->

<!-- npu="910b" id202 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id202 -->
<!-- npu="A3" id203 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id203 -->

<!-- npu="910b,A3" id404 -->
</div>
<!-- end id404 -->

<!-- npu="910b,A3" id405 -->
### <code><i>class</i></code> torch.distributed.elastic.rendezvous.api.RendezvousClosedError

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.elastic.rendezvous.api.RendezvousClosedError](https://docs.pytorch.org/docs/2.16/distributed/elastic/rendezvous.html#torch.distributed.elastic.rendezvous.api.RendezvousClosedError)

**Support Status**:
<!-- end id405 -->

<!-- npu="910b" id205 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id205 -->
<!-- npu="A3" id206 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id206 -->

<!-- npu="910b,A3" id406 -->
</div>
<!-- end id406 -->

<!-- npu="910b,A3" id407 -->
### <code><i>class</i></code> torch.distributed.elastic.rendezvous.api.RendezvousTimeoutError

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.elastic.rendezvous.api.RendezvousTimeoutError](https://docs.pytorch.org/docs/2.16/distributed/elastic/rendezvous.html#torch.distributed.elastic.rendezvous.api.RendezvousTimeoutError)

**Support Status**:
<!-- end id407 -->

<!-- npu="910b" id208 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id208 -->
<!-- npu="A3" id209 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id209 -->

<!-- npu="910b,A3" id408 -->
</div>
<!-- end id408 -->

<!-- npu="910b,A3" id409 -->
### <code><i>class</i></code> torch.distributed.elastic.rendezvous.api.RendezvousConnectionError

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.elastic.rendezvous.api.RendezvousConnectionError](https://docs.pytorch.org/docs/2.16/distributed/elastic/rendezvous.html#torch.distributed.elastic.rendezvous.api.RendezvousConnectionError)

**Support Status**:
<!-- end id409 -->

<!-- npu="910b" id211 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id211 -->
<!-- npu="A3" id212 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id212 -->

<!-- npu="910b,A3" id410 -->
</div>
<!-- end id410 -->

<!-- npu="910b,A3" id411 -->
### <code><i>class</i></code> torch.distributed.elastic.rendezvous.api.RendezvousStateError

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.elastic.rendezvous.api.RendezvousStateError](https://docs.pytorch.org/docs/2.16/distributed/elastic/rendezvous.html#torch.distributed.elastic.rendezvous.api.RendezvousStateError)

**Support Status**:
<!-- end id411 -->

<!-- npu="910b" id214 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id214 -->
<!-- npu="A3" id215 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id215 -->

<!-- npu="910b,A3" id412 -->
</div>
<!-- end id412 -->

<!-- npu="910b,A3" id437 -->
<!-- npu="910b,A3" id413 -->
### <code><i>class</i></code> torch.distributed.elastic.rendezvous.api.RendezvousStoreInfo
<!-- end id413 -->

<div style="margin-left: 2em">

<!-- npu="910b,A3" id414 -->
**Native Documentation**: [torch.distributed.elastic.rendezvous.api.RendezvousStoreInfo](https://docs.pytorch.org/docs/2.16/distributed/elastic/rendezvous.html#torch.distributed.elastic.rendezvous.api.RendezvousStoreInfo)

**Support Status**:
<!-- end id414 -->

<!-- npu="910b" id217 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id217 -->
<!-- npu="A3" id218 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id218 -->

<!-- npu="910b,A3" id415 -->
<a class="method_anchor" id="torch_distributed_elastic_rendezvous_api_RendezvousStoreInfo_build"></a>

> <font size="3">build()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.elastic.rendezvous.api.RendezvousStoreInfo.build](https://docs.pytorch.org/docs/2.16/distributed/elastic/rendezvous.html#torch.distributed.elastic.rendezvous.api.RendezvousStoreInfo.build)

**Support Status**:
<!-- end id415 -->

<!-- npu="910b" id220 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id220 -->
<!-- npu="A3" id221 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id221 -->

<!-- npu="910b,A3" id416 -->
</div>
<!-- end id416 -->

</div>
<!-- end id437 -->

### <code><i>class</i></code> torch.distributed.elastic.rendezvous.dynamic_rendezvous.DynamicRendezvousHandler

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.elastic.rendezvous.dynamic_rendezvous.DynamicRendezvousHandler](https://docs.pytorch.org/docs/2.16/distributed/elastic/rendezvous.html#torch.distributed.elastic.rendezvous.dynamic_rendezvous.DynamicRendezvousHandler)

**Support Status**:

<!-- npu="910b" id223 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id223 -->
<!-- npu="A3" id224 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id224 -->
<!-- npu="950" id225 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id225 -->

<a class="method_anchor" id="torch_distributed_elastic_rendezvous_dynamic_rendezvous_DynamicRendezvousHandler_from_backend"></a>

> <font size="3">from_backend()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.elastic.rendezvous.dynamic_rendezvous.DynamicRendezvousHandler.from_backend](https://docs.pytorch.org/docs/2.16/distributed/elastic/rendezvous.html#torch.distributed.elastic.rendezvous.dynamic_rendezvous.DynamicRendezvousHandler.from_backend)

**Support Status**:

<!-- npu="910b" id226 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id226 -->
<!-- npu="A3" id227 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id227 -->
<!-- npu="950" id228 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id228 -->

</div>

</div>

### <code><i>class</i></code> torch.distributed.elastic.rendezvous.dynamic_rendezvous.RendezvousBackend

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.elastic.rendezvous.dynamic_rendezvous.RendezvousBackend](https://docs.pytorch.org/docs/2.16/distributed/elastic/rendezvous.html#torch.distributed.elastic.rendezvous.dynamic_rendezvous.RendezvousBackend)

**Support Status**:

<!-- npu="910b" id229 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id229 -->
<!-- npu="A3" id230 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id230 -->
<!-- npu="950" id231 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id231 -->

<a class="method_anchor" id="torch_distributed_elastic_rendezvous_dynamic_rendezvous_RendezvousBackend_get_state"></a>

> <font size="3">get_state()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.elastic.rendezvous.dynamic_rendezvous.RendezvousBackend.get_state](https://docs.pytorch.org/docs/2.16/distributed/elastic/rendezvous.html#torch.distributed.elastic.rendezvous.dynamic_rendezvous.RendezvousBackend.get_state)

**Support Status**:

<!-- npu="910b" id232 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id232 -->
<!-- npu="A3" id233 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id233 -->
<!-- npu="950" id234 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id234 -->

</div>

<a class="method_anchor" id="torch_distributed_elastic_rendezvous_dynamic_rendezvous_RendezvousBackend_name"></a>

> <font size="3">name()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.elastic.rendezvous.dynamic_rendezvous.RendezvousBackend.name](https://docs.pytorch.org/docs/2.16/distributed/elastic/rendezvous.html#torch.distributed.elastic.rendezvous.dynamic_rendezvous.RendezvousBackend.name)

**Support Status**:

<!-- npu="910b" id235 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id235 -->
<!-- npu="A3" id236 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id236 -->
<!-- npu="950" id237 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id237 -->

</div>

<a class="method_anchor" id="torch_distributed_elastic_rendezvous_dynamic_rendezvous_RendezvousBackend_set_state"></a>

> <font size="3">set_state()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.elastic.rendezvous.dynamic_rendezvous.RendezvousBackend.set_state](https://docs.pytorch.org/docs/2.16/distributed/elastic/rendezvous.html#torch.distributed.elastic.rendezvous.dynamic_rendezvous.RendezvousBackend.set_state)

**Support Status**:

<!-- npu="910b" id238 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id238 -->
<!-- npu="A3" id239 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id239 -->
<!-- npu="950" id240 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id240 -->

</div>

</div>

### <code><i>class</i></code> torch.distributed.elastic.rendezvous.dynamic_rendezvous.RendezvousTimeout

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.elastic.rendezvous.dynamic_rendezvous.RendezvousTimeout](https://docs.pytorch.org/docs/2.16/distributed/elastic/rendezvous.html#torch.distributed.elastic.rendezvous.dynamic_rendezvous.RendezvousTimeout)

**Support Status**:

<!-- npu="910b" id241 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id241 -->
<!-- npu="A3" id242 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id242 -->
<!-- npu="950" id243 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id243 -->

<a class="method_anchor" id="torch_distributed_elastic_rendezvous_dynamic_rendezvous_RendezvousTimeout_close"></a>

> <font size="3">close()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.elastic.rendezvous.dynamic_rendezvous.RendezvousTimeout.close](https://docs.pytorch.org/docs/2.16/distributed/elastic/rendezvous.html#torch.distributed.elastic.rendezvous.dynamic_rendezvous.RendezvousTimeout.close)

**Support Status**:

<!-- npu="910b" id244 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id244 -->
<!-- npu="A3" id245 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id245 -->
<!-- npu="950" id246 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id246 -->

</div>

<a class="method_anchor" id="torch_distributed_elastic_rendezvous_dynamic_rendezvous_RendezvousTimeout_heartbeat"></a>

> <font size="3">heartbeat()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.elastic.rendezvous.dynamic_rendezvous.RendezvousTimeout.heartbeat](https://docs.pytorch.org/docs/2.16/distributed/elastic/rendezvous.html#torch.distributed.elastic.rendezvous.dynamic_rendezvous.RendezvousTimeout.heartbeat)

**Support Status**:

<!-- npu="910b" id247 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id247 -->
<!-- npu="A3" id248 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id248 -->
<!-- npu="950" id249 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id249 -->

</div>

<a class="method_anchor" id="torch_distributed_elastic_rendezvous_dynamic_rendezvous_RendezvousTimeout_join"></a>

> <font size="3">join()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.elastic.rendezvous.dynamic_rendezvous.RendezvousTimeout.join](https://docs.pytorch.org/docs/2.16/distributed/elastic/rendezvous.html#torch.distributed.elastic.rendezvous.dynamic_rendezvous.RendezvousTimeout.join)

**Support Status**:

<!-- npu="910b" id250 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id250 -->
<!-- npu="A3" id251 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id251 -->
<!-- npu="950" id252 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id252 -->

</div>

<a class="method_anchor" id="torch_distributed_elastic_rendezvous_dynamic_rendezvous_RendezvousTimeout_last_call"></a>

> <font size="3">last_call()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.elastic.rendezvous.dynamic_rendezvous.RendezvousTimeout.last_call](https://docs.pytorch.org/docs/2.16/distributed/elastic/rendezvous.html#torch.distributed.elastic.rendezvous.dynamic_rendezvous.RendezvousTimeout.last_call)

**Support Status**:

<!-- npu="910b" id253 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id253 -->
<!-- npu="A3" id254 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id254 -->
<!-- npu="950" id255 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id255 -->

</div>

</div>

### <code><i>class</i></code> torch.distributed.elastic.rendezvous.c10d_rendezvous_backend.C10dRendezvousBackend

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.elastic.rendezvous.c10d_rendezvous_backend.C10dRendezvousBackend](https://docs.pytorch.org/docs/2.16/distributed/elastic/rendezvous.html#torch.distributed.elastic.rendezvous.c10d_rendezvous_backend.C10dRendezvousBackend)

**Support Status**:

<!-- npu="910b" id256 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id256 -->
<!-- npu="A3" id257 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id257 -->
<!-- npu="950" id258 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id258 -->

<a class="method_anchor" id="torch_distributed_elastic_rendezvous_c10d_rendezvous_backend_C10dRendezvousBackend_get_state"></a>

> <font size="3">get_state()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.elastic.rendezvous.c10d_rendezvous_backend.C10dRendezvousBackend.get_state](https://docs.pytorch.org/docs/2.16/distributed/elastic/rendezvous.html#torch.distributed.elastic.rendezvous.c10d_rendezvous_backend.C10dRendezvousBackend.get_state)

**Support Status**:

<!-- npu="910b" id259 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id259 -->
<!-- npu="A3" id260 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id260 -->
<!-- npu="950" id261 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id261 -->

</div>

<a class="method_anchor" id="torch_distributed_elastic_rendezvous_c10d_rendezvous_backend_C10dRendezvousBackend_name"></a>

> <font size="3">name()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.elastic.rendezvous.c10d_rendezvous_backend.C10dRendezvousBackend.name](https://docs.pytorch.org/docs/2.16/distributed/elastic/rendezvous.html#torch.distributed.elastic.rendezvous.c10d_rendezvous_backend.C10dRendezvousBackend.name)

**Support Status**:

<!-- npu="910b" id262 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id262 -->
<!-- npu="A3" id263 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id263 -->
<!-- npu="950" id264 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id264 -->

</div>

<a class="method_anchor" id="torch_distributed_elastic_rendezvous_c10d_rendezvous_backend_C10dRendezvousBackend_set_state"></a>

> <font size="3">set_state()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.elastic.rendezvous.c10d_rendezvous_backend.C10dRendezvousBackend.set_state](https://docs.pytorch.org/docs/2.16/distributed/elastic/rendezvous.html#torch.distributed.elastic.rendezvous.c10d_rendezvous_backend.C10dRendezvousBackend.set_state)

**Support Status**:

<!-- npu="910b" id265 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id265 -->
<!-- npu="A3" id266 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id266 -->
<!-- npu="950" id267 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id267 -->

</div>

</div>

<!-- npu="910b,A3" id438 -->
<!-- npu="910b,A3" id417 -->
### <code><i>class</i></code> torch.distributed.elastic.rendezvous.etcd_rendezvous_backend.EtcdRendezvousBackend
<!-- end id417 -->

<div style="margin-left: 2em">

<!-- npu="910b,A3" id418 -->
**Native Documentation**: [torch.distributed.elastic.rendezvous.etcd_rendezvous_backend.EtcdRendezvousBackend](https://docs.pytorch.org/docs/2.16/distributed/elastic/rendezvous.html#torch.distributed.elastic.rendezvous.etcd_rendezvous_backend.EtcdRendezvousBackend)

**Support Status**:
<!-- end id418 -->

<!-- npu="910b" id268 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id268 -->
<!-- npu="A3" id269 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id269 -->

<!-- npu="910b,A3" id419 -->
<a class="method_anchor" id="torch_distributed_elastic_rendezvous_etcd_rendezvous_backend_EtcdRendezvousBackend_get_state"></a>

> <font size="3">get_state()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.elastic.rendezvous.etcd_rendezvous_backend.EtcdRendezvousBackend.get_state](https://docs.pytorch.org/docs/2.16/distributed/elastic/rendezvous.html#torch.distributed.elastic.rendezvous.etcd_rendezvous_backend.EtcdRendezvousBackend.get_state)

**Support Status**:
<!-- end id419 -->

<!-- npu="910b" id271 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id271 -->
<!-- npu="A3" id272 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id272 -->

<!-- npu="910b,A3" id420 -->
</div>
<!-- end id420 -->

<!-- npu="910b,A3" id421 -->
<a class="method_anchor" id="torch_distributed_elastic_rendezvous_etcd_rendezvous_backend_EtcdRendezvousBackend_name"></a>

> <font size="3">name()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.elastic.rendezvous.etcd_rendezvous_backend.EtcdRendezvousBackend.name](https://docs.pytorch.org/docs/2.16/distributed/elastic/rendezvous.html#torch.distributed.elastic.rendezvous.etcd_rendezvous_backend.EtcdRendezvousBackend.name)

**Support Status**:
<!-- end id421 -->

<!-- npu="910b" id274 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id274 -->
<!-- npu="A3" id275 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id275 -->

<!-- npu="910b,A3" id422 -->
</div>
<!-- end id422 -->

<!-- npu="910b,A3" id423 -->
<a class="method_anchor" id="torch_distributed_elastic_rendezvous_etcd_rendezvous_backend_EtcdRendezvousBackend_set_state"></a>

> <font size="3">set_state()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.elastic.rendezvous.etcd_rendezvous_backend.EtcdRendezvousBackend.set_state](https://docs.pytorch.org/docs/2.16/distributed/elastic/rendezvous.html#torch.distributed.elastic.rendezvous.etcd_rendezvous_backend.EtcdRendezvousBackend.set_state)

**Support Status**:
<!-- end id423 -->

<!-- npu="910b" id277 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id277 -->
<!-- npu="A3" id278 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id278 -->

<!-- npu="910b,A3" id424 -->
</div>
<!-- end id424 -->

</div>
<!-- end id438 -->

## Expiration Timers

### torch.distributed.elastic.timer.configure

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.elastic.timer.configure](https://docs.pytorch.org/docs/2.16/distributed/elastic/timer.html#torch.distributed.elastic.timer.configure)

**Support Status**:

<!-- npu="910b" id280 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id280 -->
<!-- npu="A3" id281 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id281 -->
<!-- npu="950" id282 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id282 -->

</div>

### torch.distributed.elastic.timer.debug_info_logging.log_debug_info_for_expired_timers

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.elastic.timer.debug_info_logging.log_debug_info_for_expired_timers](https://docs.pytorch.org/docs/2.16/distributed/elastic/timer.html#torch.distributed.elastic.timer.debug_info_logging.log_debug_info_for_expired_timers)

**Support Status**:

<!-- npu="910b" id283 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id283 -->
<!-- npu="A3" id284 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id284 -->
<!-- npu="950" id285 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id285 -->

</div>

### torch.distributed.elastic.timer.expires

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.elastic.timer.expires](https://docs.pytorch.org/docs/2.16/distributed/elastic/timer.html#torch.distributed.elastic.timer.expires)

**Support Status**:

<!-- npu="910b" id286 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id286 -->
<!-- npu="A3" id287 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id287 -->
<!-- npu="950" id288 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id288 -->

</div>

### <code><i>class</i></code> torch.distributed.elastic.timer.LocalTimerServer

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.elastic.timer.LocalTimerServer](https://docs.pytorch.org/docs/2.16/distributed/elastic/timer.html#torch.distributed.elastic.timer.LocalTimerServer)

**Support Status**:

<!-- npu="910b" id289 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id289 -->
<!-- npu="A3" id290 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id290 -->
<!-- npu="950" id291 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id291 -->

</div>

### <code><i>class</i></code> torch.distributed.elastic.timer.LocalTimerClient

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.elastic.timer.LocalTimerClient](https://docs.pytorch.org/docs/2.16/distributed/elastic/timer.html#torch.distributed.elastic.timer.LocalTimerClient)

**Support Status**:

<!-- npu="910b" id292 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id292 -->
<!-- npu="A3" id293 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id293 -->
<!-- npu="950" id294 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id294 -->

</div>

### <code><i>class</i></code> torch.distributed.elastic.timer.FileTimerServer

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.elastic.timer.FileTimerServer](https://docs.pytorch.org/docs/2.16/distributed/elastic/timer.html#torch.distributed.elastic.timer.FileTimerServer)

**Support Status**:

<!-- npu="910b" id295 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id295 -->
<!-- npu="A3" id296 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id296 -->
<!-- npu="950" id297 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id297 -->

</div>

### <code><i>class</i></code> torch.distributed.elastic.timer.FileTimerClient

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.elastic.timer.FileTimerClient](https://docs.pytorch.org/docs/2.16/distributed/elastic/timer.html#torch.distributed.elastic.timer.FileTimerClient)

**Support Status**:

<!-- npu="910b" id298 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id298 -->
<!-- npu="A3" id299 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id299 -->
<!-- npu="950" id300 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id300 -->

</div>

### <code><i>class</i></code> torch.distributed.elastic.timer.TimerRequest

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.elastic.timer.TimerRequest](https://docs.pytorch.org/docs/2.16/distributed/elastic/timer.html#torch.distributed.elastic.timer.TimerRequest)

**Support Status**:

<!-- npu="910b" id301 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id301 -->
<!-- npu="A3" id302 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id302 -->
<!-- npu="950" id303 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id303 -->

</div>

### <code><i>class</i></code> torch.distributed.elastic.timer.TimerServer

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.elastic.timer.TimerServer](https://docs.pytorch.org/docs/2.16/distributed/elastic/timer.html#torch.distributed.elastic.timer.TimerServer)

**Support Status**:

<!-- npu="910b" id304 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id304 -->
<!-- npu="A3" id305 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id305 -->
<!-- npu="950" id306 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id306 -->

<a class="method_anchor" id="torch_distributed_elastic_timer_TimerServer_clear_timers"></a>

> <font size="3">clear_timers()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.elastic.timer.TimerServer.clear_timers](https://docs.pytorch.org/docs/2.16/distributed/elastic/timer.html#torch.distributed.elastic.timer.TimerServer.clear_timers)

**Support Status**:

<!-- npu="910b" id307 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id307 -->
<!-- npu="A3" id308 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id308 -->
<!-- npu="950" id309 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id309 -->

</div>

<a class="method_anchor" id="torch_distributed_elastic_timer_TimerServer_get_expired_timers"></a>

> <font size="3">get_expired_timers()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.elastic.timer.TimerServer.get_expired_timers](https://docs.pytorch.org/docs/2.16/distributed/elastic/timer.html#torch.distributed.elastic.timer.TimerServer.get_expired_timers)

**Support Status**:

<!-- npu="910b" id310 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id310 -->
<!-- npu="A3" id311 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id311 -->
<!-- npu="950" id312 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id312 -->

</div>

<a class="method_anchor" id="torch_distributed_elastic_timer_TimerServer_register_timers"></a>

> <font size="3">register_timers()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.elastic.timer.TimerServer.register_timers](https://docs.pytorch.org/docs/2.16/distributed/elastic/timer.html#torch.distributed.elastic.timer.TimerServer.register_timers)

**Support Status**:

<!-- npu="910b" id313 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id313 -->
<!-- npu="A3" id314 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id314 -->
<!-- npu="950" id315 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id315 -->

</div>

</div>

### <code><i>class</i></code> torch.distributed.elastic.timer.TimerClient

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.elastic.timer.TimerClient](https://docs.pytorch.org/docs/2.16/distributed/elastic/timer.html#torch.distributed.elastic.timer.TimerClient)

**Support Status**:

<!-- npu="910b" id316 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id316 -->
<!-- npu="A3" id317 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id317 -->
<!-- npu="950" id318 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id318 -->

<a class="method_anchor" id="torch_distributed_elastic_timer_TimerClient_acquire"></a>

> <font size="3">acquire()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.elastic.timer.TimerClient.acquire](https://docs.pytorch.org/docs/2.16/distributed/elastic/timer.html#torch.distributed.elastic.timer.TimerClient.acquire)

**Support Status**:

<!-- npu="910b" id319 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id319 -->
<!-- npu="A3" id320 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id320 -->
<!-- npu="950" id321 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id321 -->

</div>

<a class="method_anchor" id="torch_distributed_elastic_timer_TimerClient_release"></a>

> <font size="3">release()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.elastic.timer.TimerClient.release](https://docs.pytorch.org/docs/2.16/distributed/elastic/timer.html#torch.distributed.elastic.timer.TimerClient.release)

**Support Status**:

<!-- npu="910b" id322 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id322 -->
<!-- npu="A3" id323 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id323 -->
<!-- npu="950" id324 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id324 -->

</div>

</div>

## Metrics

<!-- npu="910b,A3" id425 -->
### <code><i>class</i></code> torch.distributed.elastic.metrics.api.MetricHandler

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.elastic.metrics.api.MetricHandler](https://docs.pytorch.org/docs/2.16/distributed/elastic/metrics.html#torch.distributed.elastic.metrics.api.MetricHandler)

**Support Status**:
<!-- end id425 -->

<!-- npu="910b" id325 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id325 -->
<!-- npu="A3" id326 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id326 -->

<!-- npu="910b,A3" id426 -->
</div>
<!-- end id426 -->

### <code><i>class</i></code> torch.distributed.elastic.metrics.api.ConsoleMetricHandler

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.elastic.metrics.api.ConsoleMetricHandler](https://docs.pytorch.org/docs/2.16/distributed/elastic/metrics.html#torch.distributed.elastic.metrics.api.ConsoleMetricHandler)

**Support Status**:

<!-- npu="910b" id328 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id328 -->
<!-- npu="A3" id329 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id329 -->
<!-- npu="950" id330 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id330 -->

</div>

### <code><i>class</i></code> torch.distributed.elastic.metrics.api.NullMetricHandler

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.elastic.metrics.api.NullMetricHandler](https://docs.pytorch.org/docs/2.16/distributed/elastic/metrics.html#torch.distributed.elastic.metrics.api.NullMetricHandler)

**Support Status**:

<!-- npu="910b" id331 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id331 -->
<!-- npu="A3" id332 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id332 -->
<!-- npu="950" id333 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id333 -->

</div>

### <code><i>class</i></code> torch.distributed.elastic.metrics.api.MetricData

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.elastic.metrics.api.MetricData](https://docs.pytorch.org/docs/2.16/distributed/elastic/metrics.html#torch.distributed.elastic.metrics.api.MetricData)

**Support Status**:

<!-- npu="910b" id450 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id450 -->
<!-- npu="A3" id451 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id451 -->
<!-- npu="950" id452 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id452 -->

</div>

### torch.distributed.elastic.metrics.configure

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.elastic.metrics.configure](https://docs.pytorch.org/docs/2.16/distributed/elastic/metrics.html#torch.distributed.elastic.metrics.configure)

**Support Status**:

<!-- npu="910b" id334 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id334 -->
<!-- npu="A3" id335 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id335 -->
<!-- npu="950" id336 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id336 -->

</div>

### torch.distributed.elastic.metrics.prof

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.elastic.metrics.prof](https://docs.pytorch.org/docs/2.16/distributed/elastic/metrics.html#torch.distributed.elastic.metrics.prof)

**Support Status**:

<!-- npu="910b" id337 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id337 -->
<!-- npu="A3" id338 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id338 -->
<!-- npu="950" id339 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id339 -->

</div>

### torch.distributed.elastic.metrics.put_metric

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.elastic.metrics.put_metric](https://docs.pytorch.org/docs/2.16/distributed/elastic/metrics.html#torch.distributed.elastic.metrics.put_metric)

**Support Status**:

<!-- npu="910b" id340 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id340 -->
<!-- npu="A3" id341 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id341 -->
<!-- npu="950" id342 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id342 -->

</div>

## Events

### torch.distributed.elastic.events.record

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.elastic.events.record](https://docs.pytorch.org/docs/2.16/distributed/elastic/events.html#torch.distributed.elastic.events.record)

**Support Status**:

<!-- npu="910b" id343 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id343 -->
<!-- npu="A3" id344 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id344 -->
<!-- npu="950" id345 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id345 -->

</div>

<!-- npu="910b,A3" id427 -->
### torch.distributed.elastic.events.construct_and_record_rdzv_event

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.elastic.events.construct_and_record_rdzv_event](https://docs.pytorch.org/docs/2.16/distributed/elastic/events.html#torch.distributed.elastic.events.construct_and_record_rdzv_event)

**Support Status**:
<!-- end id427 -->

<!-- npu="910b" id358 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id358 -->
<!-- npu="A3" id359 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id359 -->

<!-- npu="910b,A3" id428 -->
</div>
<!-- end id428 -->

### torch.distributed.elastic.events.get_logging_handler

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.elastic.events.get_logging_handler](https://docs.pytorch.org/docs/2.16/distributed/elastic/events.html#torch.distributed.elastic.events.get_logging_handler)

**Support Status**:

<!-- npu="910b" id346 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id346 -->
<!-- npu="A3" id347 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id347 -->
<!-- npu="950" id348 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id348 -->

</div>

### <code><i>class</i></code> torch.distributed.elastic.events.api.Event

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.elastic.events.api.Event](https://docs.pytorch.org/docs/2.16/distributed/elastic/events.html#torch.distributed.elastic.events.api.Event)

**Support Status**:

<!-- npu="910b" id349 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id349 -->
<!-- npu="A3" id350 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id350 -->
<!-- npu="950" id351 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id351 -->

<a class="method_anchor" id="torch_distributed_elastic_events_api_Event_deserialize"></a>

> <font size="3"><code><i>static</i></code> deserialize()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.elastic.events.api.Event.deserialize](https://docs.pytorch.org/docs/2.16/distributed/elastic/events.html#torch.distributed.elastic.events.api.Event.deserialize)

**Support Status**:

<!-- npu="910b" id453 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id453 -->
<!-- npu="A3" id454 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id454 -->
<!-- npu="950" id455 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id455 -->

</div>

<a class="method_anchor" id="torch_distributed_elastic_events_api_Event_serialize"></a>

> <font size="3">serialize()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.elastic.events.api.Event.serialize](https://docs.pytorch.org/docs/2.16/distributed/elastic/events.html#torch.distributed.elastic.events.api.Event.serialize)

**Support Status**:

<!-- npu="910b" id456 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id456 -->
<!-- npu="A3" id457 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id457 -->
<!-- npu="950" id458 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id458 -->

</div>

</div>

### <code><i>class</i></code> torch.distributed.elastic.events.api.EventSource

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.elastic.events.api.EventSource](https://docs.pytorch.org/docs/2.16/distributed/elastic/events.html#torch.distributed.elastic.events.api.EventSource)

**Support Status**:

<!-- npu="910b" id352 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id352 -->
<!-- npu="A3" id353 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id353 -->
<!-- npu="950" id354 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id354 -->

</div>

### <code><i>class</i></code> torch.distributed.elastic.events.api.EventMetadataValue

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.elastic.events.api.EventMetadataValue](https://docs.pytorch.org/docs/2.16/distributed/elastic/events.html#torch.distributed.elastic.events.api.EventMetadataValue)

**Support Status**:

<!-- npu="910b" id355 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id355 -->
<!-- npu="A3" id356 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id356 -->
<!-- npu="950" id357 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id357 -->

</div>

### <code><i>class</i></code> torch.distributed.elastic.events.api.RdzvEvent

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.elastic.events.api.RdzvEvent](https://docs.pytorch.org/docs/2.16/distributed/elastic/events.html#torch.distributed.elastic.events.api.RdzvEvent)

**Support Status**:

<!-- npu="910b" id459 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id459 -->
<!-- npu="A3" id460 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id460 -->
<!-- npu="950" id461 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id461 -->

<a class="method_anchor" id="torch_distributed_elastic_events_api_RdzvEvent_deserialize"></a>

> <font size="3"><code><i>static</i></code> deserialize()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.elastic.events.api.RdzvEvent.deserialize](https://docs.pytorch.org/docs/2.16/distributed/elastic/events.html#torch.distributed.elastic.events.api.RdzvEvent.deserialize)

**Support Status**:

<!-- npu="910b" id462 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id462 -->
<!-- npu="A3" id463 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id463 -->
<!-- npu="950" id464 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id464 -->

</div>

<a class="method_anchor" id="torch_distributed_elastic_events_api_RdzvEvent_serialize"></a>

> <font size="3">serialize()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.elastic.events.api.RdzvEvent.serialize](https://docs.pytorch.org/docs/2.16/distributed/elastic/events.html#torch.distributed.elastic.events.api.RdzvEvent.serialize)

**Support Status**:

<!-- npu="910b" id465 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id465 -->
<!-- npu="A3" id466 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id466 -->
<!-- npu="950" id467 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id467 -->

</div>

</div>

<!-- npu="910b,A3" id432 -->
## Control Plane

<!-- npu="910b,A3" id429 -->
### torch.distributed.elastic.control_plane.worker_main

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.elastic.control_plane.worker_main](https://docs.pytorch.org/docs/2.16/distributed/elastic/control_plane.html#torch.distributed.elastic.control_plane.worker_main)

**Support Status**:
<!-- end id429 -->

<!-- npu="910b" id361 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id361 -->
<!-- npu="A3" id362 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id362 -->

<!-- npu="910b,A3" id430 -->
</div>
<!-- end id430 -->
<!-- end id432 -->
