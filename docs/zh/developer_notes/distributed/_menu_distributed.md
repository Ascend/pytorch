# 分布式

- [概述](distributed_overview.md)
- [并行策略](./parallelism_strategy/_menu_parallelism_strategy.md)
  - [DDP并行策略](./parallelism_strategy/ddp_introduction.md)
  - [FSDP分片并行策略](./parallelism_strategy/fsdp_introduction.md)
  - [TP并行策略](./parallelism_strategy/tp_introduction.md)
  - [PP并行策略](./parallelism_strategy/pp_introduction.md)
- [分布式启动与容错](./startup_and_fault_tolerance/_menu_startup_and_fault_tolerance.md)
  - [torch\_npu\_run](./startup_and_fault_tolerance/torch_npu_run.md)
- [通信策略](./communication_strategy/_menu_communication_strategy.md)
  - [ranktable建链](./communication_strategy/ranktable_link_setup.md)
  <!-- npu="950,A3,910b" id1 -->
  - [Scalable RootInfo分级建链](./communication_strategy/scalable_rootinfo_link_setup.md)
  <!-- end id1 -->
  <!-- npu="A3,950" id2 -->
  - [HCCL对称内存池](./communication_strategy/hccl_mem_pool.md)
  <!-- end id2 -->
  <!-- npu="950" id3 -->
  - [NPUSHMEM对称内存读写](./communication_strategy/npushmem_ops.md)
  <!-- end id3 -->
- [参数配置](./parameter_configuration/_menu_parameter_configuration.md)
  - [通过pg\_options配置HCCL通信域参数](./parameter_configuration/setting_HCCL_communicator_parameter.md)
