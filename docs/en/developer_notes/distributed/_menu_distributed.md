# Distributed

- [Overview](distributed_overview.md)
- [Parallelism Strategies](./parallelism_strategy/_menu_parallelism_strategy.md)
  - [DDP Parallelism Strategy](./parallelism_strategy/ddp_introduction.md)
  - [FSDP Sharding Parallelism Strategy](./parallelism_strategy/fsdp_introduction.md)
  - [TP Parallelism Strategy](./parallelism_strategy/tp_introduction.md)
  - [PP Parallelism Strategy](./parallelism_strategy/pp_introduction.md)
- [Distributed Startup and Fault Tolerance](./startup_and_fault_tolerance/_menu_startup_and_fault_tolerance.md)
  - [torch\_npu\_run](./startup_and_fault_tolerance/torch_npu_run.md)
- [Communication Strategies](./communication_strategy/_menu_communication_strategy.md)
  - [Ranktable Link Setup](./communication_strategy/ranktable_link_setup.md)
  <!-- npu="950,A3,910b" id1 -->
  - [Scalable RootInfo Hierarchical Link Setup](./communication_strategy/scalable_rootinfo_link_setup.md)
  <!-- end id1 -->
  <!-- npu="A3,950" id2 -->
  - [HCCL Symmetric Memory Pool](./communication_strategy/hccl_mem_pool.md)
  <!-- end id2 -->
  <!-- npu="950" id3 -->
  - [NPUSHMEM Symmetric Memory](./communication_strategy/npushmem_ops.md)
  <!-- end id3 -->
- [Parameter Configuration](./parameter_configuration/_menu_parameter_configuration.md)
  - [Configuring HCCL Communicator Parameters Through pg\_options](./parameter_configuration/setting_HCCL_communicator_parameter.md)
