# TORCH\_HCCL\_RANKS\_PER\_ROOT

## Function Description

This environment variable controls whether Scalable RootInfo hierarchical link establishment is enabled, configures the maximum number of ranks that each root is expected to manage, and calculates the number of roots used by the current communicator accordingly.

- When set to "-1": Hierarchical link establishment is disabled, and the original RootInfo path is used.
- When set to a decimal integer from 1 to 4294967295: The maximum number of ranks that each root is expected to manage is set, and hierarchical link establishment is adopted when the usage conditions are met.

The default value of this environment variable is "128". If it is not set, the default value is used.

On devices that support Scalable RootInfo, when all HCCL hierarchical interfaces are available and the configured value is positive, assume that the current ProcessGroup contains N ranks and the value of this environment variable is R:

- When N is less than or equal to R: The original RootInfo path is used.
- When N is greater than R: The number of roots K is `ceil(N / R)`. The N ranks are continuously and evenly divided into K groups, with at most a difference of 1 in the number of ranks between groups. The first `local rank` of each group serves as the root.

## Configuration Example

Set the number of ranks that each root is expected to manage to 128. When the usage conditions are met and the number of ranks in the current ProcessGroup is greater than 128, Scalable RootInfo is adopted:

```bash
export TORCH_HCCL_RANKS_PER_ROOT=128
```

Restore the default value "128" (hierarchical link establishment is automatically adopted when the usage conditions are met):

```bash
unset TORCH_HCCL_RANKS_PER_ROOT
```

Disable Scalable RootInfo hierarchical link establishment:

```bash
export TORCH_HCCL_RANKS_PER_ROOT=-1
```

## Usage Constraints

- It takes effect only on DEFAULT-type HCCL communicators in the RootInfo link establishment path and does not change the link establishment behavior of ranktable and P2P communicators. DEFAULT indicates the communicator type, and it can be used by both the global ProcessGroup and non-global ProcessGroups created through `torch.distributed.new_group`.
- When the HCCL library loads properly but the `HcclGetRootInfoScalable` or `HcclCommInitRootInfoScalable` interface is missing, the original RootInfo path is used. If the HCCL library fails to load or the hierarchical interface call fails, an error is reported and no automatic fallback is performed.
- If the value is an empty string, 0, a negative number less than -1, a non-numeric value, a value containing trailing illegal characters, or a value exceeding 4294967295, a parameter error is returned.
- The old switch `ROOTINFO_SCALABLE_ENABLE` is no longer read. After the upgrade, jobs that need to disable hierarchical link establishment should explicitly set `TORCH_HCCL_RANKS_PER_ROOT=-1`. `unset TORCH_HCCL_RANKS_PER_ROOT` only restores the default value and cannot be used to disable this feature.
- The environment variable should be configured before starting distributed workers. For details about how to use it, see [Scalable RootInfo Hierarchical Link Establishment](../../../developer_notes/distributed/communication_strategy/scalable_rootinfo_link_setup.md).

## Supported Products

<!-- npu="910b" id1 -->
- <term>Atlas A2 training products</term>
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3 training products</term>
<!-- end id2 -->
<!-- npu="950" id3 -->
- <term>Ascend 950DT products</term>
<!-- end id3 -->
