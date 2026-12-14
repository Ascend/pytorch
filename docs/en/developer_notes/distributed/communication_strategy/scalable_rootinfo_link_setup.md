# Scalable RootInfo Hierarchical Link Setup

## Introduction

As the distributed cluster scale grows, the number of ranks in an HCCL communicator also increases. In the traditional RootInfo link setup method, a single root handles the information negotiation required for communicator initialization. The processing pressure on a single root increases with the communicator scale, which may become a link setup performance bottleneck for large-scale clusters.

Scalable RootInfo uses a hierarchical link setup method that divides the ranks in a communicator into multiple groups consecutively and evenly, with multiple roots jointly completing information negotiation. This reduces the number of ranks handled by a single root and improves the link setup efficiency of large-scale communicators.

The Scalable RootInfo feature is enabled by default when the usage conditions are met, and the maximum number of ranks that each root is expected to manage is 128 by default. Set `TORCH_HCCL_RANKS_PER_ROOT=-1` to disable the feature and keep the original RootInfo link setup behavior.

## Application Scenarios

When single-root negotiation becomes the performance bottleneck of communicator initialization in a large-scale cluster, you can use Scalable RootInfo hierarchical link setup to reduce the number of ranks handled by a single root.

This feature applies to the default global ProcessGroup and non-global ProcessGroups created via `torch.distributed.new_group`. The group size is calculated based on the number of ranks in the current ProcessGroup rather than the global world size.

## Usage Guide

Control Scalable RootInfo through the environment variable `TORCH_HCCL_RANKS_PER_ROOT` and configure the maximum number of ranks that each root is expected to manage. The default value of this environment variable is "128", and the value can be "-1" or a decimal integer from 1 to 4294967295. If it is not set, the default value is used; if it is set to "-1", hierarchical link setup is disabled.

For a complete description of the environment variable, see the "[TORCH\_HCCL\_RANKS\_PER\_ROOT](../../../api/environment_variable/collective_communication/TORCH_HCCL_RANKS_PER_ROOT.md)" section in Environment Variables.

On devices that support Scalable RootInfo, when the HCCL hierarchical interfaces are complete and the configured value is positive, assume the current ProcessGroup contains N ranks and `TORCH_HCCL_RANKS_PER_ROOT` is R:

- When N is not greater than R, the original single-RootInfo path continues to be used.
- When N is greater than R, the number of roots K is `ceil(N / R)`, and the Scalable RootInfo path is entered.
- The N ranks are divided into K groups consecutively and evenly. The number of ranks in each group differs by at most 1, and the first local rank of each group acts as the root.

## Usage Examples

Set the number of ranks that each root is expected to manage to 128. When the usage conditions are met and the number of ranks in the current ProcessGroup is greater than 128, Scalable RootInfo is used:

```bash
export TORCH_HCCL_RANKS_PER_ROOT=128
```

For example, when a communicator contains 8 ranks and R is 2, K is 4, the root local ranks are 0, 2, 4, and 6 respectively, and each root manages 2 ranks. When a communicator contains 8 ranks and R is 3, K is 3, the three groups contain 3, 3, and 2 ranks respectively, and the root local ranks are 0, 3, and 6 respectively.

To disable Scalable RootInfo, run:

```bash
export TORCH_HCCL_RANKS_PER_ROOT=-1
```

The old switch `ROOTINFO_SCALABLE_ENABLE` is no longer read. After the upgrade, jobs that need to keep the original RootInfo link setup behavior should explicitly set `TORCH_HCCL_RANKS_PER_ROOT=-1`. `unset TORCH_HCCL_RANKS_PER_ROOT` only restores the default value 128 and cannot be used to disable the feature.

## Constraints

<!-- npu="950,A3,910b" id1 -->
- Models that support Scalable RootInfo include <term>Atlas A2 training products</term>, <term>Atlas A3 training products</term>, and <term>Ascend 950DT products</term>.
<!-- end id1 -->
- A CANN/HCCL version containing the `HcclGetRootInfoScalable` and `HcclCommInitRootInfoScalable` interfaces is required. If the HCCL library can be loaded normally but either interface is missing, the original RootInfo path is used; if the HCCL library fails to load or the hierarchical interface call fails, an error is reported and no automatic fallback occurs.
- This feature only affects the RootInfo link setup path and does not change the ranktable link setup behavior. When a valid `RANK_TABLE_FILE` is configured and the ranktable path is selected, the Scalable RootInfo path is not entered.
- This feature takes effect only for DEFAULT-type HCCL communicators, and P2P communicators continue to use the original RootInfo path. DEFAULT indicates the communicator type and does not mean that the feature takes effect only for global ProcessGroups.
- The environment variables must be configured before starting distributed workers. Dynamically switching the feature switch within the same process is not supported.
- Scalable RootInfo only changes the communicator initialization method, not the way communication operators are called or the way communicators are cached and destroyed.
