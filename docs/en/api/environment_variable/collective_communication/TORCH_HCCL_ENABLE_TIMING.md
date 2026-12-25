# TORCH\_HCCL\_ENABLE\_TIMING

## Function Description

When using HCCL as the communication backend, this environment variable controls whether to enable NPU timing events for the execution duration of communication operations on the compute device.

- 0: Does not enable timing events through this variable.
- 1: Enables timing events, which are used to generate the `duration_ms` field in FR records when the operation is completed and the related information is available.

Default value: 0.

> [!NOTE]
>
> Enabling `TORCH_HCCL_DESYNC_DEBUG` also enables timing. Therefore, this variable being 0 does not mean that timing is disabled in all configuration combinations.

## Configuration Example

```bash
# Enable the flight recorder and set the buffer capacity to 2000 records.
export TORCH_FR_BUFFER_SIZE=2000
# Enable NPU timing events for communication operations so that duration_ms is generated in the records.
export TORCH_HCCL_ENABLE_TIMING=1
```

## Usage Constraints

- This variable should be set before submitting communication operations. You are advised to configure it uniformly before starting the training process.
- When timing is not enabled, information such as communication operations, tensor shapes, and states can still be recorded. When the duration cannot be calculated, `duration_ms` may not exist, and a missing value should not be treated as 0.
- When an operation is not completed, records are not archived, or related events are unavailable, some records may not contain the `duration_ms` field even if timing is enabled.
- This variable does not enable the FR buffer, heartbeat monitoring, or automatic dumping. For the complete usage, see [Flight Recorder](../../../developer_notes/fault_diagnosis/flight_recorder.md).

## Supported Products

<!-- npu="910" id1 -->
- <term>Atlas training products</term>
<!-- end id1 -->
<!-- npu="910b" id2 -->
- <term>Atlas A2 training products</term>
<!-- end id2 -->
<!-- npu="A3" id3 -->
- <term>Atlas A3 training products</term>
<!-- end id3 -->
<!-- npu="950" id4 -->
- <term>Ascend 950DT products</term>
<!-- end id4 -->
