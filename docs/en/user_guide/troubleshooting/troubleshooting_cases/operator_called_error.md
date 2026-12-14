# Operator Invocation Error

## Symptom

Keyword "**Cannot find bin of op ...**"

```output
Traceback (most recent call last):
  File "/home/HwHiAiUser/workspace/qwen2.5-Math-deepseek-R1.py", line 38, in <module>
    generated_ids = model.generate(
  File "/home/HwHiAiUser/.local/lib/python3.10/site-packages/torch/utils/_contextlib.py", line 115, in decorate_context
    return func(*args, **kwargs)
  File "/home/HwHiAiUser/.local/lib/python3.10/site-packages/transformers/generation/utils.py", line 1575, in generate
    result = self._sample(
  File "/home/HwHiAiUser/.local/lib/python3.10/site-packages/transformers/generation/utils.py", line 2690, in _sample
    model_kwargs["cache_position"] = torch.arange(cur_len, device=input_ids.device)
RuntimeError: call aclnnArange failed, detail:EZ9999: Inner Error!
EZ9999: [PID: 775] 2025-02-16-12:18:25.258.321 Cannot find bin of op Range, integral key 0/1/|int64/ND/int64/ND/int64/ND/int64/ND/.
        TraceBack (most recent call last):
       Cannot find binary for op Range.
       Kernel GetWorkspace failed. opType: 9
       ArangeAiCore ADD_TO_LAUNCHER_LIST_AICORE failed.
[ERROR] 2025-02-16-12:18:25 (PID:775, Device:0, RankID:-1) ERR01100 OPS call acl api failed
```

## Cause Analysis

An error is reported when calling an operator, and error code "ERR01100" is printed. Possible causes:

- The matching Kernels or ops package is not installed.
- No matching operator binary file is found.

## Solution

1. Check whether the matching Kernels or ops package is installed.
2. Check whether the input data types of the operator are supported. If not, use a supported data type. For details, see the "[Specification Introduction](https://gitcode.com/cann/docs/blob/9.2.0/docs/zh/ops-lib/ascendIR_spec_intro.md)" section in *CANN Operator Library*.
