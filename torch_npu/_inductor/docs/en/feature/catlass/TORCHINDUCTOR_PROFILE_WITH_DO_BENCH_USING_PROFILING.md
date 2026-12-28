# TORCHINDUCTOR_PROFILE_WITH_DO_BENCH_USING_PROFILING (same as the community)

## Function Description

This environment variable stays consistent with the overall profiling environment variables of inductor. It manages whether profiling is used during the autotune process.

"0" disables profiling, and "1" enables profiling.

The default configuration is TORCHINDUCTOR_PROFILE_WITH_DO_BENCH_USING_PROFILING="0".

## Configuration Example

Enable profiling during the autotune process:

```shell
export TORCHINDUCTOR_PROFILE_WITH_DO_BENCH_USING_PROFILING="1"
```

Disable profiling during the autotune process:

```shell
export TORCHINDUCTOR_PROFILE_WITH_DO_BENCH_USING_PROFILING="0"
```

## Usage Constraints

None

## Supported Models

<term>Ascend 950PR&950DT products</term>
