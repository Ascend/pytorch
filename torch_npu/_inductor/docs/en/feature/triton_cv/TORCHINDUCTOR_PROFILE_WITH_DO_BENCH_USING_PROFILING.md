# TORCHINDUCTOR_PROFILE_WITH_DO_BENCH_USING_PROFILING (same as community)

## Function Description

This environment variable is consistent with the overall profiling environment variable of inductor. It manages whether profiling is used during the autotune process.

"0" means profiling is not used, and "1" means profiling is used.

The default configuration is TORCHINDUCTOR_PROFILE_WITH_DO_BENCH_USING_PROFILING="0".

## Configuration Example

Enable profiling during the autotune process

```shell
export TORCHINDUCTOR_PROFILE_WITH_DO_BENCH_USING_PROFILING="1"
```

Disable profiling during the autotune process

```shell
export TORCHINDUCTOR_PROFILE_WITH_DO_BENCH_USING_PROFILING="0"
```

## Constraints

None

## Supported Models

<term>Ascend 950DT products</term>
