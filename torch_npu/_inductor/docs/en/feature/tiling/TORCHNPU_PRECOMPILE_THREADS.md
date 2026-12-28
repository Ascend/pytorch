# TORCHNPU_PRECOMPILE_THREADS

## Function

Controls the number of threads for multi-threaded compilation. The default value is max(os.cpu_count() // max(TORCHINDUCTOR_COMPILE_THREADS, 2), 32), which is related to the number of community compile processes and is not less than 32. When the value is greater than 1, concurrent compilation is used.

## Configuration Example

```shell
export TORCHNPU_PRECOMPILE_THREADS=32
```

## Constraints

None

## Supported Models

- <term>Atlas A2 inference products</term>
- <term>Atlas A3 inference products</term>
- <term>Ascend 950PR&950DT products</term>
