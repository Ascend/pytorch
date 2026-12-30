# libtorch_triton_ascend

## Environment Constraints

1) **torch_npu and CANN environment**

This sample depends on the torch_npu runtime environment. It is recommended to use torch_npu 26.1.0 with the matching CANN 9.1.0 version.

2) **triton-ascend >= 3.2.2**

Get the latest whl package at https://github.com/triton-lang/triton-ascend/releases, or pull the [source](https://github.com/triton-lang/triton-ascend/tree/release/3.2.2-dev) and compile it, which depends on the PR https://github.com/triton-lang/triton-ascend/pull/246

3) **pybind11**

```bash
pip install pybind11
```

## Run the Demo

demo.cpp contains three examples:

1. **Add Kernel (explicit grid)** - A vector addition kernel using an explicit grid, demonstrating the most basic Triton kernel call method
2. **Add Kernel (C++ lambda grid)** - Computes the grid with a C++ lambda function, similar to Triton's `lambda meta`, fully resolved on the C++ side without Python
3. **LayerNorm Kernel** - A LayerNorm operator example, demonstrating more complex kernel parameter passing and computation

Run workflow:

1) generate libtriton_runtime.so

```bash
cd triton_runtime
bash build.sh
cd ..
```

2) run demo

```bash
bash examples/run_demo.sh
```

3) expected output

```text
...
=== LayerNorm Kernel ===
[KernelRegistry] 'layer_norm_kernel': def layer_norm_kernel(output_ptr, input_ptr, weight_ptr, bias_ptr, n_rows: [constexpr], n_cols: [constexpr], stride, eps, BLOCK_SIZE: [constexpr])
C++ BLOCK_SIZE: 512
C++ triton  out[0,:5]:  0.1781
-1.6806
-1.2184
-0.3596
-0.9843
[ npuFloatType{5} ]
C++ torch   ref[0,:5]:  0.1781
-1.6806
-1.2184
-0.3596
-0.9843
[ npuFloatType{5} ]
C++: max diff: 7.15256e-07
C++: match: YES
  registered: layer_norm_kernel
  registered: add_kernel
```

4) enable the environment variable to view detailed logs

```bash
export LOG_TORCH_TRITON_RUNTIME=1
```

## FAQ

1) **Compilation error unsupported relocation, no libpython\*.so in the Python environment**

This sample links `libpython*.so`, which requires the shared library to exist in the Python installation directory (that is, CPython must be compiled with `--enable-shared` enabled).

Check method:

```bash
ls $(python3 -c "import sysconfig; print(sysconfig.get_config_var('LIBDIR'))")/libpython*.so
```

If the `libpython*.so` for the current Python version cannot be found, or only the `libpython*.a` static library exists, a compilation error may occur.

Fix method: Use `apt install -y python3-dev` to install the python-dev package, or use Conda to create a Python environment.
