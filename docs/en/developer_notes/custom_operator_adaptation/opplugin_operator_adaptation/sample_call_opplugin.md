# Calling Example

After completing the development of the adaptation plugin for the PyTorch framework, you can call Ascend C custom operators from the PyTorch framework. The following uses the custom `npu_add_custom` operator as an example to describe the operator adaptation development process under the PyTorch 2.7.1 framework.

## Preparation Before Adaptation

1. Install PyTorch and TorchNPU. For details, see [Building from Source](../../../installation_guide/references/building_from_source.md).
2. Before adaptation, run the following commands to pull the code of the corresponding branch from the TorchNPU repository and enter the OpPlugin directory.

    ```bash
    git clone --branch v2.7.1 --recursive https://gitcode.com/Ascend/pytorch.git
    cd pytorch/third_party/op-plugin
    ```

3. Before adapting the framework operator, ensure that CANN already has the corresponding operator implementation. For details, see the [CANN Operator Library](https://gitcode.com/cann/docs/blob/9.3.0/docs/en/ops-lib/0_README.md).

    > [!NOTE]
    >
    > The CANN operator corresponding to this example is `aclnnAdd`. For details, see the "[NN Operator Interface](https://gitcode.com/cann/ops-math/blob/9.3.0/math/add/docs/aclnnAdd&aclnnInplaceAdd.md)" section in the CANN Operator Library.

## Adaptation Development

1. Configure the YAML file for the custom operator.
   1. Run the following command to open the `op_plugin_functions.yaml` file for operator YAML configuration.

        ```yaml
        vi op_plugin/config/op_plugin_functions.yaml
        ```

        Copy the following information to the `custom` node in `op_plugin_functions.yaml`.

        ```yaml
        - func: npu_add_custom(Tensor x, Tensor y, *, Scalar alpha=1) -> Tensor
          op_api: v2.7
        - func: npu_add_custom_backward(Tensor grad, Scalar alpha) -> (Tensor, Tensor)
          op_api: v2.7
        ```

        The copied sample code is as follows:

        ```yaml
        custom: 
          - func: npu_add_custom(Tensor x, Tensor y, *, Scalar alpha=1) -> Tensor
            op_api: v2.7
          - func: npu_add_custom_backward(Tensor grad, Scalar alpha) -> (Tensor, Tensor)
            op_api: v2.7
        ```

   2. Open the `derivatives.yaml` file to register and bind the forward and backward passes of the custom operator.

        ```yaml
        vi op_plugin/config/derivatives.yaml
        ```

        Copy the following information into the `backward` node of the `derivatives.yaml` file.

        ```yaml
        - name: npu_add_custom(Tensor x, Tensor y, *, Scalar alpha=1) -> Tensor
          x, y: npu_add_custom_backward(grad, alpha)
          version: v2.7
        ```

        The copied sample code is as follows:

        ```yaml
        backward: 
        - name: npu_add_custom(Tensor x, Tensor y, *, Scalar alpha=1) -> Tensor
          x, y: npu_add_custom_backward(grad, alpha)
          version: v2.7
        ```

2. The forward interface can be adapted in either a structured or general way. Both methods require implementing the backward interface described below. To simplify the example, the two input tensors must have the same shape. The forward adaptation methods are as follows:
   - Perform structured operator adaptation in `op_plugin_functions.yaml`.

      > [!NOTE]  
      > `npu_add_custom` is a forward interface. Since the corresponding adaptation code has a simple structure, you can use structured adaptation to automatically generate the adaptation code.

        ```yaml
        custom: 
          - func: npu_add_custom(Tensor x, Tensor y, *, Scalar alpha=1) -> Tensor
            op_api: v2.7
            gen_opapi:
              out:
                size: x
                dtype: x
              exec: aclnnAdd, x, y, alpha, out
          - func: npu_add_custom_backward(Tensor grad, Scalar alpha) -> (Tensor, Tensor)
            op_api: v2.7
        ```

   - General operator adaptation.
      1. In the `op_plugin/ops/opapi` directory, create the `AddCustomKernelNpuOpApi.cpp` file and implement the main operator adaptation functions `npu_add_custom` and `npu_add_custom_backward`. The core logic is to call the `EXEC_NPU_CMD` interface to compute the output results. The first argument of `EXEC_NPU_CMD` follows the format `aclnn+Optype` (the operator type), and the subsequent arguments are the inputs and outputs. The backward interface computes the gradient of the second input based on alpha.

          ```bash
          vi op_plugin/ops/opapi/AddCustomKernelNpuOpApi.cpp
          ```

      2. After completing the operator adaptation, when structured adaptation is selected, retain the backward interface and the required header files and namespace in `AddCustomKernelNpuOpApi.cpp`; the forward interface is generated from code. The complete file is as follows:

          ```cpp
          #include <ATen/ops/mul.h>
          #include "op_plugin/OpApiInterface.h"
          #include "op_plugin/utils/op_api_common.h"
          
          namespace op_api { 
          using npu_preparation = at_npu::native::OpPreparation;
          
          // Forward interface
          at::Tensor npu_add_custom(const at::Tensor& x, const at::Tensor& y, const at::Scalar &alpha)
          { 
              // Construct the output tensor 
              at::Tensor result = npu_preparation::apply_tensor_without_format(x);
              // Compute the output result
              // Call the EXEC_NPU_CMD interface to complete the computation of the output result
              // The first input parameter format is aclnn+Optype, and the following parameters are the inputs and outputs respectively
              EXEC_NPU_CMD(aclnnAdd, x, y, alpha, result); 
              return result;
          }
          
          // Backward interface
          std::tuple<at::Tensor, at::Tensor> npu_add_custom_backward(const at::Tensor& grad, const at::Scalar& alpha)
          {
              return {grad, at::mul(grad, alpha)};
          }
          }  // namespace op_api
          ```

3. Implement auxiliary operator adaptation.

   1. Add the operator interface documentation in the following file.

      In `codegen/templates/_op_plugin_docs.py`, add the following content:

      ```python
      _add_torch_npu_docstr(
          "npu_add_custom",
          """
      torch_npu.npu_add_custom(x, y, *, alpha=1) -> Tensor

      Function description
      Performs a custom addition operation on two tensors, supporting coefficient scaling of the second input tensor before adding. Supports FakeTensor mode.

      Parameters
      x (Tensor) - The first input tensor.
      y (Tensor) - The second input tensor, whose shape must be the same as that of x.
      alpha (float, default value is 1) - The scaling coefficient applied to y, computed as x + alpha * y.

      Example
      >>> x = torch.tensor([1.0, 2.0, 3.0]).npu()
      >>> y = torch.tensor([4.0, 5.0, 6.0]).npu()
      >>> result = torch_npu.npu_add_custom(x, y, alpha=0.5)
      >>> result
      tensor([3.0, 4.5, 6.0], device='npu:0')
      """
      )
      ```

   2. The public interfaces must be configured in the following documents.

      - Add the following entry to `test/allowlist_for_publicAPI.json`:

          ```json
          {
          "torch_npu": 
            {
              "v2.7": ["npu_add_custom", "npu_add_custom_backward"]
            }
          }
          ```

      - Add the following entry to `test/core_tests/torch_npu_OpApi_schema_all.json`:

          ```json
          {
            "op_api: torch_npu.npu_add_custom(*args, **kwargs)": {
              "version": ["v2.7"]
            },
            "func: npu_add_custom(Tensor x, Tensor y, *, Scalar alpha=1) -> Tensor": {
              "version": ["v2.7"]
            },
            "op_api: torch_npu.npu_add_custom_backward(*args, **kwargs)": {
              "version": ["v2.7"]
            },
            "func: npu_add_custom_backward(Tensor grad, Scalar alpha) -> (Tensor, Tensor)": {
              "version": ["v2.7"]
            }
          }
          ```

   3. Register the meta implementation of the operator interface in the following file.

      Add the following entry to `op_plugin/python/meta/_meta_registrations.py`:

        ```python
        @impl(m, "npu_add_custom")
        def npu_add_custom_meta(x, y, *, alpha=1):
            # Simulate the computation logic of the custom addition, used in FakeTensor mode
            output = x + alpha * y
            return torch.empty_like(output, dtype=x.dtype)
        ```

## Compilation and Verification

1. Compile and install the TorchNPU plugin. It is recommended to compile in a container scenario. For details, see "Method 1 (Recommended): Container Scenario" in [Building from Source](../../../installation_guide/references/building_from_source.md).

2. After the preceding development process is complete, run the developer test script to verify that the basic functions work normally.

   1. In the `test/test_custom_ops` directory, create the developer test file `test_npu_add_custom.py` and add the following content:

      ```python
      import torch
      import torch_npu
      from torch_npu.testing.testcase import TestCase, run_tests

      torch.npu.config.allow_internal_format = False
      torch.npu.set_compile_mode(jit_compile=False)

      class TestCustomAdd(TestCase):

          def test_add_custom(self):
              length = [8, 2048]
              x = torch.rand(length, device='cpu', dtype=torch.float16)
              y = torch.rand(length, device='cpu', dtype=torch.float16)

              output = torch_npu.npu_add_custom(x.npu(), y.npu()).cpu()
              self.assertRtolEqual(output, x + y)

          def test_add_custom_backward(self):
              length = [8, 2048]
              alpha = 0.5
              grad_output = torch.rand(length, device='cpu', dtype=torch.float16)
              x_grad, y_grad = torch_npu.npu_add_custom_backward(grad_output.npu(), alpha)
              self.assertRtolEqual(x_grad.cpu(), grad_output)
              self.assertRtolEqual(y_grad.cpu(), alpha * grad_output)

      if __name__ == "__main__":
         run_tests()
       ```

   2. Run the following command to verify that the new operator functions correctly:
      > [!CAUTION]  
      >
      > Run this script from the `pytorch/third_party/op-plugin` directory entered before adaptation. Avoid using the root directory of the TorchNPU repository as the Python working directory. Otherwise, an error may occur indicating that `torch_npu._C` cannot be found.

      ```bash
      python test/test_custom_ops/test_npu_add_custom.py -v
      ```

      The following printed output indicates successful execution:

      ```output
      test_add_custom (__main__.TestCustomAdd) ... ok
      test_add_custom_backward (__main__.TestCustomAdd) ... ok

      ----------------------------------------------------------------------
      Ran 2 test in 1.199s

      OK
      ```
