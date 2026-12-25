# Common Reference

This document describes the schema rules, common APIs, and common macro definitions in PyTorch operator adaptation, explains how to handle operators that do not meet the schema specification when compilation errors occur, and describes the functions and examples of common interfaces and macro definitions used in operator adaptation. It applies to developers who perform operator adaptation based on TorchNPU.

## PyTorch Schema Rules<a id="section001"></a>

For the official schema (operator description specification) guide, see the [PyTorch official ATen native README](https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/native/README.md).

Since PyTorch 2.1 uses the official torchgen for code generation, certain official generation specifications must be followed. Operators that do not meet the schema specification will cause compilation errors. The currently involved cases are:

- Functions whose names start with "new_", end with "_like", or have `tensor_options` in their parameters but no tensor input parameter must have a `CompositeExplicitAutograd` dispatch.

    ```yaml
    - func: empty_with_format(int[] size, *, ScalarType? dtype=None, Layout? layout=None, Device? device=None, bool? pin_memory=None, int acl_format=2) -> Tensor
      dispatch:
        CompositeExplicitAutograd: empty_with_format
    ```

- Functions with "rand" or "dropout" in their names, or those with a generator parameter, must have the `nondeterministic_seeded` tag.

    ```yaml
    - func: dropout_with_byte_mask(Tensor self, float p, bool train) -> Tensor
      tags: nondeterministic_seeded
    ```

## Common APIs for Operator Adaptation<a id="section002"></a>

For the basic operator operation interfaces of TorchNPU, see the [OpPreparation.h header file](https://gitcode.com/Ascend/pytorch/blob/master/torch_npu/csrc/framework/utils/OpPreparation.h). Common interfaces are as follows:

- **`at_npu::native::OpPreparation::apply_tensor`**  
   - Function: Creates an output tensor with the same attributes (device, data type, format) as the input tensor, suitable for output initialization of most operators.  
   - Parameters: rois is the input tensor that provides the device, data type, and format, and output_size is the required output shape, where the size of each dimension must be a non-negative integer.
   - Example:  

     ```cpp
     at::Tensor result = at_npu::native::OpPreparation::apply_tensor(rois, output_size);
     ```

- **`at_npu::native::OpPreparation::apply_tensor_without_format`**  
   - Function: Creates an output tensor according to the specified shape and tensor options.
   - Parameters: `output_size` is the expected output shape, and `input.options()` provides tensor options such as the data type and device.
   - Example:  

     ```cpp
     at::Tensor result = at_npu::native::OpPreparation::apply_tensor_without_format(output_size, input.options());
     ```

- **`at_npu::native::OpPreparation::check_tensor`**  
   - Function: Checks the memory overlap between the input and output, as well as the device, data type, and shape of the output. An error is thrown when the output is not on the NPU or the data type does not match the expected value. When the output shape does not match, independent output tensors that meet the adjustment conditions are adjusted to the expected shape, while in-place outputs report an error.
   - Parameters: In the example, `{self}` is the input tensor list, the first `out` is the output tensor to be checked, and the second `out` provides the expected data type. Therefore, this example does not check whether the data type of the output matches that of the input. `output_size` is the expected output shape.
   - Example:  

     ```cpp
     at_npu::native::OpPreparation::check_tensor({self}, out, out, output_size);
     ```

- **`copy_scalar_to_device`**  
   - Function: Copies a scalar value from the host (CPU) to the device (NPU), ensuring that the scalar data can be correctly used in NPU computations and resolving cross-device data access issues.  
   - Example (reference logic):

     ```cpp
     at::Scalar scalar = 2.0f;
     at::Tensor device_scalar = at_npu::native::OpPreparation::copy_scalar_to_device(scalar, input.scalar_type(), input.device());
     ```

- **`binary_op_check`**  
   - Function: Checks whether the two input tensors of a binary operator meet the operation conditions (for example, device consistency and data type compatibility), identifies invalid inputs in advance, and throws an exception.  
   - Example (reference logic):  

     ```cpp
     at_npu::native::OpPreparation::binary_op_check(output, input1, input2, true);
     // Ensure that input1 and input2 meet the requirements of the add operator in terms of device, data type, and so on
     ```

## Common Macro Definitions for Operator Adaptation<a id="section003"></a>

For operator adaptation macro definition interfaces, see the [op_api_common.h macro definition header file](https://gitcode.com/Ascend/op-plugin/blob/master/op_plugin/utils/op_api_common.h). Common macro definitions are as follows:

- **`DO_COMPATIBILITY`**  
   - Function: Used for operator compatibility handling. When the native NPU operator is unavailable, it automatically degrades to an alternative implementation (such as the CPU version), ensuring functional compatibility across different environments.  
   - Example:  

     ```cpp
     DO_COMPATIBILITY(aclnnForeachTan, at::native::foreach_tensor_tan_slow_(self));
     ```

- **`EXEC_NPU_CMD`**  
   - Function: Encapsulates the underlying ACLNN operator invocation.
   - Parameters: The first parameter is the entry name of the ACLNN operator. Subsequent parameters are passed in according to the operator interface order. The example passes the input tensor list, scalar, and output tensor list in sequence.
   - Example:  

     ```cpp
     EXEC_NPU_CMD(aclnnForeachAddScalarV2, temp_tensors1, scalar_, temp_result);
     ```

- **`OPS_ERROR`**  
   - Function: Generates exception information with error codes, used for parameter validation or runtime error prompts, improving error location accuracy.  
   - Example:  

     ```cpp
     TORCH_CHECK(!src.is_sparse(), "add(sparse, dense) is not supported. Use add(dense, sparse) instead.", OPS_ERROR(ErrCode::VALUE));
     ```

- **`VERSION_BETWEEN`**  
   - Function: Performs conditional compilation based on the NPU version range, taking effect only within the specified version interval, adapting to feature differences across hardware versions (combined with CMake version judgment logic).  
   - Example (reference logic):

     ```cpp
     #if VERSION_BETWEEN(V2R1, VERSION_NEWEST)
     // Code that takes effect in specific versions
     #endif
     ```

- **`TORCH_NPU_FLOP_COUNT`**
   - Function: Counts the floating-point operations (FLOPs) of an operator, used for performance analysis and optimization.  
   - Example (reference logic):

     ```cpp
     TORCH_NPU_FLOP_COUNT(FlopCounter::mm_flop, input, weight_t);
     ```
