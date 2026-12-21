# 常见参考

本文档介绍PyTorch算子适配中的schema规则、常见API与常见宏定义，说明未满足schema规范的算子在编译报错时的处理方式，以及算子适配常用接口和宏定义的功能与示例，适用于基于TorchNPU进行算子适配的开发人员。

## PyTorch schema规则<a id="section001"></a>

官方schema（算子描述规范）指导可参见[PyTorch官方ATen native README](https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/native/README.md)。

由于PyTorch 2.1版本使用官方的torchgen进行代码生成，因此要遵循官方的一些生成规范，未满足schema规范的算子会在编译时报错。当前涉及到的有：

- 函数名以`new_`开头、`_like`结尾或入参中带有`tensor_options`但又没tensor入参的，需要有`CompositeExplicitAutograd`的dispatch。

    ```yaml
    - func: empty_with_format(int[] size, *, ScalarType? dtype=None, Layout? layout=None, Device? device=None, bool? pin_memory=None, int acl_format=2) -> Tensor
      dispatch:
        CompositeExplicitAutograd: empty_with_format
    ```

- 函数名中带有“rand”、带有“dropout”、或者入参带有generator的，需要有nondeterministic_seeded的tag。

    ```yaml
    - func: dropout_with_byte_mask(Tensor self, float p, bool train) -> Tensor
      tags: nondeterministic_seeded
    ```

## 算子适配常见API<a id="section002"></a>

TorchNPU算子操作基础接口可参见[OpPreparation.h接口头文件](https://gitcode.com/Ascend/pytorch/blob/master/torch_npu/csrc/framework/utils/OpPreparation.h)。常见接口如下：

- **`at_npu::native::OpPreparation::apply_tensor`**  
   - 功能：创建与输入张量属性（设备、数据类型、格式）一致的输出张量，适用于大多数算子的输出初始化。
   - 参数：rois是提供设备、数据类型和格式的输入张量，output_size是所需输出形状，各维大小须为非负整数。
   - 示例：  

     ```cpp
     at::Tensor result = at_npu::native::OpPreparation::apply_tensor(rois, output_size);
     ```

- **`at_npu::native::OpPreparation::apply_tensor_without_format`**  
   - 功能：按指定的形状和张量选项创建输出张量。
   - 参数：`output_size`为期望输出形状，`input.options()`提供数据类型、设备等张量选项。
   - 示例：  

     ```cpp
     at::Tensor result = at_npu::native::OpPreparation::apply_tensor_without_format(output_size, input.options());
     ```

- **`at_npu::native::OpPreparation::check_tensor`**  
   - 功能：检查输入和输出的内存重叠，以及输出的设备、数据类型和形状。输出不在NPU上或数据类型与期望值不符时抛出错误。输出形状不符时，符合调整条件的独立输出张量会被调整为期望形状，原地输出会报错。
   - 参数：示例中的`{self}`是输入张量列表，第一个`out`是待检查的输出张量，第二个`out`提供期望数据类型，因此本例不会检查输出与输入的数据类型是否一致，`output_size`是期望输出形状。
   - 示例：  

     ```cpp
     at_npu::native::OpPreparation::check_tensor({self}, out, out, output_size);
     ```

- **`copy_scalar_to_device`**  
   - 功能：将主机（CPU）上的标量值复制到设备（NPU），确保标量数据能在NPU计算中正确使用，解决跨设备数据访问问题。  
   - 示例（参考逻辑）：

     ```cpp
     at::Scalar scalar = 2.0f;
     at::Tensor device_scalar = at_npu::native::OpPreparation::copy_scalar_to_device(scalar, input.scalar_type(), input.device());
     ```

- **`binary_op_check`**  
   - 功能：校验二元算子的两个输入张量是否满足运算条件（如设备一致性、数据类型兼容性等），提前发现不合法输入并抛出异常。  
   - 示例（参考逻辑）：

     ```cpp
     at_npu::native::OpPreparation::binary_op_check(output, input1, input2, true);
     // 确保input1和input2在设备、数据类型等方面符合add算子的要求
     ```

## 算子适配常见宏定义<a id="section003"></a>

算子适配宏定义接口可参见[op_api_common.h宏定义头文件](https://gitcode.com/Ascend/op-plugin/blob/master/op_plugin/utils/op_api_common.h)。常见宏定义如下：

- **`DO_COMPATIBILITY`**  
   - 功能：用于算子兼容性处理，当NPU原生算子不可用时自动降级为备选实现（如CPU版本），确保不同环境下的功能兼容性。  
   - 示例：  

     ```cpp
     DO_COMPATIBILITY(aclnnForeachTan, at::native::foreach_tensor_tan_slow_(self));
     ```

- **`EXEC_NPU_CMD`**  
   - 功能：封装底层ACLNN算子调用。
   - 参数：第一个参数是ACLNN算子入口名。后续参数按该算子接口顺序传入，示例依次传入输入张量列表、标量和输出张量列表。
   - 示例：  

     ```cpp
     EXEC_NPU_CMD(aclnnForeachAddScalarV2, temp_tensors1, scalar_, temp_result);
     ```

- **`OPS_ERROR`**  
   - 功能：生成带错误码的异常信息，用于参数校验或运行时错误提示，提升错误定位精度。  
   - 示例：  

     ```cpp
     TORCH_CHECK(!src.is_sparse(), "add(sparse, dense) is not supported. Use add(dense, sparse) instead.", OPS_ERROR(ErrCode::VALUE));
     ```

- **`VERSION_BETWEEN`**  
   - 功能：根据NPU版本范围进行条件编译，仅在指定版本区间内生效，适配不同硬件版本特性差异（结合CMake版本判断逻辑）。  
   - 示例（参考逻辑）：

     ```cpp
     #if VERSION_BETWEEN(V2R1, VERSION_NEWEST)
     // 特定版本生效的代码
     #endif
     ```

- **`TORCH_NPU_FLOP_COUNT`**
   - 功能：统计算子的浮点运算次数（FLOPs），用于性能分析和优化。  
   - 示例（参考逻辑）：

     ```cpp
     TORCH_NPU_FLOP_COUNT(FlopCounter::mm_flop, input, weight_t);
     ```
