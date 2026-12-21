# TORCH\_ACL\_INIT\_CONFIG\_PATH

## 功能描述

通过此环境变量可指定`aclInit`初始化配置文件的路径，用于在NPU初始化阶段传入自定义ACL JSON配置，替代默认的`acl_default.json`或`acl.json`。

- 配置为有效文件路径时：使用用户指定的配置文件进行ACL初始化。
- 未配置或路径无效时：使用默认配置文件（CANN >= 8.3.RC1使用`acl_default.json`，否则使用`acl.json`）。

此环境变量默认不配置。

## 配置示例

```bash
export TORCH_ACL_INIT_CONFIG_PATH=/path/to/custom_acl.json
```

### acl_default.json特殊说明

配套CANN >= 8.3.RC1之后，默认配置文件`acl_default.json`包含`defaultDevice`配置：

```json
{
    "dump": {"dump_scene": "lite_exception"},
    "defaultDevice": {"default_device": "0"}
}
```

`dump`是CANN的转储配置对象。示例将字符串`dump_scene`设为`lite_exception`，用于开启异常算子的简易转储。

`defaultDevice`是默认设备配置对象。示例将`default_device`设为字符串`"0"`，表示按需延迟执行`set_device`时使用设备0。

用户自定义配置文件时：

- **CANN >= 8.3.RC1**：用户配置文件必须包含`"defaultDevice": {"default_device": "0"}`，否则会报错。
- **CANN < 8.3.RC1**：用户配置文件不应包含`defaultDevice`，否则会报错。

支持的详细配置请参见《CANN Runtime运行时API》中的“[aclInit](https://gitcode.com/cann/runtime/blob/9.2.0/docs/zh/api_ref/02_initialization_and_deinitialization.md#aclinit)”章节。

## 使用约束

- 此环境变量必须在NPU初始化之前设置，否则不生效。
- 配置的路径必须有效，配置文件必须为合法JSON格式。

## 支持的型号

<!-- npu="910" id1 -->
- <term>Atlas训练系列产品</term>
<!-- end id1 -->
<!-- npu="910b" id2 -->
- <term>Atlas A2训练系列产品</term>
<!-- end id2 -->
<!-- npu="A3" id3 -->
- <term>Atlas A3训练系列产品</term>
<!-- end id3 -->
<!-- npu="310p" id4 -->
- <term>Atlas推理系列产品</term>
<!-- end id4 -->
