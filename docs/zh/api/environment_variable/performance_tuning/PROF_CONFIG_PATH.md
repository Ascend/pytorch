# PROF\_CONFIG\_PATH

## 功能描述

在TorchNPU训练场景中，通过此环境变量可指定TorchNPU Profiler动态采集功能读取的`profiler_config.json`配置文件所在目录。默认未配置。训练脚本中也可以通过`dynamic_profile.init()`指定配置文件所在目录。

## 配置示例

```bash
export PROF_CONFIG_PATH="/path/to/profiler_config_path"
```

- 配置该环境变量后启动训练，dynamic\_profile会在profiler\_config\_path下自动创建模板文件profiler\_config.json，用户可基于模板文件自定义修改配置项。
- PROF\_CONFIG\_PATH指定的路径可自定义（要求有读写权限），路径格式仅支持由字母、数字和下划线组成的字符串，不支持软链接，例如`/home/xxx/profiler_config_path`。
- dynamic\_profile采集功能及profiler\_config.json文件的详细介绍请参见“[dynamic\_profile动态采集](https://gitcode.com/Ascend/pytorch/blob/master/docs/zh/developer_notes/ascend_pytorch_profiler_user_guide.md#%E9%87%87%E9%9B%86%E5%B9%B6%E8%A7%A3%E6%9E%90%E6%80%A7%E8%83%BD%E6%95%B0%E6%8D%AEdynamic_profile)”。

## 使用约束

- 脚本不手动添加代码的情况下，此环境变量适用于TorchNPU训练场景。
- 脚本内添加dynamic\_profile模块后，此环境变量可以在非训练场景使用。例如：

    ```python
    # 加载dynamic_profile模块
    from torch_npu.profiler import dynamic_profile as dp
    # 指定Profiling配置文件所在目录
    dp.init("/path/to/profiler_config_path")
    #...
    for step in steps:
        train_one_step()
        # 划分step
        dp.step()
    ```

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
<!-- npu="950" id4 -->
- <term>Ascend 950DT系列产品</term>
<!-- end id4 -->
