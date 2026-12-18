# torch.backends

> [!NOTE]
>
> - 若API标注有“限制与说明”，表示该API在昇腾NPU上的支持度和原生版本存在差异，请务必查阅具体说明，以确保适配昇腾NPU平台。
> - 本支持清单的范围以[PyTorch社区文档](https://docs.pytorch.org/docs/2.16/)为准，社区文档中未列出的接口不在本清单范围内；已在社区文档中存在但未收录于本清单的API尚未验证，请谨慎使用，我们将在验证完成后更新文档。
> - 产品支持范围说明：文档中仅提供已验证的产品信息，未经过验证产品暂不纳入。
> - 目录下罗列的模块和原生文档一致，对于模块的相关说明请查看原生文档[LINK](https://docs.pytorch.org/docs/2.16/backends.html)。

<div style="border:1px solid #d1d5da;margin:10px 0;padding:16px 20px;background-color:#f3f4f5;border-radius:.25rem">
<div style="margin: 8px 0"><font size="5"><b>目录</b></font></div>

<!-- npu="910b,A3" id108 -->
- [torch.backends.cpu](#torchbackendscpu)
<!-- end id108 -->
- [torch.backends.cuda](#torchbackendscuda)
- [torch.backends.cudnn](#torchbackendscudnn)
- [torch.backends.mps](#torchbackendsmps)
- [torch.backends.mkl](#torchbackendsmkl)
- [torch.backends.mkldnn](#torchbackendsmkldnn)
- [torch.backends.openmp](#torchbackendsopenmp)
- [torch.backends.opt_einsum](#torchbackendsopt_einsum)

</div>

<div style="display:none;">

## &#8203;torch.backends

</div>

<!-- npu="910b,A3" id109 -->
## torch.backends.cpu

<!-- npu="910b,A3" id98 -->
### torch.backends.cpu.get_cpu_capability

<div style="margin-left: 2em">

**原生文档**：[torch.backends.cpu.get_cpu_capability](https://docs.pytorch.org/docs/2.16/backends.html#torch.backends.cpu.get_cpu_capability)

**产品支持情况**：
<!-- end id98 -->

<!-- npu="910b" id1 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id2 -->

<!-- npu="910b,A3" id99 -->
</div>
<!-- end id99 -->

<!-- end id109 -->
## torch.backends.cuda

### torch.backends.cuda.is_built

<div style="margin-left: 2em">

**原生文档**：[torch.backends.cuda.is_built](https://docs.pytorch.org/docs/2.16/backends.html#torch.backends.cuda.is_built)

**产品支持情况**：

<!-- npu="910b" id4 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id4 -->
<!-- npu="A3" id5 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id5 -->
<!-- npu="950" id6 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id6 -->

</div>

### torch.backends.cuda.matmul.allow_tf32

<div style="margin-left: 2em">

**原生文档**：[torch.backends.cuda.matmul.allow_tf32](https://docs.pytorch.org/docs/2.16/backends.html#torch.backends.cuda.matmul.allow_tf32)

**产品支持情况**：

<!-- npu="910b" id7 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id7 -->
<!-- npu="A3" id8 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id8 -->
<!-- npu="950" id9 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id9 -->

**限制与说明**： `input`仅支持fp32；此API虽然可以在NPU上调用，但实际功能不生效，如需实现类似功能，可使用[torch_npu.npu.matmul.allow_hf32](https://gitcode.com/Ascend/op-plugin/blob/master/docs/zh/custom_APIs/torch_npu-npu/torch_npu-npu-matmul-allow_hf32.md)。

</div>

### torch.backends.cuda.cufft_plan_cache

<div style="margin-left: 2em">

**原生文档**：[torch.backends.cuda.cufft_plan_cache](https://docs.pytorch.org/docs/2.16/backends.html#torch.backends.cuda.cufft_plan_cache)

**NPU形式名称**：torch.npu.backends.fft_plan_cache

**产品支持情况**：

<!-- npu="910b" id10 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id10 -->
<!-- npu="A3" id11 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id11 -->
<!-- npu="950" id12 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id12 -->

</div>

<!-- npu="910b,A3" id100 -->
### torch.backends.cuda.cufft_plan_cache.size

<div style="margin-left: 2em">

**原生文档**：[torch.backends.cuda.cufft_plan_cache.size](https://docs.pytorch.org/docs/2.16/backends.html#torch.backends.cuda.cufft_plan_cache.size)

**NPU形式名称**：torch.npu.backends.fft_plan_cache.size

**产品支持情况**：
<!-- end id100 -->

<!-- npu="910b" id13 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id13 -->
<!-- npu="A3" id14 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id14 -->

<!-- npu="910b,A3" id101 -->
</div>
<!-- end id101 -->

<!-- npu="910b,A3" id102 -->
### torch.backends.cuda.cufft_plan_cache.max_size

<div style="margin-left: 2em">

**原生文档**：[torch.backends.cuda.cufft_plan_cache.max_size](https://docs.pytorch.org/docs/2.16/backends.html#torch.backends.cuda.cufft_plan_cache.max_size)

**NPU形式名称**：torch.npu.backends.fft_plan_cache.max_size

**产品支持情况**：
<!-- end id102 -->

<!-- npu="910b" id16 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id16 -->
<!-- npu="A3" id17 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id17 -->

<!-- npu="910b,A3" id103 -->
**限制与说明**： 输入范围为1-99

</div>
<!-- end id103 -->

<!-- npu="910b,A3" id104 -->
### torch.backends.cuda.cufft_plan_cache.clear

<div style="margin-left: 2em">

**原生文档**：[torch.backends.cuda.cufft_plan_cache.clear](https://docs.pytorch.org/docs/2.16/backends.html#torch.backends.cuda.cufft_plan_cache.clear)

**NPU形式名称**：torch.npu.backends.fft_plan_cache.clear

**产品支持情况**：
<!-- end id104 -->

<!-- npu="910b" id19 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id19 -->
<!-- npu="A3" id20 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id20 -->

<!-- npu="910b,A3" id105 -->
</div>
<!-- end id105 -->

### torch.backends.cuda.preferred_linalg_library

<div style="margin-left: 2em">

**原生文档**：[torch.backends.cuda.preferred_linalg_library](https://docs.pytorch.org/docs/2.16/backends.html#torch.backends.cuda.preferred_linalg_library)

**产品支持情况**：

<!-- npu="910b" id22 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id22 -->
<!-- npu="A3" id23 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id23 -->
<!-- npu="950" id24 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id24 -->

</div>

### torch.backends.cuda.flash_sdp_enabled

<div style="margin-left: 2em">

**原生文档**：[torch.backends.cuda.flash_sdp_enabled](https://docs.pytorch.org/docs/2.16/backends.html#torch.backends.cuda.flash_sdp_enabled)

**产品支持情况**：

<!-- npu="910b" id25 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id25 -->
<!-- npu="A3" id26 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id26 -->
<!-- npu="950" id27 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id27 -->

</div>

### torch.backends.cuda.enable_mem_efficient_sdp

<div style="margin-left: 2em">

**原生文档**：[torch.backends.cuda.enable_mem_efficient_sdp](https://docs.pytorch.org/docs/2.16/backends.html#torch.backends.cuda.enable_mem_efficient_sdp)

**产品支持情况**：

<!-- npu="910b" id28 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id28 -->
<!-- npu="A3" id29 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id29 -->
<!-- npu="950" id30 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id30 -->

</div>

### torch.backends.cuda.mem_efficient_sdp_enabled

<div style="margin-left: 2em">

**原生文档**：[torch.backends.cuda.mem_efficient_sdp_enabled](https://docs.pytorch.org/docs/2.16/backends.html#torch.backends.cuda.mem_efficient_sdp_enabled)

**产品支持情况**：

<!-- npu="910b" id31 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id31 -->
<!-- npu="A3" id32 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id32 -->
<!-- npu="950" id33 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id33 -->

</div>

### torch.backends.cuda.enable_flash_sdp

<div style="margin-left: 2em">

**原生文档**：[torch.backends.cuda.enable_flash_sdp](https://docs.pytorch.org/docs/2.16/backends.html#torch.backends.cuda.enable_flash_sdp)

**产品支持情况**：

<!-- npu="910b" id34 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id34 -->
<!-- npu="A3" id35 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id35 -->
<!-- npu="950" id36 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id36 -->

</div>

### torch.backends.cuda.math_sdp_enabled

<div style="margin-left: 2em">

**原生文档**：[torch.backends.cuda.math_sdp_enabled](https://docs.pytorch.org/docs/2.16/backends.html#torch.backends.cuda.math_sdp_enabled)

**产品支持情况**：

<!-- npu="910b" id37 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id37 -->
<!-- npu="A3" id38 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id38 -->
<!-- npu="950" id39 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id39 -->

</div>

### torch.backends.cuda.enable_math_sdp

<div style="margin-left: 2em">

**原生文档**：[torch.backends.cuda.enable_math_sdp](https://docs.pytorch.org/docs/2.16/backends.html#torch.backends.cuda.enable_math_sdp)

**产品支持情况**：

<!-- npu="910b" id40 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id40 -->
<!-- npu="A3" id41 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id41 -->
<!-- npu="950" id42 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id42 -->

</div>

### torch.backends.cuda.sdp_kernel

<div style="margin-left: 2em">

**原生文档**：[torch.backends.cuda.sdp_kernel](https://docs.pytorch.org/docs/2.16/backends.html#torch.backends.cuda.sdp_kernel)

**产品支持情况**：

<!-- npu="910b" id43 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id43 -->
<!-- npu="A3" id44 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id44 -->
<!-- npu="950" id45 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id45 -->

</div>

## torch.backends.cudnn

### torch.backends.cudnn.is_available

<div style="margin-left: 2em">

**原生文档**：[torch.backends.cudnn.is_available](https://docs.pytorch.org/docs/2.16/backends.html#torch.backends.cudnn.is_available)

**产品支持情况**：

<!-- npu="910b" id46 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id46 -->
<!-- npu="A3" id47 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id47 -->
<!-- npu="950" id48 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id48 -->

**限制与说明**： `input`仅支持fp32

</div>

### torch.backends.cudnn.enabled

<div style="margin-left: 2em">

**原生文档**：[torch.backends.cudnn.enabled](https://docs.pytorch.org/docs/2.16/backends.html#torch.backends.cudnn.enabled)

**产品支持情况**：

<!-- npu="910b" id49 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id49 -->
<!-- npu="A3" id50 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id50 -->
<!-- npu="950" id51 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id51 -->

**限制与说明**： `input`仅支持fp32

</div>

### torch.backends.cudnn.allow_tf32

<div style="margin-left: 2em">

**原生文档**：[torch.backends.cudnn.allow_tf32](https://docs.pytorch.org/docs/2.16/backends.html#torch.backends.cudnn.allow_tf32)

**产品支持情况**：

<!-- npu="910b" id52 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id52 -->
<!-- npu="A3" id53 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id53 -->
<!-- npu="950" id54 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id54 -->

**限制与说明**： `input`仅支持fp32

</div>

### torch.backends.cudnn.deterministic

<div style="margin-left: 2em">

**原生文档**：[torch.backends.cudnn.deterministic](https://docs.pytorch.org/docs/2.16/backends.html#torch.backends.cudnn.deterministic)

**产品支持情况**：

<!-- npu="910b" id55 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id55 -->
<!-- npu="A3" id56 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id56 -->
<!-- npu="950" id57 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id57 -->

</div>

### torch.backends.cudnn.benchmark

<div style="margin-left: 2em">

**原生文档**：[torch.backends.cudnn.benchmark](https://docs.pytorch.org/docs/2.16/backends.html#torch.backends.cudnn.benchmark)

**产品支持情况**：

<!-- npu="910b" id58 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id58 -->
<!-- npu="A3" id59 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id59 -->
<!-- npu="950" id60 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id60 -->

**限制与说明**： `input`仅支持fp32

</div>

## torch.backends.mps

### torch.backends.mps.is_available

<div style="margin-left: 2em">

**原生文档**：[torch.backends.mps.is_available](https://docs.pytorch.org/docs/2.16/backends.html#torch.backends.mps.is_available)

**产品支持情况**：

<!-- npu="910b" id64 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id64 -->
<!-- npu="A3" id65 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id65 -->
<!-- npu="950" id66 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id66 -->

</div>

### torch.backends.mps.is_built

<div style="margin-left: 2em">

**原生文档**：[torch.backends.mps.is_built](https://docs.pytorch.org/docs/2.16/backends.html#torch.backends.mps.is_built)

**产品支持情况**：

<!-- npu="910b" id67 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id67 -->
<!-- npu="A3" id68 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id68 -->
<!-- npu="950" id69 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id69 -->

</div>

### torch.backends.mps.is_mpp_available

<div style="margin-left: 2em">

**原生文档**：[torch.backends.mps.is_mpp_available](https://docs.pytorch.org/docs/2.16/backends.html#torch.backends.mps.is_mpp_available)

**产品支持情况**：

<!-- npu="910b" id114 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id114 -->
<!-- npu="A3" id115 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id115 -->
<!-- npu="950" id116 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id116 -->

</div>

### torch.backends.mps.is_macos_or_newer

<div style="margin-left: 2em">

**原生文档**：[torch.backends.mps.is_macos_or_newer](https://docs.pytorch.org/docs/2.16/backends.html#torch.backends.mps.is_macos_or_newer)

**产品支持情况**：

<!-- npu="910b" id110 -->
- <term>Atlas A2训练系列产品</term>：不支持
<!-- end id110 -->
<!-- npu="A3" id111 -->
- <term>Atlas A3训练系列产品</term>：不支持
<!-- end id111 -->
<!-- npu="950" id112 -->
- <term>Ascend 950DT系列产品</term>：不支持
<!-- end id112 -->

</div>

## torch.backends.mkl

### torch.backends.mkl.is_available

<div style="margin-left: 2em">

**原生文档**：[torch.backends.mkl.is_available](https://docs.pytorch.org/docs/2.16/backends.html#torch.backends.mkl.is_available)

**产品支持情况**：

<!-- npu="910b" id70 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id70 -->
<!-- npu="A3" id71 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id71 -->
<!-- npu="950" id113 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id113 -->

</div>

### torch.backends.mkl.verbose

<div style="margin-left: 2em">

**原生文档**：[torch.backends.mkl.verbose](https://docs.pytorch.org/docs/2.16/backends.html#torch.backends.mkl.verbose)

**产品支持情况**：

<!-- npu="910b" id73 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id73 -->
<!-- npu="A3" id74 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id74 -->
<!-- npu="950" id75 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id75 -->

</div>

## torch.backends.mkldnn

### torch.backends.mkldnn.is_available

<div style="margin-left: 2em">

**原生文档**：[torch.backends.mkldnn.is_available](https://docs.pytorch.org/docs/2.16/backends.html#torch.backends.mkldnn.is_available)

**产品支持情况**：

<!-- npu="910b" id77 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id77 -->
<!-- npu="A3" id78 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id78 -->
<!-- npu="950" id79 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id79 -->

</div>

### torch.backends.mkldnn.verbose

<div style="margin-left: 2em">

**原生文档**：[torch.backends.mkldnn.verbose](https://docs.pytorch.org/docs/2.16/backends.html#torch.backends.mkldnn.verbose)

**产品支持情况**：

<!-- npu="910b" id80 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id80 -->
<!-- npu="A3" id81 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id81 -->
<!-- npu="950" id82 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id82 -->

</div>

## torch.backends.openmp

### torch.backends.openmp.is_available

<div style="margin-left: 2em">

**原生文档**：[torch.backends.openmp.is_available](https://docs.pytorch.org/docs/2.16/backends.html#torch.backends.openmp.is_available)

**产品支持情况**：

<!-- npu="910b" id83 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id83 -->
<!-- npu="A3" id84 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id84 -->
<!-- npu="950" id85 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id85 -->

**限制与说明**： `input`仅支持fp32

</div>

## torch.backends.opt_einsum

### torch.backends.opt_einsum.is_available

<div style="margin-left: 2em">

**原生文档**：[torch.backends.opt_einsum.is_available](https://docs.pytorch.org/docs/2.16/backends.html#torch.backends.opt_einsum.is_available)

**产品支持情况**：

<!-- npu="910b" id86 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id86 -->
<!-- npu="A3" id87 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id87 -->
<!-- npu="950" id88 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id88 -->

**限制与说明**： `input`仅支持fp32

</div>

### torch.backends.opt_einsum.get_opt_einsum

<div style="margin-left: 2em">

**原生文档**：[torch.backends.opt_einsum.get_opt_einsum](https://docs.pytorch.org/docs/2.16/backends.html#torch.backends.opt_einsum.get_opt_einsum)

**产品支持情况**：

<!-- npu="910b" id89 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id89 -->
<!-- npu="A3" id90 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id90 -->
<!-- npu="950" id91 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id91 -->

**限制与说明**： `input`仅支持fp32

</div>

### torch.backends.opt_einsum.enabled

<div style="margin-left: 2em">

**原生文档**：[torch.backends.opt_einsum.enabled](https://docs.pytorch.org/docs/2.16/backends.html#torch.backends.opt_einsum.enabled)

**产品支持情况**：

<!-- npu="910b" id92 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id92 -->
<!-- npu="A3" id93 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id93 -->
<!-- npu="950" id94 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id94 -->

</div>

### torch.backends.opt_einsum.strategy

<div style="margin-left: 2em">

**原生文档**：[torch.backends.opt_einsum.strategy](https://docs.pytorch.org/docs/2.16/backends.html#torch.backends.opt_einsum.strategy)

**产品支持情况**：

<!-- npu="910b" id95 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id95 -->
<!-- npu="A3" id96 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id96 -->
<!-- npu="950" id97 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id97 -->

</div>
