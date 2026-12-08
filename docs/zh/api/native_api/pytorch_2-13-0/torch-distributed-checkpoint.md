# torch.distributed.checkpoint

> [!NOTE]
>
> - 若API标注有“限制与说明”，表示该API在昇腾NPU上的支持度和原生版本存在差异，请务必查阅具体说明，以确保适配昇腾NPU平台。
> - 本支持清单的范围以[PyTorch社区文档](https://pytorch.org/docs/2.13/)为准，社区文档中未列出的接口不在本清单范围内；已在社区文档中存在但未收录于本清单的API尚未验证，请谨慎使用，我们将在验证完成后更新文档。
> - 产品支持范围说明：文档中仅提供已验证的产品信息，未经过验证产品暂不纳入。
> - 目录下罗列的模块和原生文档一致，对于模块的相关说明请查看原生文档[LINK](https://pytorch.org/docs/2.13/distributed.checkpoint.html)。

<div style="border:1px solid #d1d5da;margin:10px 0;padding:16px 20px;background-color:#f3f4f5;border-radius:.25rem">
<div style="margin: 8px 0"><font size="5"><b>目录</b></font></div>

- [Additional resources](#additional-resources)

</div>

<div style="display:none;">

## &#8203;torch.distributed.checkpoint

</div>

## Additional resources

<!-- npu="910b,A3" id247 -->
### torch.distributed.checkpoint.optimizer.load_sharded_optimizer_state_dict

<div style="margin-left: 2em">

**原生文档**：[torch.distributed.checkpoint.optimizer.load_sharded_optimizer_state_dict](https://pytorch.org/docs/2.13/distributed.checkpoint.html#torch.distributed.checkpoint.optimizer.load_sharded_optimizer_state_dict)

**产品支持情况**：
<!-- end id247 -->

<!-- npu="910b" id1 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id2 -->

<!-- npu="910b,A3" id248 -->
</div>
<!-- end id248 -->

### <code><i>class</i></code> torch.distributed.checkpoint.state\_dict\_saver.AsyncCheckpointerType

<div style="margin-left: 2em">

**原生文档**：[torch.distributed.checkpoint.state\_dict\_saver.AsyncCheckpointerType](https://docs.pytorch.org/docs/2.13/distributed.checkpoint.html#torch.distributed.checkpoint.state_dict_saver.AsyncCheckpointerType)

**产品支持情况**：

<!-- npu="910b" id378 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id378 -->
<!-- npu="A3" id379 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id379 -->
<!-- npu="950" id382 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id382 -->

</div>

### torch.distributed.checkpoint.state_dict_saver.save

<div style="margin-left: 2em">

**原生文档**：[torch.distributed.checkpoint.state_dict_saver.save](https://pytorch.org/docs/2.13/distributed.checkpoint.html#torch.distributed.checkpoint.state_dict_saver.save)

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

### torch.distributed.checkpoint.state_dict_saver.async_save

<div style="margin-left: 2em">

**原生文档**：[torch.distributed.checkpoint.state_dict_saver.async_save](https://docs.pytorch.org/docs/2.13/distributed.checkpoint.html#torch.distributed.checkpoint.state_dict_saver.async_save)

**产品支持情况**：

<!-- npu="910b" id327 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id327 -->
<!-- npu="A3" id328 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id328 -->
<!-- npu="950" id329 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id329 -->

</div>

### torch.distributed.checkpoint.state_dict_saver.save_state_dict

<div style="margin-left: 2em">

**原生文档**：[torch.distributed.checkpoint.state_dict_saver.save_state_dict](https://pytorch.org/docs/2.13/distributed.checkpoint.html#torch.distributed.checkpoint.state_dict_saver.save_state_dict)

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

</div>

### <code><i>class</i></code> torch.distributed.checkpoint.stateful.Stateful

<div style="margin-left: 2em">

**原生文档**：[torch.distributed.checkpoint.stateful.Stateful](https://pytorch.org/docs/2.13/distributed.checkpoint.html#torch.distributed.checkpoint.stateful.Stateful)

**产品支持情况**：

<!-- npu="910b" id13 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id13 -->
<!-- npu="A3" id14 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id14 -->
<!-- npu="950" id360 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id360 -->
<a class="method_anchor" id="torch_distributed_checkpoint_stateful_Stateful_load_state_dict"></a>

> <font size="3">load_state_dict()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributed.checkpoint.stateful.Stateful.load_state_dict](https://pytorch.org/docs/2.13/distributed.checkpoint.html#torch.distributed.checkpoint.stateful.Stateful.load_state_dict)

**产品支持情况**：

<!-- npu="910b" id16 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id16 -->
<!-- npu="A3" id17 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id17 -->
<!-- npu="950" id361 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id361 -->
</div>
<!-- npu="910b,A3" id346 -->

<!-- end id346 -->
<a class="method_anchor" id="torch_distributed_checkpoint_stateful_Stateful_state_dict"></a>

> <font size="3">state_dict()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributed.checkpoint.stateful.Stateful.state_dict](https://pytorch.org/docs/2.13/distributed.checkpoint.html#torch.distributed.checkpoint.stateful.Stateful.state_dict)

**产品支持情况**：

<!-- npu="910b" id19 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id19 -->
<!-- npu="A3" id20 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id20 -->
<!-- npu="950" id362 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id362 -->
</div>

</div>

### torch.distributed.checkpoint.state_dict_loader.load

<div style="margin-left: 2em">

**原生文档**：[torch.distributed.checkpoint.state_dict_loader.load](https://docs.pytorch.org/docs/2.13/distributed.checkpoint.html#torch.distributed.checkpoint.state_dict_loader.load)

**产品支持情况**：

<!-- npu="910b" id324 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id324 -->
<!-- npu="A3" id325 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id325 -->
<!-- npu="950" id326 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id326 -->

</div>

### torch.distributed.checkpoint.state_dict_loader.load_state_dict

<div style="margin-left: 2em">

**原生文档**：[torch.distributed.checkpoint.state_dict_loader.load_state_dict](https://pytorch.org/docs/2.13/distributed.checkpoint.html#torch.distributed.checkpoint.state_dict_loader.load_state_dict)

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

<!-- npu="910b,A3" id320 -->
### <code><i>class</i></code> torch.distributed.checkpoint.staging.DefaultStager

<div style="margin-left: 2em">

**原生文档**：[torch.distributed.checkpoint.staging.DefaultStager](https://pytorch.org/docs/2.13/distributed.checkpoint.html#torch.distributed.checkpoint.staging.DefaultStager)

**产品支持情况**：

<!-- npu="910b" id229 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id229 -->
<!-- npu="A3" id230 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id230 -->
<!-- npu="950" id231 -->
- <term>Ascend 950DT系列产品</term>：未验证（A5无多卡环境）
<!-- end id231 -->

<a class="method_anchor" id="torch_distributed_checkpoint_staging_DefaultStager_close"></a>

> <font size="3">close()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributed.checkpoint.staging.DefaultStager.close](https://pytorch.org/docs/2.13/distributed.checkpoint.html#torch.distributed.checkpoint.staging.DefaultStager.close)

**产品支持情况**：

<!-- npu="910b" id244 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id244 -->
<!-- npu="A3" id245 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id245 -->
<!-- npu="950" id246 -->
- <term>Ascend 950DT系列产品</term>：未验证（A5无多卡环境）
<!-- end id246 -->

</div>

<a class="method_anchor" id="torch_distributed_checkpoint_staging_DefaultStager_stage"></a>

> <font size="3">stage()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributed.checkpoint.staging.DefaultStager.stage](https://pytorch.org/docs/2.13/distributed.checkpoint.html#torch.distributed.checkpoint.staging.DefaultStager.stage)

**产品支持情况**：

<!-- npu="910b" id235 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id235 -->
<!-- npu="A3" id236 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id236 -->
<!-- npu="950" id237 -->
- <term>Ascend 950DT系列产品</term>：未验证（A5无多卡环境）
<!-- end id237 -->

</div>

<a class="method_anchor" id="torch_distributed_checkpoint_staging_DefaultStager_synchronize_staging"></a>

> <font size="3">synchronize_staging()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributed.checkpoint.staging.DefaultStager.synchronize_staging](https://pytorch.org/docs/2.13/distributed.checkpoint.html#torch.distributed.checkpoint.staging.DefaultStager.synchronize_staging)

**产品支持情况**：

<!-- npu="910b" id238 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id238 -->
<!-- npu="A3" id239 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id239 -->
<!-- npu="950" id240 -->
- <term>Ascend 950DT系列产品</term>：未验证（A5无多卡环境）
<!-- end id240 -->

</div>

</div>
<!-- end id320 -->

### <code><i>class</i></code> torch.distributed.checkpoint.staging.BlockingAsyncStager

<div style="margin-left: 2em">

**原生文档**：[torch.distributed.checkpoint.staging.BlockingAsyncStager](https://pytorch.org/docs/2.13/distributed.checkpoint.html#torch.distributed.checkpoint.staging.BlockingAsyncStager)

**产品支持情况**：

<!-- npu="910b" id28 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id28 -->
<!-- npu="A3" id29 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id29 -->
<!-- npu="950" id363 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id363 -->
<!-- npu="910b,A3" id350 -->

<!-- npu="910b,A3" id257 -->
<a class="method_anchor" id="torch_distributed_checkpoint_staging_BlockingAsyncStager_stage"></a>

> <font size="3">stage()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributed.checkpoint.staging.BlockingAsyncStager.stage](https://pytorch.org/docs/2.13/distributed.checkpoint.html#torch.distributed.checkpoint.staging.BlockingAsyncStager.stage)

**产品支持情况**：
<!-- end id257 -->

<!-- npu="910b" id31 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id31 -->
<!-- npu="A3" id32 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id32 -->

<!-- npu="910b,A3" id258 -->
</div>
<!-- end id258 -->

<!-- npu="910b,A3" id259 -->
<a class="method_anchor" id="torch_distributed_checkpoint_staging_BlockingAsyncStager_synchronize_staging"></a>

> <font size="3">synchronize_staging()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributed.checkpoint.staging.BlockingAsyncStager.synchronize_staging](https://pytorch.org/docs/2.13/distributed.checkpoint.html#torch.distributed.checkpoint.staging.BlockingAsyncStager.synchronize_staging)

**产品支持情况**：
<!-- end id259 -->

<!-- npu="910b" id34 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id34 -->
<!-- npu="A3" id35 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id35 -->

<!-- npu="910b,A3" id260 -->
</div>
<!-- end id260 -->
<!-- end id350 -->

</div>

### <code><i>class</i></code> torch.distributed.checkpoint.staging.StagingOptions

<div style="margin-left: 2em">

**原生文档**：[torch.distributed.checkpoint.staging.StagingOptions](https://pytorch.org/docs/2.13/distributed.checkpoint.html#torch.distributed.checkpoint.staging.StagingOptions)

**产品支持情况**：

<!-- npu="910b" id241 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id241 -->
<!-- npu="A3" id242 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id242 -->
<!-- npu="950" id243 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id243 -->

</div>

### <code><i>class</i></code> torch.distributed.checkpoint.StorageReader

<div style="margin-left: 2em">

**原生文档**：[torch.distributed.checkpoint.StorageReader](https://pytorch.org/docs/2.13/distributed.checkpoint.html#torch.distributed.checkpoint.StorageReader)

**产品支持情况**：

<!-- npu="910b" id100 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id100 -->
<!-- npu="A3" id101 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id101 -->
<!-- npu="950" id102 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id102 -->

<a class="method_anchor" id="torch_distributed_checkpoint_StorageReader_prepare_global_plan"></a>

> <font size="3">prepare_global_plan()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributed.checkpoint.StorageReader.prepare_global_plan](https://pytorch.org/docs/2.13/distributed.checkpoint.html#torch.distributed.checkpoint.StorageReader.prepare_global_plan)

**产品支持情况**：

<!-- npu="910b" id103 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id103 -->
<!-- npu="A3" id104 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id104 -->
<!-- npu="950" id105 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id105 -->

</div>

<a class="method_anchor" id="torch_distributed_checkpoint_StorageReader_prepare_local_plan"></a>

> <font size="3">prepare_local_plan()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributed.checkpoint.StorageReader.prepare_local_plan](https://pytorch.org/docs/2.13/distributed.checkpoint.html#torch.distributed.checkpoint.StorageReader.prepare_local_plan)

**产品支持情况**：

<!-- npu="910b" id106 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id106 -->
<!-- npu="A3" id107 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id107 -->
<!-- npu="950" id108 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id108 -->

</div>

<a class="method_anchor" id="torch_distributed_checkpoint_StorageReader_read_data"></a>

> <font size="3">read_data()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributed.checkpoint.StorageReader.read_data](https://pytorch.org/docs/2.13/distributed.checkpoint.html#torch.distributed.checkpoint.StorageReader.read_data)

**产品支持情况**：

<!-- npu="910b" id109 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id109 -->
<!-- npu="A3" id110 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id110 -->
<!-- npu="950" id111 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id111 -->

</div>

<a class="method_anchor" id="torch_distributed_checkpoint_StorageReader_read_metadata"></a>

> <font size="3">read_metadata()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributed.checkpoint.StorageReader.read_metadata](https://pytorch.org/docs/2.13/distributed.checkpoint.html#torch.distributed.checkpoint.StorageReader.read_metadata)

**产品支持情况**：

<!-- npu="910b" id112 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id112 -->
<!-- npu="A3" id113 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id113 -->
<!-- npu="950" id114 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id114 -->

</div>

<a class="method_anchor" id="torch_distributed_checkpoint_StorageReader_reset"></a>

> <font size="3">reset()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributed.checkpoint.StorageReader.reset](https://pytorch.org/docs/2.13/distributed.checkpoint.html#torch.distributed.checkpoint.StorageReader.reset)

**产品支持情况**：

<!-- npu="910b" id115 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id115 -->
<!-- npu="A3" id116 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id116 -->
<!-- npu="950" id117 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id117 -->

</div>

<a class="method_anchor" id="torch_distributed_checkpoint_StorageReader_set_up_storage_reader"></a>

> <font size="3">set_up_storage_reader()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributed.checkpoint.StorageReader.set_up_storage_reader](https://pytorch.org/docs/2.13/distributed.checkpoint.html#torch.distributed.checkpoint.StorageReader.set_up_storage_reader)

**产品支持情况**：

<!-- npu="910b" id118 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id118 -->
<!-- npu="A3" id119 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id119 -->
<!-- npu="950" id120 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id120 -->

</div>

<!-- npu="910b,A3" id289 -->
<a class="method_anchor" id="torch_distributed_checkpoint_StorageReader_validate_checkpoint_id"></a>

> <font size="3">validate_checkpoint_id()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributed.checkpoint.StorageReader.validate_checkpoint_id](https://pytorch.org/docs/2.13/distributed.checkpoint.html#torch.distributed.checkpoint.StorageReader.validate_checkpoint_id)

**产品支持情况**：
<!-- end id289 -->

<!-- npu="910b" id121 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id121 -->
<!-- npu="A3" id122 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id122 -->

<!-- npu="910b,A3" id290 -->
</div>
<!-- end id290 -->

</div>

### <code><i>class</i></code> torch.distributed.checkpoint.StorageWriter

<div style="margin-left: 2em">

**原生文档**：[torch.distributed.checkpoint.StorageWriter](https://pytorch.org/docs/2.13/distributed.checkpoint.html#torch.distributed.checkpoint.StorageWriter)

**产品支持情况**：

<!-- npu="910b" id124 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id124 -->
<!-- npu="A3" id125 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id125 -->
<!-- npu="950" id126 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id126 -->

<a class="method_anchor" id="torch_distributed_checkpoint_StorageWriter_finish"></a>

> <font size="3">finish()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributed.checkpoint.StorageWriter.finish](https://pytorch.org/docs/2.13/distributed.checkpoint.html#torch.distributed.checkpoint.StorageWriter.finish)

**产品支持情况**：

<!-- npu="910b" id127 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id127 -->
<!-- npu="A3" id128 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id128 -->
<!-- npu="950" id129 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id129 -->

</div>

<a class="method_anchor" id="torch_distributed_checkpoint_StorageWriter_prepare_global_plan"></a>

> <font size="3">prepare_global_plan()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributed.checkpoint.StorageWriter.prepare_global_plan](https://pytorch.org/docs/2.13/distributed.checkpoint.html#torch.distributed.checkpoint.StorageWriter.prepare_global_plan)

**产品支持情况**：

<!-- npu="910b" id130 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id130 -->
<!-- npu="A3" id131 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id131 -->
<!-- npu="950" id132 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id132 -->

</div>

<a class="method_anchor" id="torch_distributed_checkpoint_StorageWriter_prepare_local_plan"></a>

> <font size="3">prepare_local_plan()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributed.checkpoint.StorageWriter.prepare_local_plan](https://pytorch.org/docs/2.13/distributed.checkpoint.html#torch.distributed.checkpoint.StorageWriter.prepare_local_plan)

**产品支持情况**：

<!-- npu="910b" id133 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id133 -->
<!-- npu="A3" id134 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id134 -->
<!-- npu="950" id135 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id135 -->

</div>

<a class="method_anchor" id="torch_distributed_checkpoint_StorageWriter_reset"></a>

> <font size="3">reset()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributed.checkpoint.StorageWriter.reset](https://pytorch.org/docs/2.13/distributed.checkpoint.html#torch.distributed.checkpoint.StorageWriter.reset)

**产品支持情况**：

<!-- npu="910b" id136 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id136 -->
<!-- npu="A3" id137 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id137 -->
<!-- npu="950" id138 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id138 -->

</div>

<a class="method_anchor" id="torch_distributed_checkpoint_StorageWriter_set_up_storage_writer"></a>

> <font size="3">set_up_storage_writer()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributed.checkpoint.StorageWriter.set_up_storage_writer](https://pytorch.org/docs/2.13/distributed.checkpoint.html#torch.distributed.checkpoint.StorageWriter.set_up_storage_writer)

**产品支持情况**：

<!-- npu="910b" id139 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id139 -->
<!-- npu="A3" id140 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id140 -->
<!-- npu="950" id141 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id141 -->

</div>

<a class="method_anchor" id="torch_distributed_checkpoint_StorageWriter_storage_meta"></a>

> <font size="3">storage_meta()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributed.checkpoint.StorageWriter.storage_meta](https://pytorch.org/docs/2.13/distributed.checkpoint.html#torch.distributed.checkpoint.StorageWriter.storage_meta)

**产品支持情况**：

<!-- npu="910b" id142 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id142 -->
<!-- npu="A3" id143 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id143 -->
<!-- npu="950" id144 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id144 -->

</div>

<!-- npu="910b,A3" id291 -->
<a class="method_anchor" id="torch_distributed_checkpoint_StorageWriter_validate_checkpoint_id"></a>

> <font size="3">validate_checkpoint_id()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributed.checkpoint.StorageWriter.validate_checkpoint_id](https://pytorch.org/docs/2.13/distributed.checkpoint.html#torch.distributed.checkpoint.StorageWriter.validate_checkpoint_id)

**产品支持情况**：
<!-- end id291 -->

<!-- npu="910b" id145 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id145 -->
<!-- npu="A3" id146 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id146 -->

<!-- npu="910b,A3" id292 -->
</div>
<!-- end id292 -->

<a class="method_anchor" id="torch_distributed_checkpoint_StorageWriter_write_data"></a>

> <font size="3">write_data()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributed.checkpoint.StorageWriter.write_data](https://pytorch.org/docs/2.13/distributed.checkpoint.html#torch.distributed.checkpoint.StorageWriter.write_data)

**产品支持情况**：

<!-- npu="910b" id148 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id148 -->
<!-- npu="A3" id149 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id149 -->
<!-- npu="950" id150 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id150 -->

</div>

</div>

### <code><i>class</i></code> torch.distributed.checkpoint.metadata.StorageMeta

<div style="margin-left: 2em">

**原生文档**：[torch.distributed.checkpoint.metadata.StorageMeta](https://pytorch.org/docs/2.13/distributed.checkpoint.html#torch.distributed.checkpoint.metadata.StorageMeta)

**产品支持情况**：

<!-- npu="910b" id151 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id151 -->
<!-- npu="A3" id152 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id152 -->
<!-- npu="950" id153 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id153 -->

</div>

### <code><i>class</i></code> torch.distributed.checkpoint.metadata.TensorProperties

<div style="margin-left: 2em">

**原生文档**：[torch.distributed.checkpoint.metadata.TensorProperties](https://pytorch.org/docs/2.13/distributed.checkpoint.html#torch.distributed.checkpoint.metadata.TensorProperties)

<a class="method_anchor" id="torch_distributed_checkpoint_metadata_TensorProperties_create_from_tensor"></a>

> <font size="3">create_from_tensor()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributed.checkpoint.metadata.TensorProperties.create_from_tensor](https://pytorch.org/docs/2.13/distributed.checkpoint.html#torch.distributed.checkpoint.metadata.TensorProperties)

**产品支持情况**：

<!-- npu="910b" id232 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id232 -->
<!-- npu="A3" id233 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id233 -->
<!-- npu="950" id234 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id234 -->

</div>

</div>

### <code><i>class</i></code> torch.distributed.checkpoint.LoadPlanner

<div style="margin-left: 2em">

**原生文档**：[torch.distributed.checkpoint.LoadPlanner](https://pytorch.org/docs/2.13/distributed.checkpoint.html#torch.distributed.checkpoint.LoadPlanner)

**产品支持情况**：

<!-- npu="910b" id154 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id154 -->
<!-- npu="A3" id155 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id155 -->
<!-- npu="950" id156 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id156 -->

<a class="method_anchor" id="torch_distributed_checkpoint_LoadPlanner_commit_tensor"></a>

> <font size="3">commit_tensor()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributed.checkpoint.LoadPlanner.commit_tensor](https://pytorch.org/docs/2.13/distributed.checkpoint.html#torch.distributed.checkpoint.LoadPlanner.commit_tensor)

**产品支持情况**：

<!-- npu="910b" id157 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id157 -->
<!-- npu="A3" id158 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id158 -->
<!-- npu="950" id159 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id159 -->

</div>

<a class="method_anchor" id="torch_distributed_checkpoint_LoadPlanner_create_global_plan"></a>

> <font size="3">create_global_plan()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributed.checkpoint.LoadPlanner.create_global_plan](https://pytorch.org/docs/2.13/distributed.checkpoint.html#torch.distributed.checkpoint.LoadPlanner.create_global_plan)

**产品支持情况**：

<!-- npu="910b" id160 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id160 -->
<!-- npu="A3" id161 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id161 -->
<!-- npu="950" id162 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id162 -->

</div>

<a class="method_anchor" id="torch_distributed_checkpoint_LoadPlanner_create_local_plan"></a>

> <font size="3">create_local_plan()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributed.checkpoint.LoadPlanner.create_local_plan](https://pytorch.org/docs/2.13/distributed.checkpoint.html#torch.distributed.checkpoint.LoadPlanner.create_local_plan)

**产品支持情况**：

<!-- npu="910b" id163 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id163 -->
<!-- npu="A3" id164 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id164 -->
<!-- npu="950" id165 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id165 -->

</div>

<a class="method_anchor" id="torch_distributed_checkpoint_LoadPlanner_finish_plan"></a>

> <font size="3">finish_plan()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributed.checkpoint.LoadPlanner.finish_plan](https://pytorch.org/docs/2.13/distributed.checkpoint.html#torch.distributed.checkpoint.LoadPlanner.finish_plan)

**产品支持情况**：

<!-- npu="910b" id166 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id166 -->
<!-- npu="A3" id167 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id167 -->
<!-- npu="950" id168 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id168 -->

</div>

<a class="method_anchor" id="torch_distributed_checkpoint_LoadPlanner_load_bytes"></a>

> <font size="3">load_bytes()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributed.checkpoint.LoadPlanner.load_bytes](https://pytorch.org/docs/2.13/distributed.checkpoint.html#torch.distributed.checkpoint.LoadPlanner.load_bytes)

**产品支持情况**：

<!-- npu="910b" id169 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id169 -->
<!-- npu="A3" id170 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id170 -->
<!-- npu="950" id171 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id171 -->

</div>

<a class="method_anchor" id="torch_distributed_checkpoint_LoadPlanner_resolve_tensor"></a>

> <font size="3">resolve_tensor()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributed.checkpoint.LoadPlanner.resolve_tensor](https://pytorch.org/docs/2.13/distributed.checkpoint.html#torch.distributed.checkpoint.LoadPlanner.resolve_tensor)

**产品支持情况**：

<!-- npu="910b" id172 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id172 -->
<!-- npu="A3" id173 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id173 -->
<!-- npu="950" id174 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id174 -->

</div>

<a class="method_anchor" id="torch_distributed_checkpoint_LoadPlanner_set_up_planner"></a>

> <font size="3">set_up_planner()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributed.checkpoint.LoadPlanner.set_up_planner](https://pytorch.org/docs/2.13/distributed.checkpoint.html#torch.distributed.checkpoint.LoadPlanner.set_up_planner)

**产品支持情况**：

<!-- npu="910b" id175 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id175 -->
<!-- npu="A3" id176 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id176 -->
<!-- npu="950" id177 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id177 -->

</div>

</div>

### <code><i>class</i></code> torch.distributed.checkpoint.LoadPlan

<div style="margin-left: 2em">

**原生文档**：[torch.distributed.checkpoint.LoadPlan](https://pytorch.org/docs/2.13/distributed.checkpoint.html#torch.distributed.checkpoint.LoadPlan)

**产品支持情况**：

<!-- npu="910b" id178 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id178 -->
<!-- npu="A3" id179 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id179 -->
<!-- npu="950" id364 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id364 -->

</div>

### <code><i>class</i></code> torch.distributed.checkpoint.ReadItem

<div style="margin-left: 2em">

**原生文档**：[torch.distributed.checkpoint.ReadItem](https://pytorch.org/docs/2.13/distributed.checkpoint.html#torch.distributed.checkpoint.ReadItem)

**产品支持情况**：

<!-- npu="910b" id181 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id181 -->
<!-- npu="A3" id182 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id182 -->
<!-- npu="950" id365 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id365 -->

</div>

### <code><i>class</i></code> torch.distributed.checkpoint.format_utils.BroadcastingTorchSaveReader

<div style="margin-left: 2em">

**原生文档**：[torch.distributed.checkpoint.format_utils.BroadcastingTorchSaveReader](https://pytorch.org/docs/2.13/distributed.checkpoint.html#torch.distributed.checkpoint.format_utils.BroadcastingTorchSaveReader)

**产品支持情况**：

<!-- npu="910b" id73 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id73 -->
<!-- npu="A3" id74 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id74 -->
<!-- npu="950" id366 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id366 -->

<!-- npu="910b,A3" id275 -->
<a class="method_anchor" id="torch_distributed_checkpoint_format_utils_BroadcastingTorchSaveReader_read_metadata"></a>

> <font size="3">read_metadata()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributed.checkpoint.format_utils.BroadcastingTorchSaveReader.read_metadata](https://pytorch.org/docs/2.13/distributed.checkpoint.html#torch.distributed.checkpoint.format_utils.BroadcastingTorchSaveReader.read_metadata)

**产品支持情况**：
<!-- end id275 -->

<!-- npu="910b" id76 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id76 -->
<!-- npu="A3" id77 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id77 -->

<!-- npu="910b,A3" id276 -->
</div>
<!-- end id276 -->

<a class="method_anchor" id="torch_distributed_checkpoint_format_utils_BroadcastingTorchSaveReader_prepare_local_plan"></a>

> <font size="3">prepare_local_plan()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributed.checkpoint.format_utils.BroadcastingTorchSaveReader.prepare_local_plan](https://pytorch.org/docs/2.13/distributed.checkpoint.html#torch.distributed.checkpoint.format_utils.BroadcastingTorchSaveReader.prepare_local_plan)

**产品支持情况**：

<!-- npu="910b" id79 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id79 -->
<!-- npu="A3" id80 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id80 -->
<!-- npu="950" id367 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id367 -->

</div>

<a class="method_anchor" id="torch_distributed_checkpoint_format_utils_BroadcastingTorchSaveReader_prepare_global_plan"></a>

> <font size="3">prepare_global_plan()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributed.checkpoint.format_utils.BroadcastingTorchSaveReader.prepare_global_plan](https://pytorch.org/docs/2.13/distributed.checkpoint.html#torch.distributed.checkpoint.format_utils.BroadcastingTorchSaveReader.prepare_global_plan)

**产品支持情况**：

<!-- npu="910b" id82 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id82 -->
<!-- npu="A3" id83 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id83 -->
<!-- npu="950" id368 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id368 -->

</div>

<a class="method_anchor" id="torch_distributed_checkpoint_format_utils_BroadcastingTorchSaveReader_read_data"></a>

> <font size="3">read_data()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributed.checkpoint.format_utils.BroadcastingTorchSaveReader.read_data](https://pytorch.org/docs/2.13/distributed.checkpoint.html#torch.distributed.checkpoint.format_utils.BroadcastingTorchSaveReader.read_data)

**产品支持情况**：

<!-- npu="910b" id85 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id85 -->
<!-- npu="A3" id86 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id86 -->
<!-- npu="950" id87 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id87 -->

</div>

<a class="method_anchor" id="torch_distributed_checkpoint_format_utils_BroadcastingTorchSaveReader_reset"></a>

> <font size="3">reset()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributed.checkpoint.format_utils.BroadcastingTorchSaveReader.reset](https://pytorch.org/docs/2.13/distributed.checkpoint.html#torch.distributed.checkpoint.format_utils.BroadcastingTorchSaveReader.reset)

**产品支持情况**：

<!-- npu="910b" id88 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id88 -->
<!-- npu="A3" id89 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id89 -->
<!-- npu="950" id369 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id369 -->

</div>

<a class="method_anchor" id="torch_distributed_checkpoint_format_utils_BroadcastingTorchSaveReader_set_up_storage_reader"></a>

> <font size="3">set_up_storage_reader()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributed.checkpoint.format_utils.BroadcastingTorchSaveReader.set_up_storage_reader](https://pytorch.org/docs/2.13/distributed.checkpoint.html#torch.distributed.checkpoint.format_utils.BroadcastingTorchSaveReader.set_up_storage_reader)

**产品支持情况**：

<!-- npu="910b" id91 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id91 -->
<!-- npu="A3" id92 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id92 -->
<!-- npu="950" id370 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id370 -->

</div>

<a class="method_anchor" id="torch_distributed_checkpoint_format_utils_BroadcastingTorchSaveReader_validate_checkpoint_id"></a>

> <font size="3">validate_checkpoint_id()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributed.checkpoint.format_utils.BroadcastingTorchSaveReader.validate_checkpoint_id](https://pytorch.org/docs/2.13/distributed.checkpoint.html#torch.distributed.checkpoint.format_utils.BroadcastingTorchSaveReader.validate_checkpoint_id)

**产品支持情况**：

<!-- npu="910b" id94 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id94 -->
<!-- npu="A3" id95 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id95 -->
<!-- npu="950" id371 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id371 -->

</div>

</div>

### <code><i>class</i></code> torch.distributed.checkpoint.SavePlanner

<div style="margin-left: 2em">

**原生文档**：[torch.distributed.checkpoint.SavePlanner](https://pytorch.org/docs/2.13/distributed.checkpoint.html#torch.distributed.checkpoint.SavePlanner)

**产品支持情况**：

<!-- npu="910b" id187 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id187 -->
<!-- npu="A3" id188 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id188 -->
<!-- npu="950" id189 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id189 -->

<a class="method_anchor" id="torch_distributed_checkpoint_SavePlanner_create_global_plan"></a>

> <font size="3">create_global_plan()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributed.checkpoint.SavePlanner.create_global_plan](https://pytorch.org/docs/2.13/distributed.checkpoint.html#torch.distributed.checkpoint.SavePlanner.create_global_plan)

**产品支持情况**：

<!-- npu="910b" id190 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id190 -->
<!-- npu="A3" id191 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id191 -->
<!-- npu="950" id192 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id192 -->

</div>

<a class="method_anchor" id="torch_distributed_checkpoint_SavePlanner_create_local_plan"></a>

> <font size="3">create_local_plan()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributed.checkpoint.SavePlanner.create_local_plan](https://pytorch.org/docs/2.13/distributed.checkpoint.html#torch.distributed.checkpoint.SavePlanner.create_local_plan)

**产品支持情况**：

<!-- npu="910b" id193 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id193 -->
<!-- npu="A3" id194 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id194 -->
<!-- npu="950" id195 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id195 -->

</div>

<a class="method_anchor" id="torch_distributed_checkpoint_SavePlanner_finish_plan"></a>

> <font size="3">finish_plan()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributed.checkpoint.SavePlanner.finish_plan](https://pytorch.org/docs/2.13/distributed.checkpoint.html#torch.distributed.checkpoint.SavePlanner.finish_plan)

**产品支持情况**：

<!-- npu="910b" id196 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id196 -->
<!-- npu="A3" id197 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id197 -->
<!-- npu="950" id198 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id198 -->

</div>

<a class="method_anchor" id="torch_distributed_checkpoint_SavePlanner_resolve_data"></a>

> <font size="3">resolve_data()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributed.checkpoint.SavePlanner.resolve_data](https://pytorch.org/docs/2.13/distributed.checkpoint.html#torch.distributed.checkpoint.SavePlanner.resolve_data)

**产品支持情况**：

<!-- npu="910b" id199 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id199 -->
<!-- npu="A3" id200 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id200 -->
<!-- npu="950" id201 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id201 -->

</div>

<a class="method_anchor" id="torch_distributed_checkpoint_SavePlanner_set_up_planner"></a>

> <font size="3">set_up_planner()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributed.checkpoint.SavePlanner.set_up_planner](https://pytorch.org/docs/2.13/distributed.checkpoint.html#torch.distributed.checkpoint.SavePlanner.set_up_planner)

**产品支持情况**：

<!-- npu="910b" id202 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id202 -->
<!-- npu="A3" id203 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id203 -->
<!-- npu="950" id204 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id204 -->

</div>

</div>

### <code><i>class</i></code> torch.distributed.checkpoint.SavePlan

<div style="margin-left: 2em">

**原生文档**：[torch.distributed.checkpoint.SavePlan](https://pytorch.org/docs/2.13/distributed.checkpoint.html#torch.distributed.checkpoint.SavePlan)

**产品支持情况**：

<!-- npu="910b" id205 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id205 -->
<!-- npu="A3" id206 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id206 -->
<!-- npu="950" id372 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id372 -->

</div>

### <code><i>class</i></code> torch.distributed.checkpoint.planner.TensorWriteData

<div style="margin-left: 2em">

**原生文档**：[torch.distributed.checkpoint.planner.TensorWriteData](https://pytorch.org/docs/2.13/distributed.checkpoint.html#torch.distributed.checkpoint.planner.TensorWriteData)

**产品支持情况**：

<!-- npu="910b" id313 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id313 -->
<!-- npu="A3" id314 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id314 -->
<!-- npu="950" id315 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id315 -->

</div>

### <code><i>class</i></code> torch.distributed.checkpoint.FileSystemReader

<div style="margin-left: 2em">

**原生文档**：[torch.distributed.checkpoint.FileSystemReader](https://pytorch.org/docs/2.13/distributed.checkpoint.html#torch.distributed.checkpoint.FileSystemReader)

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

<a class="method_anchor" id="torch_distributed_checkpoint_FileSystemReader_checkpoint_id"></a>

> <font size="3">checkpoint_id</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributed.checkpoint.FileSystemReader.checkpoint\_id](https://docs.pytorch.org/docs/2.13/distributed.checkpoint.html#torch.distributed.checkpoint.FileSystemReader.checkpoint_id)

**产品支持情况**：

<!-- npu="910b" id401 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id401 -->
<!-- npu="A3" id402 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id402 -->
<!-- npu="950" id380 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id380 -->

</div>

</div>

### <code><i>class</i></code> torch.distributed.checkpoint.FileSystemWriter

<div style="margin-left: 2em">

**原生文档**：[torch.distributed.checkpoint.FileSystemWriter](https://pytorch.org/docs/2.13/distributed.checkpoint.html#torch.distributed.checkpoint.FileSystemWriter)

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

<a class="method_anchor" id="torch_distributed_checkpoint_FileSystemWriter_stage"></a>

> <font size="3">stage()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributed.checkpoint.FileSystemWriter.stage](https://pytorch.org/docs/2.13/distributed.checkpoint.html#torch.distributed.checkpoint.FileSystemWriter.stage)

**产品支持情况**：

<!-- npu="910b" id403 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id403 -->
<!-- npu="A3" id404 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id404 -->
<!-- npu="950" id405 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id405 -->

</div>

</div>

### <code><i>class</i></code> torch.distributed.checkpoint.DefaultSavePlanner

<div style="margin-left: 2em">

**原生文档**：[torch.distributed.checkpoint.DefaultSavePlanner](https://pytorch.org/docs/2.13/distributed.checkpoint.html#torch.distributed.checkpoint.DefaultSavePlanner)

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

<a class="method_anchor" id="torch_distributed_checkpoint_DefaultSavePlanner_lookup_object"></a>

> <font size="3">lookup_object()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributed.checkpoint.DefaultSavePlanner.lookup_object](https://pytorch.org/docs/2.13/distributed.checkpoint.html#torch.distributed.checkpoint.DefaultSavePlanner.lookup_object)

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

<a class="method_anchor" id="torch_distributed_checkpoint_DefaultSavePlanner_transform_object"></a>

> <font size="3">transform_object()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributed.checkpoint.DefaultSavePlanner.transform_object](https://pytorch.org/docs/2.13/distributed.checkpoint.html#torch.distributed.checkpoint.DefaultSavePlanner.transform_object)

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

</div>

### <code><i>class</i></code> torch.distributed.checkpoint.DefaultLoadPlanner

<div style="margin-left: 2em">

**原生文档**：[torch.distributed.checkpoint.DefaultLoadPlanner](https://pytorch.org/docs/2.13/distributed.checkpoint.html#torch.distributed.checkpoint.DefaultLoadPlanner)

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

<a class="method_anchor" id="torch_distributed_checkpoint_DefaultLoadPlanner_lookup_tensor"></a>

> <font size="3">lookup_tensor()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributed.checkpoint.DefaultLoadPlanner.lookup_tensor](https://pytorch.org/docs/2.13/distributed.checkpoint.html#torch.distributed.checkpoint.DefaultLoadPlanner.lookup_tensor)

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

</div>

<a class="method_anchor" id="torch_distributed_checkpoint_DefaultLoadPlanner_transform_tensor"></a>

> <font size="3">transform_tensor()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributed.checkpoint.DefaultLoadPlanner.transform_tensor](https://pytorch.org/docs/2.13/distributed.checkpoint.html#torch.distributed.checkpoint.DefaultLoadPlanner.transform_tensor)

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

</div>

</div>

<!-- npu="910b,A3" id261 -->
### torch.distributed.checkpoint.state_dict.get_state_dict

<div style="margin-left: 2em">

**原生文档**：[torch.distributed.checkpoint.state_dict.get_state_dict](https://pytorch.org/docs/2.13/distributed.checkpoint.html#torch.distributed.checkpoint.state_dict.get_state_dict)

**产品支持情况**：
<!-- end id261 -->

<!-- npu="910b" id55 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id55 -->
<!-- npu="A3" id56 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id56 -->

<!-- npu="910b,A3" id262 -->
</div>
<!-- end id262 -->

### <code><i>class</i></code> torch.distributed.checkpoint.metadata.MetadataIndex

<div style="margin-left: 2em">

**原生文档**：[torch.distributed.checkpoint.metadata.MetadataIndex](https://pytorch.org/docs/2.13/distributed.checkpoint.html#torch.distributed.checkpoint.metadata.MetadataIndex)

**产品支持情况**：

<!-- npu="910b" id184 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id184 -->
<!-- npu="A3" id185 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id185 -->
<!-- npu="950" id186 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id186 -->

</div>

<!-- npu="910b,A3" id263 -->
### torch.distributed.checkpoint.state_dict.get_model_state_dict

<div style="margin-left: 2em">

**原生文档**：[torch.distributed.checkpoint.state_dict.get_model_state_dict](https://pytorch.org/docs/2.13/distributed.checkpoint.html#torch.distributed.checkpoint.state_dict.get_model_state_dict)

**产品支持情况**：
<!-- end id263 -->

<!-- npu="910b" id58 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id58 -->
<!-- npu="A3" id59 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id59 -->

<!-- npu="910b,A3" id264 -->
</div>
<!-- end id264 -->

<!-- npu="910b,A3" id265 -->
### torch.distributed.checkpoint.state_dict.get_optimizer_state_dict

<div style="margin-left: 2em">

**原生文档**：[torch.distributed.checkpoint.state_dict.get_optimizer_state_dict](https://pytorch.org/docs/2.13/distributed.checkpoint.html#torch.distributed.checkpoint.state_dict.get_optimizer_state_dict)

**产品支持情况**：
<!-- end id265 -->

<!-- npu="910b" id61 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id61 -->
<!-- npu="A3" id62 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id62 -->

<!-- npu="910b,A3" id266 -->
</div>
<!-- end id266 -->

### <code><i>class</i></code> torch.distributed.checkpoint.planner.WriteItem

<div style="margin-left: 2em">

**原生文档**：[torch.distributed.checkpoint.planner.WriteItem](https://pytorch.org/docs/2.13/distributed.checkpoint.html#torch.distributed.checkpoint.planner.WriteItem)

**产品支持情况**：

<!-- npu="910b" id208 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id208 -->
<!-- npu="A3" id209 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id209 -->
<!-- npu="950" id373 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id373 -->
<!-- npu="910b,A3" id352 -->

<!-- npu="910b,A3" id301 -->
<a class="method_anchor" id="torch_distributed_checkpoint_planner_WriteItem_tensor_storage_size"></a>

> <font size="3">tensor_storage_size()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributed.checkpoint.planner.WriteItem.tensor_storage_size](https://pytorch.org/docs/2.13/distributed.checkpoint.html#torch.distributed.checkpoint.planner.WriteItem.tensor_storage_size)

**产品支持情况**：
<!-- end id301 -->

<!-- npu="910b" id211 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id211 -->
<!-- npu="A3" id212 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id212 -->

<!-- npu="910b,A3" id302 -->
</div>
<!-- end id302 -->
<!-- end id352 -->

</div>

<!-- npu="910b,A3" id267 -->
### torch.distributed.checkpoint.state_dict.set_state_dict

<div style="margin-left: 2em">

**原生文档**：[torch.distributed.checkpoint.state_dict.set_state_dict](https://pytorch.org/docs/2.13/distributed.checkpoint.html#torch.distributed.checkpoint.state_dict.set_state_dict)

**产品支持情况**：
<!-- end id267 -->

<!-- npu="910b" id64 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id64 -->
<!-- npu="A3" id65 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id65 -->

<!-- npu="910b,A3" id268 -->
</div>
<!-- end id268 -->

### <code><i>class</i></code> torch.distributed.checkpoint.hf_storage.HuggingFaceStorageReader

<div style="margin-left: 2em">

**原生文档**：[torch.distributed.checkpoint.hf_storage.HuggingFaceStorageReader](https://github.com/pytorch/pytorch/blob/v2.13.0/torch/distributed/checkpoint/hf_storage.py)

**产品支持情况**：

<!-- npu="910b" id333 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id333 -->
<!-- npu="A3" id334 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id334 -->
<!-- npu="950" id335 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id335 -->

</div>

### <code><i>class</i></code> torch.distributed.checkpoint.hf_storage.HuggingFaceStorageWriter

<div style="margin-left: 2em">

**原生文档**：[torch.distributed.checkpoint.hf_storage.HuggingFaceStorageWriter](https://github.com/pytorch/pytorch/blob/v2.13.0/torch/distributed/checkpoint/hf_storage.py)

**产品支持情况**：

<!-- npu="910b" id336 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id336 -->
<!-- npu="A3" id337 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id337 -->
<!-- npu="950" id338 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id338 -->

</div>

### <code><i>class</i></code> torch.distributed.checkpoint.quantized_hf_storage.QuantizedHuggingFaceStorageReader

<div style="margin-left: 2em">

**原生文档**：[torch.distributed.checkpoint.quantized_hf_storage.QuantizedHuggingFaceStorageReader](https://github.com/pytorch/pytorch/blob/v2.13.0/torch/distributed/checkpoint/quantized_hf_storage.py)

**产品支持情况**：

<!-- npu="910b" id339 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id339 -->
<!-- npu="A3" id340 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id340 -->
<!-- npu="950" id341 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id341 -->

</div>

### <code><i>class</i></code> torch.distributed.checkpoint.staging.AsyncStager

<div style="margin-left: 2em">

**原生文档**：[torch.distributed.checkpoint.staging.AsyncStager](https://pytorch.org/docs/2.13/distributed.checkpoint.html#torch.distributed.checkpoint.staging.AsyncStager)

**产品支持情况**：

<!-- npu="910b" id214 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id214 -->
<!-- npu="A3" id215 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id215 -->
<!-- npu="950" id374 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id374 -->
<a class="method_anchor" id="torch_distributed_checkpoint_staging_AsyncStager_should_synchronize_after_execute"></a>

> <font size="3">should_synchronize_after_execute()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributed.checkpoint.staging.AsyncStager.should_synchronize_after_execute](https://pytorch.org/docs/2.13/distributed.checkpoint.html#torch.distributed.checkpoint.staging.AsyncStager.should_synchronize_after_execute)

**产品支持情况**：

<!-- npu="910b" id217 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id217 -->
<!-- npu="A3" id218 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id218 -->
<!-- npu="950" id375 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id375 -->
</div>
<!-- npu="910b,A3" id358 -->

<!-- npu="910b,A3" id307 -->
<a class="method_anchor" id="torch_distributed_checkpoint_staging_AsyncStager_stage"></a>

> <font size="3">stage()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributed.checkpoint.staging.AsyncStager.stage](https://pytorch.org/docs/2.13/distributed.checkpoint.html#torch.distributed.checkpoint.staging.AsyncStager.stage)

**产品支持情况**：
<!-- end id307 -->

<!-- npu="910b" id220 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id220 -->
<!-- npu="A3" id221 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id221 -->

<!-- npu="910b,A3" id308 -->
</div>
<!-- end id308 -->

<!-- npu="910b,A3" id309 -->
<a class="method_anchor" id="torch_distributed_checkpoint_staging_AsyncStager_synchronize_staging"></a>

> <font size="3">synchronize_staging()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributed.checkpoint.staging.AsyncStager.synchronize_staging](https://pytorch.org/docs/2.13/distributed.checkpoint.html#torch.distributed.checkpoint.staging.AsyncStager.synchronize_staging)

**产品支持情况**：
<!-- end id309 -->

<!-- npu="910b" id223 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id223 -->
<!-- npu="A3" id224 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id224 -->

<!-- npu="910b,A3" id310 -->
</div>
<!-- end id310 -->
<!-- end id358 -->

</div>

<!-- npu="910b,A3" id269 -->
### torch.distributed.checkpoint.state_dict.set_model_state_dict

<div style="margin-left: 2em">

**原生文档**：[torch.distributed.checkpoint.state_dict.set_model_state_dict](https://pytorch.org/docs/2.13/distributed.checkpoint.html#torch.distributed.checkpoint.state_dict.set_model_state_dict)

**产品支持情况**：
<!-- end id269 -->

<!-- npu="910b" id67 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id67 -->
<!-- npu="A3" id68 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id68 -->

<!-- npu="910b,A3" id270 -->
</div>
<!-- end id270 -->

<!-- npu="910b,A3" id271 -->
### torch.distributed.checkpoint.state_dict.set_optimizer_state_dict

<div style="margin-left: 2em">

**原生文档**：[torch.distributed.checkpoint.state_dict.set_optimizer_state_dict](https://pytorch.org/docs/2.13/distributed.checkpoint.html#torch.distributed.checkpoint.state_dict.set_optimizer_state_dict)

**产品支持情况**：
<!-- end id271 -->

<!-- npu="910b" id70 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id70 -->
<!-- npu="A3" id71 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id71 -->

<!-- npu="910b,A3" id272 -->
</div>
<!-- end id272 -->

### <code><i>class</i></code> torch.distributed.checkpoint.state_dict.StateDictOptions

<div style="margin-left: 2em">

**原生文档**：[torch.distributed.checkpoint.state_dict.StateDictOptions](https://pytorch.org/docs/2.13/distributed.checkpoint.html#torch.distributed.checkpoint.state_dict.StateDictOptions)

**产品支持情况**：

<!-- npu="910b" id226 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id226 -->
<!-- npu="A3" id227 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id227 -->
<!-- npu="950" id376 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id376 -->

</div>

### torch.distributed.checkpoint.format_utils.dcp_to_torch_save

<div style="margin-left: 2em">

**原生文档**：[torch.distributed.checkpoint.format_utils.dcp_to_torch_save](https://docs.pytorch.org/docs/2.13/distributed.checkpoint.html#torch.distributed.checkpoint.format_utils.dcp_to_torch_save)

**产品支持情况**：

<!-- npu="910b" id321 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id321 -->
<!-- npu="A3" id322 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id322 -->
<!-- npu="950" id323 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id323 -->

</div>

### torch.distributed.checkpoint.format_utils.torch_save_to_dcp

<div style="margin-left: 2em">

**原生文档**：[torch.distributed.checkpoint.format_utils.torch_save_to_dcp](https://docs.pytorch.org/docs/2.13/distributed.checkpoint.html#torch.distributed.checkpoint.format_utils.torch_save_to_dcp)

**产品支持情况**：

<!-- npu="910b" id330 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id330 -->
<!-- npu="A3" id331 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id331 -->
<!-- npu="950" id332 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id332 -->

</div>

### <code><i>class</i></code> torch.distributed.checkpoint.format_utils.DynamicMetaLoadPlanner

<div style="margin-left: 2em">

**原生文档**：[torch.distributed.checkpoint.format_utils.DynamicMetaLoadPlanner](https://pytorch.org/docs/2.13/distributed.checkpoint.html#torch.distributed.checkpoint.format_utils.DynamicMetaLoadPlanner)

**产品支持情况**：

<!-- npu="910b" id97 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id97 -->
<!-- npu="A3" id98 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id98 -->
<!-- npu="950" id377 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id377 -->
<a class="method_anchor" id="torch_distributed_checkpoint_format_utils_DynamicMetaLoadPlanner_set_up_planner"></a>

> <font size="3">set_up_planner()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributed.checkpoint.format_utils.DynamicMetaLoadPlanner.set_up_planner](https://docs.pytorch.org/docs/2.13/distributed.checkpoint.html#torch.distributed.checkpoint.format_utils.DynamicMetaLoadPlanner.set_up_planner)

**产品支持情况**：

<!-- npu="910b" id383 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id383 -->
<!-- npu="A3" id384 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id384 -->
<!-- npu="950" id385 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id385 -->

</div>

</div>
