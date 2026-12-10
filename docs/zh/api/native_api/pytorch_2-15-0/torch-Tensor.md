# torch.Tensor

> [!NOTE]
>
> - 若API标注有“限制与说明”，表示该API在昇腾NPU上的支持度和原生版本存在差异，请务必查阅具体说明，以确保适配昇腾NPU平台。
> - 本支持清单的范围以[PyTorch社区文档](https://docs.pytorch.org/docs/2.15/)为准，社区文档中未列出的接口不在本清单范围内；已在社区文档中存在但未收录于本清单的API尚未验证，请谨慎使用，我们将在验证完成后更新文档。
> - 产品支持范围说明：文档中仅提供已验证的产品信息，未经过验证的产品暂不纳入。
> - 目录下罗列的模块和原生文档一致，对于模块的相关说明请查看原生文档[torch.Tensor](https://docs.pytorch.org/docs/2.15/tensors.html)。

<div style="border:1px solid #d1d5da;margin:10px 0;padding:16px 20px;background-color:#f3f4f5;border-radius:.25rem">
<div style="margin: 8px 0"><font size="5"><b>目录</b></font></div>

- [Tensor class reference](#tensor-class-reference)

</div>

<div style="display:none;">

## &#8203;torch.Tensor

</div>

## Tensor class reference

<!-- npu="910b,A3,950" id1413 -->
### <code><i>class</i></code> torch.Tensor
<!-- end id1413 -->

<div style="margin-left: 2em">

<!-- npu="910b,A3" id1414 -->
**原生文档**：[torch.Tensor](https://docs.pytorch.org/docs/2.15/tensors.html)

**产品支持情况**：
<!-- end id1414 -->

<!-- npu="910b" id1 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id2 -->

<!-- npu="910b,A3" id1415 -->
<a class="method_anchor" id="torch_Tensor_T"></a>

> <font size="3">T</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.T](https://docs.pytorch.org/docs/2.15/tensors.html#torch.Tensor.T)

**产品支持情况**：
<!-- end id1415 -->

<!-- npu="910b" id4 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id4 -->
<!-- npu="A3" id5 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id5 -->

<!-- npu="910b,A3" id1416 -->
**限制与说明**： `self`仅支持bf16，fp16，fp32，fp64，uint8，int8，int16，int32，int64，bool，complex64，complex128

</div>
<!-- end id1416 -->

<a class="method_anchor" id="torch_Tensor_H"></a>

> <font size="3">H</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.H](https://docs.pytorch.org/docs/2.15/tensors.html#torch.Tensor.H)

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

<a class="method_anchor" id="torch_Tensor_bitwise_left_shift_"></a>

> <font size="3">bitwise_left_shift_()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.Tensor.bitwise\_left\_shift\_](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.bitwise_left_shift_.html#torch.Tensor.bitwise_left_shift_)

**产品支持情况**：

<!-- npu="910b" id1525 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1525 -->
<!-- npu="A3" id1526 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1526 -->
<!-- npu="950" id1527 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1527 -->

</div>

<a class="method_anchor" id="torch_Tensor_bitwise_right_shift"></a>

> <font size="3">bitwise_right_shift()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.Tensor.bitwise\_right\_shift](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.bitwise_right_shift.html#torch.Tensor.bitwise_right_shift)

**产品支持情况**：

<!-- npu="910b" id1528 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1528 -->
<!-- npu="A3" id1529 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1529 -->
<!-- npu="950" id1530 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1530 -->

</div>

<a class="method_anchor" id="torch_Tensor_bitwise_right_shift_"></a>

> <font size="3">bitwise_right_shift_()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.Tensor.bitwise\_right\_shift\_](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.bitwise_right_shift_.html#torch.Tensor.bitwise_right_shift_)

**产品支持情况**：

<!-- npu="910b" id1531 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1531 -->
<!-- npu="A3" id1532 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1532 -->
<!-- npu="950" id1533 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1533 -->

</div>

<a class="method_anchor" id="torch_Tensor_cholesky_solve"></a>

> <font size="3">cholesky_solve()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.Tensor.cholesky\_solve](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.cholesky_solve.html#torch.Tensor.cholesky_solve)

**产品支持情况**：

<!-- npu="910b" id1534 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1534 -->
<!-- npu="A3" id1535 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1535 -->
<!-- npu="950" id1536 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1536 -->

</div>

<a class="method_anchor" id="torch_Tensor_conj_physical"></a>

> <font size="3">conj_physical()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.Tensor.conj\_physical](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.conj_physical.html#torch.Tensor.conj_physical)

**产品支持情况**：

<!-- npu="910b" id1537 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1537 -->
<!-- npu="A3" id1538 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1538 -->
<!-- npu="950" id1539 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1539 -->

</div>

<a class="method_anchor" id="torch_Tensor_conj_physical_"></a>

> <font size="3">conj_physical_()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.Tensor.conj\_physical\_](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.conj_physical_.html#torch.Tensor.conj_physical_)

**产品支持情况**：

<!-- npu="910b" id1540 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1540 -->
<!-- npu="A3" id1541 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1541 -->
<!-- npu="950" id1542 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1542 -->

</div>

<a class="method_anchor" id="torch_Tensor_det"></a>

> <font size="3">det()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.Tensor.det](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.det.html#torch.Tensor.det)

**产品支持情况**：

<!-- npu="910b" id1543 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1543 -->
<!-- npu="A3" id1544 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1544 -->
<!-- npu="950" id1545 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1545 -->

</div>

<a class="method_anchor" id="torch_Tensor_digamma"></a>

> <font size="3">digamma()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.Tensor.digamma](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.digamma.html#torch.Tensor.digamma)

**产品支持情况**：

<!-- npu="910b" id1546 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1546 -->
<!-- npu="A3" id1547 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1547 -->
<!-- npu="950" id1548 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1548 -->

</div>

<a class="method_anchor" id="torch_Tensor_frexp"></a>

> <font size="3">frexp()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.Tensor.frexp](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.frexp.html#torch.Tensor.frexp)

**产品支持情况**：

<!-- npu="910b" id1549 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1549 -->
<!-- npu="A3" id1550 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1550 -->
<!-- npu="950" id1551 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1551 -->

</div>

<a class="method_anchor" id="torch_Tensor_gcd"></a>

> <font size="3">gcd()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.Tensor.gcd](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.gcd.html#torch.Tensor.gcd)

**产品支持情况**：

<!-- npu="910b" id1552 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1552 -->
<!-- npu="A3" id1553 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1553 -->
<!-- npu="950" id1554 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1554 -->

</div>

<a class="method_anchor" id="torch_Tensor_gcd_"></a>

> <font size="3">gcd_()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.Tensor.gcd\_](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.gcd_.html#torch.Tensor.gcd_)

**产品支持情况**：

<!-- npu="910b" id1555 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1555 -->
<!-- npu="A3" id1556 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1556 -->
<!-- npu="950" id1557 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1557 -->

</div>

<a class="method_anchor" id="torch_Tensor_geqrf"></a>

> <font size="3">geqrf()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.Tensor.geqrf](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.geqrf.html#torch.Tensor.geqrf)

**产品支持情况**：

<!-- npu="910b" id1558 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1558 -->
<!-- npu="A3" id1559 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1559 -->
<!-- npu="950" id1560 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1560 -->

</div>

<a class="method_anchor" id="torch_Tensor_histogram"></a>

> <font size="3">histogram()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.Tensor.histogram](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.histogram.html#torch.Tensor.histogram)

**产品支持情况**：

<!-- npu="910b" id1561 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1561 -->
<!-- npu="A3" id1562 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1562 -->
<!-- npu="950" id1563 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1563 -->

</div>

<a class="method_anchor" id="torch_Tensor_hypot"></a>

> <font size="3">hypot()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.Tensor.hypot](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.hypot.html#torch.Tensor.hypot)

**产品支持情况**：

<!-- npu="910b" id1564 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1564 -->
<!-- npu="A3" id1565 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1565 -->
<!-- npu="950" id1566 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1566 -->

</div>

<a class="method_anchor" id="torch_Tensor_lcm_"></a>

> <font size="3">lcm_()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.Tensor.lcm\_](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.lcm_.html#torch.Tensor.lcm_)

**产品支持情况**：

<!-- npu="910b" id1567 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1567 -->
<!-- npu="A3" id1568 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1568 -->
<!-- npu="950" id1569 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1569 -->

</div>

<a class="method_anchor" id="torch_Tensor_log_normal_"></a>

> <font size="3">log_normal_()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.Tensor.log\_normal\_](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.log_normal_.html#torch.Tensor.log_normal_)

**产品支持情况**：

<!-- npu="910b" id1570 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1570 -->
<!-- npu="A3" id1571 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1571 -->
<!-- npu="950" id1572 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1572 -->

</div>

<a class="method_anchor" id="torch_Tensor_logdet"></a>

> <font size="3">logdet()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.Tensor.logdet](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.logdet.html#torch.Tensor.logdet)

**产品支持情况**：

<!-- npu="910b" id1573 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1573 -->
<!-- npu="A3" id1574 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1574 -->
<!-- npu="950" id1575 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1575 -->

</div>

<a class="method_anchor" id="torch_Tensor_mT"></a>

> <font size="3">mT</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.mT](https://docs.pytorch.org/docs/2.15/tensors.html#torch.Tensor.mT)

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

<a class="method_anchor" id="torch_Tensor_mH"></a>

> <font size="3">mH</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.mH](https://docs.pytorch.org/docs/2.15/tensors.html#torch.Tensor.mH)

**产品支持情况**：

<!-- npu="910b" id13 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id13 -->
<!-- npu="A3" id14 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id14 -->
<!-- npu="950" id15 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id15 -->

</div>

<a class="method_anchor" id="torch_Tensor_matrix_exp"></a>

> <font size="3">matrix_exp()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.Tensor.matrix\_exp](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.matrix_exp.html#torch.Tensor.matrix_exp)

**产品支持情况**：

<!-- npu="910b" id1576 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1576 -->
<!-- npu="A3" id1577 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1577 -->
<!-- npu="950" id1578 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1578 -->

</div>

<a class="method_anchor" id="torch_Tensor_module_load"></a>

> <font size="3">module_load()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.Tensor.module\_load](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.module_load.html#torch.Tensor.module_load)

**产品支持情况**：

<!-- npu="910b" id1579 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1579 -->
<!-- npu="A3" id1580 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1580 -->
<!-- npu="950" id1581 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1581 -->

</div>

<a class="method_anchor" id="torch_Tensor_mvlgamma"></a>

> <font size="3">mvlgamma()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.Tensor.mvlgamma](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.mvlgamma.html#torch.Tensor.mvlgamma)

**产品支持情况**：

<!-- npu="910b" id1582 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1582 -->
<!-- npu="A3" id1583 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1583 -->
<!-- npu="950" id1584 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1584 -->

</div>

<a class="method_anchor" id="torch_Tensor_nanmedian"></a>

> <font size="3">nanmedian()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.Tensor.nanmedian](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.nanmedian.html#torch.Tensor.nanmedian)

**产品支持情况**：

<!-- npu="910b" id1585 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1585 -->
<!-- npu="A3" id1586 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1586 -->
<!-- npu="950" id1587 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1587 -->

</div>

<a class="method_anchor" id="torch_Tensor_new_tensor"></a>

> <font size="3">new_tensor()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.new_tensor](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.new_tensor.html)

**产品支持情况**：

<!-- npu="910b" id16 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id16 -->
<!-- npu="A3" id17 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id17 -->
<!-- npu="950" id18 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id18 -->

</div>

<a class="method_anchor" id="torch_Tensor_new_full"></a>

> <font size="3">new_full()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.new_full](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.new_full.html)

**产品支持情况**：

<!-- npu="910b" id19 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id19 -->
<!-- npu="A3" id20 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id20 -->
<!-- npu="950" id21 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id21 -->

**限制与说明**： `self`仅支持int64

</div>

<a class="method_anchor" id="torch_Tensor_new_empty"></a>

> <font size="3">new_empty()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.new_empty](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.new_empty.html)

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

**限制与说明**： `self`仅支持fp32

</div>

<a class="method_anchor" id="torch_Tensor_new_ones"></a>

> <font size="3">new_ones()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.new_ones](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.new_ones.html)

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

**限制与说明**： `self`仅支持fp32

</div>

<a class="method_anchor" id="torch_Tensor_new_zeros"></a>

> <font size="3">new_zeros()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.new_zeros](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.new_zeros.html)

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

**限制与说明**： `self`仅支持fp32

</div>

<a class="method_anchor" id="torch_Tensor_is_cuda"></a>

> <font size="3">is_cuda()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.is_cuda](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.is_cuda.html)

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

<!-- npu="910b,A3" id1417 -->
<a class="method_anchor" id="torch_Tensor_is_quantized"></a>

> <font size="3">is_quantized()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.is_quantized](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.is_quantized.html)

**产品支持情况**：
<!-- end id1417 -->

<!-- npu="910b" id34 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id34 -->
<!-- npu="A3" id35 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id35 -->

<!-- npu="910b,A3" id1418 -->
</div>
<!-- end id1418 -->

<a class="method_anchor" id="torch_Tensor_is_meta"></a>

> <font size="3">is_meta()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.is_meta](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.is_meta.html)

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

<a class="method_anchor" id="torch_Tensor_device"></a>

> <font size="3">device()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.device](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.device.html)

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

<a class="method_anchor" id="torch_Tensor_grad"></a>

> <font size="3">grad()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.grad](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.grad.html)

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

**限制与说明**： `self`仅支持fp32

</div>

<a class="method_anchor" id="torch_Tensor_ndim"></a>

> <font size="3">ndim()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.ndim](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.ndim.html)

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

**限制与说明**： `self`仅支持fp32

</div>

<a class="method_anchor" id="torch_Tensor_nextafter"></a>

> <font size="3">nextafter()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.Tensor.nextafter](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.nextafter.html#torch.Tensor.nextafter)

**产品支持情况**：

<!-- npu="910b" id1588 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1588 -->
<!-- npu="A3" id1589 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1589 -->
<!-- npu="950" id1590 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1590 -->

</div>

<a class="method_anchor" id="torch_Tensor_orgqr"></a>

> <font size="3">orgqr()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.Tensor.orgqr](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.orgqr.html#torch.Tensor.orgqr)

**产品支持情况**：

<!-- npu="910b" id1591 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1591 -->
<!-- npu="A3" id1592 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1592 -->
<!-- npu="950" id1593 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1593 -->

</div>

<a class="method_anchor" id="torch_Tensor_ormqr"></a>

> <font size="3">ormqr()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.Tensor.ormqr](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.ormqr.html#torch.Tensor.ormqr)

**产品支持情况**：

<!-- npu="910b" id1594 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1594 -->
<!-- npu="A3" id1595 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1595 -->
<!-- npu="950" id1596 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1596 -->

</div>

<a class="method_anchor" id="torch_Tensor_q_per_channel_axis"></a>

> <font size="3">q_per_channel_axis()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.Tensor.q\_per\_channel\_axis](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.q_per_channel_axis.html#torch.Tensor.q_per_channel_axis)

**产品支持情况**：

<!-- npu="910b" id1597 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1597 -->
<!-- npu="A3" id1598 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1598 -->
<!-- npu="950" id1599 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1599 -->

</div>

<a class="method_anchor" id="torch_Tensor_q_per_channel_scales"></a>

> <font size="3">q_per_channel_scales()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.Tensor.q\_per\_channel\_scales](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.q_per_channel_scales.html#torch.Tensor.q_per_channel_scales)

**产品支持情况**：

<!-- npu="910b" id1600 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1600 -->
<!-- npu="A3" id1601 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1601 -->
<!-- npu="950" id1602 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1602 -->

</div>

<a class="method_anchor" id="torch_Tensor_q_per_channel_zero_points"></a>

> <font size="3">q_per_channel_zero_points()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.Tensor.q\_per\_channel\_zero\_points](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.q_per_channel_zero_points.html#torch.Tensor.q_per_channel_zero_points)

**产品支持情况**：

<!-- npu="910b" id1603 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1603 -->
<!-- npu="A3" id1604 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1604 -->
<!-- npu="950" id1605 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1605 -->

</div>

<a class="method_anchor" id="torch_Tensor_q_scale"></a>

> <font size="3">q_scale()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.Tensor.q\_scale](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.q_scale.html#torch.Tensor.q_scale)

**产品支持情况**：

<!-- npu="910b" id1606 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1606 -->
<!-- npu="A3" id1607 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1607 -->
<!-- npu="950" id1608 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1608 -->

</div>

<a class="method_anchor" id="torch_Tensor_q_zero_point"></a>

> <font size="3">q_zero_point()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.Tensor.q\_zero\_point](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.q_zero_point.html#torch.Tensor.q_zero_point)

**产品支持情况**：

<!-- npu="910b" id1609 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1609 -->
<!-- npu="A3" id1610 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1610 -->
<!-- npu="950" id1611 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1611 -->

</div>

<a class="method_anchor" id="torch_Tensor_real"></a>

> <font size="3">real()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.real](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.real.html)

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

<a class="method_anchor" id="torch_Tensor_imag"></a>

> <font size="3">imag()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.imag](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.imag.html)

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

<a class="method_anchor" id="torch_Tensor_nbytes"></a>

> <font size="3">nbytes()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.nbytes](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.nbytes.html)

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

<a class="method_anchor" id="torch_Tensor_itemsize"></a>

> <font size="3">itemsize()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.itemsize](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.itemsize.html)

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

</div>

<a class="method_anchor" id="torch_Tensor_abs"></a>

> <font size="3">abs()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.abs](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.abs.html)

**产品支持情况**：

<!-- npu="910b" id61 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id61 -->
<!-- npu="A3" id62 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id62 -->
<!-- npu="950" id63 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id63 -->

**限制与说明**： `self`仅支持bf16，fp16，fp32，fp64，uint8，int8，int16，int32，int64，bool

</div>

<a class="method_anchor" id="torch_Tensor_abs_"></a>

> <font size="3">abs_()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.abs_](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.abs_.html)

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

**限制与说明**： `self`仅支持bf16，fp16，fp32，uint8，int8，int16，int32，int64

</div>

<a class="method_anchor" id="torch_Tensor_absolute"></a>

> <font size="3">absolute()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.absolute](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.absolute.html)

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

**限制与说明**： `self`仅支持bf16，fp16，fp32，fp64，uint8，int8，int16，int32，int64，bool

</div>

<a class="method_anchor" id="torch_Tensor_absolute_"></a>

> <font size="3">absolute_()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.absolute_](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.absolute_.html)

**产品支持情况**：

<!-- npu="910b" id70 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id70 -->
<!-- npu="A3" id71 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id71 -->
<!-- npu="950" id72 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id72 -->

**限制与说明**： `self`仅支持fp16，fp32，uint8，int8，int16，int32，int64

</div>

<a class="method_anchor" id="torch_Tensor_acos"></a>

> <font size="3">acos()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.acos](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.acos.html)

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

**限制与说明**：

- `self`仅支持fp16，fp32，uint8，int8，int16，int32，int64，bool
- 可能回退至CPU执行

</div>

<a class="method_anchor" id="torch_Tensor_acos_"></a>

> <font size="3">acos_()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.acos_](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.acos_.html)

**产品支持情况**：

<!-- npu="910b" id76 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id76 -->
<!-- npu="A3" id77 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id77 -->
<!-- npu="950" id78 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id78 -->

**限制与说明**：

- `self`仅支持fp16，fp32，fp64

<!-- npu="A3" id79 -->
- <term>Atlas A3训练系列产品</term>额外支持bf16
<!-- end id79 -->

</div>

<a class="method_anchor" id="torch_Tensor_arccos"></a>

> <font size="3">arccos()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.arccos](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.arccos.html)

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

**限制与说明**： `self`仅支持fp16，fp32，uint8，int8，int16，int32，int64，bool

</div>

<a class="method_anchor" id="torch_Tensor_arccos_"></a>

> <font size="3">arccos_()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.arccos_](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.arccos_.html)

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

**限制与说明**：

- `self`仅支持fp16，fp32，fp64

<!-- npu="A3" id86 -->
- <term>Atlas A3训练系列产品</term>额外支持bf16
<!-- end id86 -->

</div>

<a class="method_anchor" id="torch_Tensor_add"></a>

> <font size="3">add()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.add](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.add.html)

**产品支持情况**：

<!-- npu="910b" id87 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id87 -->
<!-- npu="A3" id88 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id88 -->
<!-- npu="950" id89 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id89 -->

**限制与说明**： `self`仅支持bf16，fp16，fp32，uint8，int8，int16，int32，int64，bool

</div>

<a class="method_anchor" id="torch_Tensor_add_"></a>

> <font size="3">add_()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.add_](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.add_.html)

**产品支持情况**：

<!-- npu="910b" id90 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id90 -->
<!-- npu="A3" id91 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id91 -->
<!-- npu="950" id92 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id92 -->

**限制与说明**： `self`仅支持bf16，fp16，fp32，uint8，int8，int16，int32，int64，bool

</div>

<a class="method_anchor" id="torch_Tensor_addbmm"></a>

> <font size="3">addbmm()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.addbmm](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.addbmm.html)

**产品支持情况**：

<!-- npu="910b" id93 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id93 -->
<!-- npu="A3" id94 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id94 -->
<!-- npu="950" id95 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id95 -->

**限制与说明**： `self`仅支持fp16，fp32

</div>

<a class="method_anchor" id="torch_Tensor_addbmm_"></a>

> <font size="3">addbmm_()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.addbmm_](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.addbmm_.html)

**产品支持情况**：

<!-- npu="910b" id96 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id96 -->
<!-- npu="A3" id97 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id97 -->
<!-- npu="950" id98 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id98 -->

**限制与说明**： `self`仅支持fp16，fp32

</div>

<a class="method_anchor" id="torch_Tensor_addcdiv"></a>

> <font size="3">addcdiv()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.addcdiv](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.addcdiv.html)

**产品支持情况**：

<!-- npu="910b" id99 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id99 -->
<!-- npu="A3" id100 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id100 -->
<!-- npu="950" id101 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id101 -->

**限制与说明**：

- `self`仅支持bf16，fp16，fp32，int64
- int64类型不支持三个`tensor`同时广播

</div>

<a class="method_anchor" id="torch_Tensor_addcdiv_"></a>

> <font size="3">addcdiv_()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.addcdiv_](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.addcdiv_.html)

**产品支持情况**：

<!-- npu="910b" id102 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id102 -->
<!-- npu="A3" id103 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id103 -->
<!-- npu="950" id104 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id104 -->

**限制与说明**：

<!-- npu="A3,910b" id105 -->
- <term>Atlas A2训练系列产品</term>/<term>Atlas A3训练系列产品</term>：`self`仅支持bf16，fp16，fp32，fp64
<!-- end id105 -->
- int64类型不支持三个`tensor`同时广播

</div>

<a class="method_anchor" id="torch_Tensor_addcmul"></a>

> <font size="3">addcmul()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.addcmul](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.addcmul.html)

**产品支持情况**：

<!-- npu="910b" id107 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id107 -->
<!-- npu="A3" id108 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id108 -->
<!-- npu="950" id109 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id109 -->

**限制与说明**：

- `self`仅支持fp16，fp32，int64
- int64类型不支持三个`tensor`同时广播

</div>

<a class="method_anchor" id="torch_Tensor_addcmul_"></a>

> <font size="3">addcmul_()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.addcmul_](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.addcmul_.html)

**产品支持情况**：

<!-- npu="910b" id110 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id110 -->
<!-- npu="A3" id111 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id111 -->
<!-- npu="950" id112 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id112 -->

**限制与说明**：

<!-- npu="A3,910b" id113 -->
- <term>Atlas A2训练系列产品</term>/<term>Atlas A3训练系列产品</term>：`self`仅支持bf16，fp16，fp32，fp64，uint8，int8，int32，int64
<!-- end id113 -->
- int64类型不支持三个`tensor`同时广播

</div>

<a class="method_anchor" id="torch_Tensor_addmm"></a>

> <font size="3">addmm()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.addmm](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.addmm.html)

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

**限制与说明**：

- `self`仅支持fp16，fp32

<!-- npu="950" id1386 -->
- 在<term>Ascend 950DT系列产品</term>上，左、右矩阵`2d/fp32/nd`输入，默认（不设置`cube_math_type`与`allow_hf32`时）或者设置`cube_math_type`为`USE_FP32_ADD`，将使能高精度`fp32 vector`，此模式下将提升精度，但性能可能会降低。若`cube_math_type`设置为`KEEP_DTYPE`，将使能高性能`fp32 cube`，此模式下`fp32`输入的计算结果与GPU实现及<term>Atlas A2训练系列产品</term>/<term>Atlas A3训练系列产品</term>可能存在精度差异。
<!-- end id1386 -->

</div>

<a class="method_anchor" id="torch_Tensor_addmm_"></a>

> <font size="3">addmm_()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.addmm_](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.addmm_.html)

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

**限制与说明**：

- `self`仅支持fp16，fp32

<!-- npu="950" id1631 -->
- 在<term>Ascend 950DT系列产品</term>上，左、右矩阵`2d/fp32/nd`输入，默认（不设置`cube_math_type`与`allow_hf32`时）或者设置`cube_math_type`为`USE_FP32_ADD`，将使能高精度`fp32 vector`，此模式下将提升精度，但性能可能会降低。若`cube_math_type`设置为`KEEP_DTYPE`，将使能高性能`fp32 cube`，此模式下`fp32`输入的计算结果与GPU实现及<term>Atlas A2训练系列产品</term>/<term>Atlas A3训练系列产品</term>可能存在精度差异。
<!-- end id1631 -->

</div>

<a class="method_anchor" id="torch_Tensor_addmv"></a>

> <font size="3">addmv()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.addmv](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.addmv.html)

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

**限制与说明**： `self`仅支持fp16，fp32，uint8，int8，int16，int32，int64

</div>

<a class="method_anchor" id="torch_Tensor_addmv_"></a>

> <font size="3">addmv_()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.addmv_](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.addmv_.html)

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

**限制与说明**： `self`仅支持fp16，fp32，uint8，int8，int16，int32，int64

</div>

<a class="method_anchor" id="torch_Tensor_addr"></a>

> <font size="3">addr()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.addr](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.addr.html)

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

**限制与说明**： `self`仅支持fp16，fp32，uint8，int8，int16，int32，int64，bool

</div>

<a class="method_anchor" id="torch_Tensor_addr_"></a>

> <font size="3">addr_()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.addr_](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.addr_.html)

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

**限制与说明**： `self`仅支持fp16，fp32，uint8，int8，int16，int32，int64，bool

</div>

<a class="method_anchor" id="torch_Tensor_adjoint"></a>

> <font size="3">adjoint()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.adjoint](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.adjoint.html)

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

<a class="method_anchor" id="torch_Tensor_allclose"></a>

> <font size="3">allclose()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.allclose](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.allclose.html)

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

**限制与说明**： `self`仅支持fp16，fp32，uint8，int8，int16，int32，int64，bool

</div>

<a class="method_anchor" id="torch_Tensor_amax"></a>

> <font size="3">amax()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.amax](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.amax.html)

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

**限制与说明**： `self`仅支持fp16，fp32，uint8，int8，int16，int32，int64，bool

</div>

<a class="method_anchor" id="torch_Tensor_amin"></a>

> <font size="3">amin()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.amin](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.amin.html)

**产品支持情况**：

<!-- npu="910b" id145 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id145 -->
<!-- npu="A3" id146 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id146 -->
<!-- npu="950" id147 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id147 -->

**限制与说明**： `self`仅支持fp16，fp32，uint8，int8，int16，int32，int64，bool

</div>

<a class="method_anchor" id="torch_Tensor_aminmax"></a>

> <font size="3">aminmax()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.aminmax](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.aminmax.html)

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

**限制与说明**： `self`仅支持fp16，fp32，uint8，int8，int16，int32，int64，bool

</div>

<a class="method_anchor" id="torch_Tensor_angle"></a>

> <font size="3">angle()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.angle](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.angle.html)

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

**限制与说明**： `self`仅支持fp16，fp32，uint8，int8，int16，int32，int64，bool，complex64

</div>

<a class="method_anchor" id="torch_Tensor_apply_"></a>

> <font size="3">apply_()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.apply_](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.apply_.html)

**产品支持情况**：

<!-- npu="910b" id154 -->
- <term>Atlas A2训练系列产品</term>：暂不支持
<!-- end id154 -->
<!-- npu="A3" id155 -->
- <term>Atlas A3训练系列产品</term>：暂不支持
<!-- end id155 -->
<!-- npu="950" id156 -->
- <term>Ascend 950DT系列产品</term>：暂不支持
<!-- end id156 -->

**限制与说明**：仅支持CPU张量，对NPU张量调用时会报错。

</div>

<a class="method_anchor" id="torch_Tensor_argmax"></a>

> <font size="3">argmax()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.argmax](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.argmax.html)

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

**限制与说明**： `self`仅支持bf16，fp16，fp32，fp64，uint8，int8，int16，int32，int64

</div>

<a class="method_anchor" id="torch_Tensor_argmin"></a>

> <font size="3">argmin()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.argmin](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.argmin.html)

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

**限制与说明**： `self`仅支持fp16，fp32，uint8，int8，int16，int32，int64

</div>

<a class="method_anchor" id="torch_Tensor_argsort"></a>

> <font size="3">argsort()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.argsort](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.argsort.html)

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

**限制与说明**：

- `self`仅支持fp16，fp32，uint8，int8，int16，int32，int64

<!-- npu="950" id166 -->
- 针对<term>Ascend 950DT系列产品</term>，由于底层实现限制，`"stable"`仅支持True，若设置为False，执行时会被自动修改为True
<!-- end id166 -->

</div>

<a class="method_anchor" id="torch_Tensor_argwhere"></a>

> <font size="3">argwhere()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.argwhere](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.argwhere.html)

**产品支持情况**：

<!-- npu="910b" id167 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id167 -->
<!-- npu="A3" id168 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id168 -->
<!-- npu="950" id169 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id169 -->

**限制与说明**： `self`仅支持bf16，fp16，fp32，uint8，int8，int16，int32，int64，bool

</div>

<a class="method_anchor" id="torch_Tensor_asin"></a>

> <font size="3">asin()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.asin](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.asin.html)

**产品支持情况**：

<!-- npu="910b" id170 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id170 -->
<!-- npu="A3" id171 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id171 -->
<!-- npu="950" id172 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id172 -->

**限制与说明**： `self`仅支持fp16，fp32，uint8，int8，int16，int32，int64，bool

</div>

<a class="method_anchor" id="torch_Tensor_asin_"></a>

> <font size="3">asin_()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.asin_](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.asin_.html)

**产品支持情况**：

<!-- npu="910b" id173 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id173 -->
<!-- npu="A3" id174 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id174 -->
<!-- npu="950" id175 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id175 -->

**限制与说明**： `self`仅支持fp16，fp32

</div>

<a class="method_anchor" id="torch_Tensor_arcsin"></a>

> <font size="3">arcsin()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.arcsin](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.arcsin.html)

**产品支持情况**：

<!-- npu="910b" id176 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id176 -->
<!-- npu="A3" id177 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id177 -->
<!-- npu="950" id178 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id178 -->

**限制与说明**： `self`仅支持fp16，fp32，uint8，int8，int16，int32，int64，bool

</div>

<a class="method_anchor" id="torch_Tensor_arcsin_"></a>

> <font size="3">arcsin_()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.arcsin_](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.arcsin_.html)

**产品支持情况**：

<!-- npu="910b" id179 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id179 -->
<!-- npu="A3" id180 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id180 -->
<!-- npu="950" id181 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id181 -->

**限制与说明**： `self`仅支持fp16，fp32

</div>

<a class="method_anchor" id="torch_Tensor_as_strided"></a>

> <font size="3">as_strided()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.as_strided](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.as_strided.html)

**产品支持情况**：

<!-- npu="910b" id182 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id182 -->
<!-- npu="A3" id183 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id183 -->
<!-- npu="950" id184 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id184 -->

**限制与说明**： `self`仅支持bf16，fp16，fp32，fp64，uint8，int8，int16，int32，int64，bool，complex64，complex128

</div>

<a class="method_anchor" id="torch_Tensor_atan"></a>

> <font size="3">atan()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.atan](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.atan.html)

**产品支持情况**：

<!-- npu="910b" id185 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id185 -->
<!-- npu="A3" id186 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id186 -->
<!-- npu="950" id187 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id187 -->

**限制与说明**： `self`仅支持fp16，fp32，uint8，int8，int16，int32，int64，bool

</div>

<a class="method_anchor" id="torch_Tensor_atan_"></a>

> <font size="3">atan_()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.atan_](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.atan_.html)

**产品支持情况**：

<!-- npu="910b" id188 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id188 -->
<!-- npu="A3" id189 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id189 -->
<!-- npu="950" id190 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id190 -->

**限制与说明**： `self`仅支持fp16，fp32

</div>

<a class="method_anchor" id="torch_Tensor_arctan"></a>

> <font size="3">arctan()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.arctan](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.arctan.html)

**产品支持情况**：

<!-- npu="910b" id191 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id191 -->
<!-- npu="A3" id192 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id192 -->
<!-- npu="950" id193 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id193 -->

**限制与说明**： `self`仅支持fp16，fp32，uint8，int8，int16，int32，int64，bool

</div>

<a class="method_anchor" id="torch_Tensor_arctan_"></a>

> <font size="3">arctan_()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.arctan_](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.arctan_.html)

**产品支持情况**：

<!-- npu="910b" id194 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id194 -->
<!-- npu="A3" id195 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id195 -->
<!-- npu="950" id196 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id196 -->

**限制与说明**： `self`仅支持fp16，fp32

</div>

<a class="method_anchor" id="torch_Tensor_atan2"></a>

> <font size="3">atan2()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.atan2](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.atan2.html)

**产品支持情况**：

<!-- npu="910b" id197 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id197 -->
<!-- npu="A3" id198 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id198 -->
<!-- npu="950" id199 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id199 -->

**限制与说明**： `self`仅支持fp16，fp32，uint8，int8，int16，int32，int64，bool

</div>

<a class="method_anchor" id="torch_Tensor_atan2_"></a>

> <font size="3">atan2_()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.atan2_](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.atan2_.html)

**产品支持情况**：

<!-- npu="910b" id200 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id200 -->
<!-- npu="A3" id201 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id201 -->
<!-- npu="950" id202 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id202 -->

**限制与说明**：

- `self`仅支持fp16，fp32
- 可能回退至CPU执行

</div>

<a class="method_anchor" id="torch_Tensor_arctan2"></a>

> <font size="3">arctan2()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.arctan2](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.arctan2.html)

**产品支持情况**：

<!-- npu="910b" id203 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id203 -->
<!-- npu="A3" id204 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id204 -->
<!-- npu="950" id205 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id205 -->

**限制与说明**： `self`仅支持fp16，fp32，uint8，int8，int16，int32，int64，bool

</div>

<a class="method_anchor" id="torch_Tensor_arctan2_"></a>

> <font size="3">arctan2_()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.arctan2_](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.arctan2_.html)

**产品支持情况**：

<!-- npu="910b" id206 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id206 -->
<!-- npu="A3" id207 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id207 -->
<!-- npu="950" id208 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id208 -->

**限制与说明**： `self`仅支持fp16，fp32

</div>

<a class="method_anchor" id="torch_Tensor_all"></a>

> <font size="3">all()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.all](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.all.html)

**产品支持情况**：

<!-- npu="910b" id209 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id209 -->
<!-- npu="A3" id210 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id210 -->
<!-- npu="950" id211 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id211 -->

**限制与说明**： `self`仅支持bf16，fp16，fp32，uint8，int8，int16，int32，int64，bool

</div>

<a class="method_anchor" id="torch_Tensor_any"></a>

> <font size="3">any()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.any](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.any.html)

**产品支持情况**：

<!-- npu="910b" id212 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id212 -->
<!-- npu="A3" id213 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id213 -->
<!-- npu="950" id214 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id214 -->

**限制与说明**： `self`仅支持fp16，fp32，uint8，int8，int16，int32，int64，bool

</div>

<a class="method_anchor" id="torch_Tensor_backward"></a>

> <font size="3">backward()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.backward](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.backward.html)

**产品支持情况**：

<!-- npu="910b" id215 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id215 -->
<!-- npu="A3" id216 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id216 -->
<!-- npu="950" id217 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id217 -->

**限制与说明**： `self`仅支持fp32

</div>

<a class="method_anchor" id="torch_Tensor_baddbmm"></a>

> <font size="3">baddbmm()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.baddbmm](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.baddbmm.html)

**产品支持情况**：

<!-- npu="910b" id218 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id218 -->
<!-- npu="A3" id219 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id219 -->
<!-- npu="950" id220 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id220 -->

**限制与说明**： `self`仅支持fp16，fp32

</div>

<a class="method_anchor" id="torch_Tensor_baddbmm_"></a>

> <font size="3">baddbmm_()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.baddbmm_](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.baddbmm_.html)

**产品支持情况**：

<!-- npu="910b" id221 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id221 -->
<!-- npu="A3" id222 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id222 -->
<!-- npu="950" id223 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id223 -->

**限制与说明**： `self`仅支持fp16，fp32

</div>

<a class="method_anchor" id="torch_Tensor_bernoulli"></a>

> <font size="3">bernoulli()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.bernoulli](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.bernoulli.html)

**产品支持情况**：

<!-- npu="910b" id224 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id224 -->
<!-- npu="A3" id225 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id225 -->
<!-- npu="950" id226 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id226 -->

**限制与说明**：

- `self`仅支持fp16，fp32
- 可能回退至CPU执行

</div>

<a class="method_anchor" id="torch_Tensor_bernoulli_"></a>

> <font size="3">bernoulli_()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.bernoulli_](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.bernoulli_.html)

**产品支持情况**：

<!-- npu="910b" id227 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id227 -->
<!-- npu="A3" id228 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id228 -->
<!-- npu="950" id229 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id229 -->

**限制与说明**：

- 可能回退至CPU执行

<!-- npu="950" id1388 -->
- 在<term>Ascend 950DT系列产品</term>上，随机数生成行为与GPU实现一致，生成结果与<term>Atlas A2训练系列产品</term>/<term>Atlas A3训练系列产品</term>不同
<!-- end id1388 -->

</div>

<a class="method_anchor" id="torch_Tensor_bfloat16"></a>

> <font size="3">bfloat16()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.bfloat16](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.bfloat16.html)

**产品支持情况**：

<!-- npu="910b" id230 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id230 -->
<!-- npu="A3" id231 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id231 -->
<!-- npu="950" id232 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id232 -->

**限制与说明**： `self`仅支持fp16，fp32

</div>

<a class="method_anchor" id="torch_Tensor_bincount"></a>

> <font size="3">bincount()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.bincount](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.bincount.html)

**产品支持情况**：

<!-- npu="910b" id233 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id233 -->
<!-- npu="A3" id234 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id234 -->
<!-- npu="950" id235 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id235 -->

**限制与说明**：

- `self`仅支持uint8，int8，int16，int32，int64
- `weights`维度需与`input`维度一致

</div>

<a class="method_anchor" id="torch_Tensor_bitwise_not"></a>

> <font size="3">bitwise_not()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.bitwise_not](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.bitwise_not.html)

**产品支持情况**：

<!-- npu="910b" id236 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id236 -->
<!-- npu="A3" id237 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id237 -->
<!-- npu="950" id238 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id238 -->

**限制与说明**： `self`仅支持uint8，int8，int16，int32，int64，bool

</div>

<a class="method_anchor" id="torch_Tensor_bitwise_not_"></a>

> <font size="3">bitwise_not_()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.bitwise_not_](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.bitwise_not_.html)

**产品支持情况**：

<!-- npu="910b" id239 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id239 -->
<!-- npu="A3" id240 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id240 -->
<!-- npu="950" id241 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id241 -->

**限制与说明**： `self`仅支持uint8，int8，int16，int32，int64，bool

</div>

<a class="method_anchor" id="torch_Tensor_bitwise_and"></a>

> <font size="3">bitwise_and()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.bitwise_and](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.bitwise_and.html)

**产品支持情况**：

<!-- npu="910b" id242 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id242 -->
<!-- npu="A3" id243 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id243 -->
<!-- npu="950" id244 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id244 -->

**限制与说明**： `self`仅支持uint8，int8，int16，int32，int64，bool

</div>

<a class="method_anchor" id="torch_Tensor_bitwise_and_"></a>

> <font size="3">bitwise_and_()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.bitwise_and_](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.bitwise_and_.html)

**产品支持情况**：

<!-- npu="910b" id245 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id245 -->
<!-- npu="A3" id246 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id246 -->
<!-- npu="950" id247 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id247 -->

**限制与说明**： `self`仅支持uint8，int8，int16，int32，int64，bool

</div>

<a class="method_anchor" id="torch_Tensor_bitwise_or"></a>

> <font size="3">bitwise_or()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.bitwise_or](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.bitwise_or.html)

**产品支持情况**：

<!-- npu="910b" id248 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id248 -->
<!-- npu="A3" id249 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id249 -->
<!-- npu="950" id250 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id250 -->

**限制与说明**： `self`仅支持uint8，int8，int16，int32，int64，bool

</div>

<a class="method_anchor" id="torch_Tensor_bitwise_or_"></a>

> <font size="3">bitwise_or_()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.bitwise_or_](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.bitwise_or_.html)

**产品支持情况**：

<!-- npu="910b" id251 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id251 -->
<!-- npu="A3" id252 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id252 -->
<!-- npu="950" id253 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id253 -->

**限制与说明**： `self`仅支持uint8，int8，int16，int32，int64，bool

</div>

<a class="method_anchor" id="torch_Tensor_bitwise_xor"></a>

> <font size="3">bitwise_xor()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.bitwise_xor](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.bitwise_xor.html)

**产品支持情况**：

<!-- npu="910b" id254 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id254 -->
<!-- npu="A3" id255 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id255 -->
<!-- npu="950" id256 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id256 -->

**限制与说明**： `self`仅支持uint8，int8，int16，int32，int64，bool

</div>

<a class="method_anchor" id="torch_Tensor_bitwise_xor_"></a>

> <font size="3">bitwise_xor_()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.bitwise_xor_](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.bitwise_xor_.html)

**产品支持情况**：

<!-- npu="910b" id257 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id257 -->
<!-- npu="A3" id258 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id258 -->
<!-- npu="950" id259 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id259 -->

**限制与说明**： `self`仅支持uint8，int8，int16，int32，int64，bool

</div>

<a class="method_anchor" id="torch_Tensor_bitwise_left_shift"></a>

> <font size="3">bitwise_left_shift()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.bitwise_left_shift](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.bitwise_left_shift.html#torch.Tensor.bitwise_left_shift)

**产品支持情况**：

<!-- npu="910b" id1435 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1435 -->
<!-- npu="A3" id1436 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1436 -->
<!-- npu="950" id1437 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1437 -->

</div>

<a class="method_anchor" id="torch_Tensor_bmm"></a>

> <font size="3">bmm()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.bmm](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.bmm.html)

**产品支持情况**：

<!-- npu="910b" id260 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id260 -->
<!-- npu="A3" id261 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id261 -->
<!-- npu="950" id262 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id262 -->

**限制与说明**：

- `self`仅支持fp16，fp32

<!-- npu="950" id1389 -->
- 在<term>Ascend 950DT系列产品</term>上，使用默认高性能实现时，`fp32`或`complex64`输入的计算结果与GPU实现及<term>Atlas A2训练系列产品</term>/<term>Atlas A3训练系列产品</term>可能存在精度差异。可将`cube_math_type`设为`4`，切换至高精度模式以对齐精度，但性能会降低。
<!-- end id1389 -->

</div>

<a class="method_anchor" id="torch_Tensor_bool"></a>

> <font size="3">bool()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.bool](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.bool.html)

**产品支持情况**：

<!-- npu="910b" id263 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id263 -->
<!-- npu="A3" id264 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id264 -->
<!-- npu="950" id265 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id265 -->

**限制与说明**： `self`仅支持bf16，fp16，fp32，uint8，int8，int16，int32，int64，bool，complex64，complex128

</div>

<a class="method_anchor" id="torch_Tensor_byte"></a>

> <font size="3">byte()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.byte](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.byte.html)

**产品支持情况**：

<!-- npu="910b" id266 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id266 -->
<!-- npu="A3" id267 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id267 -->
<!-- npu="950" id268 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id268 -->

**限制与说明**： `self`仅支持bf16，fp16，fp32，uint8，int8，int16，int32，int64，bool

</div>

<a class="method_anchor" id="torch_Tensor_broadcast_to"></a>

> <font size="3">broadcast_to()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.broadcast_to](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.broadcast_to.html)

**产品支持情况**：

<!-- npu="910b" id269 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id269 -->
<!-- npu="A3" id270 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id270 -->
<!-- npu="950" id271 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id271 -->

**限制与说明**： `self`仅支持bf16，fp16，fp32，fp64，uint8，int8，int16，int32，int64，bool

</div>

<a class="method_anchor" id="torch_Tensor_cauchy_"></a>

> <font size="3">cauchy_()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.cauchy_](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.cauchy_.html#torch.Tensor.cauchy_)

**产品支持情况**：

<!-- npu="910b" id1438 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1438 -->
<!-- npu="A3" id1439 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1439 -->
<!-- npu="950" id1440 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1440 -->

</div>

<a class="method_anchor" id="torch_Tensor_ceil"></a>

> <font size="3">ceil()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.ceil](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.ceil.html)

**产品支持情况**：

<!-- npu="910b" id272 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id272 -->
<!-- npu="A3" id273 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id273 -->
<!-- npu="950" id274 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id274 -->

**限制与说明**： `self`仅支持fp16，fp32

</div>

<a class="method_anchor" id="torch_Tensor_ceil_"></a>

> <font size="3">ceil_()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.ceil_](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.ceil_.html)

**产品支持情况**：

<!-- npu="910b" id275 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id275 -->
<!-- npu="A3" id276 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id276 -->
<!-- npu="950" id277 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id277 -->

**限制与说明**： `self`仅支持fp16，fp32

</div>

<a class="method_anchor" id="torch_Tensor_char"></a>

> <font size="3">char()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.char](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.char.html)

**产品支持情况**：

<!-- npu="910b" id278 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id278 -->
<!-- npu="A3" id279 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id279 -->
<!-- npu="950" id280 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id280 -->

**限制与说明**： `self`仅支持fp16，fp32，uint8，int8，int16，int32，int64，bool，complex64，complex128

</div>

<a class="method_anchor" id="torch_Tensor_cholesky_inverse"></a>

> <font size="3">cholesky_inverse()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.cholesky_inverse](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.cholesky_inverse.html#torch.Tensor.cholesky_inverse)

**产品支持情况**：

<!-- npu="910b" id1441 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1441 -->
<!-- npu="A3" id1442 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1442 -->
<!-- npu="950" id1443 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1443 -->

</div>

<a class="method_anchor" id="torch_Tensor_chunk"></a>

> <font size="3">chunk()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.chunk](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.chunk.html)

**产品支持情况**：

<!-- npu="910b" id281 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id281 -->
<!-- npu="A3" id282 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id282 -->
<!-- npu="950" id283 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id283 -->

**限制与说明**： `self`仅支持bf16，fp16，fp32，fp64，uint8，int8，int16，int32，int64，bool，complex64，complex128

</div>

<a class="method_anchor" id="torch_Tensor_clamp"></a>

> <font size="3">clamp()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.clamp](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.clamp.html)

**产品支持情况**：

<!-- npu="910b" id284 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id284 -->
<!-- npu="A3" id285 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id285 -->
<!-- npu="950" id286 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id286 -->

**限制与说明**： `self`仅支持bf16，fp16，fp32，uint8，int8，int16，int32，int64

</div>

<a class="method_anchor" id="torch_Tensor_clamp_"></a>

> <font size="3">clamp_()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.clamp_](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.clamp_.html)

**产品支持情况**：

<!-- npu="910b" id287 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id287 -->
<!-- npu="A3" id288 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id288 -->
<!-- npu="950" id289 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id289 -->

**限制与说明**： 可能回退至CPU执行

</div>

<a class="method_anchor" id="torch_Tensor_clip"></a>

> <font size="3">clip()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.clip](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.clip.html)

**产品支持情况**：

<!-- npu="910b" id290 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id290 -->
<!-- npu="A3" id291 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id291 -->
<!-- npu="950" id292 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id292 -->

**限制与说明**： `self`仅支持bf16，fp16，fp32，fp64，uint8，int8，int16，int32，int64

</div>

<a class="method_anchor" id="torch_Tensor_clip_"></a>

> <font size="3">clip_()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.clip_](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.clip_.html)

**产品支持情况**：

<!-- npu="910b" id293 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id293 -->
<!-- npu="A3" id294 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id294 -->
<!-- npu="950" id295 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id295 -->

**限制与说明**： `self`仅支持fp16，fp32，uint8，int8，int16，int32，int64

</div>

<a class="method_anchor" id="torch_Tensor_clone"></a>

> <font size="3">clone()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.clone](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.clone.html)

**产品支持情况**：

<!-- npu="910b" id296 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id296 -->
<!-- npu="A3" id297 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id297 -->
<!-- npu="950" id298 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id298 -->

**限制与说明**： `self`仅支持bf16，fp16，fp32，fp64，uint8，int8，int16，int32，int64，bool，complex64，complex128

</div>

<a class="method_anchor" id="torch_Tensor_contiguous"></a>

> <font size="3">contiguous()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.contiguous](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.contiguous.html)

**产品支持情况**：

<!-- npu="910b" id299 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id299 -->
<!-- npu="A3" id300 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id300 -->
<!-- npu="950" id301 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id301 -->

**限制与说明**： `self`仅支持bf16，fp16，fp32，uint8，int8，int16，int32，int64，bool，complex64，complex128

</div>

<a class="method_anchor" id="torch_Tensor_copy_"></a>

> <font size="3">copy_()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.copy_](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.copy_.html)

**产品支持情况**：

<!-- npu="910b" id302 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id302 -->
<!-- npu="A3" id303 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id303 -->
<!-- npu="950" id304 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id304 -->

**限制与说明**：

- `self`仅支持bf16，fp16，fp32，fp64，uint8，int8，int16，int32，int64，bool，complex64，complex128
- int16不支持5维以上

</div>

<a class="method_anchor" id="torch_Tensor_conj"></a>

> <font size="3">conj()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.conj](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.conj.html)

**产品支持情况**：

<!-- npu="910b" id305 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id305 -->
<!-- npu="A3" id306 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id306 -->
<!-- npu="950" id307 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id307 -->

**限制与说明**： `self`仅支持bf16，fp16，fp32，fp64，uint8，int8，int16，int32，int64，bool，complex64，complex128

</div>

<a class="method_anchor" id="torch_Tensor_renorm_"></a>

> <font size="3">renorm_()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.Tensor.renorm\_](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.renorm_.html#torch.Tensor.renorm_)

**产品支持情况**：

<!-- npu="910b" id1612 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1612 -->
<!-- npu="A3" id1613 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1613 -->
<!-- npu="950" id1614 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1614 -->

</div>

<a class="method_anchor" id="torch_Tensor_resolve_conj"></a>

> <font size="3">resolve_conj()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.resolve_conj](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.resolve_conj.html)

**产品支持情况**：

<!-- npu="910b" id308 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id308 -->
<!-- npu="A3" id309 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id309 -->
<!-- npu="950" id310 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id310 -->

**限制与说明**： `self`仅支持fp16，fp32，uint8，int8，int16，int32，int64，bool，complex64，complex128

</div>

<a class="method_anchor" id="torch_Tensor_resolve_neg"></a>

> <font size="3">resolve_neg()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.resolve_neg](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.resolve_neg.html)

**产品支持情况**：

<!-- npu="910b" id311 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id311 -->
<!-- npu="A3" id312 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id312 -->
<!-- npu="950" id313 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id313 -->

**限制与说明**： `self`仅支持fp16，fp32，uint8，int8，int16，int32，int64，bool，complex64，complex128

</div>

<a class="method_anchor" id="torch_Tensor_copysign"></a>

> <font size="3">copysign()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.copysign](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.copysign.html)

**产品支持情况**：

<!-- npu="910b" id314 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id314 -->
<!-- npu="A3" id315 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id315 -->
<!-- npu="950" id316 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id316 -->

**限制与说明**：

- 在 NPU 上计算时，`self` 支持的数据类型为bf16，fp16，fp32，uint8，int8，int16，int32，int64，bool
- 当 `self` 和 `other` 任一的数据类型为 fp64 时，将在 CPU 上执行计算，并将结果写回 NPU，会引入 D2H/H2D 数据拷贝，性能显著下降，请避免在热路径中使用 fp64。

</div>

<a class="method_anchor" id="torch_Tensor_copysign_"></a>

> <font size="3">copysign_()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.copysign_](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.copysign_.html#torch.Tensor.copysign_)

**产品支持情况**：

<!-- npu="910b" id1444 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1444 -->
<!-- npu="A3" id1445 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1445 -->
<!-- npu="950" id1446 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1446 -->

</div>

<a class="method_anchor" id="torch_Tensor_cos"></a>

> <font size="3">cos()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.cos](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.cos.html)

**产品支持情况**：

<!-- npu="910b" id317 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id317 -->
<!-- npu="A3" id318 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id318 -->
<!-- npu="950" id319 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id319 -->

**限制与说明**： `self`仅支持bf16，fp16，fp32，fp64，uint8，int8，int16，int32，int64，bool，complex64，complex128

</div>

<a class="method_anchor" id="torch_Tensor_cos_"></a>

> <font size="3">cos_()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.cos_](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.cos_.html)

**产品支持情况**：

<!-- npu="910b" id320 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id320 -->
<!-- npu="A3" id321 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id321 -->
<!-- npu="950" id322 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id322 -->

**限制与说明**： `self`仅支持bf16，fp16，fp32，complex64，complex128

</div>

<a class="method_anchor" id="torch_Tensor_cosh"></a>

> <font size="3">cosh()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.cosh](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.cosh.html)

**产品支持情况**：

<!-- npu="910b" id323 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id323 -->
<!-- npu="A3" id324 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id324 -->
<!-- npu="950" id325 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id325 -->

**限制与说明**： `self`仅支持bf16，fp16，fp32，fp64，uint8，int8，int16，int32，int64，bool，complex64，complex128

</div>

<a class="method_anchor" id="torch_Tensor_cosh_"></a>

> <font size="3">cosh_()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.cosh_](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.cosh_.html)

**产品支持情况**：

<!-- npu="910b" id326 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id326 -->
<!-- npu="A3" id327 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id327 -->
<!-- npu="950" id328 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id328 -->

**限制与说明**： `self`仅支持bf16，fp16，fp32，fp64，complex64，complex128

</div>

<a class="method_anchor" id="torch_Tensor_corrcoef"></a>

> <font size="3">corrcoef()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.corrcoef](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.corrcoef.html#torch.Tensor.corrcoef)

**产品支持情况**：

<!-- npu="910b" id1447 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1447 -->
<!-- npu="A3" id1448 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1448 -->
<!-- npu="950" id1449 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1449 -->

</div>

<a class="method_anchor" id="torch_Tensor_count_nonzero"></a>

> <font size="3">count_nonzero()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.count_nonzero](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.count_nonzero.html)

**产品支持情况**：

<!-- npu="910b" id329 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id329 -->
<!-- npu="A3" id330 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id330 -->
<!-- npu="950" id331 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id331 -->

**限制与说明**： `self`仅支持bf16，fp16，fp32，uint8，int8，int16，int32，int64，bool，complex64，complex128

</div>

<a class="method_anchor" id="torch_Tensor_cov"></a>

> <font size="3">cov()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.cov](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.cov.html)

**产品支持情况**：

<!-- npu="910b" id332 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id332 -->
<!-- npu="A3" id333 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id333 -->
<!-- npu="950" id334 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id334 -->

**限制与说明**： `self`仅支持fp16，fp32，int16，int32，int64

</div>

<a class="method_anchor" id="torch_Tensor_acosh"></a>

> <font size="3">acosh()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.acosh](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.acosh.html)

**产品支持情况**：

<!-- npu="910b" id335 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id335 -->
<!-- npu="A3" id336 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id336 -->
<!-- npu="950" id337 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id337 -->

**限制与说明**：

- `self`仅支持bf16，fp16，fp32，fp64，uint8，int8，int16，int32，int64，bool，complex64，complex128
- 可能回退至CPU执行

</div>

<a class="method_anchor" id="torch_Tensor_acosh_"></a>

> <font size="3">acosh_()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.acosh_](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.acosh_.html)

**产品支持情况**：

<!-- npu="910b" id338 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id338 -->
<!-- npu="A3" id339 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id339 -->
<!-- npu="950" id340 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id340 -->

**限制与说明**： `self`仅支持bf16，fp16，fp32，fp64，complex64，complex128

</div>

<a class="method_anchor" id="torch_Tensor_arccosh"></a>

> <font size="3">arccosh()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.arccosh](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.arccosh.html)

**产品支持情况**：

<!-- npu="910b" id341 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id341 -->
<!-- npu="A3" id342 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id342 -->
<!-- npu="950" id343 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id343 -->

**限制与说明**： `self`仅支持bf16，fp16，fp32，fp64，uint8，int8，int16，int32，int64，bool，complex64，complex128

</div>

<a class="method_anchor" id="torch_Tensor_arccosh_"></a>

> <font size="3">arccosh_()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.arccosh_](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.arccosh_.html)

**产品支持情况**：

<!-- npu="910b" id344 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id344 -->
<!-- npu="A3" id345 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id345 -->
<!-- npu="950" id346 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id346 -->

**限制与说明**： `self`仅支持bf16，fp16，fp32，fp64，complex64，complex128

</div>

<a class="method_anchor" id="torch_Tensor_cpu"></a>

> <font size="3">cpu()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.cpu](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.cpu.html)

**产品支持情况**：

<!-- npu="910b" id347 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id347 -->
<!-- npu="A3" id348 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id348 -->
<!-- npu="950" id349 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id349 -->

</div>

<a class="method_anchor" id="torch_Tensor_cross"></a>

> <font size="3">cross()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.cross](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.cross.html)

**产品支持情况**：

<!-- npu="910b" id350 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id350 -->
<!-- npu="A3" id351 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id351 -->
<!-- npu="950" id352 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id352 -->

**限制与说明**：

- `self`仅支持fp16，fp32，uint8，int8，int16，int32，int64，complex64，complex128
- 两个输入的shape要保持一致

</div>

<a class="method_anchor" id="torch_Tensor_cuda"></a>

> <font size="3">cuda()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.cuda](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.cuda.html)

**产品支持情况**：

<!-- npu="910b" id353 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id353 -->
<!-- npu="A3" id354 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id354 -->
<!-- npu="950" id355 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id355 -->

**限制与说明**： NPU对应接口为`Tensor.npu`，其`memory_format`参数仅支持传入torch.contiguous_format

</div>

<a class="method_anchor" id="torch_Tensor_logcumsumexp"></a>

> <font size="3">logcumsumexp()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.logcumsumexp](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.logcumsumexp.html#torch.Tensor.logcumsumexp)

**产品支持情况**：

<!-- npu="910b" id1495 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1495 -->
<!-- npu="A3" id1496 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1496 -->
<!-- npu="950" id1497 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1497 -->

</div>

<a class="method_anchor" id="torch_Tensor_cummax"></a>

> <font size="3">cummax()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.cummax](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.cummax.html)

**产品支持情况**：

<!-- npu="910b" id356 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id356 -->
<!-- npu="A3" id357 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id357 -->
<!-- npu="950" id358 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id358 -->

**限制与说明**：

- `self`仅支持fp16，fp32，uint8，int8，int16，int32，int64，bool
- 可能回退至CPU执行

</div>

<a class="method_anchor" id="torch_Tensor_cummin"></a>

> <font size="3">cummin()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.cummin](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.cummin.html)

**产品支持情况**：

<!-- npu="910b" id359 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id359 -->
<!-- npu="A3" id360 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id360 -->
<!-- npu="950" id361 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id361 -->

**限制与说明**： `self`仅支持fp16，fp32，uint8，int8，int16，int32，int64，bool

</div>

<a class="method_anchor" id="torch_Tensor_cumprod"></a>

> <font size="3">cumprod()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.cumprod](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.cumprod.html#torch.Tensor.cumprod)

**产品支持情况**：

<!-- npu="910b" id1450 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1450 -->
<!-- npu="A3" id1451 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1451 -->
<!-- npu="950" id1452 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1452 -->

</div>

<a class="method_anchor" id="torch_Tensor_cumprod_"></a>

> <font size="3">cumprod_()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.cumprod_](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.cumprod_.html#torch.Tensor.cumprod_)

**产品支持情况**：

<!-- npu="910b" id1453 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1453 -->
<!-- npu="A3" id1454 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1454 -->
<!-- npu="950" id1455 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1455 -->

</div>

<a class="method_anchor" id="torch_Tensor_cumsum"></a>

> <font size="3">cumsum()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.cumsum](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.cumsum.html)

**产品支持情况**：

<!-- npu="910b" id362 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id362 -->
<!-- npu="A3" id363 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id363 -->
<!-- npu="950" id364 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id364 -->

**限制与说明**：

- `self`仅支持fp16，fp32，uint8，int8，int16，int32，int64，bool，complex64，complex128
- 支持Named Tensor

</div>

<a class="method_anchor" id="torch_Tensor_cumsum_"></a>

> <font size="3">cumsum_()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.cumsum_](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.cumsum_.html)

**产品支持情况**：

<!-- npu="910b" id365 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id365 -->
<!-- npu="A3" id366 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id366 -->
<!-- npu="950" id367 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id367 -->

**限制与说明**： `self`仅支持fp16，fp32，int64，bool

</div>

<a class="method_anchor" id="torch_Tensor_cfloat"></a>

> <font size="3">cfloat()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.cfloat](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.cfloat.html)

**产品支持情况**：

<!-- npu="910b" id371 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id371 -->
<!-- npu="A3" id372 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id372 -->
<!-- npu="950" id373 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id373 -->

</div>

<a class="method_anchor" id="torch_Tensor_cdouble"></a>

> <font size="3">cdouble()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.cdouble](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.cdouble.html)

**产品支持情况**：

<!-- npu="910b" id374 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id374 -->
<!-- npu="A3" id375 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id375 -->
<!-- npu="950" id376 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id376 -->

</div>

<a class="method_anchor" id="torch_Tensor_data_ptr"></a>

> <font size="3">data_ptr()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.data_ptr](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.data_ptr.html)

**产品支持情况**：

<!-- npu="910b" id377 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id377 -->
<!-- npu="A3" id378 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id378 -->
<!-- npu="950" id379 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id379 -->

**限制与说明**： `self`仅支持fp32

</div>

<a class="method_anchor" id="torch_Tensor_deg2rad"></a>

> <font size="3">deg2rad()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.deg2rad](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.deg2rad.html)

**产品支持情况**：

<!-- npu="910b" id380 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id380 -->
<!-- npu="A3" id381 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id381 -->
<!-- npu="950" id382 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id382 -->

**限制与说明**： `self`仅支持fp16，fp32，uint8，int8，int16，int32，int64，bool

</div>

<a class="method_anchor" id="torch_Tensor_dequantize"></a>

> <font size="3">dequantize()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.dequantize](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.dequantize.html)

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

**限制与说明**： `self`仅支持fp16，fp32，fp64，uint8，int8，int16，int32，int64，bool

</div>

<a class="method_anchor" id="torch_Tensor_dense_dim"></a>

> <font size="3">dense_dim()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.dense_dim](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.dense_dim.html)

**产品支持情况**：

<!-- npu="910b" id386 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id386 -->
<!-- npu="A3" id387 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id387 -->
<!-- npu="950" id388 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id388 -->

</div>

<a class="method_anchor" id="torch_Tensor_detach"></a>

> <font size="3">detach()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.detach](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.detach.html)

**产品支持情况**：

<!-- npu="910b" id389 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id389 -->
<!-- npu="A3" id390 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id390 -->
<!-- npu="950" id391 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id391 -->

**限制与说明**： `self`仅支持fp32

</div>

<a class="method_anchor" id="torch_Tensor_detach_"></a>

> <font size="3">detach_()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.detach_](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.detach_.html)

**产品支持情况**：

<!-- npu="910b" id392 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id392 -->
<!-- npu="A3" id393 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id393 -->
<!-- npu="950" id394 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id394 -->

**限制与说明**： `self`仅支持fp32

</div>

<a class="method_anchor" id="torch_Tensor_diag"></a>

> <font size="3">diag()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.diag](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.diag.html)

**产品支持情况**：

<!-- npu="910b" id395 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id395 -->
<!-- npu="A3" id396 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id396 -->
<!-- npu="950" id397 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id397 -->

**限制与说明**： `self`仅支持fp16，fp32，uint8，int8，int16，int32，int64，bool，complex64

</div>

<a class="method_anchor" id="torch_Tensor_diag_embed"></a>

> <font size="3">diag_embed()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.diag_embed](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.diag_embed.html)

**产品支持情况**：

<!-- npu="910b" id398 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id398 -->
<!-- npu="A3" id399 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id399 -->
<!-- npu="950" id400 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id400 -->

**限制与说明**： `self`仅支持fp16，fp32，uint8，int8，int16，int32，int64，bool

</div>

<a class="method_anchor" id="torch_Tensor_diagflat"></a>

> <font size="3">diagflat()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.diagflat](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.diagflat.html)

**产品支持情况**：

<!-- npu="910b" id401 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id401 -->
<!-- npu="A3" id402 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id402 -->
<!-- npu="950" id403 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id403 -->

**限制与说明**： `self`仅支持fp16，fp32，uint8，int8，int16，int32，int64，bool，complex64

</div>

<a class="method_anchor" id="torch_Tensor_diagonal"></a>

> <font size="3">diagonal()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.diagonal](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.diagonal.html)

**产品支持情况**：

<!-- npu="910b" id404 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id404 -->
<!-- npu="A3" id405 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id405 -->
<!-- npu="950" id406 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id406 -->

**限制与说明**： `self`仅支持bf16，fp16，fp32，fp64，uint8，int8，int16，int32，int64，bool，complex64，complex128

</div>

<a class="method_anchor" id="torch_Tensor_diagonal_scatter"></a>

> <font size="3">diagonal_scatter()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.diagonal_scatter](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.diagonal_scatter.html)

**产品支持情况**：

<!-- npu="910b" id407 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id407 -->
<!-- npu="A3" id408 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id408 -->
<!-- npu="950" id409 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id409 -->

**限制与说明**： `self`仅支持bf16，fp16，fp32，uint8，int8，int16，int32，int64，bool

</div>

<a class="method_anchor" id="torch_Tensor_fill_diagonal_"></a>

> <font size="3">fill_diagonal_()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.fill_diagonal_](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.fill_diagonal_.html)

**产品支持情况**：

<!-- npu="910b" id410 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id410 -->
<!-- npu="A3" id411 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id411 -->
<!-- npu="950" id412 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id412 -->

**限制与说明**： `self`仅支持fp16，fp32，fp64，uint8，int8，int16，int32，int64，bool

</div>

<a class="method_anchor" id="torch_Tensor_fmax"></a>

> <font size="3">fmax()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.fmax](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.fmax.html#torch.Tensor.fmax)

**产品支持情况**：

<!-- npu="910b" id1459 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1459 -->
<!-- npu="A3" id1460 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1460 -->
<!-- npu="950" id1461 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1461 -->

</div>

<a class="method_anchor" id="torch_Tensor_fmin"></a>

> <font size="3">fmin()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.fmin](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.fmin.html#torch.Tensor.fmin)

**产品支持情况**：

<!-- npu="910b" id1462 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1462 -->
<!-- npu="A3" id1463 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1463 -->
<!-- npu="950" id1464 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1464 -->

</div>

<a class="method_anchor" id="torch_Tensor_diff"></a>

> <font size="3">diff()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.diff](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.diff.html)

**产品支持情况**：

<!-- npu="910b" id413 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id413 -->
<!-- npu="A3" id414 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id414 -->
<!-- npu="950" id415 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id415 -->

**限制与说明**： `self`仅支持fp16，fp32，fp64，uint8，int8，int16，int32，int64，bool

</div>

<a class="method_anchor" id="torch_Tensor_dim"></a>

> <font size="3">dim()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.dim](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.dim.html)

**产品支持情况**：

<!-- npu="910b" id416 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id416 -->
<!-- npu="A3" id417 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id417 -->
<!-- npu="950" id418 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id418 -->

**限制与说明**： `self`仅支持fp32

</div>

<a class="method_anchor" id="torch_Tensor_digamma_"></a>

> <font size="3">digamma_()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.digamma_](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.digamma_.html#torch.Tensor.digamma_)

**产品支持情况**：

<!-- npu="910b" id1456 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1456 -->
<!-- npu="A3" id1457 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1457 -->
<!-- npu="950" id1458 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1458 -->

</div>

<a class="method_anchor" id="torch_Tensor_dim_order"></a>

> <font size="3">dim_order()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.dim_order](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.dim_order.html)

**产品支持情况**：

<!-- npu="910b" id419 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id419 -->
<!-- npu="A3" id420 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id420 -->
<!-- npu="950" id421 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id421 -->

</div>

<a class="method_anchor" id="torch_Tensor_dist"></a>

> <font size="3">dist()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.dist](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.dist.html)

**产品支持情况**：

<!-- npu="910b" id422 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id422 -->
<!-- npu="A3" id423 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id423 -->
<!-- npu="950" id424 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id424 -->

<!-- npu="950" id1384 -->
**限制与说明**：在<term>Ascend 950DT系列产品</term>上，不支持`bool`、`uint8`、`int`、`fp64`、`complex64`、`complex128`数据类型。
<!-- end id1384 -->

</div>

<a class="method_anchor" id="torch_Tensor_div"></a>

> <font size="3">div()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.div](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.div.html)

**产品支持情况**：

<!-- npu="910b" id425 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id425 -->
<!-- npu="A3" id426 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id426 -->
<!-- npu="950" id427 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id427 -->

**限制与说明**： `self`仅支持bf16，fp16，fp32，uint8，int8，int16，int32，int64，bool

</div>

<a class="method_anchor" id="torch_Tensor_div_"></a>

> <font size="3">div_()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.div_](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.div_.html)

**产品支持情况**：

<!-- npu="910b" id428 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id428 -->
<!-- npu="A3" id429 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id429 -->
<!-- npu="950" id430 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id430 -->

**限制与说明**： `self`仅支持bf16，fp16，fp32，fp64

</div>

<a class="method_anchor" id="torch_Tensor_divide"></a>

> <font size="3">divide()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.divide](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.divide.html)

**产品支持情况**：

<!-- npu="910b" id431 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id431 -->
<!-- npu="A3" id432 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id432 -->
<!-- npu="950" id433 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id433 -->

**限制与说明**： `self`仅支持bf16，fp16，fp32，uint8，int8，int16，int32，int64，bool

</div>

<a class="method_anchor" id="torch_Tensor_divide_"></a>

> <font size="3">divide_()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.divide_](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.divide_.html)

**产品支持情况**：

<!-- npu="910b" id434 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id434 -->
<!-- npu="A3" id435 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id435 -->
<!-- npu="950" id436 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id436 -->

**限制与说明**： `self`仅支持fp16，fp32

</div>

<a class="method_anchor" id="torch_Tensor_dot"></a>

> <font size="3">dot()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.dot](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.dot.html)

**产品支持情况**：

<!-- npu="910b" id437 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id437 -->
<!-- npu="A3" id438 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id438 -->
<!-- npu="950" id439 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id439 -->

**限制与说明**： `self`仅支持fp16，fp32

</div>

<a class="method_anchor" id="torch_Tensor_double"></a>

> <font size="3">double()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.double](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.double.html)

**产品支持情况**：

<!-- npu="910b" id440 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id440 -->
<!-- npu="A3" id441 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id441 -->
<!-- npu="950" id442 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id442 -->

**限制与说明**：

- `self`仅支持bf16，fp16，fp32，uint8，int8，int16，int32，int64，bool，complex64，complex128
- 当前NPU上部分接口暂不支持double类型，出于兼容性考虑默认返回fp32，后续完成支持后将正常返回fp64
- 可能回退至CPU执行

</div>

<a class="method_anchor" id="torch_Tensor_dsplit"></a>

> <font size="3">dsplit()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.dsplit](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.dsplit.html)

**产品支持情况**：

<!-- npu="910b" id443 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id443 -->
<!-- npu="A3" id444 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id444 -->
<!-- npu="950" id445 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id445 -->

</div>

<a class="method_anchor" id="torch_Tensor_element_size"></a>

> <font size="3">element_size()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.element_size](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.element_size.html)

**产品支持情况**：

<!-- npu="910b" id446 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id446 -->
<!-- npu="A3" id447 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id447 -->
<!-- npu="950" id448 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id448 -->

**限制与说明**： `self`仅支持fp32

</div>

<a class="method_anchor" id="torch_Tensor_eq"></a>

> <font size="3">eq()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.eq](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.eq.html)

**产品支持情况**：

<!-- npu="910b" id449 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id449 -->
<!-- npu="A3" id450 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id450 -->
<!-- npu="950" id451 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id451 -->

**限制与说明**： `self`仅支持bf16，fp16，fp32，uint8，int8，int16，int32，int64，bool，complex64，complex128

</div>

<a class="method_anchor" id="torch_Tensor_eq_"></a>

> <font size="3">eq_()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.eq_](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.eq_.html)

**产品支持情况**：

<!-- npu="910b" id452 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id452 -->
<!-- npu="A3" id453 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id453 -->
<!-- npu="950" id454 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id454 -->

**限制与说明**： `self`仅支持fp16，fp32，uint8，int8，int16，int32，int64，bool，complex64，complex128

</div>

<a class="method_anchor" id="torch_Tensor_equal"></a>

> <font size="3">equal()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.equal](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.equal.html)

**产品支持情况**：

<!-- npu="910b" id455 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id455 -->
<!-- npu="A3" id456 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id456 -->
<!-- npu="950" id457 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id457 -->

**限制与说明**： `self`仅支持bf16，fp16，fp32，fp64，uint8，int8，int16，int32，int64，bool

</div>

<a class="method_anchor" id="torch_Tensor_erf"></a>

> <font size="3">erf()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.erf](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.erf.html)

**产品支持情况**：

<!-- npu="910b" id458 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id458 -->
<!-- npu="A3" id459 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id459 -->
<!-- npu="950" id460 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id460 -->

**限制与说明**： `self`仅支持fp16，fp32，int64，bool

</div>

<a class="method_anchor" id="torch_Tensor_erf_"></a>

> <font size="3">erf_()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.erf_](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.erf_.html)

**产品支持情况**：

<!-- npu="910b" id461 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id461 -->
<!-- npu="A3" id462 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id462 -->
<!-- npu="950" id463 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id463 -->

**限制与说明**： `self`仅支持fp16，fp32

</div>

<a class="method_anchor" id="torch_Tensor_erfc"></a>

> <font size="3">erfc()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.erfc](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.erfc.html)

**产品支持情况**：

<!-- npu="910b" id464 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id464 -->
<!-- npu="A3" id465 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id465 -->
<!-- npu="950" id466 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id466 -->

**限制与说明**： `self`仅支持fp16，fp32，int64，bool

</div>

<a class="method_anchor" id="torch_Tensor_erfc_"></a>

> <font size="3">erfc_()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.erfc_](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.erfc_.html)

**产品支持情况**：

<!-- npu="910b" id467 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id467 -->
<!-- npu="A3" id468 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id468 -->
<!-- npu="950" id469 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id469 -->

**限制与说明**： `self`仅支持fp16，fp32

</div>

<a class="method_anchor" id="torch_Tensor_erfinv"></a>

> <font size="3">erfinv()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.erfinv](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.erfinv.html)

**产品支持情况**：

<!-- npu="910b" id470 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id470 -->
<!-- npu="A3" id471 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id471 -->
<!-- npu="950" id472 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id472 -->

**限制与说明**： `self`仅支持fp16，fp32，uint8，int8，int16，int32，int64，bool

</div>

<a class="method_anchor" id="torch_Tensor_erfinv_"></a>

> <font size="3">erfinv_()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.erfinv_](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.erfinv_.html)

**产品支持情况**：

<!-- npu="910b" id473 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id473 -->
<!-- npu="A3" id474 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id474 -->
<!-- npu="950" id475 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id475 -->

**限制与说明**： `self`仅支持bf16，fp16，fp32

</div>

<a class="method_anchor" id="torch_Tensor_exp"></a>

> <font size="3">exp()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.exp](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.exp.html)

**产品支持情况**：

<!-- npu="910b" id476 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id476 -->
<!-- npu="A3" id477 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id477 -->
<!-- npu="950" id478 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id478 -->

**限制与说明**： `self`仅支持bf16，fp16，fp32，int64，bool，complex64，complex128

</div>

<a class="method_anchor" id="torch_Tensor_exp_"></a>

> <font size="3">exp_()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.exp_](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.exp_.html)

**产品支持情况**：

<!-- npu="910b" id479 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id479 -->
<!-- npu="A3" id480 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id480 -->
<!-- npu="950" id481 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id481 -->

**限制与说明**： `self`仅支持bf16，fp16，fp32，complex64，complex128

</div>

<a class="method_anchor" id="torch_Tensor_expm1"></a>

> <font size="3">expm1()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.expm1](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.expm1.html)

**产品支持情况**：

<!-- npu="910b" id482 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id482 -->
<!-- npu="A3" id483 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id483 -->
<!-- npu="950" id484 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id484 -->

**限制与说明**： `self`仅支持fp16，fp32，int64，bool

</div>

<a class="method_anchor" id="torch_Tensor_expm1_"></a>

> <font size="3">expm1_()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.expm1_](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.expm1_.html)

**产品支持情况**：

<!-- npu="910b" id485 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id485 -->
<!-- npu="A3" id486 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id486 -->
<!-- npu="950" id487 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id487 -->

**限制与说明**： `self`仅支持fp16，fp32

</div>

<a class="method_anchor" id="torch_Tensor_expand"></a>

> <font size="3">expand()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.expand](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.expand.html)

**产品支持情况**：

<!-- npu="910b" id488 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id488 -->
<!-- npu="A3" id489 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id489 -->
<!-- npu="950" id490 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id490 -->

**限制与说明**： `self`仅支持bf16，fp16，fp32，fp64，uint8，int8，int16，int32，int64，bool，complex64，complex128

</div>

<a class="method_anchor" id="torch_Tensor_expand_as"></a>

> <font size="3">expand_as()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.expand_as](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.expand_as.html)

**产品支持情况**：

<!-- npu="910b" id491 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id491 -->
<!-- npu="A3" id492 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id492 -->
<!-- npu="950" id493 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id493 -->

**限制与说明**： `self`仅支持bf16，fp16，fp32，fp64，uint8，int8，int16，int32，int64，bool，complex64，complex128

</div>

<a class="method_anchor" id="torch_Tensor_exponential_"></a>

> <font size="3">exponential_()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.exponential_](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.exponential_.html)

**产品支持情况**：

<!-- npu="910b" id494 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id494 -->
<!-- npu="A3" id495 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id495 -->
<!-- npu="950" id496 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id496 -->

**限制与说明**：

- `self`仅支持bf16，fp16，fp32，fp64

<!-- npu="950" id1391 -->
- 在<term>Ascend 950DT系列产品</term>上，随机数生成行为与GPU实现一致，生成结果与<term>Atlas A2训练系列产品</term>/<term>Atlas A3训练系列产品</term>不同。
<!-- end id1391 -->

</div>

<a class="method_anchor" id="torch_Tensor_fix"></a>

> <font size="3">fix()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.fix](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.fix.html)

**产品支持情况**：

<!-- npu="910b" id497 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id497 -->
<!-- npu="A3" id498 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id498 -->
<!-- npu="950" id499 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id499 -->

**限制与说明**： `self`仅支持fp16，fp32

</div>

<a class="method_anchor" id="torch_Tensor_fix_"></a>

> <font size="3">fix_()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.fix_](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.fix_.html)

**产品支持情况**：

<!-- npu="910b" id500 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id500 -->
<!-- npu="A3" id501 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id501 -->
<!-- npu="950" id502 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id502 -->

**限制与说明**： `self`仅支持fp16，fp32

</div>

<a class="method_anchor" id="torch_Tensor_fill_"></a>

> <font size="3">fill_()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.fill_](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.fill_.html)

**产品支持情况**：

<!-- npu="910b" id503 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id503 -->
<!-- npu="A3" id504 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id504 -->
<!-- npu="950" id505 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id505 -->

**限制与说明**： `self`仅支持bf16，fp16，fp32，fp64，uint8，int8，int16，int32，int64，bool，complex64，complex128

</div>

<a class="method_anchor" id="torch_Tensor_flatten"></a>

> <font size="3">flatten()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.flatten](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.flatten.html)

**产品支持情况**：

<!-- npu="910b" id506 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id506 -->
<!-- npu="A3" id507 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id507 -->
<!-- npu="950" id508 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id508 -->

**限制与说明**： `self`仅支持bf16，fp16，fp32，fp64，uint8，int8，int16，int32，int64，bool，complex64，complex128

</div>

<a class="method_anchor" id="torch_Tensor_flip"></a>

> <font size="3">flip()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.flip](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.flip.html)

**产品支持情况**：

<!-- npu="910b" id509 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id509 -->
<!-- npu="A3" id510 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id510 -->
<!-- npu="950" id511 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id511 -->

**限制与说明**： `self`仅支持fp16，fp32，uint8，int8，int16，int32，int64，bool，complex64，complex128

</div>

<a class="method_anchor" id="torch_Tensor_fliplr"></a>

> <font size="3">fliplr()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.fliplr](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.fliplr.html)

**产品支持情况**：

<!-- npu="910b" id512 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id512 -->
<!-- npu="A3" id513 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id513 -->
<!-- npu="950" id514 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id514 -->

**限制与说明**： `self`仅支持fp16，fp32，uint8，int8，int16，int32，int64，bool，complex64，complex128

</div>

<a class="method_anchor" id="torch_Tensor_flipud"></a>

> <font size="3">flipud()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.flipud](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.flipud.html)

**产品支持情况**：

<!-- npu="910b" id515 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id515 -->
<!-- npu="A3" id516 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id516 -->
<!-- npu="950" id517 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id517 -->

**限制与说明**： `self`仅支持fp16，fp32，uint8，int8，int16，int32，int64，bool，complex64，complex128

</div>

<a class="method_anchor" id="torch_Tensor_float"></a>

> <font size="3">float()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.float](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.float.html)

**产品支持情况**：

<!-- npu="910b" id518 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id518 -->
<!-- npu="A3" id519 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id519 -->
<!-- npu="950" id520 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id520 -->

**限制与说明**： `self`仅支持bf16，fp16，fp32，fp64，uint8，int8，int16，int32，int64，bool，complex64，complex128

</div>

<a class="method_anchor" id="torch_Tensor_float_power"></a>

> <font size="3">float_power()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.float_power](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.float_power.html)

**产品支持情况**：

<!-- npu="910b" id521 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id521 -->
<!-- npu="A3" id522 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id522 -->
<!-- npu="950" id523 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id523 -->

**限制与说明**： `self`仅支持fp16，fp32，uint8，int8，int16，int32，int64，bool，complex128

</div>

<a class="method_anchor" id="torch_Tensor_float_power_"></a>

> <font size="3">float_power_()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.float_power_](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.float_power_.html)

**产品支持情况**：

<!-- npu="910b" id524 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id524 -->
<!-- npu="A3" id525 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id525 -->
<!-- npu="950" id526 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id526 -->

**限制与说明**： `self`仅支持double

</div>

<a class="method_anchor" id="torch_Tensor_floor"></a>

> <font size="3">floor()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.floor](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.floor.html)

**产品支持情况**：

<!-- npu="910b" id527 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id527 -->
<!-- npu="A3" id528 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id528 -->
<!-- npu="950" id529 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id529 -->

**限制与说明**： `self`仅支持bf16，fp16，fp32，fp64，uint8，int8，int16，int32，int64

</div>

<a class="method_anchor" id="torch_Tensor_floor_"></a>

> <font size="3">floor_()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.floor_](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.floor_.html)

**产品支持情况**：

<!-- npu="910b" id530 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id530 -->
<!-- npu="A3" id531 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id531 -->
<!-- npu="950" id532 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id532 -->

**限制与说明**： `self`仅支持bf16，fp16，fp32，fp64，uint8，int8，int16，int32，int64

</div>

<a class="method_anchor" id="torch_Tensor_floor_divide"></a>

> <font size="3">floor_divide()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.floor_divide](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.floor_divide.html)

**产品支持情况**：

<!-- npu="910b" id533 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id533 -->
<!-- npu="A3" id534 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id534 -->
<!-- npu="950" id535 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id535 -->

**限制与说明**： `self`仅支持fp16，fp32，uint8，int8，int16，int32，int64

</div>

<a class="method_anchor" id="torch_Tensor_floor_divide_"></a>

> <font size="3">floor_divide_()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.floor_divide_](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.floor_divide_.html)

**产品支持情况**：

<!-- npu="910b" id536 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id536 -->
<!-- npu="A3" id537 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id537 -->
<!-- npu="950" id538 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id538 -->

**限制与说明**： `self`仅支持fp16，fp32，uint8，int8，int16，int32，int64

</div>

<a class="method_anchor" id="torch_Tensor_fmod"></a>

> <font size="3">fmod()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.fmod](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.fmod.html)

**产品支持情况**：

<!-- npu="910b" id539 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id539 -->
<!-- npu="A3" id540 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id540 -->
<!-- npu="950" id541 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id541 -->

**限制与说明**： `self`仅支持fp16，fp32，uint8，int8，int32，int64

</div>

<a class="method_anchor" id="torch_Tensor_fmod_"></a>

> <font size="3">fmod_()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.fmod_](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.fmod_.html)

**产品支持情况**：

<!-- npu="910b" id542 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id542 -->
<!-- npu="A3" id543 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id543 -->
<!-- npu="950" id544 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id544 -->

**限制与说明**： `self`仅支持fp16，fp32，uint8，int8，int32，int64

</div>

<a class="method_anchor" id="torch_Tensor_frac"></a>

> <font size="3">frac()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.frac](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.frac.html)

**产品支持情况**：

<!-- npu="910b" id545 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id545 -->
<!-- npu="A3" id546 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id546 -->
<!-- npu="950" id547 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id547 -->

**限制与说明**： `self`仅支持fp16，fp32

</div>

<a class="method_anchor" id="torch_Tensor_frac_"></a>

> <font size="3">frac_()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.frac_](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.frac_.html)

**产品支持情况**：

<!-- npu="910b" id548 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id548 -->
<!-- npu="A3" id549 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id549 -->
<!-- npu="950" id550 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id550 -->

**限制与说明**： `self`仅支持fp16，fp32

</div>

<a class="method_anchor" id="torch_Tensor_gather"></a>

> <font size="3">gather()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.gather](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.gather.html)

**产品支持情况**：

<!-- npu="910b" id551 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id551 -->
<!-- npu="A3" id552 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id552 -->
<!-- npu="950" id553 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id553 -->

**限制与说明**：

- `self`仅支持fp16，fp32，int64
- `index`维度需与`input`维度一致

<!-- npu="950,A3,910b" id554 -->
- 在<term>Ascend 950DT系列产品</term>上，输入包含重复索引时，计算结果与GPU实现及<term>Atlas A2训练系列产品</term>/<term>Atlas A3训练系列产品</term>可能存在精度差异。
<!-- end id554 -->

</div>

<a class="method_anchor" id="torch_Tensor_ge"></a>

> <font size="3">ge()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.ge](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.ge.html)

**产品支持情况**：

<!-- npu="910b" id555 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id555 -->
<!-- npu="A3" id556 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id556 -->
<!-- npu="950" id557 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id557 -->

**限制与说明**： `self`仅支持bf16，fp16，fp32，uint8，int8，int16，int32，int64，bool

</div>

<a class="method_anchor" id="torch_Tensor_ge_"></a>

> <font size="3">ge_()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.ge_](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.ge_.html)

**产品支持情况**：

<!-- npu="910b" id558 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id558 -->
<!-- npu="A3" id559 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id559 -->
<!-- npu="950" id560 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id560 -->

**限制与说明**： `self`仅支持fp16，fp32，uint8，int8，int16，int32，int64，bool

</div>

<a class="method_anchor" id="torch_Tensor_greater_equal"></a>

> <font size="3">greater_equal()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.greater_equal](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.greater_equal.html)

**产品支持情况**：

<!-- npu="910b" id561 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id561 -->
<!-- npu="A3" id562 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id562 -->
<!-- npu="950" id563 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id563 -->

**限制与说明**： `self`仅支持fp16，fp32，uint8，int8，int16，int32，int64，bool

</div>

<a class="method_anchor" id="torch_Tensor_greater_equal_"></a>

> <font size="3">greater_equal_()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.greater_equal_](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.greater_equal_.html)

**产品支持情况**：

<!-- npu="910b" id564 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id564 -->
<!-- npu="A3" id565 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id565 -->
<!-- npu="950" id566 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id566 -->

**限制与说明**： `self`仅支持fp16，fp32，uint8，int8，int16，int32，int64，bool

</div>

<a class="method_anchor" id="torch_Tensor_geometric_"></a>

> <font size="3">geometric_()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.geometric_](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.geometric_.html)

**产品支持情况**：

<!-- npu="910b" id567 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id567 -->
<!-- npu="A3" id568 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id568 -->
<!-- npu="950" id569 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id569 -->

</div>

<a class="method_anchor" id="torch_Tensor_ger"></a>

> <font size="3">ger()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.ger](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.ger.html)

**产品支持情况**：

<!-- npu="910b" id570 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id570 -->
<!-- npu="A3" id571 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id571 -->
<!-- npu="950" id572 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id572 -->

</div>

<a class="method_anchor" id="torch_Tensor_get_device"></a>

> <font size="3">get_device()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.get_device](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.get_device.html)

**产品支持情况**：

<!-- npu="910b" id573 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id573 -->
<!-- npu="A3" id574 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id574 -->
<!-- npu="950" id575 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id575 -->

</div>

<a class="method_anchor" id="torch_Tensor_gt"></a>

> <font size="3">gt()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.gt](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.gt.html)

**产品支持情况**：

<!-- npu="910b" id576 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id576 -->
<!-- npu="A3" id577 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id577 -->
<!-- npu="950" id578 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id578 -->

**限制与说明**： `self`仅支持bf16，fp16，fp32，uint8，int8，int16，int32，int64，bool

</div>

<a class="method_anchor" id="torch_Tensor_gt_"></a>

> <font size="3">gt_()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.gt_](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.gt_.html)

**产品支持情况**：

<!-- npu="910b" id579 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id579 -->
<!-- npu="A3" id580 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id580 -->
<!-- npu="950" id581 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id581 -->

**限制与说明**： `self`仅支持bf16，fp16，fp32，uint8，int8，int16，int32，int64，bool

</div>

<a class="method_anchor" id="torch_Tensor_greater"></a>

> <font size="3">greater()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.greater](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.greater.html)

**产品支持情况**：

<!-- npu="910b" id582 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id582 -->
<!-- npu="A3" id583 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id583 -->
<!-- npu="950" id584 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id584 -->

**限制与说明**： `self`仅支持bf16，fp16，fp32，uint8，int8，int16，int32，int64，bool

</div>

<a class="method_anchor" id="torch_Tensor_greater_"></a>

> <font size="3">greater_()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.greater_](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.greater_.html)

**产品支持情况**：

<!-- npu="910b" id585 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id585 -->
<!-- npu="A3" id586 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id586 -->
<!-- npu="950" id587 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id587 -->

**限制与说明**： `self`仅支持fp16，fp32，uint8，int8，int16，int32，int64，bool

</div>

<a class="method_anchor" id="torch_Tensor_half"></a>

> <font size="3">half()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.half](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.half.html)

**产品支持情况**：

<!-- npu="910b" id588 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id588 -->
<!-- npu="A3" id589 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id589 -->
<!-- npu="950" id590 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id590 -->

**限制与说明**： `self`仅支持bf16，fp16，fp32，uint8，int8，int16，int32，int64，bool，complex64，complex128

</div>

<a class="method_anchor" id="torch_Tensor_hardshrink"></a>

> <font size="3">hardshrink()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.hardshrink](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.hardshrink.html)

**产品支持情况**：

<!-- npu="910b" id591 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id591 -->
<!-- npu="A3" id592 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id592 -->
<!-- npu="950" id593 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id593 -->

**限制与说明**： `self`仅支持fp16，fp32

</div>

<a class="method_anchor" id="torch_Tensor_heaviside"></a>

> <font size="3">heaviside()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.heaviside](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.heaviside.html)

**产品支持情况**：

<!-- npu="910b" id594 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id594 -->
<!-- npu="A3" id595 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id595 -->
<!-- npu="950" id596 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id596 -->

**限制与说明**： 可能回退至CPU执行

</div>

<a class="method_anchor" id="torch_Tensor_histc"></a>

> <font size="3">histc()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.histc](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.histc.html)

**产品支持情况**：

<!-- npu="910b" id597 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id597 -->
<!-- npu="A3" id598 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id598 -->
<!-- npu="950" id599 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id599 -->

**限制与说明**： `self`仅支持fp16，fp32

</div>

<a class="method_anchor" id="torch_Tensor_hsplit"></a>

> <font size="3">hsplit()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.hsplit](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.hsplit.html)

**产品支持情况**：

<!-- npu="910b" id600 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id600 -->
<!-- npu="A3" id601 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id601 -->
<!-- npu="950" id602 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id602 -->

**限制与说明**： `self`仅支持fp16，fp32，uint8，int8，int16，int32，int64，bool，complex64，complex128

</div>

<a class="method_anchor" id="torch_Tensor_hypot_"></a>

> <font size="3">hypot_()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.hypot_](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.hypot_.html#torch.Tensor.hypot_)

**产品支持情况**：

<!-- npu="910b" id1465 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1465 -->
<!-- npu="A3" id1466 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1466 -->
<!-- npu="950" id1467 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1467 -->

</div>

<a class="method_anchor" id="torch_Tensor_i0"></a>

> <font size="3">i0()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.i0](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.i0.html#torch.Tensor.i0)

**产品支持情况**：

<!-- npu="910b" id1468 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1468 -->
<!-- npu="A3" id1469 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1469 -->
<!-- npu="950" id1470 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1470 -->

</div>

<a class="method_anchor" id="torch_Tensor_i0_"></a>

> <font size="3">i0_()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.i0_](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.i0_.html#torch.Tensor.i0_)

**产品支持情况**：

<!-- npu="910b" id1471 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1471 -->
<!-- npu="A3" id1472 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1472 -->
<!-- npu="950" id1473 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1473 -->

</div>

<a class="method_anchor" id="torch_Tensor_igamma"></a>

> <font size="3">igamma()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.igamma](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.igamma.html#torch.Tensor.igamma)

**产品支持情况**：

<!-- npu="910b" id1474 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1474 -->
<!-- npu="A3" id1475 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1475 -->
<!-- npu="950" id1476 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1476 -->

</div>

<a class="method_anchor" id="torch_Tensor_igamma_"></a>

> <font size="3">igamma_()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.igamma_](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.igamma_.html#torch.Tensor.igamma_)

**产品支持情况**：

<!-- npu="910b" id1477 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1477 -->
<!-- npu="A3" id1478 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1478 -->
<!-- npu="950" id1479 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1479 -->

</div>

<a class="method_anchor" id="torch_Tensor_igammac"></a>

> <font size="3">igammac()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.igammac](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.igammac.html#torch.Tensor.igammac)

**产品支持情况**：

<!-- npu="910b" id1480 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1480 -->
<!-- npu="A3" id1481 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1481 -->
<!-- npu="950" id1482 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1482 -->

</div>

<a class="method_anchor" id="torch_Tensor_igammac_"></a>

> <font size="3">igammac_()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.igammac_](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.igammac_.html#torch.Tensor.igammac_)

**产品支持情况**：

<!-- npu="910b" id1483 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1483 -->
<!-- npu="A3" id1484 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1484 -->
<!-- npu="950" id1485 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1485 -->

</div>

<a class="method_anchor" id="torch_Tensor_index_add_"></a>

> <font size="3">index_add_()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.index_add_](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.index_add_.html)

**产品支持情况**：

<!-- npu="910b" id603 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id603 -->
<!-- npu="A3" id604 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id604 -->
<!-- npu="950" id605 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id605 -->

**限制与说明**： `self`仅支持fp16，fp32，int64，bool

</div>

<a class="method_anchor" id="torch_Tensor_index_add"></a>

> <font size="3">index_add()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.index_add](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.index_add.html)

**产品支持情况**：

<!-- npu="910b" id606 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id606 -->
<!-- npu="A3" id607 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id607 -->
<!-- npu="950" id608 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id608 -->

**限制与说明**： `self`仅支持fp16，fp32，uint8，int8，int16，int32，int64

</div>

<a class="method_anchor" id="torch_Tensor_index_copy_"></a>

> <font size="3">index_copy_()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.index_copy_](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.index_copy_.html)

**产品支持情况**：

<!-- npu="910b" id609 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id609 -->
<!-- npu="A3" id610 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id610 -->
<!-- npu="950" id611 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id611 -->

**限制与说明**： `self`仅支持fp16，fp32，int16，int32，bool

</div>

<a class="method_anchor" id="torch_Tensor_index_copy"></a>

> <font size="3">index_copy()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.index_copy](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.index_copy.html)

**产品支持情况**：

<!-- npu="910b" id612 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id612 -->
<!-- npu="A3" id613 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id613 -->
<!-- npu="950" id614 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id614 -->

**限制与说明**： `self`仅支持fp16，fp32，uint8，int8，int16，int32，int64，bool，complex64，complex128

</div>

<a class="method_anchor" id="torch_Tensor_index_fill_"></a>

> <font size="3">index_fill_()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.index_fill_](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.index_fill_.html)

**产品支持情况**：

<!-- npu="910b" id615 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id615 -->
<!-- npu="A3" id616 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id616 -->
<!-- npu="950" id617 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id617 -->

**限制与说明**： `self`仅支持fp16，fp32，int32，int64，bool

</div>

<a class="method_anchor" id="torch_Tensor_index_fill"></a>

> <font size="3">index_fill()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.index_fill](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.index_fill.html)

**产品支持情况**：

<!-- npu="910b" id618 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id618 -->
<!-- npu="A3" id619 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id619 -->
<!-- npu="950" id620 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id620 -->

**限制与说明**： `self`仅支持fp16，fp32，int32，bool

</div>

<a class="method_anchor" id="torch_Tensor_index_put_"></a>

> <font size="3">index_put_()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.index_put_](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.index_put_.html)

**产品支持情况**：

<!-- npu="910b" id621 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id621 -->
<!-- npu="A3" id622 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id622 -->
<!-- npu="950" id623 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id623 -->

**限制与说明**：

- `self`仅支持int64

<!-- npu="950,A3,910b" id624 -->
- 在<term>Ascend 950DT系列产品</term>上，输入包含重复索引时，计算结果与GPU实现及<term>Atlas A2训练系列产品</term>/<term>Atlas A3训练系列产品</term>可能存在精度差异。
<!-- end id624 -->

</div>

<a class="method_anchor" id="torch_Tensor_index_put"></a>

> <font size="3">index_put()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.index_put](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.index_put.html)

**产品支持情况**：

<!-- npu="910b" id625 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id625 -->
<!-- npu="A3" id626 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id626 -->
<!-- npu="950" id627 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id627 -->

**限制与说明**：

- `self`仅支持int64

<!-- npu="950,A3,910b" id628 -->
- 在<term>Ascend 950DT系列产品</term>上，输入包含重复索引时，计算结果与GPU实现及<term>Atlas A2训练系列产品</term>/<term>Atlas A3训练系列产品</term>可能存在精度差异。
<!-- end id628 -->

</div>

<a class="method_anchor" id="torch_Tensor_index_reduce_"></a>

> <font size="3">index_reduce_()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.index_reduce_](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.index_reduce_.html)

**产品支持情况**：

<!-- npu="910b" id629 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id629 -->
<!-- npu="A3" id630 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id630 -->
<!-- npu="950" id631 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id631 -->

**限制与说明**： 可能回退至CPU执行

</div>

<a class="method_anchor" id="torch_Tensor_index_reduce"></a>

> <font size="3">index_reduce()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.index_reduce](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.index_reduce.html)

**产品支持情况**：

<!-- npu="910b" id632 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id632 -->
<!-- npu="A3" id633 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id633 -->
<!-- npu="950" id634 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id634 -->

**限制与说明**： 可能回退至CPU执行

</div>

<a class="method_anchor" id="torch_Tensor_index_select"></a>

> <font size="3">index_select()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.index_select](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.index_select.html)

**产品支持情况**：

<!-- npu="910b" id635 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id635 -->
<!-- npu="A3" id636 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id636 -->
<!-- npu="950" id637 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id637 -->

**限制与说明**： `self`仅支持fp16，fp32，int16，int32，int64，bool

</div>

<!-- npu="910b,A3" id1419 -->
<a class="method_anchor" id="torch_Tensor_indices"></a>

> <font size="3">indices()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.indices](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.indices.html)

**产品支持情况**：
<!-- end id1419 -->

<!-- npu="910b" id638 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id638 -->
<!-- npu="A3" id639 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id639 -->

<!-- npu="910b,A3" id1420 -->
</div>
<!-- end id1420 -->

<a class="method_anchor" id="torch_Tensor_inner"></a>

> <font size="3">inner()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.inner](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.inner.html)

**产品支持情况**：

<!-- npu="910b" id641 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id641 -->
<!-- npu="A3" id642 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id642 -->
<!-- npu="950" id643 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id643 -->

**限制与说明**： `self`仅支持fp16，fp32

</div>

<a class="method_anchor" id="torch_Tensor_int"></a>

> <font size="3">int()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.int](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.int.html)

**产品支持情况**：

<!-- npu="910b" id644 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id644 -->
<!-- npu="A3" id645 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id645 -->
<!-- npu="950" id646 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id646 -->

**限制与说明**： `self`仅支持bf16，fp16，fp32，uint8，int8，int16，int32，int64，bool，complex64，complex128

</div>

<a class="method_anchor" id="torch_Tensor_int_repr"></a>

> <font size="3">int_repr()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.int_repr](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.int_repr.html)

**产品支持情况**：

<!-- npu="910b" id647 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id647 -->
<!-- npu="A3" id648 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id648 -->
<!-- npu="950" id649 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id649 -->

</div>

<a class="method_anchor" id="torch_Tensor_inverse"></a>

> <font size="3">inverse()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.inverse](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.inverse.html#torch.Tensor.inverse)

**产品支持情况**：

<!-- npu="910b" id1429 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1429 -->
<!-- npu="A3" id1430 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1430 -->
<!-- npu="950" id1431 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1431 -->

</div>

<a class="method_anchor" id="torch_Tensor_isclose"></a>

> <font size="3">isclose()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.isclose](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.isclose.html)

**产品支持情况**：

<!-- npu="910b" id650 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id650 -->
<!-- npu="A3" id651 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id651 -->
<!-- npu="950" id652 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id652 -->

**限制与说明**： `self`仅支持fp16，fp32，uint8，int32，int64，bool

</div>

<a class="method_anchor" id="torch_Tensor_isfinite"></a>

> <font size="3">isfinite()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.isfinite](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.isfinite.html)

**产品支持情况**：

<!-- npu="910b" id653 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id653 -->
<!-- npu="A3" id654 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id654 -->
<!-- npu="950" id655 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id655 -->

**限制与说明**： `self`仅支持bf16，fp16，fp32，uint8，int8，int16，int32，int64，bool

</div>

<a class="method_anchor" id="torch_Tensor_isinf"></a>

> <font size="3">isinf()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.isinf](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.isinf.html)

**产品支持情况**：

<!-- npu="910b" id656 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id656 -->
<!-- npu="A3" id657 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id657 -->
<!-- npu="950" id658 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id658 -->

**限制与说明**： `self`仅支持bf16，fp16，fp32，fp64，uint8，int8，int16，int32，int64，bool，complex64，complex128

</div>

<a class="method_anchor" id="torch_Tensor_isposinf"></a>

> <font size="3">isposinf()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.isposinf](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.isposinf.html)

**产品支持情况**：

<!-- npu="910b" id659 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id659 -->
<!-- npu="A3" id660 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id660 -->
<!-- npu="950" id661 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id661 -->

**限制与说明**： `self`仅支持fp16，fp32，uint8，int8，int16，int32，int64，bool

</div>

<a class="method_anchor" id="torch_Tensor_isneginf"></a>

> <font size="3">isneginf()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.isneginf](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.isneginf.html)

**产品支持情况**：

<!-- npu="910b" id662 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id662 -->
<!-- npu="A3" id663 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id663 -->
<!-- npu="950" id664 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id664 -->

**限制与说明**： `self`仅支持fp16，fp32，uint8，int8，int16，int32，int64，bool

</div>

<a class="method_anchor" id="torch_Tensor_isnan"></a>

> <font size="3">isnan()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.isnan](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.isnan.html)

**产品支持情况**：

<!-- npu="910b" id665 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id665 -->
<!-- npu="A3" id666 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id666 -->
<!-- npu="950" id667 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id667 -->

**限制与说明**： `self`仅支持bf16，fp16，fp32，fp64，uint8，int8，int16，int32，int64，bool，complex64，complex128

</div>

<a class="method_anchor" id="torch_Tensor_is_contiguous"></a>

> <font size="3">is_contiguous()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.is_contiguous](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.is_contiguous.html)

**产品支持情况**：

<!-- npu="910b" id668 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id668 -->
<!-- npu="A3" id669 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id669 -->
<!-- npu="950" id670 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id670 -->

**限制与说明**： `self`仅支持fp32

</div>

<a class="method_anchor" id="torch_Tensor_is_complex"></a>

> <font size="3">is_complex()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.is_complex](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.is_complex.html)

**产品支持情况**：

<!-- npu="910b" id671 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id671 -->
<!-- npu="A3" id672 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id672 -->
<!-- npu="950" id673 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id673 -->

**限制与说明**： `self`仅支持bf16，fp16，fp32，fp64，uint8，int8，int16，int32，int64，bool，complex64，complex128

</div>

<a class="method_anchor" id="torch_Tensor_is_conj"></a>

> <font size="3">is_conj()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.is_conj](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.is_conj.html)

**产品支持情况**：

<!-- npu="910b" id674 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id674 -->
<!-- npu="A3" id675 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id675 -->
<!-- npu="950" id676 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id676 -->

**限制与说明**： `self`仅支持bf16，fp16，fp32，fp64，uint8，int8，int16，int32，int64，bool，complex64，complex128

</div>

<a class="method_anchor" id="torch_Tensor_is_floating_point"></a>

> <font size="3">is_floating_point()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.is_floating_point](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.is_floating_point.html)

**产品支持情况**：

<!-- npu="910b" id677 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id677 -->
<!-- npu="A3" id678 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id678 -->
<!-- npu="950" id679 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id679 -->

**限制与说明**： `self`仅支持fp32

</div>

<a class="method_anchor" id="torch_Tensor_is_inference"></a>

> <font size="3">is_inference()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.is_inference](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.is_inference.html)

**产品支持情况**：

<!-- npu="910b" id680 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id680 -->
<!-- npu="A3" id681 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id681 -->
<!-- npu="950" id682 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id682 -->

**限制与说明**： `self`仅支持fp32

</div>

<a class="method_anchor" id="torch_Tensor_is_leaf"></a>

> <font size="3">is_leaf()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.is_leaf](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.is_leaf.html)

**产品支持情况**：

<!-- npu="910b" id683 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id683 -->
<!-- npu="A3" id684 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id684 -->
<!-- npu="950" id685 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id685 -->

</div>

<a class="method_anchor" id="torch_Tensor_is_pinned"></a>

> <font size="3">is_pinned()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.is_pinned](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.is_pinned.html)

**产品支持情况**：

<!-- npu="910b" id686 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id686 -->
<!-- npu="A3" id687 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id687 -->
<!-- npu="950" id688 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id688 -->

**限制与说明**： `self`仅支持fp32

</div>

<a class="method_anchor" id="torch_Tensor_is_set_to"></a>

> <font size="3">is_set_to()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.is_set_to](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.is_set_to.html)

**产品支持情况**：

<!-- npu="910b" id689 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id689 -->
<!-- npu="A3" id690 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id690 -->
<!-- npu="950" id691 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id691 -->

**限制与说明**： `self`仅支持fp32

</div>

<a class="method_anchor" id="torch_Tensor_is_shared"></a>

> <font size="3">is_shared()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.is_shared](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.is_shared.html)

**产品支持情况**：

<!-- npu="910b" id692 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id692 -->
<!-- npu="A3" id693 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id693 -->
<!-- npu="950" id694 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id694 -->

</div>

<a class="method_anchor" id="torch_Tensor_is_signed"></a>

> <font size="3">is_signed()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.is_signed](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.is_signed.html)

**产品支持情况**：

<!-- npu="910b" id695 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id695 -->
<!-- npu="A3" id696 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id696 -->
<!-- npu="950" id697 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id697 -->

**限制与说明**： `self`仅支持fp32

</div>

<!-- npu="910b,A3" id1421 -->
<a class="method_anchor" id="torch_Tensor_is_sparse"></a>

> <font size="3">is_sparse()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.is_sparse](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.is_sparse.html)

**产品支持情况**：
<!-- end id1421 -->

<!-- npu="910b" id698 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id698 -->
<!-- npu="A3" id699 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id699 -->

<!-- npu="910b,A3" id1422 -->
**限制与说明**： `self`仅支持fp32

</div>
<!-- end id1422 -->

<a class="method_anchor" id="torch_Tensor_isreal"></a>

> <font size="3">isreal()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.isreal](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.isreal.html)

**产品支持情况**：

<!-- npu="910b" id701 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id701 -->
<!-- npu="A3" id702 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id702 -->
<!-- npu="950" id703 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id703 -->

**限制与说明**： `self`仅支持fp16，fp32，uint8，int8，int16，int32，int64，bool，complex64，complex128

</div>

<a class="method_anchor" id="torch_Tensor_item"></a>

> <font size="3">item()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.item](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.item.html)

**产品支持情况**：

<!-- npu="910b" id704 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id704 -->
<!-- npu="A3" id705 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id705 -->
<!-- npu="950" id706 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id706 -->

**限制与说明**： `self`仅支持fp32

</div>

<a class="method_anchor" id="torch_Tensor_kthvalue"></a>

> <font size="3">kthvalue()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.kthvalue](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.kthvalue.html)

**产品支持情况**：

<!-- npu="910b" id707 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id707 -->
<!-- npu="A3" id708 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id708 -->
<!-- npu="950" id709 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id709 -->

**限制与说明**： `self`仅支持fp16，fp32，int32

</div>

<a class="method_anchor" id="torch_Tensor_lcm"></a>

> <font size="3">lcm()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.lcm](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.lcm.html#torch.Tensor.lcm)

**产品支持情况**：

<!-- npu="910b" id1486 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1486 -->
<!-- npu="A3" id1487 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1487 -->
<!-- npu="950" id1488 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1488 -->

</div>

<a class="method_anchor" id="torch_Tensor_ldexp"></a>

> <font size="3">ldexp()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.ldexp](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.ldexp.html)

**产品支持情况**：

<!-- npu="910b" id710 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id710 -->
<!-- npu="A3" id711 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id711 -->
<!-- npu="950" id712 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id712 -->

**限制与说明**： `self`仅支持fp16，fp32，uint8，int8，int16，int32，int64，bool，complex64，complex128

</div>

<a class="method_anchor" id="torch_Tensor_ldexp_"></a>

> <font size="3">ldexp_()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.ldexp_](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.ldexp_.html)

**产品支持情况**：

<!-- npu="910b" id713 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id713 -->
<!-- npu="A3" id714 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id714 -->
<!-- npu="950" id715 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id715 -->

**限制与说明**： `self`仅支持fp16，fp32，complex64，complex128

</div>

<a class="method_anchor" id="torch_Tensor_le"></a>

> <font size="3">le()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.le](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.le.html)

**产品支持情况**：

<!-- npu="910b" id716 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id716 -->
<!-- npu="A3" id717 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id717 -->
<!-- npu="950" id718 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id718 -->

**限制与说明**： `self`仅支持bf16，fp16，fp32，uint8，int8，int16，int32，int64，bool

</div>

<a class="method_anchor" id="torch_Tensor_le_"></a>

> <font size="3">le_()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.le_](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.le_.html)

**产品支持情况**：

<!-- npu="910b" id719 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id719 -->
<!-- npu="A3" id720 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id720 -->
<!-- npu="950" id721 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id721 -->

**限制与说明**： `self`仅支持fp16，fp32，uint8，int8，int16，int32，int64，bool

</div>

<a class="method_anchor" id="torch_Tensor_less_equal"></a>

> <font size="3">less_equal()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.less_equal](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.less_equal.html)

**产品支持情况**：

<!-- npu="910b" id722 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id722 -->
<!-- npu="A3" id723 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id723 -->
<!-- npu="950" id724 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id724 -->

**限制与说明**： `self`仅支持fp16，fp32，fp64，uint8，int8，int16，int32，int64，bool

</div>

<a class="method_anchor" id="torch_Tensor_less_equal_"></a>

> <font size="3">less_equal_()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.less_equal_](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.less_equal_.html)

**产品支持情况**：

<!-- npu="910b" id725 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id725 -->
<!-- npu="A3" id726 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id726 -->
<!-- npu="950" id727 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id727 -->

**限制与说明**： `self`仅支持fp16，fp32，uint8，int8，int16，int32，int64，bool

</div>

<a class="method_anchor" id="torch_Tensor_lerp"></a>

> <font size="3">lerp()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.lerp](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.lerp.html)

**产品支持情况**：

<!-- npu="910b" id728 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id728 -->
<!-- npu="A3" id729 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id729 -->
<!-- npu="950" id730 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id730 -->

**限制与说明**： `self`仅支持fp16，fp32

</div>

<a class="method_anchor" id="torch_Tensor_lerp_"></a>

> <font size="3">lerp_()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.lerp_](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.lerp_.html)

**产品支持情况**：

<!-- npu="910b" id731 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id731 -->
<!-- npu="A3" id732 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id732 -->
<!-- npu="950" id733 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id733 -->

**限制与说明**： `self`仅支持fp16，fp32

</div>

<a class="method_anchor" id="torch_Tensor_lgamma"></a>

> <font size="3">lgamma()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.lgamma](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.lgamma.html#torch.Tensor.lgamma)

**产品支持情况**：

<!-- npu="910b" id1489 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1489 -->
<!-- npu="A3" id1490 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1490 -->
<!-- npu="950" id1491 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1491 -->

</div>

<a class="method_anchor" id="torch_Tensor_lgamma_"></a>

> <font size="3">lgamma_()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.lgamma_](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.lgamma_.html#torch.Tensor.lgamma_)

**产品支持情况**：

<!-- npu="910b" id1492 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1492 -->
<!-- npu="A3" id1493 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1493 -->
<!-- npu="950" id1494 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1494 -->

</div>

<a class="method_anchor" id="torch_Tensor_log"></a>

> <font size="3">log()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.log](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.log.html)

**产品支持情况**：

<!-- npu="910b" id734 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id734 -->
<!-- npu="A3" id735 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id735 -->
<!-- npu="950" id736 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id736 -->

**限制与说明**： `self`仅支持bf16，fp16，fp32，int64，bool，complex64，complex128

</div>

<a class="method_anchor" id="torch_Tensor_log_"></a>

> <font size="3">log_()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.log_](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.log_.html)

**产品支持情况**：

<!-- npu="910b" id737 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id737 -->
<!-- npu="A3" id738 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id738 -->
<!-- npu="950" id739 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id739 -->

**限制与说明**： `self`仅支持bf16，fp16，fp32，complex64，complex128

</div>

<a class="method_anchor" id="torch_Tensor_log10"></a>

> <font size="3">log10()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.log10](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.log10.html)

**产品支持情况**：

<!-- npu="910b" id740 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id740 -->
<!-- npu="A3" id741 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id741 -->
<!-- npu="950" id742 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id742 -->

**限制与说明**： `self`仅支持bf16，fp16，fp32，fp64，uint8，int8，int16，int32，int64，bool，complex64，complex128

</div>

<a class="method_anchor" id="torch_Tensor_log10_"></a>

> <font size="3">log10_()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.log10_](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.log10_.html)

**产品支持情况**：

<!-- npu="910b" id743 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id743 -->
<!-- npu="A3" id744 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id744 -->
<!-- npu="950" id745 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id745 -->

**限制与说明**： `self`仅支持bf16，fp16，fp32，fp64，complex64，complex128

</div>

<a class="method_anchor" id="torch_Tensor_log1p"></a>

> <font size="3">log1p()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.log1p](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.log1p.html)

**产品支持情况**：

<!-- npu="910b" id746 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id746 -->
<!-- npu="A3" id747 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id747 -->
<!-- npu="950" id748 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id748 -->

**限制与说明**： `self`仅支持fp16，fp32，uint8，int8，int16，int32，int64，bool

</div>

<a class="method_anchor" id="torch_Tensor_log1p_"></a>

> <font size="3">log1p_()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.log1p_](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.log1p_.html)

**产品支持情况**：

<!-- npu="910b" id749 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id749 -->
<!-- npu="A3" id750 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id750 -->
<!-- npu="950" id751 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id751 -->

**限制与说明**： `self`仅支持fp16，fp32

</div>

<a class="method_anchor" id="torch_Tensor_log2"></a>

> <font size="3">log2()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.log2](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.log2.html)

**产品支持情况**：

<!-- npu="910b" id752 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id752 -->
<!-- npu="A3" id753 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id753 -->
<!-- npu="950" id754 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id754 -->

**限制与说明**： `self`仅支持bf16，fp16，fp32，fp64，uint8，int8，int16，int32，int64，bool，complex64，complex128

</div>

<a class="method_anchor" id="torch_Tensor_log2_"></a>

> <font size="3">log2_()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.log2_](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.log2_.html)

**产品支持情况**：

<!-- npu="910b" id755 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id755 -->
<!-- npu="A3" id756 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id756 -->
<!-- npu="950" id757 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id757 -->

**限制与说明**： `self`仅支持fp16，fp32，complex64，complex128

</div>

<a class="method_anchor" id="torch_Tensor_logaddexp"></a>

> <font size="3">logaddexp()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.logaddexp](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.logaddexp.html)

**产品支持情况**：

<!-- npu="910b" id758 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id758 -->
<!-- npu="A3" id759 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id759 -->
<!-- npu="950" id760 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id760 -->

**限制与说明**： `self`仅支持fp16，fp32，int16，int32，int64，bool

</div>

<a class="method_anchor" id="torch_Tensor_logaddexp2"></a>

> <font size="3">logaddexp2()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.logaddexp2](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.logaddexp2.html)

**产品支持情况**：

<!-- npu="910b" id761 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id761 -->
<!-- npu="A3" id762 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id762 -->
<!-- npu="950" id763 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id763 -->

**限制与说明**： `self`仅支持fp16，fp32

</div>

<a class="method_anchor" id="torch_Tensor_logsumexp"></a>

> <font size="3">logsumexp()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.logsumexp](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.logsumexp.html)

**产品支持情况**：

<!-- npu="910b" id764 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id764 -->
<!-- npu="A3" id765 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id765 -->
<!-- npu="950" id766 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id766 -->

**限制与说明**： `self`仅支持fp16，fp32，uint8，int8，int16，int32，int64，bool

</div>

<a class="method_anchor" id="torch_Tensor_logical_and"></a>

> <font size="3">logical_and()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.logical_and](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.logical_and.html)

**产品支持情况**：

<!-- npu="910b" id767 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id767 -->
<!-- npu="A3" id768 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id768 -->
<!-- npu="950" id769 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id769 -->

**限制与说明**： `self`仅支持bf16，fp16，fp32，uint8，int8，int16，int32，int64，bool，complex64，complex128

</div>

<a class="method_anchor" id="torch_Tensor_logical_and_"></a>

> <font size="3">logical_and_()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.logical_and_](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.logical_and_.html)

**产品支持情况**：

<!-- npu="910b" id770 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id770 -->
<!-- npu="A3" id771 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id771 -->
<!-- npu="950" id772 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id772 -->

**限制与说明**： `self`仅支持bf16，fp16，fp32，uint8，int8，int16，int32，int64，bool，complex64，complex128

</div>

<a class="method_anchor" id="torch_Tensor_logical_not"></a>

> <font size="3">logical_not()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.logical_not](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.logical_not.html)

**产品支持情况**：

<!-- npu="910b" id773 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id773 -->
<!-- npu="A3" id774 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id774 -->
<!-- npu="950" id775 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id775 -->

**限制与说明**： `self`仅支持fp16，fp32，uint8，int8，int16，int32，int64，bool

</div>

<a class="method_anchor" id="torch_Tensor_logical_not_"></a>

> <font size="3">logical_not_()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.logical_not_](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.logical_not_.html)

**产品支持情况**：

<!-- npu="910b" id776 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id776 -->
<!-- npu="A3" id777 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id777 -->
<!-- npu="950" id778 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id778 -->

**限制与说明**： `self`仅支持fp16，fp32，uint8，int8，int16，int32，int64，bool

</div>

<a class="method_anchor" id="torch_Tensor_logical_or"></a>

> <font size="3">logical_or()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.logical_or](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.logical_or.html)

**产品支持情况**：

<!-- npu="910b" id779 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id779 -->
<!-- npu="A3" id780 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id780 -->
<!-- npu="950" id781 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id781 -->

**限制与说明**： `self`仅支持bf16，fp16，fp32，uint8，int8，int16，int32，int64，bool，complex64，complex128

</div>

<a class="method_anchor" id="torch_Tensor_logical_or_"></a>

> <font size="3">logical_or_()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.logical_or_](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.logical_or_.html)

**产品支持情况**：

<!-- npu="910b" id782 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id782 -->
<!-- npu="A3" id783 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id783 -->
<!-- npu="950" id784 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id784 -->

**限制与说明**： `self`仅支持fp16，fp32，uint8，int8，int16，int32，int64，bool，complex64，complex128

</div>

<a class="method_anchor" id="torch_Tensor_logical_xor"></a>

> <font size="3">logical_xor()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.logical_xor](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.logical_xor.html)

**产品支持情况**：

<!-- npu="910b" id785 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id785 -->
<!-- npu="A3" id786 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id786 -->
<!-- npu="950" id787 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id787 -->

**限制与说明**：

- `self`仅支持fp16，fp32，uint8，int8，int16，int32，int64，bool，complex64，complex128
- 可能回退至CPU执行

</div>

<a class="method_anchor" id="torch_Tensor_logical_xor_"></a>

> <font size="3">logical_xor_()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.logical_xor_](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.logical_xor_.html)

**产品支持情况**：

<!-- npu="910b" id788 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id788 -->
<!-- npu="A3" id789 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id789 -->
<!-- npu="950" id790 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id790 -->

**限制与说明**： `self`仅支持fp16，fp32，uint8，int8，int16，int32，int64，bool，complex64，complex128

</div>

<a class="method_anchor" id="torch_Tensor_logit"></a>

> <font size="3">logit()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.logit](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.logit.html)

**产品支持情况**：

<!-- npu="910b" id791 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id791 -->
<!-- npu="A3" id792 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id792 -->
<!-- npu="950" id793 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id793 -->

**限制与说明**：

- `self`仅支持bf16，fp16，fp32
- `eps`取值大于1时输出为nan，`eps`取值为1时输出为inf

</div>

<a class="method_anchor" id="torch_Tensor_logit_"></a>

> <font size="3">logit_()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.logit_](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.logit_.html)

**产品支持情况**：

<!-- npu="910b" id794 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id794 -->
<!-- npu="A3" id795 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id795 -->
<!-- npu="950" id796 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id796 -->

**限制与说明**：

- `self`仅支持bf16，fp16，fp32
- `eps`取值大于1时输出为nan，`eps`取值为1时输出为inf

</div>

<a class="method_anchor" id="torch_Tensor_long"></a>

> <font size="3">long()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.long](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.long.html)

**产品支持情况**：

<!-- npu="910b" id797 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id797 -->
<!-- npu="A3" id798 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id798 -->
<!-- npu="950" id799 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id799 -->

**限制与说明**： `self`仅支持bf16，fp16，fp32，uint8，int8，int16，int32，int64，bool，complex64，complex128

</div>

<a class="method_anchor" id="torch_Tensor_lt"></a>

> <font size="3">lt()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.lt](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.lt.html)

**产品支持情况**：

<!-- npu="910b" id800 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id800 -->
<!-- npu="A3" id801 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id801 -->
<!-- npu="950" id802 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id802 -->

**限制与说明**： `self`仅支持bf16，fp16，fp32，uint8，int8，int16，int32，int64，bool

</div>

<a class="method_anchor" id="torch_Tensor_lt_"></a>

> <font size="3">lt_()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.lt_](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.lt_.html)

**产品支持情况**：

<!-- npu="910b" id803 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id803 -->
<!-- npu="A3" id804 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id804 -->
<!-- npu="950" id805 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id805 -->

**限制与说明**： `self`仅支持fp16，fp32，uint8，int8，int16，int32，int64，bool

</div>

<a class="method_anchor" id="torch_Tensor_less"></a>

> <font size="3">less()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.less](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.less.html)

**产品支持情况**：

<!-- npu="910b" id806 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id806 -->
<!-- npu="A3" id807 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id807 -->
<!-- npu="950" id808 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id808 -->

**限制与说明**： `self`仅支持bf16，fp16，fp32，uint8，int8，int16，int32，int64，bool

</div>

<a class="method_anchor" id="torch_Tensor_less_"></a>

> <font size="3">less_()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.less_](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.less_.html)

**产品支持情况**：

<!-- npu="910b" id809 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id809 -->
<!-- npu="A3" id810 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id810 -->
<!-- npu="950" id811 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id811 -->

**限制与说明**： `self`仅支持fp16，fp32，uint8，int8，int16，int32，int64，bool

</div>

<a class="method_anchor" id="torch_Tensor_as_subclass"></a>

> <font size="3">as_subclass()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.as_subclass](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.as_subclass.html)

**产品支持情况**：

<!-- npu="910b" id812 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id812 -->
<!-- npu="A3" id813 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id813 -->
<!-- npu="950" id814 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id814 -->

</div>

<a class="method_anchor" id="torch_Tensor_map_"></a>

> <font size="3">map_()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.map_](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.map_.html)

**产品支持情况**：

<!-- npu="910b" id815 -->
- <term>Atlas A2训练系列产品</term>：暂不支持
<!-- end id815 -->
<!-- npu="A3" id816 -->
- <term>Atlas A3训练系列产品</term>：暂不支持
<!-- end id816 -->
<!-- npu="950" id817 -->
- <term>Ascend 950DT系列产品</term>：暂不支持
<!-- end id817 -->

**限制与说明**：`self`和`tensor`均须为CPU张量。

</div>

<a class="method_anchor" id="torch_Tensor_masked_scatter_"></a>

> <font size="3">masked_scatter_()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.masked_scatter_](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.masked_scatter_.html)

**产品支持情况**：

<!-- npu="910b" id818 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id818 -->
<!-- npu="A3" id819 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id819 -->
<!-- npu="950" id820 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id820 -->

**限制与说明**： `self`仅支持fp32，int64，bool

</div>

<a class="method_anchor" id="torch_Tensor_masked_scatter"></a>

> <font size="3">masked_scatter()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.masked_scatter](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.masked_scatter.html)

**产品支持情况**：

<!-- npu="910b" id821 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id821 -->
<!-- npu="A3" id822 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id822 -->
<!-- npu="950" id823 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id823 -->

**限制与说明**：

- `self`仅支持bf16，fp16，fp32，fp64，uint8，int8，int16，int32，int64，bool

<!-- npu="950" id1397 -->
- 在<term>Ascend 950DT系列产品</term>上，`mask`中`True`的数量不能超过`source`的元素数量，否则会报错，与GPU实现一致
<!-- end id1397 -->

</div>

<a class="method_anchor" id="torch_Tensor_masked_fill_"></a>

> <font size="3">masked_fill_()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.masked_fill_](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.masked_fill_.html)

**产品支持情况**：

<!-- npu="910b" id824 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id824 -->
<!-- npu="A3" id825 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id825 -->
<!-- npu="950" id826 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id826 -->

**限制与说明**： `self`仅支持bf16，fp16，fp32，int8，int32，int64，bool

</div>

<a class="method_anchor" id="torch_Tensor_masked_fill"></a>

> <font size="3">masked_fill()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.masked_fill](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.masked_fill.html)

**产品支持情况**：

<!-- npu="910b" id827 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id827 -->
<!-- npu="A3" id828 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id828 -->
<!-- npu="950" id829 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id829 -->

**限制与说明**： `self`仅支持fp16，fp32，int64，bool

</div>

<a class="method_anchor" id="torch_Tensor_masked_select"></a>

> <font size="3">masked_select()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.masked_select](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.masked_select.html)

**产品支持情况**：

<!-- npu="910b" id830 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id830 -->
<!-- npu="A3" id831 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id831 -->
<!-- npu="950" id832 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id832 -->

**限制与说明**： `self`仅支持fp32，bool

</div>

<a class="method_anchor" id="torch_Tensor_matmul"></a>

> <font size="3">matmul()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.matmul](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.matmul.html)

**产品支持情况**：

<!-- npu="910b" id833 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id833 -->
<!-- npu="A3" id834 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id834 -->
<!-- npu="950" id835 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id835 -->

**限制与说明**：

- `self`仅支持bf16，fp16，fp32

- 支持Named Tensor

<!-- npu="950" id1632 -->
- 在<term>Ascend 950DT系列产品</term>上，左、右矩阵`2d/fp32/nd`输入，默认（不设置`cube_math_type`与`allow_hf32`时）或者设置`cube_math_type`为`USE_FP32_ADD`，将使能高精度`fp32 vector`，此模式下将提升精度，但性能可能会降低。若`cube_math_type`设置为`KEEP_DTYPE`，将使能高性能`fp32 cube`，此模式下`fp32`输入的计算结果与GPU实现及<term>Atlas A2训练系列产品</term>/<term>Atlas A3训练系列产品</term>可能存在精度差异。
<!-- end id1632 -->

</div>

<a class="method_anchor" id="torch_Tensor_matrix_power"></a>

> <font size="3">matrix_power()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.matrix_power](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.matrix_power.html)

**产品支持情况**：

<!-- npu="910b" id836 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id836 -->
<!-- npu="A3" id837 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id837 -->
<!-- npu="950" id838 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id838 -->

**限制与说明**： `self`仅支持fp16，fp32

</div>

<a class="method_anchor" id="torch_Tensor_max"></a>

> <font size="3">max()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.max](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.max.html)

**产品支持情况**：

<!-- npu="910b" id839 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id839 -->
<!-- npu="A3" id840 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id840 -->
<!-- npu="950" id841 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id841 -->

**限制与说明**： `self`仅支持bf16，fp16，fp32，int64，bool

</div>

<a class="method_anchor" id="torch_Tensor_maximum"></a>

> <font size="3">maximum()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.maximum](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.maximum.html)

**产品支持情况**：

<!-- npu="910b" id842 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id842 -->
<!-- npu="A3" id843 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id843 -->
<!-- npu="950" id844 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id844 -->

**限制与说明**： `self`仅支持bf16，fp16，fp32，uint8，int8，int16，int32，int64，bool

</div>

<a class="method_anchor" id="torch_Tensor_mean"></a>

> <font size="3">mean()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.mean](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.mean.html)

**产品支持情况**：

<!-- npu="910b" id845 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id845 -->
<!-- npu="A3" id846 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id846 -->
<!-- npu="950" id847 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id847 -->

**限制与说明**： `self`仅支持bf16，fp16，fp32，complex64，complex128

</div>

<a class="method_anchor" id="torch_Tensor_nanmean"></a>

> <font size="3">nanmean()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.nanmean](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.nanmean.html)

**产品支持情况**：

<!-- npu="910b" id848 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id848 -->
<!-- npu="A3" id849 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id849 -->
<!-- npu="950" id850 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id850 -->

**限制与说明**： `self`仅支持fp16，fp32

</div>

<a class="method_anchor" id="torch_Tensor_median"></a>

> <font size="3">median()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.median](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.median.html)

**产品支持情况**：

<!-- npu="910b" id851 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id851 -->
<!-- npu="A3" id852 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id852 -->
<!-- npu="950" id853 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id853 -->

**限制与说明**：

- `self`仅支持bf16，fp16，fp32，uint8，int8，int16，int32，int64
- `input`为bf16时，`dim`不取`input`轴值为1的维度

</div>

<a class="method_anchor" id="torch_Tensor_min"></a>

> <font size="3">min()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.min](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.min.html)

**产品支持情况**：

<!-- npu="910b" id854 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id854 -->
<!-- npu="A3" id855 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id855 -->
<!-- npu="950" id856 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id856 -->

**限制与说明**： `self`仅支持bf16，fp16，fp32，int64，bool

</div>

<a class="method_anchor" id="torch_Tensor_minimum"></a>

> <font size="3">minimum()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.minimum](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.minimum.html)

**产品支持情况**：

<!-- npu="910b" id857 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id857 -->
<!-- npu="A3" id858 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id858 -->
<!-- npu="950" id859 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id859 -->

**限制与说明**： `self`仅支持bf16，fp16，fp32，uint8，int8，int16，int32，int64，bool

</div>

<a class="method_anchor" id="torch_Tensor_mm"></a>

> <font size="3">mm()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.mm](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.mm.html)

**产品支持情况**：

<!-- npu="910b" id860 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id860 -->
<!-- npu="A3" id861 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id861 -->
<!-- npu="950" id862 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id862 -->

**限制与说明**：

- `self`仅支持fp16，fp32

<!-- npu="950" id1398 -->
- 在<term>Ascend 950DT系列产品</term>上，左、右矩阵`2d/fp32/nd`输入，默认（不设置`cube_math_type`与`allow_hf32`时）或者设置`cube_math_type`为`USE_FP32_ADD`，将使能高精度`fp32 vector`，此模式下将提升精度，但性能可能会降低。若`cube_math_type`设置为`KEEP_DTYPE`，将使能高性能`fp32 cube`，此模式下`fp32`输入的计算结果与GPU实现及<term>Atlas A2训练系列产品</term>/<term>Atlas A3训练系列产品</term>可能存在精度差异。
<!-- end id1398 -->

</div>

<a class="method_anchor" id="torch_Tensor_mode"></a>

> <font size="3">mode()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.mode](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.mode.html)

**产品支持情况**：

<!-- npu="910b" id866 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id866 -->
<!-- npu="A3" id867 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id867 -->
<!-- npu="950" id868 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id868 -->

</div>

<a class="method_anchor" id="torch_Tensor_movedim"></a>

> <font size="3">movedim()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.movedim](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.movedim.html)

**产品支持情况**：

<!-- npu="910b" id869 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id869 -->
<!-- npu="A3" id870 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id870 -->
<!-- npu="950" id871 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id871 -->

**限制与说明**： `self`仅支持fp16，fp32，uint8，int8，int16，int32，int64，bool，complex64，complex128

</div>

<a class="method_anchor" id="torch_Tensor_moveaxis"></a>

> <font size="3">moveaxis()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.moveaxis](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.moveaxis.html)

**产品支持情况**：

<!-- npu="910b" id872 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id872 -->
<!-- npu="A3" id873 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id873 -->
<!-- npu="950" id874 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id874 -->

**限制与说明**： `self`仅支持fp16，fp32，uint8，int8，int16，int32，int64，bool，complex64，complex128

</div>

<a class="method_anchor" id="torch_Tensor_msort"></a>

> <font size="3">msort()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.msort](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.msort.html)

**产品支持情况**：

<!-- npu="910b" id875 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id875 -->
<!-- npu="A3" id876 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id876 -->
<!-- npu="950" id877 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id877 -->

**限制与说明**： `self`仅支持fp16，fp32，uint8，int8，int16，int32，int64

</div>

<a class="method_anchor" id="torch_Tensor_mul"></a>

> <font size="3">mul()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.mul](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.mul.html)

**产品支持情况**：

<!-- npu="910b" id878 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id878 -->
<!-- npu="A3" id879 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id879 -->
<!-- npu="950" id880 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id880 -->

**限制与说明**： `self`仅支持bf16，fp16，fp32，uint8，int8，int16，int32，int64，bool，complex64，complex128

</div>

<a class="method_anchor" id="torch_Tensor_mul_"></a>

> <font size="3">mul_()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.mul_](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.mul_.html)

**产品支持情况**：

<!-- npu="910b" id881 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id881 -->
<!-- npu="A3" id882 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id882 -->
<!-- npu="950" id883 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id883 -->

**限制与说明**： `self`仅支持bf16，fp16，fp32，uint8，int8，int16，int32，int64，bool

</div>

<a class="method_anchor" id="torch_Tensor_multiply"></a>

> <font size="3">multiply()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.multiply](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.multiply.html)

**产品支持情况**：

<!-- npu="910b" id884 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id884 -->
<!-- npu="A3" id885 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id885 -->
<!-- npu="950" id886 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id886 -->

**限制与说明**： `self`仅支持bf16，fp16，fp32，uint8，int8，int16，int32，int64，bool，complex64，complex128

</div>

<a class="method_anchor" id="torch_Tensor_multiply_"></a>

> <font size="3">multiply_()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.multiply_](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.multiply_.html)

**产品支持情况**：

<!-- npu="910b" id887 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id887 -->
<!-- npu="A3" id888 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id888 -->
<!-- npu="950" id889 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id889 -->

**限制与说明**： `self`仅支持fp16，fp32，uint8，int8，int16，int32，int64，bool，complex64，complex128

</div>

<a class="method_anchor" id="torch_Tensor_multinomial"></a>

> <font size="3">multinomial()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.multinomial](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.multinomial.html)

**产品支持情况**：

<!-- npu="910b" id890 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id890 -->
<!-- npu="A3" id891 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id891 -->
<!-- npu="950" id892 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id892 -->

**限制与说明**： `self`仅支持fp16，fp32

</div>

<a class="method_anchor" id="torch_Tensor_mv"></a>

> <font size="3">mv()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.mv](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.mv.html#torch.Tensor.mv)

**产品支持情况**：

<!-- npu="910b" id1498 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1498 -->
<!-- npu="A3" id1499 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1499 -->
<!-- npu="950" id1500 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1500 -->

</div>

<a class="method_anchor" id="torch_Tensor_mvlgamma_"></a>

> <font size="3">mvlgamma_()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.mvlgamma_](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.mvlgamma_.html#torch.Tensor.mvlgamma_)

**产品支持情况**：

<!-- npu="910b" id1501 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1501 -->
<!-- npu="A3" id1502 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1502 -->
<!-- npu="950" id1503 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1503 -->

</div>

<a class="method_anchor" id="torch_Tensor_nansum"></a>

> <font size="3">nansum()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.nansum](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.nansum.html)

**产品支持情况**：

<!-- npu="910b" id893 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id893 -->
<!-- npu="A3" id894 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id894 -->
<!-- npu="950" id895 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id895 -->

**限制与说明**：

- `self`仅支持bf16，fp16，fp32，uint8，int8，int16，int32，int64，bool

<!-- npu="950" id896 -->
- <term>Ascend 950DT系列产品</term>：不支持uint8，int8，int16，int32，int64，bool
<!-- end id896 -->

</div>

<a class="method_anchor" id="torch_Tensor_narrow"></a>

> <font size="3">narrow()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.narrow](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.narrow.html)

**产品支持情况**：

<!-- npu="910b" id897 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id897 -->
<!-- npu="A3" id898 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id898 -->
<!-- npu="950" id899 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id899 -->

**限制与说明**： `self`仅支持bf16，fp16，fp32，fp64，uint8，int8，int16，int32，int64，bool，complex64，complex128

</div>

<a class="method_anchor" id="torch_Tensor_narrow_copy"></a>

> <font size="3">narrow_copy()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.narrow_copy](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.narrow_copy.html)

**产品支持情况**：

<!-- npu="910b" id900 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id900 -->
<!-- npu="A3" id901 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id901 -->
<!-- npu="950" id902 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id902 -->

**限制与说明**： `self`仅支持fp16，fp32，uint8，int8，int16，int32，int64，bool，complex64，complex128

</div>

<a class="method_anchor" id="torch_Tensor_ndimension"></a>

> <font size="3">ndimension()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.ndimension](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.ndimension.html)

**产品支持情况**：

<!-- npu="910b" id903 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id903 -->
<!-- npu="A3" id904 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id904 -->
<!-- npu="950" id905 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id905 -->

**限制与说明**： `self`仅支持fp32

</div>

<a class="method_anchor" id="torch_Tensor_nan_to_num"></a>

> <font size="3">nan_to_num()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.nan_to_num](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.nan_to_num.html)

**产品支持情况**：

<!-- npu="910b" id906 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id906 -->
<!-- npu="A3" id907 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id907 -->
<!-- npu="950" id908 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id908 -->

<!-- npu="950" id1385 -->
**限制与说明**： <term>Ascend 950DT系列产品</term>：不支持fp64，complex64，complex128
<!-- end id1385 -->

</div>

<a class="method_anchor" id="torch_Tensor_nan_to_num_"></a>

> <font size="3">nan_to_num_()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.nan_to_num_](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.nan_to_num_.html)

**产品支持情况**：

<!-- npu="910b" id909 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id909 -->
<!-- npu="A3" id910 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id910 -->
<!-- npu="950" id911 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id911 -->

</div>

<a class="method_anchor" id="torch_Tensor_ne"></a>

> <font size="3">ne()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.ne](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.ne.html)

**产品支持情况**：

<!-- npu="910b" id912 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id912 -->
<!-- npu="A3" id913 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id913 -->
<!-- npu="950" id914 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id914 -->

**限制与说明**： `self`仅支持bf16，fp16，fp32，uint8，int8，int16，int32，int64，bool，complex64，complex128

</div>

<a class="method_anchor" id="torch_Tensor_ne_"></a>

> <font size="3">ne_()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.ne_](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.ne_.html)

**产品支持情况**：

<!-- npu="910b" id915 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id915 -->
<!-- npu="A3" id916 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id916 -->
<!-- npu="950" id917 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id917 -->

**限制与说明**： `self`仅支持fp16，fp32，uint8，int8，int16，int32，int64，bool，complex64，complex128

</div>

<a class="method_anchor" id="torch_Tensor_nextafter_"></a>

> <font size="3">nextafter_()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.nextafter_](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.nextafter_.html)

**产品支持情况**：

<!-- npu="910b" id918 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id918 -->
<!-- npu="A3" id919 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id919 -->
<!-- npu="950" id920 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id920 -->

**限制与说明**： 回退至CPU执行

</div>

<a class="method_anchor" id="torch_Tensor_not_equal"></a>

> <font size="3">not_equal()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.not_equal](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.not_equal.html)

**产品支持情况**：

<!-- npu="910b" id921 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id921 -->
<!-- npu="A3" id922 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id922 -->
<!-- npu="950" id923 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id923 -->

**限制与说明**：

- `self`仅支持bf16，fp16，fp32，uint8，int8，int16，int32，int64，bool，complex64，complex128
- 可能回退至CPU执行

</div>

<a class="method_anchor" id="torch_Tensor_not_equal_"></a>

> <font size="3">not_equal_()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.not_equal_](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.not_equal_.html)

**产品支持情况**：

<!-- npu="910b" id924 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id924 -->
<!-- npu="A3" id925 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id925 -->
<!-- npu="950" id926 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id926 -->

**限制与说明**： `self`仅支持fp16，fp32，uint8，int8，int16，int32，int64，bool，complex64，complex128

</div>

<a class="method_anchor" id="torch_Tensor_neg"></a>

> <font size="3">neg()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.neg](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.neg.html)

**产品支持情况**：

<!-- npu="910b" id927 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id927 -->
<!-- npu="A3" id928 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id928 -->
<!-- npu="950" id929 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id929 -->

**限制与说明**： `self`仅支持fp16，fp32，int8，int32，int64，complex64，complex128

</div>

<a class="method_anchor" id="torch_Tensor_neg_"></a>

> <font size="3">neg_()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.neg_](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.neg_.html)

**产品支持情况**：

<!-- npu="910b" id930 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id930 -->
<!-- npu="A3" id931 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id931 -->
<!-- npu="950" id932 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id932 -->

**限制与说明**：

- `self`仅支持bf16，fp16，fp32，int8，int32，int64，complex64，complex128
- 可能回退至CPU执行

</div>

<a class="method_anchor" id="torch_Tensor_negative"></a>

> <font size="3">negative()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.negative](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.negative.html)

**产品支持情况**：

<!-- npu="910b" id933 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id933 -->
<!-- npu="A3" id934 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id934 -->
<!-- npu="950" id935 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id935 -->

**限制与说明**： `self`仅支持fp16，fp32，int8，int32，int64，complex64，complex128

</div>

<a class="method_anchor" id="torch_Tensor_negative_"></a>

> <font size="3">negative_()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.negative_](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.negative_.html)

**产品支持情况**：

<!-- npu="910b" id936 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id936 -->
<!-- npu="A3" id937 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id937 -->
<!-- npu="950" id938 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id938 -->

**限制与说明**： `self`仅支持fp16，fp32，int8，int32，int64，complex64，complex128

</div>

<a class="method_anchor" id="torch_Tensor_nelement"></a>

> <font size="3">nelement()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.nelement](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.nelement.html)

**产品支持情况**：

<!-- npu="910b" id939 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id939 -->
<!-- npu="A3" id940 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id940 -->
<!-- npu="950" id941 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id941 -->

</div>

<a class="method_anchor" id="torch_Tensor_nonzero"></a>

> <font size="3">nonzero()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.nonzero](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.nonzero.html)

**产品支持情况**：

<!-- npu="910b" id942 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id942 -->
<!-- npu="A3" id943 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id943 -->
<!-- npu="950" id944 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id944 -->

**限制与说明**：

- `self`仅支持fp16，fp32，uint8，int8，int16，int32，int64，bool
- 不支持nan场景

</div>

<a class="method_anchor" id="torch_Tensor_norm"></a>

> <font size="3">norm()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.norm](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.norm.html)

**产品支持情况**：

<!-- npu="910b" id945 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id945 -->
<!-- npu="A3" id946 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id946 -->
<!-- npu="950" id947 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id947 -->

**限制与说明**：

- `self`仅支持bf16，fp16，fp32，fp64

<!-- npu="950" id948 -->
- <term>Ascend 950DT系列产品</term>：不支持fp64
<!-- end id948 -->

</div>

<a class="method_anchor" id="torch_Tensor_normal_"></a>

> <font size="3">normal_()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.normal_](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.normal_.html)

**产品支持情况**：

<!-- npu="910b" id949 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id949 -->
<!-- npu="A3" id950 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id950 -->
<!-- npu="950" id951 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id951 -->

**限制与说明**：

- `self`仅支持bf16，fp16，fp32
- 可能回退至CPU执行

<!-- npu="950" id1401 -->
- 在<term>Ascend 950DT系列产品</term>上，随机数生成行为与GPU实现一致，生成结果与<term>Atlas A2训练系列产品</term>/<term>Atlas A3训练系列产品</term>不同。
<!-- end id1401 -->

</div>

<a class="method_anchor" id="torch_Tensor_numel"></a>

> <font size="3">numel()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.numel](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.numel.html)

**产品支持情况**：

<!-- npu="910b" id952 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id952 -->
<!-- npu="A3" id953 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id953 -->
<!-- npu="950" id954 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id954 -->

**限制与说明**： `self`仅支持fp32

</div>

<a class="method_anchor" id="torch_Tensor_numpy"></a>

> <font size="3">numpy()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.numpy](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.numpy.html)

**产品支持情况**：

<!-- npu="910b" id955 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id955 -->
<!-- npu="A3" id956 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id956 -->
<!-- npu="950" id957 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id957 -->

**限制与说明**： `self`仅支持fp32

</div>

<a class="method_anchor" id="torch_Tensor_outer"></a>

> <font size="3">outer()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.outer](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.outer.html)

**产品支持情况**：

<!-- npu="910b" id958 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id958 -->
<!-- npu="A3" id959 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id959 -->
<!-- npu="950" id960 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id960 -->

**限制与说明**： `self`仅支持fp16，fp32，fp64，uint8，int8，int16，int32，int64，bool

</div>

<a class="method_anchor" id="torch_Tensor_permute"></a>

> <font size="3">permute()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.permute](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.permute.html)

**产品支持情况**：

<!-- npu="910b" id961 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id961 -->
<!-- npu="A3" id962 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id962 -->
<!-- npu="950" id963 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id963 -->

**限制与说明**： `self`仅支持bf16，fp16，fp32，fp64，uint8，int8，int16，int32，int64，bool，complex64，complex128

</div>

<a class="method_anchor" id="torch_Tensor_pin_memory"></a>

> <font size="3">pin_memory()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.pin_memory](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.pin_memory.html#torch.Tensor.pin_memory)

**产品支持情况**：

<!-- npu="910b" id1504 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1504 -->
<!-- npu="A3" id1505 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1505 -->
<!-- npu="950" id1506 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1506 -->

</div>

<a class="method_anchor" id="torch_Tensor_pinverse"></a>

> <font size="3">pinverse()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.pinverse](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.pinverse.html#torch.Tensor.pinverse)

**产品支持情况**：

<!-- npu="910b" id1507 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1507 -->
<!-- npu="A3" id1508 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1508 -->
<!-- npu="950" id1509 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1509 -->

</div>

<a class="method_anchor" id="torch_Tensor_polygamma"></a>

> <font size="3">polygamma()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.polygamma](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.polygamma.html#torch.Tensor.polygamma)

**产品支持情况**：

<!-- npu="910b" id1510 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1510 -->
<!-- npu="A3" id1511 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1511 -->
<!-- npu="950" id1512 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1512 -->

</div>

<a class="method_anchor" id="torch_Tensor_polygamma_"></a>

> <font size="3">polygamma_()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.polygamma_](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.polygamma_.html#torch.Tensor.polygamma_)

**产品支持情况**：

<!-- npu="910b" id1513 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1513 -->
<!-- npu="A3" id1514 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1514 -->
<!-- npu="950" id1515 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1515 -->

</div>

<a class="method_anchor" id="torch_Tensor_positive"></a>

> <font size="3">positive()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.positive](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.positive.html)

**产品支持情况**：

<!-- npu="910b" id964 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id964 -->
<!-- npu="A3" id965 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id965 -->
<!-- npu="950" id966 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id966 -->

**限制与说明**： `self`仅支持fp16，fp32，uint8，int8，int16，int32，int64，complex64，complex128

</div>

<a class="method_anchor" id="torch_Tensor_pow"></a>

> <font size="3">pow()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.pow](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.pow.html)

**产品支持情况**：

<!-- npu="910b" id967 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id967 -->
<!-- npu="A3" id968 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id968 -->
<!-- npu="950" id969 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id969 -->

**限制与说明**： `self`仅支持bf16，fp16，fp32，fp64，int16，int64

</div>

<a class="method_anchor" id="torch_Tensor_pow_"></a>

> <font size="3">pow_()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.pow_](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.pow_.html)

**产品支持情况**：

<!-- npu="910b" id970 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id970 -->
<!-- npu="A3" id971 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id971 -->
<!-- npu="950" id972 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id972 -->

**限制与说明**： `self`仅支持bf16，fp16，fp32，fp64，int64

</div>

<a class="method_anchor" id="torch_Tensor_prod"></a>

> <font size="3">prod()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.prod](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.prod.html)

**产品支持情况**：

<!-- npu="910b" id973 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id973 -->
<!-- npu="A3" id974 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id974 -->
<!-- npu="950" id975 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id975 -->

**限制与说明**： `self`仅支持fp16，fp32，uint8，int8，int16，int32，int64，bool，complex64，complex128

</div>

<a class="method_anchor" id="torch_Tensor_put_"></a>

> <font size="3">put_()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.put_](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.put_.html)

**产品支持情况**：

<!-- npu="910b" id976 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id976 -->
<!-- npu="A3" id977 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id977 -->
<!-- npu="950" id978 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id978 -->

**限制与说明**： `self`仅支持fp16，fp32，uint8，int8，int16，int32，int64，complex64，complex128

</div>

<a class="method_anchor" id="torch_Tensor_qscheme"></a>

> <font size="3">qscheme()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.qscheme](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.qscheme.html)

**产品支持情况**：

<!-- npu="910b" id979 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id979 -->
<!-- npu="A3" id980 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id980 -->
<!-- npu="950" id981 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id981 -->

</div>

<a class="method_anchor" id="torch_Tensor_quantile"></a>

> <font size="3">quantile()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.quantile](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.quantile.html)

**产品支持情况**：

<!-- npu="910b" id982 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id982 -->
<!-- npu="A3" id983 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id983 -->
<!-- npu="950" id984 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id984 -->

</div>

<a class="method_anchor" id="torch_Tensor_rad2deg"></a>

> <font size="3">rad2deg()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.rad2deg](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.rad2deg.html)

**产品支持情况**：

<!-- npu="910b" id985 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id985 -->
<!-- npu="A3" id986 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id986 -->
<!-- npu="950" id987 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id987 -->

**限制与说明**： `self`仅支持fp16，fp32，uint8，int8，int16，int32，int64，bool

</div>

<a class="method_anchor" id="torch_Tensor_random_"></a>

> <font size="3">random_()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.random_](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.random_.html)

**产品支持情况**：

<!-- npu="910b" id988 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id988 -->
<!-- npu="A3" id989 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id989 -->
<!-- npu="950" id990 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id990 -->

**限制与说明**：

- `self`仅支持bf16，fp16，fp32，uint8，int8，int16，int32，int64，bool

<!-- npu="950" id1402 -->
- 在<term>Ascend 950DT系列产品</term>上，随机数生成行为与GPU实现一致，生成结果与<term>Atlas A2训练系列产品</term>/<term>Atlas A3训练系列产品</term>不同。
<!-- end id1402 -->

</div>

<a class="method_anchor" id="torch_Tensor_ravel"></a>

> <font size="3">ravel()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.ravel](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.ravel.html)

**产品支持情况**：

<!-- npu="910b" id991 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id991 -->
<!-- npu="A3" id992 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id992 -->
<!-- npu="950" id993 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id993 -->

**限制与说明**： `self`仅支持bf16，fp16，fp32，fp64，uint8，int8，int16，int32，int64，bool，complex64，complex128

</div>

<a class="method_anchor" id="torch_Tensor_reciprocal"></a>

> <font size="3">reciprocal()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.reciprocal](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.reciprocal.html)

**产品支持情况**：

<!-- npu="910b" id994 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id994 -->
<!-- npu="A3" id995 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id995 -->
<!-- npu="950" id996 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id996 -->

**限制与说明**： `self`仅支持bf16，fp16，fp32，uint8，int8，int16，int32，int64，bool，complex64，complex128

</div>

<a class="method_anchor" id="torch_Tensor_reciprocal_"></a>

> <font size="3">reciprocal_()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.reciprocal_](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.reciprocal_.html)

**产品支持情况**：

<!-- npu="910b" id997 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id997 -->
<!-- npu="A3" id998 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id998 -->
<!-- npu="950" id999 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id999 -->

**限制与说明**： `self`仅支持fp16，fp32，complex64，complex128

</div>

<!-- npu="910b,A3" id1423 -->
<a class="method_anchor" id="torch_Tensor_record_stream"></a>

> <font size="3">record_stream()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.record_stream](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.record_stream.html)

**产品支持情况**：
<!-- end id1423 -->

<!-- npu="910b" id1000 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1000 -->
<!-- npu="A3" id1001 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1001 -->

<!-- npu="910b,A3" id1424 -->
**限制与说明**： `self`仅支持fp32

</div>
<!-- end id1424 -->

<a class="method_anchor" id="torch_Tensor_register_hook"></a>

> <font size="3">register_hook()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.register_hook](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.register_hook.html)

**产品支持情况**：

<!-- npu="910b" id1003 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1003 -->
<!-- npu="A3" id1004 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1004 -->
<!-- npu="950" id1005 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1005 -->

**限制与说明**： `self`仅支持fp32

</div>

<a class="method_anchor" id="torch_Tensor_register_post_accumulate_grad_hook"></a>

> <font size="3">register_post_accumulate_grad_hook()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.register_post_accumulate_grad_hook](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.register_post_accumulate_grad_hook.html)

**产品支持情况**：

<!-- npu="910b" id1006 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1006 -->
<!-- npu="A3" id1007 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1007 -->
<!-- npu="950" id1008 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1008 -->

</div>

<a class="method_anchor" id="torch_Tensor_remainder"></a>

> <font size="3">remainder()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.remainder](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.remainder.html)

**产品支持情况**：

<!-- npu="910b" id1009 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1009 -->
<!-- npu="A3" id1010 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1010 -->
<!-- npu="950" id1011 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1011 -->

**限制与说明**： `self`仅支持fp16，fp32，int32，int64

</div>

<a class="method_anchor" id="torch_Tensor_remainder_"></a>

> <font size="3">remainder_()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.remainder_](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.remainder_.html)

**产品支持情况**：

<!-- npu="910b" id1012 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1012 -->
<!-- npu="A3" id1013 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1013 -->
<!-- npu="950" id1014 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1014 -->

**限制与说明**： `self`仅支持fp16，fp32，int32，int64

</div>

<a class="method_anchor" id="torch_Tensor_renorm"></a>

> <font size="3">renorm()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.renorm](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.renorm.html#torch.Tensor.renorm)

**产品支持情况**：

<!-- npu="910b" id1516 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1516 -->
<!-- npu="A3" id1517 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1517 -->
<!-- npu="950" id1518 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1518 -->

</div>

<a class="method_anchor" id="torch_Tensor_repeat"></a>

> <font size="3">repeat()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.repeat](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.repeat.html)

**产品支持情况**：

<!-- npu="910b" id1015 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1015 -->
<!-- npu="A3" id1016 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1016 -->
<!-- npu="950" id1017 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1017 -->

**限制与说明**： `self`仅支持fp16，fp32，uint8，int8，int16，int32，int64，bool，complex64，complex128

</div>

<a class="method_anchor" id="torch_Tensor_repeat_interleave"></a>

> <font size="3">repeat_interleave()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.repeat_interleave](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.repeat_interleave.html)

**产品支持情况**：

<!-- npu="910b" id1018 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1018 -->
<!-- npu="A3" id1019 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1019 -->
<!-- npu="950" id1020 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1020 -->

**限制与说明**：

- `self`仅支持fp16，fp32，int16，int32，bool
- 输入张量在重复后得到输出，输出中元素个数需小于$2^{22}$

</div>

<a class="method_anchor" id="torch_Tensor_requires_grad"></a>

> <font size="3">requires_grad()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.requires_grad](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.requires_grad.html)

**产品支持情况**：

<!-- npu="910b" id1021 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1021 -->
<!-- npu="A3" id1022 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1022 -->
<!-- npu="950" id1023 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1023 -->

</div>

<a class="method_anchor" id="torch_Tensor_requires_grad_"></a>

> <font size="3">requires_grad_()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.requires_grad_](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.requires_grad_.html)

**产品支持情况**：

<!-- npu="910b" id1024 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1024 -->
<!-- npu="A3" id1025 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1025 -->
<!-- npu="950" id1026 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1026 -->

</div>

<a class="method_anchor" id="torch_Tensor_reshape"></a>

> <font size="3">reshape()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.reshape](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.reshape.html)

**产品支持情况**：

<!-- npu="910b" id1027 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1027 -->
<!-- npu="A3" id1028 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1028 -->
<!-- npu="950" id1029 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1029 -->

**限制与说明**： `self`仅支持bf16，fp16，fp32，fp64，uint8，int8，int16，int32，int64，bool，complex64，complex128

</div>

<a class="method_anchor" id="torch_Tensor_reshape_as"></a>

> <font size="3">reshape_as()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.reshape_as](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.reshape_as.html)

**产品支持情况**：

<!-- npu="910b" id1030 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1030 -->
<!-- npu="A3" id1031 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1031 -->
<!-- npu="950" id1032 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1032 -->

**限制与说明**： `self`仅支持bf16，fp16，fp32，fp64，uint8，int8，int16，int32，int64，bool，complex64，complex128

</div>

<a class="method_anchor" id="torch_Tensor_resize_"></a>

> <font size="3">resize_()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.resize_](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.resize_.html)

**产品支持情况**：

<!-- npu="910b" id1033 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1033 -->
<!-- npu="A3" id1034 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1034 -->
<!-- npu="950" id1035 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1035 -->

**限制与说明**：

- `self`仅支持bf16，fp16，fp32，uint8，int8，int16，int32，int64，bool，complex64，complex128
- `memory_format`仅支持torch.contiguous_format和torch.preserve_format

</div>

<a class="method_anchor" id="torch_Tensor_resize_as_"></a>

> <font size="3">resize_as_()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.resize_as_](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.resize_as_.html)

**产品支持情况**：

<!-- npu="910b" id1036 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1036 -->
<!-- npu="A3" id1037 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1037 -->
<!-- npu="950" id1038 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1038 -->

**限制与说明**：

- `self`仅支持fp16，fp32，uint8，int8，int16，int32，int64，bool，complex64，complex128
- `memory_format`仅支持torch.contiguous_format和torch.preserve_format

</div>

<a class="method_anchor" id="torch_Tensor_retain_grad"></a>

> <font size="3">retain_grad()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.retain_grad](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.retain_grad.html)

**产品支持情况**：

<!-- npu="910b" id1039 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1039 -->
<!-- npu="A3" id1040 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1040 -->
<!-- npu="950" id1041 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1041 -->

**限制与说明**： `self`仅支持fp32

</div>

<a class="method_anchor" id="torch_Tensor_retains_grad"></a>

> <font size="3">retains_grad()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.retains_grad](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.retains_grad.html)

**产品支持情况**：

<!-- npu="910b" id1042 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1042 -->
<!-- npu="A3" id1043 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1043 -->
<!-- npu="950" id1044 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1044 -->

**限制与说明**： `self`仅支持fp32

</div>

<a class="method_anchor" id="torch_Tensor_roll"></a>

> <font size="3">roll()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.roll](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.roll.html)

**产品支持情况**：

<!-- npu="910b" id1045 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1045 -->
<!-- npu="A3" id1046 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1046 -->
<!-- npu="950" id1047 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1047 -->

**限制与说明**： `self`仅支持fp16，fp32，int32，int64，bool

</div>

<a class="method_anchor" id="torch_Tensor_rot90"></a>

> <font size="3">rot90()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.rot90](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.rot90.html)

**产品支持情况**：

<!-- npu="910b" id1048 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1048 -->
<!-- npu="A3" id1049 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1049 -->
<!-- npu="950" id1050 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1050 -->

**限制与说明**： `self`仅支持fp16，fp32，uint8，int8，int16，int32，int64，bool，complex64，complex128

</div>

<a class="method_anchor" id="torch_Tensor_round"></a>

> <font size="3">round()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.round](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.round.html)

**产品支持情况**：

<!-- npu="910b" id1051 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1051 -->
<!-- npu="A3" id1052 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1052 -->
<!-- npu="950" id1053 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1053 -->

**限制与说明**： `self`仅支持fp16，fp32

</div>

<a class="method_anchor" id="torch_Tensor_round_"></a>

> <font size="3">round_()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.round_](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.round_.html)

**产品支持情况**：

<!-- npu="910b" id1054 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1054 -->
<!-- npu="A3" id1055 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1055 -->
<!-- npu="950" id1056 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1056 -->

**限制与说明**： `self`仅支持fp16，fp32

</div>

<a class="method_anchor" id="torch_Tensor_rsqrt"></a>

> <font size="3">rsqrt()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.rsqrt](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.rsqrt.html)

**产品支持情况**：

<!-- npu="910b" id1057 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1057 -->
<!-- npu="A3" id1058 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1058 -->
<!-- npu="950" id1059 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1059 -->

**限制与说明**： `self`仅支持fp16，fp32，uint8，int8，int16，int32，int64，bool，complex64，complex128

</div>

<a class="method_anchor" id="torch_Tensor_rsqrt_"></a>

> <font size="3">rsqrt_()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.rsqrt_](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.rsqrt_.html)

**产品支持情况**：

<!-- npu="910b" id1060 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1060 -->
<!-- npu="A3" id1061 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1061 -->
<!-- npu="950" id1062 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1062 -->

**限制与说明**： `self`仅支持fp16，fp32，complex64，complex128

</div>

<a class="method_anchor" id="torch_Tensor_scatter"></a>

> <font size="3">scatter()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.scatter](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.scatter.html)

**产品支持情况**：

<!-- npu="910b" id1063 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1063 -->
<!-- npu="A3" id1064 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1064 -->
<!-- npu="950" id1065 -->
- <term>Ascend 950DT系列产品</term>：不支持
<!-- end id1065 -->

**限制与说明**：

- `self`仅支持fp16，fp32，int16，int32，bool

<!-- npu="950,A3,910b" id1066 -->
- 在<term>Ascend 950DT系列产品</term>上，输入包含重复索引时，计算结果与GPU实现及<term>Atlas A2训练系列产品</term>/<term>Atlas A3训练系列产品</term>可能存在精度差异。
<!-- end id1066 -->

</div>

<a class="method_anchor" id="torch_Tensor_scatter_"></a>

> <font size="3">scatter_()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.scatter_](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.scatter_.html)

**产品支持情况**：

<!-- npu="910b" id1067 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1067 -->
<!-- npu="A3" id1068 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1068 -->
<!-- npu="950" id1069 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1069 -->

**限制与说明**：

- `tensor`、`index`、`src`参数不能为空且不能为scalar
- 可能回退至CPU执行

<!-- npu="950,A3,910b" id1070 -->
- 在<term>Ascend 950DT系列产品</term>上，输入包含重复索引时，计算结果与GPU实现及<term>Atlas A2训练系列产品</term>/<term>Atlas A3训练系列产品</term>可能存在精度差异。
<!-- end id1070 -->

</div>

<a class="method_anchor" id="torch_Tensor_scatter_add_"></a>

> <font size="3">scatter_add_()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.scatter_add_](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.scatter_add_.html)

**产品支持情况**：

<!-- npu="910b" id1071 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1071 -->
<!-- npu="A3" id1072 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1072 -->
<!-- npu="950" id1073 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1073 -->

**限制与说明**：

- `self`仅支持bf16，fp16，fp32，fp64，uint8，int8，int16，int32，int64，bool

<!-- npu="950,A3,910b" id1074 -->
- 在<term>Ascend 950DT系列产品</term>上，输入包含重复索引时，计算结果与GPU实现及<term>Atlas A2训练系列产品</term>/<term>Atlas A3训练系列产品</term>可能存在精度差异。
<!-- end id1074 -->

</div>

<a class="method_anchor" id="torch_Tensor_scatter_add"></a>

> <font size="3">scatter_add()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.scatter_add](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.scatter_add.html)

**产品支持情况**：

<!-- npu="910b" id1075 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1075 -->
<!-- npu="A3" id1076 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1076 -->
<!-- npu="950" id1077 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1077 -->

**限制与说明**：

- `self`仅支持fp32

<!-- npu="950,A3,910b" id1078 -->
- 在<term>Ascend 950DT系列产品</term>上，输入包含重复索引时，计算结果与GPU实现及<term>Atlas A2训练系列产品</term>/<term>Atlas A3训练系列产品</term>可能存在精度差异。
<!-- end id1078 -->

</div>

<a class="method_anchor" id="torch_Tensor_scatter_reduce_"></a>

> <font size="3">scatter_reduce_()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.scatter_reduce_](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.scatter_reduce_.html#torch.Tensor.scatter_reduce_)

**产品支持情况**：

<!-- npu="910b" id1519 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1519 -->
<!-- npu="A3" id1520 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1520 -->
<!-- npu="950" id1521 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1521 -->

</div>

<a class="method_anchor" id="torch_Tensor_scatter_reduce"></a>

> <font size="3">scatter_reduce()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.scatter_reduce](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.scatter_reduce.html)

**产品支持情况**：

<!-- npu="910b" id1079 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1079 -->
<!-- npu="A3" id1080 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1080 -->
<!-- npu="950" id1081 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1081 -->

**限制与说明**：

<!-- npu="A3,910b" id1082 -->
- 仅在<term>Atlas A2训练系列产品</term>/<term>Atlas A3训练系列产品</term>上，且同时满足以下条件时，启用NPU加速：
  - `including_self`为True。
  - `reduce`为“sum”或“add”。
  - 输入数据类型为fp32。
<!-- end id1082 -->
<!-- npu="950,A3,910b" id1083 -->
- 除上述场景外的<term>Atlas A2训练系列产品</term>/<term>Atlas A3训练系列产品</term>其他配置，以及全部<term>Ascend 950DT系列产品</term>场景，均回退至CPU执行（Fallback）
<!-- end id1083 -->

</div>

<a class="method_anchor" id="torch_Tensor_select"></a>

> <font size="3">select()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.select](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.select.html)

**产品支持情况**：

<!-- npu="910b" id1084 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1084 -->
<!-- npu="A3" id1085 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1085 -->
<!-- npu="950" id1086 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1086 -->

**限制与说明**： `self`仅支持bf16，fp16，fp32，fp64，uint8，int8，int16，int32，int64，bool，complex64，complex128

</div>

<a class="method_anchor" id="torch_Tensor_select_scatter"></a>

> <font size="3">select_scatter()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.select_scatter](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.select_scatter.html)

**产品支持情况**：

<!-- npu="910b" id1087 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1087 -->
<!-- npu="A3" id1088 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1088 -->
<!-- npu="950" id1089 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1089 -->

**限制与说明**：

- `self`仅支持fp16，fp32，uint8，int8，int16，int32，int64，bool
- 可能回退至CPU执行

</div>

<a class="method_anchor" id="torch_Tensor_set_"></a>

> <font size="3">set_()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.set_](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.set_.html)

**产品支持情况**：

<!-- npu="910b" id1090 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1090 -->
<!-- npu="A3" id1091 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1091 -->
<!-- npu="950" id1092 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1092 -->

**限制与说明**： `self`仅支持fp16，fp32，uint8，int8，int16，int32，int64，bool，complex64，complex128

</div>

<a class="method_anchor" id="torch_Tensor_share_memory_"></a>

> <font size="3">share_memory_()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.share_memory_](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.share_memory_.html)

**产品支持情况**：

<!-- npu="910b" id1093 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1093 -->
<!-- npu="A3" id1094 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1094 -->
<!-- npu="950" id1095 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1095 -->

</div>

<a class="method_anchor" id="torch_Tensor_short"></a>

> <font size="3">short()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.short](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.short.html)

**产品支持情况**：

<!-- npu="910b" id1096 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1096 -->
<!-- npu="A3" id1097 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1097 -->
<!-- npu="950" id1098 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1098 -->

**限制与说明**： `self`仅支持bf16，fp16，fp32，uint8，int8，int16，int32，int64，bool，complex64，complex128

</div>

<a class="method_anchor" id="torch_Tensor_sigmoid"></a>

> <font size="3">sigmoid()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.Tensor.sigmoid](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.sigmoid.html#torch.Tensor.sigmoid)

**产品支持情况**：

<!-- npu="910b" id1522 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1522 -->
<!-- npu="A3" id1523 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1523 -->
<!-- npu="950" id1524 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1524 -->

</div>

<a class="method_anchor" id="torch_Tensor_sigmoid_"></a>

> <font size="3">sigmoid_()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.sigmoid_](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.sigmoid_.html)

**产品支持情况**：

<!-- npu="910b" id1099 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1099 -->
<!-- npu="A3" id1100 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1100 -->
<!-- npu="950" id1101 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1101 -->

**限制与说明**： `self`仅支持bf16，fp16，fp32，fp64，complex64，complex128

</div>

<a class="method_anchor" id="torch_Tensor_sign"></a>

> <font size="3">sign()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.sign](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.sign.html)

**产品支持情况**：

<!-- npu="910b" id1102 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1102 -->
<!-- npu="A3" id1103 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1103 -->
<!-- npu="950" id1104 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1104 -->

**限制与说明**： `self`仅支持bf16，fp16，fp32，int32，int64，bool

</div>

<a class="method_anchor" id="torch_Tensor_sign_"></a>

> <font size="3">sign_()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.sign_](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.sign_.html)

**产品支持情况**：

<!-- npu="910b" id1105 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1105 -->
<!-- npu="A3" id1106 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1106 -->
<!-- npu="950" id1107 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1107 -->

**限制与说明**： `self`仅支持fp16，fp32，int32，int64，bool

</div>

<a class="method_anchor" id="torch_Tensor_sgn"></a>

> <font size="3">sgn()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.sgn](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.sgn.html)

**产品支持情况**：

<!-- npu="910b" id1108 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1108 -->
<!-- npu="A3" id1109 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1109 -->
<!-- npu="950" id1110 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1110 -->

**限制与说明**： `self`仅支持fp16，fp32，int32，int64，bool，complex64，complex128

</div>

<a class="method_anchor" id="torch_Tensor_sgn_"></a>

> <font size="3">sgn_()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.sgn_](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.sgn_.html)

**产品支持情况**：

<!-- npu="910b" id1111 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1111 -->
<!-- npu="A3" id1112 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1112 -->
<!-- npu="950" id1113 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1113 -->

**限制与说明**： `self`仅支持fp16，fp32，fp64，int32，int64，bool

</div>

<a class="method_anchor" id="torch_Tensor_signbit"></a>

> <font size="3">signbit()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.Tensor.signbit](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.signbit.html#torch.Tensor.signbit)

**产品支持情况**：

<!-- npu="910b" id1615 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1615 -->
<!-- npu="A3" id1616 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1616 -->
<!-- npu="950" id1617 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1617 -->

</div>

<a class="method_anchor" id="torch_Tensor_sin"></a>

> <font size="3">sin()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.sin](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.sin.html)

**产品支持情况**：

<!-- npu="910b" id1114 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1114 -->
<!-- npu="A3" id1115 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1115 -->
<!-- npu="950" id1116 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1116 -->

**限制与说明**： `self`仅支持bf16，fp16，fp32，uint8，int8，int16，int32，int64，bool，complex64，complex128

</div>

<a class="method_anchor" id="torch_Tensor_sin_"></a>

> <font size="3">sin_()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.sin_](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.sin_.html)

**产品支持情况**：

<!-- npu="910b" id1117 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1117 -->
<!-- npu="A3" id1118 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1118 -->
<!-- npu="950" id1119 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1119 -->

**限制与说明**： `self`仅支持bf16，fp16，fp32，complex64，complex128

</div>

<a class="method_anchor" id="torch_Tensor_sinc"></a>

> <font size="3">sinc()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.sinc](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.sinc.html#torch.Tensor.sinc)

**产品支持情况**：

<!-- npu="910b" id1432 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1432 -->
<!-- npu="A3" id1433 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1433 -->
<!-- npu="950" id1434 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1434 -->

</div>

<a class="method_anchor" id="torch_Tensor_sinc_"></a>

> <font size="3">sinc_()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.Tensor.sinc\_](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.sinc_.html#torch.Tensor.sinc_)

**产品支持情况**：

<!-- npu="910b" id1618 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1618 -->
<!-- npu="A3" id1619 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1619 -->
<!-- npu="950" id1620 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1620 -->

</div>

<a class="method_anchor" id="torch_Tensor_sinh"></a>

> <font size="3">sinh()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.sinh](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.sinh.html)

**产品支持情况**：

<!-- npu="910b" id1120 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1120 -->
<!-- npu="A3" id1121 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1121 -->
<!-- npu="950" id1122 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1122 -->

**限制与说明**： `self`仅支持fp16，fp32，fp64

</div>

<a class="method_anchor" id="torch_Tensor_sinh_"></a>

> <font size="3">sinh_()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.sinh_](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.sinh_.html)

**产品支持情况**：

<!-- npu="910b" id1123 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1123 -->
<!-- npu="A3" id1124 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1124 -->
<!-- npu="950" id1125 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1125 -->

**限制与说明**： `self`仅支持fp16，fp32，fp64

</div>

<a class="method_anchor" id="torch_Tensor_asinh"></a>

> <font size="3">asinh()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.asinh](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.asinh.html)

**产品支持情况**：

<!-- npu="910b" id1126 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1126 -->
<!-- npu="A3" id1127 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1127 -->
<!-- npu="950" id1128 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1128 -->

**限制与说明**： `self`仅支持fp16，fp32，uint8，int8，int16，int32，int64，bool，complex64，complex128

</div>

<a class="method_anchor" id="torch_Tensor_asinh_"></a>

> <font size="3">asinh_()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.asinh_](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.asinh_.html)

**产品支持情况**：

<!-- npu="910b" id1129 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1129 -->
<!-- npu="A3" id1130 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1130 -->
<!-- npu="950" id1131 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1131 -->

**限制与说明**： `self`仅支持fp16，fp32，complex64，complex128

</div>

<a class="method_anchor" id="torch_Tensor_arcsinh"></a>

> <font size="3">arcsinh()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.arcsinh](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.arcsinh.html)

**产品支持情况**：

<!-- npu="910b" id1132 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1132 -->
<!-- npu="A3" id1133 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1133 -->
<!-- npu="950" id1134 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1134 -->

**限制与说明**： `self`仅支持fp16，fp32，uint8，int8，int16，int32，int64，bool，complex64，complex128

</div>

<a class="method_anchor" id="torch_Tensor_arcsinh_"></a>

> <font size="3">arcsinh_()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.arcsinh_](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.arcsinh_.html)

**产品支持情况**：

<!-- npu="910b" id1135 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1135 -->
<!-- npu="A3" id1136 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1136 -->
<!-- npu="950" id1137 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1137 -->

**限制与说明**： `self`仅支持fp16，fp32，complex64，complex128

</div>

<a class="method_anchor" id="torch_Tensor_shape"></a>

> <font size="3">shape()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.shape](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.shape.html)

**产品支持情况**：

<!-- npu="910b" id1138 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1138 -->
<!-- npu="A3" id1139 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1139 -->
<!-- npu="950" id1140 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1140 -->

</div>

<a class="method_anchor" id="torch_Tensor_size"></a>

> <font size="3">size()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.size](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.size.html)

**产品支持情况**：

<!-- npu="910b" id1141 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1141 -->
<!-- npu="A3" id1142 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1142 -->
<!-- npu="950" id1143 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1143 -->

**限制与说明**： `self`仅支持fp32

</div>

<a class="method_anchor" id="torch_Tensor_slogdet"></a>

> <font size="3">slogdet()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.slogdet](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.slogdet.html)

**产品支持情况**：

<!-- npu="910b" id1144 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1144 -->
<!-- npu="A3" id1145 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1145 -->
<!-- npu="950" id1146 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1146 -->

**限制与说明**： `self`仅支持fp32，complex64，complex128

</div>

<a class="method_anchor" id="torch_Tensor_slice_scatter"></a>

> <font size="3">slice_scatter()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.slice_scatter](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.slice_scatter.html)

**产品支持情况**：

<!-- npu="910b" id1147 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1147 -->
<!-- npu="A3" id1148 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1148 -->
<!-- npu="950" id1149 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1149 -->

**限制与说明**： `self`仅支持fp16，fp32，uint8，int8，int16，int32，int64，bool

</div>

<a class="method_anchor" id="torch_Tensor_softmax"></a>

> <font size="3">softmax()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.softmax](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.softmax.html)

**产品支持情况**：

<!-- npu="910b" id1150 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1150 -->
<!-- npu="A3" id1151 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1151 -->
<!-- npu="950" id1152 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1152 -->

**限制与说明**： `self`仅支持fp16，fp32，fp64

</div>

<a class="method_anchor" id="torch_Tensor_sort"></a>

> <font size="3">sort()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.sort](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.sort.html)

**产品支持情况**：

<!-- npu="910b" id1153 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1153 -->
<!-- npu="A3" id1154 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1154 -->
<!-- npu="950" id1155 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1155 -->

**限制与说明**：

- `self`仅支持fp16，fp32，uint8，int8，int16，int32，int64

<!-- npu="950" id1156 -->
- 针对<term>Ascend 950DT系列产品</term>，由于底层实现限制，`"stable"`仅支持True，若设置为False，执行时会被自动修改为True
<!-- end id1156 -->

</div>

<a class="method_anchor" id="torch_Tensor_split"></a>

> <font size="3">split()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.split](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.split.html)

**产品支持情况**：

<!-- npu="910b" id1157 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1157 -->
<!-- npu="A3" id1158 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1158 -->
<!-- npu="950" id1159 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1159 -->

**限制与说明**： `self`仅支持bf16，fp16，fp32，fp64，uint8，int8，int16，int32，int64，bool，complex64，complex128

</div>

<a class="method_anchor" id="torch_Tensor_sparse_dim"></a>

> <font size="3">sparse_dim()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.sparse_dim](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.sparse_dim.html)

**产品支持情况**：

<!-- npu="910b" id1163 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1163 -->
<!-- npu="A3" id1164 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1164 -->
<!-- npu="950" id1165 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1165 -->

</div>

<a class="method_anchor" id="torch_Tensor_sqrt"></a>

> <font size="3">sqrt()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.sqrt](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.sqrt.html)

**产品支持情况**：

<!-- npu="910b" id1166 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1166 -->
<!-- npu="A3" id1167 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1167 -->
<!-- npu="950" id1168 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1168 -->

**限制与说明**： `self`仅支持fp16，fp32，fp64，uint8，int8，int16，int32，int64，bool

</div>

<a class="method_anchor" id="torch_Tensor_sqrt_"></a>

> <font size="3">sqrt_()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.sqrt_](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.sqrt_.html)

**产品支持情况**：

<!-- npu="910b" id1169 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1169 -->
<!-- npu="A3" id1170 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1170 -->
<!-- npu="950" id1171 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1171 -->

**限制与说明**： `self`仅支持bf16，fp16，fp32，fp64，complex64，complex128

</div>

<a class="method_anchor" id="torch_Tensor_square"></a>

> <font size="3">square()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.square](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.square.html)

**产品支持情况**：

<!-- npu="910b" id1172 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1172 -->
<!-- npu="A3" id1173 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1173 -->
<!-- npu="950" id1174 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1174 -->

**限制与说明**： `self`仅支持bf16，fp16，fp32，fp64，uint8，int8，int16，int32，int64，bool，complex64，complex128

</div>

<a class="method_anchor" id="torch_Tensor_square_"></a>

> <font size="3">square_()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.square_](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.square_.html)

**产品支持情况**：

<!-- npu="910b" id1175 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1175 -->
<!-- npu="A3" id1176 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1176 -->
<!-- npu="950" id1177 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1177 -->

**限制与说明**： `self`仅支持fp16，fp32，uint8，int8，int16，int32，int64，complex64，complex128

</div>

<a class="method_anchor" id="torch_Tensor_squeeze"></a>

> <font size="3">squeeze()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.squeeze](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.squeeze.html)

**产品支持情况**：

<!-- npu="910b" id1178 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1178 -->
<!-- npu="A3" id1179 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1179 -->
<!-- npu="950" id1180 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1180 -->

**限制与说明**： `self`仅支持bf16，fp16，fp32，fp64，uint8，int8，int16，int32，int64，bool，complex64，complex128

</div>

<a class="method_anchor" id="torch_Tensor_squeeze_"></a>

> <font size="3">squeeze_()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.squeeze_](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.squeeze_.html)

**产品支持情况**：

<!-- npu="910b" id1181 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1181 -->
<!-- npu="A3" id1182 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1182 -->
<!-- npu="950" id1183 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1183 -->

**限制与说明**： `self`仅支持fp32

</div>

<a class="method_anchor" id="torch_Tensor_std"></a>

> <font size="3">std()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.std](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.std.html)

**产品支持情况**：

<!-- npu="910b" id1184 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1184 -->
<!-- npu="A3" id1185 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1185 -->
<!-- npu="950" id1186 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1186 -->

**限制与说明**：

- `self`仅支持bf16，fp16，fp32
- `input`不支持标量`tensor`
- `correction`参数值不能超过int32的最大值

</div>

<a class="method_anchor" id="torch_Tensor_stft"></a>

> <font size="3">stft()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.Tensor.stft](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.stft.html#torch.Tensor.stft)

**产品支持情况**：

<!-- npu="910b" id1621 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1621 -->
<!-- npu="A3" id1622 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1622 -->
<!-- npu="950" id1623 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1623 -->

</div>

<a class="method_anchor" id="torch_Tensor_storage"></a>

> <font size="3">storage()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.storage](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.storage.html)

**产品支持情况**：

<!-- npu="910b" id1187 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1187 -->
<!-- npu="A3" id1188 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1188 -->
<!-- npu="950" id1189 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1189 -->

**限制与说明**： `self`仅支持fp32

</div>

<a class="method_anchor" id="torch_Tensor_trace"></a>

> <font size="3">trace()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.Tensor.trace](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.trace.html#torch.Tensor.trace)

**产品支持情况**：

<!-- npu="910b" id1624 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1624 -->
<!-- npu="A3" id1625 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1625 -->
<!-- npu="950" id1626 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1626 -->

</div>

<a class="method_anchor" id="torch_Tensor_untyped_storage"></a>

> <font size="3">untyped_storage()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.untyped_storage](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.untyped_storage.html)

**产品支持情况**：

<!-- npu="910b" id1190 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1190 -->
<!-- npu="A3" id1191 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1191 -->
<!-- npu="950" id1192 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1192 -->

**限制与说明**： `self`仅支持fp32

</div>

<a class="method_anchor" id="torch_Tensor_storage_offset"></a>

> <font size="3">storage_offset()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.storage_offset](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.storage_offset.html)

**产品支持情况**：

<!-- npu="910b" id1193 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1193 -->
<!-- npu="A3" id1194 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1194 -->
<!-- npu="950" id1195 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1195 -->

**限制与说明**： `self`仅支持fp32

</div>

<a class="method_anchor" id="torch_Tensor_storage_type"></a>

> <font size="3">storage_type()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.storage_type](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.storage_type.html)

**产品支持情况**：

<!-- npu="910b" id1196 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1196 -->
<!-- npu="A3" id1197 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1197 -->
<!-- npu="950" id1198 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1198 -->

**限制与说明**： `self`仅支持fp32

</div>

<a class="method_anchor" id="torch_Tensor_stride"></a>

> <font size="3">stride()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.stride](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.stride.html)

**产品支持情况**：

<!-- npu="910b" id1199 -->
- <term>Atlas A2训练系列产品</term>：不支持
<!-- end id1199 -->
<!-- npu="A3" id1200 -->
- <term>Atlas A3训练系列产品</term>：不支持
<!-- end id1200 -->
<!-- npu="950" id1201 -->
- <term>Ascend 950DT系列产品</term>：不支持
<!-- end id1201 -->

**限制与说明**：在<term>Atlas A2训练系列产品</term>和<term>Atlas A3训练系列产品</term>上，该接口可读取张量实际的存储步长。部分算子处理非连续输入时，输出步长可能与原生PyTorch不同。

</div>

<a class="method_anchor" id="torch_Tensor_sub"></a>

> <font size="3">sub()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.sub](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.sub.html)

**产品支持情况**：

<!-- npu="910b" id1202 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1202 -->
<!-- npu="A3" id1203 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1203 -->
<!-- npu="950" id1204 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1204 -->

**限制与说明**： `self`仅支持bf16，fp16，fp32，fp64，uint8，int8，int16，int32，int64

</div>

<a class="method_anchor" id="torch_Tensor_sub_"></a>

> <font size="3">sub_()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.sub_](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.sub_.html)

**产品支持情况**：

<!-- npu="910b" id1205 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1205 -->
<!-- npu="A3" id1206 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1206 -->
<!-- npu="950" id1207 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1207 -->

**限制与说明**： `self`仅支持bf16，fp16，fp32，fp64，uint8，int8，int16，int32，int64，complex64，complex128

</div>

<a class="method_anchor" id="torch_Tensor_subtract_"></a>

> <font size="3">subtract_()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.subtract_](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.subtract_.html)

**产品支持情况**：

<!-- npu="910b" id1208 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1208 -->
<!-- npu="A3" id1209 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1209 -->
<!-- npu="950" id1210 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1210 -->

**限制与说明**： `self`仅支持fp16，fp32，uint8，int8，int16，int32，int64

</div>

<a class="method_anchor" id="torch_Tensor_sum"></a>

> <font size="3">sum()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.sum](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.sum.html)

**产品支持情况**：

<!-- npu="910b" id1211 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1211 -->
<!-- npu="A3" id1212 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1212 -->
<!-- npu="950" id1213 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1213 -->

**限制与说明**： `self`仅支持bf16，fp16，fp32，int32

</div>

<a class="method_anchor" id="torch_Tensor_sum_to_size"></a>

> <font size="3">sum_to_size()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.sum_to_size](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.sum_to_size.html)

**产品支持情况**：

<!-- npu="910b" id1214 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1214 -->
<!-- npu="A3" id1215 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1215 -->
<!-- npu="950" id1216 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1216 -->

**限制与说明**： `self`仅支持fp16，fp32，uint8，int8，int16，int32，int64，bool，complex64，complex128

</div>

<a class="method_anchor" id="torch_Tensor_swapaxes"></a>

> <font size="3">swapaxes()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.swapaxes](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.swapaxes.html)

**产品支持情况**：

<!-- npu="910b" id1217 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1217 -->
<!-- npu="A3" id1218 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1218 -->
<!-- npu="950" id1219 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1219 -->

**限制与说明**： `self`仅支持bf16，fp16，fp32，fp64，uint8，int8，int16，int32，int64，bool，complex64，complex128

</div>

<a class="method_anchor" id="torch_Tensor_swapdims"></a>

> <font size="3">swapdims()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.swapdims](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.swapdims.html)

**产品支持情况**：

<!-- npu="910b" id1220 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1220 -->
<!-- npu="A3" id1221 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1221 -->
<!-- npu="950" id1222 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1222 -->

**限制与说明**： `self`仅支持fp16，fp32，uint8，int8，int16，int32，int64，bool，complex64，complex128

</div>

<!-- npu="910b,A3" id1425 -->
<a class="method_anchor" id="torch_Tensor_t"></a>

> <font size="3">t()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.t](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.t.html)

**产品支持情况**：
<!-- end id1425 -->

<!-- npu="910b" id1223 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1223 -->
<!-- npu="A3" id1224 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1224 -->

<!-- npu="910b,A3" id1426 -->
**限制与说明**： `self`仅支持bf16，fp16，fp32，fp64，uint8，int8，int16，int32，int64，complex64，complex128

</div>
<!-- end id1426 -->

<a class="method_anchor" id="torch_Tensor_t_"></a>

> <font size="3">t_()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.t_](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.t_.html)

**产品支持情况**：

<!-- npu="910b" id1226 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1226 -->
<!-- npu="A3" id1227 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1227 -->
<!-- npu="950" id1228 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1228 -->

**限制与说明**： `self`仅支持bf16，fp16，fp32，fp64，uint8，int8，int16，int32，int64，bool，complex64

</div>

<a class="method_anchor" id="torch_Tensor_tensor_split"></a>

> <font size="3">tensor_split()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.tensor_split](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.tensor_split.html)

**产品支持情况**：

<!-- npu="910b" id1229 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1229 -->
<!-- npu="A3" id1230 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1230 -->
<!-- npu="950" id1231 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1231 -->

**限制与说明**： 仅CPU支持

</div>

<a class="method_anchor" id="torch_Tensor_tile"></a>

> <font size="3">tile()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.tile](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.tile.html)

**产品支持情况**：

<!-- npu="910b" id1232 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1232 -->
<!-- npu="A3" id1233 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1233 -->
<!-- npu="950" id1234 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1234 -->

**限制与说明**：

- `self`仅支持bf16，fp16，fp32，fp64，uint8，int8，int16，int32，int64，bool，complex64，complex128
- 若入参`dims`的长度小于`Tensor.shape`的长度，则会在`dims`前自动补全1，使其长度与`Tensor.shape`对齐。补全后的`dims`，需要满足如下限制：
  - 当需要重复对齐后的第一个维度时，最多允许同时对4个维度进行重复操作（即`dims`中大于1的元素个数 ≤ 4），例如：不支持`Tensor.tile([2, 3, 4, 5, 6])`，支持`Tensor.tile([2, 3, 1, 5, 6])`
  - 当无需重复对齐后的第一个维度时，最多允许同时对3个维度进行重复操作（即`dims`中大于1的元素个数 ≤ 3），例如：不支持`Tensor.tile([1, 3, 4, 5, 6])`，支持`Tensor.tile([1, 3, 1, 5, 6])`
  - 若执行反向计算，`Tensor`的维度数与`dims`中大于1的元素个数之和不得超过8

</div>

<a class="method_anchor" id="torch_Tensor_to"></a>

> <font size="3">to()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.to](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.to.html)

**产品支持情况**：

<!-- npu="910b" id1235 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1235 -->
<!-- npu="A3" id1236 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1236 -->
<!-- npu="950" id1237 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1237 -->

**限制与说明**：

- `self`仅支持bf16，fp16，fp32，uint8，int8，int16，int32，int64，bool，complex64，complex128
- 当前NPU设备仅支持设置`memory_format`为torch.contiguous_format或torch.preserve_format

<!-- npu="950" id1408 -->
- 在<term>Ascend 950DT系列产品</term>上，不支持转换为`double`数据类型
<!-- end id1408 -->

</div>

<a class="method_anchor" id="torch_Tensor_to_mkldnn"></a>

> <font size="3">to_mkldnn()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.to_mkldnn](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.to_mkldnn.html)

**产品支持情况**：

<!-- npu="910b" id1239 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1239 -->
<!-- npu="A3" id1240 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1240 -->
<!-- npu="950" id1241 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1241 -->

</div>

<a class="method_anchor" id="torch_Tensor_take"></a>

> <font size="3">take()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.take](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.take.html)

**产品支持情况**：

<!-- npu="910b" id1242 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1242 -->
<!-- npu="A3" id1243 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1243 -->
<!-- npu="950" id1244 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1244 -->

**限制与说明**： `self`仅支持fp16，fp32，int16，int32，bool

</div>

<a class="method_anchor" id="torch_Tensor_take_along_dim"></a>

> <font size="3">take_along_dim()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.take_along_dim](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.take_along_dim.html)

**产品支持情况**：

<!-- npu="910b" id1245 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1245 -->
<!-- npu="A3" id1246 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1246 -->
<!-- npu="950" id1247 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1247 -->

**限制与说明**： `self`仅支持fp16，fp32，int16，int32，int64，bool

</div>

<a class="method_anchor" id="torch_Tensor_tan"></a>

> <font size="3">tan()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.tan](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.tan.html)

**产品支持情况**：

<!-- npu="910b" id1248 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1248 -->
<!-- npu="A3" id1249 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1249 -->
<!-- npu="950" id1250 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1250 -->

**限制与说明**：

- `self`仅支持bf16、fp16、fp32、fp64、uint8、int8、int16、int32、int64、bool、complex64、complex128。
- 在<term>Atlas A3训练系列产品</term>上，`self`的数据类型为fp32、bf16、fp16、int32或int64时，输入值在`[-65504, 65504]`内可满足精度要求。超出该范围时无法保证计算精度，建议在CPU上计算。

</div>

<a class="method_anchor" id="torch_Tensor_tan_"></a>

> <font size="3">tan_()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.tan_](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.tan_.html)

**产品支持情况**：

<!-- npu="910b" id1251 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1251 -->
<!-- npu="A3" id1252 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1252 -->
<!-- npu="950" id1253 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1253 -->

**限制与说明**： `self`仅支持fp16，fp32，complex64，complex128

</div>

<a class="method_anchor" id="torch_Tensor_tanh"></a>

> <font size="3">tanh()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.tanh](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.tanh.html)

**产品支持情况**：

<!-- npu="910b" id1254 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1254 -->
<!-- npu="A3" id1255 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1255 -->
<!-- npu="950" id1256 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1256 -->

**限制与说明**：

- `self`仅支持bf16，fp16，fp32，fp64，uint8，int8，int16，int32，int64

<!-- npu="950" id1257 -->
- <term>Ascend 950DT系列产品</term>：不支持fp64
<!-- end id1257 -->

</div>

<a class="method_anchor" id="torch_Tensor_tanh_"></a>

> <font size="3">tanh_()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.tanh_](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.tanh_.html)

**产品支持情况**：

<!-- npu="910b" id1258 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1258 -->
<!-- npu="A3" id1259 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1259 -->
<!-- npu="950" id1260 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1260 -->

**限制与说明**： `self`仅支持fp16，fp32

</div>

<a class="method_anchor" id="torch_Tensor_atanh"></a>

> <font size="3">atanh()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.atanh](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.atanh.html)

**产品支持情况**：

<!-- npu="910b" id1261 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1261 -->
<!-- npu="A3" id1262 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1262 -->
<!-- npu="950" id1263 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1263 -->

**限制与说明**： `self`仅支持fp16，fp32，uint8，int8，int16，int32，int64，bool，complex64，complex128

</div>

<a class="method_anchor" id="torch_Tensor_atanh_"></a>

> <font size="3">atanh_()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.atanh_](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.atanh_.html)

**产品支持情况**：

<!-- npu="910b" id1264 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1264 -->
<!-- npu="A3" id1265 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1265 -->
<!-- npu="950" id1266 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1266 -->

**限制与说明**： `self`仅支持fp16，fp32，complex64，complex128

</div>

<a class="method_anchor" id="torch_Tensor_arctanh"></a>

> <font size="3">arctanh()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.arctanh](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.arctanh.html)

**产品支持情况**：

<!-- npu="910b" id1267 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1267 -->
<!-- npu="A3" id1268 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1268 -->
<!-- npu="950" id1269 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1269 -->

**限制与说明**： `self`仅支持fp16，fp32，uint8，int8，int16，int32，int64，bool，complex64，complex128

</div>

<a class="method_anchor" id="torch_Tensor_arctanh_"></a>

> <font size="3">arctanh_()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.arctanh_](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.arctanh_.html)

**产品支持情况**：

<!-- npu="910b" id1270 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1270 -->
<!-- npu="A3" id1271 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1271 -->
<!-- npu="950" id1272 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1272 -->

**限制与说明**： `self`仅支持fp16，fp32，complex64，complex128

</div>

<a class="method_anchor" id="torch_Tensor_tolist"></a>

> <font size="3">tolist()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.tolist](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.tolist.html)

**产品支持情况**：

<!-- npu="910b" id1273 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1273 -->
<!-- npu="A3" id1274 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1274 -->
<!-- npu="950" id1275 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1275 -->

**限制与说明**： `self`仅支持fp32

</div>

<a class="method_anchor" id="torch_Tensor_topk"></a>

> <font size="3">topk()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.topk](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.topk.html)

**产品支持情况**：

<!-- npu="910b" id1276 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1276 -->
<!-- npu="A3" id1277 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1277 -->
<!-- npu="950" id1278 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1278 -->

**限制与说明**：

- `self`仅支持bf16，fp16，fp32，fp64，uint8，int8，int16，int32，int64
- 由于硬件差异，NPU `topk`索引结果与GPU/CPU不一致。当前NPU仅支持返回`sorted`为True的计算结果
- 不支持标量`tensor`

</div>

<a class="method_anchor" id="torch_Tensor_to_dense"></a>

> <font size="3">to_dense()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.to_dense](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.to_dense.html)

**产品支持情况**：

<!-- npu="910b" id1279 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1279 -->
<!-- npu="A3" id1280 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1280 -->
<!-- npu="950" id1281 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1281 -->

</div>

<a class="method_anchor" id="torch_Tensor_to_sparse_csr"></a>

> <font size="3">to_sparse_csr()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.to_sparse_csr](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.to_sparse_csr.html)

**产品支持情况**：

<!-- npu="910b" id1285 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1285 -->
<!-- npu="A3" id1286 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1286 -->
<!-- npu="950" id1287 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1287 -->

</div>

<a class="method_anchor" id="torch_Tensor_to_sparse_csc"></a>

> <font size="3">to_sparse_csc()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.to_sparse_csc](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.to_sparse_csc.html)

**产品支持情况**：

<!-- npu="910b" id1288 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1288 -->
<!-- npu="A3" id1289 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1289 -->
<!-- npu="950" id1290 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1290 -->

</div>

<a class="method_anchor" id="torch_Tensor_to_sparse_bsr"></a>

> <font size="3">to_sparse_bsr()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.to_sparse_bsr](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.to_sparse_bsr.html)

**产品支持情况**：

<!-- npu="910b" id1291 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1291 -->
<!-- npu="A3" id1292 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1292 -->
<!-- npu="950" id1293 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1293 -->

</div>

<a class="method_anchor" id="torch_Tensor_to_sparse_bsc"></a>

> <font size="3">to_sparse_bsc()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.to_sparse_bsc](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.to_sparse_bsc.html)

**产品支持情况**：

<!-- npu="910b" id1294 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1294 -->
<!-- npu="A3" id1295 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1295 -->
<!-- npu="950" id1296 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1296 -->

</div>

<a class="method_anchor" id="torch_Tensor_transpose"></a>

> <font size="3">transpose()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.transpose](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.transpose.html)

**产品支持情况**：

<!-- npu="910b" id1297 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1297 -->
<!-- npu="A3" id1298 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1298 -->
<!-- npu="950" id1299 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1299 -->

**限制与说明**： `self`仅支持bf16，fp16，fp32，fp64，uint8，int8，int16，int32，int64，bool，complex64，complex128

</div>

<a class="method_anchor" id="torch_Tensor_transpose_"></a>

> <font size="3">transpose_()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.transpose_](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.transpose_.html)

**产品支持情况**：

<!-- npu="910b" id1300 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1300 -->
<!-- npu="A3" id1301 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1301 -->
<!-- npu="950" id1302 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1302 -->

**限制与说明**： `self`仅支持bf16，fp16，fp32，fp64，uint8，int8，int16，int32，int64，bool，complex64，complex128

</div>

<a class="method_anchor" id="torch_Tensor_tril"></a>

> <font size="3">tril()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.tril](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.tril.html)

**产品支持情况**：

<!-- npu="910b" id1303 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1303 -->
<!-- npu="A3" id1304 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1304 -->
<!-- npu="950" id1305 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1305 -->

**限制与说明**： `self`仅支持bf16，fp16，fp32，uint8，int8，int16，int32，int64，bool

</div>

<a class="method_anchor" id="torch_Tensor_tril_"></a>

> <font size="3">tril_()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.tril_](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.tril_.html)

**产品支持情况**：

<!-- npu="910b" id1306 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1306 -->
<!-- npu="A3" id1307 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1307 -->
<!-- npu="950" id1308 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1308 -->

**限制与说明**： `self`仅支持bf16，fp16，fp32，uint8，int8，int16，int32，int64，bool

</div>

<a class="method_anchor" id="torch_Tensor_triu"></a>

> <font size="3">triu()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.triu](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.triu.html)

**产品支持情况**：

<!-- npu="910b" id1309 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1309 -->
<!-- npu="A3" id1310 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1310 -->
<!-- npu="950" id1311 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1311 -->

**限制与说明**： `self`仅支持bf16，fp16，fp32，uint8，int8，int16，int32，int64，bool

</div>

<a class="method_anchor" id="torch_Tensor_triu_"></a>

> <font size="3">triu_()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.triu_](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.triu_.html)

**产品支持情况**：

<!-- npu="910b" id1312 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1312 -->
<!-- npu="A3" id1313 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1313 -->
<!-- npu="950" id1314 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1314 -->

**限制与说明**： `self`仅支持bf16，fp16，fp32，uint8，int8，int16，int32，int64，bool

</div>

<a class="method_anchor" id="torch_Tensor_true_divide"></a>

> <font size="3">true_divide()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.true_divide](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.true_divide.html)

**产品支持情况**：

<!-- npu="910b" id1315 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1315 -->
<!-- npu="A3" id1316 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1316 -->
<!-- npu="950" id1317 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1317 -->

**限制与说明**： `self`仅支持fp16，fp32，uint8，int8，int16，int32，int64，bool

</div>

<a class="method_anchor" id="torch_Tensor_true_divide_"></a>

> <font size="3">true_divide_()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.true_divide_](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.true_divide_.html)

**产品支持情况**：

<!-- npu="910b" id1318 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1318 -->
<!-- npu="A3" id1319 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1319 -->
<!-- npu="950" id1320 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1320 -->

**限制与说明**： `self`仅支持fp16，fp32

</div>

<a class="method_anchor" id="torch_Tensor_trunc"></a>

> <font size="3">trunc()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.trunc](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.trunc.html)

**产品支持情况**：

<!-- npu="910b" id1321 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1321 -->
<!-- npu="A3" id1322 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1322 -->
<!-- npu="950" id1323 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1323 -->

**限制与说明**： `self`仅支持fp16，fp32

</div>

<a class="method_anchor" id="torch_Tensor_trunc_"></a>

> <font size="3">trunc_()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.trunc_](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.trunc_.html)

**产品支持情况**：

<!-- npu="910b" id1324 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1324 -->
<!-- npu="A3" id1325 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1325 -->
<!-- npu="950" id1326 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1326 -->

**限制与说明**： `self`仅支持fp16，fp32

</div>

<a class="method_anchor" id="torch_Tensor_type"></a>

> <font size="3">type()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.type](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.type.html)

**产品支持情况**：

<!-- npu="910b" id1327 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1327 -->
<!-- npu="A3" id1328 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1328 -->
<!-- npu="950" id1329 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1329 -->

**限制与说明**： `self`仅支持bf16，fp16，fp32，uint8，int8，int16，int32，int64，bool，complex64，complex128

</div>

<a class="method_anchor" id="torch_Tensor_type_as"></a>

> <font size="3">type_as()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.type_as](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.type_as.html)

**产品支持情况**：

<!-- npu="910b" id1330 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1330 -->
<!-- npu="A3" id1331 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1331 -->
<!-- npu="950" id1332 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1332 -->

**限制与说明**： `self`仅支持bf16，fp16，fp32，fp64，uint8，int8，int16，int32，int64，bool，complex64，complex128

</div>

<a class="method_anchor" id="torch_Tensor_unbind"></a>

> <font size="3">unbind()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.unbind](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.unbind.html)

**产品支持情况**：

<!-- npu="910b" id1333 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1333 -->
<!-- npu="A3" id1334 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1334 -->
<!-- npu="950" id1335 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1335 -->

**限制与说明**： `self`仅支持bf16，fp16，fp32，fp64，uint8，int8，int16，int32，int64，bool，complex64，complex128

</div>

<a class="method_anchor" id="torch_Tensor_unflatten"></a>

> <font size="3">unflatten()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.unflatten](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.unflatten.html)

**产品支持情况**：

<!-- npu="910b" id1336 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1336 -->
<!-- npu="A3" id1337 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1337 -->
<!-- npu="950" id1338 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1338 -->

**限制与说明**： `self`仅支持bf16，fp16，fp32，fp64，uint8，int8，int16，int32，int64，bool，complex64，complex128

</div>

<a class="method_anchor" id="torch_Tensor_unfold"></a>

> <font size="3">unfold()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.unfold](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.unfold.html)

**产品支持情况**：

<!-- npu="910b" id1339 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1339 -->
<!-- npu="A3" id1340 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1340 -->
<!-- npu="950" id1341 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1341 -->

**限制与说明**： `self`仅支持fp16，fp32，uint8，int8，int16，int32，int64，bool

</div>

<a class="method_anchor" id="torch_Tensor_uniform_"></a>

> <font size="3">uniform_()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.uniform_](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.uniform_.html)

**产品支持情况**：

<!-- npu="910b" id1342 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1342 -->
<!-- npu="A3" id1343 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1343 -->
<!-- npu="950" id1344 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1344 -->

**限制与说明**：

- `self`仅支持fp16，fp32，fp64，uint8，int8，int16，int32，int64
- 遵循PyTorch社区规范，不再支持对bool类型数据进行处理。针对存量bool类型数据可以通过如下方案进行替换：如果需要输出全True，可以采用`Tensor.bernoulli_(p=1.0)`。如果需要输出均匀分布的bool类型，则采用`Tensor.bernoulli_(p=0.5)`

<!-- npu="950" id1412 -->
- 在<term>Ascend 950DT系列产品</term>上，随机数生成行为与GPU实现一致，生成结果与<term>Atlas A2训练系列产品</term>/<term>Atlas A3训练系列产品</term>不同。
<!-- end id1412 -->

</div>

<a class="method_anchor" id="torch_Tensor_unique"></a>

> <font size="3">unique()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.unique](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.unique.html)

**产品支持情况**：

<!-- npu="910b" id1345 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1345 -->
<!-- npu="A3" id1346 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1346 -->
<!-- npu="950" id1347 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1347 -->

**限制与说明**：

- `self`仅支持bf16，fp16，fp32，fp64，uint8，int8，int16，int32，int64，bool
- 在输入包含0的情况下，输出中可能会包含正0和负0，而非只输出一个0

</div>

<a class="method_anchor" id="torch_Tensor_unique_consecutive"></a>

> <font size="3">unique_consecutive()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.unique_consecutive](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.unique_consecutive.html)

**产品支持情况**：

<!-- npu="910b" id1348 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1348 -->
<!-- npu="A3" id1349 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1349 -->
<!-- npu="950" id1350 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1350 -->

</div>

<a class="method_anchor" id="torch_Tensor_unsqueeze"></a>

> <font size="3">unsqueeze()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.unsqueeze](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.unsqueeze.html)

**产品支持情况**：

<!-- npu="910b" id1351 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1351 -->
<!-- npu="A3" id1352 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1352 -->
<!-- npu="950" id1353 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1353 -->

**限制与说明**： `self`仅支持bf16，fp16，fp32，fp64，uint8，int8，int16，int32，int64，bool，complex64，complex128

</div>

<a class="method_anchor" id="torch_Tensor_unsqueeze_"></a>

> <font size="3">unsqueeze_()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.unsqueeze_](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.unsqueeze_.html)

**产品支持情况**：

<!-- npu="910b" id1354 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1354 -->
<!-- npu="A3" id1355 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1355 -->
<!-- npu="950" id1356 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1356 -->

**限制与说明**： `self`仅支持fp32

</div>

<!-- npu="910b,A3" id1427 -->
<a class="method_anchor" id="torch_Tensor_values"></a>

> <font size="3">values()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.values](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.values.html)

**产品支持情况**：
<!-- end id1427 -->

<!-- npu="910b" id1357 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1357 -->
<!-- npu="A3" id1358 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1358 -->

<!-- npu="910b,A3" id1428 -->
**限制与说明**： 依赖稀疏`tensor`

</div>
<!-- end id1428 -->

<a class="method_anchor" id="torch_Tensor_var"></a>

> <font size="3">var()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.var](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.var.html)

**产品支持情况**：

<!-- npu="910b" id1360 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1360 -->
<!-- npu="A3" id1361 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1361 -->
<!-- npu="950" id1362 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1362 -->

**限制与说明**：

- `self`仅支持bf16，fp16，fp32
- `correction`参数值不能超过int32的最大值

</div>

<a class="method_anchor" id="torch_Tensor_vdot"></a>

> <font size="3">vdot()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.Tensor.vdot](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.vdot.html#torch.Tensor.vdot)

**产品支持情况**：

<!-- npu="910b" id1627 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1627 -->
<!-- npu="A3" id1628 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1628 -->
<!-- npu="950" id1629 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1629 -->

</div>

<a class="method_anchor" id="torch_Tensor_view"></a>

> <font size="3">view()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.view](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.view.html)

**产品支持情况**：

<!-- npu="910b" id1363 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1363 -->
<!-- npu="A3" id1364 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1364 -->
<!-- npu="950" id1365 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1365 -->

**限制与说明**： `self`仅支持bf16，fp16，fp32，fp64，uint8，int8，int16，int32，int64，bool，complex64，complex128

</div>

<a class="method_anchor" id="torch_Tensor_view_as"></a>

> <font size="3">view_as()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.view_as](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.view_as.html)

**产品支持情况**：

<!-- npu="910b" id1366 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1366 -->
<!-- npu="A3" id1367 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1367 -->
<!-- npu="950" id1368 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1368 -->

**限制与说明**： `self`仅支持bf16，fp16，fp32，fp64，uint8，int8，int16，int32，int64，bool，complex64，complex128

</div>

<a class="method_anchor" id="torch_Tensor_vsplit"></a>

> <font size="3">vsplit()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.vsplit](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.vsplit.html)

**产品支持情况**：

<!-- npu="910b" id1369 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1369 -->
<!-- npu="A3" id1370 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1370 -->
<!-- npu="950" id1371 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1371 -->

**限制与说明**： `self`仅支持fp16，fp32，uint8，int8，int16，int32，int64，bool，complex64，complex128

</div>

<a class="method_anchor" id="torch_Tensor_where"></a>

> <font size="3">where()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.where](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.where.html)

**产品支持情况**：

<!-- npu="910b" id1372 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1372 -->
<!-- npu="A3" id1373 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1373 -->
<!-- npu="950" id1374 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1374 -->

**限制与说明**： `self`仅支持bf16，fp16，fp32，fp64，uint8，int8，int16，int32，int64，bool，complex64，complex128

</div>

<a class="method_anchor" id="torch_Tensor_xlogy"></a>

> <font size="3">xlogy()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.xlogy](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.xlogy.html)

**产品支持情况**：

<!-- npu="910b" id1375 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1375 -->
<!-- npu="A3" id1376 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1376 -->
<!-- npu="950" id1377 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1377 -->

**限制与说明**： `self`仅支持fp16，fp32

</div>

<a class="method_anchor" id="torch_Tensor_xlogy_"></a>

> <font size="3">xlogy_()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.xlogy_](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.xlogy_.html)

**产品支持情况**：

<!-- npu="910b" id1378 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1378 -->
<!-- npu="A3" id1379 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1379 -->
<!-- npu="950" id1380 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1380 -->

**限制与说明**： `self`仅支持fp16，fp32

</div>

<a class="method_anchor" id="torch_Tensor_zero_"></a>

> <font size="3">zero_()</font>

<div style="margin-left: 2em">

**原生文档**：[Tensor.zero_](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.zero_.html)

**产品支持情况**：

<!-- npu="910b" id1381 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1381 -->
<!-- npu="A3" id1382 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1382 -->
<!-- npu="950" id1383 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1383 -->

**限制与说明**： `self`仅支持bf16，fp16，fp32，fp64，uint8，int8，int16，int32，int64，bool，complex64，complex128

</div>

</div>
