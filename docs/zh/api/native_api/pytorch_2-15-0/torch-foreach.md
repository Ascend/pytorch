# torch.foreach

> [!NOTE]
>
> - 若API标注有“限制与说明”，表示该API在昇腾NPU上的支持度和原生版本存在差异，请务必查阅具体说明，以确保适配昇腾NPU平台。
> - 本支持清单的范围以[PyTorch社区文档](https://docs.pytorch.org/docs/2.15/)为准，社区文档中未列出的接口不在本清单范围内；已在社区文档中存在但未收录于本清单的API尚未验证，请谨慎使用，我们将在验证完成后更新文档。
> - 产品支持范围说明：文档中仅提供已验证的产品信息，未经过验证产品暂不纳入。
> - 目录下罗列的模块和原生文档一致，对于模块的相关说明请查看原生文档[LINK](https://docs.pytorch.org/docs/2.15/foreach.html)。
> - 本页沿用 `torch._foreach_*` 接口的产品支持说明。链接指向对应的 `torch.foreach` 公开接口。两种写法的参数签名请参阅[上游迁移说明](https://docs.pytorch.org/docs/2.15/foreach.html#migrating-from-the-private-api)。

## Unary operations

### torch._foreach_abs

<div style="margin-left: 2em">

**原生文档**：[torch._foreach_abs](https://docs.pytorch.org/docs/2.15/generated/torch.foreach.abs.html#torch.foreach.abs)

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

<!-- npu="950" id1133 -->
**限制与说明**： 在<term>Ascend 950DT系列产品</term>上，`torch._foreach_abs`不支持`complex`数据类型。
<!-- end id1133 -->

</div>

### torch.\_foreach\_abs\_

<div style="margin-left: 2em">

**原生文档**：[torch.\_foreach\_abs\_](https://docs.pytorch.org/docs/2.15/generated/torch.foreach.abs_.html#torch.foreach.abs_)

**产品支持情况**：

<!-- npu="910b" id1367 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1367 -->
<!-- npu="A3" id1368 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1368 -->
<!-- npu="950" id1369 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1369 -->

</div>

### torch.\_foreach\_acos

<div style="margin-left: 2em">

**原生文档**：[torch.\_foreach\_acos](https://docs.pytorch.org/docs/2.15/generated/torch.foreach.acos.html#torch.foreach.acos)

**产品支持情况**：

<!-- npu="910b" id1370 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1370 -->
<!-- npu="A3" id1371 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1371 -->
<!-- npu="950" id1372 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1372 -->

</div>

### torch.\_foreach\_acos\_

<div style="margin-left: 2em">

**原生文档**：[torch.\_foreach\_acos\_](https://docs.pytorch.org/docs/2.15/generated/torch.foreach.acos_.html#torch.foreach.acos_)

**产品支持情况**：

<!-- npu="910b" id1373 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1373 -->
<!-- npu="A3" id1374 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1374 -->
<!-- npu="950" id1375 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1375 -->

</div>

### torch._foreach_asin

<div style="margin-left: 2em">

**原生文档**：[torch._foreach_asin](https://docs.pytorch.org/docs/2.15/generated/torch.foreach.asin.html#torch.foreach.asin)

**产品支持情况**：

<!-- npu="910b" id1011 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1011 -->
<!-- npu="A3" id1012 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1012 -->
<!-- npu="950" id1013 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1013 -->

**限制与说明**： `input`仅支持bf16，fp16，fp32，uint8，int8，int16，int32，int64，bool

</div>

### torch.\_foreach\_asin\_

<div style="margin-left: 2em">

**原生文档**：[torch.\_foreach\_asin\_](https://docs.pytorch.org/docs/2.15/generated/torch.foreach.asin_.html#torch.foreach.asin_)

**产品支持情况**：

<!-- npu="910b" id1376 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1376 -->
<!-- npu="A3" id1377 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1377 -->
<!-- npu="950" id1378 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1378 -->

</div>

### torch.\_foreach\_atan

<div style="margin-left: 2em">

**原生文档**：[torch.\_foreach\_atan](https://docs.pytorch.org/docs/2.15/generated/torch.foreach.atan.html#torch.foreach.atan)

**产品支持情况**：

<!-- npu="910b" id1379 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1379 -->
<!-- npu="A3" id1380 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1380 -->
<!-- npu="950" id1381 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1381 -->

</div>

### torch.\_foreach\_atan\_

<div style="margin-left: 2em">

**原生文档**：[torch.\_foreach\_atan\_](https://docs.pytorch.org/docs/2.15/generated/torch.foreach.atan_.html#torch.foreach.atan_)

**产品支持情况**：

<!-- npu="910b" id1382 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1382 -->
<!-- npu="A3" id1383 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1383 -->
<!-- npu="950" id1384 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1384 -->

</div>

### torch.\_foreach\_ceil

<div style="margin-left: 2em">

**原生文档**：[torch.\_foreach\_ceil](https://docs.pytorch.org/docs/2.15/generated/torch.foreach.ceil.html#torch.foreach.ceil)

**产品支持情况**：

<!-- npu="910b" id1385 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1385 -->
<!-- npu="A3" id1386 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1386 -->
<!-- npu="950" id1387 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1387 -->

</div>

### torch.\_foreach\_ceil\_

<div style="margin-left: 2em">

**原生文档**：[torch.\_foreach\_ceil\_](https://docs.pytorch.org/docs/2.15/generated/torch.foreach.ceil_.html#torch.foreach.ceil_)

**产品支持情况**：

<!-- npu="910b" id1388 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1388 -->
<!-- npu="A3" id1389 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1389 -->
<!-- npu="950" id1390 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1390 -->

</div>

### torch.\_foreach\_cos

<div style="margin-left: 2em">

**原生文档**：[torch.\_foreach\_cos](https://docs.pytorch.org/docs/2.15/generated/torch.foreach.cos.html#torch.foreach.cos)

**产品支持情况**：

<!-- npu="910b" id1391 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1391 -->
<!-- npu="A3" id1392 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1392 -->
<!-- npu="950" id1393 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1393 -->

</div>

### torch.\_foreach\_cos\_

<div style="margin-left: 2em">

**原生文档**：[torch.\_foreach\_cos\_](https://docs.pytorch.org/docs/2.15/generated/torch.foreach.cos_.html#torch.foreach.cos_)

**产品支持情况**：

<!-- npu="910b" id1394 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1394 -->
<!-- npu="A3" id1395 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1395 -->
<!-- npu="950" id1396 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1396 -->

</div>

### torch.\_foreach\_cosh

<div style="margin-left: 2em">

**原生文档**：[torch.\_foreach\_cosh](https://docs.pytorch.org/docs/2.15/generated/torch.foreach.cosh.html#torch.foreach.cosh)

**产品支持情况**：

<!-- npu="910b" id1397 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1397 -->
<!-- npu="A3" id1398 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1398 -->
<!-- npu="950" id1399 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1399 -->

</div>

### torch.\_foreach\_cosh\_

<div style="margin-left: 2em">

**原生文档**：[torch.\_foreach\_cosh\_](https://docs.pytorch.org/docs/2.15/generated/torch.foreach.cosh_.html#torch.foreach.cosh_)

**产品支持情况**：

<!-- npu="910b" id1400 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1400 -->
<!-- npu="A3" id1401 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1401 -->
<!-- npu="950" id1402 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1402 -->

</div>

### torch.\_foreach\_erf

<div style="margin-left: 2em">

**原生文档**：[torch.\_foreach\_erf](https://docs.pytorch.org/docs/2.15/generated/torch.foreach.erf.html#torch.foreach.erf)

**产品支持情况**：

<!-- npu="910b" id1403 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1403 -->
<!-- npu="A3" id1404 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1404 -->
<!-- npu="950" id1405 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1405 -->

</div>

### torch.\_foreach\_erf\_

<div style="margin-left: 2em">

**原生文档**：[torch.\_foreach\_erf\_](https://docs.pytorch.org/docs/2.15/generated/torch.foreach.erf_.html#torch.foreach.erf_)

**产品支持情况**：

<!-- npu="910b" id1406 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1406 -->
<!-- npu="A3" id1407 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1407 -->
<!-- npu="950" id1408 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1408 -->

</div>

### torch.\_foreach\_erfc

<div style="margin-left: 2em">

**原生文档**：[torch.\_foreach\_erfc](https://docs.pytorch.org/docs/2.15/generated/torch.foreach.erfc.html#torch.foreach.erfc)

**产品支持情况**：

<!-- npu="910b" id1409 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1409 -->
<!-- npu="A3" id1410 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1410 -->
<!-- npu="950" id1411 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1411 -->

</div>

### torch.\_foreach\_erfc\_

<div style="margin-left: 2em">

**原生文档**：[torch.\_foreach\_erfc\_](https://docs.pytorch.org/docs/2.15/generated/torch.foreach.erfc_.html#torch.foreach.erfc_)

**产品支持情况**：

<!-- npu="910b" id1412 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1412 -->
<!-- npu="A3" id1413 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1413 -->
<!-- npu="950" id1414 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1414 -->

</div>

### torch.\_foreach\_exp

<div style="margin-left: 2em">

**原生文档**：[torch.\_foreach\_exp](https://docs.pytorch.org/docs/2.15/generated/torch.foreach.exp.html#torch.foreach.exp)

**产品支持情况**：

<!-- npu="910b" id1415 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1415 -->
<!-- npu="A3" id1416 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1416 -->
<!-- npu="950" id1417 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1417 -->

</div>

### torch.\_foreach\_exp\_

<div style="margin-left: 2em">

**原生文档**：[torch.\_foreach\_exp\_](https://docs.pytorch.org/docs/2.15/generated/torch.foreach.exp_.html#torch.foreach.exp_)

**产品支持情况**：

<!-- npu="910b" id1418 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1418 -->
<!-- npu="A3" id1419 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1419 -->
<!-- npu="950" id1420 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1420 -->

</div>

### torch.\_foreach\_expm1

<div style="margin-left: 2em">

**原生文档**：[torch.\_foreach\_expm1](https://docs.pytorch.org/docs/2.15/generated/torch.foreach.expm1.html#torch.foreach.expm1)

**产品支持情况**：

<!-- npu="910b" id1421 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1421 -->
<!-- npu="A3" id1422 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1422 -->
<!-- npu="950" id1423 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1423 -->

</div>

### torch.\_foreach\_expm1\_

<div style="margin-left: 2em">

**原生文档**：[torch.\_foreach\_expm1\_](https://docs.pytorch.org/docs/2.15/generated/torch.foreach.expm1_.html#torch.foreach.expm1_)

**产品支持情况**：

<!-- npu="910b" id1424 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1424 -->
<!-- npu="A3" id1425 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1425 -->
<!-- npu="950" id1426 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1426 -->

</div>

### torch.\_foreach\_floor

<div style="margin-left: 2em">

**原生文档**：[torch.\_foreach\_floor](https://docs.pytorch.org/docs/2.15/generated/torch.foreach.floor.html#torch.foreach.floor)

**产品支持情况**：

<!-- npu="910b" id1427 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1427 -->
<!-- npu="A3" id1428 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1428 -->
<!-- npu="950" id1429 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1429 -->

</div>

### torch.\_foreach\_floor\_

<div style="margin-left: 2em">

**原生文档**：[torch.\_foreach\_floor\_](https://docs.pytorch.org/docs/2.15/generated/torch.foreach.floor_.html#torch.foreach.floor_)

**产品支持情况**：

<!-- npu="910b" id1430 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1430 -->
<!-- npu="A3" id1431 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1431 -->
<!-- npu="950" id1432 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1432 -->

</div>

### torch.\_foreach\_frac

<div style="margin-left: 2em">

**原生文档**：[torch.\_foreach\_frac](https://docs.pytorch.org/docs/2.15/generated/torch.foreach.frac.html#torch.foreach.frac)

**产品支持情况**：

<!-- npu="910b" id1493 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1493 -->
<!-- npu="A3" id1494 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1494 -->
<!-- npu="950" id1495 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1495 -->

</div>

### torch.\_foreach\_frac\_

<div style="margin-left: 2em">

**原生文档**：[torch.\_foreach\_frac\_](https://docs.pytorch.org/docs/2.15/generated/torch.foreach.frac_.html#torch.foreach.frac_)

**产品支持情况**：

<!-- npu="910b" id1496 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1496 -->
<!-- npu="A3" id1497 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1497 -->
<!-- npu="950" id1498 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1498 -->

</div>

### torch.\_foreach\_lgamma

<div style="margin-left: 2em">

**原生文档**：[torch.\_foreach\_lgamma](https://docs.pytorch.org/docs/2.15/generated/torch.foreach.lgamma.html#torch.foreach.lgamma)

**产品支持情况**：

<!-- npu="910b" id1487 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1487 -->
<!-- npu="A3" id1488 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1488 -->
<!-- npu="950" id1489 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1489 -->

</div>

### torch.\_foreach\_lgamma\_

<div style="margin-left: 2em">

**原生文档**：[torch.\_foreach\_lgamma\_](https://docs.pytorch.org/docs/2.15/generated/torch.foreach.lgamma_.html#torch.foreach.lgamma_)

**产品支持情况**：

<!-- npu="910b" id1490 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1490 -->
<!-- npu="A3" id1491 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1491 -->
<!-- npu="950" id1492 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1492 -->

</div>

### torch.\_foreach\_log

<div style="margin-left: 2em">

**原生文档**：[torch.\_foreach\_log](https://docs.pytorch.org/docs/2.15/generated/torch.foreach.log.html#torch.foreach.log)

**产品支持情况**：

<!-- npu="910b" id1433 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1433 -->
<!-- npu="A3" id1434 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1434 -->
<!-- npu="950" id1435 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1435 -->

</div>

### torch.\_foreach\_log\_

<div style="margin-left: 2em">

**原生文档**：[torch.\_foreach\_log\_](https://docs.pytorch.org/docs/2.15/generated/torch.foreach.log_.html#torch.foreach.log_)

**产品支持情况**：

<!-- npu="910b" id1436 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1436 -->
<!-- npu="A3" id1437 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1437 -->
<!-- npu="950" id1438 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1438 -->

</div>

### torch.\_foreach\_log10

<div style="margin-left: 2em">

**原生文档**：[torch.\_foreach\_log10](https://docs.pytorch.org/docs/2.15/generated/torch.foreach.log10.html#torch.foreach.log10)

**产品支持情况**：

<!-- npu="910b" id1439 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1439 -->
<!-- npu="A3" id1440 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1440 -->
<!-- npu="950" id1441 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1441 -->

</div>

### torch.\_foreach\_log10\_

<div style="margin-left: 2em">

**原生文档**：[torch.\_foreach\_log10\_](https://docs.pytorch.org/docs/2.15/generated/torch.foreach.log10_.html#torch.foreach.log10_)

**产品支持情况**：

<!-- npu="910b" id1442 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1442 -->
<!-- npu="A3" id1443 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1443 -->
<!-- npu="950" id1444 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1444 -->

</div>

### torch.\_foreach\_log1p

<div style="margin-left: 2em">

**原生文档**：[torch.\_foreach\_log1p](https://docs.pytorch.org/docs/2.15/generated/torch.foreach.log1p.html#torch.foreach.log1p)

**产品支持情况**：

<!-- npu="910b" id1445 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1445 -->
<!-- npu="A3" id1446 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1446 -->
<!-- npu="950" id1447 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1447 -->

</div>

### torch.\_foreach\_log1p\_

<div style="margin-left: 2em">

**原生文档**：[torch.\_foreach\_log1p\_](https://docs.pytorch.org/docs/2.15/generated/torch.foreach.log1p_.html#torch.foreach.log1p_)

**产品支持情况**：

<!-- npu="910b" id1448 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1448 -->
<!-- npu="A3" id1449 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1449 -->
<!-- npu="950" id1450 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1450 -->

</div>

### torch.\_foreach\_log2

<div style="margin-left: 2em">

**原生文档**：[torch.\_foreach\_log2](https://docs.pytorch.org/docs/2.15/generated/torch.foreach.log2.html#torch.foreach.log2)

**产品支持情况**：

<!-- npu="910b" id1451 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1451 -->
<!-- npu="A3" id1452 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1452 -->
<!-- npu="950" id1453 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1453 -->

</div>

### torch.\_foreach\_log2\_

<div style="margin-left: 2em">

**原生文档**：[torch.\_foreach\_log2\_](https://docs.pytorch.org/docs/2.15/generated/torch.foreach.log2_.html#torch.foreach.log2_)

**产品支持情况**：

<!-- npu="910b" id1454 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1454 -->
<!-- npu="A3" id1455 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1455 -->
<!-- npu="950" id1456 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1456 -->

</div>

### torch.\_foreach\_neg

<div style="margin-left: 2em">

**原生文档**：[torch.\_foreach\_neg](https://docs.pytorch.org/docs/2.15/generated/torch.foreach.neg.html#torch.foreach.neg)

**产品支持情况**：

<!-- npu="910b" id1457 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1457 -->
<!-- npu="A3" id1458 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1458 -->
<!-- npu="950" id1459 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1459 -->

</div>

### torch.\_foreach_neg\_

<div style="margin-left: 2em">

**原生文档**：[torch.\_foreach_neg\_](https://docs.pytorch.org/docs/2.15/generated/torch.foreach.neg_.html#torch.foreach.neg_)

**产品支持情况**：

<!-- npu="910b" id1014 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1014 -->
<!-- npu="A3" id1015 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1015 -->
<!-- npu="950" id1016 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1016 -->

**限制与说明**： `input`仅支持bf16，fp16，fp32，int8，int32，int64

</div>

### torch.\_foreach\_reciprocal

<div style="margin-left: 2em">

**原生文档**：[torch.\_foreach\_reciprocal](https://docs.pytorch.org/docs/2.15/generated/torch.foreach.reciprocal.html#torch.foreach.reciprocal)

**产品支持情况**：

<!-- npu="910b" id1499 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1499 -->
<!-- npu="A3" id1500 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1500 -->
<!-- npu="950" id1501 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1501 -->

</div>

### torch.\_foreach\_reciprocal\_

<div style="margin-left: 2em">

**原生文档**：[torch.\_foreach\_reciprocal\_](https://docs.pytorch.org/docs/2.15/generated/torch.foreach.reciprocal_.html#torch.foreach.reciprocal_)

**产品支持情况**：

<!-- npu="910b" id1502 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1502 -->
<!-- npu="A3" id1503 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1503 -->
<!-- npu="950" id1504 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1504 -->

</div>

### torch.\_foreach\_round

<div style="margin-left: 2em">

**原生文档**：[torch.\_foreach\_round](https://docs.pytorch.org/docs/2.15/generated/torch.foreach.round.html#torch.foreach.round)

**产品支持情况**：

<!-- npu="910b" id1478 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1478 -->
<!-- npu="A3" id1479 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1479 -->
<!-- npu="950" id1480 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1480 -->

</div>

### torch.\_foreach\_round\_

<div style="margin-left: 2em">

**原生文档**：[torch.\_foreach\_round\_](https://docs.pytorch.org/docs/2.15/generated/torch.foreach.round_.html#torch.foreach.round_)

**产品支持情况**：

<!-- npu="910b" id1481 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1481 -->
<!-- npu="A3" id1482 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1482 -->
<!-- npu="950" id1483 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1483 -->

</div>

### torch.\_foreach\_sigmoid

<div style="margin-left: 2em">

**原生文档**：[torch.\_foreach\_sigmoid](https://docs.pytorch.org/docs/2.15/generated/torch.foreach.sigmoid.html#torch.foreach.sigmoid)

**产品支持情况**：

<!-- npu="910b" id1505 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1505 -->
<!-- npu="A3" id1506 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1506 -->
<!-- npu="950" id1507 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1507 -->

</div>

### torch.\_foreach\_sigmoid\_

<div style="margin-left: 2em">

**原生文档**：[torch.\_foreach\_sigmoid\_](https://docs.pytorch.org/docs/2.15/generated/torch.foreach.sigmoid_.html#torch.foreach.sigmoid_)

**产品支持情况**：

<!-- npu="910b" id1508 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1508 -->
<!-- npu="A3" id1509 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1509 -->
<!-- npu="950" id1510 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1510 -->

</div>

### torch.\_foreach\_sin

<div style="margin-left: 2em">

**原生文档**：[torch.\_foreach\_sin](https://docs.pytorch.org/docs/2.15/generated/torch.foreach.sin.html#torch.foreach.sin)

**产品支持情况**：

<!-- npu="910b" id1466 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1466 -->
<!-- npu="A3" id1467 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1467 -->
<!-- npu="950" id1468 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1468 -->

</div>

### torch.\_foreach\_sin\_

<div style="margin-left: 2em">

**原生文档**：[torch.\_foreach\_sin\_](https://docs.pytorch.org/docs/2.15/generated/torch.foreach.sin_.html#torch.foreach.sin_)

**产品支持情况**：

<!-- npu="910b" id1469 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1469 -->
<!-- npu="A3" id1470 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1470 -->
<!-- npu="950" id1471 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1471 -->

</div>

### torch.\_foreach\_sinh

<div style="margin-left: 2em">

**原生文档**：[torch.\_foreach\_sinh](https://docs.pytorch.org/docs/2.15/generated/torch.foreach.sinh.html#torch.foreach.sinh)

**产品支持情况**：

<!-- npu="910b" id1472 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1472 -->
<!-- npu="A3" id1473 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1473 -->
<!-- npu="950" id1474 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1474 -->

</div>

### torch.\_foreach\_sinh\_

<div style="margin-left: 2em">

**原生文档**：[torch.\_foreach\_sinh\_](https://docs.pytorch.org/docs/2.15/generated/torch.foreach.sinh_.html#torch.foreach.sinh_)

**产品支持情况**：

<!-- npu="910b" id1475 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1475 -->
<!-- npu="A3" id1476 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1476 -->
<!-- npu="950" id1477 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1477 -->

</div>

### torch._foreach_sqrt

<div style="margin-left: 2em">

**原生文档**：[torch._foreach_sqrt](https://docs.pytorch.org/docs/2.15/generated/torch.foreach.sqrt.html#torch.foreach.sqrt)

**产品支持情况**：

<!-- npu="910b" id1008 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1008 -->
<!-- npu="A3" id1009 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1009 -->
<!-- npu="950" id1010 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1010 -->

**限制与说明**： `input`仅支持bf16，fp16，fp32，fp64，uint8，int8，int16，int32，int64，bool

</div>

### torch.\_foreach\_sqrt\_

<div style="margin-left: 2em">

**原生文档**：[torch.\_foreach\_sqrt\_](https://docs.pytorch.org/docs/2.15/generated/torch.foreach.sqrt_.html#torch.foreach.sqrt_)

**产品支持情况**：

<!-- npu="910b" id1484 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1484 -->
<!-- npu="A3" id1485 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1485 -->
<!-- npu="950" id1486 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1486 -->

</div>

### torch.\_foreach\_tan

<div style="margin-left: 2em">

**原生文档**：[torch.\_foreach\_tan](https://docs.pytorch.org/docs/2.15/generated/torch.foreach.tan.html#torch.foreach.tan)

**产品支持情况**：

<!-- npu="910b" id1460 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1460 -->
<!-- npu="A3" id1461 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1461 -->
<!-- npu="950" id1462 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1462 -->

</div>

### torch.\_foreach\_tan\_

<div style="margin-left: 2em">

**原生文档**：[torch.\_foreach\_tan\_](https://docs.pytorch.org/docs/2.15/generated/torch.foreach.tan_.html#torch.foreach.tan_)

**产品支持情况**：

<!-- npu="910b" id1463 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1463 -->
<!-- npu="A3" id1464 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1464 -->
<!-- npu="950" id1465 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1465 -->

</div>

### torch.\_foreach\_trunc

<div style="margin-left: 2em">

**原生文档**：[torch.\_foreach\_trunc](https://docs.pytorch.org/docs/2.15/generated/torch.foreach.trunc.html#torch.foreach.trunc)

**产品支持情况**：

<!-- npu="910b" id1511 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1511 -->
<!-- npu="A3" id1512 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1512 -->
<!-- npu="950" id1513 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1513 -->

</div>

### torch.\_foreach\_trunc\_

<div style="margin-left: 2em">

**原生文档**：[torch.\_foreach\_trunc\_](https://docs.pytorch.org/docs/2.15/generated/torch.foreach.trunc_.html#torch.foreach.trunc_)

**产品支持情况**：

<!-- npu="910b" id1514 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1514 -->
<!-- npu="A3" id1515 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1515 -->
<!-- npu="950" id1516 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1516 -->

</div>

### torch.\_foreach\_zero\_

<div style="margin-left: 2em">

**原生文档**：[torch.\_foreach\_zero\_](https://docs.pytorch.org/docs/2.15/generated/torch.foreach.zero_.html#torch.foreach.zero_)

**产品支持情况**：

<!-- npu="910b" id1517 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1517 -->
<!-- npu="A3" id1518 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1518 -->
<!-- npu="950" id1519 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1519 -->

</div>
