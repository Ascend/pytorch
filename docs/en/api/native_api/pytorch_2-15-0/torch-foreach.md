# torch.foreach

> [!NOTE]
>
> - If an API has "Constraints & Notes", it means that the support level of the API on the Ascend NPU differs from the native version. Refer to the specific notes to ensure compatibility with the Ascend NPU platform.
> - The scope of this support list is based on the [PyTorch Community Documentation](https://docs.pytorch.org/docs/2.15/). APIs not listed in the community documentation are not covered by this list. APIs that exist in the community documentation but are not included in this list have not been verified yet; use them with caution. We will update the document once verification is complete.
> - Product support scope: This document only provides verified product information. Unverified products are temporarily excluded.
> - The modules listed in this directory are consistent with the native documentation. For module-related notes, refer to the native documentation [LINK](https://docs.pytorch.org/docs/2.15/foreach.html).
> - This page follows the product support description of the `torch._foreach_*` APIs. The links point to the corresponding public `torch.foreach` APIs. For the parameter signatures of the two forms, refer to the [upstream migration notes](https://docs.pytorch.org/docs/2.15/foreach.html#migrating-from-the-private-api).

## Unary operations

### torch._foreach_abs

<div style="margin-left: 2em">

**Native Documentation**: [torch._foreach_abs](https://docs.pytorch.org/docs/2.15/generated/torch.foreach.abs.html#torch.foreach.abs)

**Support Status**:

<!-- npu="910b" id1141 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id1141 -->
<!-- npu="A3" id1142 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id1142 -->
<!-- npu="950" id1143 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id1143 -->

<!-- npu="950" id1133 -->
**Constraints & Notes**: On <term>Ascend 950DT products</term>, `torch._foreach_abs` does not support the `complex` data type.
<!-- end id1133 -->

</div>

### torch.\_foreach\_abs\_

<div style="margin-left: 2em">

**Native Documentation**: [torch.\_foreach\_abs\_](https://docs.pytorch.org/docs/2.15/generated/torch.foreach.abs_.html#torch.foreach.abs_)

**Support Status**:

<!-- npu="910b" id1367 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id1367 -->
<!-- npu="A3" id1368 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id1368 -->
<!-- npu="950" id1369 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id1369 -->

</div>

### torch.\_foreach\_acos

<div style="margin-left: 2em">

**Native Documentation**: [torch.\_foreach\_acos](https://docs.pytorch.org/docs/2.15/generated/torch.foreach.acos.html#torch.foreach.acos)

**Support Status**:

<!-- npu="910b" id1370 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id1370 -->
<!-- npu="A3" id1371 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id1371 -->
<!-- npu="950" id1372 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id1372 -->

</div>

### torch.\_foreach\_acos\_

<div style="margin-left: 2em">

**Native Documentation**: [torch.\_foreach\_acos\_](https://docs.pytorch.org/docs/2.15/generated/torch.foreach.acos_.html#torch.foreach.acos_)

**Support Status**:

<!-- npu="910b" id1373 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id1373 -->
<!-- npu="A3" id1374 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id1374 -->
<!-- npu="950" id1375 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id1375 -->

</div>

### torch._foreach_asin

<div style="margin-left: 2em">

**Native Documentation**: [torch._foreach_asin](https://docs.pytorch.org/docs/2.15/generated/torch.foreach.asin.html#torch.foreach.asin)

**Support Status**:

<!-- npu="910b" id1011 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id1011 -->
<!-- npu="A3" id1012 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id1012 -->
<!-- npu="950" id1013 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id1013 -->

**Constraints & Notes**: `input` only supports bf16, fp16, fp32, uint8, int8, int16, int32, int64, bool

</div>

### torch.\_foreach\_asin\_

<div style="margin-left: 2em">

**Native Documentation**: [torch.\_foreach\_asin\_](https://docs.pytorch.org/docs/2.15/generated/torch.foreach.asin_.html#torch.foreach.asin_)

**Support Status**:

<!-- npu="910b" id1376 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id1376 -->
<!-- npu="A3" id1377 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id1377 -->
<!-- npu="950" id1378 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id1378 -->

</div>

### torch.\_foreach\_atan

<div style="margin-left: 2em">

**Native Documentation**: [torch.\_foreach\_atan](https://docs.pytorch.org/docs/2.15/generated/torch.foreach.atan.html#torch.foreach.atan)

**Support Status**:

<!-- npu="910b" id1379 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id1379 -->
<!-- npu="A3" id1380 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id1380 -->
<!-- npu="950" id1381 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id1381 -->

</div>

### torch.\_foreach\_atan\_

<div style="margin-left: 2em">

**Native Documentation**: [torch.\_foreach\_atan\_](https://docs.pytorch.org/docs/2.15/generated/torch.foreach.atan_.html#torch.foreach.atan_)

**Support Status**:

<!-- npu="910b" id1382 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id1382 -->
<!-- npu="A3" id1383 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id1383 -->
<!-- npu="950" id1384 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id1384 -->

</div>

### torch.\_foreach\_ceil

<div style="margin-left: 2em">

**Native Documentation**: [torch.\_foreach\_ceil](https://docs.pytorch.org/docs/2.15/generated/torch.foreach.ceil.html#torch.foreach.ceil)

**Support Status**:

<!-- npu="910b" id1385 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id1385 -->
<!-- npu="A3" id1386 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id1386 -->
<!-- npu="950" id1387 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id1387 -->

</div>

### torch.\_foreach\_ceil\_

<div style="margin-left: 2em">

**Native Documentation**: [torch.\_foreach\_ceil\_](https://docs.pytorch.org/docs/2.15/generated/torch.foreach.ceil_.html#torch.foreach.ceil_)

**Support Status**:

<!-- npu="910b" id1388 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id1388 -->
<!-- npu="A3" id1389 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id1389 -->
<!-- npu="950" id1390 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id1390 -->

</div>

### torch.\_foreach\_cos

<div style="margin-left: 2em">

**Native Documentation**: [torch.\_foreach\_cos](https://docs.pytorch.org/docs/2.15/generated/torch.foreach.cos.html#torch.foreach.cos)

**Support Status**:

<!-- npu="910b" id1391 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id1391 -->
<!-- npu="A3" id1392 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id1392 -->
<!-- npu="950" id1393 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id1393 -->

</div>

### torch.\_foreach\_cos\_

<div style="margin-left: 2em">

**Native Documentation**: [torch.\_foreach\_cos\_](https://docs.pytorch.org/docs/2.15/generated/torch.foreach.cos_.html#torch.foreach.cos_)

**Support Status**:

<!-- npu="910b" id1394 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id1394 -->
<!-- npu="A3" id1395 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id1395 -->
<!-- npu="950" id1396 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id1396 -->

</div>

### torch.\_foreach\_cosh\_

<div style="margin-left: 2em">

**Native Documentation**: [torch.\_foreach\_cosh\_](https://docs.pytorch.org/docs/2.15/generated/torch.foreach.cosh_.html#torch.foreach.cosh_)

**Support Status**:

<!-- npu="910b" id1400 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id1400 -->
<!-- npu="A3" id1401 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id1401 -->
<!-- npu="950" id1402 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id1402 -->

</div>

### torch.\_foreach\_erf

<div style="margin-left: 2em">

**Native Documentation**: [torch.\_foreach\_erf](https://docs.pytorch.org/docs/2.15/generated/torch.foreach.erf.html#torch.foreach.erf)

**Support Status**:

<!-- npu="910b" id1403 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id1403 -->
<!-- npu="A3" id1404 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id1404 -->
<!-- npu="950" id1405 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id1405 -->

</div>

### torch.\_foreach\_erf\_

<div style="margin-left: 2em">

**Native Documentation**: [torch.\_foreach\_erf\_](https://docs.pytorch.org/docs/2.15/generated/torch.foreach.erf_.html#torch.foreach.erf_)

**Support Status**:

<!-- npu="910b" id1406 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id1406 -->
<!-- npu="A3" id1407 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id1407 -->
<!-- npu="950" id1408 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id1408 -->

</div>

### torch.\_foreach\_erfc

<div style="margin-left: 2em">

**Native Documentation**: [torch.\_foreach\_erfc](https://docs.pytorch.org/docs/2.15/generated/torch.foreach.erfc.html#torch.foreach.erfc)

**Support Status**:

<!-- npu="910b" id1409 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id1409 -->
<!-- npu="A3" id1410 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id1410 -->
<!-- npu="950" id1411 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id1411 -->

</div>

### torch.\_foreach\_erfc\_

<div style="margin-left: 2em">

**Native Documentation**: [torch.\_foreach\_erfc\_](https://docs.pytorch.org/docs/2.15/generated/torch.foreach.erfc_.html#torch.foreach.erfc_)

**Support Status**:

<!-- npu="910b" id1412 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id1412 -->
<!-- npu="A3" id1413 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id1413 -->
<!-- npu="950" id1414 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id1414 -->

</div>

### torch.\_foreach\_floor

<div style="margin-left: 2em">

**Native Documentation**: [torch.\_foreach\_floor](https://docs.pytorch.org/docs/2.15/generated/torch.foreach.floor.html#torch.foreach.floor)

**Support Status**:

<!-- npu="910b" id1427 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id1427 -->
<!-- npu="A3" id1428 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id1428 -->
<!-- npu="950" id1429 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id1429 -->

</div>

### torch.\_foreach\_floor\_

<div style="margin-left: 2em">

**Native Documentation**: [torch.\_foreach\_floor\_](https://docs.pytorch.org/docs/2.15/generated/torch.foreach.floor_.html#torch.foreach.floor_)

**Support Status**:

<!-- npu="910b" id1430 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id1430 -->
<!-- npu="A3" id1431 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id1431 -->
<!-- npu="950" id1432 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id1432 -->

</div>

### torch.\_foreach\_frac

<div style="margin-left: 2em">

**Native Documentation**: [torch.\_foreach\_frac](https://docs.pytorch.org/docs/2.15/generated/torch.foreach.frac.html#torch.foreach.frac)

**Support Status**:

<!-- npu="910b" id1493 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id1493 -->
<!-- npu="A3" id1494 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id1494 -->
<!-- npu="950" id1495 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id1495 -->

</div>

### torch.\_foreach\_frac\_

<div style="margin-left: 2em">

**Native Documentation**: [torch.\_foreach\_frac\_](https://docs.pytorch.org/docs/2.15/generated/torch.foreach.frac_.html#torch.foreach.frac_)

**Support Status**:

<!-- npu="910b" id1496 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id1496 -->
<!-- npu="A3" id1497 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id1497 -->
<!-- npu="950" id1498 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id1498 -->

</div>

### torch.\_foreach\_lgamma

<div style="margin-left: 2em">

**Native Documentation**: [torch.\_foreach\_lgamma](https://docs.pytorch.org/docs/2.15/generated/torch.foreach.lgamma.html#torch.foreach.lgamma)

**Support Status**:

<!-- npu="910b" id1487 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id1487 -->
<!-- npu="A3" id1488 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id1488 -->
<!-- npu="950" id1489 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id1489 -->

</div>

### torch.\_foreach\_lgamma\_

<div style="margin-left: 2em">

**Native Documentation**: [torch.\_foreach\_lgamma\_](https://docs.pytorch.org/docs/2.15/generated/torch.foreach.lgamma_.html#torch.foreach.lgamma_)

**Support Status**:

<!-- npu="910b" id1490 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id1490 -->
<!-- npu="A3" id1491 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id1491 -->
<!-- npu="950" id1492 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id1492 -->

</div>

### torch.\_foreach\_log\_

<div style="margin-left: 2em">

**Native Documentation**: [torch.\_foreach\_log\_](https://docs.pytorch.org/docs/2.15/generated/torch.foreach.log_.html#torch.foreach.log_)

**Support Status**:

<!-- npu="910b" id1436 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id1436 -->
<!-- npu="A3" id1437 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id1437 -->
<!-- npu="950" id1438 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id1438 -->

</div>

### torch.\_foreach\_log10\_

<div style="margin-left: 2em">

**Native Documentation**: [torch.\_foreach\_log10\_](https://docs.pytorch.org/docs/2.15/generated/torch.foreach.log10_.html#torch.foreach.log10_)

**Support Status**:

<!-- npu="910b" id1442 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id1442 -->
<!-- npu="A3" id1443 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id1443 -->
<!-- npu="950" id1444 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id1444 -->

</div>

### torch.\_foreach\_log1p

<div style="margin-left: 2em">

**Native Documentation**: [torch.\_foreach\_log1p](https://docs.pytorch.org/docs/2.15/generated/torch.foreach.log1p.html#torch.foreach.log1p)

**Support Status**:

<!-- npu="910b" id1445 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id1445 -->
<!-- npu="A3" id1446 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id1446 -->
<!-- npu="950" id1447 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id1447 -->

</div>

### torch.\_foreach\_log1p\_

<div style="margin-left: 2em">

**Native Documentation**: [torch.\_foreach\_log1p\_](https://docs.pytorch.org/docs/2.15/generated/torch.foreach.log1p_.html#torch.foreach.log1p_)

**Support Status**:

<!-- npu="910b" id1448 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id1448 -->
<!-- npu="A3" id1449 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id1449 -->
<!-- npu="950" id1450 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id1450 -->

</div>

### torch.\_foreach\_log2\_

<div style="margin-left: 2em">

**Native Documentation**: [torch.\_foreach\_log2\_](https://docs.pytorch.org/docs/2.15/generated/torch.foreach.log2_.html#torch.foreach.log2_)

**Support Status**:

<!-- npu="910b" id1454 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id1454 -->
<!-- npu="A3" id1455 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id1455 -->
<!-- npu="950" id1456 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id1456 -->

</div>

### torch.\_foreach\_neg

<div style="margin-left: 2em">

**Native Documentation**: [torch.\_foreach\_neg](https://docs.pytorch.org/docs/2.15/generated/torch.foreach.neg.html#torch.foreach.neg)

**Support Status**:

<!-- npu="910b" id1457 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id1457 -->
<!-- npu="A3" id1458 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id1458 -->
<!-- npu="950" id1459 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id1459 -->

</div>

### torch.\_foreach_neg\_

<div style="margin-left: 2em">

**Native Documentation**: [torch.\_foreach_neg\_](https://docs.pytorch.org/docs/2.15/generated/torch.foreach.neg_.html#torch.foreach.neg_)

**Support Status**:

<!-- npu="910b" id1014 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id1014 -->
<!-- npu="A3" id1015 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id1015 -->
<!-- npu="950" id1016 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id1016 -->

**Constraints & Notes**: `input` only supports bf16, fp16, fp32, int8, int32, int64

</div>

### torch.\_foreach\_reciprocal

<div style="margin-left: 2em">

**Native Documentation**: [torch.\_foreach\_reciprocal](https://docs.pytorch.org/docs/2.15/generated/torch.foreach.reciprocal.html#torch.foreach.reciprocal)

**Support Status**:

<!-- npu="910b" id1499 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id1499 -->
<!-- npu="A3" id1500 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id1500 -->
<!-- npu="950" id1501 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id1501 -->

</div>

### torch.\_foreach\_reciprocal\_

<div style="margin-left: 2em">

**Native Documentation**: [torch.\_foreach\_reciprocal\_](https://docs.pytorch.org/docs/2.15/generated/torch.foreach.reciprocal_.html#torch.foreach.reciprocal_)

**Support Status**:

<!-- npu="910b" id1502 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id1502 -->
<!-- npu="A3" id1503 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id1503 -->
<!-- npu="950" id1504 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id1504 -->

</div>

### torch.\_foreach\_round

<div style="margin-left: 2em">

**Native Documentation**: [torch.\_foreach\_round](https://docs.pytorch.org/docs/2.15/generated/torch.foreach.round.html#torch.foreach.round)

**Support Status**:

<!-- npu="910b" id1478 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id1478 -->
<!-- npu="A3" id1479 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id1479 -->
<!-- npu="950" id1480 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id1480 -->

</div>

### torch.\_foreach\_round\_

<div style="margin-left: 2em">

**Native Documentation**: [torch.\_foreach\_round\_](https://docs.pytorch.org/docs/2.15/generated/torch.foreach.round_.html#torch.foreach.round_)

**Support Status**:

<!-- npu="910b" id1481 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id1481 -->
<!-- npu="A3" id1482 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id1482 -->
<!-- npu="950" id1483 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id1483 -->

</div>

### torch.\_foreach\_sigmoid

<div style="margin-left: 2em">

**Native Documentation**: [torch.\_foreach\_sigmoid](https://docs.pytorch.org/docs/2.15/generated/torch.foreach.sigmoid.html#torch.foreach.sigmoid)

**Support Status**:

<!-- npu="910b" id1505 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id1505 -->
<!-- npu="A3" id1506 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id1506 -->
<!-- npu="950" id1507 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id1507 -->

</div>

### torch.\_foreach\_sigmoid\_

<div style="margin-left: 2em">

**Native Documentation**: [torch.\_foreach\_sigmoid\_](https://docs.pytorch.org/docs/2.15/generated/torch.foreach.sigmoid_.html#torch.foreach.sigmoid_)

**Support Status**:

<!-- npu="910b" id1508 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id1508 -->
<!-- npu="A3" id1509 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id1509 -->
<!-- npu="950" id1510 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id1510 -->

</div>

### torch.\_foreach\_sin

<div style="margin-left: 2em">

**Native Documentation**: [torch.\_foreach\_sin](https://docs.pytorch.org/docs/2.15/generated/torch.foreach.sin.html#torch.foreach.sin)

**Support Status**:

<!-- npu="910b" id1466 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id1466 -->
<!-- npu="A3" id1467 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id1467 -->
<!-- npu="950" id1468 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id1468 -->

</div>

### torch.\_foreach\_sin\_

<div style="margin-left: 2em">

**Native Documentation**: [torch.\_foreach\_sin\_](https://docs.pytorch.org/docs/2.15/generated/torch.foreach.sin_.html#torch.foreach.sin_)

**Support Status**:

<!-- npu="910b" id1469 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id1469 -->
<!-- npu="A3" id1470 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id1470 -->
<!-- npu="950" id1471 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id1471 -->

</div>

### torch._foreach_sqrt

<div style="margin-left: 2em">

**Native Documentation**: [torch._foreach_sqrt](https://docs.pytorch.org/docs/2.15/generated/torch.foreach.sqrt.html#torch.foreach.sqrt)

**Support Status**:

<!-- npu="910b" id1008 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id1008 -->
<!-- npu="A3" id1009 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id1009 -->
<!-- npu="950" id1010 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id1010 -->

**Constraints & Notes**: `input` only supports bf16, fp16, fp32, fp64, uint8, int8, int16, int32, int64, bool

</div>

### torch.\_foreach\_trunc

<div style="margin-left: 2em">

**Native Documentation**: [torch.\_foreach\_trunc](https://docs.pytorch.org/docs/2.15/generated/torch.foreach.trunc.html#torch.foreach.trunc)

**Support Status**:

<!-- npu="910b" id1511 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id1511 -->
<!-- npu="A3" id1512 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id1512 -->
<!-- npu="950" id1513 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id1513 -->

</div>

### torch.\_foreach\_trunc\_

<div style="margin-left: 2em">

**Native Documentation**: [torch.\_foreach\_trunc\_](https://docs.pytorch.org/docs/2.15/generated/torch.foreach.trunc_.html#torch.foreach.trunc_)

**Support Status**:

<!-- npu="910b" id1514 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id1514 -->
<!-- npu="A3" id1515 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id1515 -->
<!-- npu="950" id1516 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id1516 -->

</div>

### torch.\_foreach\_zero\_

<div style="margin-left: 2em">

**Native Documentation**: [torch.\_foreach\_zero\_](https://docs.pytorch.org/docs/2.15/generated/torch.foreach.zero_.html#torch.foreach.zero_)

**Support Status**:

<!-- npu="910b" id1517 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id1517 -->
<!-- npu="A3" id1518 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id1518 -->
<!-- npu="950" id1519 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id1519 -->

</div>
