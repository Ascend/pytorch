# torch.distributions

> [!NOTE]
>
> - 若API标注有“限制与说明”，表示该API在昇腾NPU上的支持度和原生版本存在差异，请务必查阅具体说明，以确保适配昇腾NPU平台。
> - 本支持清单的范围以[PyTorch社区文档](https://docs.pytorch.org/docs/2.15/)为准，社区文档中未列出的接口不在本清单范围内；已在社区文档中存在但未收录于本清单的API尚未验证，请谨慎使用，我们将在验证完成后更新文档。
> - 产品支持范围说明：文档中仅提供已验证的产品信息，未经过验证产品暂不纳入。
> - 目录下罗列的模块和原生文档一致，对于模块的相关说明请查看原生文档[LINK](https://docs.pytorch.org/docs/2.15/distributions.html)。

<div style="border:1px solid #d1d5da;margin:10px 0;padding:16px 20px;background-color:#f3f4f5;border-radius:.25rem">
<div style="margin: 8px 0"><font size="5"><b>目录</b></font></div>

- [Distribution](#distribution)
- [ExponentialFamily](#exponentialfamily)
- [Bernoulli](#bernoulli)
- [Beta](#beta)
- [Binomial](#binomial)
- [Categorical](#categorical)
- [Cauchy](#cauchy)
- [Chi2](#chi2)
- [ContinuousBernoulli](#continuousbernoulli)
- [Dirichlet](#dirichlet)
- [Exponential](#exponential)
- [FisherSnedecor](#fishersnedecor)
- [Gamma](#gamma)
- [Geometric](#geometric)
- [Gumbel](#gumbel)
- [HalfCauchy](#halfcauchy)
- [HalfNormal](#halfnormal)
- [Independent](#independent)
- [InverseGamma](#inversegamma)
- [Kumaraswamy](#kumaraswamy)
- [LKJCholesky](#lkjcholesky)
- [Laplace](#laplace)
- [LogNormal](#lognormal)
- [LowRankMultivariateNormal](#lowrankmultivariatenormal)
- [MixtureSameFamily](#mixturesamefamily)
- [Multinomial](#multinomial)
- [MultivariateNormal](#multivariatenormal)
- [NegativeBinomial](#negativebinomial)
- [Normal](#normal)
- [OneHotCategorical](#onehotcategorical)
- [Pareto](#pareto)
- [Poisson](#poisson)
- [RelaxedBernoulli](#relaxedbernoulli)
- [LogitRelaxedBernoulli](#logitrelaxedbernoulli)
- [RelaxedOneHotCategorical](#relaxedonehotcategorical)
- [StudentT](#studentt)
- [TransformedDistribution](#transformeddistribution)
- [Uniform](#uniform)
- [VonMises](#vonmises)
- [Weibull](#weibull)
- [Wishart](#wishart)
- [KL Divergence](#kl-divergence)
- [Transforms](#transforms)
- [Constraints](#constraints)
- [Constraint Registry](#constraint-registry)

</div>

<div style="display:none;">

## &#8203;torch.distributions

</div>

## Distribution

### <code><i>class</i></code> torch.distributions.distribution.Distribution

<div style="margin-left: 2em">

<!-- npu="950" id1687 -->
**原生文档**：[torch.distributions.distribution.Distribution](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.distribution.Distribution)

**产品支持情况**：

<!-- npu="950" id1686 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1686 -->

<!-- end id1687 -->

<a class="method_anchor" id="torch_distributions_distribution_Distribution_arg_constraints"></a>

> <font size="3">arg_constraints()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.distribution.Distribution.arg_constraints](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.distribution.Distribution.arg_constraints)

**产品支持情况**：

<!-- npu="910b" id1 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id2 -->
<!-- npu="950" id3 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id3 -->

</div>

<a class="method_anchor" id="torch_distributions_distribution_Distribution_batch_shape"></a>

> <font size="3">batch_shape()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.distribution.Distribution.batch_shape](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.distribution.Distribution.batch_shape)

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

<a class="method_anchor" id="torch_distributions_distribution_Distribution_cdf"></a>

> <font size="3">cdf()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.distribution.Distribution.cdf](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.distribution.Distribution.cdf)

**产品支持情况**：

<!-- npu="910b" id1619 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1619 -->
<!-- npu="A3" id1620 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1620 -->
<!-- npu="950" id1621 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1621 -->

</div>

<a class="method_anchor" id="torch_distributions_distribution_Distribution_entropy"></a>

> <font size="3">entropy()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.distribution.Distribution.entropy](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.distribution.Distribution.entropy)

**产品支持情况**：

<!-- npu="910b" id1622 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1622 -->
<!-- npu="A3" id1623 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1623 -->
<!-- npu="950" id1624 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1624 -->

</div>

<a class="method_anchor" id="torch_distributions_distribution_Distribution_enumerate_support"></a>

> <font size="3">enumerate_support()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.distribution.Distribution.enumerate_support](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.distribution.Distribution.enumerate_support)

**产品支持情况**：

<!-- npu="910b" id1625 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1625 -->
<!-- npu="A3" id1626 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1626 -->
<!-- npu="950" id1627 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1627 -->

</div>

<a class="method_anchor" id="torch_distributions_distribution_Distribution_event_shape"></a>

> <font size="3">event_shape()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.distribution.Distribution.event_shape](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.distribution.Distribution.event_shape)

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

<a class="method_anchor" id="torch_distributions_Distribution_expand"></a>

> <font size="3">expand()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.Distribution.expand](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.distribution.Distribution.expand)

**产品支持情况**：

<!-- npu="910b" id1649 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1649 -->
<!-- npu="A3" id1650 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1650 -->
<!-- npu="950" id1651 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1651 -->

</div>

<a class="method_anchor" id="torch_distributions_Distribution_icdf"></a>

> <font size="3">icdf()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.Distribution.icdf](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.distribution.Distribution.icdf)

**产品支持情况**：

<!-- npu="910b" id1652 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1652 -->
<!-- npu="A3" id1653 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1653 -->
<!-- npu="950" id1654 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1654 -->

</div>

<a class="method_anchor" id="torch_distributions_distribution_Distribution_log_prob"></a>

> <font size="3">log_prob()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.distribution.Distribution.log_prob](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.distribution.Distribution.log_prob)

**产品支持情况**：

<!-- npu="910b" id1628 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1628 -->
<!-- npu="A3" id1629 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1629 -->
<!-- npu="950" id1630 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1630 -->

</div>

<a class="method_anchor" id="torch_distributions_distribution_Distribution_mean"></a>

> <font size="3">mean()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.distribution.Distribution.mean](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.distribution.Distribution.mean)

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

<a class="method_anchor" id="torch_distributions_distribution_Distribution_mode"></a>

> <font size="3">mode()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.distribution.Distribution.mode](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.distribution.Distribution.mode)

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

<a class="method_anchor" id="torch_distributions_Distribution_perplexity"></a>

> <font size="3">perplexity()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.Distribution.perplexity](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.distribution.Distribution.perplexity)

**产品支持情况**：

<!-- npu="910b" id1655 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1655 -->
<!-- npu="A3" id1656 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1656 -->
<!-- npu="950" id1657 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1657 -->

</div>

<a class="method_anchor" id="torch_distributions_Distribution_rsample"></a>

> <font size="3">rsample()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.Distribution.rsample](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.distribution.Distribution.rsample)

**产品支持情况**：

<!-- npu="910b" id1658 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1658 -->
<!-- npu="A3" id1659 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1659 -->
<!-- npu="950" id1660 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1660 -->

</div>

<a class="method_anchor" id="torch_distributions_distribution_Distribution_set_default_validate_args"></a>

> <font size="3">set_default_validate_args()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.distribution.Distribution.set_default_validate_args](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.distribution.Distribution.set_default_validate_args)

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

<a class="method_anchor" id="torch_distributions_distribution_Distribution_stddev"></a>

> <font size="3">stddev()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.distribution.Distribution.stddev](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.distribution.Distribution.stddev)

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

</div>

<a class="method_anchor" id="torch_distributions_distribution_Distribution_support"></a>

> <font size="3">support()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.distribution.Distribution.support](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.distribution.Distribution.support)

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

<a class="method_anchor" id="torch_distributions_distribution_Distribution_variance"></a>

> <font size="3">variance()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.distribution.Distribution.variance](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.distribution.Distribution.variance)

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

</div>

## ExponentialFamily

### <code><i>class</i></code> torch.distributions.exp_family.ExponentialFamily

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.ExponentialFamily](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.exp_family.ExponentialFamily)

**产品支持情况**：

<!-- npu="910b" id1643 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1643 -->
<!-- npu="A3" id1644 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1644 -->
<!-- npu="950" id1645 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1645 -->

<a class="method_anchor" id="torch_distributions_exp_family_ExponentialFamily_entropy"></a>

> <font size="3">entropy()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.exp_family.ExponentialFamily.entropy](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.exp_family.ExponentialFamily.entropy)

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

</div>

## Bernoulli

### <code><i>class</i></code> torch.distributions.bernoulli.Bernoulli

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.bernoulli.Bernoulli](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.bernoulli.Bernoulli)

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

<a class="method_anchor" id="torch_distributions_bernoulli_Bernoulli_arg_constraints"></a>

> <font size="3">arg_constraints()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.bernoulli.Bernoulli.arg_constraints](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.bernoulli.Bernoulli.arg_constraints)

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

<a class="method_anchor" id="torch_distributions_bernoulli_Bernoulli_entropy"></a>

> <font size="3">entropy()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.bernoulli.Bernoulli.entropy](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.bernoulli.Bernoulli.entropy)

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

<a class="method_anchor" id="torch_distributions_bernoulli_Bernoulli_enumerate_support"></a>

> <font size="3">enumerate_support()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.bernoulli.Bernoulli.enumerate_support](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.bernoulli.Bernoulli.enumerate_support)

**产品支持情况**：

<!-- npu="910b" id1613 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1613 -->
<!-- npu="A3" id1614 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1614 -->
<!-- npu="950" id1615 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1615 -->

</div>

<a class="method_anchor" id="torch_distributions_bernoulli_Bernoulli_expand"></a>

> <font size="3">expand()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.bernoulli.Bernoulli.expand](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.bernoulli.Bernoulli.expand)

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

<a class="method_anchor" id="torch_distributions_bernoulli_Bernoulli_has_enumerate_support"></a>

> <font size="3">has_enumerate_support()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.bernoulli.Bernoulli.has_enumerate_support](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.bernoulli.Bernoulli.has_enumerate_support)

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

<a class="method_anchor" id="torch_distributions_bernoulli_Bernoulli_log_prob"></a>

> <font size="3">log_prob()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.bernoulli.Bernoulli.log_prob](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.bernoulli.Bernoulli.log_prob)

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

</div>

<a class="method_anchor" id="torch_distributions_bernoulli_Bernoulli_logits"></a>

> <font size="3">logits()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.bernoulli.Bernoulli.logits](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.bernoulli.Bernoulli.logits)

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

<a class="method_anchor" id="torch_distributions_bernoulli_Bernoulli_mean"></a>

> <font size="3">mean()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.bernoulli.Bernoulli.mean](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.bernoulli.Bernoulli.mean)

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

<!-- npu="910b,A3" id1436 -->
<a class="method_anchor" id="torch_distributions_bernoulli_Bernoulli_mode"></a>

> <font size="3">mode()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.bernoulli.Bernoulli.mode](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.bernoulli.Bernoulli.mode)

**产品支持情况**：
<!-- end id1436 -->

<!-- npu="910b" id55 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id55 -->
<!-- npu="A3" id56 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id56 -->

<!-- npu="910b,A3" id1437 -->
</div>
<!-- end id1437 -->

<a class="method_anchor" id="torch_distributions_bernoulli_Bernoulli_param_shape"></a>

> <font size="3">param_shape()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.bernoulli.Bernoulli.param_shape](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.bernoulli.Bernoulli.param_shape)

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

<a class="method_anchor" id="torch_distributions_bernoulli_Bernoulli_probs"></a>

> <font size="3">probs()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.bernoulli.Bernoulli.probs](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.bernoulli.Bernoulli.probs)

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

</div>

<a class="method_anchor" id="torch_distributions_bernoulli_Bernoulli_sample"></a>

> <font size="3">sample()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.bernoulli.Bernoulli.sample](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.bernoulli.Bernoulli.sample)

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

<!-- npu="910b,A3" id1438 -->
<a class="method_anchor" id="torch_distributions_bernoulli_Bernoulli_support"></a>

> <font size="3">support()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.bernoulli.Bernoulli.support](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.bernoulli.Bernoulli.support)

**产品支持情况**：
<!-- end id1438 -->

<!-- npu="910b" id67 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id67 -->
<!-- npu="A3" id68 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id68 -->

<!-- npu="910b,A3" id1439 -->
</div>
<!-- end id1439 -->

<a class="method_anchor" id="torch_distributions_bernoulli_Bernoulli_variance"></a>

> <font size="3">variance()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.bernoulli.Bernoulli.variance](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.bernoulli.Bernoulli.variance)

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

</div>

</div>

## Beta

### <code><i>class</i></code> torch.distributions.beta.Beta

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.beta.Beta](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.beta.Beta)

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

<a class="method_anchor" id="torch_distributions_beta_Beta_arg_constraints"></a>

> <font size="3">arg_constraints()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.beta.Beta.arg_constraints](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.beta.Beta.arg_constraints)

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

</div>

<a class="method_anchor" id="torch_distributions_beta_Beta_concentration0"></a>

> <font size="3">concentration0()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.beta.Beta.concentration0](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.beta.Beta.concentration0)

**产品支持情况**：

<!-- npu="910b" id79 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id79 -->
<!-- npu="A3" id80 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id80 -->
<!-- npu="950" id81 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id81 -->

</div>

<a class="method_anchor" id="torch_distributions_beta_Beta_concentration1"></a>

> <font size="3">concentration1()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.beta.Beta.concentration1](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.beta.Beta.concentration1)

**产品支持情况**：

<!-- npu="910b" id82 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id82 -->
<!-- npu="A3" id83 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id83 -->
<!-- npu="950" id84 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id84 -->

</div>

<a class="method_anchor" id="torch_distributions_beta_Beta_entropy"></a>

> <font size="3">entropy()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.beta.Beta.entropy](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.beta.Beta.entropy)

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

<!-- npu="910b,A3" id1440 -->
<a class="method_anchor" id="torch_distributions_beta_Beta_expand"></a>

> <font size="3">expand()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.beta.Beta.expand](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.beta.Beta.expand)

**产品支持情况**：
<!-- end id1440 -->

<!-- npu="910b" id88 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id88 -->
<!-- npu="A3" id89 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id89 -->

<!-- npu="910b,A3" id1441 -->
</div>
<!-- end id1441 -->

<a class="method_anchor" id="torch_distributions_beta_Beta_has_rsample"></a>

> <font size="3">has_rsample()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.beta.Beta.has_rsample](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.beta.Beta.has_rsample)

**产品支持情况**：

<!-- npu="910b" id91 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id91 -->
<!-- npu="A3" id92 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id92 -->
<!-- npu="950" id93 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id93 -->

</div>

<a class="method_anchor" id="torch_distributions_beta_Beta_log_prob"></a>

> <font size="3">log_prob()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.beta.Beta.log_prob](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.beta.Beta.log_prob)

**产品支持情况**：

<!-- npu="910b" id94 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id94 -->
<!-- npu="A3" id95 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id95 -->
<!-- npu="950" id96 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id96 -->

</div>

<a class="method_anchor" id="torch_distributions_beta_Beta_mean"></a>

> <font size="3">mean()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.beta.Beta.mean](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.beta.Beta.mean)

**产品支持情况**：

<!-- npu="910b" id97 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id97 -->
<!-- npu="A3" id98 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id98 -->
<!-- npu="950" id99 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id99 -->

</div>

<a class="method_anchor" id="torch_distributions_beta_Beta_mode"></a>

> <font size="3">mode()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.beta.Beta.mode](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.beta.Beta.mode)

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

</div>

<a class="method_anchor" id="torch_distributions_beta_Beta_rsample"></a>

> <font size="3">rsample()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.beta.Beta.rsample](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.beta.Beta.rsample)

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

<a class="method_anchor" id="torch_distributions_beta_Beta_support"></a>

> <font size="3">support()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.beta.Beta.support](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.beta.Beta.support)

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

<a class="method_anchor" id="torch_distributions_beta_Beta_variance"></a>

> <font size="3">variance()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.beta.Beta.variance](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.beta.Beta.variance)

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

</div>

## Binomial

### <code><i>class</i></code> torch.distributions.binomial.Binomial

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.binomial.Binomial](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.binomial.Binomial)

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

**限制与说明**： 可能回退至CPU执行

<a class="method_anchor" id="torch_distributions_binomial_Binomial_arg_constraints"></a>

> <font size="3">arg_constraints()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.binomial.Binomial.arg_constraints](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.binomial.Binomial.arg_constraints)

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

<a class="method_anchor" id="torch_distributions_binomial_Binomial_entropy"></a>

> <font size="3">entropy()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.binomial.Binomial.entropy](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.binomial.Binomial.entropy)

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

<a class="method_anchor" id="torch_distributions_Binomial_enumerate_support"></a>

> <font size="3">enumerate_support()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.Binomial.enumerate\_support](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.binomial.Binomial.enumerate_support)

**产品支持情况**：

<!-- npu="910b" id1664 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1664 -->
<!-- npu="A3" id1665 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1665 -->
<!-- npu="950" id1666 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1666 -->

</div>

<a class="method_anchor" id="torch_distributions_binomial_Binomial_expand"></a>

> <font size="3">expand()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.binomial.Binomial.expand](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.binomial.Binomial.expand)

**产品支持情况**：

<!-- npu="910b" id121 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id121 -->
<!-- npu="A3" id122 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id122 -->
<!-- npu="950" id123 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id123 -->

</div>

<a class="method_anchor" id="torch_distributions_binomial_Binomial_has_enumerate_support"></a>

> <font size="3">has_enumerate_support()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.binomial.Binomial.has_enumerate_support](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.binomial.Binomial.has_enumerate_support)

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

</div>

<a class="method_anchor" id="torch_distributions_binomial_Binomial_log_prob"></a>

> <font size="3">log_prob()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.binomial.Binomial.log_prob](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.binomial.Binomial.log_prob)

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

**限制与说明**： 可能回退至CPU执行

</div>

<a class="method_anchor" id="torch_distributions_binomial_Binomial_logits"></a>

> <font size="3">logits()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.binomial.Binomial.logits](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.binomial.Binomial.logits)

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

<a class="method_anchor" id="torch_distributions_binomial_Binomial_mean"></a>

> <font size="3">mean()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.binomial.Binomial.mean](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.binomial.Binomial.mean)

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

<a class="method_anchor" id="torch_distributions_binomial_Binomial_mode"></a>

> <font size="3">mode()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.binomial.Binomial.mode](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.binomial.Binomial.mode)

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

<a class="method_anchor" id="torch_distributions_binomial_Binomial_param_shape"></a>

> <font size="3">param_shape()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.binomial.Binomial.param_shape](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.binomial.Binomial.param_shape)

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

<a class="method_anchor" id="torch_distributions_binomial_Binomial_probs"></a>

> <font size="3">probs()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.binomial.Binomial.probs](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.binomial.Binomial.probs)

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

<a class="method_anchor" id="torch_distributions_binomial_Binomial_sample"></a>

> <font size="3">sample()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.binomial.Binomial.sample](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.binomial.Binomial.sample)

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

</div>

<a class="method_anchor" id="torch_distributions_binomial_Binomial_support"></a>

> <font size="3">support()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.binomial.Binomial.support](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.binomial.Binomial.support)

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

<a class="method_anchor" id="torch_distributions_binomial_Binomial_variance"></a>

> <font size="3">variance()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.binomial.Binomial.variance](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.binomial.Binomial.variance)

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

</div>

## Categorical

### <code><i>class</i></code> torch.distributions.categorical.Categorical

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.categorical.Categorical](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.categorical.Categorical)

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

<a class="method_anchor" id="torch_distributions_categorical_Categorical_arg_constraints"></a>

> <font size="3">arg_constraints()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.categorical.Categorical.arg_constraints](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.categorical.Categorical.arg_constraints)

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

<a class="method_anchor" id="torch_distributions_categorical_Categorical_entropy"></a>

> <font size="3">entropy()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.categorical.Categorical.entropy](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.categorical.Categorical.entropy)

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

<a class="method_anchor" id="torch_distributions_categorical_Categorical_enumerate_support"></a>

> <font size="3">enumerate_support()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.categorical.Categorical.enumerate_support](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.categorical.Categorical.enumerate_support)

**产品支持情况**：

<!-- npu="910b" id1616 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1616 -->
<!-- npu="A3" id1617 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1617 -->
<!-- npu="950" id1618 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1618 -->

</div>

<a class="method_anchor" id="torch_distributions_categorical_Categorical_expand"></a>

> <font size="3">expand()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.categorical.Categorical.expand](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.categorical.Categorical.expand)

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

<a class="method_anchor" id="torch_distributions_categorical_Categorical_has_enumerate_support"></a>

> <font size="3">has_enumerate_support()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.categorical.Categorical.has_enumerate_support](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.categorical.Categorical.has_enumerate_support)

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

<a class="method_anchor" id="torch_distributions_categorical_Categorical_log_prob"></a>

> <font size="3">log_prob()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.categorical.Categorical.log_prob](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.categorical.Categorical.log_prob)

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

<a class="method_anchor" id="torch_distributions_categorical_Categorical_logits"></a>

> <font size="3">logits()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.categorical.Categorical.logits](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.categorical.Categorical.logits)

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

<a class="method_anchor" id="torch_distributions_categorical_Categorical_mean"></a>

> <font size="3">mean()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.categorical.Categorical.mean](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.categorical.Categorical.mean)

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

<a class="method_anchor" id="torch_distributions_categorical_Categorical_mode"></a>

> <font size="3">mode()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.categorical.Categorical.mode](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.categorical.Categorical.mode)

**产品支持情况**：

<!-- npu="910b" id178 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id178 -->
<!-- npu="A3" id179 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id179 -->
<!-- npu="950" id180 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id180 -->

</div>

<a class="method_anchor" id="torch_distributions_categorical_Categorical_param_shape"></a>

> <font size="3">param_shape()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.categorical.Categorical.param_shape](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.categorical.Categorical.param_shape)

**产品支持情况**：

<!-- npu="910b" id181 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id181 -->
<!-- npu="A3" id182 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id182 -->
<!-- npu="950" id183 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id183 -->

</div>

<a class="method_anchor" id="torch_distributions_categorical_Categorical_probs"></a>

> <font size="3">probs()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.categorical.Categorical.probs](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.categorical.Categorical.probs)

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

<!-- npu="910b,A3" id1442 -->
<a class="method_anchor" id="torch_distributions_categorical_Categorical_sample"></a>

> <font size="3">sample()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.categorical.Categorical.sample](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.categorical.Categorical.sample)

**产品支持情况**：
<!-- end id1442 -->

<!-- npu="910b" id187 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id187 -->
<!-- npu="A3" id188 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id188 -->

<!-- npu="910b,A3" id1443 -->
</div>
<!-- end id1443 -->

<a class="method_anchor" id="torch_distributions_categorical_Categorical_support"></a>

> <font size="3">support()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.categorical.Categorical.support](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.categorical.Categorical.support)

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

<a class="method_anchor" id="torch_distributions_categorical_Categorical_variance"></a>

> <font size="3">variance()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.categorical.Categorical.variance](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.categorical.Categorical.variance)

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

</div>

## Cauchy

### <code><i>class</i></code> torch.distributions.cauchy.Cauchy

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.cauchy.Cauchy](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.cauchy.Cauchy)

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

<a class="method_anchor" id="torch_distributions_cauchy_Cauchy_arg_constraints"></a>

> <font size="3">arg_constraints()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.cauchy.Cauchy.arg_constraints](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.cauchy.Cauchy.arg_constraints)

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

<a class="method_anchor" id="torch_distributions_cauchy_Cauchy_cdf"></a>

> <font size="3">cdf()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.cauchy.Cauchy.cdf](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.cauchy.Cauchy.cdf)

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

<a class="method_anchor" id="torch_distributions_cauchy_Cauchy_entropy"></a>

> <font size="3">entropy()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.cauchy.Cauchy.entropy](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.cauchy.Cauchy.entropy)

**产品支持情况**：

<!-- npu="910b" id205 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id205 -->
<!-- npu="A3" id206 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id206 -->
<!-- npu="950" id207 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id207 -->

</div>

<a class="method_anchor" id="torch_distributions_cauchy_Cauchy_expand"></a>

> <font size="3">expand()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.cauchy.Cauchy.expand](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.cauchy.Cauchy.expand)

**产品支持情况**：

<!-- npu="910b" id208 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id208 -->
<!-- npu="A3" id209 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id209 -->
<!-- npu="950" id210 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id210 -->

</div>

<a class="method_anchor" id="torch_distributions_cauchy_Cauchy_has_rsample"></a>

> <font size="3">has_rsample()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.cauchy.Cauchy.has_rsample](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.cauchy.Cauchy.has_rsample)

**产品支持情况**：

<!-- npu="910b" id211 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id211 -->
<!-- npu="A3" id212 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id212 -->
<!-- npu="950" id213 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id213 -->

</div>

<a class="method_anchor" id="torch_distributions_cauchy_Cauchy_icdf"></a>

> <font size="3">icdf()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.cauchy.Cauchy.icdf](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.cauchy.Cauchy.icdf)

**产品支持情况**：

<!-- npu="910b" id214 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id214 -->
<!-- npu="A3" id215 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id215 -->
<!-- npu="950" id216 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id216 -->

</div>

<a class="method_anchor" id="torch_distributions_cauchy_Cauchy_log_prob"></a>

> <font size="3">log_prob()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.cauchy.Cauchy.log_prob](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.cauchy.Cauchy.log_prob)

**产品支持情况**：

<!-- npu="910b" id217 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id217 -->
<!-- npu="A3" id218 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id218 -->
<!-- npu="950" id219 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id219 -->

**限制与说明**： 可能回退至CPU执行

</div>

<a class="method_anchor" id="torch_distributions_cauchy_Cauchy_mean"></a>

> <font size="3">mean()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.cauchy.Cauchy.mean](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.cauchy.Cauchy.mean)

**产品支持情况**：

<!-- npu="910b" id220 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id220 -->
<!-- npu="A3" id221 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id221 -->
<!-- npu="950" id222 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id222 -->

</div>

<a class="method_anchor" id="torch_distributions_cauchy_Cauchy_mode"></a>

> <font size="3">mode()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.cauchy.Cauchy.mode](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.cauchy.Cauchy.mode)

**产品支持情况**：

<!-- npu="910b" id223 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id223 -->
<!-- npu="A3" id224 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id224 -->
<!-- npu="950" id225 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id225 -->

</div>

<a class="method_anchor" id="torch_distributions_cauchy_Cauchy_rsample"></a>

> <font size="3">rsample()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.cauchy.Cauchy.rsample](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.cauchy.Cauchy.rsample)

**产品支持情况**：

<!-- npu="910b" id226 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id226 -->
<!-- npu="A3" id227 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id227 -->
<!-- npu="950" id228 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id228 -->

**限制与说明**： 可能回退至CPU执行

</div>

<!-- npu="910b,A3" id1444 -->
<a class="method_anchor" id="torch_distributions_cauchy_Cauchy_support"></a>

> <font size="3">support()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.cauchy.Cauchy.support](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.cauchy.Cauchy.support)

**产品支持情况**：
<!-- end id1444 -->

<!-- npu="910b" id229 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id229 -->
<!-- npu="A3" id230 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id230 -->

<!-- npu="910b,A3" id1445 -->
</div>
<!-- end id1445 -->

<!-- npu="910b,A3" id1446 -->
<a class="method_anchor" id="torch_distributions_cauchy_Cauchy_variance"></a>

> <font size="3">variance()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.cauchy.Cauchy.variance](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.cauchy.Cauchy.variance)

**产品支持情况**：
<!-- end id1446 -->

<!-- npu="910b" id232 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id232 -->
<!-- npu="A3" id233 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id233 -->

<!-- npu="910b,A3" id1447 -->
</div>
<!-- end id1447 -->

</div>

## Chi2

### <code><i>class</i></code> torch.distributions.chi2.Chi2

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.chi2.Chi2](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.chi2.Chi2)

**产品支持情况**：

<!-- npu="910b" id235 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id235 -->
<!-- npu="A3" id236 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id236 -->
<!-- npu="950" id237 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id237 -->

**限制与说明**： 可能回退至CPU执行

<a class="method_anchor" id="torch_distributions_chi2_Chi2_arg_constraints"></a>

> <font size="3">arg_constraints()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.chi2.Chi2.arg_constraints](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.chi2.Chi2.arg_constraints)

**产品支持情况**：

<!-- npu="910b" id238 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id238 -->
<!-- npu="A3" id239 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id239 -->
<!-- npu="950" id240 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id240 -->

</div>

<a class="method_anchor" id="torch_distributions_chi2_Chi2_df"></a>

> <font size="3">df()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.chi2.Chi2.df](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.chi2.Chi2.df)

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

<a class="method_anchor" id="torch_distributions_chi2_Chi2_expand"></a>

> <font size="3">expand()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.chi2.Chi2.expand](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.chi2.Chi2.expand)

**产品支持情况**：

<!-- npu="910b" id244 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id244 -->
<!-- npu="A3" id245 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id245 -->
<!-- npu="950" id246 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id246 -->

</div>

</div>

## ContinuousBernoulli

### <code><i>class</i></code> torch.distributions.continuous_bernoulli.ContinuousBernoulli

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.continuous_bernoulli.ContinuousBernoulli](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.continuous_bernoulli.ContinuousBernoulli)

**产品支持情况**：

<!-- npu="910b" id247 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id247 -->
<!-- npu="A3" id248 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id248 -->
<!-- npu="950" id249 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id249 -->

<a class="method_anchor" id="torch_distributions_continuous_bernoulli_ContinuousBernoulli_arg_constraints"></a>

> <font size="3">arg_constraints()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.continuous_bernoulli.ContinuousBernoulli.arg_constraints](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.continuous_bernoulli.ContinuousBernoulli.arg_constraints)

**产品支持情况**：

<!-- npu="910b" id250 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id250 -->
<!-- npu="A3" id251 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id251 -->
<!-- npu="950" id252 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id252 -->

</div>

<a class="method_anchor" id="torch_distributions_continuous_bernoulli_ContinuousBernoulli_cdf"></a>

> <font size="3">cdf()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.continuous_bernoulli.ContinuousBernoulli.cdf](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.continuous_bernoulli.ContinuousBernoulli.cdf)

**产品支持情况**：

<!-- npu="910b" id253 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id253 -->
<!-- npu="A3" id254 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id254 -->
<!-- npu="950" id255 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id255 -->

</div>

<a class="method_anchor" id="torch_distributions_continuous_bernoulli_ContinuousBernoulli_entropy"></a>

> <font size="3">entropy()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.continuous_bernoulli.ContinuousBernoulli.entropy](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.continuous_bernoulli.ContinuousBernoulli.entropy)

**产品支持情况**：

<!-- npu="910b" id256 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id256 -->
<!-- npu="A3" id257 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id257 -->
<!-- npu="950" id258 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id258 -->

</div>

<a class="method_anchor" id="torch_distributions_continuous_bernoulli_ContinuousBernoulli_expand"></a>

> <font size="3">expand()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.continuous_bernoulli.ContinuousBernoulli.expand](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.continuous_bernoulli.ContinuousBernoulli.expand)

**产品支持情况**：

<!-- npu="910b" id259 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id259 -->
<!-- npu="A3" id260 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id260 -->
<!-- npu="950" id261 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id261 -->

</div>

<a class="method_anchor" id="torch_distributions_continuous_bernoulli_ContinuousBernoulli_has_rsample"></a>

> <font size="3">has_rsample()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.continuous_bernoulli.ContinuousBernoulli.has_rsample](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.continuous_bernoulli.ContinuousBernoulli.has_rsample)

**产品支持情况**：

<!-- npu="910b" id262 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id262 -->
<!-- npu="A3" id263 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id263 -->
<!-- npu="950" id264 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id264 -->

</div>

<a class="method_anchor" id="torch_distributions_continuous_bernoulli_ContinuousBernoulli_icdf"></a>

> <font size="3">icdf()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.continuous_bernoulli.ContinuousBernoulli.icdf](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.continuous_bernoulli.ContinuousBernoulli.icdf)

**产品支持情况**：

<!-- npu="910b" id265 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id265 -->
<!-- npu="A3" id266 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id266 -->
<!-- npu="950" id267 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id267 -->

</div>

<a class="method_anchor" id="torch_distributions_continuous_bernoulli_ContinuousBernoulli_log_prob"></a>

> <font size="3">log_prob()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.continuous_bernoulli.ContinuousBernoulli.log_prob](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.continuous_bernoulli.ContinuousBernoulli.log_prob)

**产品支持情况**：

<!-- npu="910b" id268 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id268 -->
<!-- npu="A3" id269 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id269 -->
<!-- npu="950" id270 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id270 -->

</div>

<a class="method_anchor" id="torch_distributions_continuous_bernoulli_ContinuousBernoulli_logits"></a>

> <font size="3">logits()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.continuous_bernoulli.ContinuousBernoulli.logits](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.continuous_bernoulli.ContinuousBernoulli.logits)

**产品支持情况**：

<!-- npu="910b" id271 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id271 -->
<!-- npu="A3" id272 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id272 -->
<!-- npu="950" id273 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id273 -->

</div>

<a class="method_anchor" id="torch_distributions_continuous_bernoulli_ContinuousBernoulli_mean"></a>

> <font size="3">mean()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.continuous_bernoulli.ContinuousBernoulli.mean](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.continuous_bernoulli.ContinuousBernoulli.mean)

**产品支持情况**：

<!-- npu="910b" id274 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id274 -->
<!-- npu="A3" id275 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id275 -->
<!-- npu="950" id276 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id276 -->

</div>

<a class="method_anchor" id="torch_distributions_continuous_bernoulli_ContinuousBernoulli_param_shape"></a>

> <font size="3">param_shape()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.continuous_bernoulli.ContinuousBernoulli.param_shape](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.continuous_bernoulli.ContinuousBernoulli.param_shape)

**产品支持情况**：

<!-- npu="910b" id277 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id277 -->
<!-- npu="A3" id278 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id278 -->
<!-- npu="950" id279 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id279 -->

</div>

<a class="method_anchor" id="torch_distributions_continuous_bernoulli_ContinuousBernoulli_probs"></a>

> <font size="3">probs()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.continuous_bernoulli.ContinuousBernoulli.probs](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.continuous_bernoulli.ContinuousBernoulli.probs)

**产品支持情况**：

<!-- npu="910b" id280 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id280 -->
<!-- npu="A3" id281 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id281 -->
<!-- npu="950" id282 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id282 -->

</div>

<a class="method_anchor" id="torch_distributions_continuous_bernoulli_ContinuousBernoulli_rsample"></a>

> <font size="3">rsample()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.continuous_bernoulli.ContinuousBernoulli.rsample](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.continuous_bernoulli.ContinuousBernoulli.rsample)

**产品支持情况**：

<!-- npu="910b" id283 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id283 -->
<!-- npu="A3" id284 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id284 -->
<!-- npu="950" id285 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id285 -->

</div>

<a class="method_anchor" id="torch_distributions_continuous_bernoulli_ContinuousBernoulli_sample"></a>

> <font size="3">sample()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.continuous_bernoulli.ContinuousBernoulli.sample](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.continuous_bernoulli.ContinuousBernoulli.sample)

**产品支持情况**：

<!-- npu="910b" id286 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id286 -->
<!-- npu="A3" id287 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id287 -->
<!-- npu="950" id288 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id288 -->

</div>

<a class="method_anchor" id="torch_distributions_continuous_bernoulli_ContinuousBernoulli_stddev"></a>

> <font size="3">stddev()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.continuous_bernoulli.ContinuousBernoulli.stddev](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.continuous_bernoulli.ContinuousBernoulli.stddev)

**产品支持情况**：

<!-- npu="910b" id289 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id289 -->
<!-- npu="A3" id290 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id290 -->
<!-- npu="950" id291 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id291 -->

</div>

<a class="method_anchor" id="torch_distributions_continuous_bernoulli_ContinuousBernoulli_support"></a>

> <font size="3">support()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.continuous_bernoulli.ContinuousBernoulli.support](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.continuous_bernoulli.ContinuousBernoulli.support)

**产品支持情况**：

<!-- npu="910b" id292 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id292 -->
<!-- npu="A3" id293 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id293 -->
<!-- npu="950" id294 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id294 -->

</div>

<a class="method_anchor" id="torch_distributions_continuous_bernoulli_ContinuousBernoulli_variance"></a>

> <font size="3">variance()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.continuous_bernoulli.ContinuousBernoulli.variance](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.continuous_bernoulli.ContinuousBernoulli.variance)

**产品支持情况**：

<!-- npu="910b" id295 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id295 -->
<!-- npu="A3" id296 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id296 -->
<!-- npu="950" id297 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id297 -->

</div>

</div>

## Dirichlet

### <code><i>class</i></code> torch.distributions.dirichlet.Dirichlet

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.dirichlet.Dirichlet](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.dirichlet.Dirichlet)

**产品支持情况**：

<!-- npu="910b" id298 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id298 -->
<!-- npu="A3" id299 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id299 -->
<!-- npu="950" id300 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id300 -->

**限制与说明**： 可能回退至CPU执行

<a class="method_anchor" id="torch_distributions_dirichlet_Dirichlet_arg_constraints"></a>

> <font size="3">arg_constraints()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.dirichlet.Dirichlet.arg_constraints](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.dirichlet.Dirichlet.arg_constraints)

**产品支持情况**：

<!-- npu="910b" id301 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id301 -->
<!-- npu="A3" id302 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id302 -->
<!-- npu="950" id303 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id303 -->

</div>

<a class="method_anchor" id="torch_distributions_dirichlet_Dirichlet_entropy"></a>

> <font size="3">entropy()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.dirichlet.Dirichlet.entropy](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.dirichlet.Dirichlet.entropy)

**产品支持情况**：

<!-- npu="910b" id304 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id304 -->
<!-- npu="A3" id305 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id305 -->
<!-- npu="950" id306 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id306 -->

</div>

<a class="method_anchor" id="torch_distributions_dirichlet_Dirichlet_expand"></a>

> <font size="3">expand()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.dirichlet.Dirichlet.expand](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.dirichlet.Dirichlet.expand)

**产品支持情况**：

<!-- npu="910b" id307 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id307 -->
<!-- npu="A3" id308 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id308 -->
<!-- npu="950" id309 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id309 -->

</div>

<a class="method_anchor" id="torch_distributions_dirichlet_Dirichlet_has_rsample"></a>

> <font size="3">has_rsample()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.dirichlet.Dirichlet.has_rsample](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.dirichlet.Dirichlet.has_rsample)

**产品支持情况**：

<!-- npu="910b" id310 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id310 -->
<!-- npu="A3" id311 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id311 -->
<!-- npu="950" id312 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id312 -->

</div>

<a class="method_anchor" id="torch_distributions_dirichlet_Dirichlet_log_prob"></a>

> <font size="3">log_prob()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.dirichlet.Dirichlet.log_prob](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.dirichlet.Dirichlet.log_prob)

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

**限制与说明**： 可能回退至CPU执行

</div>

<a class="method_anchor" id="torch_distributions_dirichlet_Dirichlet_mean"></a>

> <font size="3">mean()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.dirichlet.Dirichlet.mean](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.dirichlet.Dirichlet.mean)

**产品支持情况**：

<!-- npu="910b" id316 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id316 -->
<!-- npu="A3" id317 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id317 -->
<!-- npu="950" id318 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id318 -->

</div>

<a class="method_anchor" id="torch_distributions_dirichlet_Dirichlet_mode"></a>

> <font size="3">mode()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.dirichlet.Dirichlet.mode](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.dirichlet.Dirichlet.mode)

**产品支持情况**：

<!-- npu="910b" id319 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id319 -->
<!-- npu="A3" id320 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id320 -->
<!-- npu="950" id321 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id321 -->

</div>

<a class="method_anchor" id="torch_distributions_dirichlet_Dirichlet_rsample"></a>

> <font size="3">rsample()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.dirichlet.Dirichlet.rsample](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.dirichlet.Dirichlet.rsample)

**产品支持情况**：

<!-- npu="910b" id322 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id322 -->
<!-- npu="A3" id323 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id323 -->
<!-- npu="950" id324 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id324 -->

**限制与说明**： 可能回退至CPU执行

</div>

<a class="method_anchor" id="torch_distributions_dirichlet_Dirichlet_support"></a>

> <font size="3">support()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.dirichlet.Dirichlet.support](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.dirichlet.Dirichlet.support)

**产品支持情况**：

<!-- npu="910b" id325 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id325 -->
<!-- npu="A3" id326 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id326 -->
<!-- npu="950" id327 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id327 -->

</div>

<a class="method_anchor" id="torch_distributions_dirichlet_Dirichlet_variance"></a>

> <font size="3">variance()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.dirichlet.Dirichlet.variance](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.dirichlet.Dirichlet.variance)

**产品支持情况**：

<!-- npu="910b" id328 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id328 -->
<!-- npu="A3" id329 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id329 -->
<!-- npu="950" id330 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id330 -->

</div>

</div>

## Exponential

### <code><i>class</i></code> torch.distributions.exponential.Exponential

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.exponential.Exponential](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.exponential.Exponential)

**产品支持情况**：

<!-- npu="910b" id331 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id331 -->
<!-- npu="A3" id332 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id332 -->
<!-- npu="950" id333 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id333 -->

<!-- npu="950" id1433 -->
**限制与说明**： 在<term>Ascend 950DT系列产品</term>上，随机数生成行为与GPU实现一致，生成结果与<term>Atlas A2训练系列产品</term>/<term>Atlas A3训练系列产品</term>不同。
<!-- end id1433 -->

<a class="method_anchor" id="torch_distributions_exponential_Exponential_arg_constraints"></a>

> <font size="3">arg_constraints()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.exponential.Exponential.arg_constraints](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.exponential.Exponential.arg_constraints)

**产品支持情况**：

<!-- npu="910b" id334 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id334 -->
<!-- npu="A3" id335 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id335 -->
<!-- npu="950" id336 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id336 -->

</div>

<a class="method_anchor" id="torch_distributions_exponential_Exponential_cdf"></a>

> <font size="3">cdf()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.exponential.Exponential.cdf](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.exponential.Exponential.cdf)

**产品支持情况**：

<!-- npu="910b" id337 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id337 -->
<!-- npu="A3" id338 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id338 -->
<!-- npu="950" id339 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id339 -->

</div>

<a class="method_anchor" id="torch_distributions_exponential_Exponential_entropy"></a>

> <font size="3">entropy()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.exponential.Exponential.entropy](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.exponential.Exponential.entropy)

**产品支持情况**：

<!-- npu="910b" id340 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id340 -->
<!-- npu="A3" id341 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id341 -->
<!-- npu="950" id342 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id342 -->

</div>

<a class="method_anchor" id="torch_distributions_exponential_Exponential_expand"></a>

> <font size="3">expand()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.exponential.Exponential.expand](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.exponential.Exponential.expand)

**产品支持情况**：

<!-- npu="910b" id343 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id343 -->
<!-- npu="A3" id344 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id344 -->
<!-- npu="950" id345 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id345 -->

</div>

<a class="method_anchor" id="torch_distributions_exponential_Exponential_has_rsample"></a>

> <font size="3">has_rsample()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.exponential.Exponential.has_rsample](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.exponential.Exponential.has_rsample)

**产品支持情况**：

<!-- npu="910b" id346 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id346 -->
<!-- npu="A3" id347 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id347 -->
<!-- npu="950" id348 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id348 -->

</div>

<a class="method_anchor" id="torch_distributions_exponential_Exponential_icdf"></a>

> <font size="3">icdf()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.exponential.Exponential.icdf](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.exponential.Exponential.icdf)

**产品支持情况**：

<!-- npu="910b" id349 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id349 -->
<!-- npu="A3" id350 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id350 -->
<!-- npu="950" id351 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id351 -->

</div>

<a class="method_anchor" id="torch_distributions_exponential_Exponential_log_prob"></a>

> <font size="3">log_prob()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.exponential.Exponential.log_prob](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.exponential.Exponential.log_prob)

**产品支持情况**：

<!-- npu="910b" id352 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id352 -->
<!-- npu="A3" id353 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id353 -->
<!-- npu="950" id354 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id354 -->

</div>

<a class="method_anchor" id="torch_distributions_exponential_Exponential_mean"></a>

> <font size="3">mean()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.exponential.Exponential.mean](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.exponential.Exponential.mean)

**产品支持情况**：

<!-- npu="910b" id355 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id355 -->
<!-- npu="A3" id356 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id356 -->
<!-- npu="950" id357 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id357 -->

</div>

<a class="method_anchor" id="torch_distributions_exponential_Exponential_mode"></a>

> <font size="3">mode()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.exponential.Exponential.mode](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.exponential.Exponential.mode)

**产品支持情况**：

<!-- npu="910b" id358 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id358 -->
<!-- npu="A3" id359 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id359 -->
<!-- npu="950" id360 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id360 -->

</div>

<a class="method_anchor" id="torch_distributions_exponential_Exponential_rsample"></a>

> <font size="3">rsample()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.exponential.Exponential.rsample](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.exponential.Exponential.rsample)

**产品支持情况**：

<!-- npu="910b" id361 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id361 -->
<!-- npu="A3" id362 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id362 -->
<!-- npu="950" id363 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id363 -->

</div>

<a class="method_anchor" id="torch_distributions_exponential_Exponential_stddev"></a>

> <font size="3">stddev()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.exponential.Exponential.stddev](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.exponential.Exponential.stddev)

**产品支持情况**：

<!-- npu="910b" id364 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id364 -->
<!-- npu="A3" id365 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id365 -->
<!-- npu="950" id366 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id366 -->

</div>

<a class="method_anchor" id="torch_distributions_exponential_Exponential_support"></a>

> <font size="3">support()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.exponential.Exponential.support](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.exponential.Exponential.support)

**产品支持情况**：

<!-- npu="910b" id367 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id367 -->
<!-- npu="A3" id368 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id368 -->
<!-- npu="950" id369 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id369 -->

</div>

<a class="method_anchor" id="torch_distributions_exponential_Exponential_variance"></a>

> <font size="3">variance()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.exponential.Exponential.variance](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.exponential.Exponential.variance)

**产品支持情况**：

<!-- npu="910b" id370 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id370 -->
<!-- npu="A3" id371 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id371 -->
<!-- npu="950" id372 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id372 -->

</div>

</div>

## FisherSnedecor

### <code><i>class</i></code> torch.distributions.fishersnedecor.FisherSnedecor

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.fishersnedecor.FisherSnedecor](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.fishersnedecor.FisherSnedecor)

**产品支持情况**：

<!-- npu="910b" id373 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id373 -->
<!-- npu="A3" id374 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id374 -->
<!-- npu="950" id375 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id375 -->

**限制与说明**： 可能回退至CPU执行

<a class="method_anchor" id="torch_distributions_fishersnedecor_FisherSnedecor_arg_constraints"></a>

> <font size="3">arg_constraints()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.fishersnedecor.FisherSnedecor.arg_constraints](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.fishersnedecor.FisherSnedecor.arg_constraints)

**产品支持情况**：

<!-- npu="910b" id376 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id376 -->
<!-- npu="A3" id377 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id377 -->
<!-- npu="950" id378 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id378 -->

</div>

<a class="method_anchor" id="torch_distributions_fishersnedecor_FisherSnedecor_expand"></a>

> <font size="3">expand()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.fishersnedecor.FisherSnedecor.expand](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.fishersnedecor.FisherSnedecor.expand)

**产品支持情况**：

<!-- npu="910b" id379 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id379 -->
<!-- npu="A3" id380 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id380 -->
<!-- npu="950" id381 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id381 -->

</div>

<a class="method_anchor" id="torch_distributions_fishersnedecor_FisherSnedecor_has_rsample"></a>

> <font size="3">has_rsample()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.fishersnedecor.FisherSnedecor.has_rsample](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.fishersnedecor.FisherSnedecor.has_rsample)

**产品支持情况**：

<!-- npu="910b" id382 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id382 -->
<!-- npu="A3" id383 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id383 -->
<!-- npu="950" id384 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id384 -->

</div>

<a class="method_anchor" id="torch_distributions_fishersnedecor_FisherSnedecor_log_prob"></a>

> <font size="3">log_prob()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.fishersnedecor.FisherSnedecor.log_prob](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.fishersnedecor.FisherSnedecor.log_prob)

**产品支持情况**：

<!-- npu="910b" id385 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id385 -->
<!-- npu="A3" id386 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id386 -->
<!-- npu="950" id387 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id387 -->

</div>

<!-- npu="910b,A3" id1448 -->
<a class="method_anchor" id="torch_distributions_fishersnedecor_FisherSnedecor_mean"></a>

> <font size="3">mean()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.fishersnedecor.FisherSnedecor.mean](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.fishersnedecor.FisherSnedecor.mean)

**产品支持情况**：
<!-- end id1448 -->

<!-- npu="910b" id388 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id388 -->
<!-- npu="A3" id389 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id389 -->

<!-- npu="910b,A3" id1449 -->
</div>
<!-- end id1449 -->

<!-- npu="910b,A3" id1450 -->
<a class="method_anchor" id="torch_distributions_fishersnedecor_FisherSnedecor_mode"></a>

> <font size="3">mode()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.fishersnedecor.FisherSnedecor.mode](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.fishersnedecor.FisherSnedecor.mode)

**产品支持情况**：
<!-- end id1450 -->

<!-- npu="910b" id391 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id391 -->
<!-- npu="A3" id392 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id392 -->

<!-- npu="910b,A3" id1451 -->
</div>
<!-- end id1451 -->

<a class="method_anchor" id="torch_distributions_fishersnedecor_FisherSnedecor_rsample"></a>

> <font size="3">rsample()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.fishersnedecor.FisherSnedecor.rsample](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.fishersnedecor.FisherSnedecor.rsample)

**产品支持情况**：

<!-- npu="910b" id394 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id394 -->
<!-- npu="A3" id395 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id395 -->
<!-- npu="950" id396 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id396 -->

</div>

<a class="method_anchor" id="torch_distributions_fishersnedecor_FisherSnedecor_support"></a>

> <font size="3">support()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.fishersnedecor.FisherSnedecor.support](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.fishersnedecor.FisherSnedecor.support)

**产品支持情况**：

<!-- npu="910b" id397 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id397 -->
<!-- npu="A3" id398 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id398 -->
<!-- npu="950" id399 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id399 -->

</div>

<a class="method_anchor" id="torch_distributions_fishersnedecor_FisherSnedecor_variance"></a>

> <font size="3">variance()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.fishersnedecor.FisherSnedecor.variance](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.fishersnedecor.FisherSnedecor.variance)

**产品支持情况**：

<!-- npu="910b" id400 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id400 -->
<!-- npu="A3" id401 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id401 -->
<!-- npu="950" id402 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id402 -->

</div>

</div>

## Gamma

### <code><i>class</i></code> torch.distributions.gamma.Gamma

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.gamma.Gamma](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.gamma.Gamma)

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

**限制与说明**： 可能回退至CPU执行

<!-- npu="910b,A3" id1452 -->
<a class="method_anchor" id="torch_distributions_gamma_Gamma_arg_constraints"></a>

> <font size="3">arg_constraints()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.gamma.Gamma.arg_constraints](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.gamma.Gamma.arg_constraints)

**产品支持情况**：
<!-- end id1452 -->

<!-- npu="910b" id406 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id406 -->
<!-- npu="A3" id407 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id407 -->

<!-- npu="910b,A3" id1453 -->
</div>
<!-- end id1453 -->

<a class="method_anchor" id="torch_distributions_gamma_Gamma_cdf"></a>

> <font size="3">cdf()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.gamma.Gamma.cdf](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.gamma.Gamma.cdf)

**产品支持情况**：

<!-- npu="910b" id409 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id409 -->
<!-- npu="A3" id410 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id410 -->
<!-- npu="950" id411 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id411 -->

**限制与说明**： 可能回退至CPU执行

</div>

<a class="method_anchor" id="torch_distributions_gamma_Gamma_entropy"></a>

> <font size="3">entropy()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.gamma.Gamma.entropy](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.gamma.Gamma.entropy)

**产品支持情况**：

<!-- npu="910b" id412 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id412 -->
<!-- npu="A3" id413 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id413 -->
<!-- npu="950" id414 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id414 -->

</div>

<!-- npu="910b,A3" id1454 -->
<a class="method_anchor" id="torch_distributions_gamma_Gamma_expand"></a>

> <font size="3">expand()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.gamma.Gamma.expand](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.gamma.Gamma.expand)

**产品支持情况**：
<!-- end id1454 -->

<!-- npu="910b" id415 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id415 -->
<!-- npu="A3" id416 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id416 -->

<!-- npu="910b,A3" id1455 -->
</div>
<!-- end id1455 -->

<a class="method_anchor" id="torch_distributions_gamma_Gamma_has_rsample"></a>

> <font size="3">has_rsample()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.gamma.Gamma.has_rsample](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.gamma.Gamma.has_rsample)

**产品支持情况**：

<!-- npu="910b" id418 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id418 -->
<!-- npu="A3" id419 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id419 -->
<!-- npu="950" id420 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id420 -->

</div>

<a class="method_anchor" id="torch_distributions_gamma_Gamma_log_prob"></a>

> <font size="3">log_prob()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.gamma.Gamma.log_prob](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.gamma.Gamma.log_prob)

**产品支持情况**：

<!-- npu="910b" id421 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id421 -->
<!-- npu="A3" id422 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id422 -->
<!-- npu="950" id423 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id423 -->

**限制与说明**： 可能回退至CPU执行

</div>

<a class="method_anchor" id="torch_distributions_gamma_Gamma_mean"></a>

> <font size="3">mean()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.gamma.Gamma.mean](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.gamma.Gamma.mean)

**产品支持情况**：

<!-- npu="910b" id424 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id424 -->
<!-- npu="A3" id425 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id425 -->
<!-- npu="950" id426 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id426 -->

</div>

<a class="method_anchor" id="torch_distributions_gamma_Gamma_mode"></a>

> <font size="3">mode()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.gamma.Gamma.mode](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.gamma.Gamma.mode)

**产品支持情况**：

<!-- npu="910b" id427 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id427 -->
<!-- npu="A3" id428 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id428 -->
<!-- npu="950" id429 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id429 -->

</div>

<!-- npu="910b,A3" id1456 -->
<a class="method_anchor" id="torch_distributions_gamma_Gamma_rsample"></a>

> <font size="3">rsample()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.gamma.Gamma.rsample](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.gamma.Gamma.rsample)

**产品支持情况**：
<!-- end id1456 -->

<!-- npu="910b" id430 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id430 -->
<!-- npu="A3" id431 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id431 -->

<!-- npu="910b,A3" id1457 -->
</div>
<!-- end id1457 -->

<a class="method_anchor" id="torch_distributions_gamma_Gamma_support"></a>

> <font size="3">support()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.gamma.Gamma.support](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.gamma.Gamma.support)

**产品支持情况**：

<!-- npu="910b" id433 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id433 -->
<!-- npu="A3" id434 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id434 -->
<!-- npu="950" id435 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id435 -->

</div>

<a class="method_anchor" id="torch_distributions_gamma_Gamma_variance"></a>

> <font size="3">variance()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.gamma.Gamma.variance](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.gamma.Gamma.variance)

**产品支持情况**：

<!-- npu="910b" id436 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id436 -->
<!-- npu="A3" id437 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id437 -->
<!-- npu="950" id438 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id438 -->

</div>

</div>

## Geometric

### <code><i>class</i></code> torch.distributions.geometric.Geometric

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.geometric.Geometric](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.geometric.Geometric)

**产品支持情况**：

<!-- npu="910b" id439 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id439 -->
<!-- npu="A3" id440 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id440 -->
<!-- npu="950" id441 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id441 -->

<!-- npu="910b,A3" id1458 -->
<a class="method_anchor" id="torch_distributions_geometric_Geometric_arg_constraints"></a>

> <font size="3">arg_constraints()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.geometric.Geometric.arg_constraints](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.geometric.Geometric.arg_constraints)

**产品支持情况**：
<!-- end id1458 -->

<!-- npu="910b" id442 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id442 -->
<!-- npu="A3" id443 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id443 -->

<!-- npu="910b,A3" id1459 -->
</div>
<!-- end id1459 -->

<a class="method_anchor" id="torch_distributions_geometric_Geometric_entropy"></a>

> <font size="3">entropy()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.geometric.Geometric.entropy](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.geometric.Geometric.entropy)

**产品支持情况**：

<!-- npu="910b" id445 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id445 -->
<!-- npu="A3" id446 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id446 -->
<!-- npu="950" id447 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id447 -->

</div>

<a class="method_anchor" id="torch_distributions_geometric_Geometric_expand"></a>

> <font size="3">expand()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.geometric.Geometric.expand](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.geometric.Geometric.expand)

**产品支持情况**：

<!-- npu="910b" id448 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id448 -->
<!-- npu="A3" id449 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id449 -->
<!-- npu="950" id450 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id450 -->

</div>

<!-- npu="910b,A3" id1460 -->
<a class="method_anchor" id="torch_distributions_geometric_Geometric_log_prob"></a>

> <font size="3">log_prob()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.geometric.Geometric.log_prob](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.geometric.Geometric.log_prob)

**产品支持情况**：
<!-- end id1460 -->

<!-- npu="910b" id451 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id451 -->
<!-- npu="A3" id452 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id452 -->

<!-- npu="910b,A3" id1461 -->
</div>
<!-- end id1461 -->

<a class="method_anchor" id="torch_distributions_geometric_Geometric_logits"></a>

> <font size="3">logits()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.geometric.Geometric.logits](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.geometric.Geometric.logits)

**产品支持情况**：

<!-- npu="910b" id454 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id454 -->
<!-- npu="A3" id455 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id455 -->
<!-- npu="950" id456 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id456 -->

</div>

<a class="method_anchor" id="torch_distributions_geometric_Geometric_mean"></a>

> <font size="3">mean()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.geometric.Geometric.mean](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.geometric.Geometric.mean)

**产品支持情况**：

<!-- npu="910b" id457 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id457 -->
<!-- npu="A3" id458 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id458 -->
<!-- npu="950" id459 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id459 -->

</div>

<a class="method_anchor" id="torch_distributions_geometric_Geometric_mode"></a>

> <font size="3">mode()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.geometric.Geometric.mode](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.geometric.Geometric.mode)

**产品支持情况**：

<!-- npu="910b" id460 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id460 -->
<!-- npu="A3" id461 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id461 -->
<!-- npu="950" id462 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id462 -->

</div>

<a class="method_anchor" id="torch_distributions_geometric_Geometric_probs"></a>

> <font size="3">probs()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.geometric.Geometric.probs](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.geometric.Geometric.probs)

**产品支持情况**：

<!-- npu="910b" id463 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id463 -->
<!-- npu="A3" id464 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id464 -->
<!-- npu="950" id465 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id465 -->

</div>

<a class="method_anchor" id="torch_distributions_geometric_Geometric_sample"></a>

> <font size="3">sample()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.geometric.Geometric.sample](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.geometric.Geometric.sample)

**产品支持情况**：

<!-- npu="910b" id466 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id466 -->
<!-- npu="A3" id467 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id467 -->
<!-- npu="950" id468 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id468 -->

</div>

<a class="method_anchor" id="torch_distributions_geometric_Geometric_support"></a>

> <font size="3">support()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.geometric.Geometric.support](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.geometric.Geometric.support)

**产品支持情况**：

<!-- npu="910b" id469 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id469 -->
<!-- npu="A3" id470 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id470 -->
<!-- npu="950" id471 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id471 -->

</div>

<a class="method_anchor" id="torch_distributions_geometric_Geometric_variance"></a>

> <font size="3">variance()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.geometric.Geometric.variance](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.geometric.Geometric.variance)

**产品支持情况**：

<!-- npu="910b" id472 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id472 -->
<!-- npu="A3" id473 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id473 -->
<!-- npu="950" id474 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id474 -->

</div>

</div>

## Gumbel

### <code><i>class</i></code> torch.distributions.gumbel.Gumbel

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.gumbel.Gumbel](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.gumbel.Gumbel)

**产品支持情况**：

<!-- npu="910b" id475 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id475 -->
<!-- npu="A3" id476 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id476 -->
<!-- npu="950" id477 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id477 -->

<a class="method_anchor" id="torch_distributions_gumbel_Gumbel_arg_constraints"></a>

> <font size="3">arg_constraints()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.gumbel.Gumbel.arg_constraints](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.gumbel.Gumbel.arg_constraints)

**产品支持情况**：

<!-- npu="910b" id478 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id478 -->
<!-- npu="A3" id479 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id479 -->
<!-- npu="950" id480 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id480 -->

</div>

<a class="method_anchor" id="torch_distributions_gumbel_Gumbel_entropy"></a>

> <font size="3">entropy()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.gumbel.Gumbel.entropy](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.gumbel.Gumbel.entropy)

**产品支持情况**：

<!-- npu="910b" id481 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id481 -->
<!-- npu="A3" id482 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id482 -->
<!-- npu="950" id483 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id483 -->

</div>

<!-- npu="910b,A3" id1462 -->
<a class="method_anchor" id="torch_distributions_gumbel_Gumbel_expand"></a>

> <font size="3">expand()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.gumbel.Gumbel.expand](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.gumbel.Gumbel.expand)

**产品支持情况**：
<!-- end id1462 -->

<!-- npu="910b" id484 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id484 -->
<!-- npu="A3" id485 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id485 -->

<!-- npu="910b,A3" id1463 -->
</div>
<!-- end id1463 -->

<a class="method_anchor" id="torch_distributions_gumbel_Gumbel_log_prob"></a>

> <font size="3">log_prob()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.gumbel.Gumbel.log_prob](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.gumbel.Gumbel.log_prob)

**产品支持情况**：

<!-- npu="910b" id487 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id487 -->
<!-- npu="A3" id488 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id488 -->
<!-- npu="950" id489 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id489 -->

</div>

<a class="method_anchor" id="torch_distributions_gumbel_Gumbel_mean"></a>

> <font size="3">mean()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.gumbel.Gumbel.mean](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.gumbel.Gumbel.mean)

**产品支持情况**：

<!-- npu="910b" id490 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id490 -->
<!-- npu="A3" id491 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id491 -->
<!-- npu="950" id492 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id492 -->

</div>

<a class="method_anchor" id="torch_distributions_gumbel_Gumbel_mode"></a>

> <font size="3">mode()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.gumbel.Gumbel.mode](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.gumbel.Gumbel.mode)

**产品支持情况**：

<!-- npu="910b" id493 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id493 -->
<!-- npu="A3" id494 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id494 -->
<!-- npu="950" id495 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id495 -->

</div>

<a class="method_anchor" id="torch_distributions_gumbel_Gumbel_stddev"></a>

> <font size="3">stddev()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.gumbel.Gumbel.stddev](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.gumbel.Gumbel.stddev)

**产品支持情况**：

<!-- npu="910b" id496 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id496 -->
<!-- npu="A3" id497 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id497 -->
<!-- npu="950" id498 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id498 -->

</div>

<a class="method_anchor" id="torch_distributions_gumbel_Gumbel_support"></a>

> <font size="3">support()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.gumbel.Gumbel.support](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.gumbel.Gumbel.support)

**产品支持情况**：

<!-- npu="910b" id499 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id499 -->
<!-- npu="A3" id500 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id500 -->
<!-- npu="950" id501 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id501 -->

</div>

<a class="method_anchor" id="torch_distributions_gumbel_Gumbel_variance"></a>

> <font size="3">variance()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.gumbel.Gumbel.variance](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.gumbel.Gumbel.variance)

**产品支持情况**：

<!-- npu="910b" id502 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id502 -->
<!-- npu="A3" id503 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id503 -->
<!-- npu="950" id504 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id504 -->

</div>

</div>

## HalfCauchy

### <code><i>class</i></code> torch.distributions.half_cauchy.HalfCauchy

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.half_cauchy.HalfCauchy](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.half_cauchy.HalfCauchy)

**产品支持情况**：

<!-- npu="910b" id505 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id505 -->
<!-- npu="A3" id506 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id506 -->
<!-- npu="950" id507 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id507 -->

**限制与说明**： 可能回退至CPU执行

<a class="method_anchor" id="torch_distributions_half_cauchy_HalfCauchy_arg_constraints"></a>

> <font size="3">arg_constraints()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.half_cauchy.HalfCauchy.arg_constraints](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.half_cauchy.HalfCauchy.arg_constraints)

**产品支持情况**：

<!-- npu="910b" id508 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id508 -->
<!-- npu="A3" id509 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id509 -->
<!-- npu="950" id510 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id510 -->

</div>

<a class="method_anchor" id="torch_distributions_half_cauchy_HalfCauchy_cdf"></a>

> <font size="3">cdf()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.half_cauchy.HalfCauchy.cdf](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.half_cauchy.HalfCauchy.cdf)

**产品支持情况**：

<!-- npu="910b" id511 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id511 -->
<!-- npu="A3" id512 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id512 -->
<!-- npu="950" id513 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id513 -->

</div>

<a class="method_anchor" id="torch_distributions_half_cauchy_HalfCauchy_entropy"></a>

> <font size="3">entropy()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.half_cauchy.HalfCauchy.entropy](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.half_cauchy.HalfCauchy.entropy)

**产品支持情况**：

<!-- npu="910b" id514 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id514 -->
<!-- npu="A3" id515 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id515 -->
<!-- npu="950" id516 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id516 -->

</div>

<!-- npu="910b,A3" id1464 -->
<a class="method_anchor" id="torch_distributions_half_cauchy_HalfCauchy_expand"></a>

> <font size="3">expand()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.half_cauchy.HalfCauchy.expand](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.half_cauchy.HalfCauchy.expand)

**产品支持情况**：
<!-- end id1464 -->

<!-- npu="910b" id517 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id517 -->
<!-- npu="A3" id518 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id518 -->

<!-- npu="910b,A3" id1465 -->
</div>
<!-- end id1465 -->

<a class="method_anchor" id="torch_distributions_half_cauchy_HalfCauchy_has_rsample"></a>

> <font size="3">has_rsample()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.half_cauchy.HalfCauchy.has_rsample](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.half_cauchy.HalfCauchy.has_rsample)

**产品支持情况**：

<!-- npu="910b" id520 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id520 -->
<!-- npu="A3" id521 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id521 -->
<!-- npu="950" id522 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id522 -->

</div>

<a class="method_anchor" id="torch_distributions_half_cauchy_HalfCauchy_icdf"></a>

> <font size="3">icdf()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.half_cauchy.HalfCauchy.icdf](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.half_cauchy.HalfCauchy.icdf)

**产品支持情况**：

<!-- npu="910b" id523 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id523 -->
<!-- npu="A3" id524 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id524 -->
<!-- npu="950" id525 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id525 -->

</div>

<a class="method_anchor" id="torch_distributions_half_cauchy_HalfCauchy_log_prob"></a>

> <font size="3">log_prob()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.half_cauchy.HalfCauchy.log_prob](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.half_cauchy.HalfCauchy.log_prob)

**产品支持情况**：

<!-- npu="910b" id526 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id526 -->
<!-- npu="A3" id527 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id527 -->
<!-- npu="950" id528 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id528 -->

</div>

<a class="method_anchor" id="torch_distributions_half_cauchy_HalfCauchy_mean"></a>

> <font size="3">mean()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.half_cauchy.HalfCauchy.mean](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.half_cauchy.HalfCauchy.mean)

**产品支持情况**：

<!-- npu="910b" id529 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id529 -->
<!-- npu="A3" id530 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id530 -->
<!-- npu="950" id531 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id531 -->

</div>

<a class="method_anchor" id="torch_distributions_half_cauchy_HalfCauchy_mode"></a>

> <font size="3">mode()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.half_cauchy.HalfCauchy.mode](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.half_cauchy.HalfCauchy.mode)

**产品支持情况**：

<!-- npu="910b" id532 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id532 -->
<!-- npu="A3" id533 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id533 -->
<!-- npu="950" id534 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id534 -->

</div>

<a class="method_anchor" id="torch_distributions_half_cauchy_HalfCauchy_scale"></a>

> <font size="3">scale()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.half_cauchy.HalfCauchy.scale](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.half_cauchy.HalfCauchy.scale)

**产品支持情况**：

<!-- npu="910b" id535 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id535 -->
<!-- npu="A3" id536 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id536 -->
<!-- npu="950" id537 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id537 -->

</div>

<a class="method_anchor" id="torch_distributions_half_cauchy_HalfCauchy_support"></a>

> <font size="3">support()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.half_cauchy.HalfCauchy.support](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.half_cauchy.HalfCauchy.support)

**产品支持情况**：

<!-- npu="910b" id538 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id538 -->
<!-- npu="A3" id539 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id539 -->
<!-- npu="950" id540 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id540 -->

</div>

<a class="method_anchor" id="torch_distributions_half_cauchy_HalfCauchy_variance"></a>

> <font size="3">variance()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.half_cauchy.HalfCauchy.variance](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.half_cauchy.HalfCauchy.variance)

**产品支持情况**：

<!-- npu="910b" id541 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id541 -->
<!-- npu="A3" id542 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id542 -->
<!-- npu="950" id543 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id543 -->

</div>

</div>

## HalfNormal

### <code><i>class</i></code> torch.distributions.half_normal.HalfNormal

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.half_normal.HalfNormal](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.half_normal.HalfNormal)

**产品支持情况**：

<!-- npu="910b" id544 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id544 -->
<!-- npu="A3" id545 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id545 -->
<!-- npu="950" id546 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id546 -->

**限制与说明**： 可能回退至CPU执行

<a class="method_anchor" id="torch_distributions_half_normal_HalfNormal_arg_constraints"></a>

> <font size="3">arg_constraints()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.half_normal.HalfNormal.arg_constraints](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.half_normal.HalfNormal.arg_constraints)

**产品支持情况**：

<!-- npu="910b" id547 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id547 -->
<!-- npu="A3" id548 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id548 -->
<!-- npu="950" id549 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id549 -->

</div>

<a class="method_anchor" id="torch_distributions_half_normal_HalfNormal_cdf"></a>

> <font size="3">cdf()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.half_normal.HalfNormal.cdf](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.half_normal.HalfNormal.cdf)

**产品支持情况**：

<!-- npu="910b" id550 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id550 -->
<!-- npu="A3" id551 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id551 -->
<!-- npu="950" id552 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id552 -->

</div>

<a class="method_anchor" id="torch_distributions_half_normal_HalfNormal_entropy"></a>

> <font size="3">entropy()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.half_normal.HalfNormal.entropy](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.half_normal.HalfNormal.entropy)

**产品支持情况**：

<!-- npu="910b" id553 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id553 -->
<!-- npu="A3" id554 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id554 -->
<!-- npu="950" id555 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id555 -->

</div>

<a class="method_anchor" id="torch_distributions_half_normal_HalfNormal_expand"></a>

> <font size="3">expand()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.half_normal.HalfNormal.expand](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.half_normal.HalfNormal.expand)

**产品支持情况**：

<!-- npu="910b" id556 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id556 -->
<!-- npu="A3" id557 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id557 -->
<!-- npu="950" id558 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id558 -->

</div>

<a class="method_anchor" id="torch_distributions_half_normal_HalfNormal_has_rsample"></a>

> <font size="3">has_rsample()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.half_normal.HalfNormal.has_rsample](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.half_normal.HalfNormal.has_rsample)

**产品支持情况**：

<!-- npu="910b" id559 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id559 -->
<!-- npu="A3" id560 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id560 -->
<!-- npu="950" id561 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id561 -->

</div>

<a class="method_anchor" id="torch_distributions_half_normal_HalfNormal_icdf"></a>

> <font size="3">icdf()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.half_normal.HalfNormal.icdf](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.half_normal.HalfNormal.icdf)

**产品支持情况**：

<!-- npu="910b" id562 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id562 -->
<!-- npu="A3" id563 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id563 -->
<!-- npu="950" id564 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id564 -->

</div>

<a class="method_anchor" id="torch_distributions_half_normal_HalfNormal_log_prob"></a>

> <font size="3">log_prob()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.half_normal.HalfNormal.log_prob](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.half_normal.HalfNormal.log_prob)

**产品支持情况**：

<!-- npu="910b" id565 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id565 -->
<!-- npu="A3" id566 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id566 -->
<!-- npu="950" id567 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id567 -->

</div>

<a class="method_anchor" id="torch_distributions_half_normal_HalfNormal_mean"></a>

> <font size="3">mean()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.half_normal.HalfNormal.mean](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.half_normal.HalfNormal.mean)

**产品支持情况**：

<!-- npu="910b" id568 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id568 -->
<!-- npu="A3" id569 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id569 -->
<!-- npu="950" id570 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id570 -->

</div>

<a class="method_anchor" id="torch_distributions_half_normal_HalfNormal_mode"></a>

> <font size="3">mode()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.half_normal.HalfNormal.mode](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.half_normal.HalfNormal.mode)

**产品支持情况**：

<!-- npu="910b" id571 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id571 -->
<!-- npu="A3" id572 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id572 -->
<!-- npu="950" id573 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id573 -->

</div>

<a class="method_anchor" id="torch_distributions_half_normal_HalfNormal_scale"></a>

> <font size="3">scale()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.half_normal.HalfNormal.scale](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.half_normal.HalfNormal.scale)

**产品支持情况**：

<!-- npu="910b" id574 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id574 -->
<!-- npu="A3" id575 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id575 -->
<!-- npu="950" id576 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id576 -->

</div>

<a class="method_anchor" id="torch_distributions_half_normal_HalfNormal_support"></a>

> <font size="3">support()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.half_normal.HalfNormal.support](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.half_normal.HalfNormal.support)

**产品支持情况**：

<!-- npu="910b" id577 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id577 -->
<!-- npu="A3" id578 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id578 -->
<!-- npu="950" id579 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id579 -->

</div>

<!-- npu="910b,A3" id1466 -->
<a class="method_anchor" id="torch_distributions_half_normal_HalfNormal_variance"></a>

> <font size="3">variance()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.half_normal.HalfNormal.variance](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.half_normal.HalfNormal.variance)

**产品支持情况**：
<!-- end id1466 -->

<!-- npu="910b" id580 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id580 -->
<!-- npu="A3" id581 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id581 -->

<!-- npu="910b,A3" id1467 -->
</div>
<!-- end id1467 -->

</div>

## Independent

### <code><i>class</i></code> torch.distributions.independent.Independent

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.independent.Independent](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.independent.Independent)

**产品支持情况**：

<!-- npu="910b" id583 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id583 -->
<!-- npu="A3" id584 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id584 -->
<!-- npu="950" id585 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id585 -->

<a class="method_anchor" id="torch_distributions_independent_Independent_arg_constraints"></a>

> <font size="3">arg_constraints()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.independent.Independent.arg_constraints](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.independent.Independent.arg_constraints)

**产品支持情况**：

<!-- npu="910b" id586 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id586 -->
<!-- npu="A3" id587 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id587 -->
<!-- npu="950" id588 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id588 -->

</div>

<a class="method_anchor" id="torch_distributions_independent_Independent_entropy"></a>

> <font size="3">entropy()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.independent.Independent.entropy](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.independent.Independent.entropy)

**产品支持情况**：

<!-- npu="910b" id589 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id589 -->
<!-- npu="A3" id590 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id590 -->
<!-- npu="950" id591 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id591 -->

</div>

<a class="method_anchor" id="torch_distributions_Independent_enumerate_support"></a>

> <font size="3">enumerate_support()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.Independent.enumerate\_support](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.independent.Independent.enumerate_support)

**产品支持情况**：

<!-- npu="910b" id1667 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1667 -->
<!-- npu="A3" id1668 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1668 -->
<!-- npu="950" id1669 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1669 -->

</div>

<!-- npu="910b,A3" id1670 -->
<a class="method_anchor" id="torch_distributions_independent_Independent_expand"></a>

> <font size="3">expand()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.independent.Independent.expand](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.independent.Independent.expand)

**产品支持情况**：
<!-- end id1670 -->

<!-- npu="910b" id592 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id592 -->
<!-- npu="A3" id593 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id593 -->

<!-- npu="910b,A3" id1469 -->
</div>
<!-- end id1469 -->

<!-- npu="910b,A3" id1470 -->
<a class="method_anchor" id="torch_distributions_independent_Independent_has_enumerate_support"></a>

> <font size="3">has_enumerate_support()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.independent.Independent.has_enumerate_support](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.independent.Independent.has_enumerate_support)

**产品支持情况**：
<!-- end id1470 -->

<!-- npu="910b" id595 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id595 -->
<!-- npu="A3" id596 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id596 -->

<!-- npu="910b,A3" id1471 -->
</div>
<!-- end id1471 -->

<!-- npu="910b,A3" id1472 -->
<a class="method_anchor" id="torch_distributions_independent_Independent_has_rsample"></a>

> <font size="3">has_rsample()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.independent.Independent.has_rsample](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.independent.Independent.has_rsample)

**产品支持情况**：
<!-- end id1472 -->

<!-- npu="910b" id598 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id598 -->
<!-- npu="A3" id599 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id599 -->

<!-- npu="910b,A3" id1473 -->
</div>
<!-- end id1473 -->

<a class="method_anchor" id="torch_distributions_independent_Independent_log_prob"></a>

> <font size="3">log_prob()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.independent.Independent.log_prob](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.independent.Independent.log_prob)

**产品支持情况**：

<!-- npu="910b" id601 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id601 -->
<!-- npu="A3" id602 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id602 -->
<!-- npu="950" id603 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id603 -->

</div>

<a class="method_anchor" id="torch_distributions_independent_Independent_mean"></a>

> <font size="3">mean()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.independent.Independent.mean](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.independent.Independent.mean)

**产品支持情况**：

<!-- npu="910b" id604 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id604 -->
<!-- npu="A3" id605 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id605 -->
<!-- npu="950" id606 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id606 -->

</div>

<a class="method_anchor" id="torch_distributions_independent_Independent_mode"></a>

> <font size="3">mode()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.independent.Independent.mode](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.independent.Independent.mode)

**产品支持情况**：

<!-- npu="910b" id607 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id607 -->
<!-- npu="A3" id608 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id608 -->
<!-- npu="950" id609 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id609 -->

</div>

<a class="method_anchor" id="torch_distributions_independent_Independent_rsample"></a>

> <font size="3">rsample()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.independent.Independent.rsample](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.independent.Independent.rsample)

**产品支持情况**：

<!-- npu="910b" id610 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id610 -->
<!-- npu="A3" id611 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id611 -->
<!-- npu="950" id612 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id612 -->

</div>

<!-- npu="910b,A3" id1474 -->
<a class="method_anchor" id="torch_distributions_independent_Independent_sample"></a>

> <font size="3">sample()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.independent.Independent.sample](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.independent.Independent.sample)

**产品支持情况**：
<!-- end id1474 -->

<!-- npu="910b" id613 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id613 -->
<!-- npu="A3" id614 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id614 -->

<!-- npu="910b,A3" id1475 -->
</div>
<!-- end id1475 -->

<a class="method_anchor" id="torch_distributions_independent_Independent_support"></a>

> <font size="3">support()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.independent.Independent.support](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.independent.Independent.support)

**产品支持情况**：

<!-- npu="910b" id616 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id616 -->
<!-- npu="A3" id617 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id617 -->
<!-- npu="950" id618 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id618 -->

</div>

<a class="method_anchor" id="torch_distributions_independent_Independent_variance"></a>

> <font size="3">variance()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.independent.Independent.variance](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.independent.Independent.variance)

**产品支持情况**：

<!-- npu="910b" id619 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id619 -->
<!-- npu="A3" id620 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id620 -->
<!-- npu="950" id621 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id621 -->

</div>

</div>

## InverseGamma

### <code><i>class</i></code> torch.distributions.inverse_gamma.InverseGamma

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.inverse_gamma.InverseGamma](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.inverse_gamma.InverseGamma)

**产品支持情况**：

<!-- npu="910b" id1583 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1583 -->
<!-- npu="A3" id1584 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1584 -->
<!-- npu="950" id1585 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1585 -->

<a class="method_anchor" id="torch_distributions_inverse_gamma_InverseGamma_arg_constraints"></a>

> <font size="3">arg_constraints</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.inverse_gamma.InverseGamma.arg_constraints](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.inverse_gamma.InverseGamma.arg_constraints)

**产品支持情况**：

<!-- npu="910b" id1586 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1586 -->
<!-- npu="A3" id1587 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1587 -->
<!-- npu="950" id1588 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1588 -->

</div>

<a class="method_anchor" id="torch_distributions_InverseGamma_concentration"></a>

> <font size="3">concentration</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.InverseGamma.concentration](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.inverse_gamma.InverseGamma.concentration)

**产品支持情况**：

<!-- npu="910b" id1671 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1671 -->
<!-- npu="A3" id1672 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1672 -->
<!-- npu="950" id1673 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1673 -->

</div>

<a class="method_anchor" id="torch_distributions_inverse_gamma_InverseGamma_entropy"></a>

> <font size="3">entropy()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.inverse_gamma.InverseGamma.entropy](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.inverse_gamma.InverseGamma.entropy)

**产品支持情况**：

<!-- npu="910b" id1589 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1589 -->
<!-- npu="A3" id1590 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1590 -->
<!-- npu="950" id1591 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1591 -->

</div>

<a class="method_anchor" id="torch_distributions_InverseGamma_expand"></a>

> <font size="3">expand()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.InverseGamma.expand](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.inverse_gamma.InverseGamma.expand)

**产品支持情况**：

<!-- npu="910b" id1674 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1674 -->
<!-- npu="A3" id1675 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1675 -->
<!-- npu="950" id1676 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1676 -->

</div>

<a class="method_anchor" id="torch_distributions_InverseGamma_has_rsample"></a>

> <font size="3">has_rsample</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.InverseGamma.has\_rsample](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.inverse_gamma.InverseGamma.has_rsample)

**产品支持情况**：

<!-- npu="910b" id1677 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1677 -->
<!-- npu="A3" id1678 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1678 -->
<!-- npu="950" id1679 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1679 -->

</div>

<a class="method_anchor" id="torch_distributions_InverseGamma_mean"></a>

> <font size="3">mean</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.InverseGamma.mean](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.inverse_gamma.InverseGamma.mean)

**产品支持情况**：

<!-- npu="910b" id1680 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1680 -->
<!-- npu="A3" id1681 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1681 -->
<!-- npu="950" id1682 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1682 -->

</div>

<a class="method_anchor" id="torch_distributions_inverse_gamma_InverseGamma_mode"></a>

> <font size="3">mode</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.inverse_gamma.InverseGamma.mode](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.inverse_gamma.InverseGamma.mode)

**产品支持情况**：

<!-- npu="910b" id1592 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1592 -->
<!-- npu="A3" id1593 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1593 -->
<!-- npu="950" id1594 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1594 -->

</div>

<a class="method_anchor" id="torch_distributions_InverseGamma_rate"></a>

> <font size="3">rate</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.InverseGamma.rate](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.inverse_gamma.InverseGamma.rate)

**产品支持情况**：

<!-- npu="910b" id1683 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1683 -->
<!-- npu="A3" id1684 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1684 -->
<!-- npu="950" id1685 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1685 -->

</div>

<a class="method_anchor" id="torch_distributions_inverse_gamma_InverseGamma_support"></a>

> <font size="3">support</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.inverse_gamma.InverseGamma.support](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.inverse_gamma.InverseGamma.support)

**产品支持情况**：

<!-- npu="910b" id1595 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1595 -->
<!-- npu="A3" id1596 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1596 -->
<!-- npu="950" id1597 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1597 -->

</div>

<a class="method_anchor" id="torch_distributions_inverse_gamma_InverseGamma_variance"></a>

> <font size="3">variance</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.inverse_gamma.InverseGamma.variance](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.inverse_gamma.InverseGamma.variance)

**产品支持情况**：

<!-- npu="910b" id1598 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1598 -->
<!-- npu="A3" id1599 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1599 -->
<!-- npu="950" id1600 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1600 -->

</div>

</div>

## Kumaraswamy

### <code><i>class</i></code> torch.distributions.kumaraswamy.Kumaraswamy

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.kumaraswamy.Kumaraswamy](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.kumaraswamy.Kumaraswamy)

**产品支持情况**：

<!-- npu="910b" id622 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id622 -->
<!-- npu="A3" id623 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id623 -->
<!-- npu="950" id624 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id624 -->

<a class="method_anchor" id="torch_distributions_kumaraswamy_Kumaraswamy_arg_constraints"></a>

> <font size="3">arg_constraints()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.kumaraswamy.Kumaraswamy.arg_constraints](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.kumaraswamy.Kumaraswamy.arg_constraints)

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

</div>

<a class="method_anchor" id="torch_distributions_kumaraswamy_Kumaraswamy_entropy"></a>

> <font size="3">entropy()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.kumaraswamy.Kumaraswamy.entropy](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.kumaraswamy.Kumaraswamy.entropy)

**产品支持情况**：

<!-- npu="910b" id628 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id628 -->
<!-- npu="A3" id629 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id629 -->
<!-- npu="950" id630 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id630 -->

**限制与说明**： 可能回退至CPU执行

</div>

<a class="method_anchor" id="torch_distributions_kumaraswamy_Kumaraswamy_expand"></a>

> <font size="3">expand()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.kumaraswamy.Kumaraswamy.expand](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.kumaraswamy.Kumaraswamy.expand)

**产品支持情况**：

<!-- npu="910b" id631 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id631 -->
<!-- npu="A3" id632 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id632 -->
<!-- npu="950" id633 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id633 -->

</div>

<a class="method_anchor" id="torch_distributions_kumaraswamy_Kumaraswamy_has_rsample"></a>

> <font size="3">has_rsample()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.kumaraswamy.Kumaraswamy.has_rsample](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.kumaraswamy.Kumaraswamy.has_rsample)

**产品支持情况**：

<!-- npu="910b" id634 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id634 -->
<!-- npu="A3" id635 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id635 -->
<!-- npu="950" id636 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id636 -->

</div>

<a class="method_anchor" id="torch_distributions_kumaraswamy_Kumaraswamy_mean"></a>

> <font size="3">mean()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.kumaraswamy.Kumaraswamy.mean](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.kumaraswamy.Kumaraswamy.mean)

**产品支持情况**：

<!-- npu="910b" id637 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id637 -->
<!-- npu="A3" id638 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id638 -->
<!-- npu="950" id639 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id639 -->

</div>

<a class="method_anchor" id="torch_distributions_kumaraswamy_Kumaraswamy_mode"></a>

> <font size="3">mode()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.kumaraswamy.Kumaraswamy.mode](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.kumaraswamy.Kumaraswamy.mode)

**产品支持情况**：

<!-- npu="910b" id640 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id640 -->
<!-- npu="A3" id641 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id641 -->
<!-- npu="950" id642 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id642 -->

</div>

<a class="method_anchor" id="torch_distributions_kumaraswamy_Kumaraswamy_support"></a>

> <font size="3">support()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.kumaraswamy.Kumaraswamy.support](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.kumaraswamy.Kumaraswamy.support)

**产品支持情况**：

<!-- npu="910b" id643 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id643 -->
<!-- npu="A3" id644 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id644 -->
<!-- npu="950" id645 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id645 -->

</div>

<a class="method_anchor" id="torch_distributions_kumaraswamy_Kumaraswamy_variance"></a>

> <font size="3">variance()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.kumaraswamy.Kumaraswamy.variance](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.kumaraswamy.Kumaraswamy.variance)

**产品支持情况**：

<!-- npu="910b" id646 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id646 -->
<!-- npu="A3" id647 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id647 -->
<!-- npu="950" id648 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id648 -->

</div>

</div>

## LKJCholesky

### <code><i>class</i></code> torch.distributions.lkj_cholesky.LKJCholesky

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.lkj_cholesky.LKJCholesky](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.lkj_cholesky.LKJCholesky)

**产品支持情况**：

<!-- npu="910b" id649 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id649 -->
<!-- npu="A3" id650 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id650 -->
<!-- npu="950" id651 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id651 -->

**限制与说明**： 可能回退至CPU执行

<!-- npu="910b,A3" id1476 -->
<a class="method_anchor" id="torch_distributions_lkj_cholesky_LKJCholesky_arg_constraints"></a>

> <font size="3">arg_constraints()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.lkj_cholesky.LKJCholesky.arg_constraints](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.lkj_cholesky.LKJCholesky.arg_constraints)

**产品支持情况**：
<!-- end id1476 -->

<!-- npu="910b" id652 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id652 -->
<!-- npu="A3" id653 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id653 -->

<!-- npu="910b,A3" id1477 -->
</div>
<!-- end id1477 -->

<!-- npu="910b,A3" id1478 -->
<a class="method_anchor" id="torch_distributions_lkj_cholesky_LKJCholesky_expand"></a>

> <font size="3">expand()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.lkj_cholesky.LKJCholesky.expand](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.lkj_cholesky.LKJCholesky.expand)

**产品支持情况**：
<!-- end id1478 -->

<!-- npu="910b" id655 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id655 -->
<!-- npu="A3" id656 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id656 -->

<!-- npu="910b,A3" id1479 -->
</div>
<!-- end id1479 -->

<!-- npu="910b,A3" id1480 -->
<a class="method_anchor" id="torch_distributions_lkj_cholesky_LKJCholesky_log_prob"></a>

> <font size="3">log_prob()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.lkj_cholesky.LKJCholesky.log_prob](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.lkj_cholesky.LKJCholesky.log_prob)

**产品支持情况**：
<!-- end id1480 -->

<!-- npu="910b" id658 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id658 -->
<!-- npu="A3" id659 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id659 -->

<!-- npu="910b,A3" id1481 -->
</div>
<!-- end id1481 -->

<!-- npu="910b,A3" id1482 -->
<a class="method_anchor" id="torch_distributions_lkj_cholesky_LKJCholesky_sample"></a>

> <font size="3">sample()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.lkj_cholesky.LKJCholesky.sample](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.lkj_cholesky.LKJCholesky.sample)

**产品支持情况**：
<!-- end id1482 -->

<!-- npu="910b" id661 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id661 -->
<!-- npu="A3" id662 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id662 -->

<!-- npu="910b,A3" id1483 -->
</div>
<!-- end id1483 -->

<!-- npu="910b,A3" id1484 -->
<a class="method_anchor" id="torch_distributions_lkj_cholesky_LKJCholesky_support"></a>

> <font size="3">support()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.lkj_cholesky.LKJCholesky.support](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.lkj_cholesky.LKJCholesky.support)

**产品支持情况**：
<!-- end id1484 -->

<!-- npu="910b" id664 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id664 -->
<!-- npu="A3" id665 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id665 -->

<!-- npu="910b,A3" id1485 -->
</div>
<!-- end id1485 -->

</div>

## Laplace

### <code><i>class</i></code> torch.distributions.laplace.Laplace

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.laplace.Laplace](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.laplace.Laplace)

**产品支持情况**：

<!-- npu="910b" id667 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id667 -->
<!-- npu="A3" id668 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id668 -->
<!-- npu="950" id669 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id669 -->

<a class="method_anchor" id="torch_distributions_laplace_Laplace_arg_constraints"></a>

> <font size="3">arg_constraints()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.laplace.Laplace.arg_constraints](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.laplace.Laplace.arg_constraints)

**产品支持情况**：

<!-- npu="910b" id670 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id670 -->
<!-- npu="A3" id671 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id671 -->
<!-- npu="950" id672 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id672 -->

</div>

<a class="method_anchor" id="torch_distributions_laplace_Laplace_cdf"></a>

> <font size="3">cdf()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.laplace.Laplace.cdf](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.laplace.Laplace.cdf)

**产品支持情况**：

<!-- npu="910b" id673 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id673 -->
<!-- npu="A3" id674 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id674 -->
<!-- npu="950" id675 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id675 -->

</div>

<a class="method_anchor" id="torch_distributions_laplace_Laplace_entropy"></a>

> <font size="3">entropy()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.laplace.Laplace.entropy](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.laplace.Laplace.entropy)

**产品支持情况**：

<!-- npu="910b" id676 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id676 -->
<!-- npu="A3" id677 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id677 -->
<!-- npu="950" id678 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id678 -->

</div>

<!-- npu="910b,A3" id1486 -->
<a class="method_anchor" id="torch_distributions_laplace_Laplace_expand"></a>

> <font size="3">expand()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.laplace.Laplace.expand](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.laplace.Laplace.expand)

**产品支持情况**：
<!-- end id1486 -->

<!-- npu="910b" id679 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id679 -->
<!-- npu="A3" id680 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id680 -->

<!-- npu="910b,A3" id1487 -->
</div>
<!-- end id1487 -->

<a class="method_anchor" id="torch_distributions_laplace_Laplace_has_rsample"></a>

> <font size="3">has_rsample()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.laplace.Laplace.has_rsample](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.laplace.Laplace.has_rsample)

**产品支持情况**：

<!-- npu="910b" id682 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id682 -->
<!-- npu="A3" id683 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id683 -->
<!-- npu="950" id684 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id684 -->

</div>

<a class="method_anchor" id="torch_distributions_laplace_Laplace_icdf"></a>

> <font size="3">icdf()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.laplace.Laplace.icdf](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.laplace.Laplace.icdf)

**产品支持情况**：

<!-- npu="910b" id685 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id685 -->
<!-- npu="A3" id686 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id686 -->
<!-- npu="950" id687 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id687 -->

**限制与说明**： 可能回退至CPU执行

</div>

<a class="method_anchor" id="torch_distributions_laplace_Laplace_log_prob"></a>

> <font size="3">log_prob()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.laplace.Laplace.log_prob](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.laplace.Laplace.log_prob)

**产品支持情况**：

<!-- npu="910b" id688 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id688 -->
<!-- npu="A3" id689 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id689 -->
<!-- npu="950" id690 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id690 -->

</div>

<a class="method_anchor" id="torch_distributions_laplace_Laplace_mean"></a>

> <font size="3">mean()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.laplace.Laplace.mean](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.laplace.Laplace.mean)

**产品支持情况**：

<!-- npu="910b" id691 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id691 -->
<!-- npu="A3" id692 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id692 -->
<!-- npu="950" id693 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id693 -->

</div>

<a class="method_anchor" id="torch_distributions_laplace_Laplace_mode"></a>

> <font size="3">mode()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.laplace.Laplace.mode](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.laplace.Laplace.mode)

**产品支持情况**：

<!-- npu="910b" id694 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id694 -->
<!-- npu="A3" id695 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id695 -->
<!-- npu="950" id696 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id696 -->

</div>

<a class="method_anchor" id="torch_distributions_laplace_Laplace_rsample"></a>

> <font size="3">rsample()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.laplace.Laplace.rsample](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.laplace.Laplace.rsample)

**产品支持情况**：

<!-- npu="910b" id697 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id697 -->
<!-- npu="A3" id698 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id698 -->
<!-- npu="950" id699 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id699 -->

</div>

<!-- npu="910b,A3" id1488 -->
<a class="method_anchor" id="torch_distributions_laplace_Laplace_stddev"></a>

> <font size="3">stddev()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.laplace.Laplace.stddev](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.laplace.Laplace.stddev)

**产品支持情况**：
<!-- end id1488 -->

<!-- npu="910b" id700 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id700 -->
<!-- npu="A3" id701 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id701 -->

<!-- npu="910b,A3" id1489 -->
</div>
<!-- end id1489 -->

<a class="method_anchor" id="torch_distributions_laplace_Laplace_support"></a>

> <font size="3">support()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.laplace.Laplace.support](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.laplace.Laplace.support)

**产品支持情况**：

<!-- npu="910b" id703 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id703 -->
<!-- npu="A3" id704 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id704 -->
<!-- npu="950" id705 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id705 -->

</div>

<!-- npu="910b,A3" id1490 -->
<a class="method_anchor" id="torch_distributions_laplace_Laplace_variance"></a>

> <font size="3">variance()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.laplace.Laplace.variance](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.laplace.Laplace.variance)

**产品支持情况**：
<!-- end id1490 -->

<!-- npu="910b" id706 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id706 -->
<!-- npu="A3" id707 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id707 -->

<!-- npu="910b,A3" id1491 -->
</div>
<!-- end id1491 -->

</div>

## LogNormal

### <code><i>class</i></code> torch.distributions.log_normal.LogNormal

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.log_normal.LogNormal](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.log_normal.LogNormal)

**产品支持情况**：

<!-- npu="910b" id709 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id709 -->
<!-- npu="A3" id710 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id710 -->
<!-- npu="950" id711 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id711 -->

<a class="method_anchor" id="torch_distributions_log_normal_LogNormal_arg_constraints"></a>

> <font size="3">arg_constraints()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.log_normal.LogNormal.arg_constraints](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.log_normal.LogNormal.arg_constraints)

**产品支持情况**：

<!-- npu="910b" id712 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id712 -->
<!-- npu="A3" id713 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id713 -->
<!-- npu="950" id714 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id714 -->

</div>

<a class="method_anchor" id="torch_distributions_log_normal_LogNormal_entropy"></a>

> <font size="3">entropy()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.log_normal.LogNormal.entropy](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.log_normal.LogNormal.entropy)

**产品支持情况**：

<!-- npu="910b" id715 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id715 -->
<!-- npu="A3" id716 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id716 -->
<!-- npu="950" id717 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id717 -->

**限制与说明**： 可能回退至CPU执行

</div>

<!-- npu="910b,A3" id1492 -->
<a class="method_anchor" id="torch_distributions_log_normal_LogNormal_expand"></a>

> <font size="3">expand()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.log_normal.LogNormal.expand](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.log_normal.LogNormal.expand)

**产品支持情况**：
<!-- end id1492 -->

<!-- npu="910b" id718 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id718 -->
<!-- npu="A3" id719 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id719 -->

<!-- npu="910b,A3" id1493 -->
</div>
<!-- end id1493 -->

<!-- npu="910b,A3" id1494 -->
<a class="method_anchor" id="torch_distributions_log_normal_LogNormal_has_rsample"></a>

> <font size="3">has_rsample()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.log_normal.LogNormal.has_rsample](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.log_normal.LogNormal.has_rsample)

**产品支持情况**：
<!-- end id1494 -->

<!-- npu="910b" id721 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id721 -->
<!-- npu="A3" id722 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id722 -->

<!-- npu="910b,A3" id1495 -->
</div>
<!-- end id1495 -->

<a class="method_anchor" id="torch_distributions_log_normal_LogNormal_loc"></a>

> <font size="3">loc()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.log_normal.LogNormal.loc](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.log_normal.LogNormal.loc)

**产品支持情况**：

<!-- npu="910b" id724 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id724 -->
<!-- npu="A3" id725 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id725 -->
<!-- npu="950" id726 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id726 -->

</div>

<a class="method_anchor" id="torch_distributions_log_normal_LogNormal_mean"></a>

> <font size="3">mean()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.log_normal.LogNormal.mean](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.log_normal.LogNormal.mean)

**产品支持情况**：

<!-- npu="910b" id727 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id727 -->
<!-- npu="A3" id728 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id728 -->
<!-- npu="950" id729 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id729 -->

</div>

<a class="method_anchor" id="torch_distributions_log_normal_LogNormal_mode"></a>

> <font size="3">mode()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.log_normal.LogNormal.mode](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.log_normal.LogNormal.mode)

**产品支持情况**：

<!-- npu="910b" id730 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id730 -->
<!-- npu="A3" id731 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id731 -->
<!-- npu="950" id732 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id732 -->

</div>

<!-- npu="910b,A3" id1496 -->
<a class="method_anchor" id="torch_distributions_log_normal_LogNormal_scale"></a>

> <font size="3">scale()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.log_normal.LogNormal.scale](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.log_normal.LogNormal.scale)

**产品支持情况**：
<!-- end id1496 -->

<!-- npu="910b" id733 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id733 -->
<!-- npu="A3" id734 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id734 -->

<!-- npu="910b,A3" id1497 -->
</div>
<!-- end id1497 -->

<a class="method_anchor" id="torch_distributions_log_normal_LogNormal_support"></a>

> <font size="3">support()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.log_normal.LogNormal.support](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.log_normal.LogNormal.support)

**产品支持情况**：

<!-- npu="910b" id736 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id736 -->
<!-- npu="A3" id737 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id737 -->
<!-- npu="950" id738 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id738 -->

</div>

<a class="method_anchor" id="torch_distributions_log_normal_LogNormal_variance"></a>

> <font size="3">variance()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.log_normal.LogNormal.variance](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.log_normal.LogNormal.variance)

**产品支持情况**：

<!-- npu="910b" id739 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id739 -->
<!-- npu="A3" id740 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id740 -->
<!-- npu="950" id741 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id741 -->

</div>

</div>

## LowRankMultivariateNormal

### <code><i>class</i></code> torch.distributions.lowrank_multivariate_normal.LowRankMultivariateNormal

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.lowrank_multivariate_normal.LowRankMultivariateNormal](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.lowrank_multivariate_normal.LowRankMultivariateNormal)

**产品支持情况**：

<!-- npu="910b" id742 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id742 -->
<!-- npu="A3" id743 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id743 -->
<!-- npu="950" id744 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id744 -->

<a class="method_anchor" id="torch_distributions_lowrank_multivariate_normal_LowRankMultivariateNormal_arg_constraints"></a>

> <font size="3">arg_constraints()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.lowrank_multivariate_normal.LowRankMultivariateNormal.arg_constraints](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.lowrank_multivariate_normal.LowRankMultivariateNormal.arg_constraints)

**产品支持情况**：

<!-- npu="910b" id745 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id745 -->
<!-- npu="A3" id746 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id746 -->
<!-- npu="950" id747 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id747 -->

</div>

<a class="method_anchor" id="torch_distributions_lowrank_multivariate_normal_LowRankMultivariateNormal_covariance_matrix"></a>

> <font size="3">covariance_matrix()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.lowrank_multivariate_normal.LowRankMultivariateNormal.covariance_matrix](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.lowrank_multivariate_normal.LowRankMultivariateNormal.covariance_matrix)

**产品支持情况**：

<!-- npu="910b" id748 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id748 -->
<!-- npu="A3" id749 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id749 -->
<!-- npu="950" id750 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id750 -->

</div>

<!-- npu="910b,A3" id1498 -->
<a class="method_anchor" id="torch_distributions_lowrank_multivariate_normal_LowRankMultivariateNormal_entropy"></a>

> <font size="3">entropy()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.lowrank_multivariate_normal.LowRankMultivariateNormal.entropy](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.lowrank_multivariate_normal.LowRankMultivariateNormal.entropy)

**产品支持情况**：
<!-- end id1498 -->

<!-- npu="910b" id751 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id751 -->
<!-- npu="A3" id752 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id752 -->

<!-- npu="910b,A3" id1499 -->
</div>
<!-- end id1499 -->

<!-- npu="910b,A3" id1500 -->
<a class="method_anchor" id="torch_distributions_lowrank_multivariate_normal_LowRankMultivariateNormal_expand"></a>

> <font size="3">expand()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.lowrank_multivariate_normal.LowRankMultivariateNormal.expand](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.lowrank_multivariate_normal.LowRankMultivariateNormal.expand)

**产品支持情况**：
<!-- end id1500 -->

<!-- npu="910b" id754 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id754 -->
<!-- npu="A3" id755 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id755 -->

<!-- npu="910b,A3" id1501 -->
</div>
<!-- end id1501 -->

<!-- npu="910b,A3" id1502 -->
<a class="method_anchor" id="torch_distributions_lowrank_multivariate_normal_LowRankMultivariateNormal_has_rsample"></a>

> <font size="3">has_rsample()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.lowrank_multivariate_normal.LowRankMultivariateNormal.has_rsample](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.lowrank_multivariate_normal.LowRankMultivariateNormal.has_rsample)

**产品支持情况**：
<!-- end id1502 -->

<!-- npu="910b" id757 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id757 -->
<!-- npu="A3" id758 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id758 -->

<!-- npu="910b,A3" id1503 -->
</div>
<!-- end id1503 -->

<!-- npu="910b,A3" id1504 -->
<a class="method_anchor" id="torch_distributions_lowrank_multivariate_normal_LowRankMultivariateNormal_log_prob"></a>

> <font size="3">log_prob()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.lowrank_multivariate_normal.LowRankMultivariateNormal.log_prob](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.lowrank_multivariate_normal.LowRankMultivariateNormal.log_prob)

**产品支持情况**：
<!-- end id1504 -->

<!-- npu="910b" id760 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id760 -->
<!-- npu="A3" id761 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id761 -->

<!-- npu="910b,A3" id1505 -->
</div>
<!-- end id1505 -->

<a class="method_anchor" id="torch_distributions_lowrank_multivariate_normal_LowRankMultivariateNormal_mean"></a>

> <font size="3">mean()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.lowrank_multivariate_normal.LowRankMultivariateNormal.mean](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.lowrank_multivariate_normal.LowRankMultivariateNormal.mean)

**产品支持情况**：

<!-- npu="910b" id763 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id763 -->
<!-- npu="A3" id764 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id764 -->
<!-- npu="950" id765 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id765 -->

</div>

<a class="method_anchor" id="torch_distributions_lowrank_multivariate_normal_LowRankMultivariateNormal_mode"></a>

> <font size="3">mode()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.lowrank_multivariate_normal.LowRankMultivariateNormal.mode](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.lowrank_multivariate_normal.LowRankMultivariateNormal.mode)

**产品支持情况**：

<!-- npu="910b" id766 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id766 -->
<!-- npu="A3" id767 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id767 -->
<!-- npu="950" id768 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id768 -->

</div>

<a class="method_anchor" id="torch_distributions_lowrank_multivariate_normal_LowRankMultivariateNormal_precision_matrix"></a>

> <font size="3">precision_matrix()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.lowrank_multivariate_normal.LowRankMultivariateNormal.precision_matrix](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.lowrank_multivariate_normal.LowRankMultivariateNormal.precision_matrix)

**产品支持情况**：

<!-- npu="910b" id769 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id769 -->
<!-- npu="A3" id770 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id770 -->
<!-- npu="950" id771 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id771 -->

</div>

<a class="method_anchor" id="torch_distributions_lowrank_multivariate_normal_LowRankMultivariateNormal_rsample"></a>

> <font size="3">rsample()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.lowrank_multivariate_normal.LowRankMultivariateNormal.rsample](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.lowrank_multivariate_normal.LowRankMultivariateNormal.rsample)

**产品支持情况**：

<!-- npu="910b" id772 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id772 -->
<!-- npu="A3" id773 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id773 -->
<!-- npu="950" id774 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id774 -->

</div>

<!-- npu="910b,A3" id1506 -->
<a class="method_anchor" id="torch_distributions_lowrank_multivariate_normal_LowRankMultivariateNormal_scale_tril"></a>

> <font size="3">scale_tril()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.lowrank_multivariate_normal.LowRankMultivariateNormal.scale_tril](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.lowrank_multivariate_normal.LowRankMultivariateNormal.scale_tril)

**产品支持情况**：
<!-- end id1506 -->

<!-- npu="910b" id775 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id775 -->
<!-- npu="A3" id776 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id776 -->

<!-- npu="910b,A3" id1507 -->
</div>
<!-- end id1507 -->

<a class="method_anchor" id="torch_distributions_lowrank_multivariate_normal_LowRankMultivariateNormal_support"></a>

> <font size="3">support()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.lowrank_multivariate_normal.LowRankMultivariateNormal.support](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.lowrank_multivariate_normal.LowRankMultivariateNormal.support)

**产品支持情况**：

<!-- npu="910b" id778 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id778 -->
<!-- npu="A3" id779 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id779 -->
<!-- npu="950" id780 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id780 -->

</div>

<!-- npu="910b,A3" id1508 -->
<a class="method_anchor" id="torch_distributions_lowrank_multivariate_normal_LowRankMultivariateNormal_variance"></a>

> <font size="3">variance()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.lowrank_multivariate_normal.LowRankMultivariateNormal.variance](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.lowrank_multivariate_normal.LowRankMultivariateNormal.variance)

**产品支持情况**：
<!-- end id1508 -->

<!-- npu="910b" id781 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id781 -->
<!-- npu="A3" id782 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id782 -->

<!-- npu="910b,A3" id1509 -->
</div>
<!-- end id1509 -->

</div>

## MixtureSameFamily

### <code><i>class</i></code> torch.distributions.mixture_same_family.MixtureSameFamily

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.mixture_same_family.MixtureSameFamily](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.mixture_same_family.MixtureSameFamily)

**产品支持情况**：

<!-- npu="910b" id784 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id784 -->
<!-- npu="A3" id785 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id785 -->
<!-- npu="950" id786 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id786 -->

<a class="method_anchor" id="torch_distributions_mixture_same_family_MixtureSameFamily_arg_constraints"></a>

> <font size="3">arg_constraints()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.mixture_same_family.MixtureSameFamily.arg_constraints](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.mixture_same_family.MixtureSameFamily.arg_constraints)

**产品支持情况**：

<!-- npu="910b" id787 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id787 -->
<!-- npu="A3" id788 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id788 -->
<!-- npu="950" id789 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id789 -->

</div>

<a class="method_anchor" id="torch_distributions_mixture_same_family_MixtureSameFamily_cdf"></a>

> <font size="3">cdf()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.mixture_same_family.MixtureSameFamily.cdf](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.mixture_same_family.MixtureSameFamily.cdf)

**产品支持情况**：

<!-- npu="910b" id790 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id790 -->
<!-- npu="A3" id791 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id791 -->
<!-- npu="950" id792 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id792 -->

</div>

<a class="method_anchor" id="torch_distributions_mixture_same_family_MixtureSameFamily_component_distribution"></a>

> <font size="3">component_distribution()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.mixture_same_family.MixtureSameFamily.component_distribution](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.mixture_same_family.MixtureSameFamily.component_distribution)

**产品支持情况**：

<!-- npu="910b" id793 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id793 -->
<!-- npu="A3" id794 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id794 -->
<!-- npu="950" id795 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id795 -->

</div>

<!-- npu="910b,A3" id1510 -->
<a class="method_anchor" id="torch_distributions_mixture_same_family_MixtureSameFamily_expand"></a>

> <font size="3">expand()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.mixture_same_family.MixtureSameFamily.expand](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.mixture_same_family.MixtureSameFamily.expand)

**产品支持情况**：
<!-- end id1510 -->

<!-- npu="910b" id796 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id796 -->
<!-- npu="A3" id797 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id797 -->

<!-- npu="910b,A3" id1511 -->
</div>
<!-- end id1511 -->

<!-- npu="910b,A3" id1512 -->
<a class="method_anchor" id="torch_distributions_mixture_same_family_MixtureSameFamily_has_rsample"></a>

> <font size="3">has_rsample()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.mixture_same_family.MixtureSameFamily.has_rsample](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.mixture_same_family.MixtureSameFamily.has_rsample)

**产品支持情况**：
<!-- end id1512 -->

<!-- npu="910b" id799 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id799 -->
<!-- npu="A3" id800 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id800 -->

<!-- npu="910b,A3" id1513 -->
</div>
<!-- end id1513 -->

<a class="method_anchor" id="torch_distributions_mixture_same_family_MixtureSameFamily_log_prob"></a>

> <font size="3">log_prob()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.mixture_same_family.MixtureSameFamily.log_prob](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.mixture_same_family.MixtureSameFamily.log_prob)

**产品支持情况**：

<!-- npu="910b" id802 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id802 -->
<!-- npu="A3" id803 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id803 -->
<!-- npu="950" id804 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id804 -->

</div>

<!-- npu="910b,A3" id1514 -->
<a class="method_anchor" id="torch_distributions_mixture_same_family_MixtureSameFamily_mean"></a>

> <font size="3">mean()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.mixture_same_family.MixtureSameFamily.mean](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.mixture_same_family.MixtureSameFamily.mean)

**产品支持情况**：
<!-- end id1514 -->

<!-- npu="910b" id805 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id805 -->
<!-- npu="A3" id806 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id806 -->

<!-- npu="910b,A3" id1515 -->
</div>
<!-- end id1515 -->

<a class="method_anchor" id="torch_distributions_mixture_same_family_MixtureSameFamily_mixture_distribution"></a>

> <font size="3">mixture_distribution()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.mixture_same_family.MixtureSameFamily.mixture_distribution](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.mixture_same_family.MixtureSameFamily.mixture_distribution)

**产品支持情况**：

<!-- npu="910b" id808 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id808 -->
<!-- npu="A3" id809 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id809 -->
<!-- npu="950" id810 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id810 -->

</div>

<!-- npu="910b,A3" id1516 -->
<a class="method_anchor" id="torch_distributions_mixture_same_family_MixtureSameFamily_sample"></a>

> <font size="3">sample()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.mixture_same_family.MixtureSameFamily.sample](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.mixture_same_family.MixtureSameFamily.sample)

**产品支持情况**：
<!-- end id1516 -->

<!-- npu="910b" id811 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id811 -->
<!-- npu="A3" id812 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id812 -->

<!-- npu="910b,A3" id1517 -->
</div>
<!-- end id1517 -->

<a class="method_anchor" id="torch_distributions_mixture_same_family_MixtureSameFamily_support"></a>

> <font size="3">support()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.mixture_same_family.MixtureSameFamily.support](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.mixture_same_family.MixtureSameFamily.support)

**产品支持情况**：

<!-- npu="910b" id814 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id814 -->
<!-- npu="A3" id815 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id815 -->
<!-- npu="950" id816 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id816 -->

</div>

<a class="method_anchor" id="torch_distributions_mixture_same_family_MixtureSameFamily_variance"></a>

> <font size="3">variance()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.mixture_same_family.MixtureSameFamily.variance](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.mixture_same_family.MixtureSameFamily.variance)

**产品支持情况**：

<!-- npu="910b" id817 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id817 -->
<!-- npu="A3" id818 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id818 -->
<!-- npu="950" id819 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id819 -->

</div>

</div>

## Multinomial

### <code><i>class</i></code> torch.distributions.multinomial.Multinomial

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.multinomial.Multinomial](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.multinomial.Multinomial)

**产品支持情况**：

<!-- npu="910b" id820 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id820 -->
<!-- npu="A3" id821 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id821 -->
<!-- npu="950" id822 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id822 -->

<a class="method_anchor" id="torch_distributions_multinomial_Multinomial_arg_constraints"></a>

> <font size="3">arg_constraints()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.multinomial.Multinomial.arg_constraints](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.multinomial.Multinomial.arg_constraints)

**产品支持情况**：

<!-- npu="910b" id823 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id823 -->
<!-- npu="A3" id824 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id824 -->
<!-- npu="950" id825 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id825 -->

</div>

<a class="method_anchor" id="torch_distributions_multinomial_Multinomial_entropy"></a>

> <font size="3">entropy()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.multinomial.Multinomial.entropy](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.multinomial.Multinomial.entropy)

**产品支持情况**：

<!-- npu="910b" id826 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id826 -->
<!-- npu="A3" id827 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id827 -->
<!-- npu="950" id828 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id828 -->

</div>

<a class="method_anchor" id="torch_distributions_multinomial_Multinomial_expand"></a>

> <font size="3">expand()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.multinomial.Multinomial.expand](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.multinomial.Multinomial.expand)

**产品支持情况**：

<!-- npu="910b" id829 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id829 -->
<!-- npu="A3" id830 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id830 -->
<!-- npu="950" id831 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id831 -->

</div>

<!-- npu="910b,A3" id1518 -->
<a class="method_anchor" id="torch_distributions_multinomial_Multinomial_log_prob"></a>

> <font size="3">log_prob()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.multinomial.Multinomial.log_prob](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.multinomial.Multinomial.log_prob)

**产品支持情况**：
<!-- end id1518 -->

<!-- npu="910b" id832 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id832 -->
<!-- npu="A3" id833 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id833 -->

<!-- npu="910b,A3" id1519 -->
</div>
<!-- end id1519 -->

<!-- npu="910b,A3" id1520 -->
<a class="method_anchor" id="torch_distributions_multinomial_Multinomial_logits"></a>

> <font size="3">logits()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.multinomial.Multinomial.logits](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.multinomial.Multinomial.logits)

**产品支持情况**：
<!-- end id1520 -->

<!-- npu="910b" id835 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id835 -->
<!-- npu="A3" id836 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id836 -->

<!-- npu="910b,A3" id1521 -->
</div>
<!-- end id1521 -->

<a class="method_anchor" id="torch_distributions_multinomial_Multinomial_mean"></a>

> <font size="3">mean()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.multinomial.Multinomial.mean](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.multinomial.Multinomial.mean)

**产品支持情况**：

<!-- npu="910b" id838 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id838 -->
<!-- npu="A3" id839 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id839 -->
<!-- npu="950" id840 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id840 -->

</div>

<a class="method_anchor" id="torch_distributions_multinomial_Multinomial_param_shape"></a>

> <font size="3">param_shape()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.multinomial.Multinomial.param_shape](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.multinomial.Multinomial.param_shape)

**产品支持情况**：

<!-- npu="910b" id841 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id841 -->
<!-- npu="A3" id842 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id842 -->
<!-- npu="950" id843 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id843 -->

</div>

<a class="method_anchor" id="torch_distributions_multinomial_Multinomial_probs"></a>

> <font size="3">probs()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.multinomial.Multinomial.probs](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.multinomial.Multinomial.probs)

**产品支持情况**：

<!-- npu="910b" id844 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id844 -->
<!-- npu="A3" id845 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id845 -->
<!-- npu="950" id846 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id846 -->

</div>

<!-- npu="910b,A3" id1522 -->
<a class="method_anchor" id="torch_distributions_multinomial_Multinomial_sample"></a>

> <font size="3">sample()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.multinomial.Multinomial.sample](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.multinomial.Multinomial.sample)

**产品支持情况**：
<!-- end id1522 -->

<!-- npu="910b" id847 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id847 -->
<!-- npu="A3" id848 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id848 -->

<!-- npu="910b,A3" id1523 -->
</div>
<!-- end id1523 -->

<a class="method_anchor" id="torch_distributions_multinomial_Multinomial_support"></a>

> <font size="3">support()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.multinomial.Multinomial.support](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.multinomial.Multinomial.support)

**产品支持情况**：

<!-- npu="910b" id850 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id850 -->
<!-- npu="A3" id851 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id851 -->
<!-- npu="950" id852 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id852 -->

</div>

<a class="method_anchor" id="torch_distributions_multinomial_Multinomial_total_count"></a>

> <font size="3">total_count()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.multinomial.Multinomial.total_count](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.multinomial.Multinomial.total_count)

**产品支持情况**：

<!-- npu="910b" id853 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id853 -->
<!-- npu="A3" id854 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id854 -->
<!-- npu="950" id855 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id855 -->

</div>

<a class="method_anchor" id="torch_distributions_multinomial_Multinomial_variance"></a>

> <font size="3">variance()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.multinomial.Multinomial.variance](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.multinomial.Multinomial.variance)

**产品支持情况**：

<!-- npu="910b" id856 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id856 -->
<!-- npu="A3" id857 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id857 -->
<!-- npu="950" id858 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id858 -->

</div>

</div>

## MultivariateNormal

### <code><i>class</i></code> torch.distributions.multivariate_normal.MultivariateNormal

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.multivariate_normal.MultivariateNormal](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.multivariate_normal.MultivariateNormal)

**产品支持情况**：

<!-- npu="910b" id859 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id859 -->
<!-- npu="A3" id860 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id860 -->
<!-- npu="950" id861 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id861 -->

<a class="method_anchor" id="torch_distributions_multivariate_normal_MultivariateNormal_arg_constraints"></a>

> <font size="3">arg_constraints()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.multivariate_normal.MultivariateNormal.arg_constraints](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.multivariate_normal.MultivariateNormal.arg_constraints)

**产品支持情况**：

<!-- npu="910b" id862 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id862 -->
<!-- npu="A3" id863 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id863 -->
<!-- npu="950" id864 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id864 -->

</div>

<a class="method_anchor" id="torch_distributions_multivariate_normal_MultivariateNormal_covariance_matrix"></a>

> <font size="3">covariance_matrix()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.multivariate_normal.MultivariateNormal.covariance_matrix](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.multivariate_normal.MultivariateNormal.covariance_matrix)

**产品支持情况**：

<!-- npu="910b" id865 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id865 -->
<!-- npu="A3" id866 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id866 -->
<!-- npu="950" id867 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id867 -->

**限制与说明**： `dim`需小于等于8192

</div>

<!-- npu="910b,A3" id1524 -->
<a class="method_anchor" id="torch_distributions_multivariate_normal_MultivariateNormal_entropy"></a>

> <font size="3">entropy()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.multivariate_normal.MultivariateNormal.entropy](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.multivariate_normal.MultivariateNormal.entropy)

**产品支持情况**：
<!-- end id1524 -->

<!-- npu="910b" id868 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id868 -->
<!-- npu="A3" id869 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id869 -->

<!-- npu="910b,A3" id1525 -->
</div>
<!-- end id1525 -->

<a class="method_anchor" id="torch_distributions_multivariate_normal_MultivariateNormal_expand"></a>

> <font size="3">expand()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.multivariate_normal.MultivariateNormal.expand](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.multivariate_normal.MultivariateNormal.expand)

**产品支持情况**：

<!-- npu="910b" id871 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id871 -->
<!-- npu="A3" id872 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id872 -->
<!-- npu="950" id873 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id873 -->

</div>

<a class="method_anchor" id="torch_distributions_multivariate_normal_MultivariateNormal_has_rsample"></a>

> <font size="3">has_rsample()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.multivariate_normal.MultivariateNormal.has_rsample](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.multivariate_normal.MultivariateNormal.has_rsample)

**产品支持情况**：

<!-- npu="910b" id874 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id874 -->
<!-- npu="A3" id875 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id875 -->
<!-- npu="950" id876 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id876 -->

</div>

<a class="method_anchor" id="torch_distributions_multivariate_normal_MultivariateNormal_log_prob"></a>

> <font size="3">log_prob()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.multivariate_normal.MultivariateNormal.log_prob](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.multivariate_normal.MultivariateNormal.log_prob)

**产品支持情况**：

<!-- npu="910b" id877 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id877 -->
<!-- npu="A3" id878 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id878 -->
<!-- npu="950" id879 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id879 -->

**限制与说明**： 可能回退至CPU执行

</div>

<a class="method_anchor" id="torch_distributions_multivariate_normal_MultivariateNormal_mean"></a>

> <font size="3">mean()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.multivariate_normal.MultivariateNormal.mean](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.multivariate_normal.MultivariateNormal.mean)

**产品支持情况**：

<!-- npu="910b" id880 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id880 -->
<!-- npu="A3" id881 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id881 -->
<!-- npu="950" id882 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id882 -->

</div>

<a class="method_anchor" id="torch_distributions_multivariate_normal_MultivariateNormal_mode"></a>

> <font size="3">mode()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.multivariate_normal.MultivariateNormal.mode](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.multivariate_normal.MultivariateNormal.mode)

**产品支持情况**：

<!-- npu="910b" id883 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id883 -->
<!-- npu="A3" id884 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id884 -->
<!-- npu="950" id885 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id885 -->

</div>

<a class="method_anchor" id="torch_distributions_multivariate_normal_MultivariateNormal_precision_matrix"></a>

> <font size="3">precision_matrix()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.multivariate_normal.MultivariateNormal.precision_matrix](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.multivariate_normal.MultivariateNormal.precision_matrix)

**产品支持情况**：

<!-- npu="910b" id886 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id886 -->
<!-- npu="A3" id887 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id887 -->
<!-- npu="950" id888 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id888 -->

</div>

<a class="method_anchor" id="torch_distributions_multivariate_normal_MultivariateNormal_rsample"></a>

> <font size="3">rsample()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.multivariate_normal.MultivariateNormal.rsample](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.multivariate_normal.MultivariateNormal.rsample)

**产品支持情况**：

<!-- npu="910b" id889 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id889 -->
<!-- npu="A3" id890 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id890 -->
<!-- npu="950" id891 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id891 -->

**限制与说明**： 可能回退至CPU执行

</div>

<a class="method_anchor" id="torch_distributions_multivariate_normal_MultivariateNormal_scale_tril"></a>

> <font size="3">scale_tril()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.multivariate_normal.MultivariateNormal.scale_tril](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.multivariate_normal.MultivariateNormal.scale_tril)

**产品支持情况**：

<!-- npu="910b" id892 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id892 -->
<!-- npu="A3" id893 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id893 -->
<!-- npu="950" id894 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id894 -->

</div>

<!-- npu="910b,A3" id1526 -->
<a class="method_anchor" id="torch_distributions_multivariate_normal_MultivariateNormal_support"></a>

> <font size="3">support()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.multivariate_normal.MultivariateNormal.support](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.multivariate_normal.MultivariateNormal.support)

**产品支持情况**：
<!-- end id1526 -->

<!-- npu="910b" id895 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id895 -->
<!-- npu="A3" id896 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id896 -->

<!-- npu="910b,A3" id1527 -->
</div>
<!-- end id1527 -->

<a class="method_anchor" id="torch_distributions_multivariate_normal_MultivariateNormal_variance"></a>

> <font size="3">variance()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.multivariate_normal.MultivariateNormal.variance](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.multivariate_normal.MultivariateNormal.variance)

**产品支持情况**：

<!-- npu="910b" id898 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id898 -->
<!-- npu="A3" id899 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id899 -->
<!-- npu="950" id900 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id900 -->

</div>

</div>

## NegativeBinomial

### <code><i>class</i></code> torch.distributions.negative_binomial.NegativeBinomial

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.negative_binomial.NegativeBinomial](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.negative_binomial.NegativeBinomial)

**产品支持情况**：

<!-- npu="910b" id901 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id901 -->
<!-- npu="A3" id902 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id902 -->
<!-- npu="950" id903 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id903 -->

**限制与说明**： 可能回退至CPU执行

<a class="method_anchor" id="torch_distributions_negative_binomial_NegativeBinomial_arg_constraints"></a>

> <font size="3">arg_constraints()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.negative_binomial.NegativeBinomial.arg_constraints](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.negative_binomial.NegativeBinomial.arg_constraints)

**产品支持情况**：

<!-- npu="910b" id904 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id904 -->
<!-- npu="A3" id905 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id905 -->
<!-- npu="950" id906 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id906 -->

</div>

<a class="method_anchor" id="torch_distributions_negative_binomial_NegativeBinomial_expand"></a>

> <font size="3">expand()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.negative_binomial.NegativeBinomial.expand](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.negative_binomial.NegativeBinomial.expand)

**产品支持情况**：

<!-- npu="910b" id907 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id907 -->
<!-- npu="A3" id908 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id908 -->
<!-- npu="950" id909 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id909 -->

</div>

<a class="method_anchor" id="torch_distributions_negative_binomial_NegativeBinomial_log_prob"></a>

> <font size="3">log_prob()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.negative_binomial.NegativeBinomial.log_prob](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.negative_binomial.NegativeBinomial.log_prob)

**产品支持情况**：

<!-- npu="910b" id910 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id910 -->
<!-- npu="A3" id911 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id911 -->
<!-- npu="950" id912 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id912 -->

</div>

<a class="method_anchor" id="torch_distributions_negative_binomial_NegativeBinomial_logits"></a>

> <font size="3">logits()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.negative_binomial.NegativeBinomial.logits](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.negative_binomial.NegativeBinomial.logits)

**产品支持情况**：

<!-- npu="910b" id913 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id913 -->
<!-- npu="A3" id914 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id914 -->
<!-- npu="950" id915 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id915 -->

</div>

<a class="method_anchor" id="torch_distributions_negative_binomial_NegativeBinomial_mean"></a>

> <font size="3">mean()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.negative_binomial.NegativeBinomial.mean](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.negative_binomial.NegativeBinomial.mean)

**产品支持情况**：

<!-- npu="910b" id916 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id916 -->
<!-- npu="A3" id917 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id917 -->
<!-- npu="950" id918 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id918 -->

</div>

<a class="method_anchor" id="torch_distributions_negative_binomial_NegativeBinomial_mode"></a>

> <font size="3">mode()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.negative_binomial.NegativeBinomial.mode](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.negative_binomial.NegativeBinomial.mode)

**产品支持情况**：

<!-- npu="910b" id919 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id919 -->
<!-- npu="A3" id920 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id920 -->
<!-- npu="950" id921 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id921 -->

</div>

<a class="method_anchor" id="torch_distributions_negative_binomial_NegativeBinomial_param_shape"></a>

> <font size="3">param_shape()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.negative_binomial.NegativeBinomial.param_shape](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.negative_binomial.NegativeBinomial.param_shape)

**产品支持情况**：

<!-- npu="910b" id922 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id922 -->
<!-- npu="A3" id923 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id923 -->
<!-- npu="950" id924 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id924 -->

</div>

<a class="method_anchor" id="torch_distributions_negative_binomial_NegativeBinomial_probs"></a>

> <font size="3">probs()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.negative_binomial.NegativeBinomial.probs](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.negative_binomial.NegativeBinomial.probs)

**产品支持情况**：

<!-- npu="910b" id925 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id925 -->
<!-- npu="A3" id926 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id926 -->
<!-- npu="950" id927 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id927 -->

</div>

<a class="method_anchor" id="torch_distributions_negative_binomial_NegativeBinomial_sample"></a>

> <font size="3">sample()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.negative_binomial.NegativeBinomial.sample](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.negative_binomial.NegativeBinomial.sample)

**产品支持情况**：

<!-- npu="910b" id928 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id928 -->
<!-- npu="A3" id929 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id929 -->
<!-- npu="950" id930 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id930 -->

**限制与说明**： 可能回退至CPU执行

</div>

<!-- npu="910b,A3" id1528 -->
<a class="method_anchor" id="torch_distributions_negative_binomial_NegativeBinomial_support"></a>

> <font size="3">support()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.negative_binomial.NegativeBinomial.support](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.negative_binomial.NegativeBinomial.support)

**产品支持情况**：
<!-- end id1528 -->

<!-- npu="910b" id931 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id931 -->
<!-- npu="A3" id932 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id932 -->

<!-- npu="910b,A3" id1529 -->
</div>
<!-- end id1529 -->

<a class="method_anchor" id="torch_distributions_negative_binomial_NegativeBinomial_variance"></a>

> <font size="3">variance()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.negative_binomial.NegativeBinomial.variance](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.negative_binomial.NegativeBinomial.variance)

**产品支持情况**：

<!-- npu="910b" id934 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id934 -->
<!-- npu="A3" id935 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id935 -->
<!-- npu="950" id936 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id936 -->

</div>

</div>

## Normal

### <code><i>class</i></code> torch.distributions.normal.Normal

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.Normal](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.normal.Normal)

**产品支持情况**：

<!-- npu="910b" id1634 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1634 -->
<!-- npu="A3" id1635 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1635 -->
<!-- npu="950" id1636 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1636 -->

<!-- npu="950" id1434 -->
**限制与说明**： 在<term>Ascend 950DT系列产品</term>上，随机数生成行为与GPU实现一致，生成结果与<term>Atlas A2训练系列产品</term>/<term>Atlas A3训练系列产品</term>不同。
<!-- end id1434 -->

<a class="method_anchor" id="torch_distributions_normal_Normal_arg_constraints"></a>

> <font size="3">arg_constraints()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.normal.Normal.arg_constraints](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.normal.Normal.arg_constraints)

**产品支持情况**：

<!-- npu="910b" id937 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id937 -->
<!-- npu="A3" id938 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id938 -->
<!-- npu="950" id939 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id939 -->

</div>

<a class="method_anchor" id="torch_distributions_normal_Normal_cdf"></a>

> <font size="3">cdf()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.normal.Normal.cdf](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.normal.Normal.cdf)

**产品支持情况**：

<!-- npu="910b" id940 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id940 -->
<!-- npu="A3" id941 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id941 -->
<!-- npu="950" id942 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id942 -->

</div>

<a class="method_anchor" id="torch_distributions_normal_Normal_entropy"></a>

> <font size="3">entropy()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.normal.Normal.entropy](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.normal.Normal.entropy)

**产品支持情况**：

<!-- npu="910b" id943 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id943 -->
<!-- npu="A3" id944 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id944 -->
<!-- npu="950" id945 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id945 -->

</div>

<a class="method_anchor" id="torch_distributions_normal_Normal_expand"></a>

> <font size="3">expand()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.normal.Normal.expand](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.normal.Normal.expand)

**产品支持情况**：

<!-- npu="910b" id946 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id946 -->
<!-- npu="A3" id947 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id947 -->
<!-- npu="950" id948 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id948 -->

</div>

<a class="method_anchor" id="torch_distributions_normal_Normal_has_rsample"></a>

> <font size="3">has_rsample()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.normal.Normal.has_rsample](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.normal.Normal.has_rsample)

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

</div>

<a class="method_anchor" id="torch_distributions_normal_Normal_icdf"></a>

> <font size="3">icdf()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.normal.Normal.icdf](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.normal.Normal.icdf)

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

</div>

<a class="method_anchor" id="torch_distributions_normal_Normal_log_prob"></a>

> <font size="3">log_prob()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.normal.Normal.log_prob](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.normal.Normal.log_prob)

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

</div>

<a class="method_anchor" id="torch_distributions_normal_Normal_mean"></a>

> <font size="3">mean()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.normal.Normal.mean](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.normal.Normal.mean)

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

</div>

<a class="method_anchor" id="torch_distributions_normal_Normal_mode"></a>

> <font size="3">mode()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.normal.Normal.mode](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.normal.Normal.mode)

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

</div>

<a class="method_anchor" id="torch_distributions_normal_Normal_rsample"></a>

> <font size="3">rsample()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.normal.Normal.rsample](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.normal.Normal.rsample)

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

</div>

<!-- npu="910b,A3" id1530 -->
<a class="method_anchor" id="torch_distributions_normal_Normal_sample"></a>

> <font size="3">sample()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.normal.Normal.sample](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.normal.Normal.sample)

**产品支持情况**：
<!-- end id1530 -->

<!-- npu="910b" id967 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id967 -->
<!-- npu="A3" id968 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id968 -->

<!-- npu="910b,A3" id1531 -->
</div>
<!-- end id1531 -->

<a class="method_anchor" id="torch_distributions_normal_Normal_stddev"></a>

> <font size="3">stddev()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.normal.Normal.stddev](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.normal.Normal.stddev)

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

</div>

<a class="method_anchor" id="torch_distributions_normal_Normal_support"></a>

> <font size="3">support()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.normal.Normal.support](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.normal.Normal.support)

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

</div>

<a class="method_anchor" id="torch_distributions_normal_Normal_variance"></a>

> <font size="3">variance()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.normal.Normal.variance](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.normal.Normal.variance)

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

</div>

</div>

## OneHotCategorical

### <code><i>class</i></code> torch.distributions.one_hot_categorical.OneHotCategorical

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.one_hot_categorical.OneHotCategorical](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.one_hot_categorical.OneHotCategorical)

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

<a class="method_anchor" id="torch_distributions_one_hot_categorical_OneHotCategorical_arg_constraints"></a>

> <font size="3">arg_constraints()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.one_hot_categorical.OneHotCategorical.arg_constraints](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.one_hot_categorical.OneHotCategorical.arg_constraints)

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

<a class="method_anchor" id="torch_distributions_one_hot_categorical_OneHotCategorical_entropy"></a>

> <font size="3">entropy()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.one_hot_categorical.OneHotCategorical.entropy](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.one_hot_categorical.OneHotCategorical.entropy)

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

</div>

<a class="method_anchor" id="torch_distributions_one_hot_categorical_OneHotCategorical_enumerate_support"></a>

> <font size="3">enumerate_support()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.one_hot_categorical.OneHotCategorical.enumerate_support](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.one_hot_categorical.OneHotCategorical.enumerate_support)

**产品支持情况**：

<!-- npu="910b" id1631 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1631 -->
<!-- npu="A3" id1632 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1632 -->
<!-- npu="950" id1633 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1633 -->

</div>

<!-- npu="910b,A3" id1532 -->
<a class="method_anchor" id="torch_distributions_one_hot_categorical_OneHotCategorical_expand"></a>

> <font size="3">expand()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.one_hot_categorical.OneHotCategorical.expand](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.one_hot_categorical.OneHotCategorical.expand)

**产品支持情况**：
<!-- end id1532 -->

<!-- npu="910b" id988 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id988 -->
<!-- npu="A3" id989 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id989 -->

<!-- npu="910b,A3" id1533 -->
</div>
<!-- end id1533 -->

<a class="method_anchor" id="torch_distributions_one_hot_categorical_OneHotCategorical_has_enumerate_support"></a>

> <font size="3">has_enumerate_support()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.one_hot_categorical.OneHotCategorical.has_enumerate_support](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.one_hot_categorical.OneHotCategorical.has_enumerate_support)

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

</div>

<a class="method_anchor" id="torch_distributions_one_hot_categorical_OneHotCategorical_log_prob"></a>

> <font size="3">log_prob()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.one_hot_categorical.OneHotCategorical.log_prob](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.one_hot_categorical.OneHotCategorical.log_prob)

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

</div>

<a class="method_anchor" id="torch_distributions_one_hot_categorical_OneHotCategorical_logits"></a>

> <font size="3">logits()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.one_hot_categorical.OneHotCategorical.logits](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.one_hot_categorical.OneHotCategorical.logits)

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

</div>

<a class="method_anchor" id="torch_distributions_one_hot_categorical_OneHotCategorical_mean"></a>

> <font size="3">mean()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.one_hot_categorical.OneHotCategorical.mean](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.one_hot_categorical.OneHotCategorical.mean)

**产品支持情况**：

<!-- npu="910b" id1000 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1000 -->
<!-- npu="A3" id1001 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1001 -->
<!-- npu="950" id1002 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1002 -->

</div>

<a class="method_anchor" id="torch_distributions_one_hot_categorical_OneHotCategorical_mode"></a>

> <font size="3">mode()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.one_hot_categorical.OneHotCategorical.mode](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.one_hot_categorical.OneHotCategorical.mode)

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

</div>

<a class="method_anchor" id="torch_distributions_one_hot_categorical_OneHotCategorical_param_shape"></a>

> <font size="3">param_shape()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.one_hot_categorical.OneHotCategorical.param_shape](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.one_hot_categorical.OneHotCategorical.param_shape)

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

<a class="method_anchor" id="torch_distributions_one_hot_categorical_OneHotCategorical_probs"></a>

> <font size="3">probs()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.one_hot_categorical.OneHotCategorical.probs](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.one_hot_categorical.OneHotCategorical.probs)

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

</div>

<a class="method_anchor" id="torch_distributions_one_hot_categorical_OneHotCategorical_sample"></a>

> <font size="3">sample()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.one_hot_categorical.OneHotCategorical.sample](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.one_hot_categorical.OneHotCategorical.sample)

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

</div>

<a class="method_anchor" id="torch_distributions_one_hot_categorical_OneHotCategorical_support"></a>

> <font size="3">support()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.one_hot_categorical.OneHotCategorical.support](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.one_hot_categorical.OneHotCategorical.support)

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

</div>

<a class="method_anchor" id="torch_distributions_one_hot_categorical_OneHotCategorical_variance"></a>

> <font size="3">variance()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.one_hot_categorical.OneHotCategorical.variance](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.one_hot_categorical.OneHotCategorical.variance)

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

</div>

</div>

## Pareto

### <code><i>class</i></code> torch.distributions.pareto.Pareto

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.pareto.Pareto](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.pareto.Pareto)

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

<a class="method_anchor" id="torch_distributions_pareto_Pareto_arg_constraints"></a>

> <font size="3">arg_constraints()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.pareto.Pareto.arg_constraints](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.pareto.Pareto.arg_constraints)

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

<a class="method_anchor" id="torch_distributions_pareto_Pareto_entropy"></a>

> <font size="3">entropy()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.pareto.Pareto.entropy](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.pareto.Pareto.entropy)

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

</div>

<!-- npu="910b,A3" id1534 -->
<a class="method_anchor" id="torch_distributions_pareto_Pareto_expand"></a>

> <font size="3">expand()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.pareto.Pareto.expand](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.pareto.Pareto.expand)

**产品支持情况**：
<!-- end id1534 -->

<!-- npu="910b" id1030 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1030 -->
<!-- npu="A3" id1031 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1031 -->

<!-- npu="910b,A3" id1535 -->
</div>
<!-- end id1535 -->

<a class="method_anchor" id="torch_distributions_pareto_Pareto_mean"></a>

> <font size="3">mean()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.pareto.Pareto.mean](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.pareto.Pareto.mean)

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

</div>

<a class="method_anchor" id="torch_distributions_pareto_Pareto_mode"></a>

> <font size="3">mode()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.pareto.Pareto.mode](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.pareto.Pareto.mode)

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

</div>

<a class="method_anchor" id="torch_distributions_pareto_Pareto_support"></a>

> <font size="3">support()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.pareto.Pareto.support](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.pareto.Pareto.support)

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

</div>

<a class="method_anchor" id="torch_distributions_pareto_Pareto_variance"></a>

> <font size="3">variance()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.pareto.Pareto.variance](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.pareto.Pareto.variance)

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

</div>

</div>

## Poisson

### <code><i>class</i></code> torch.distributions.poisson.Poisson

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.poisson.Poisson](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.poisson.Poisson)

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

**限制与说明**： 可能回退至CPU执行

<a class="method_anchor" id="torch_distributions_poisson_Poisson_arg_constraints"></a>

> <font size="3">arg_constraints()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.poisson.Poisson.arg_constraints](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.poisson.Poisson.arg_constraints)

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

</div>

<a class="method_anchor" id="torch_distributions_poisson_Poisson_expand"></a>

> <font size="3">expand()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.poisson.Poisson.expand](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.poisson.Poisson.expand)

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

</div>

<a class="method_anchor" id="torch_distributions_poisson_Poisson_log_prob"></a>

> <font size="3">log_prob()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.poisson.Poisson.log_prob](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.poisson.Poisson.log_prob)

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

</div>

<a class="method_anchor" id="torch_distributions_poisson_Poisson_mean"></a>

> <font size="3">mean()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.poisson.Poisson.mean](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.poisson.Poisson.mean)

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

</div>

<a class="method_anchor" id="torch_distributions_poisson_Poisson_mode"></a>

> <font size="3">mode()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.poisson.Poisson.mode](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.poisson.Poisson.mode)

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

</div>

<a class="method_anchor" id="torch_distributions_poisson_Poisson_sample"></a>

> <font size="3">sample()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.poisson.Poisson.sample](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.poisson.Poisson.sample)

**产品支持情况**：

<!-- npu="910b" id1063 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1063 -->
<!-- npu="A3" id1064 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1064 -->
<!-- npu="950" id1065 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1065 -->

</div>

<a class="method_anchor" id="torch_distributions_poisson_Poisson_support"></a>

> <font size="3">support()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.poisson.Poisson.support](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.poisson.Poisson.support)

**产品支持情况**：

<!-- npu="910b" id1066 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1066 -->
<!-- npu="A3" id1067 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1067 -->
<!-- npu="950" id1068 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1068 -->

</div>

<a class="method_anchor" id="torch_distributions_poisson_Poisson_variance"></a>

> <font size="3">variance()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.poisson.Poisson.variance](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.poisson.Poisson.variance)

**产品支持情况**：

<!-- npu="910b" id1069 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1069 -->
<!-- npu="A3" id1070 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1070 -->
<!-- npu="950" id1071 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1071 -->

</div>

</div>

## RelaxedBernoulli

### <code><i>class</i></code> torch.distributions.relaxed_bernoulli.RelaxedBernoulli

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.relaxed_bernoulli.RelaxedBernoulli](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.relaxed_bernoulli.RelaxedBernoulli)

**产品支持情况**：

<!-- npu="910b" id1072 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1072 -->
<!-- npu="A3" id1073 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1073 -->
<!-- npu="950" id1074 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1074 -->

<a class="method_anchor" id="torch_distributions_relaxed_bernoulli_RelaxedBernoulli_arg_constraints"></a>

> <font size="3">arg_constraints()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.relaxed_bernoulli.RelaxedBernoulli.arg_constraints](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.relaxed_bernoulli.RelaxedBernoulli.arg_constraints)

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

</div>

<!-- npu="910b,A3" id1536 -->
<a class="method_anchor" id="torch_distributions_relaxed_bernoulli_RelaxedBernoulli_expand"></a>

> <font size="3">expand()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.relaxed_bernoulli.RelaxedBernoulli.expand](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.relaxed_bernoulli.RelaxedBernoulli.expand)

**产品支持情况**：
<!-- end id1536 -->

<!-- npu="910b" id1078 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1078 -->
<!-- npu="A3" id1079 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1079 -->

<!-- npu="910b,A3" id1537 -->
</div>
<!-- end id1537 -->

<a class="method_anchor" id="torch_distributions_relaxed_bernoulli_RelaxedBernoulli_has_rsample"></a>

> <font size="3">has_rsample()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.relaxed_bernoulli.RelaxedBernoulli.has_rsample](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.relaxed_bernoulli.RelaxedBernoulli.has_rsample)

**产品支持情况**：

<!-- npu="910b" id1081 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1081 -->
<!-- npu="A3" id1082 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1082 -->
<!-- npu="950" id1083 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1083 -->

</div>

<a class="method_anchor" id="torch_distributions_relaxed_bernoulli_RelaxedBernoulli_logits"></a>

> <font size="3">logits()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.relaxed_bernoulli.RelaxedBernoulli.logits](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.relaxed_bernoulli.RelaxedBernoulli.logits)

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

</div>

<a class="method_anchor" id="torch_distributions_relaxed_bernoulli_RelaxedBernoulli_probs"></a>

> <font size="3">probs()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.relaxed_bernoulli.RelaxedBernoulli.probs](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.relaxed_bernoulli.RelaxedBernoulli.probs)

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

</div>

<a class="method_anchor" id="torch_distributions_relaxed_bernoulli_RelaxedBernoulli_support"></a>

> <font size="3">support()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.relaxed_bernoulli.RelaxedBernoulli.support](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.relaxed_bernoulli.RelaxedBernoulli.support)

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

</div>

<a class="method_anchor" id="torch_distributions_relaxed_bernoulli_RelaxedBernoulli_temperature"></a>

> <font size="3">temperature()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.relaxed_bernoulli.RelaxedBernoulli.temperature](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.relaxed_bernoulli.RelaxedBernoulli.temperature)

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

</div>

## LogitRelaxedBernoulli

### <code><i>class</i></code> torch.distributions.relaxed_bernoulli.LogitRelaxedBernoulli

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.relaxed_bernoulli.LogitRelaxedBernoulli](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.relaxed_bernoulli.LogitRelaxedBernoulli)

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

<a class="method_anchor" id="torch_distributions_relaxed_bernoulli_LogitRelaxedBernoulli_arg_constraints"></a>

> <font size="3">arg_constraints()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.relaxed_bernoulli.LogitRelaxedBernoulli.arg_constraints](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.relaxed_bernoulli.LogitRelaxedBernoulli.arg_constraints)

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

</div>

<a class="method_anchor" id="torch_distributions_relaxed_bernoulli_LogitRelaxedBernoulli_expand"></a>

> <font size="3">expand()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.relaxed_bernoulli.LogitRelaxedBernoulli.expand](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.relaxed_bernoulli.LogitRelaxedBernoulli.expand)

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

</div>

<a class="method_anchor" id="torch_distributions_relaxed_bernoulli_LogitRelaxedBernoulli_log_prob"></a>

> <font size="3">log_prob()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.relaxed_bernoulli.LogitRelaxedBernoulli.log_prob](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.relaxed_bernoulli.LogitRelaxedBernoulli.log_prob)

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

</div>

<a class="method_anchor" id="torch_distributions_relaxed_bernoulli_LogitRelaxedBernoulli_logits"></a>

> <font size="3">logits()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.relaxed_bernoulli.LogitRelaxedBernoulli.logits](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.relaxed_bernoulli.LogitRelaxedBernoulli.logits)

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

</div>

<a class="method_anchor" id="torch_distributions_relaxed_bernoulli_LogitRelaxedBernoulli_param_shape"></a>

> <font size="3">param_shape()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.relaxed_bernoulli.LogitRelaxedBernoulli.param_shape](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.relaxed_bernoulli.LogitRelaxedBernoulli.param_shape)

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

</div>

<a class="method_anchor" id="torch_distributions_relaxed_bernoulli_LogitRelaxedBernoulli_probs"></a>

> <font size="3">probs()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.relaxed_bernoulli.LogitRelaxedBernoulli.probs](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.relaxed_bernoulli.LogitRelaxedBernoulli.probs)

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

</div>

<a class="method_anchor" id="torch_distributions_relaxed_bernoulli_LogitRelaxedBernoulli_rsample"></a>

> <font size="3">rsample()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.relaxed_bernoulli.LogitRelaxedBernoulli.rsample](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.relaxed_bernoulli.LogitRelaxedBernoulli.rsample)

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

</div>

<a class="method_anchor" id="torch_distributions_relaxed_bernoulli_LogitRelaxedBernoulli_support"></a>

> <font size="3">support()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.relaxed_bernoulli.LogitRelaxedBernoulli.support](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.relaxed_bernoulli.LogitRelaxedBernoulli.support)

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

</div>

</div>

## RelaxedOneHotCategorical

### <code><i>class</i></code> torch.distributions.relaxed_categorical.RelaxedOneHotCategorical

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.relaxed_categorical.RelaxedOneHotCategorical](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.relaxed_categorical.RelaxedOneHotCategorical)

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

**限制与说明**： 可能回退至CPU执行

<a class="method_anchor" id="torch_distributions_relaxed_categorical_RelaxedOneHotCategorical_arg_constraints"></a>

> <font size="3">arg_constraints()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.relaxed_categorical.RelaxedOneHotCategorical.arg_constraints](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.relaxed_categorical.RelaxedOneHotCategorical.arg_constraints)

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

</div>

<a class="method_anchor" id="torch_distributions_relaxed_categorical_RelaxedOneHotCategorical_expand"></a>

> <font size="3">expand()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.relaxed_categorical.RelaxedOneHotCategorical.expand](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.relaxed_categorical.RelaxedOneHotCategorical.expand)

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

</div>

<a class="method_anchor" id="torch_distributions_relaxed_categorical_RelaxedOneHotCategorical_has_rsample"></a>

> <font size="3">has_rsample()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.relaxed_categorical.RelaxedOneHotCategorical.has_rsample](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.relaxed_categorical.RelaxedOneHotCategorical.has_rsample)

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

</div>

<a class="method_anchor" id="torch_distributions_relaxed_categorical_RelaxedOneHotCategorical_logits"></a>

> <font size="3">logits()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.relaxed_categorical.RelaxedOneHotCategorical.logits](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.relaxed_categorical.RelaxedOneHotCategorical.logits)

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

</div>

<a class="method_anchor" id="torch_distributions_relaxed_categorical_RelaxedOneHotCategorical_probs"></a>

> <font size="3">probs()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.relaxed_categorical.RelaxedOneHotCategorical.probs](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.relaxed_categorical.RelaxedOneHotCategorical.probs)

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

<a class="method_anchor" id="torch_distributions_relaxed_categorical_RelaxedOneHotCategorical_support"></a>

> <font size="3">support()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.relaxed_categorical.RelaxedOneHotCategorical.support](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.relaxed_categorical.RelaxedOneHotCategorical.support)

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

</div>

<!-- npu="910b,A3" id1538 -->
<a class="method_anchor" id="torch_distributions_relaxed_categorical_RelaxedOneHotCategorical_temperature"></a>

> <font size="3">temperature()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.relaxed_categorical.RelaxedOneHotCategorical.temperature](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.relaxed_categorical.RelaxedOneHotCategorical.temperature)

**产品支持情况**：
<!-- end id1538 -->

<!-- npu="910b" id1144 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1144 -->
<!-- npu="A3" id1145 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1145 -->

<!-- npu="910b,A3" id1539 -->
</div>
<!-- end id1539 -->

</div>

## StudentT

### <code><i>class</i></code> torch.distributions.studentT.StudentT

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.studentT.StudentT](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.studentT.StudentT)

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

**限制与说明**： 可能回退至CPU执行

<a class="method_anchor" id="torch_distributions_studentT_StudentT_arg_constraints"></a>

> <font size="3">arg_constraints()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.studentT.StudentT.arg_constraints](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.studentT.StudentT.arg_constraints)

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

</div>

<a class="method_anchor" id="torch_distributions_studentT_StudentT_entropy"></a>

> <font size="3">entropy()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.studentT.StudentT.entropy](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.studentT.StudentT.entropy)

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

</div>

<a class="method_anchor" id="torch_distributions_studentT_StudentT_expand"></a>

> <font size="3">expand()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.studentT.StudentT.expand](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.studentT.StudentT.expand)

**产品支持情况**：

<!-- npu="910b" id1156 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1156 -->
<!-- npu="A3" id1157 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1157 -->
<!-- npu="950" id1158 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1158 -->

</div>

<!-- npu="910b,A3" id1540 -->
<a class="method_anchor" id="torch_distributions_studentT_StudentT_has_rsample"></a>

> <font size="3">has_rsample()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.studentT.StudentT.has_rsample](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.studentT.StudentT.has_rsample)

**产品支持情况**：
<!-- end id1540 -->

<!-- npu="910b" id1159 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1159 -->
<!-- npu="A3" id1160 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1160 -->

<!-- npu="910b,A3" id1541 -->
</div>
<!-- end id1541 -->

<a class="method_anchor" id="torch_distributions_studentT_StudentT_log_prob"></a>

> <font size="3">log_prob()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.studentT.StudentT.log_prob](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.studentT.StudentT.log_prob)

**产品支持情况**：

<!-- npu="910b" id1162 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1162 -->
<!-- npu="A3" id1163 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1163 -->
<!-- npu="950" id1164 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1164 -->

</div>

<!-- npu="910b,A3" id1542 -->
<a class="method_anchor" id="torch_distributions_studentT_StudentT_mean"></a>

> <font size="3">mean()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.studentT.StudentT.mean](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.studentT.StudentT.mean)

**产品支持情况**：
<!-- end id1542 -->

<!-- npu="910b" id1165 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1165 -->
<!-- npu="A3" id1166 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1166 -->

<!-- npu="910b,A3" id1543 -->
</div>
<!-- end id1543 -->

<a class="method_anchor" id="torch_distributions_studentT_StudentT_mode"></a>

> <font size="3">mode()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.studentT.StudentT.mode](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.studentT.StudentT.mode)

**产品支持情况**：

<!-- npu="910b" id1168 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1168 -->
<!-- npu="A3" id1169 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1169 -->
<!-- npu="950" id1170 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1170 -->

</div>

<a class="method_anchor" id="torch_distributions_studentT_StudentT_rsample"></a>

> <font size="3">rsample()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.studentT.StudentT.rsample](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.studentT.StudentT.rsample)

**产品支持情况**：

<!-- npu="910b" id1171 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1171 -->
<!-- npu="A3" id1172 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1172 -->
<!-- npu="950" id1173 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1173 -->

</div>

<a class="method_anchor" id="torch_distributions_studentT_StudentT_support"></a>

> <font size="3">support()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.studentT.StudentT.support](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.studentT.StudentT.support)

**产品支持情况**：

<!-- npu="910b" id1174 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1174 -->
<!-- npu="A3" id1175 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1175 -->
<!-- npu="950" id1176 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1176 -->

</div>

<!-- npu="910b,A3" id1544 -->
<a class="method_anchor" id="torch_distributions_studentT_StudentT_variance"></a>

> <font size="3">variance()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.studentT.StudentT.variance](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.studentT.StudentT.variance)

**产品支持情况**：
<!-- end id1544 -->

<!-- npu="910b" id1177 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1177 -->
<!-- npu="A3" id1178 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1178 -->

<!-- npu="910b,A3" id1545 -->
</div>
<!-- end id1545 -->

</div>

## TransformedDistribution

### <code><i>class</i></code> torch.distributions.transformed_distribution.TransformedDistribution

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.transformed_distribution.TransformedDistribution](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.transformed_distribution.TransformedDistribution)

**产品支持情况**：

<!-- npu="910b" id1180 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1180 -->
<!-- npu="A3" id1181 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1181 -->
<!-- npu="950" id1182 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1182 -->

<!-- npu="910b,A3" id1546 -->
<a class="method_anchor" id="torch_distributions_transformed_distribution_TransformedDistribution_arg_constraints"></a>

> <font size="3">arg_constraints()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.transformed_distribution.TransformedDistribution.arg_constraints](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.transformed_distribution.TransformedDistribution.arg_constraints)

**产品支持情况**：
<!-- end id1546 -->

<!-- npu="910b" id1183 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1183 -->
<!-- npu="A3" id1184 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1184 -->

<!-- npu="910b,A3" id1547 -->
</div>
<!-- end id1547 -->

<a class="method_anchor" id="torch_distributions_transformed_distribution_TransformedDistribution_cdf"></a>

> <font size="3">cdf()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.transformed_distribution.TransformedDistribution.cdf](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.transformed_distribution.TransformedDistribution.cdf)

**产品支持情况**：

<!-- npu="910b" id1186 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1186 -->
<!-- npu="A3" id1187 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1187 -->
<!-- npu="950" id1188 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1188 -->

</div>

<!-- npu="910b,A3" id1548 -->
<a class="method_anchor" id="torch_distributions_transformed_distribution_TransformedDistribution_expand"></a>

> <font size="3">expand()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.transformed_distribution.TransformedDistribution.expand](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.transformed_distribution.TransformedDistribution.expand)

**产品支持情况**：
<!-- end id1548 -->

<!-- npu="910b" id1189 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1189 -->
<!-- npu="A3" id1190 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1190 -->

<!-- npu="910b,A3" id1549 -->
</div>
<!-- end id1549 -->

<a class="method_anchor" id="torch_distributions_transformed_distribution_TransformedDistribution_has_rsample"></a>

> <font size="3">has_rsample()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.transformed_distribution.TransformedDistribution.has_rsample](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.transformed_distribution.TransformedDistribution.has_rsample)

**产品支持情况**：

<!-- npu="910b" id1192 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1192 -->
<!-- npu="A3" id1193 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1193 -->
<!-- npu="950" id1194 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1194 -->

</div>

<a class="method_anchor" id="torch_distributions_transformed_distribution_TransformedDistribution_icdf"></a>

> <font size="3">icdf()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.transformed_distribution.TransformedDistribution.icdf](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.transformed_distribution.TransformedDistribution.icdf)

**产品支持情况**：

<!-- npu="910b" id1195 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1195 -->
<!-- npu="A3" id1196 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1196 -->
<!-- npu="950" id1197 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1197 -->

</div>

<a class="method_anchor" id="torch_distributions_transformed_distribution_TransformedDistribution_log_prob"></a>

> <font size="3">log_prob()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.transformed_distribution.TransformedDistribution.log_prob](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.transformed_distribution.TransformedDistribution.log_prob)

**产品支持情况**：

<!-- npu="910b" id1198 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1198 -->
<!-- npu="A3" id1199 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1199 -->
<!-- npu="950" id1200 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1200 -->

</div>

<a class="method_anchor" id="torch_distributions_transformed_distribution_TransformedDistribution_rsample"></a>

> <font size="3">rsample()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.transformed_distribution.TransformedDistribution.rsample](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.transformed_distribution.TransformedDistribution.rsample)

**产品支持情况**：

<!-- npu="910b" id1201 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1201 -->
<!-- npu="A3" id1202 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1202 -->
<!-- npu="950" id1203 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1203 -->

</div>

<!-- npu="910b,A3" id1550 -->
<a class="method_anchor" id="torch_distributions_transformed_distribution_TransformedDistribution_sample"></a>

> <font size="3">sample()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.transformed_distribution.TransformedDistribution.sample](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.transformed_distribution.TransformedDistribution.sample)

**产品支持情况**：
<!-- end id1550 -->

<!-- npu="910b" id1204 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1204 -->
<!-- npu="A3" id1205 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1205 -->

<!-- npu="910b,A3" id1551 -->
</div>
<!-- end id1551 -->

<a class="method_anchor" id="torch_distributions_transformed_distribution_TransformedDistribution_support"></a>

> <font size="3">support()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.transformed_distribution.TransformedDistribution.support](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.transformed_distribution.TransformedDistribution.support)

**产品支持情况**：

<!-- npu="910b" id1207 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1207 -->
<!-- npu="A3" id1208 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1208 -->
<!-- npu="950" id1209 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1209 -->

</div>

</div>

## Uniform

### <code><i>class</i></code> torch.distributions.uniform.Uniform

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.Uniform](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.uniform.Uniform)

**产品支持情况**：

<!-- npu="910b" id1640 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1640 -->
<!-- npu="A3" id1641 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1641 -->
<!-- npu="950" id1642 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1642 -->

<!-- npu="950" id1435 -->
**限制与说明**： 在<term>Ascend 950DT系列产品</term>上，随机数生成行为与GPU实现一致，生成结果与<term>Atlas A2训练系列产品</term>/<term>Atlas A3训练系列产品</term>不同。
<!-- end id1435 -->

<a class="method_anchor" id="torch_distributions_uniform_Uniform_arg_constraints"></a>

> <font size="3">arg_constraints()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.uniform.Uniform.arg_constraints](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.uniform.Uniform.arg_constraints)

**产品支持情况**：

<!-- npu="910b" id1210 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1210 -->
<!-- npu="A3" id1211 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1211 -->
<!-- npu="950" id1212 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1212 -->

</div>

<a class="method_anchor" id="torch_distributions_uniform_Uniform_cdf"></a>

> <font size="3">cdf()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.uniform.Uniform.cdf](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.uniform.Uniform.cdf)

**产品支持情况**：

<!-- npu="910b" id1213 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1213 -->
<!-- npu="A3" id1214 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1214 -->
<!-- npu="950" id1215 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1215 -->

</div>

<a class="method_anchor" id="torch_distributions_uniform_Uniform_entropy"></a>

> <font size="3">entropy()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.uniform.Uniform.entropy](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.uniform.Uniform.entropy)

**产品支持情况**：

<!-- npu="910b" id1216 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1216 -->
<!-- npu="A3" id1217 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1217 -->
<!-- npu="950" id1218 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1218 -->

</div>

<a class="method_anchor" id="torch_distributions_uniform_Uniform_expand"></a>

> <font size="3">expand()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.uniform.Uniform.expand](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.uniform.Uniform.expand)

**产品支持情况**：

<!-- npu="910b" id1219 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1219 -->
<!-- npu="A3" id1220 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1220 -->
<!-- npu="950" id1221 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1221 -->

</div>

<a class="method_anchor" id="torch_distributions_uniform_Uniform_has_rsample"></a>

> <font size="3">has_rsample()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.uniform.Uniform.has_rsample](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.uniform.Uniform.has_rsample)

**产品支持情况**：

<!-- npu="910b" id1222 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1222 -->
<!-- npu="A3" id1223 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1223 -->
<!-- npu="950" id1224 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1224 -->

</div>

<a class="method_anchor" id="torch_distributions_uniform_Uniform_icdf"></a>

> <font size="3">icdf()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.uniform.Uniform.icdf](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.uniform.Uniform.icdf)

**产品支持情况**：

<!-- npu="910b" id1225 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1225 -->
<!-- npu="A3" id1226 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1226 -->
<!-- npu="950" id1227 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1227 -->

</div>

<a class="method_anchor" id="torch_distributions_uniform_Uniform_log_prob"></a>

> <font size="3">log_prob()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.uniform.Uniform.log_prob](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.uniform.Uniform.log_prob)

**产品支持情况**：

<!-- npu="910b" id1228 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1228 -->
<!-- npu="A3" id1229 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1229 -->
<!-- npu="950" id1230 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1230 -->

</div>

<a class="method_anchor" id="torch_distributions_uniform_Uniform_mean"></a>

> <font size="3">mean()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.uniform.Uniform.mean](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.uniform.Uniform.mean)

**产品支持情况**：

<!-- npu="910b" id1231 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1231 -->
<!-- npu="A3" id1232 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1232 -->
<!-- npu="950" id1233 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1233 -->

</div>

<a class="method_anchor" id="torch_distributions_uniform_Uniform_mode"></a>

> <font size="3">mode()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.uniform.Uniform.mode](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.uniform.Uniform.mode)

**产品支持情况**：

<!-- npu="910b" id1234 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1234 -->
<!-- npu="A3" id1235 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1235 -->
<!-- npu="950" id1236 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1236 -->

</div>

<a class="method_anchor" id="torch_distributions_uniform_Uniform_rsample"></a>

> <font size="3">rsample()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.uniform.Uniform.rsample](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.uniform.Uniform.rsample)

**产品支持情况**：

<!-- npu="910b" id1237 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1237 -->
<!-- npu="A3" id1238 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1238 -->
<!-- npu="950" id1239 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1239 -->

</div>

<a class="method_anchor" id="torch_distributions_uniform_Uniform_stddev"></a>

> <font size="3">stddev()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.uniform.Uniform.stddev](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.uniform.Uniform.stddev)

**产品支持情况**：

<!-- npu="910b" id1240 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1240 -->
<!-- npu="A3" id1241 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1241 -->
<!-- npu="950" id1242 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1242 -->

</div>

<a class="method_anchor" id="torch_distributions_uniform_Uniform_support"></a>

> <font size="3">support()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.uniform.Uniform.support](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.uniform.Uniform.support)

**产品支持情况**：

<!-- npu="910b" id1243 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1243 -->
<!-- npu="A3" id1244 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1244 -->
<!-- npu="950" id1245 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1245 -->

</div>

<a class="method_anchor" id="torch_distributions_uniform_Uniform_variance"></a>

> <font size="3">variance()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.uniform.Uniform.variance](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.uniform.Uniform.variance)

**产品支持情况**：

<!-- npu="910b" id1246 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1246 -->
<!-- npu="A3" id1247 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1247 -->
<!-- npu="950" id1248 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1248 -->

</div>

</div>

## VonMises

### <code><i>class</i></code> torch.distributions.von_mises.VonMises

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.von_mises.VonMises](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.von_mises.VonMises)

**产品支持情况**：

<!-- npu="910b" id1249 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1249 -->
<!-- npu="A3" id1250 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1250 -->
<!-- npu="950" id1251 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1251 -->

<a class="method_anchor" id="torch_distributions_von_mises_VonMises_arg_constraints"></a>

> <font size="3">arg_constraints()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.von_mises.VonMises.arg_constraints](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.von_mises.VonMises.arg_constraints)

**产品支持情况**：

<!-- npu="910b" id1252 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1252 -->
<!-- npu="A3" id1253 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1253 -->
<!-- npu="950" id1254 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1254 -->

</div>

<!-- npu="910b,A3" id1552 -->
<a class="method_anchor" id="torch_distributions_von_mises_VonMises_expand"></a>

> <font size="3">expand()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.von_mises.VonMises.expand](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.von_mises.VonMises.expand)

**产品支持情况**：
<!-- end id1552 -->

<!-- npu="910b" id1255 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1255 -->
<!-- npu="A3" id1256 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1256 -->

<!-- npu="910b,A3" id1553 -->
</div>
<!-- end id1553 -->

<a class="method_anchor" id="torch_distributions_von_mises_VonMises_has_rsample"></a>

> <font size="3">has_rsample()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.von_mises.VonMises.has_rsample](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.von_mises.VonMises.has_rsample)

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

</div>

<a class="method_anchor" id="torch_distributions_von_mises_VonMises_log_prob"></a>

> <font size="3">log_prob()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.von_mises.VonMises.log_prob](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.von_mises.VonMises.log_prob)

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

</div>

<a class="method_anchor" id="torch_distributions_von_mises_VonMises_mean"></a>

> <font size="3">mean()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.von_mises.VonMises.mean](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.von_mises.VonMises.mean)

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

</div>

<a class="method_anchor" id="torch_distributions_von_mises_VonMises_mode"></a>

> <font size="3">mode()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.von_mises.VonMises.mode](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.von_mises.VonMises.mode)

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

</div>

<a class="method_anchor" id="torch_distributions_von_mises_VonMises_sample"></a>

> <font size="3">sample()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.von_mises.VonMises.sample](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.von_mises.VonMises.sample)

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

</div>

<a class="method_anchor" id="torch_distributions_von_mises_VonMises_support"></a>

> <font size="3">support()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.von_mises.VonMises.support](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.von_mises.VonMises.support)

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

</div>

<a class="method_anchor" id="torch_distributions_von_mises_VonMises_variance"></a>

> <font size="3">variance()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.von_mises.VonMises.variance](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.von_mises.VonMises.variance)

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

</div>

</div>

## Weibull

### <code><i>class</i></code> torch.distributions.weibull.Weibull

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.weibull.Weibull](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.weibull.Weibull)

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

<a class="method_anchor" id="torch_distributions_weibull_Weibull_arg_constraints"></a>

> <font size="3">arg_constraints()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.weibull.Weibull.arg_constraints](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.weibull.Weibull.arg_constraints)

**产品支持情况**：

<!-- npu="910b" id1282 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1282 -->
<!-- npu="A3" id1283 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1283 -->
<!-- npu="950" id1284 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1284 -->

</div>

<a class="method_anchor" id="torch_distributions_weibull_Weibull_entropy"></a>

> <font size="3">entropy()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.weibull.Weibull.entropy](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.weibull.Weibull.entropy)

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

<!-- npu="910b,A3" id1554 -->
<a class="method_anchor" id="torch_distributions_weibull_Weibull_expand"></a>

> <font size="3">expand()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.weibull.Weibull.expand](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.weibull.Weibull.expand)

**产品支持情况**：
<!-- end id1554 -->

<!-- npu="910b" id1288 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1288 -->
<!-- npu="A3" id1289 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1289 -->

<!-- npu="910b,A3" id1555 -->
</div>
<!-- end id1555 -->

<a class="method_anchor" id="torch_distributions_weibull_Weibull_mean"></a>

> <font size="3">mean()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.weibull.Weibull.mean](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.weibull.Weibull.mean)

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

<a class="method_anchor" id="torch_distributions_weibull_Weibull_mode"></a>

> <font size="3">mode()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.weibull.Weibull.mode](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.weibull.Weibull.mode)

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

<a class="method_anchor" id="torch_distributions_weibull_Weibull_support"></a>

> <font size="3">support()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.weibull.Weibull.support](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.weibull.Weibull.support)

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

</div>

<a class="method_anchor" id="torch_distributions_weibull_Weibull_variance"></a>

> <font size="3">variance()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.weibull.Weibull.variance](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.weibull.Weibull.variance)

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

</div>

</div>

## Wishart

<!-- npu="910b,A3,950" id1556 -->
### <code><i>class</i></code> torch.distributions.wishart.Wishart
<!-- end id1556 -->

<div style="margin-left: 2em">

<!-- npu="910b,A3" id1557 -->
**原生文档**：[torch.distributions.wishart.Wishart](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.wishart.Wishart)

**产品支持情况**：
<!-- end id1557 -->

<!-- npu="910b" id1303 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1303 -->
<!-- npu="A3" id1304 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1304 -->

<a class="method_anchor" id="torch_distributions_wishart_Wishart_arg_constraints"></a>

> <font size="3">arg_constraints()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.wishart.Wishart.arg_constraints](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.wishart.Wishart.arg_constraints)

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

</div>

<a class="method_anchor" id="torch_distributions_wishart_Wishart_covariance_matrix"></a>

> <font size="3">covariance_matrix()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.wishart.Wishart.covariance_matrix](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.wishart.Wishart.covariance_matrix)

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

</div>

<a class="method_anchor" id="torch_distributions_wishart_Wishart_entropy"></a>

> <font size="3">entropy()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.wishart.Wishart.entropy](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.wishart.Wishart.entropy)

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

</div>

<a class="method_anchor" id="torch_distributions_wishart_Wishart_expand"></a>

> <font size="3">expand()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.wishart.Wishart.expand](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.wishart.Wishart.expand)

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

</div>

<a class="method_anchor" id="torch_distributions_wishart_Wishart_has_rsample"></a>

> <font size="3">has_rsample()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.wishart.Wishart.has_rsample](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.wishart.Wishart.has_rsample)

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

</div>

<!-- npu="910b,A3" id1558 -->
<a class="method_anchor" id="torch_distributions_wishart_Wishart_log_prob"></a>

> <font size="3">log_prob()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.wishart.Wishart.log_prob](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.wishart.Wishart.log_prob)

**产品支持情况**：
<!-- end id1558 -->

<!-- npu="910b" id1321 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1321 -->
<!-- npu="A3" id1322 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1322 -->

<!-- npu="910b,A3" id1559 -->
</div>
<!-- end id1559 -->

<a class="method_anchor" id="torch_distributions_wishart_Wishart_mean"></a>

> <font size="3">mean()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.wishart.Wishart.mean](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.wishart.Wishart.mean)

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

</div>

<!-- npu="910b,A3" id1560 -->
<a class="method_anchor" id="torch_distributions_wishart_Wishart_mode"></a>

> <font size="3">mode()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.wishart.Wishart.mode](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.wishart.Wishart.mode)

**产品支持情况**：
<!-- end id1560 -->

<!-- npu="910b" id1327 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1327 -->
<!-- npu="A3" id1328 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1328 -->

<!-- npu="910b,A3" id1561 -->
</div>
<!-- end id1561 -->

<!-- npu="910b,A3" id1562 -->
<a class="method_anchor" id="torch_distributions_wishart_Wishart_precision_matrix"></a>

> <font size="3">precision_matrix()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.wishart.Wishart.precision_matrix](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.wishart.Wishart.precision_matrix)

**产品支持情况**：
<!-- end id1562 -->

<!-- npu="910b" id1330 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1330 -->
<!-- npu="A3" id1331 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1331 -->

<!-- npu="910b,A3" id1563 -->
</div>
<!-- end id1563 -->

<!-- npu="910b,A3" id1564 -->
<a class="method_anchor" id="torch_distributions_wishart_Wishart_rsample"></a>

> <font size="3">rsample()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.wishart.Wishart.rsample](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.wishart.Wishart.rsample)

**产品支持情况**：
<!-- end id1564 -->

<!-- npu="910b" id1333 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1333 -->
<!-- npu="A3" id1334 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1334 -->

<!-- npu="910b,A3" id1565 -->
</div>
<!-- end id1565 -->

<!-- npu="910b,A3" id1566 -->
<a class="method_anchor" id="torch_distributions_wishart_Wishart_scale_tril"></a>

> <font size="3">scale_tril()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.wishart.Wishart.scale_tril](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.wishart.Wishart.scale_tril)

**产品支持情况**：
<!-- end id1566 -->

<!-- npu="910b" id1336 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1336 -->
<!-- npu="A3" id1337 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1337 -->

<!-- npu="910b,A3" id1567 -->
</div>
<!-- end id1567 -->

<!-- npu="910b,A3" id1568 -->
<a class="method_anchor" id="torch_distributions_wishart_Wishart_support"></a>

> <font size="3">support()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.wishart.Wishart.support](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.wishart.Wishart.support)

**产品支持情况**：
<!-- end id1568 -->

<!-- npu="910b" id1339 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1339 -->
<!-- npu="A3" id1340 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1340 -->

<!-- npu="910b,A3" id1569 -->
</div>
<!-- end id1569 -->

<a class="method_anchor" id="torch_distributions_wishart_Wishart_variance"></a>

> <font size="3">variance()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.wishart.Wishart.variance](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.wishart.Wishart.variance)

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

</div>

</div>

## KL Divergence

### torch.distributions.kl.kl_divergence

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.kl.kl_divergence](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.kl.kl_divergence)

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

</div>

### torch.distributions.kl.register_kl

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.kl.register_kl](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.kl.register_kl)

**产品支持情况**：

<!-- npu="910b" id1601 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1601 -->
<!-- npu="A3" id1602 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1602 -->
<!-- npu="950" id1603 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1603 -->

</div>

## Transforms

### <code><i>class</i></code> torch.distributions.transforms.AbsTransform

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.transforms.AbsTransform](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.transforms.AbsTransform)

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

<!-- npu="950" id1432 -->
**限制与说明**： <term>Ascend 950DT系列产品</term>：不支持complex64、complex128
<!-- end id1432 -->

</div>

### <code><i>class</i></code> torch.distributions.transforms.AffineTransform

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.transforms.AffineTransform](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.transforms.AffineTransform)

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

</div>

### <code><i>class</i></code> torch.distributions.transforms.CatTransform

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.transforms.CatTransform](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.transforms.CatTransform)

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

</div>

### <code><i>class</i></code> torch.distributions.transforms.ComposeTransform

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.transforms.ComposeTransform](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.transforms.ComposeTransform)

**产品支持情况**：

<!-- npu="910b" id1604 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1604 -->
<!-- npu="A3" id1605 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1605 -->
<!-- npu="950" id1606 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1606 -->

</div>

<!-- npu="910b,A3" id1570 -->
### <code><i>class</i></code> torch.distributions.transforms.CorrCholeskyTransform

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.transforms.CorrCholeskyTransform](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.transforms.CorrCholeskyTransform)

**产品支持情况**：
<!-- end id1570 -->

<!-- npu="910b" id1357 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1357 -->
<!-- npu="A3" id1358 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1358 -->

<!-- npu="910b,A3" id1571 -->
</div>
<!-- end id1571 -->

### <code><i>class</i></code> torch.distributions.CumulativeDistributionTransform

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.CumulativeDistributionTransform](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.transforms.CumulativeDistributionTransform)

**产品支持情况**：

<!-- npu="910b" id1646 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1646 -->
<!-- npu="A3" id1647 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1647 -->
<!-- npu="950" id1648 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1648 -->

</div>

### <code><i>class</i></code> torch.distributions.transforms.ExpTransform

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.transforms.ExpTransform](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.transforms.ExpTransform)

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

</div>

### <code><i>class</i></code> torch.distributions.transforms.IndependentTransform

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.transforms.IndependentTransform](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.transforms.IndependentTransform)

**产品支持情况**：

<!-- npu="910b" id1607 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1607 -->
<!-- npu="A3" id1608 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1608 -->
<!-- npu="950" id1609 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1609 -->

</div>

### <code><i>class</i></code> torch.distributions.transforms.LowerCholeskyTransform

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.transforms.LowerCholeskyTransform](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.transforms.LowerCholeskyTransform)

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

</div>

### <code><i>class</i></code> torch.distributions.transforms.PositiveDefiniteTransform

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.transforms.PositiveDefiniteTransform](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.transforms.PositiveDefiniteTransform)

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

</div>

### <code><i>class</i></code> torch.distributions.transforms.PowerTransform

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.transforms.PowerTransform](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.transforms.PowerTransform)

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

</div>

### <code><i>class</i></code> torch.distributions.transforms.ReshapeTransform

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.transforms.ReshapeTransform](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.transforms.ReshapeTransform)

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

</div>

### <code><i>class</i></code> torch.distributions.transforms.SigmoidTransform

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.transforms.SigmoidTransform](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.transforms.SigmoidTransform)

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

</div>

### <code><i>class</i></code> torch.distributions.transforms.SoftplusTransform

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.transforms.SoftplusTransform](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.transforms.SoftplusTransform)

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

</div>

### <code><i>class</i></code> torch.distributions.transforms.TanhTransform

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.transforms.TanhTransform](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.transforms.TanhTransform)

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

</div>

### <code><i>class</i></code> torch.distributions.transforms.SoftmaxTransform

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.transforms.SoftmaxTransform](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.transforms.SoftmaxTransform)

**产品支持情况**：

<!-- npu="910b" id1387 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1387 -->
<!-- npu="A3" id1388 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1388 -->
<!-- npu="950" id1389 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1389 -->

</div>

### <code><i>class</i></code> torch.distributions.transforms.StackTransform

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.transforms.StackTransform](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.transforms.StackTransform)

**产品支持情况**：

<!-- npu="910b" id1384 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1384 -->
<!-- npu="A3" id1385 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1385 -->
<!-- npu="950" id1386 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1386 -->

</div>

### <code><i>class</i></code> torch.distributions.transforms.StickBreakingTransform

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.transforms.StickBreakingTransform](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.transforms.StickBreakingTransform)

**产品支持情况**：

<!-- npu="910b" id1390 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1390 -->
<!-- npu="A3" id1391 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1391 -->
<!-- npu="950" id1392 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1392 -->

</div>

### <code><i>class</i></code> torch.distributions.transforms.Transform

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.Transform](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.transforms.Transform)

**产品支持情况**：

<!-- npu="910b" id1637 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1637 -->
<!-- npu="A3" id1638 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1638 -->
<!-- npu="950" id1639 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1639 -->

<a class="method_anchor" id="torch_distributions_transforms_Transform_inv"></a>

> <font size="3">inv()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.transforms.Transform.inv](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.transforms.Transform.inv)

**产品支持情况**：

<!-- npu="910b" id1393 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1393 -->
<!-- npu="A3" id1394 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1394 -->
<!-- npu="950" id1395 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1395 -->

</div>

<a class="method_anchor" id="torch_distributions_transforms_Transform_sign"></a>

> <font size="3">sign()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.transforms.Transform.sign](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.transforms.Transform.sign)

**产品支持情况**：

<!-- npu="910b" id1396 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1396 -->
<!-- npu="A3" id1397 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1397 -->
<!-- npu="950" id1398 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1398 -->

</div>

<a class="method_anchor" id="torch_distributions_transforms_Transform_log_abs_det_jacobian"></a>

> <font size="3">log_abs_det_jacobian()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.transforms.Transform.log_abs_det_jacobian](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.transforms.Transform.log_abs_det_jacobian)

**产品支持情况**：

<!-- npu="910b" id1399 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1399 -->
<!-- npu="A3" id1400 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1400 -->
<!-- npu="950" id1401 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1401 -->

</div>

<a class="method_anchor" id="torch_distributions_transforms_Transform_forward_shape"></a>

> <font size="3">forward_shape()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.transforms.Transform.forward_shape](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.transforms.Transform.forward_shape)

**产品支持情况**：

<!-- npu="910b" id1402 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1402 -->
<!-- npu="A3" id1403 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1403 -->
<!-- npu="950" id1404 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1404 -->

</div>

<a class="method_anchor" id="torch_distributions_transforms_Transform_inverse_shape"></a>

> <font size="3">inverse_shape()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.transforms.Transform.inverse_shape](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.transforms.Transform.inverse_shape)

**产品支持情况**：

<!-- npu="910b" id1405 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1405 -->
<!-- npu="A3" id1406 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1406 -->
<!-- npu="950" id1407 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1407 -->

</div>

</div>

## Constraints

### <code><i>class</i></code> torch.distributions.constraints.Constraint

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.constraints.Constraint](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.constraints.Constraint)

**产品支持情况**：

<!-- npu="910b" id1574 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1574 -->
<!-- npu="A3" id1575 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1575 -->
<!-- npu="950" id1576 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1576 -->

<a class="method_anchor" id="torch_distributions_constraints_Constraint_check"></a>

> <font size="3">check()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.constraints.Constraint.check](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.constraints.Constraint.check)

**产品支持情况**：

<!-- npu="910b" id1577 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1577 -->
<!-- npu="A3" id1578 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1578 -->
<!-- npu="950" id1579 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1579 -->

</div>

</div>

### torch.distributions.constraints.cat

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.constraints.cat](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.constraints.cat)

**产品支持情况**：

<!-- npu="910b" id1420 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1420 -->
<!-- npu="A3" id1421 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1421 -->
<!-- npu="950" id1422 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1422 -->

</div>

### torch.distributions.constraints.dependent_property

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.constraints.dependent_property](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.constraints.dependent_property)

**产品支持情况**：

<!-- npu="910b" id1408 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1408 -->
<!-- npu="A3" id1409 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1409 -->
<!-- npu="950" id1410 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1410 -->

</div>

### torch.distributions.constraints.greater_than

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.constraints.greater_than](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.constraints.greater_than)

**产品支持情况**：

<!-- npu="910b" id1411 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1411 -->
<!-- npu="A3" id1412 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1412 -->
<!-- npu="950" id1413 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1413 -->

</div>

### torch.distributions.constraints.is_dependent

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.constraints.is_dependent](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.constraints.is_dependent)

**产品支持情况**：

<!-- npu="910b" id1580 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1580 -->
<!-- npu="A3" id1581 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1581 -->
<!-- npu="950" id1582 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1582 -->

</div>

### torch.distributions.constraints.less_than

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.constraints.less_than](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.constraints.less_than)

**产品支持情况**：

<!-- npu="910b" id1414 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1414 -->
<!-- npu="A3" id1415 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1415 -->
<!-- npu="950" id1416 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1416 -->

</div>

### torch.distributions.constraints.multinomial

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.constraints.multinomial](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.constraints.multinomial)

**产品支持情况**：

<!-- npu="910b" id1417 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1417 -->
<!-- npu="A3" id1418 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1418 -->
<!-- npu="950" id1419 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1419 -->

</div>

### torch.distributions.constraints.stack

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.constraints.stack](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.constraints.stack)

**产品支持情况**：

<!-- npu="910b" id1423 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1423 -->
<!-- npu="A3" id1424 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1424 -->
<!-- npu="950" id1425 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1425 -->

</div>

## Constraint Registry

### <code><i>class</i></code> torch.distributions.constraint_registry.ConstraintRegistry

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.constraint_registry.ConstraintRegistry](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.constraint_registry.ConstraintRegistry)

**产品支持情况**：

<!-- npu="910b" id1426 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1426 -->
<!-- npu="A3" id1427 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1427 -->
<!-- npu="950" id1428 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1428 -->

<!-- npu="910b,A3" id1572 -->
<a class="method_anchor" id="torch_distributions_constraint_registry_ConstraintRegistry_register"></a>

> <font size="3">register()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.constraint_registry.ConstraintRegistry.register](https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.constraint_registry.ConstraintRegistry.register)

**产品支持情况**：
<!-- end id1572 -->

<!-- npu="910b" id1429 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1429 -->
<!-- npu="A3" id1430 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1430 -->

<!-- npu="910b,A3" id1573 -->
</div>
<!-- end id1573 -->

</div>

### torch.distributions.utils.broadcast_all

<div style="margin-left: 2em">

**原生文档**：[torch.distributions.utils.broadcast_all](https://docs.pytorch.org/docs/2.15/generated/torch.distributions.utils.broadcast_all.html#torch.distributions.utils.broadcast_all)

**产品支持情况**：

<!-- npu="910b" id1610 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1610 -->
<!-- npu="A3" id1611 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1611 -->
<!-- npu="950" id1612 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1612 -->

</div>
