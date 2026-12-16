"""CI 侧机型筛选规则(镜像运行时 ``_get_tests_dict`` 的内联实现)。

运行时 ``torch_npu/testing/__init__.py::_get_tests_dict`` 在加载
``.pytorch-disabled-tests*.json`` 时就地实现了两条规则:

* ``_is_910A()``: ``get_device_name`` 含 ``Ascend910A``/``Ascend910P`` 即 910A;
* ``_filter_json()``: 平台字段(``value[1]``)命中"另一机型"的条目被丢弃。

该文件属于业务代码, CI 不改动它, 因此本模块按原表达式逐字镜像上述规则,
供 collect/worker 侧的 ``pt_disabled_matcher.py`` 使用; 一致性由
``tests/test_pt_disabled_matcher.py`` 对真实清单逐条比对钉死(镜像漂移即测试失败)。

除本模块外不得再出现机型判定规则的副本。
"""

CHIP_910A = "910A"
CHIP_A2 = "A2"

# 运行时表达式的平台字段缺失/不可解释时的哨兵
_NO_PLATFORM = object()


def chip_from_device_name(device_name):
    """把 ``torch_npu.npu.get_device_name()`` 的输出映射为机型标记。"""
    if "Ascend910A" in device_name or "Ascend910P" in device_name:
        return CHIP_910A
    return CHIP_A2


def _platform_field(value):
    """取运行时表达式里的 ``value[1]``, 无法按该形状解释时返回 ``_NO_PLATFORM``。

    运行时表达式假定 value 是 ``(url, platforms)`` 二元组。上游清单属于信任
    边界外的输入, 若出现 dict / 数值 / null 等形态, 直接取 ``[1]`` 会抛
    ``KeyError``/``TypeError`` 并让调用方整个作业崩溃; 这里只对 list/tuple/str
    按原表达式求值, 其余形态视为"无法判定"。
    """
    if isinstance(value, (list, tuple, str)) and len(value) > 1:
        return value[1]
    return _NO_PLATFORM


def is_platform_field_supported(value) -> bool:
    """value 是否具有运行时表达式可解释的 ``(url, platforms)`` 形态。"""
    return _platform_field(value) is not _NO_PLATFORM


def filter_disabled_by_chip(data, chip):
    """返回 ``data`` 中在 ``chip`` 上生效的条目。

    丢弃条件是"平台字段里出现另一机型"; ``other in value[1]`` 对 list 是元素
    精确匹配, 对字符串是子串匹配 —— 与运行时表达式一致。元素少于两个、或
    形态不可解释(非 list/tuple/str)的条目一并丢弃: 前者运行时本就丢弃, 后者
    运行时表达式会崩溃, 此处按"不启用该条"降级, 宁可多跑不可误杀。
    """
    other = CHIP_A2 if chip == CHIP_910A else CHIP_910A
    kept = {}
    for key, val in data.items():
        platform = _platform_field(val)
        if platform is _NO_PLATFORM:
            continue
        if platform and other in platform:
            continue
        kept[key] = val
    return kept


def filter_disabled_all_chips(data):
    """返回在**所有**机型上都生效的条目(两种机型过滤结果的交集)。

    collect 阶段无法得知执行分片的实际卡型, 只允许剔除与机型无关的条目;
    带机型限制的条目留给 worker 按真实卡型裁决 —— 宁可多跑不可误杀。
    """
    on_910a = filter_disabled_by_chip(data, CHIP_910A)
    on_a2 = filter_disabled_by_chip(data, CHIP_A2)
    return {key: on_910a[key] for key in on_910a.keys() & on_a2.keys()}
