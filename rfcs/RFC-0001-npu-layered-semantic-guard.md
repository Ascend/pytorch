# RFC-0001: NPU 运行时语义分层看护体系（Layered Semantic Guard for torch_npu）

| 项 | 内容 |
|---|---|
| RFC 编号 | RFC-0001 |
| 标题 | NPU 运行时语义分层看护体系（Layered Semantic Guard for torch_npu） |
| 状态 | Draft（讨论稿） |
| 提案人 | 一致性看护专项组 |
| 目标仓库 | Ascend/pytorch（torch_npu） |
| 目标版本 | torch_npu 2.13 ~ 2.17 线（上游 PyTorch 2.17.0a0 为当前基线） |
| 创建日期 | 2026-12-19 |
| 关联原型 | `test/npu_guard/`（本 RFC 配套原型，约 37 个测试方法、3 个 PR 静态门禁、5 个运行时文件） |
| 关联机制 | `ci/access_control_test.py`、`ci/access_control/test_manager.py`、`ci/access_control/strategy/core.py`、`test/run_test.py` |

> **图例说明**：本文的 UML 图使用 **Mermaid** 语法（GitCode 若未渲染，可复制到 mermaid.live 查看）；每张图后用文字重述关键语义，保证不依赖渲染也能评审。

---

## 0. 摘要（TL;DR）

**问题**：torch_npu 与上游 PyTorch 的「语义一致性」目前靠**黑盒数值对拍 + 已知差异白名单**兜底：声明面（schema / 注册位置）没有静态门禁，运行时语义（dispatch/meta/fake/view/out/inplace/元信息）没有专项看护，PR 门禁「拦轻活、放重活」，缺口以静默 CPU 回退或静默元信息偏差的形式存在。

**提案**：建立 **「三定律 × 五层 × 三层门禁」** 的看护体系，并在 `test/npu_guard/` 落地：

- **三定律**：声明一致（schema / 注册位置 / 重载 / 别名标注）× 实现一致（dispatch 路径 / 选路 / fallback 可枚举）× 观测一致（数值 / 张量元信息 / 异常 / 别名 / 资源）。
- **五层**：L1 场景 → L2 模块 → L3 接口/Schema → L4 运行时语义 → L5 算子实现；纵向对齐 S0~S7 与六个断点 D0~D5（入口解析 → Keyset → 查表 → 包装再分发 → 后端选路 → kernel 内语义）。
- **差异感知**：上游快照 + 当前 NPU 声明 + 运行时观测三方对账，差异按「维度 / 类别 / 严重度 / 静默性」分类；**基线快照 + 带 `reason_code/owner/expiry` 的豁免 + 棘轮规则**（新差异必红、过期必红、修复必须删豁免）。
- **执行验证**：静态门禁（PR 阻断，无 torch/NPU 依赖，秒级）→ 运行时契约（Nightly 观察 2 周后升 PR）→ 风险探针（opt-in）→ 场景 golden / 全量套件（Release 签字）。
- **本轮原型**：`test/npu_guard/`（静态 18 方法 + 运行时 19 方法）、基线快照（2,598 重载 / 1,561 基名）、注册 5 分类基线（534/112/635/146/134）、152 条 schema 差异豁免、280 条回退/缺失豁免；已接入 PR core（+3 文件）。

**一句话**：把「一致性」从一次性分析，变成**可执行、可追溯、只减不增的门禁**。

---

## 1. 动机

### 1.1 现状数据（2026-12 静态分析，上游 PyTorch 2.17.0a0）

| 维度 | 现状 |
|---|---|
| 上游 aten 声明面 | 2,598 个重载 / 1,561 个基名 |
| NPU 注册面 | op_plugin 1,540 条（official 1,084 / custom 416 / symint 31 / quant 9）+ npu_native 65 条；与上游交集 646 个基名（1,053 个注册基名） |
| 注册位置 5 分类 | 同类 534 / 插件迁移 112 / 复合拆解 635 / 仅回退 146 / 缺失 134 |
| schema 一致率（official 口径） | 一致 946 / 不一致 273 / 未注册 1,379 |
| matched overload 签名差异 | 152 条 / 104 算子：参数名 68、SymInt 66、别名 8、参数个数 4、类型 4、默认值 2 |
| 回退面 | 注册分类：仅回退 146 + 缺失 134；运行时清单复核：295 静默回退 + 84 硬失败（口径见 §6.6） |
| 元信息改写点 | 832 处 / 约 490 个文件（468 处连续化 + 288 处隐式同步） |
| 社区五个运行时插桩套件 | 上游 600 个方法；NPU 仓内**本地副本**仅 198 个（dispatch 32、fake 156、python_dispatch 10；meta / schema_check / proxy_tensor 本地缺失） |
| 社区套件在 NPU 的实际信号 | nightly 已出现 `test/test_meta.py`（#7020）与 `test/test_ops.py::TestFakeTensorNPU`（#7018）失败单（2026-12）：套件会在 NPU 上执行，但不稳、且未形成 PR 门禁 |
| 上游 CI 规模 | 164 个 workflow、69 个 linter、49,276 个 `def test_` 方法；OpInfo 约 561 算子 × 26 项检查 |

### 1.2 四个结构性问题

1. **声明面漂移不可见**：`op_plugin_functions.yaml` / `npu_native_functions.yaml` 与上游 `native_functions.yaml` 没有 diff 门禁；参数名、`SymInt`、别名标注的漂移要到用户报障或关键字传参 TypeError 才暴露。
2. **静默降级没有信号**：未注册的算子走 `TORCH_LIBRARY_IMPL(_, PrivateUse1, m).fallback(npu_cpu_fallback)`，结果 device 仍是 `npu`、数值正确，只 warn 一次；failed/missing 与 fallback 的差别用户无感。
3. **运行时语义是空洞**：社区 `test_dispatch` / `test_schema_check` / `test_meta` / `test_fake_tensor` / `test_python_dispatch` 是白盒抓手，NPU 侧要么缺本地套件、要么只有旧版裁剪副本、要么 PR 不跑；nightly 已出现 `test_meta.py`（#7020）与 `test_ops.py::TestFakeTensorNPU`（#7018）失败单，说明「跑了但不稳，且没有 PR 门禁」。
4. **门禁「拦轻活、放重活」**：PR 上游用例通道 `set +e` 不阻断；nightly 全量 `sys.exit(0)` 永不红；OpInfo 驱动套件被 `SLOW_TEST_BLOCKLIST` 挡在 PR 之外；已知差异登记（4 份清单、7 类错误码仅 31 条）没有 owner/到期。

### 1.3 为什么不能只照搬上游测试

- **注册位置不同**：上游一个 schema 多 dispatch key；NPU 注册在 `PrivateUse1` 单一注册点，且 meta 大量注册在 `npu::` 命名空间（261/263），对 aten 图/FakeTensor 不生效。
- **设备矩阵差异**：`instantiate_device_type_tests` 会为 `privateuse1` 实例化，但 NPU 本地副本（如 `test_fake_tensor.py` 仅 `only_for="cpu"`）在 NPU 上根本不会实例化。
- **上游 CI 没有 NPU**：164 个 workflow 中 0 处 NPU/Ascend runner；唯一 PrivateUse1 通道是 openreg（CPU 参考后端，16 文件 / 288 方法、PR 6 个配置各 1 分片），覆盖不到 NPU 的 1,053 个注册基名。
- **NPU 独有语义面**：`npu_format`（ND/NZ）、format_cast、`resume`、channels_last 拒绝、determinism 四档等，社区没有对应概念，必须自建不变量。

---

## 2. 目标与非目标

### 2.1 目标

- G1：**声明一致**可在 PR 阶段阻断（schema / 注册位置 / 基线完整性）。
- G2：**差异可感知**：每次上游升级、每次注册变更、每次运行时偏差，都能产出可定位到 `op/layer/dimension/category` 的 DiffFinding，并带负责人与处置路径。
- G3：**执行可验证**：静态（秒级）+ 运行时（NPU）+ 场景（golden）三层执行，证据可复现、报告可归档。
- G4：**豁免可收敛**：所有已知差异带 `reason_code/owner/expiry`，新差异零容忍、过期必处理、修复必删条目。
- G5：**渐进落地**：不新建流水线、不阻塞现有发布；用 3 处最小 CI 改动接入，运行时先 Nightly 观察再升 PR。

### 2.2 非目标（本 RFC）

- 不重写所有上游测试；不追求 OpInfo 561×26 全量绿灯（放入 Phase 3/4）。
- 不改变现有算子实现路线与 CANN 能力规划（只做差异路由与登记）。
- 不解决性能回归基准（单独的性能门禁在后续 RFC）。
- 不引入外部依赖（静态门禁仅用 Python 标准库；不依赖 pyyaml/torch）。
- 不在本 RFC 定义 NUM 个新 API；只定义看护工程与门禁流程。

---

## 3. 术语与口径

| 术语 | 定义 |
|---|---|
| **声明一致（Declared）** | NPU 注册的 schema / 重载 / 别名标注 / 注册位置与上游等价 |
| **实现一致（Realized）** | 一次调用的 DispatchKey 序列、命中 kernel、选路与 fallback 落在声明的允许集内、可枚举 |
| **观测一致（Observed）** | 同一入口在 NPU 与 CPU golden 上可观测行为一致（数值 / 元信息 / 异常 / 别名 / 资源） |
| **L1~L5** | 场景 / 模块 / 接口·Schema / 运行时语义 / 算子实现（见 §4） |
| **D0~D5** | 六个断点：入口解析 / Keyset / 查表 / 包装再分发 / 后端选路 / kernel 内语义 |
| **DiffFinding** | 一条差异：`op + layer + dimension + category + detail + severity + silent + route + allowlist_key` |
| **Allowlist** | 已接受的差异/回退清单，每条带 `reason_code / owner / expiry` |
| **棘轮（Ratchet）** | 新差异/回退不登记即红；过期即红；修复后不删条目即红（stale） |
| **静默（silent）** | 不抛错、结果 device/数值正确但语义偏离（如 stride 错、out= 被改 format、fallback） |
| **口径** | 同一指标必须写明统计单元与来源；本 RFC 的 5 分类与 152 条差异见 §6.6 说明 |

---

## 4. 看护分层（Guard Layering）

### 4.1 五层 × 三定律

| 层 | 看护对象 | 声明一致（静态） | 实现一致（动态） | 观测一致（动态对拍） |
|---|---|---|---|---|
| **L1 场景** | 训练/推理/编译/分布式/导出/量化 | 场景清单 + 场景→API→算子映射 | 场景 trace 的 API/Key/kernel/fallback 序列 ⊆ 允许集 | 场景 golden（数值摘要 + 元信息指纹） |
| **L2 模块** | `nn.Module` / `optim` / 序列化 / DataLoader | 导出面、模块↔接口映射 | forward 路径快照 | 输出元信息、参数 format、`state_dict` 往返 |
| **L3 接口/Schema** | 公开 API + aten schema + 注册位置 | **schema diff、注册位置 5 分类、签名基线** | overload 命中一致性 | API 契约（返回形态/异常/out/inplace/关键字传参） |
| **L4 运行时语义** | DispatchKey、meta/fake、view/alias、out/inplace、dtype/autocast、determinism、fallback、元信息/format | 允许路径集合、fallback 白名单、autocast/determinism 声明表 | **dispatch 观察、SchemaCheckMode、fallback 枚举、小算子拼接序列** | **元信息 CPU golden 对拍、meta/fake 推导、数值/异常/别名** |
| **L5 算子实现** | op_plugin 选路与实现 | 算子↔实现↔测试映射、路线标记（acl_op/op_api/ATB/DVM） | 实际选路、`DO_COMPATIBILITY` 回落、多 SoC 分桶 | OpInfo 数值/梯度、`format_list`、dtype 能力矩阵、隐式拷贝/同步计数 |

### 4.2 纵向链路：六个断点（D0~D5）

| 断点 | 位置 | 决策 | 静态证据 | 动态证据 | 看护手段 |
|---|---|---|---|---|---|
| D0 入口解析 | S0/S2 | 选哪个 overload；前端是否改写 | overload 表、patch 表 | 实际 `aten::op.overload` | overload 命中一致性（后续） |
| D1 Keyset | S3 | Autograd/Autocast/ADInplaceOrView/PrivateUse1 组合 | `VariableFallbackKernel.cpp`、`AutoCastOps.cpp` | dispatch dump | `test_dispatch` 表 + PrivateUse1（后续） |
| D2 查表 | S4 | 命中 kernel / composite 拆解 / fallback | 注册表 | kernel 名 + fallback 标记 | SchemaCheckMode + fallback 探针 |
| D3 包装再分发 | S5 | lazy_fusion / jit / base_format | `torchnpugen/gen.py` | 二次 dispatch 记录 | TorchDispatchMode 观察 |
| D4 后端选路 | S6 | aclnn / 旧 ACL / ATB / DVM；版本回落 | acl_op/op_api 标记、实现目录 | ACL op 名 / 版本 | 允许路径集（Phase 2） |
| D5 kernel 内语义 | S6 | format、隐式 contiguous、隐式同步、determinism | 832 处元信息改写点；288 处 item/cpu | format 探针、event 时序、内存增量 | 元信息对拍 + 探针 |

**读法**：D0~D2 是「声明→实现」的翻译层（静态为主），D3~D5 是「实现→硬件」的落地层（动态为主）。现有资产集中在 D5 的数值对拍；本 RFC 把 D2~D5 的语义面补齐。

### 4.3 UML 图 1：分层看护模型

```mermaid
flowchart TB
  subgraph L1["L1 场景层：dynamo / inductor / distributed / export / quantization"]
    direction LR
    L1D["声明：场景 manifest / 场景→API→算子映射"] --- L1R["实现：trace 路径序列"] --- L1O["观测：场景 golden（数值+元信息指纹）"]
  end
  subgraph L2["L2 模块层：nn.Module / optim / serialization"]
    direction LR
    L2D["声明：导出面 / 模块↔接口映射"] --- L2R["实现：forward 路径快照"] --- L2O["观测：输出元信息 / 参数 format / state_dict"]
  end
  subgraph L3["L3 接口/Schema 层：aten schema / 注册位置 / 公开 API"]
    direction LR
    L3D["声明：schema diff / 注册位置 5 分类"] --- L3R["实现：overload 命中一致性"] --- L3O["观测：API 契约（异常/返回/关键字）"]
  end
  subgraph L4["L4 运行时语义层：DispatchKey / meta·fake / view / out·inplace / dtype / fallback"]
    direction LR
    L4D["声明：允许路径集 / fallback 白名单"] --- L4R["实现：dispatch 观察 / SchemaCheckMode"] --- L4O["观测：元信息 / meta·fake / 数值 / 别名"]
  end
  subgraph L5["L5 算子实现层：op_plugin 选路与实现"]
    direction LR
    L5D["声明：算子↔实现↔测试映射 / 路线标记"] --- L5R["实现：选路 aclnn / ACL / ATB / DVM"] --- L5O["观测：OpInfo / 梯度 / format / 隐式拷贝"]
  end
  L1 --> L2 --> L3 --> L4 --> L5
  GATE1["PR 阻断：L3 声明 + 基线完整性 + 注册位置"] -.-> L3
  GATE2["Nightly 观察：L4 运行时契约 + L5 探针"] -.-> L4
  GATE3["Release：L1/L2 场景 golden + 豁免签字"] -.-> L5
```

**文字说明**：五层自上而下是「从用户可感知的工作负载到底层 kernel」的分解；每层都按三定律拆成声明/实现/观测三列。门禁按阶段落位：PR 只阻断 L3 的声明面与基线完整性（快、无硬件依赖）；L4/L5 运行时验证先 Nightly 观察；L1/L2 与全面 OpInfo 在 Release 阶段签字。

---

## 5. 总体架构

### 5.1 UML 图 2：看护工程组件图

```mermaid
flowchart LR
  subgraph SRC["事实源（Source of Truth）"]
    UP["上游 native_functions.yaml 快照<br/>2,598 重载 / 1,561 基名"]
    OP["op_plugin_functions.yaml<br/>1,540 条（四段）"]
    NAT["npu_native_functions.yaml<br/>65 条"]
    RT["torch_npu + NPU 运行时"]
  end
  subgraph ENG["看护工程 test/npu_guard"]
    PARSE["_guard_common.py<br/>解析 / 规范化 / 分类 / diff"]
    GEN["gen_baselines.py<br/>离线生成快照与豁免"]
    BL["baselines/<br/>upstream_schema / registration_baseline / 豁免"]
    ST["static/<br/>test_static_schema / registration / integrity"]
    RTC["runtime/<br/>metainfo / schema_check / dispatch / meta_fake"]
    PRB["runtime/test_runtime_probes.py<br/>opt-in 探针"]
    REP["GateResult / RuntimeReport<br/>（退出码 + 报告）"]
  end
  subgraph CI["CI 通道"]
    PR["PR core（阻断）"]
    NG["Nightly（--all，观察）"]
    REL["Release 签字"]
  end
  UP --> GEN
  OP --> GEN
  NAT --> GEN
  GEN --> BL
  BL --> ST
  OP --> ST
  NAT --> ST
  RT --> RTC
  RT --> PRB
  ST --> REP
  RTC --> REP
  PRB --> REP
  REP --> PR
  REP --> NG
  REP --> REL
```

**文字说明**：上游快照是只读事实源；`gen_baselines.py` 离线生成快照与豁免；`static/` 只读 yaml + 基线（不依赖 torch/NPU）；`runtime/` 驱动真实 NPU 并与 CPU golden/上游 schema 对拍；结果统一为 `GateResult`/`RuntimeReport`，分别喂给 PR 阻断、Nightly 观察与 Release 签字。

### 5.2 UML 图 3：数据模型类图

```mermaid
classDiagram
  class UpstreamSnapshot {
    +string schema
    +string torch_version
    +string native_functions_sha256
    +object ops
  }
  class SchemaRecord {
    +string full
    +string ret
    +string[] dispatch_keys
    +bool composite
    +bool structured
  }
  class ParamSpec {
    +string type
    +string name
    +string default
    +string[] aliases
  }
  class RegistrationBaseline {
    +object classes
    +object stats
    +string torch_version
  }
  class RegistrationClass {
    <<enumeration>>
    same
    plugin
    composite
    fallback
    missing
  }
  class DiffFinding {
    +string op
    +string layer
    +string dimension
    +string category
    +string detail
    +string severity
    +bool silent
    +string route
    +string status
  }
  class AllowlistEntry {
    +string key
    +string reason_code
    +string owner
    +string expiry
    +string category
    +string op
  }
  class GatePolicy {
    +bool strict_allowlist
    +bool expiry_check
    +bool ratchet
    +string[] must_match
  }
  class GateResult {
    +bool passed
    +DiffFinding[] new_findings
    +DiffFinding[] stale_allowlist
    +string[] expired
  }
  class RuntimeReport {
    +string run_id
    +string env
    +string baseline_id
    +DiffFinding[] findings
    +string verdict
  }
  UpstreamSnapshot "1" *-- "many" SchemaRecord : ops
  SchemaRecord "1" *-- "many" ParamSpec : params
  RegistrationBaseline "1" *-- "many" RegistrationClass : classes
  GatePolicy --> GateResult : evaluates
  GateResult --> DiffFinding : contains
  DiffFinding --> AllowlistEntry : matched-by
  RuntimeReport --> DiffFinding : contains
```

**文字说明**：`UpstreamSnapshot` 由 `native_functions.yaml` 生成（含 yaml sha256 指纹）；`RegistrationBaseline` 保存 5 分类基线；`DiffFinding` 是声明/实现/观测三类差异的统一表示；`AllowlistEntry` 通过 key 匹配 finding；`GatePolicy` 决定严格模式/棘轮/到期检查；`GateResult` 驱动 PR 阻断；`RuntimeReport` 携带环境维度（torch/torch_npu/CANN/SoC）供 Nightly 归档。

### 5.3 原型落点（`test/npu_guard/`）

| 文件 | 作用 | 阶段 |
|---|---|---|
| `_guard_common.py` | yaml 子集解析、规范化、差异分类、基线/豁免 IO、NPU 探测 | 基础 |
| `gen_baselines.py` | 离线生成/刷新快照与豁免（`--upstream-root`；`--init-allowlists`） | 基础 |
| `baselines/upstream_schema.json` | 上游重载快照（2,598/1,561，含 sha256） | 基础 |
| `baselines/registration_baseline.json` | 注册 5 分类快照（534/112/635/146/134） | 基础 |
| `baselines/known_schema_diffs.json` | 152 条 schema 差异豁免（带 reason/owner/expiry） | 基础 |
| `baselines/known_registration_exceptions.json` | 280 条回退/缺失豁免 | 基础 |
| `static/test_static_schema.py` | matched overload 签名 parity；37 个核心算子强制零差异 | PR 阻断 |
| `static/test_static_registration.py` | 5 分类不回退；新缺失必须登记；路线标记校验 | PR 阻断 |
| `static/test_static_integrity.py` | 基线/豁免完整性、过期、yaml 可解析 | PR 阻断 |
| `runtime/test_runtime_metainfo.py` | 14 组视图 + to(dtype)/contiguous/empty_like + 别名写入 | Nightly（待升 PR） |
| `runtime/test_runtime_schema_check.py` | SchemaCheckMode 校验 `a!`/out/view | Nightly（待升 PR） |
| `runtime/test_runtime_dispatch.py` | TorchDispatchMode 观察路径、无隐藏 `_to_copy`、PrivateUse1 注册 | Nightly |
| `runtime/test_runtime_meta_fake.py` | FakeTensorMode / meta 推导烟测 | Nightly |
| `runtime/test_runtime_probes.py` | out= 身份/format、NZ as_strided 别名、fallback 严格模式 | opt-in |

---

## 6. 差异感知（Difference Awareness）

目标：**任何偏离都能被发现、被分类、被路由、被记录、被收敛**。

### 6.1 差异来源（事实源）

| 来源 | 内容 | 采集方式 |
|---|---|---|
| 上游声明 | `native_functions.yaml`：重载、参数、返回、别名、dispatch keys、structured | 离线快照（`upstream_schema.json`） |
| NPU 声明 | `op_plugin_functions.yaml` 四段 + `npu_native_functions.yaml` | 每次运行实时解析 |
| 注册事实 | 5 分类（同类/插件迁移/复合拆解/仅回退/缺失）与 route 标记 | 实时分类 + `registration_baseline.json` |
| 运行时观测 | dispatch 序列、kernel 名、元信息、异常、fallback 行为、`npu_format` | NPU 运行时契约/探针（后续 dispatch 基线） |
| 环境 | torch / torch_npu / CANN / SoC 版本 | 报告元数据（后续分桶） |
| CANN 能力 | aclnn 接口是否可用（5 direct / 19 compose / 94 confirm / 41 by-design） | CANN 侧确认 + 扫描脚本 |

### 6.2 差异维度与分类

| 维度 | 检测 | 类别（category） | 静默性 | 严重度 | 默认路由 |
|---|---|---|---|---|---|
| **声明·schema** | matched overload 参数/返回/别名对比 | `param_name` / `type` / `default` / `symint` / `alias` / `params` / `return` | 可能静默（关键字传参/动态形状） | P0/P1 | 修复 yaml 或登记豁免 |
| **声明·注册位置** | 5 分类对比基线 + 新上游算子覆盖 | `same→fallback` / `→missing` / `plugin→composite` / 新 `fallback·missing` | 静默（fallback）或硬错（missing） | P0/P1 | 补注册/补 kernel/声明不支持 |
| **实现·dispatch** | TorchDispatchMode/允许路径集 | 缺失 op、隐藏 `_to_copy`、额外路径、fallback 命中 | 静默（fallback） | P0 | 注册/修正路径/白名单 |
| **实现·选路** | 实际 aclnn/ACL/ATB/DVM vs 声明 | 声明-实现不一致、回边、版本回落 | 多为性能/行为漂移 | P1/P2 | 修正 yaml 标记或实现 |
| **观测·元信息** | CPU golden 对拍 | stride / contiguity / offset / is_view / memory_format / npu_format / version | 静默 | P0 | 修复 kernel/胶水；或 DP 声明 |
| **观测·meta/fake** | FakeTensorMode / meta-vs-eager | 形状/stride 推导错、fake 失败、meta 缺失 | 图模式静默或报错 | P0/P1 | 补 meta / register_fake |
| **观测·行为** | 数值 / 异常 / determinism / autocast | 数值超差、异常类型/文案、静默接受不确定 | 混合 | P1/P2 | 修复或声明 |
| **环境·分桶** | 同断言按 SoC/CANN/版本 | 多 SoC/多 CANN 不一致 | 依赖环境 | P1/P2 | 分桶基线 + 条件豁免 |

> 严重度约定：**P0** = 静默语义错误（别名断裂、stride/format 错、静默 fallback 且影响正确性/可复现性）；**P1** = 功能缺失或显式失败；**P2** = 性能/体验/可观测性；**P3** = 口径噪声/文档。

### 6.3 UML 图 4：差异感知流水线（活动图）

```mermaid
flowchart TD
  A["输入：上游快照 + 当前 NPU yaml + 运行时观测"] --> B["规范化：重载名 / 参数 / 别名 / dispatch keys / 元信息 / 环境"]
  B --> C1["声明差异：schema diff"]
  B --> C2["注册差异：5 分类对比基线"]
  B --> C3["实现差异：dispatch / 选路 / fallback"]
  B --> C4["观测差异：元信息 / meta·fake / 数值 / 异常"]
  C1 --> D["汇总 DiffFinding（layer / dimension / category / severity / silent）"]
  C2 --> D
  C3 --> D
  C4 --> D
  D --> E{"新增或回退？"}
  E -- "否（已登记）" --> F["维持豁免 / 计入存量"]
  E -- "是" --> G{"严重度与路由"}
  G -- "P0 声明破坏 / 静默错" --> H["PR 阻断（static gate）"]
  G -- "运行时偏差" --> I["Nightly 报告 + 责任线 triage"]
  G -- "CANN 能力缺失" --> J["CANN 确认 / 需求单"]
  G -- "平台专属 / 不适用" --> K["显式声明不支持 + 原因码"]
  I --> L["登记豁免（reason_code / owner / expiry）"]
  H --> M["修复：yaml / 注册 / kernel / 胶水 / 测试"]
  L --> M
  J --> M
  K --> M
  M --> N["复测：static / runtime / probes"]
  N --> O["删除豁免 / 刷新基线"]
  O --> P["PR 合并 / 周报 KPI"]
```

**文字说明**：输入统一规范化后按 4 个维度并行 diff，汇总为 `DiffFinding`；已登记差异维持豁免，新增/回退按严重度路由到 PR 阻断、Nightly triage、CANN 需求或「显式不支持」；修复必须复测并删除豁免，最后进入基线刷新与 KPI。

### 6.4 豁免与棘轮机制

豁免条目 schema（`baselines/known_*.json`）：

```json
{
  "key": "aten::add.Tensor|param_name|p1 self->other",
  "reason_code": "SCHEMA-PARAM-NAME",
  "owner": "op_plugin-owner",
  "expiry": "2027-06-30",
  "category": "param_name",
  "op": "add.Tensor",
  "note": "legacy baseline; align schema or renew"
}
```

原因码建议（可扩展）：

| 原因码 | 含义 |
|---|---|
| `SCHEMA-PARAM-NAME` / `SCHEMA-SYMINT` / `SCHEMA-ALIAS` / `SCHEMA-TYPE` / `SCHEMA-DEFAULT` / `SCHEMA-PARAMS` | schema 签名类差异 |
| `REG-FALLBACK` / `REG-MISSING` | 未注册导致的回退/缺失 |
| `REG-PLUGIN-COMPOSITE` | 插件下沉/融合导致的位置差异 |
| `META-NO-KERNEL` / `META-STRIDE-MISMATCH` | meta 推导/缺失 |
| `FAKE-FALLBACK` / `FAKE-STRIDE-MISMATCH` | fake 推导差异 |
| `METADATA-STRIDE` / `METADATA-CONTIG` / `METADATA-FORMAT` / `METADATA-ALIAS` | 输出元信息差异 |
| `DISPATCH-EXTRA-PATH` / `DISPATCH-FALLBACK` | 分发路径差异 |
| `CANN-NOT-IMPLEMENTED` | CANN 无对应接口（待自研/需求单） |
| `PLATFORM-UNSUPPORTED` | 平台专属（如 nested/mkldnn/philox/IO/私有量化），显式声明不支持 |
| `ENV-SOC` / `ENV-CANN` | 依赖环境的差异 |

**棘轮规则**（`GatePolicy`）：

1. 新 schema 差异不在 `known_schema_diffs` → **红**；
2. 新 `fallback`/`missing` 不在 `known_registration_exceptions` → **红**；
3. 任意豁免 `expiry < today` → **红**；
4. 已修复但豁免未删（stale）→ 默认**红**（`NPU_GUARD_STRICT_ALLOWLIST=0` 可降级为 warning）；
5. 修复后必须删条目（只减不增）；续期必须在 PR 说明原因与新的到期日。

### 6.5 UML 图 5：差异/豁免生命周期状态机

```mermaid
stateDiagram-v2
  [*] --> Detected: 新差异 / 回退
  Detected --> Triaging: 生成 DiffFinding
  Triaging --> Blocked: P0/P1 且进入 PR 门禁
  Triaging --> Allowlisted: 存量/低优，登记 reason/owner/expiry
  Triaging --> NeedCANN: 需要 CANN 接口确认/实现
  Triaging --> DeclaredUnsupported: 平台专属/不适用
  Blocked --> Fixing: 责任线认领
  Fixing --> Verifying: 提交修改
  Allowlisted --> Fixing: 排期修复
  NeedCANN --> Fixing: CANN 已支持/提供替代
  NeedCANN --> DeclaredUnsupported: CANN 不支持
  DeclaredUnsupported --> [*]: 记录原因码
  Verifying --> Fixed: 复测通过
  Verifying --> Blocked: 复测失败
  Fixed --> [*]: 删除豁免/刷新基线
  Allowlisted --> Expired: 到期未处理
  Expired --> Blocked: 升级为阻断（续期需说明）
  Blocked --> Allowlisted: 例外续期（评审通过）
```

**文字说明**：状态机保证每条差异有唯一归属：要么被修复并从豁免中移除，要么被显式判定为不支持并留原因码，要么带到期日地豁免；到期后自动升级为阻断，防止「跳过即永久」。

### 6.6 口径与对账（重要）

| 指标 | 本 RFC 口径 | 与其他口径的关系 |
|---|---|---|
| schema 差异 152 | **matched overload**（NPU 与上游同名重载）的参数名/类型/默认值/别名/SymInt/返回差异 | 更广的「official 口径」1,197 行含未注册基名与重载缺失；本 RFC 将「未注册/重载缺失」交给注册分类，避免重复计数 |
| 注册 5 分类 534/112/635/146/134 | 基名口径（上游 1,561 基名）；规则：registered→same/plugin；unregistered→composite/fallback/missing | 与 `registration_location.csv` 逐项一致 |
| 回退 146 + 缺失 134 | 注册分类静态口径（哪些算子会落 catch-all fallback / 硬失败） | 运行时清单复核为 295 静默 + 84 硬失败 + 53 误计（判据不同）；RFC 采用「注册分类做门禁、运行时清单做排期」的双口径 |
| meta 82 | official 602 基名中「上游无 meta」的 82 个；其中 37 个为静态真无通路 | 82 作「需验证面」；meta 注册位置 263 处（261 `npu::` + 2 `aten::`） |
| CANN 159 | B135（需新 kernel）∪ 仅回退 146 | 核对结果：5 direct / 19 compose / 94 confirm / 41 by-design；41 不应补 NPU kernel |
| 元信息 832 | 源码级改写调用点（468 连续化 + 288 同步 + 其他），是上界 | 566 行用例矩阵是执行面；14 项待 NPU 实测 |

> 原则：**每个数字必须带口径**；不同口径不得混算。报告中固定输出 `stats + units + source`。

### 6.7 差异路由与责任线

| 差异 | 路由 | 出口 |
|---|---|---|
| schema 参数名/SymInt/别名 | 算子适配线（op_plugin） | 改 yaml 或登记豁免（到期） |
| 注册位置（fallback/missing） | 算子适配线 + 平台能力线 | 补注册/补 kernel；或显式不支持 |
| 分发路径/选路 | 算子适配线 + CI | 允许路径集基线；不改则豁免 |
| 元信息/format/view | 元信息与测试线 | 修 kernel/胶水；补用例 |
| meta/fake | 编译/图模式线 | 补 meta/register_fake；同步上游套件 |
| CANN 能力 | 平台/接口团队 | 5 direct 接入；19 compose；94 确认；41 声明 |
| 场景/CI | 场景与 CI 线 | 场景 golden、门禁灰度、豁免到期 |

---

## 7. 执行验证（Execution Validation）

### 7.1 四类执行

| 执行类 | 何时 | 环境 | 判据（Oracle） | 耗时预算 | 阻断 |
|---|---|---|---|---|---|
| **E1 静态验证** | 每次 PR / push | 无 torch / 无 NPU | 上游快照 + 基线 + 豁免 | 秒级（<1s/文件） | ✅ PR 阻断 |
| **E2 运行时契约** | Nightly（稳定后升 PR） | torch_npu + NPU | CPU golden 元信息、上游 schema、期望路径 | 分钟级 | 先观察，后阻断 |
| **E3 风险探针** | Nightly（opt-in） | torch_npu + NPU | 已知风险断言（out= 身份/format、NZ alias、strict fallback） | 分钟级 | 仅报告 |
| **E4 全量/场景** | Nightly / Release | NPU 多卡/多 SoC | 上游同步套件、OpInfo、场景 golden | 小时级 | Release 签字 |

### 7.2 UML 图 6：PR 门禁时序图（E1）

```mermaid
sequenceDiagram
  autonumber
  actor Dev as 开发者
  participant PR as GitCode PR
  participant CI as CI access_control_test.py
  participant TM as TestMgr / CoreTestStrategy
  participant RT as test/run_test.py
  participant ST as npu_guard/static
  participant BL as baselines/
  Dev->>PR: 提交 commit（改 yaml / 注册 / 测试）
  PR->>CI: 触发 PR UT core job（NPU_CORE=yes）
  CI->>TM: load(modify_files) / analyze()
  TM-->>CI: core 用例 = test/npu ∪ test/npu_guard/static
  CI->>RT: python run_test.py -i ...（-v / shard）
  RT->>ST: 逐个执行 static test
  ST->>BL: 读取 upstream_schema / registration_baseline / 豁免
  ST->>ST: 解析当前 yaml -> 规范化 -> diff / 5 分类
  alt 存在新 schema 差异 / 新 fallback·missing / 豁免过期 / stale
    ST-->>RT: FAIL（列出 op / category / detail / allowlist key）
    RT-->>CI: 非零退出
    CI-->>PR: 门禁红，阻断合并
  else 全部通过
    ST-->>RT: PASS（输出统计）
    RT-->>CI: 0
    CI-->>PR: 门禁绿
    PR-->>Dev: 可合入
  end
```

**文字说明**：PR 的改动文件经 `CoreTestStrategy` 映射为 core 用例集合（`test/npu` + `npu_guard/static`）；`run_test.py` 以子进程执行每个静态测试；静态测试解析仓内 `op_plugin`/`npu_native` yaml，与提交的上游快照/基线/豁免比对；任何新差异、回退、过期或 stale 豁免都会以非零退出阻断合并。

### 7.3 UML 图 7：Nightly 运行时验证时序图（E2/E3）

```mermaid
sequenceDiagram
  autonumber
  participant SCH as Nightly 调度
  participant RUN as run_test.py --all
  participant RT as npu_guard/runtime
  participant NPU as torch_npu + NPU
  participant CPU as CPU golden / 上游 schema
  participant REP as 报告产物
  participant OWN as 责任线
  SCH->>RUN: 定时触发（NPU 环境）
  RUN->>RT: 发现 test/npu_guard/runtime/*
  RT->>NPU: 构造 NPU 张量并调用 API
  RT->>CPU: 构造等价 CPU golden / 读取期望
  CPU-->>RT: 元信息 / 期望值 / schema
  NPU-->>RT: 实际元信息 / 输出 / dispatch 记录
  RT->>RT: 对拍 metainfo / schema_check / dispatch / meta-fake
  alt 发现差异
    RT->>REP: 写入 findings（layer / dimension / op / severity / route）
    REP->>OWN: 周报 / triage
    OWN-->>RT: 登记豁免或修复
  else 全绿
    RT->>REP: 记录 green streak（连续 2 周 -> 建议升 PR）
  end
  opt 探针任务（NPU_GUARD_PROBES=1）
    RT->>NPU: out= 身份/format、NZ as_strided、fallback 严格模式
    RT->>REP: 仅报告（不改变常规红绿）
  end
```

**文字说明**：Nightly 在真实 NPU 上跑运行时契约：同一入口构造 CPU golden（元信息/数值）与 NPU 实际结果对拍；SchemaCheckMode 在调用路径上验证别名/变异；TorchDispatchMode 观察 aten 路径；FakeTensorMode 验证图模式推导。探针任务单独 opt-in，只产出报告。连续 2 周全绿后建议将该文件升入 PR core。

### 7.4 UML 图 8：基线刷新与上游升级时序图

```mermaid
sequenceDiagram
  autonumber
  participant U as 上游 PyTorch
  participant M as 维护者
  participant G as gen_baselines.py
  participant B as baselines/
  participant T as static 测试
  participant R as Reviewers
  U->>M: 新版本 / native_functions.yaml 变更
  M->>G: --upstream-root <pytorch-main>（不使用 --init-allowlists）
  G->>B: 写入 upstream_schema.json + registration_baseline.json
  M->>T: 运行 static 测试
  T-->>M: 新增差异 / 新回退 / 过期豁免 / stale 列表
  M->>M: 修复 yaml / 注册 / kernel 或登记豁免（带 expiry）
  M->>T: 复测通过
  M->>R: 提交 baseline + 豁免变更 PR（说明原因）
  R-->>M: 审核合并
```

**文字说明**：`gen_baselines.py` 刷新快照但不重置豁免；static 测试天然给出「新增/过期/stale」三类清单；修复或登记后复测通过再提交 baseline PR。`--init-allowlists` 只在首次初始化或大整理时使用。

### 7.5 证据、报告与可观测性

- **报告形式**：每次运行输出 `GateResult`（PR）或 `RuntimeReport`（Nightly），包含 `run_id / env{torch, torch_npu, cann, soc} / baseline{sha} / findings[] / summary / verdict`。
- **finding 字段**：`op, layer, dimension, category, detail, severity, silent, route, allowlist_key`。
- **归档**：CI artifacts 保存报告与基线 sha；Nightly 保留历史 trend 用于 KPI。
- **周报**：新增/关闭/过期豁免数；green streak；TOP 差异维度；CANN 待确认清单进度。
- **可复现**：所有命令在 README 给出（`python test/npu_guard/static/...`、`gen_baselines.py --upstream-root ...`）；报告可本地重放。

### 7.6 误报控制与灰度

- **上线即观察**：运行时契约先进 Nightly 观察 2 周；误报率 <5% 且无 override 才升 PR。
- **灰度状态机**（见 §7.7 图 9）：Proposal → Observe → SoftBlock（可 override）→ Block → Release；持续噪声可 Retire。
- **MUST_MATCH 核心清单**：37 个高频算子（add/sub/mul/div/mm/matmul/bmm/relu/sigmoid/tanh/softmax/layer_norm/conv2d/linear/…）强制 schema 零差异。
- **豁免到期与 stale**：默认严格；`NPU_GUARD_STRICT_ALLOWLIST=0` 可在迁移期降级。
- **FP 处理**：误报时优先修断言或加 allowlist（带 expiry）；不得静默跳过（skip 必须带原因与到期）。

### 7.7 UML 图 9：门禁灰度状态机

```mermaid
stateDiagram-v2
  [*] --> Proposal: 新断言/RFC 评审
  Proposal --> Observe: 合入 Nightly（仅报告）
  Observe --> SoftBlock: 连续 2 周通过 且 误报 < 5%
  SoftBlock --> Block: 再观察 2 周（override <= 3 次）
  Block --> Release: 冻结为 Release 基线
  Observe --> Retired: 误报 > 20% 或 override 频繁
  SoftBlock --> Retired: 长期 override
  Block --> Observe: 出现环境问题（降级）
  Retired --> [*]
```

**文字说明**：新断言先观察、再软阻断、再硬阻断，最后进入 Release 基线；降级路径同样明确，避免「一上就红」或「永远观察」。

### 7.8 CI 集成点（最小改动）

| 位置 | 改动 | 效果 |
|---|---|---|
| `ci/access_control/test_manager.py` | `load_core_ut()` 增加 `test/npu_guard/static` glob | core 用例集合包含静态门禁 |
| `ci/access_control/strategy/core.py` | `CoreTestStrategy.core_test_cases` 增加同一 glob | `torch_npu/` 代码变更映射到 guard 静态用例 |
| `ci/access_control_test.py` | `--npu_core` 改**边界匹配**（`test/npu` 与 `test/npu_guard/static`；`yes` 包含、`no` 排除） | 修正 `startswith("test/npu")` 误吞 `npu_guard/runtime` 的问题 |
| nightly | `--all`（`load_all_ut` 自动包含 `test/npu_guard/**`） | 运行时契约自动进入 nightly 发现范围 |
| `pr_test_whitelist.yml` | **不改**（只列上游文件） | 上游同步通道保持现状 |

> 回滚：还原上述 3 个文件并删除 `test/npu_guard/` 即完全回退，不影响既有构建/测试。
> 独立运行时任务（可选）：`cd test && python run_test.py -v -i npu_guard`（或逐个指定 runtime 文件名）。

---

## 8. 落地计划

| 阶段 | 内容 | 出口标准 | 主要责任线 |
|---|---|---|---|
| **Phase 1（本 RFC + 原型）** | `test/npu_guard/` 静态 3 门禁 + 运行时 4 契约 + 1 探针；基线/豁免；3 处 CI 接入 | 静态 18/18 通过；PR core 包含 guard static；基线/豁免闭合 | 一致性看护专项组 + CI 线 |
| **Phase 2（1~2 周）** | NPU CI 跑 runtime 2 周；metainfo/schema_check 升 PR；54 API/171 路径基线化为允许路径集；接入 dispatch 观察断言 | 运行时 4 文件连续 2 周全绿；允许路径集上线 | 元信息/测试线、算子适配线 |
| **Phase 3（1~2 月）** | 同步上游 `test_meta.py`(105)/`test_fake_tensor.py`(310)/`test_python_dispatch.py`(116) 并私有设备实例化；`test_dispatch` 补 PrivateUse1 表；meta 注册迁 `aten::`（或补 aten meta 桥接） | 套件在 NPU 上实例化；meta 缺口 82（37 真缺）有结论 | 编译/图模式线、算子适配线 |
| **Phase 4（季度）** | OpInfo 全量（561×26）与豁免收敛；L1 场景 trace/golden；L2 模块契约；Release 签字与豁免余额 | OpInfo 绿率提升；豁免只减不增；场景 golden 9/9 | 场景线、CI 线、Release 经理 |
| **持续** | 周度豁免清理；上游升级刷新；KPI 周报 | `known_schema_diffs` 152→≤30；豁免 280 年降 50% | 全体 |

### 8.1 KPI

| KPI | 现状 | 目标 |
|---|---|---|
| PR 静态门禁 | 18 方法，阻断 | 保持；误报 <5% |
| `known_schema_diffs` | 152 | ≤30（先清参数名 68 / SymInt 66） |
| 回退/缺失豁免 | 280 | 年降 50%；到期清零或续期 |
| 运行时契约 | 19 方法（未真机） | 2 周内全绿 → 升 PR |
| OpInfo 全绿率 | 3/509（0.6%） | Phase 4 目标 ≥80% |
| 场景 golden | 0 | 9/9 |

---

## 9. 风险与缓解

| 风险 | 影响 | 缓解 |
|---|---|---|
| 上游快照与真实上游版本漂移 | 误报/漏报 | 记录 `native_functions_sha256`；每次升级按 §7.4 刷新；升级前先观察 |
| 豁免清单膨胀（只增不减） | 门禁退化 | 棘轮：stale 必红；到期必红；KPI 追踪；owner 续期需说明 |
| 运行时资产未在真机验证 | 首日红灯/误报 | 先 Nightly 观察 2 周；探针 opt-in；失败先 triage 再决定豁免 |
| 环境（SoC/CANN）差异导致基线不可比 | 结论不稳 | 报告带 env；Phase 2 起按 env 分桶；条件豁免 |
| yaml 解析器覆盖不全（多行签名/注释/版本门） | 误报 | 规范化 + 核心算子 MUST_MATCH 自检 + 基线 sha256；后续可引入原生 yaml 解析（需评估依赖） |
| 静态门禁只覆盖 L3，给人「已守全部」错觉 | 认知偏差 | RFC 明确门禁矩阵与阶段；Nightly 报告持续展示 L4/L5 缺口 |
| 上游测试照搬后大量失败 | 人力消耗 | 先 NL 观察、按 37 真缺 / 高优算子逐个收敛；`unsupported_ops_info_base.yaml` 作为过渡 |
| CI 时长/资源增加 | 影响开发体验 | 静态门禁秒级；运行时只在 Nightly；分片/超时策略 |

---

## 10. 备选方案

| 方案 | 做法 | 优点 | 缺点 | 结论 |
|---|---|---|---|---|
| A 照搬上游测试 | 直接把 `test_meta.py`/`test_fake_tensor.py` 等放进 PR | 复用社区 | NPU 缺 meta/实例化差异；PR 红灯多；无法区分存量/新增 | 仅作 Phase 3 输入，不作门禁 |
| B 纯黑盒数值对拍 | 只做 CPU vs NPU 数值对拍 | 简单 | 抓不到静默元信息/别名/fallback；漏过期/性能 | 否（现有资产正是这个） |
| C 纯静态 lint | 只做 yaml diff/lint | 快、稳 | 抓不到运行时语义（dispatch/meta/元信息） | 否（仅 L3 一部分） |
| D 纯 Nightly 报告 | 全部放 nightly 不阻断 | 不误伤 PR | PR 持续引入漂移；报告无人看 | 否 |
| **E 本 RFC：分层 + 差异感知 + 分级执行** | 静态 PR 阻断 + 运行时灰度 + 探针 + 基线与豁免棘轮 | 快/稳平衡；可追溯；可收敛 | 需要维护基线与豁免 | **采纳** |

---

## 11. 未决问题（请评审）

1. 是否同意把 `rfcs/` 作为本仓库 RFC 目录并采用轻量流程（见 `rfcs/README.md`）？
2. PR 阻断范围是否仅限 L3 静态（schema/注册位置/基线完整性），运行时按 Nightly→PR 灰度？
3. 豁免默认 `expiry` 设为 6 个月是否合适？续期由谁审批（OWNERS / 模块维护者）？
4. 上游快照是否严格跟随 `torch` 版本 pin（2.17.0 线），并每季度刷新一次？
5. 运行时基线是否在 Phase 2 就引入 `(SoC, CANN, torch_npu)` 分桶，还是 Phase 3？
6. L1 场景 golden / L2 模块契约由哪个团队维护、覆盖率目标如何定？
7. 与现有 `unsupported_ops_info_base.yaml`、`torch_npu_schema.json`、`test_unsupported_test_cases` 的关系：是否合并为统一豁免 schema（`reason_code/owner/expiry`）？
8. `90+` 个「待 CANN 确认」算子是否由本 RFC 的差异路由统一跟踪（CANN 需求单/状态回填）？

---

## 12. 参考

- 上游 PyTorch 2.17.0a0：`aten/src/ATen/native/native_functions.yaml`、`test/test_dispatch.py`、`test/test_schema_check.py`、`test/test_meta.py`、`test/test_fake_tensor.py`、`test/test_python_dispatch.py`、`test/test_ops.py`、`torch/testing/_internal/opinfo/core.py`
- 上游 CI：`.github/workflows/{pull,trunk,periodic}.yml`、`.ci/pytorch/test.sh`、`test/run_test.py`、`.lintrunner.toml`
- 本仓库：`third_party/op-plugin/op-plugin/op_plugin/config/op_plugin_functions.yaml`、`torch_npu/csrc/aten/npu_native_functions.yaml`、`test/npu/`、`test/trans_contiguous/`、`ci/access_control_test.py`、`ci/access_control/test_manager.py`、`ci/access_control/strategy/core.py`
- 配套原型：`test/npu_guard/`（README / DESIGN / ci_integration / baselines / static / runtime）
- 配套分析（内部）：分层看护策略 v1、CANN 可用性核对（130+ 回退算子）、上游 PyTorch CI/CD 分层看护、五套运行时插桩套件 × NPU 看护现状

---

## 13. 附录

### 13.1 原型实测（本机，无 torch/NPU）

- `py_compile`：CI 3 文件 + guard 8 测试 + 2 工具全部通过；
- 静态测试：18/18 通过（schema 5、registration 6、integrity 7），<0.2s/文件；
- 运行时：19 方法在无 torch_npu 环境按预期 skip；
- CI 选择模拟：`load_core_ut` 118 文件（115 test/npu + 3 guard static）；`CoreTestStrategy` 命中 118；`--npu_core=yes/no` 边界正确；
- 基线：上游 2,598 重载 / 1,561 基名；注册 5 分类 534/112/635/146/134；schema 差异 152 条；豁免 152 + 280。

### 13.2 运行命令

```bash
# 静态门禁（无 torch / 无 NPU）
python test/npu_guard/static/test_static_schema.py -v
python test/npu_guard/static/test_static_registration.py -v
python test/npu_guard/static/test_static_integrity.py -v

# 运行时契约（需 torch_npu + NPU；无 NPU 自动 skip）
python test/npu_guard/runtime/test_runtime_metainfo.py -v
python test/npu_guard/runtime/test_runtime_schema_check.py -v
python test/npu_guard/runtime/test_runtime_dispatch.py -v
python test/npu_guard/runtime/test_runtime_meta_fake.py -v

# 风险探针（opt-in）
NPU_GUARD_PROBES=1 python test/npu_guard/runtime/test_runtime_probes.py -v

# 走仓内 runner（与 CI 一致）
cd test && python run_test.py -v -i npu_guard/static/test_static_schema
cd test && python run_test.py -v -i npu_guard

# 基线刷新（离线）
python test/npu_guard/gen_baselines.py --upstream-root <pytorch-main>
```

### 13.3 示例报告结构

```json
{
  "schema": "npu-guard-report/1",
  "run_id": "pr-<id>-<sha>-<attempt>",
  "env": {"torch": "2.17.0a0", "torch_npu": "2.17.0", "cann": "8.x", "soc": "Ascend910B"},
  "baseline": {"upstream_sha256": "<64hex>", "schema_diffs": 152, "registration_exceptions": 280},
  "findings": [
    {
      "op": "aten::add.Tensor",
      "layer": "L3",
      "dimension": "declared",
      "category": "param_name",
      "detail": "p1 self->other",
      "severity": "P1",
      "silent": false,
      "route": "PR-block",
      "allowlist_key": "add.Tensor|param_name|p1 self->other"
    }
  ],
  "summary": {"new": 0, "stale": 0, "expired": 0, "passed": true},
  "verdict": "pass"
}
```

### 13.4 RFC 评审清单

- [ ] 分层（L1~L5）与判据（三定律）是否合理、可执行？
- [ ] 差异感知的维度/分类/严重度/路由是否完整？
- [ ] 基线 + 豁免 + 棘轮机制是否能防止「静默漂移」？
- [ ] 执行验证的分级（PR / Nightly / 探针 / Release）与灰度是否可接受？
- [ ] 原型落点（`test/npu_guard/`）与 CI 3 处改动是否可合入？
- [ ] 未决问题（§11）是否有明确决议？
