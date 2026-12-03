# Ascend/pytorch CI 流水线结构参考

## 仓库信息

- **GitHub 仓库**: https://github.com/Ascend/pytorch
- **GitCode 镜像**: https://gitcode.com/Ascend/pytorch
- **CI 工作流目录**: `.github/workflows/`

## 代码 lineage（一个仓库、两条分支、一个上游；判错 lineage = 全盘错判）

| 代码线 | 来源 | 每个 run 的锚点 | 用途 |
|---|---|---|---|
| CI 配置 | `ci-test` 分支（= run.head_sha） | 两次 run 的 head_sha | 只用于排查 workflow/白名单/脚本变更 |
| torch_npu 被测代码 | `master` 分支（torch_npu_ref: master） | `failures.json` 的 `run.torch_npu_short`；历史 run 的 `npu-full-test-summary.json` | **代码回归排查的主路径**：diff 最后通过 run 与首个失败 run 的 build SHA |
| op-plugin 算子实现 | master 的子模块 `third_party/op-plugin`（指针随 "Update op_plugin commit id" 变动） | `contents/third_party/op-plugin?ref=<torch_npu build SHA>` | op-plugin 的变更不出现在 Ascend/pytorch master 的 commit 列表里，必须单独 diff 两个指针并列举其 commit |
| 测试源码 | 上游 pytorch/pytorch | `run.pytorch_version`（upstream-release 链 = torch wheel 的 git_version；nightly-main 链 = 上游 main 当日 commit） | 均不是 run.head_sha |

历史教训：用 run.head_sha（ci-test）的 diff"排除代码回归"会直接漏掉 op-plugin
回归（曾把 A5 matmul fp32 NaN 波次误判为 wheel 漂移）。

## 流水线家族地图（按 workflow 名检索会跨家族串线，必须按链路读文件）

| 家族 | 顶层 workflow | torch 来源 | torch_npu 来源 | 备注 |
|---|---|---|---|---|
| nightly-main（a3/a5） | `nightly-main-full-a3.yml` / `nightly-main-full-a5.yml` | 上游 main 源码构建 | master | 跟踪上游 main |
| upstream-release（a3/a5） | `nightly-upstream-release-a3.yml` / `nightly-upstream-release-a5.yml` | **pin 死 URL 的 2.15.0 release wheel**（内容寻址 OBS 缓存 + wheel git_version 断言，不会漂移） | master | a3/a5 同套件可互为差分基线 |
| PR CI | `receive-trigger.yml`（经 trigger 入口） | 上游 PR merge commit 源码构建 | master | 白名单交集执行 |
| a5-torch-npu-test | `a5-torch-npu-test.yml` | **运行时安装最新官方 nightly wheel**（`install_pytorch_from_official.py`） | 官方 wheel 配套 | 独立家族；勿把它的安装方式类推给 upstream-release |
| coverage | `pytorch_coverage_nightly.yml` | 上游 main 源码 | master | 覆盖率采集 |

SoC 版本门控差异：a3（910B 系列，soc < 9.5.0）与 a5（950 系列）对同一算子
可能走不同实现分支（如 op-plugin 的 `is_gte_soc_version_950`）。**失败集中在
单平台时，优先做兄弟平台同窗口差分（a3↔a5），一绿一红 = 查 SoC 门控变更**。

## 测试分片结构

每个流水线将测试分为 core / tensor / distributed / graph / others 五类，
各类按用例数切分为多个分片（如 core-1、tensor-1~4、dist-1~2、graph-1~4），
分片名即制品名后缀。

## 制品（Artifacts）清单

### 测试报告制品

| 制品名 | 内容 | 用途 |
|---|---|---|
| `npu-full-test-summary` | 全局测试摘要 JSON + 各类 `*_cases_results_by_file.jsonl`（逐用例结果在每行的 `cases` 数组里） | 快速定位失败分片和用例数；含 `pytorch_version` / torch_npu build SHA |
| `test-reports-<category>-<N>` | 该分片的详细报告（category = core/tensor/dist/graph/others） | 用例级失败分析 |
| `cases-shards` | 测试用例分片信息 | 确认用例分片分配 |

### 日志制品

| 制品名 | 内容 | 用途 |
|---|---|---|
| `ascend-cann-logs-<category>-<N>` | 分片的 CANN 日志（单个 20~115MB） | 算子层执行日志分析 |
| `collection-errors` | 采集阶段错误 | 排查用例未采集问题 |

### 构建制品

| 制品名 | 内容 | 用途 |
|---|---|---|
| `build-artifacts-<N>` / `build-artifacts-upstream-<N>` | 构建日志 | 确认构建参数与 torch_npu commit |

注：`pytorch-source-*.tar.gz` OBS 对象与 `packages-pytorch-*` 制品已废弃
（源码已改为 git 直拉），不要在报告或结论里引用它们。

## 测试报告文件结构

### `npu-full-test-summary.json`

```json
{
  "overall_status": "FAILED",
  "docker_image": "swr.cn-north-4.myhuaweicloud.com/.../torch-npu-test-x86_64-cann-a5-...-8a315d17",
  "pytorch_version": "145f350fd4",
  "torch_npu_short": "5252d41672",
  "totals": {
    "total": 369460,
    "passed": 369345,
    "failed": 115,
    "errors": 0,
    "skipped": 0,
    "timeout": 0,
    "duration": 35910.0
  },
  "shards": [
    {
      "shard": "core-1",
      "shard_type": "core",
      "status": "FAILED",
      "total": 19823,
      "passed": 19763,
      "failed": 60,
      "errors": 0,
      "timeout": 0
    }
  ]
}
```

`pytorch_version` = 上游 pytorch commit 短 SHA（upstream-release 链为 torch
wheel 的 git_version，固定；nightly-main 链为上游 main 当日 commit）；
`torch_npu_short` = 本 run 构建的 torch_npu（master）短 SHA——**代码回归
diff 的锚点**。

### `<category>_cases_results_by_file.jsonl`（在 npu-full-test-summary 制品里）

每行先是一条 `{"total_file":N,"total_cases":M}` 计数，随后每个测试文件一条；
逐用例结果在该行的 `cases` 数组里（`failures.json` 的 cases 即由此提取）：

```json
{
  "file_path": "test/nn/test_embedding.py",
  "case_count": 2,
  "cases": [
    {
      "nodeid": "test/nn/test_embedding.py::TestEmbeddingNNDeviceTypePRIVATEUSE1::test_xxx_npu_int64_int32_float32",
      "status": "failed",
      "duration": 13.25,
      "returncode": 1,
      "message": "AssertionError: Tensor-likes are not close!...",
      "file": "test/nn/test_embedding.py",
      "command": "/opt/conda/envs/py_3.11/bin/python -m pytest ...",
      "case_idx": 447
    }
  ]
}
```

### `cases_logs/<shard>_<IDX>_<test_name>.log`（在 test-reports-<category>-<N> 制品里）

每个用例的完整 pytest 日志，包含：
- 命令行（Command）
- NPU 设备号（NPU Device）
- 重试次数（Retry Count，如果有）
- STDOUT（pytest 输出）
- STDERR（CANN/allocator 警告等）
- RETRY HISTORY（重试历史，如果有）

## CANN 日志结构

```
ascend/
├── log/
│   ├── debug/
│   │   └── plog/
│   │       └── plog-<PID>_<TIMESTAMP>.log    # 算子执行日志
│   └── run/
│       └── device-<N>/
│           └── device-<PID>_<TIMESTAMP>.log  # 设备级运行日志
```

### plog 日志格式

```
[ERROR] OP(<PID>,python):<TIMESTAMP> [<source_file>:<line>][<module>][<function>][<PID>]
  errno[<error_code>] OpName:[<op_name>] <error_message>
```

典型错误类型：
- `CheckDtypeValid` — dtype 不支持（errno 161002）
- `CheckParams` — 参数检查失败（errno 561000）
- `GetWorkspaceSize` — workspace 获取失败
- `~UniqueExecutor` — executor 释放异常

## 关键子模块

| 子模块 | 路径 | 仓库 | 说明 |
|---|---|---|---|
| op-plugin | `third_party/op-plugin` | gitcode.com/ascend/op-plugin | 算子实现（opapi + aclops） |
| CANN runtime | `third_party/acl_src/runtime` | gitcode.com/cann/runtime | CANN 运行时 |
| CANN ge | `third_party/acl_src/ge` | gitcode.com/cann/ge | 图引擎 |
| graph-autofusion | `third_party/acl_src/graph-autofusion` | gitcode.com/cann/graph-autofusion | 自动融合 |
| torchair | `third_party/torchair/torchair` | gitcode.com/ascend/torchair | torchair 集成 |
| torch-mlir | `third_party/torch-mlir` | gitcode.com/gh_mirrors/to/torch-mlir | MLIR 集成（update=none） |
| dvm | `third_party/dvm/dvm` | gitcode.com/mindspore/dvm | DVM 后端 |

## op_plugin 算子双路径

每个算子在 op_plugin 中通常有两条实现路径：

```
op_plugin/ops/
├── opapi/           # 新路径，调用 aclnn 接口
│   └── EmbeddingBagNpuOpApi.cpp
└── aclops/          # 旧路径，调用 aclop 接口
    └── EmbeddingBagKernelNpu.cpp
```

`DO_COMPATIBILITY` 宏决定使用哪条路径：

```cpp
DO_COMPATIBILITY(aclnnEmbeddingBag, acl_op::_embedding_bag(...));
// 如果 CANN 库中存在 aclnnEmbeddingBag 函数地址 -> 走 opapi 路径
// 否则 -> fallback 到 aclop 路径
```

两条路径的实现细节可能不同（如空输入处理、内存初始化），这是回归分析的常见焦点。
