# RFCs（Request for Comments）

本目录收录 Ascend/pytorch（torch_npu）的架构 / 流程类提案。RFC 用于在实现前对齐**问题、方案、边界与落地计划**，不替代用户文档，也不强制每个改动都走 RFC（建议：跨模块/跨流程/引入新门禁或新基线的改动走 RFC）。

## 流程（轻量）

1. **提案**：新建 `rfcs/RFC-XXXX-<slug>.md`（状态 `Draft`），提交 PR；PR 标题建议 `docs(rfc): RFC-XXXX <title>`，描述里列明评审问题。
2. **评审**：评论期建议**至少 5 个工作日**；相关模块 OWNERS / 维护者参与，重点评审「问题是否真实、方案是否可落地、边界是否清晰」。
3. **合入**：达成共识后合入，状态改为 `Accepted`；实现 PR 引用 RFC 编号。
4. **实现**：实现完成并验证后状态改为 `Implemented`；若方案被替代，改为 `Superseded`；未采纳则 `Rejected`。

状态机：`Draft → Review → Accepted → Implemented`（分支：`Rejected` / `Superseded`）。

## 模板（最小字段）

| 项 | 内容 |
|---|---|
| RFC 编号 | RFC-XXXX |
| 标题 | |
| 状态 | Draft |
| 提案人 | |
| 目标版本 | |
| 创建日期 | |
| 关联原型 / PR | |
| 关联机制 | |

正文建议包含：摘要（TL;DR）、动机、目标与非目标、术语与口径、方案设计（含 UML）、差异感知、执行验证、落地计划与 KPI、风险与缓解、备选方案、未决问题、参考、附录。

**UML 约定**：优先使用 Mermaid（`flowchart` / `classDiagram` / `sequenceDiagram` / `stateDiagram-v2`）；每张图后附文字说明，保证不渲染也能评审。

## 索引

| 编号 | 标题 | 状态 | 日期 |
|---|---|---|---|
| [RFC-0001](RFC-0001-npu-layered-semantic-guard.md) | NPU 运行时语义分层看护体系（Layered Semantic Guard for torch_npu） | Draft | 2026-12-19 |

## 备注

- 首个 RFC（RFC-0001）同时提议本目录与流程；评审通过后固化为正式约定。
- 与 `docs/` 的关系：`docs/zh|en/developer_notes` 面向用户/开发者说明；`rfcs/` 面向方案评审与决策留痕。
