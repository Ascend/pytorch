#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""test/api_supplement 补充 API Nightly 流水线的汇总报告

读取各补充用例任务上传的 supplement_summary.json（run_supplement_api_tests.py 产出）,
输出 markdown / json / html 三份汇总。表格与 HTML 渲染复用
nightly_generate_npu_full_test_report.py 中的通用函数。

目录约定: --reports-root 下每个子目录对应一个任务（即上传的产物名）,
子目录缺失或没有 supplement_summary.json 时视为该任务未产出报告。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import nightly_generate_npu_full_test_report as base

SUMMARY_NAME = "supplement_summary.json"
TITLE = "PyTorch NPU API Supplement Test Summary"
# 与 run_supplement_api_tests.py 产出的 supplement_summary.json 中 totals 字段一致
TOTAL_KEYS = (
    "batches",
    "files",
    "planned",
    "executed",
    "passed",
    "failed",
    "errors",
    "skipped",
    "skipped_without_reason",
    "not_executed",
    "duration",
)
COUNT_KEYS = ("planned", "executed", "passed", "failed", "errors", "skipped", "not_executed")
# 任务级状态: 只有 PASSED / NO TESTS 视为正常, 其余（TIMEOUT / COLLECT ERROR 等）一律按失败处理
OK_RUN_STATUSES = ("PASSED", "NO TESTS")
NO_REPORT_STATUS = "NO REPORT"
EXCLUDED_LABEL = "黑名单排除"
DEFERRED_LABEL = "待专用任务执行"
MAX_DETAIL_ROWS = 100
MAX_BLACKLIST_ROWS = 200
# supplement_summary.json 中批次 failures 条目的 status -> 展示文案
FAILURE_LABELS = {"failed": "失败", "error": "错误"}

TASK_HEADERS = ["任务", "范围", "执行方式", "批次", "规划用例", "实际执行", "通过", "失败", "错误", "跳过", "未执行", "状态", "Duration"]
BATCH_HEADERS = ["任务", "批次", "文件数", "规划用例", "实际执行", "通过", "失败", "错误", "跳过", "未执行", "状态", "Duration"]


def parse_args():
    parser = argparse.ArgumentParser(description="Generate consolidated test/api_supplement report")
    parser.add_argument("--reports-root", required=True, help="Root directory containing per-task supplement reports")
    parser.add_argument(
        "--expect-task",
        action="append",
        default=[],
        metavar="NAME",
        help="Task directory expected under reports root (repeatable); missing ones are reported as NO REPORT",
    )
    parser.add_argument("--output-markdown", required=True, help="Path to write markdown report")
    parser.add_argument("--output-json", required=True, help="Path to write JSON summary")
    parser.add_argument("--output-html", required=True, help="Path to write self-contained HTML report")
    parser.add_argument("--pytorch-version", default="N/A", help="PyTorch version string")
    parser.add_argument("--docker-image", default="N/A", help="Docker image used for test execution")
    parser.add_argument("--runner", default="N/A", help="Runner machine type")
    return parser.parse_args()


def discover_runs(reports_root: Path, expected_tasks: List[str]) -> List[Dict]:
    """每个任务一个条目: {"task": 目录名, "summary": supplement_summary.json 内容或 None}。"""
    task_dirs = {}
    if reports_root.exists():
        task_dirs = {path.name: path for path in reports_root.iterdir() if path.is_dir()}

    # 预期任务按传入顺序在前, 其余已发现的目录按名称排在后
    task_names = list(expected_tasks) + sorted(set(task_dirs) - set(expected_tasks))

    runs = []
    for task in task_names:
        summary = None
        task_dir = task_dirs.get(task)
        if task_dir is not None:
            for path in sorted(task_dir.rglob(SUMMARY_NAME)):
                payload = base.load_json_file(path)
                if isinstance(payload, dict) and payload.get("scope"):
                    summary = payload
                    break
        runs.append({"task": task, "summary": summary})
    return runs


def run_status(run: Dict) -> str:
    if run["summary"] is None:
        return NO_REPORT_STATUS
    return str(run["summary"].get("status", "-"))


def aggregate_totals(runs: List[Dict]) -> Dict:
    totals = dict.fromkeys(TOTAL_KEYS, 0)
    for run in runs:
        run_totals = (run["summary"] or {}).get("totals", {})
        for key in TOTAL_KEYS:
            totals[key] += run_totals.get(key, 0) or 0
    return totals


def get_overall_status(runs: List[Dict], totals: Dict) -> str:
    if not runs or all(run["summary"] is None for run in runs):
        return base.STATUS_MISSING
    # 任一任务未产出报告（失败/未执行）即视为失败, 避免黑名单用例静默失去看护
    if any(run["summary"] is None for run in runs):
        return base.STATUS_FAILED
    if any(run_status(run) not in OK_RUN_STATUSES for run in runs):
        return base.STATUS_FAILED
    if totals["failed"] or totals["errors"] or totals["not_executed"] or totals["skipped_without_reason"]:
        return base.STATUS_FAILED
    if not totals["planned"]:
        return base.STATUS_NO_TESTS
    return base.STATUS_PASSED


def task_row(run: Dict) -> List[str]:
    run_totals = (run["summary"] or {}).get("totals", {})
    return [
        run["task"],
        str((run["summary"] or {}).get("scope", "-")),
        str((run["summary"] or {}).get("execution", "-")),
        str(run_totals.get("batches", 0)),
    ] + [str(run_totals.get(key, 0)) for key in COUNT_KEYS] + [
        run_status(run),
        base.format_duration(run_totals.get("duration", 0.0)),
    ]


def batch_row(task: str, batch: Dict) -> List[str]:
    return [task, str(batch.get("name", "-")), str(batch.get("files", 0))] + [
        str(batch.get(key, 0)) for key in COUNT_KEYS
    ] + [
        str(batch.get("status", "-")),
        base.format_duration(batch.get("duration", 0.0)),
    ]


def collect_skip_rows(runs: List[Dict]) -> List[List[str]]:
    """逐条列出跳过/未执行用例及其原因, 列与失败明细保持一致。"""
    rows = []
    for run in runs:
        for batch in (run["summary"] or {}).get("batches", []):
            for kind, key, fallback in (("跳过", "skips", "未提供跳过原因"), ("未执行", "not_executed_cases", "未提供原因")):
                for item in batch.get(key, []):
                    rows.append(
                        [
                            run["task"],
                            str(batch.get("name", "-")),
                            kind,
                            base.sanitize_markdown_cell(str(item.get("nodeid", "-"))),
                            base.sanitize_markdown_cell(str(item.get("reason") or fallback)),
                        ]
                    )
    return rows


def collect_failure_rows(runs: List[Dict]) -> List[List[str]]:
    """逐条列出失败/错误用例及其报错信息。"""
    rows = []
    for run in runs:
        for batch in (run["summary"] or {}).get("batches", []):
            for item in batch.get("failures", []):
                status = str(item.get("status", "-"))
                rows.append(
                    [
                        run["task"],
                        str(batch.get("name", "-")),
                        FAILURE_LABELS.get(status, status),
                        base.sanitize_markdown_cell(str(item.get("nodeid", "-"))),
                        base.sanitize_markdown_cell(str(item.get("message") or "-")),
                    ]
                )
    return rows


def collect_blacklist_rows(runs: List[Dict]) -> List[List[str]]:
    rows = []
    for run in runs:
        blacklist = (run["summary"] or {}).get("blacklist", {})
        for label, key in ((EXCLUDED_LABEL, "excluded"), (DEFERRED_LABEL, "deferred")):
            for item in blacklist.get(key, []):
                rows.append(
                    [
                        run["task"],
                        label,
                        base.sanitize_markdown_cell(str(item.get("nodeid") or item.get("path", "-"))),
                        str(item.get("execution", "-")),
                        base.sanitize_markdown_cell(str(item.get("reason", "-"))),
                    ]
                )
    return rows


def collect_messages(runs: List[Dict]) -> List[List[str]]:
    return [
        [run["task"], base.sanitize_markdown_cell(str(message))]
        for run in runs
        for message in (run["summary"] or {}).get("messages", [])
    ]


def main():
    args = parse_args()
    runs = discover_runs(Path(args.reports_root), args.expect_task)
    totals = aggregate_totals(runs)
    overall_status = get_overall_status(runs, totals)

    task_report = "; ".join("%s: %s" % (run["task"], run_status(run)) for run in runs) or "-"
    task_scope = (
        "; ".join(
            "%s: %s/%s" % (run["task"], run["summary"].get("scope", "-"), run["summary"].get("execution", "-"))
            for run in runs
            if run["summary"] is not None
        )
        or "-"
    )
    blacklist_rows = collect_blacklist_rows(runs)
    excluded_count = sum(1 for row in blacklist_rows if row[1] == EXCLUDED_LABEL)
    deferred_count = sum(1 for row in blacklist_rows if row[1] == DEFERRED_LABEL)

    overview_rows = [
        ["Overall result", overall_status],
        ["PyTorch", f"`v{args.pytorch_version}`"],
        ["Docker image", f"`{args.docker_image}`"],
        ["Runner", f"`{args.runner}`"],
        ["任务报告", task_report],
        ["执行范围", task_scope],
        ["批次 / 文件", "%d / %d" % (totals["batches"], totals["files"])],
        ["规划用例", str(totals["planned"])],
        ["实际执行", str(totals["executed"])],
        ["通过", str(totals["passed"])],
        ["失败", str(totals["failed"])],
        ["错误", str(totals["errors"])],
        ["跳过", str(totals["skipped"])],
        ["跳过缺原因", str(totals["skipped_without_reason"])],
        ["未执行", str(totals["not_executed"])],
        [EXCLUDED_LABEL, "%d 个文件条目" % excluded_count],
        [DEFERRED_LABEL, "%d 条" % deferred_count],
        ["Duration", base.format_duration(totals["duration"])],
    ]

    lines = ["# " + TITLE, "", "## Overview"]
    lines.extend(base.render_table(["Item", "Value"], overview_rows))

    lines.extend(["", "## 任务执行统计"])
    lines.extend(base.render_table(TASK_HEADERS, [task_row(run) for run in runs] or [["-"] * len(TASK_HEADERS)]))

    lines.extend(["", "## 批次执行统计"])
    batch_rows = [batch_row(run["task"], batch) for run in runs for batch in (run["summary"] or {}).get("batches", [])]
    lines.extend(base.render_table(BATCH_HEADERS, batch_rows or [["-"] * len(BATCH_HEADERS)]))

    failure_rows = collect_failure_rows(runs)
    if failure_rows:
        lines.extend(["", "## 失败明细"])
        lines.extend(base.render_table(["任务", "批次", "类型", "用例", "原因"], failure_rows[:MAX_DETAIL_ROWS]))
        if len(failure_rows) > MAX_DETAIL_ROWS:
            lines.extend(["", "共 %d 条, 仅展示前 %d 条。" % (len(failure_rows), MAX_DETAIL_ROWS)])

    skip_rows = collect_skip_rows(runs)
    if skip_rows:
        lines.extend(["", "## 跳过 / 未执行明细"])
        lines.extend(base.render_table(["任务", "批次", "类型", "用例", "原因"], skip_rows[:MAX_DETAIL_ROWS]))
        if len(skip_rows) > MAX_DETAIL_ROWS:
            lines.extend(["", "共 %d 条, 仅展示前 %d 条。" % (len(skip_rows), MAX_DETAIL_ROWS)])

    if blacklist_rows:
        lines.extend(["", "## 黑名单明细"])
        lines.extend(
            base.render_table(["任务", "类型", "条目", "执行方式", "原因"], blacklist_rows[:MAX_BLACKLIST_ROWS])
        )
        if len(blacklist_rows) > MAX_BLACKLIST_ROWS:
            lines.extend(["", "共 %d 条, 仅展示前 %d 条。" % (len(blacklist_rows), MAX_BLACKLIST_ROWS)])

    message_rows = collect_messages(runs)
    if message_rows:
        lines.extend(["", "## 说明"])
        lines.extend(base.render_table(["任务", "说明"], message_rows))

    report_json = {
        "overall_status": overall_status,
        "pytorch_version": args.pytorch_version,
        "docker_image": args.docker_image,
        "runner": args.runner,
        "totals": totals,
        "tasks": [{"task": run["task"], "status": run_status(run), "summary": run["summary"]} for run in runs],
    }

    output_markdown = Path(args.output_markdown)
    output_json = Path(args.output_json)
    output_html = Path(args.output_html)
    output_markdown.parent.mkdir(parents=True, exist_ok=True)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_html.parent.mkdir(parents=True, exist_ok=True)
    output_markdown.write_text("\n".join(lines) + "\n", encoding="utf-8")
    output_json.write_text(json.dumps(report_json, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    output_html.write_text(base.markdown_to_html("\n".join(lines), title=TITLE), encoding="utf-8")

    print(f"Generated markdown report: {output_markdown}")
    print(f"Generated json report: {output_json}")
    print(f"Generated html report: {output_html}")
    print(
        "overall=%s planned=%d executed=%d passed=%d failed=%d errors=%d skipped=%d not_executed=%d"
        % (
            overall_status,
            totals["planned"],
            totals["executed"],
            totals["passed"],
            totals["failed"],
            totals["errors"],
            totals["skipped"],
            totals["not_executed"],
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
