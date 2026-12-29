#!/usr/bin/env python3
"""[TEMP][#2026-12-23-pr-gate-a5-core-ut] UT 日志 → HTML/JSON 报告 + post 阶段聚合。

评审要求交付物是 HTML（成功/失败用例个数 + 失败用例文件/类/方法）而非裸日志，
且不限 A5：所有使用 ut_job.yml 的 UT job 都出报告，post 阶段再汇总成整体报告
（参考 nightly pipeline 的 `download-artifact pattern: test-reports-*` + 聚合脚本）。
正式方案：平台用例报告接管后可去掉本脚本与对应 workflow 步骤。

单 job 模式（ut_job.yml 每个 UT job 调用）：
    python ut_html_report.py --log rank1.log --job UT_core_part_1 --rank 1 --rc 0 \
        --output job.html --output-json job.json

聚合模式（post 阶段调用）：
    python ut_html_report.py --aggregate-dir ut-reports \
        --output-html ut-report.html --output-json ut-report.json \
        --output-markdown ut-report.md

Log format（录自 PR-pipeline run 103 / 100 / 96 与 A5 run 105）：
  exec ut npu/test_xxx success. [24.7s]
  exec ut npu/test_xxx failed!
  exec ut npu/test_xxx failed. [10.9s]       <- 末尾汇总段会重放一遍带耗时的行
  ERROR: test_m (__main__.TestClass.test_m)  <- 方法级失败详情，仅失败块有
  Ran 23 tests in 0.171s
  FAILED (errors=1, skipped=2)
"""

import argparse
import html
import json
import re
from pathlib import Path

# 平台抓取的日志每行带 `[2026-12-25 17:32:17.664+08:00] ` 前缀，tee 落盘的是裸行，
# 两种输入都要能解析
_TS = re.compile(r"^\[[0-9]{4}-[0-9]{2}-[0-9]{2} [0-9:.+]+\]\s?")
_EXEC = re.compile(
    r"^exec ut\s+(?P<file>\S+)\s+(?P<status>success|failed)(?P<tail>.*)$"
)
_DURATION = re.compile(r"\[(?P<dur>[0-9.]+)s\]")
_CASE = re.compile(r"^(?P<kind>ERROR|FAIL):\s+(?P<method>\S+)\s+\((?P<qual>[^)]+)\)")
_RAN = re.compile(r"^Ran\s+(?P<n>\d+)\s+tests?")
_SUMMARY = re.compile(r"^FAILED\s+\((?P<detail>[^)]*)\)")
_TRACEBACK_FILE = re.compile(r'^File "(?P<path>[^"]+)"')


def _strip_ts(line: str) -> str:
    return _TS.sub("", line).rstrip()


def parse_log(text: str) -> "dict":
    """合并同一文件的多次记录：任一失败即失败，耗时取最后一次出现的值。"""
    files = {}
    order = []
    pending_cases = []

    def _new_record(path: str) -> "dict":
        rec = {
            "file": path,
            "status": "success",
            "duration": None,
            "ran": None,
            "summary": None,
            "cases": [],
        }
        files[path] = rec
        order.append(path)
        return rec

    for raw in text.splitlines():
        line = _strip_ts(raw)
        if not line:
            continue

        m = _EXEC.match(line)
        if m:
            path, status = m.group("file"), m.group("status")
            rec = files.get(path)
            if rec is None:
                rec = _new_record(path)
            if status == "failed":
                rec["status"] = "failed"
            dur = _DURATION.search(m.group("tail") or "")
            if dur:
                rec["duration"] = dur.group("dur")
            for case in pending_cases:
                case["file"] = case.get("file") or path
                rec["cases"].append(case)
            pending_cases = []
            continue

        m = _CASE.match(line)
        if m:
            qual = m.group("qual").split(".")
            pending_cases.append(
                {
                    "kind": m.group("kind"),
                    "method": m.group("method"),
                    "cls": qual[-2] if len(qual) >= 3 else "",
                    "module": ".".join(qual[:-2]) if len(qual) >= 3 else qual[0] if qual else "",
                    "file": None,
                }
            )
            continue

        m = _TRACEBACK_FILE.match(line)
        if m and pending_cases:
            # 用例所属文件从 traceback 里取，优先 test/ 下的路径
            path = m.group("path")
            if "test/" in path and pending_cases[-1].get("file") is None:
                pending_cases[-1]["file"] = path
            continue

        m = _RAN.match(line)
        if m and pending_cases:
            pending_cases[0]["ran"] = m.group("n")
            continue

        m = _SUMMARY.match(line)
        if m and pending_cases:
            pending_cases[0]["summary"] = m.group("detail")
            continue

    # 末尾残留（log 被截断 / 进程崩溃没跑到 exec ut 行）也要落到报告里
    if pending_cases:
        rec = _new_record("<未归属到具体测试文件>")
        rec["status"] = "failed"
        rec["cases"] = pending_cases

    return {"order": order, "files": files}


def summarize(parsed: "dict", job: str, rank: str, rc: str, log_name: str) -> "dict":
    """把解析结果压成可聚合的结构化摘要（单 job 的 JSON 与 html 都由它渲染）。"""
    order, files = parsed["order"], parsed["files"]
    failed_files = [p for p in order if files[p]["status"] == "failed"]
    passed_files = [p for p in order if files[p]["status"] != "failed"]

    entries = []
    known_case_files = set()
    for path in failed_files:
        for case in files[path]["cases"]:
            known_case_files.add(case.get("file"))
            entries.append(
                {
                    "file": case.get("file") or path,
                    "cls": case.get("cls") or "",
                    "method": case.get("method") or "",
                    "kind": case.get("kind") or "FAIL",
                    # 崩溃/超时文件只有 `exec ut <f> failed!` 而无 unittest 堆栈
                    "granularity": "方法级失败"
                    if case.get("file") and "test/" in case["file"]
                    else "文件级失败（日志未给出方法级堆栈）",
                }
            )
    # 崩溃/超时类失败没有 ERROR:/FAIL: 行，只有 `exec ut <f> failed!`，
    # 这类文件仍必须出现在清单里，否则报告会漏报
    for path in failed_files:
        if files[path]["cases"] or path in known_case_files:
            continue
        entries.append(
            {
                "file": path,
                "cls": "",
                "method": "",
                "kind": "FAILED",
                "granularity": "文件级失败（日志仅给出文件）",
            }
        )

    return {
        "job": job,
        "rank": rank,
        "rc": str(rc),
        "log": log_name,
        "total_files": len(order),
        "passed_files": len(passed_files),
        "failed_files": len(failed_files),
        "failed_entries": entries,
        "failed_file_details": [
            {
                "file": p,
                "duration": files[p]["duration"] or "-",
                "kinds": ", ".join(sorted({c["kind"] for c in files[p]["cases"]})) or "-",
                "summary": next(
                    (c.get("summary") for c in files[p]["cases"] if c.get("summary")), "-"
                ),
            }
            for p in failed_files
        ],
        "passed_file_details": [
            {"file": p, "duration": files[p]["duration"] or "?"} for p in passed_files
        ],
    }


_STYLE = """body{font-family:-apple-system,Segoe UI,Helvetica,Arial,sans-serif;margin:24px;color:#222}
h1{font-size:20px} h2{font-size:16px;margin-top:28px}
.summary{display:flex;gap:16px;flex-wrap:wrap;margin:16px 0}
.card{border:1px solid #ddd;border-radius:6px;padding:10px 18px;min-width:110px}
.card .n{font-size:24px;font-weight:600} .card .k{font-size:12px;color:#666}
.ok{color:#1a7f37} .bad{color:#cf222e}
table{border-collapse:collapse;width:100%;font-size:13px}
th,td{border:1px solid #ddd;padding:6px 10px;text-align:left;vertical-align:top}
th{background:#f6f8fa} .dur{color:#888} code{font-size:12px}"""


def _esc(v) -> str:
    return html.escape("" if v is None else str(v))


def render_job_html(s: "dict") -> str:
    rows = [
        "<tr><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td></tr>".format(
            _esc(e["file"]),
            _esc(e["cls"] or "-"),
            _esc(e["method"] or "-"),
            _esc(e["kind"]),
            _esc(e["granularity"]),
        )
        for e in s["failed_entries"]
    ] or ['<tr><td colspan="5">未解析到失败详情</td></tr>']

    file_rows = [
        "<tr><td>{}</td><td>{}</td><td>{}</td><td>{}</td></tr>".format(
            _esc(d["file"]), _esc(d["duration"]), _esc(d["kinds"]), _esc(d["summary"])
        )
        for d in s["failed_file_details"]
    ] or ['<tr><td colspan="4">无失败文件</td></tr>']

    passed_items = "".join(
        '<li>{} <span class="dur">[{}s]</span></li>'.format(_esc(d["file"]), _esc(d["duration"]))
        for d in s["passed_file_details"]
    ) or "<li>无</li>"

    return """<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8">
<title>{job} · rank {rank} UT 报告</title>
<style>{style}</style></head><body>
<h1>{job} · rank {rank} UT 报告</h1>
<p>退出码：<b class="{rc_cls}">{rc}</b> · 原始日志：<code>{log}</code></p>
<div class="summary">
  <div class="card"><div class="n">{total}</div><div class="k">测试文件总数</div></div>
  <div class="card"><div class="n ok">{passed}</div><div class="k">成功文件数</div></div>
  <div class="card"><div class="n bad">{failed}</div><div class="k">失败文件数</div></div>
  <div class="card"><div class="n bad">{entries}</div><div class="k">失败用例/文件数</div></div>
</div>

<h2>失败用例清单（文件 / 类 / 方法）</h2>
<table><thead><tr><th>文件</th><th>类</th><th>方法</th><th>类型</th><th>定位粒度</th></tr></thead>
<tbody>{rows}</tbody></table>

<h2>失败文件汇总</h2>
<table><thead><tr><th>测试文件</th><th>耗时(s)</th><th>失败类型</th><th>unittest 汇总</th></tr></thead>
<tbody>{file_rows}</tbody></table>

<h2>成功文件（{passed}）</h2>
<ul>{passed_items}</ul>
</body></html>
""".format(
        style=_STYLE,
        job=_esc(s["job"]),
        rank=_esc(s["rank"]),
        rc=_esc(s["rc"]),
        rc_cls="ok" if s["rc"] == "0" else "bad",
        log=_esc(s["log"]),
        total=s["total_files"],
        passed=s["passed_files"],
        failed=s["failed_files"],
        entries=len(s["failed_entries"]),
        rows="\n".join(rows),
        file_rows="\n".join(file_rows),
        passed_items=passed_items,
    )


def _sort_key(s: "dict"):
    return (s["job"], int(s["rank"]) if str(s["rank"]).isdigit() else 0)


def aggregate(summaries: "list") -> "dict":
    summaries = sorted(summaries, key=_sort_key)
    return {
        "jobs": [
            {
                "job": s["job"],
                "rank": s["rank"],
                "rc": s["rc"],
                "log": s["log"],
                "total_files": s["total_files"],
                "passed_files": s["passed_files"],
                "failed_files": s["failed_files"],
                "failed_entries": len(s["failed_entries"]),
            }
            for s in summaries
        ],
        "total_files": sum(s["total_files"] for s in summaries),
        "passed_files": sum(s["passed_files"] for s in summaries),
        "failed_files": sum(s["failed_files"] for s in summaries),
        "failed_entries": [
            dict(e, job=s["job"], rank=s["rank"]) for s in summaries for e in s["failed_entries"]
        ],
        "failed_jobs": [
            (s["job"], s["rank"])
            for s in summaries
            if s["rc"] != "0" and not s["failed_entries"]
        ],
    }


def render_aggregate_html(agg: "dict", title: str) -> str:
    job_rows = []
    for j in agg["jobs"]:
        job_rows.append(
            "<tr><td>{}</td><td>{}</td><td class=\"{}\">{}</td>"
            "<td>{}</td><td>{}</td><td>{}</td><td>{}</td></tr>".format(
                _esc(j["job"]),
                _esc(j["rank"]),
                "ok" if j["rc"] == "0" else "bad",
                _esc(j["rc"]),
                j["total_files"],
                j["passed_files"],
                j["failed_files"],
                j["failed_entries"],
            )
        )
    if not job_rows:
        job_rows.append('<tr><td colspan="7">未找到任何 UT 报告 artifact</td></tr>')

    case_rows = [
        "<tr><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td></tr>".format(
            _esc(e["job"]),
            _esc(e["rank"]),
            _esc(e["file"]),
            _esc(e["cls"] or "-"),
            _esc(e["method"] or "-"),
            _esc(e["kind"]),
        )
        for e in agg["failed_entries"]
    ] or ['<tr><td colspan="6">未解析到失败详情</td></tr>']

    # rc != 0 但日志里没解析到失败项的 job 必须显式列出，避免"汇总报告全绿"掩盖失败
    orphan = ""
    if agg["failed_jobs"]:
        orphan = (
            '<p class="bad">以下 job 退出码非 0 但日志未解析到失败项，可能崩溃/超时：'
            + "、".join("{} rank{}".format(_esc(j), _esc(r)) for j, r in agg["failed_jobs"])
            + "</p>"
        )

    return """<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8">
<title>{title}</title>
<style>{style}</style></head><body>
<h1>{title}</h1>
<div class="summary">
  <div class="card"><div class="n">{job_count}</div><div class="k">UT job 数</div></div>
  <div class="card"><div class="n">{total}</div><div class="k">测试文件总数</div></div>
  <div class="card"><div class="n ok">{passed}</div><div class="k">成功文件数</div></div>
  <div class="card"><div class="n bad">{failed}</div><div class="k">失败文件数</div></div>
  <div class="card"><div class="n bad">{entries}</div><div class="k">失败用例/文件数</div></div>
</div>
{orphan}

<h2>按 job 汇总</h2>
<table><thead><tr><th>job</th><th>rank</th><th>退出码</th><th>文件总数</th>
<th>成功</th><th>失败</th><th>失败用例数</th></tr></thead>
<tbody>{job_rows}</tbody></table>

<h2>失败用例清单（文件 / 类 / 方法）</h2>
<table><thead><tr><th>job</th><th>rank</th><th>文件</th><th>类</th><th>方法</th><th>类型</th></tr></thead>
<tbody>{case_rows}</tbody></table>
</body></html>
""".format(
        title=_esc(title),
        style=_STYLE,
        job_count=len(agg["jobs"]),
        total=agg["total_files"],
        passed=agg["passed_files"],
        failed=agg["failed_files"],
        entries=len(agg["failed_entries"]),
        orphan=orphan,
        job_rows="\n".join(job_rows),
        case_rows="\n".join(case_rows),
    )


def render_aggregate_markdown(agg: "dict", title: str) -> str:
    lines = [
        "# {}".format(title),
        "",
        "- UT job 数：{}".format(len(agg["jobs"])),
        "- 测试文件总数：{}（成功 {} / 失败 {}）".format(
            agg["total_files"], agg["passed_files"], agg["failed_files"]
        ),
        "- 失败用例/文件数：{}".format(len(agg["failed_entries"])),
    ]
    if agg["failed_jobs"]:
        lines.append(
            "- 退出码非 0 但未解析到失败项："
            + "、".join("{} rank{}".format(j, r) for j, r in agg["failed_jobs"])
        )
    lines += ["", "## 按 job 汇总", "", "| job | rank | 退出码 | 总数 | 成功 | 失败 | 失败用例 |",
              "| --- | --- | --- | --- | --- | --- | --- |"]
    for j in agg["jobs"]:
        lines.append(
            "| {} | {} | {} | {} | {} | {} | {} |".format(
                j["job"], j["rank"], j["rc"], j["total_files"],
                j["passed_files"], j["failed_files"], j["failed_entries"],
            )
        )
    if not agg["jobs"]:
        lines.append("| - | - | - | - | - | - | 未找到任何 UT 报告 artifact |")
    lines += ["", "## 失败用例清单", ""]
    if agg["failed_entries"]:
        lines += ["| job | rank | 文件 | 类 | 方法 | 类型 |", "| --- | --- | --- | --- | --- | --- |"]
        for e in agg["failed_entries"]:
            lines.append(
                "| {} | {} | {} | {} | {} | {} |".format(
                    e["job"], e["rank"], e["file"], e["cls"] or "-",
                    e["method"] or "-", e["kind"],
                )
            )
    else:
        lines.append("未解析到失败详情")
    return "\n".join(lines) + "\n"


def _write(path: "str", content: "str") -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(content, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="UT log -> HTML/JSON report, and post aggregation")
    parser.add_argument("--log", help="单 job 模式：UT 日志文件")
    parser.add_argument("--job", default="UT", help="单 job 模式：job 名（展示与聚合用）")
    parser.add_argument("--rank", default="?", help="单 job 模式：rank")
    parser.add_argument("--rc", default="0", help="单 job 模式：UT 步骤退出码")
    parser.add_argument("--output", help="单 job 模式：HTML 输出路径")
    parser.add_argument("--output-json", help="JSON 输出路径（单 job 或聚合）")
    parser.add_argument("--aggregate-dir", help="聚合模式：下载后的报告根目录（递归找 *.json）")
    parser.add_argument("--output-html", help="聚合模式：整体 HTML 输出路径")
    parser.add_argument("--output-markdown", help="聚合模式：整体 Markdown 输出路径")
    parser.add_argument("--title", default="UT 测试报告（PR 门禁）", help="聚合报告标题")
    args = parser.parse_args()

    if args.aggregate_dir is not None:
        root = Path(args.aggregate_dir)
        summaries = []
        if root.exists():
            for path in sorted(root.rglob("*.json")):
                try:
                    data = json.loads(path.read_text(encoding="utf-8"))
                except Exception:
                    continue
                # 只收本脚本产出的单 job 摘要，避免误吞其它 artifact 里的 json
                if isinstance(data, dict) and "failed_entries" in data and "job" in data:
                    summaries.append(data)
        agg = aggregate(summaries)
        if args.output_html:
            _write(args.output_html, render_aggregate_html(agg, args.title))
        if args.output_json:
            _write(args.output_json, json.dumps(agg, ensure_ascii=False, indent=2))
        if args.output_markdown:
            md = render_aggregate_markdown(agg, args.title)
            _write(args.output_markdown, md)
            print(md)
        print(
            "ut_html_report(aggregate): jobs=%d files=%d passed=%d failed=%d entries=%d"
            % (
                len(agg["jobs"]),
                agg["total_files"],
                agg["passed_files"],
                agg["failed_files"],
                len(agg["failed_entries"]),
            )
        )
        return

    if not args.log or not args.output:
        parser.error("单 job 模式需要 --log 与 --output")

    log_path = Path(args.log)
    text = log_path.read_text(encoding="utf-8", errors="replace") if log_path.exists() else ""
    s = summarize(parse_log(text), args.job, args.rank, args.rc, log_path.name)
    _write(args.output, render_job_html(s))
    if args.output_json:
        _write(args.output_json, json.dumps(s, ensure_ascii=False, indent=2))
    print(
        "ut_html_report: job=%s rank=%s rc=%s total=%d passed=%d failed=%d entries=%d -> %s"
        % (
            s["job"],
            s["rank"],
            s["rc"],
            s["total_files"],
            s["passed_files"],
            s["failed_files"],
            len(s["failed_entries"]),
            args.output,
        )
    )


if __name__ == "__main__":
    main()
