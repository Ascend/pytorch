#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""test/api_supplement 分层执行器（对应 test/api_supplement/README.md 6.2 与统一要求）

执行范围（--scope）:
  full       默认: 执行全部非黑名单补充用例; 白名单用例已包含在内, 不重复执行
  whitelist  只执行白名单批次（config/whitelist.yml）, 支持按批次单独触发
  blacklist  只执行黑名单用例（config/blacklist.yml）, 由独立任务看护

黑名单优先级高于白名单; 余下用例按目录/API 稳定分组为批次, 逐批隔离执行,
单批失败/超时不影响其他批次的用例与统计。

产物（--report-dir）:
  supplement_summary.json  批次与用例级统计, 供 nightly 聚合报告读取
  supplement_report.md     人读报告（计划数/执行数/通过/失败/跳过/未执行）
  junit/<batch>.xml        每批 junitxml
  logs/<batch>.log         每批 pytest 输出
"""

from __future__ import annotations

import argparse
import codecs
import fnmatch
import json
import os
import re
import selectors
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path

try:
    import yaml
except ImportError:  # pragma: no cover - 运行环境缺失 PyYAML 时给出明确提示
    yaml = None

DEFAULT_TEST_ROOT = "test/api_supplement"
RUN_FLAG_ENV = "RUN_SUPPLEMENT_API_TESTS"
GLOB_CHARS = ("*", "?", "[")
EXECUTION_KINDS = ("slow", "special", "dedicated")
DIMENSION_FIELDS = ("backward", "memory", "deterministic", "boundary", "small")
SCOPE_CHOICES = ("full", "whitelist", "blacklist")
EXECUTION_CHOICES = ("auto", "all") + EXECUTION_KINDS
BATCH_TIMEOUT_STATUS = "TIMEOUT"
CONFIG_ERROR_STATUS = "CONFIG ERROR"
COLLECT_ERROR_STATUS = "COLLECT ERROR"
NO_TESTS_STATUS = "NO TESTS"
PASSED_STATUS = "PASSED"
FAILED_STATUS = "FAILED"
MAX_DETAIL_ROWS = 200
COLLECT_LINE_RE = re.compile(r"^([^\s:]+\.py)(::.+)?$")
FAILURE_STATUS_LABELS = {"failed": "失败", "error": "错误"}
# 进度输出: 每条用例执行完打印一行（与 nightly_run_npu_test_shard.py 的 ProgressTracker 同格式）;
# 单条用例超过该间隔仍无输出时, 打印一行心跳提示当前用例
PROGRESS_INTERVAL_SECONDS = 30
# pytest -v 每条用例一行: "<nodeid> PASSED [ 12%]"; 只统计 nodeid 不含空格的用例
VERBOSE_RESULT_RE = re.compile(r"^(\S+\.py::\S+)\s+(PASSED|FAILED|ERROR|SKIPPED|XFAIL|XPASS)(?=\s|\[|$)")
# 与 junit 口径一致: xfail 计为通过, xpass 计为失败
PROGRESS_STATUS_ICONS = {
    "PASSED": "[PASS]",
    "XFAIL": "[PASS]",
    "FAILED": "[FAIL]",
    "XPASS": "[FAIL]",
    "ERROR": "[ERR]",
    "SKIPPED": "[SKIP]",
}


class ConfigError(Exception):
    """名单配置错误（名单不精确匹配、字段缺失等）"""


# ---------------------------------------------------------------------------
# 名单加载与校验
# ---------------------------------------------------------------------------


def normalize_case_path(raw, test_root):
    """把名单中的路径规整成相对仓库根目录的 test/... 形式。"""
    text = str(raw).strip().replace("\\", "/")
    while text.startswith("./"):
        text = text[2:]
    text = text.strip("/")
    if not text:
        raise ConfigError("路径为空")
    if text.startswith("test/"):
        return text
    if text.startswith("api_supplement/"):
        return "test/" + text
    return test_root.rstrip("/") + "/" + text


def split_nodeid(raw, test_root):
    """拆分 nodeid 为 (文件路径, '::类::方法' 后缀)。"""
    text = str(raw).strip()
    if not text:
        raise ConfigError("nodeid 为空")
    path_part, sep, suffix = text.partition("::")
    path = normalize_case_path(path_part, test_root)
    return path, (sep + suffix) if sep else ""


def path_matches_rule(rule_path, case_path):
    """名单路径匹配: 含通配符走 fnmatch, 否则精确匹配或目录前缀匹配。"""
    if any(ch in rule_path for ch in GLOB_CHARS):
        return fnmatch.fnmatchcase(case_path, rule_path)
    return case_path == rule_path or case_path.startswith(rule_path.rstrip("/") + "/")


def load_yaml_file(path):
    if yaml is None:
        raise ConfigError("缺少 PyYAML, 无法解析名单文件（pip install pyyaml）")
    if not path.exists():
        raise ConfigError("名单文件不存在: %s" % path)
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise ConfigError("%s 顶层必须是 mapping" % path)
    return data


def _parse_entry(raw, batch_name, index, test_root, kind):
    """解析并校验单条名单条目, kind 取 whitelist/blacklist。"""
    if not isinstance(raw, dict):
        raise ConfigError("条目必须是 mapping")
    has_path = raw.get("path") not in (None, "")
    has_nodeid = raw.get("nodeid") not in (None, "")
    if has_path == has_nodeid:
        raise ConfigError("path 与 nodeid 必须且只能提供一个")

    entry = {"batch": batch_name}
    if has_path:
        entry["path"] = normalize_case_path(raw["path"], test_root)
    else:
        path, suffix = split_nodeid(raw["nodeid"], test_root)
        entry["path"] = path
        entry["nodeid"] = path + suffix

    reason = str(raw.get("reason", "")).strip()
    owner = str(raw.get("owner", "")).strip()
    if not reason:
        raise ConfigError("缺少 reason（名单调整必须记录原因）")
    if not owner:
        raise ConfigError("缺少 owner（必须指定负责人）")
    entry["reason"] = reason
    entry["owner"] = owner

    duration = raw.get("duration_s")
    if duration not in (None, ""):
        try:
            entry["duration_s"] = float(duration)
        except (TypeError, ValueError):
            raise ConfigError("duration_s 非法: %r" % (duration,)) from None

    dims = raw.get("dimensions")
    if dims:
        if isinstance(dims, str):
            dims = [dims]
        if not isinstance(dims, list):
            raise ConfigError("dimensions 必须是列表")
        cleaned = []
        for dim in dims:
            dim = str(dim).strip().lower()
            if dim not in DIMENSION_FIELDS:
                raise ConfigError("未知看护维度字段: %s（可选值 %s）" % (dim, "/".join(DIMENSION_FIELDS)))
            cleaned.append(dim)
        entry["dimensions"] = cleaned

    if kind == "blacklist":
        execution = str(raw.get("execution", "")).strip().lower()
        if execution not in EXECUTION_KINDS:
            raise ConfigError("execution 必须是 %s 之一" % "/".join(EXECUTION_KINDS))
        entry["execution"] = execution
        if execution == "slow" and "duration_s" not in entry:
            raise ConfigError("execution=slow 必须提供 duration_s（历史耗时）")
        env = str(raw.get("env", "")).strip()
        if execution == "special" and not env:
            raise ConfigError("execution=special 必须提供 env（执行所需环境）")
        if env:
            entry["env"] = env

    return entry


def load_whitelist(path, test_root):
    """返回 (batches, errors)。"""
    data = load_yaml_file(path)
    batches_raw = data.get("batches") or {}
    if not isinstance(batches_raw, dict):
        raise ConfigError("whitelist.batches 必须是 mapping: 批次名 -> 批次定义")

    batches, errors = [], []
    for name, body in batches_raw.items():
        name = str(name).strip()
        if not name:
            errors.append("白名单存在空批次名")
            continue
        body = body or {}
        description = str(body.get("description", "")).strip()
        owner = str(body.get("owner", "")).strip()
        if not description:
            errors.append("白名单批次 %s 缺少 description" % name)
        if not owner:
            errors.append("白名单批次 %s 缺少 owner" % name)
        entries_raw = body.get("entries") or []
        if not isinstance(entries_raw, list) or not entries_raw:
            errors.append("白名单批次 %s 缺少 entries" % name)
            entries_raw = []
        entries = []
        for index, raw in enumerate(entries_raw):
            try:
                entries.append(_parse_entry(raw, name, index, test_root, "whitelist"))
            except ConfigError as exc:
                errors.append("白名单批次 %s 第 %d 条: %s" % (name, index + 1, exc))
        batches.append({"name": name, "description": description, "owner": owner, "entries": entries})
    return batches, errors


def load_blacklist(path, test_root):
    """返回 (entries, errors)。"""
    data = load_yaml_file(path)
    entries_raw = data.get("entries") or []
    if not isinstance(entries_raw, list):
        raise ConfigError("blacklist.entries 必须是列表")
    entries, errors = [], []
    for index, raw in enumerate(entries_raw):
        try:
            entries.append(_parse_entry(raw, "blacklist", index, test_root, "blacklist"))
        except ConfigError as exc:
            errors.append("黑名单第 %d 条: %s" % (index + 1, exc))
    return entries, errors


# ---------------------------------------------------------------------------
# 选例
# ---------------------------------------------------------------------------


def discover_case_files(test_root):
    root = Path(test_root)
    if not root.exists():
        raise ConfigError("用例根目录不存在: %s" % test_root)
    return sorted(str(p).replace(os.sep, "/") for p in root.rglob("test_*.py") if p.is_file())


def _blacklist_entry_summary(entry, path=None):
    summary = {"path": path or entry["path"]}
    for key in ("reason", "owner", "execution", "duration_s", "env"):
        if entry.get(key) is not None:
            summary[key] = entry[key]
    if entry.get("nodeid"):
        summary["nodeid"] = entry["nodeid"]
    return summary


def match_file_blacklist(case_path, file_entries):
    for entry in file_entries:
        if path_matches_rule(entry["path"], case_path):
            return entry
    return None


def select_full(files, file_blacklist):
    items, excluded = [], []
    for path in files:
        entry = match_file_blacklist(path, file_blacklist)
        if entry is not None:
            excluded.append(_blacklist_entry_summary(entry, path))
            continue
        items.append({"path": path, "targets": None, "batch": None})
    return items, excluded


def select_whitelist(files, batches, file_blacklist, batch_filter):
    items, excluded, misses = [], [], []
    for batch in batches:
        if batch_filter and batch["name"] != batch_filter:
            continue
        for entry in batch["entries"]:
            matched = [path for path in files if path_matches_rule(entry["path"], path)]
            if not matched:
                misses.append(_blacklist_entry_summary(entry))
                continue
            for path in matched:
                black = match_file_blacklist(path, file_blacklist)
                if black is not None:
                    excluded.append(_blacklist_entry_summary(black, path))
                    continue
                item = {
                    "path": path,
                    "targets": [entry.get("nodeid") or path],
                    "batch": batch["name"],
                }
                if entry.get("dimensions"):
                    item["dimensions"] = list(entry["dimensions"])
                items.append(item)
    return items, excluded, misses


def execution_selected(entry_execution, execution_filter):
    if execution_filter == "all":
        return True
    if execution_filter == "auto":
        # 特殊环境用例需在满足环境条件的专用任务里执行, 默认不与常用例混跑
        return entry_execution != "special"
    return entry_execution == execution_filter


def select_blacklist(files, entries, execution_filter):
    items, deferred, misses = [], [], []
    for entry in entries:
        if not execution_selected(entry["execution"], execution_filter):
            deferred.append(_blacklist_entry_summary(entry))
            continue
        matched = [path for path in files if path_matches_rule(entry["path"], path)]
        if not matched:
            misses.append(_blacklist_entry_summary(entry))
            continue
        for path in matched:
            items.append(
                {
                    "path": path,
                    "targets": [entry.get("nodeid") or path],
                    "batch": "blacklist-%s" % entry["execution"],
                }
            )
    return items, deferred, misses


# ---------------------------------------------------------------------------
# 分批
# ---------------------------------------------------------------------------


def batch_group(case_path, test_root):
    """按目录/API 稳定分组: torch/optim, torch/nn, torch/Tensor ... 扁平 API 归入 root。"""
    prefix = test_root.rstrip("/") + "/"
    rel = case_path[len(prefix):] if case_path.startswith(prefix) else case_path
    parts = rel.split("/")
    if len(parts) >= 4:
        return "/".join(parts[:2])
    return "root"


def build_batches(items, test_root, max_files):
    groups = {}
    for item in items:
        key = item.get("batch") or batch_group(item["path"], test_root)
        groups.setdefault(key, []).append(item)

    batches = []
    for key in sorted(groups):
        by_file = {}
        for item in groups[key]:
            slot = by_file.setdefault(item["path"], {"whole": False, "targets": [], "dimensions": set()})
            if item["targets"] is None:
                slot["whole"] = True
            else:
                slot["targets"].extend(item["targets"])
            if item.get("dimensions"):
                slot["dimensions"].update(item["dimensions"])

        files = sorted(by_file)
        for offset in range(0, len(files), max_files):
            chunk = files[offset:offset + max_files]
            name = key.replace("/", "-")
            if len(files) > max_files:
                name = "%s-p%d" % (name, offset // max_files + 1)
            batch = {"name": name, "group": key, "files": [], "dimensions": set()}
            for path in chunk:
                slot = by_file[path]
                batch["files"].append(
                    {"file": path, "targets": None if slot["whole"] else sorted(slot["targets"])}
                )
                batch["dimensions"].update(slot["dimensions"])
            batch["dimensions"] = sorted(batch["dimensions"])
            batches.append(batch)
    return batches


def batch_deselect_args(batch, nodeid_blacklist):
    """黑名单中的 nodeid 条目转为 pytest --deselect（支持类级/方法级前缀）。"""
    batch_paths = [item["file"] for item in batch["files"]]
    args = []
    for entry in nodeid_blacklist:
        target = entry["nodeid"]
        if any(path_matches_rule(entry["path"], path) or target.startswith(path) for path in batch_paths):
            args.append("--deselect=%s" % target)
    return args


# ---------------------------------------------------------------------------
# 执行
# ---------------------------------------------------------------------------


def build_pytest_base(batch):
    base = [sys.executable, "-m", "pytest", "--no-header", "-p", "no:cacheprovider"]
    if batch["dimensions"]:
        base.extend(["-k", " or ".join(batch["dimensions"])])
    return base


def batch_targets(batch):
    targets = []
    for item in batch["files"]:
        targets.extend(item["targets"] or [item["file"]])
    return targets


def parse_collected_nodeids(stdout):
    nodeids = []
    for line in stdout.splitlines():
        line = line.strip()
        if COLLECT_LINE_RE.match(line):
            nodeids.append(line)
    return nodeids


def planned_identity(nodeid):
    """nodeid -> (点号形式的模块+类名, 方法名), 用于与 junit classname 对齐。"""
    path, _, rest = nodeid.partition("::")
    stem = path[:-3] if path.endswith(".py") else path
    dotted = stem.replace("/", ".")
    parts = rest.split("::") if rest else []
    if len(parts) >= 2:
        dotted += "." + ".".join(parts[:-1])
    return dotted, (parts[-1] if parts else "")


def junit_case_identity(case):
    identity = {
        "file": (case.get("file") or "").replace(os.sep, "/"),
        "classname": case.get("classname") or "",
        "name": case.get("name") or "",
        "class_part": "",
    }
    if identity["file"]:
        stem = identity["file"][:-3] if identity["file"].endswith(".py") else identity["file"]
        dotted = stem.replace("/", ".")
        if identity["classname"].startswith(dotted + "."):
            identity["class_part"] = identity["classname"][len(dotted) + 1:]
    return identity


def junit_case_nodeid(identity):
    classname, name, file_attr = identity["classname"], identity["name"], identity["file"]
    if file_attr:
        if identity.get("class_part"):
            return "%s::%s::%s" % (file_attr, identity["class_part"], name)
        return "%s::%s" % (file_attr, name)
    return "%s.%s" % (classname, name) if name else classname


def resolve_reported_nodeid(identity, planned):
    """把 junit 结果对回收集到的 nodeid（junit 不保证带 file/class 结构）。"""
    file_attr, classname, name = identity["file"], identity["classname"], identity["name"]
    if file_attr:
        direct = "%s::%s" % (file_attr, name)
        if direct in planned:
            return direct
        candidates = [
            nodeid
            for nodeid in planned
            if nodeid.startswith(file_attr + "::") and nodeid.endswith("::" + name)
        ]
        if len(candidates) == 1:
            return candidates[0]

    candidates = [nodeid for nodeid in planned if planned_identity(nodeid) == (classname, name)]
    if len(candidates) == 1:
        return candidates[0]

    candidates = [nodeid for nodeid in planned if nodeid.endswith("::" + name)]
    if len(candidates) == 1:
        return candidates[0]
    return None


def parse_junit_results(xml_path):
    """返回 [{'identity','status','message','duration'}]。"""
    results = []
    try:
        root = ET.parse(str(xml_path)).getroot()
    except (ET.ParseError, OSError):
        return results

    for case in root.iter("testcase"):
        status = "passed"
        message = ""
        for child in case:
            if child.tag == "failure":
                status = "failed"
                message = child.get("message") or (child.text or "").strip()
            elif child.tag == "error":
                status = "error"
                message = child.get("message") or (child.text or "").strip()
            elif child.tag == "skipped":
                if (child.get("type") or "") == "pytest.xfail":
                    status = "passed"
                else:
                    status = "skipped"
                message = child.get("message") or (child.text or "").strip()
        try:
            duration = float(case.get("time") or 0.0)
        except ValueError:
            duration = 0.0
        results.append(
            {
                "identity": junit_case_identity(case),
                "status": status,
                "message": " ".join(message.split())[:400],
                "duration": duration,
            }
        )
    return results


def sanitize_pythonpath(value, cwd):
    """剔除 PYTHONPATH 中等价于 cwd 的条目（空项、"."、指向 cwd 的绝对路径）。"""
    cwd_real = os.path.realpath(cwd)
    return os.pathsep.join(
        part
        for part in value.split(os.pathsep)
        if part.strip() and os.path.realpath(part) != cwd_real
    )


def log_progress(message):
    """进度行立即刷出: CI 日志非 TTY, 否则要等进程结束才可见。"""
    print(message, flush=True)


class ProgressTracker:
    """每条用例执行完打印一行, 格式同 nightly_run_npu_test_shard.py 的 ProgressTracker（nodeid 不截断）;
    单条用例超过 PROGRESS_INTERVAL_SECONDS 无输出时打印一行心跳。"""

    def __init__(self, batch_name, timeout, planned=None):
        self.batch_name = batch_name
        self.timeout = timeout
        self.planned = planned
        self.started = time.time()
        self.last_output = self.started
        self.last_result_time = self.started
        self.completed = 0
        self.current = ""
        self.current_started = self.started

    def feed_line(self, line):
        match = VERBOSE_RESULT_RE.match(line)
        if not match or self.planned is None:
            return
        self.completed += 1
        now = time.time()
        nodeid = match.group(1)
        # pytest -v 不输出单条耗时: 见过用例开始（未写完的行）按开始时间算, 否则按上一条结束时间算
        duration = now - (self.current_started if nodeid == self.current else self.last_result_time)
        self.last_result_time = now
        log_progress(
            "[%d/%d] %.1f%% %s %s (%.1fs) [elapsed: %ds]"
            % (
                self.completed,
                self.planned,
                self.completed / self.planned * 100,
                PROGRESS_STATUS_ICONS[match.group(2)],
                nodeid,
                duration,
                now - self.started,
            )
        )

    def feed_partial(self, pending):
        # pytest -v 在用例开始时先写出 nodeid, 结束后才补 PASSED/FAILED 并换行
        nodeid = pending.strip()
        if ".py::" in nodeid and " " not in nodeid and nodeid != self.current:
            self.current = nodeid
            self.current_started = time.time()

    def due(self):
        return time.time() - self.last_output >= PROGRESS_INTERVAL_SECONDS

    def heartbeat(self):
        self.last_output = time.time()
        if self.planned is None:
            text = "用例收集中, 已耗时 %.1fs, 超时上限 %ds" % (self.last_output - self.started, self.timeout)
        elif not self.current:
            text = "等待首条用例结果, 已完成 %d/%d" % (self.completed, self.planned)
        else:
            text = "已完成 %d/%d, 当前用例已运行 %.1fs: %s" % (
                self.completed,
                self.planned,
                self.last_output - self.current_started,
                self.current,
            )
        log_progress("[progress] %s %s" % (self.batch_name, text))


def run_pytest(cmd, env, timeout, log_path, progress=None):
    """执行 pytest: 输出边读边写入日志文件, progress 不为空时逐条打印进度; 超时终止子进程。"""
    started = time.time()
    timed_out = False
    chunks = []
    decoder = codecs.getincrementaldecoder("utf-8")("replace")
    pending = ""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, bufsize=0)
    deadline = started + timeout
    with open(log_path, "wb") as handle, selectors.DefaultSelector() as selector:
        selector.register(proc.stdout, selectors.EVENT_READ)
        while True:
            now = time.time()
            if now >= deadline:
                timed_out = True
                proc.kill()
                break
            if selector.select(timeout=min(PROGRESS_INTERVAL_SECONDS, deadline - now)):
                chunk = os.read(proc.stdout.fileno(), 65536)
                if not chunk:
                    break
                chunks.append(chunk)
                handle.write(chunk)
                lines = (pending + decoder.decode(chunk)).split("\n")
                pending = lines.pop()
                if progress:
                    for line in lines:
                        progress.feed_line(line)
                    progress.feed_partial(pending)
                    progress.last_output = time.time()
            if progress and progress.due():
                progress.heartbeat()
    proc.stdout.close()
    returncode = proc.wait()
    if timed_out:
        with open(log_path, "ab") as handle:
            handle.write(("\n<< batch timed out after %ss >>\n" % timeout).encode("utf-8"))
    output = b"".join(chunks).decode("utf-8", "replace")
    return output, -1 if timed_out else returncode, timed_out, time.time() - started


def execute_batch(batch, args, report_dir, env, nodeid_blacklist):
    junit_path = report_dir / "junit" / ("%s.xml" % batch["name"])
    log_path = report_dir / "logs" / ("%s.log" % batch["name"])
    junit_path.parent.mkdir(parents=True, exist_ok=True)

    targets = batch_targets(batch)
    deselect = batch_deselect_args(batch, nodeid_blacklist)
    base = build_pytest_base(batch)

    record = {
        "name": batch["name"],
        "group": batch["group"],
        "files": len(batch["files"]),
        "planned": 0,
        "executed": 0,
        "passed": 0,
        "failed": 0,
        "errors": 0,
        "skipped": 0,
        "not_executed": 0,
        "skipped_without_reason": 0,
        "duration": 0.0,
        "status": PASSED_STATUS,
        "message": "",
        "failures": [],
        "skips": [],
        "not_executed_cases": [],
    }

    log_progress("[batch] %s 收集用例: %d 个文件 (超时上限 %ds)" % (batch["name"], len(batch["files"]), args.collect_timeout))
    collect_out, collect_rc, collect_timeout, collect_duration = run_pytest(
        base + ["-q", "--collect-only"] + deselect + targets,
        env,
        args.collect_timeout,
        log_path.with_name(batch["name"] + "-collect.log"),
        ProgressTracker(batch["name"], args.collect_timeout),
    )
    planned = parse_collected_nodeids(collect_out)
    record["planned"] = len(planned)
    log_progress(
        "[batch] %s 收集结束: 规划 %d 条, returncode=%s, 耗时 %.1fs"
        % (batch["name"], len(planned), collect_rc, collect_duration)
    )

    if collect_timeout or collect_rc not in (0, 3, 5):
        record["status"] = COLLECT_ERROR_STATUS
        record["message"] = "用例收集失败(returncode=%s)" % collect_rc
        record["not_executed"] = len(planned)
        record["not_executed_cases"] = [
            {"nodeid": nodeid, "reason": "用例收集失败, 未执行"} for nodeid in planned
        ]
        return record

    if not planned:
        record["status"] = NO_TESTS_STATUS
        record["message"] = "批次内无用例"
        return record

    if junit_path.exists():
        junit_path.unlink()
    log_progress("[batch] %s 开始执行: 规划 %d 条 (超时上限 %ds)" % (batch["name"], len(planned), args.batch_timeout))
    exec_out, exec_rc, exec_timeout, duration = run_pytest(
        base + ["-v", "-ra", "--tb=short", "--junitxml=%s" % junit_path] + deselect + targets,
        env,
        args.batch_timeout,
        log_path,
        ProgressTracker(batch["name"], args.batch_timeout, len(planned)),
    )
    record["duration"] = duration

    results = parse_junit_results(junit_path)
    remaining = set(planned)
    for result in results:
        identity = result["identity"]
        nodeid = resolve_reported_nodeid(identity, remaining)
        if nodeid is not None:
            remaining.discard(nodeid)
        display = nodeid or junit_case_nodeid(identity)
        status = result["status"]
        record["executed"] += 1
        if status == "passed":
            record["passed"] += 1
        elif status in ("failed", "error"):
            record["failed" if status == "failed" else "errors"] += 1
            record["failures"].append({"nodeid": display, "status": status, "message": result["message"]})
        else:
            record["skipped"] += 1
            reason = result["message"] or ""
            if reason.strip().lower() in ("", "skipped"):
                record["skipped_without_reason"] += 1
                reason = "未提供跳过原因"
            record["skips"].append({"nodeid": display, "reason": reason})

    if remaining:
        reason = "批次执行超时(%ss), 未执行" % args.batch_timeout if exec_timeout else "批次进程异常退出(returncode=%s), 未执行" % exec_rc
        record["not_executed"] = len(remaining)
        record["not_executed_cases"] = [{"nodeid": nodeid, "reason": reason} for nodeid in sorted(remaining)]

    if exec_timeout:
        record["status"] = BATCH_TIMEOUT_STATUS
        record["message"] = "批次执行超时(%ss)" % args.batch_timeout
    elif record["failed"] or record["errors"] or record["not_executed"]:
        record["status"] = FAILED_STATUS
        record["message"] = "失败 %d, 错误 %d, 未执行 %d" % (
            record["failed"],
            record["errors"],
            record["not_executed"],
        )
    if args.verbose:
        print(
            "[batch] %-24s planned=%-5d executed=%-5d passed=%-5d failed=%-3d errors=%-3d "
            "skipped=%-3d not_executed=%-3d %s"
            % (
                record["name"],
                record["planned"],
                record["executed"],
                record["passed"],
                record["failed"],
                record["errors"],
                record["skipped"],
                record["not_executed"],
                record["status"],
            )
        )
    return record


# ---------------------------------------------------------------------------
# 报告
# ---------------------------------------------------------------------------


def format_duration(seconds):
    return "%.1fs" % float(seconds)


def markdown_cell(text):
    """转义竖线, 避免报错信息撑破 markdown 表格。"""
    return str(text).replace("|", "\\|")


def render_table(headers, rows):
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for row in rows:
        lines.append("| " + " | ".join(str(cell) for cell in row) + " |")
    return lines


def write_report(report_dir, summary):
    totals = summary["totals"]
    overview_rows = [
        ["执行范围", summary["scope"]],
        ["黑名单执行过滤", summary["execution"]],
        ["用例根目录", summary["test_root"]],
        ["批次 / 文件", "%d / %d" % (totals["batches"], totals["files"])],
        ["规划用例", totals["planned"]],
        ["实际执行", totals["executed"]],
        ["通过", totals["passed"]],
        ["失败", totals["failed"]],
        ["错误", totals["errors"]],
        ["跳过", totals["skipped"]],
        ["跳过缺原因", totals["skipped_without_reason"]],
        ["未执行", totals["not_executed"]],
        ["黑名单排除文件", len(summary["blacklist"]["excluded"])],
        ["黑名单待专用任务", len(summary["blacklist"]["deferred"])],
        ["整体状态", summary["status"]],
        ["耗时", format_duration(totals["duration"])],
    ]
    lines = ["# test/api_supplement 分层执行报告", "", "## 概览"]
    lines.extend(render_table(["项", "值"], overview_rows))

    lines.extend(["", "## 批次执行统计"])
    batch_rows = [
        [
            batch["name"],
            batch["files"],
            batch["planned"],
            batch["executed"],
            batch["passed"],
            batch["failed"],
            batch["errors"],
            batch["skipped"],
            batch["not_executed"],
            batch["status"],
            format_duration(batch["duration"]),
        ]
        for batch in summary["batches"]
    ] or [["-"] * 11]
    lines.extend(
        render_table(
            ["批次", "文件数", "规划用例", "实际执行", "通过", "失败", "错误", "跳过", "未执行", "状态", "耗时"],
            batch_rows,
        )
    )

    failure_rows = [
        [
            markdown_cell(item["nodeid"]),
            batch["name"],
            FAILURE_STATUS_LABELS.get(item["status"], item["status"]),
            markdown_cell(item["message"]) or "-",
        ]
        for batch in summary["batches"]
        for item in batch["failures"]
    ]
    if failure_rows:
        lines.extend(["", "## 失败明细"])
        lines.extend(render_table(["用例", "批次", "类型", "原因"], failure_rows[:MAX_DETAIL_ROWS]))
        if len(failure_rows) > MAX_DETAIL_ROWS:
            lines.extend(["", "> 共 %d 条, 仅展示前 %d 条。" % (len(failure_rows), MAX_DETAIL_ROWS)])

    skip_rows = [
        [
            markdown_cell(item["nodeid"]),
            batch["name"],
            kind,
            markdown_cell(item["reason"]),
        ]
        for batch in summary["batches"]
        for kind, key in (("跳过", "skips"), ("未执行", "not_executed_cases"))
        for item in batch[key]
    ]
    if skip_rows:
        lines.extend(["", "## 跳过 / 未执行明细"])
        lines.extend(render_table(["用例", "批次", "类型", "原因"], skip_rows[:MAX_DETAIL_ROWS]))
        if len(skip_rows) > MAX_DETAIL_ROWS:
            lines.append("")
            lines.append("> 共 %d 条, 仅展示前 %d 条。" % (len(skip_rows), MAX_DETAIL_ROWS))

    if summary["blacklist"]["excluded"]:
        lines.extend(["", "## 黑名单排除明细"])
        lines.extend(
            render_table(
                ["用例", "原因", "执行方式", "负责人", "历史耗时(s)"],
                [
                    [
                        item.get("nodeid") or item["path"],
                        item.get("reason", "-"),
                        item.get("execution", "-"),
                        item.get("owner", "-"),
                        item.get("duration_s", "-"),
                    ]
                    for item in summary["blacklist"]["excluded"][:MAX_DETAIL_ROWS]
                ],
            )
        )

    if summary["blacklist"]["deferred"]:
        lines.extend(["", "## 黑名单待专用任务执行"])
        lines.extend(
            render_table(
                ["用例", "原因", "执行方式", "环境要求", "负责人"],
                [
                    [
                        item.get("nodeid") or item["path"],
                        item.get("reason", "-"),
                        item.get("execution", "-"),
                        item.get("env", "-"),
                        item.get("owner", "-"),
                    ]
                    for item in summary["blacklist"]["deferred"]
                ],
            )
        )

    if summary["whitelist"]["batches"]:
        lines.extend(["", "## 白名单批次"])
        lines.extend(
            render_table(
                ["批次", "说明", "负责人"],
                [[b["name"], b["description"], b["owner"]] for b in summary["whitelist"]["batches"]],
            )
        )

    if summary["messages"]:
        lines.extend(["", "## 提示"])
        lines.extend(["- " + message for message in summary["messages"]])

    (report_dir / "supplement_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (report_dir / "supplement_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="test/api_supplement 白名单/黑名单分层执行")
    parser.add_argument("--scope", choices=SCOPE_CHOICES, default="full", help="执行范围, 默认 full")
    parser.add_argument(
        "--execution",
        choices=EXECUTION_CHOICES,
        default="auto",
        help="blacklist 范围的执行方式过滤: auto=slow+dedicated, all=全部",
    )
    parser.add_argument("--batch", default="", help="仅执行指定白名单批次")
    parser.add_argument("--test-root", default=DEFAULT_TEST_ROOT, help="补充用例根目录")
    parser.add_argument("--whitelist", default=DEFAULT_TEST_ROOT + "/config/whitelist.yml")
    parser.add_argument("--blacklist", default=DEFAULT_TEST_ROOT + "/config/blacklist.yml")
    parser.add_argument("--report-dir", default="supplement-report", help="报告输出目录")
    parser.add_argument("--plan-output", default="", help="dry-run 时输出执行计划 JSON 的路径")
    parser.add_argument("--max-files-per-batch", type=int, default=40, help="单批次最大文件数")
    parser.add_argument("--batch-timeout", type=int, default=3600, help="单批次执行超时(秒)")
    parser.add_argument("--collect-timeout", type=int, default=600, help="单批次收集超时(秒)")
    parser.add_argument(
        "--strict-skip-reason",
        action="store_true",
        help="存在未提供原因的跳过用例时以非零码退出（统一要求: 跳过项必须有明确原因）",
    )
    parser.add_argument("--dry-run", action="store_true", help="只输出执行计划, 不执行用例")
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args(argv)


def build_summary(args, status, batches, totals, blacklist_info, whitelist_info, messages):
    return {
        "scope": args.scope,
        "execution": args.execution,
        "test_root": args.test_root,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "status": status,
        "totals": totals,
        "batches": batches,
        "blacklist": blacklist_info,
        "whitelist": whitelist_info,
        "messages": messages,
    }


def main(argv=None):
    args = parse_args(argv)
    # CI 日志非 TTY, Python 默认全缓冲: 改为按行刷新, 否则所有进度行都要等进程结束才输出
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(line_buffering=True)
        except (AttributeError, ValueError):
            pass
    report_dir = Path(args.report_dir)
    messages = []

    try:
        files = discover_case_files(args.test_root)
        if not files:
            raise ConfigError("%s 下没有 test_*.py 用例" % args.test_root)
        white_batches, white_errors = load_whitelist(Path(args.whitelist), args.test_root)
        black_entries, black_errors = load_blacklist(Path(args.blacklist), args.test_root)
    except ConfigError as exc:
        print("ERROR: %s" % exc, file=sys.stderr)
        return 2

    errors = white_errors + black_errors
    if errors:
        for message in errors:
            print("ERROR: %s" % message, file=sys.stderr)
        return 2

    file_blacklist = [entry for entry in black_entries if not entry.get("nodeid")]
    nodeid_blacklist = [entry for entry in black_entries if entry.get("nodeid")]

    blacklist_info = {"excluded": [], "deferred": [], "deselect_rules": [e["nodeid"] for e in nodeid_blacklist]}
    whitelist_info = {"batches": [], "misses": []}

    if args.scope == "full":
        items, excluded = select_full(files, file_blacklist)
        blacklist_info["excluded"] = excluded
        deselect_rules = nodeid_blacklist
    elif args.scope == "whitelist":
        deselect_rules = nodeid_blacklist
        if args.batch and args.batch not in {batch["name"] for batch in white_batches}:
            print(
                "ERROR: 白名单中不存在批次 %s（现有批次: %s）"
                % (args.batch, ", ".join(sorted(b["name"] for b in white_batches)) or "空"),
                file=sys.stderr,
            )
            return 2
        if not white_batches:
            message = "白名单为空（%s）, 本次不执行用例; 新增高优 API 时请先补充批次" % args.whitelist
            print(message, file=sys.stderr)
            messages.append(message)
        items, excluded, misses = select_whitelist(files, white_batches, file_blacklist, args.batch)
        blacklist_info["excluded"] = excluded
        whitelist_info["misses"] = misses
        whitelist_info["batches"] = [
            {"name": b["name"], "description": b["description"], "owner": b["owner"]}
            for b in white_batches
            if not args.batch or b["name"] == args.batch
        ]
        if misses:
            for miss in misses:
                print("ERROR: 白名单条目未匹配到任何用例: %s" % miss["path"], file=sys.stderr)
            return 2
    else:
        # blacklist 范围: 这些用例正是本任务要看护的对象, 不再转为 --deselect
        deselect_rules = []
        items, deferred, misses = select_blacklist(files, black_entries, args.execution)
        blacklist_info["deferred"] = deferred
        if misses:
            for miss in misses:
                print("ERROR: 黑名单条目未匹配到任何用例: %s" % miss["path"], file=sys.stderr)
            return 2
        if not items and not deferred:
            message = "黑名单为空（%s）, 本次不执行用例" % args.blacklist
            print(message, file=sys.stderr)
            messages.append(message)

    batches = build_batches(items, args.test_root, max(1, args.max_files_per_batch))

    if args.dry_run:
        plan = {
            "scope": args.scope,
            "execution": args.execution,
            "test_root": args.test_root,
            "total_files": len({item["file"] for batch in batches for item in batch["files"]}),
            "total_batches": len(batches),
            "blacklist_excluded": blacklist_info["excluded"],
            "blacklist_deferred": blacklist_info["deferred"],
            "batches": [
                {
                    "name": batch["name"],
                    "group": batch["group"],
                    "files": [item["file"] for item in batch["files"]],
                    "dimensions": batch["dimensions"],
                }
                for batch in batches
            ],
            "messages": messages,
        }
        if args.plan_output:
            Path(args.plan_output).write_text(
                json.dumps(plan, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
            )
        print(json.dumps(plan, indent=2, ensure_ascii=False))
        return 0

    env = os.environ.copy()
    env[RUN_FLAG_ENV] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    env.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "1")
    env.setdefault("PYTORCH_TEST_NPU", "1")
    # 用例在 NPU 上经 torch_npu.contrib.transfer_to_npu 运行, torch.cuda.get_device_capability
    # 被映射到 torch.npu.get_device_capability: 未配置时返回 None, 而 torch Dynamo 的
    # _device_supports_tensor_descriptor() 会直接与 (9, 0) 比较, 任何 torch.compile 都抛
    # InternalTorchDynamoError。按文档配置兼容值（不触发 >= (9, 0) 的 TMA 等 CUDA 专属分支）。
    env.setdefault("TORCH_NPU_DEVICE_CAPABILITY", "8.0")
    # pytest 以仓库根目录为 cwd 启动, CI 全量 checkout 后仓库内的 torch_npu/ 源码目录
    # （无 _C 扩展）一旦出现在 sys.path 上就会遮蔽已安装的 wheel, import torch_npu 即失败。
    # 来源有两个, 都要堵住:
    #   - python -m pytest 默认把 cwd 放到 sys.path 首位: PYTHONSAFEPATH(Python>=3.11)
    #     关闭该行为, 低版本解释器忽略该变量;
    #   - CANN set_env.sh 等导出的 PYTHONPATH 可能带空条目（如 "a:b:" 结尾的空项）或 ".",
    #     二者都等价于 cwd。
    env["PYTHONSAFEPATH"] = "1"
    env["PYTHONPATH"] = sanitize_pythonpath(env.get("PYTHONPATH", ""), os.getcwd())
    if args.verbose:
        print("[env] PYTHONSAFEPATH=1 PYTHONPATH=%s TORCH_NPU_DEVICE_CAPABILITY=%s"
              % (env["PYTHONPATH"] or "<empty>", env["TORCH_NPU_DEVICE_CAPABILITY"]))

    report_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for batch in batches:
        records.append(execute_batch(batch, args, report_dir, env, deselect_rules))

    totals = {
        "batches": len(records),
        "files": len({item["file"] for batch in batches for item in batch["files"]}),
        "planned": sum(r["planned"] for r in records),
        "executed": sum(r["executed"] for r in records),
        "passed": sum(r["passed"] for r in records),
        "failed": sum(r["failed"] for r in records),
        "errors": sum(r["errors"] for r in records),
        "skipped": sum(r["skipped"] for r in records),
        "skipped_without_reason": sum(r["skipped_without_reason"] for r in records),
        "not_executed": sum(r["not_executed"] for r in records),
        "duration": sum(r["duration"] for r in records),
    }

    bad_status = (FAILED_STATUS, BATCH_TIMEOUT_STATUS, COLLECT_ERROR_STATUS)
    failed_batches = [r["name"] for r in records if r["status"] in bad_status]
    if not records:
        status = NO_TESTS_STATUS
    elif failed_batches:
        status = FAILED_STATUS
    else:
        status = PASSED_STATUS
    if totals["skipped_without_reason"]:
        messages.append("存在 %d 条未提供原因的跳过用例" % totals["skipped_without_reason"])
    if blacklist_info["deferred"]:
        messages.append(
            "黑名单中 %d 条用例按执行方式过滤后未在本批执行, 需由慢用例/专用环境任务看护"
            % len(blacklist_info["deferred"])
        )

    summary = build_summary(args, status, records, totals, blacklist_info, whitelist_info, messages)
    write_report(report_dir, summary)

    print("=" * 72)
    print(
        "scope=%s execution=%s batches=%d planned=%d executed=%d passed=%d failed=%d "
        "errors=%d skipped=%d not_executed=%d status=%s"
        % (
            args.scope,
            args.execution,
            totals["batches"],
            totals["planned"],
            totals["executed"],
            totals["passed"],
            totals["failed"],
            totals["errors"],
            totals["skipped"],
            totals["not_executed"],
            status,
        )
    )
    for message in messages:
        print("[note] %s" % message)
    if failed_batches:
        print("[failed batches] %s" % ", ".join(failed_batches))
        return 1
    if args.strict_skip_reason and totals["skipped_without_reason"]:
        print("ERROR: %d 条跳过用例缺少明确原因" % totals["skipped_without_reason"], file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
