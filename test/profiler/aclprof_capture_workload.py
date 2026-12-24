"""Compare ACLprof via Kineto and the native Ascend profiler on the same NPU workload.

Run with matching wheels and an active CANN environment:
python3 -I test/profiler/aclprof_capture_workload.py --evidence /tmp/aclprof-comparison
"""
import argparse
import gc
import json
import os
import sqlite3
from collections import defaultdict
from decimal import Decimal
from pathlib import Path


def run_mm(x, y):
    import torch

    return torch.mm(x, y)


def run_relu(x, y):
    return x.relu()


def run_sigmoid(x, y):
    return x.sigmoid()


def run_tanh(x, y):
    return x.tanh()


# Each control has its own Python frame, ATen operator and device kernel family.
CONTROLS = (
    ((run_mm, "aten::mm", "matmul"), (run_relu, "aten::relu", "relu")),
    ((run_sigmoid, "aten::sigmoid", "sigmoid"), (run_tanh, "aten::tanh", "tanh")),
)


def kernel_matches(name, family):
    return family in name.lower().replace("_", "")


def location(event):
    return event["pid"], event["tid"], Decimal(str(event["ts"]))


def contains(outer, inner):
    pid, tid, start = location(outer)
    p, t, ts = location(inner)
    return (
        (pid, tid) == (p, t)
        and start <= ts
        and ts + Decimal(str(inner["dur"])) <= start + Decimal(str(outer["dur"]))
    )


def verify_framework_data(root, index):
    from torch_npu.profiler.analysis.prof_common_func._constant import Constant
    from torch_npu.profiler.analysis.prof_common_func._file_tag import FileTag
    from torch_npu.profiler.analysis.prof_parse._fwk_file_parser import FwkFileParser

    parser = FwkFileParser(str(root))
    ops = parser.get_file_data_by_tag(FileTag.TORCH_OP)
    for _, name, _ in CONTROLS[index]:
        matches = [op for op in ops if op.name == name]
        if len(matches) != 1:
            raise RuntimeError(f"Expected one {name} in {root}, found {len(matches)}")
        op = matches[0]
        shapes = op.args.get(Constant.INPUT_SHAPES, "").split(";")
        if shapes[0] != "128,128" or not op.args.get(Constant.INPUT_DTYPES):
            raise RuntimeError(f"Unexpected {name} inputs in {root}: {op.args}")
        if not op.call_stack or not op.inputs.get(Constant.INPUT_TENSORS):
            raise RuntimeError(f"Missing {name} call stack or tensor metadata in {root}")
    params = parser.get_file_data_by_tag(FileTag.PARAM_TENSOR_INFO)
    if not any(p.startswith("probe_weight)") for item in params for p in item.params.module_params or []):
        raise RuntimeError(f"Missing PythonTracer module parameter in {root}")
    if not any(item.params.optimizer_params for item in params):
        raise RuntimeError(f"Missing PythonTracer optimizer parameters in {root}")


def verify_links(events, index):
    intervals = [e for e in events if e.get("ph") == "X" and Decimal(str(e.get("dur", 0))) > 0]
    cpu_ops = [e for e in intervals if e.get("cat") == "cpu_op"]
    kernels = [e for e in intervals if e.get("args", {}).get("Task Type")]
    flows = defaultdict(lambda: defaultdict(list))
    for e in events:
        if e.get("cat") == "async_npu" and e.get("ph") in ("s", "f"):
            flows[e["id"]][e["ph"]].append(location(e))
    for _, op, family in CONTROLS[1 - index]:
        if any(e["name"] == op for e in cpu_ops) or any(kernel_matches(k["name"], family) for k in kernels):
            raise RuntimeError(f"Window {index} contains the other window's {op} or {family}")
    for function, op, family in CONTROLS[index]:
        frames = [e for e in intervals if e.get("cat") == "python_function" and
                  e["name"].endswith(f": {function.__name__}")]
        parents = [e for e in cpu_ops if e["name"] == op]
        if len(parents) != 1 or len(frames) != 1 or not contains(frames[0], parents[0]):
            raise RuntimeError(f"Missing or misplaced Python → {op} in window {index}")
        sources = {location(e) for e in cpu_ops if contains(parents[0], e)}
        targets = {location(k) for k in kernels if kernel_matches(k["name"], family)}
        if not targets:
            raise RuntimeError(f"Missing {family} kernel in window {index}")
        reached = set()
        for flow in flows.values():
            if not targets.intersection(flow["f"]):
                continue
            if len(flow["s"]) != 1 or len(flow["f"]) != 1:
                raise RuntimeError(f"Ambiguous {family} flow in window {index}")
            source, target = flow["s"][0], flow["f"][0]
            if source not in sources or source[:2] == target[:2] or source[2] > target[2]:
                raise RuntimeError(f"Incorrect {op} → {family} flow in window {index}: {source} → {target}")
            if target in reached:
                raise RuntimeError(f"Duplicate flow to {family} kernel at {target}")
            reached.add(target)
        if reached != targets:
            raise RuntimeError(f"Unlinked {family} kernel in window {index}")


def verify_db(database, index):
    from torch_npu.profiler.analysis.prof_common_func._constant import ApiType

    with sqlite3.connect(f"{database.as_uri()}?mode=ro", uri=True) as conn:
        ops = [row[0] for row in conn.execute(
            "SELECT s.value FROM PYTORCH_API a JOIN STRING_IDS s ON s.id=a.name"
        )]
        for i, controls in enumerate(CONTROLS):
            for op in [f"aclprof_window_{i}", *(name for _, name, _ in controls)]:
                if ops.count(op) != int(i == index):
                    raise RuntimeError(f"Incorrect DB count for {op} in {database}")
        kernels = list(conn.execute(
            "SELECT t.globalTaskId, s.value FROM COMPUTE_TASK_INFO c JOIN TASK t ON t.globalTaskId=c.globalTaskId "
            "JOIN STRING_IDS s ON s.id=c.name"
        ))
        for i, controls in enumerate(CONTROLS):
            for _, op, family in controls:
                targets = {task for task, kernel in kernels if kernel_matches(kernel, family)}
                if bool(targets) != (i == index):
                    raise RuntimeError(f"Incorrect DB kernel {family} in {database}")
                if i != index:
                    continue
                linked = set(conn.execute(
                    "SELECT t.globalTaskId, kernel.value FROM PYTORCH_API op JOIN STRING_IDS n ON n.id=op.name "
                    "JOIN PYTORCH_API launch ON launch.globalTid=op.globalTid AND launch.type=op.type "
                    "AND CAST(launch.startNs AS INTEGER)>=CAST(op.startNs AS INTEGER) "
                    "AND CAST(launch.endNs AS INTEGER)<=CAST(op.endNs AS INTEGER) "
                    "JOIN CONNECTION_IDS ids ON ids.id=launch.connectionId JOIN TASK t ON t.connectionId=ids.connectionId "
                    "JOIN COMPUTE_TASK_INFO c ON c.globalTaskId=t.globalTaskId JOIN STRING_IDS kernel ON kernel.id=c.name "
                    "WHERE op.type=? AND n.value=?", (ApiType.TORCH_OP, op)))
                if ({task for task, kernel in linked if kernel_matches(kernel, family)} != targets or
                        any(kernel_matches(kernel, other) for _, kernel in linked for _, _, other in controls
                            if other != family)):
                    raise RuntimeError(f"Incorrect DB connection from {op} to {family} tasks {targets}: {linked}")


def expect_flops(args):
    return args.with_flops and args.mstx


def capture(directory, kineto, args, inputs):
    import torch
    import torch_npu

    from torch_npu.profiler._flops_hook import FlopsHookManager

    ascend = torch_npu.profiler
    frontend = torch.profiler if kineto else ascend
    config = dict(profiler_level="Level1", export_type=args.export_type, mstx=args.mstx,
                  record_op_args=args.record_op_args)
    activities = []
    if args.activities != "npu":
        activities.append(frontend.ProfilerActivity.CPU)
    if args.activities != "cpu":
        activities.append(frontend.ProfilerActivity.PrivateUse1 if kineto else frontend.ProfilerActivity.NPU)
    if kineto:
        experimental = ascend._NPUExperimentalConfig(**config, record_python_gc_info=True)
    else:
        experimental = ascend._ExperimentalConfig(**config, gc_detect_threshold=0)
    # Exercise both PythonTracer parameter paths without adding any device kernels.
    probe = torch.nn.Identity()
    probe.probe_weight = torch.nn.Parameter(inputs[0])
    optimizer = torch.optim.SGD(probe.parameters(), lr=0.01)
    handler = ascend.tensorboard_trace_handler(str(directory), analyse_flag=not args.offline)
    with frontend.profile(
        activities=activities, schedule=frontend.schedule(wait=0, warmup=0, active=1, repeat=2),
        experimental_config=experimental, with_stack=True, record_shapes=True, profile_memory=True,
        on_trace_ready=handler, with_flops=args.with_flops,
    ) as prof:
        if kineto and prof.profile_memory:
            raise RuntimeError("ACLprof must not enable native CPU memory profiling")
        for index, controls in enumerate(CONTROLS):
            if FlopsHookManager.is_installed() != expect_flops(args):
                raise RuntimeError(f"Unexpected FLOPs hook state in {directory}, window {index}")
            with torch.profiler.record_function(f"aclprof_window_{index}"):
                if args.mstx:
                    torch_npu.npu.mstx.mark("aclprof_mstx")
                for function, _, _ in controls:
                    function(*inputs)
                if args.activities != "npu":
                    probe(inputs[0])
                    optimizer.step()  # No gradients: no parameter update.
                gc.collect(0)
            prof.step()

    if FlopsHookManager.is_installed():
        raise RuntimeError(f"FLOPs hook leaked after capture in {directory}")
    roots = sorted(directory.glob("*_ascend_pt"))
    if len(roots) != 2:
        raise RuntimeError(f"Expected two capture windows in {directory}, found {roots}")
    return roots


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--task-queue", type=int, choices=(0, 1), default=1)
    parser.add_argument("--export-type", choices=("text", "db"), default="text")
    parser.add_argument("--activities", choices=("cpu", "npu", "both"), default="both")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--mstx", action="store_true")
    parser.add_argument("--with-flops", action="store_true")
    parser.add_argument("--record-op-args", action="store_true")
    args = parser.parse_args()
    os.environ["TASK_QUEUE_ENABLE"] = str(args.task_queue)
    evidence = args.evidence.resolve()
    evidence.mkdir(parents=True, exist_ok=False)

    import torch
    from torch_npu.profiler.profiler import analyse

    inputs = (torch.ones(128, 128, device="npu"), torch.ones(128, 128, device="npu"))
    for controls in CONTROLS:
        for function, _, _ in controls:
            function(*inputs)
    torch.npu.synchronize()

    captures = {mode: capture(evidence / mode, mode == "kineto", args, inputs) for mode in ("native", "kineto")}
    raw = {}
    for mode, roots in captures.items():
        for index, root in enumerate(roots):
            info, = root.glob("profiler_info*.json")
            config = json.loads(info.read_bytes())["config"]
            common = config["common_config"]
            key = "_record_op_args" if mode == "kineto" else "record_op_args"
            if config["experimental_config"][key] != args.record_op_args:
                raise RuntimeError(f"Unexpected {key} in {info}")
            dump = root.with_name(root.name + "_op_args")
            if dump.is_dir() != args.record_op_args:
                raise RuntimeError(f"Unexpected operator argument dump directory state: {dump}")
            if common["with_flops"] != expect_flops(args):
                raise RuntimeError(f"Unexpected with_flops in {info}")
            reported = common["activities"]
            expected_activities = {"ProfilerActivity.CPU", "ProfilerActivity.NPU"} if args.activities == "both" else {
                f"ProfilerActivity.{args.activities.upper()}"
            }
            if set(reported) != expected_activities:
                raise RuntimeError(f"Unexpected activities in {info}: {reported}")
            if (root / "FRAMEWORK").is_dir() != (args.activities != "npu"):
                raise RuntimeError(f"Unexpected FRAMEWORK directory state in {root}")
            if any(path.is_dir() for path in root.glob("PROF_*")) != (args.activities != "cpu"):
                raise RuntimeError(f"Unexpected CANN directory state in {root}")
            files = {f.name for f in (root / "FRAMEWORK").glob("torch.*") if f.stat().st_size}
            raw[mode, index] = files
            expected = {"torch.op_range", "torch.memory_usage", "torch.python_tracer_func",
                        "torch.python_tracer_hash", "torch.gc_record"}
            if args.task_queue:
                expected.add("torch.op_mark")
            print(f"{mode} window {index}: {root}; FRAMEWORK files: {sorted(files)}", flush=True)
            if args.activities != "npu" and expected - files:
                raise RuntimeError(f"Missing {expected - files} in {root}")
            if args.activities != "npu":
                verify_framework_data(root, index)
            if args.offline:
                analyse(str(root))
            # CPU-to-device links only exist when both sides were captured.
            if args.activities != "both":
                continue
            output = root / "ASCEND_PROFILER_OUTPUT"
            if args.export_type == "db":
                database, = output.glob("ascend_pytorch_profiler*.db")
                verify_db(database, index)
            else:
                events = json.loads((output / "trace_view.json").read_text(encoding="utf-8"))
                verify_links(events, index)
                if args.mstx and not any(e.get("name") == "aclprof_mstx" for e in events):
                    raise RuntimeError(f"Missing MSTX mark in {root}")
                # Only the first window contains torch.mm on two 128 x 128 matrices.
                has_mm_flops = any(e.get("name") == f"{2 * 128 ** 3}-mm" for e in events)
                if has_mm_flops != (expect_flops(args) and index == 0):
                    raise RuntimeError(f"Unexpected FLOPs range in {root}")
    for index in range(2):
        missing = raw["native", index] - raw["kineto", index]
        if missing:
            raise RuntimeError(f"Window {index}: raw files present only in the native capture: {sorted(missing)}")
    print(f"ACLprof and native capture checks completed for {evidence}")


if __name__ == "__main__":
    main()
