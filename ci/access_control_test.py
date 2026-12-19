# -*- coding: UTF-8 -*-

import os
import sys
import subprocess
import threading
import queue
import argparse
import shutil
import json
from pathlib import Path
import random
import time
import psutil
from access_control import (
    TestMgr,
    BASE_DIR, TEST_DIR, SLOW_TEST_BLOCKLIST, NOT_RUN_DIRECTLY, EXEC_TIMEOUT, NETWORK_OPS_DIR
)
from split_by_time import (
    load_and_validate_time_data, split_by_time, get_test_key,
    estimate_core_select_tasks, estimate_total_tasks,
)

sys.path.insert(0, str(TEST_DIR))
from version_mark import set_ci_version_range


def parse_between_version(raw_args):
    """Parse --between_version arguments into (ci_min, ci_max) tuples."""
    ci_min, ci_max = None, None
    try:
        for raw_arg in raw_args:
            for arg in raw_arg.split():
                if arg.startswith("min="):
                    ci_min = tuple(int(x) for x in arg[4:].split("."))
                elif arg.startswith("max="):
                    ci_max = tuple(int(x) for x in arg[4:].split("."))
                else:
                    # Bare value: first one is min, second is max.
                    if ci_min is None:
                        ci_min = tuple(int(x) for x in arg.split("."))
                    else:
                        ci_max = tuple(int(x) for x in arg.split("."))
    except ValueError:
        print(f"Error: invalid version in --between_version "
              f"{' '.join(raw_args)}\n"
              f"Expected format: --between_version min=2.10 max=2.12 "
              f"or --between_version 2.10 2.12")
        sys.exit(1)
    if ci_min is None and ci_max is None:
        raise ValueError("--between_version requires at least one version")
    return ci_min, ci_max


def fetch_acl_headers():
    acl_dest = BASE_DIR / 'third_party' / 'acl' / 'inc' / 'acl'
    acl_src = BASE_DIR / 'third_party' / 'acl_src'

    print(" --- Fetching ACL headers...")

    copied_from_submodule = False

    # 1. Try submodule source
    runtime_acl = acl_src / 'runtime' / 'include' / 'external' / 'acl'
    if runtime_acl.is_dir():
        acl_dest.mkdir(parents=True, exist_ok=True)
        shutil.copytree(str(runtime_acl), str(acl_dest), dirs_exist_ok=True)
        print(" --- Copied runtime acl headers")
        copied_from_submodule = True

    ge_acl = acl_src / 'ge' / 'inc' / 'external' / 'acl'
    if ge_acl.is_dir():
        acl_dest.mkdir(parents=True, exist_ok=True)
        shutil.copytree(str(ge_acl), str(acl_dest), dirs_exist_ok=True)
        print(" --- Copied ge acl headers")
        copied_from_submodule = True

    super_kernel_src = acl_src / 'graph-autofusion' / 'super_kernel' / 'include' / 'super_kernel' / 'super_kernel.h'
    if super_kernel_src.is_file():
        acl_dest.mkdir(parents=True, exist_ok=True)
        shutil.copy2(str(super_kernel_src), str(acl_dest / 'super_kernel.h'))
        print(" --- Copied super_kernel.h")
        copied_from_submodule = True

    if copied_from_submodule:
        converter_deps = BASE_DIR / 'fxrt' / 'third_party' / 'prepare_converter_deps.py'
        if converter_deps.is_file():
            subprocess.run([sys.executable, str(converter_deps)], check=True)
        if acl_src.is_dir():
            shutil.rmtree(str(acl_src))
            print(" --- Cleaned up acl_src submodule directories")
    else:
        # 2. Fallback: copy from installed torch_npu
        try:
            import torch_npu
            installed_acl = Path(
                torch_npu.__file__).resolve().parent / 'include' / 'acl'
            if installed_acl.is_dir():
                acl_dest.mkdir(parents=True, exist_ok=True)
                shutil.copytree(str(installed_acl), str(acl_dest), dirs_exist_ok=True)
                print(" --- Fallback: copied acl headers from installed torch_npu")
        except Exception as e:
            print(f" --- Fallback failed: {e}")

    print(" --- ACL headers fetched successfully")


def exec_ut(files, test_classes=None):
    """
    执行单元测试文件，其中存在失败，则标识异常并打印相关信息。

    Args:
        files: {'ut_files': [...], 'op_ut_files': [...]}
        test_classes: {'ut_files': {file_path: [class_name, ...]}, 'op_ut_files': {}}
                      当文件有类级拆分时，逐个类执行并记录类级耗时。
    """

    def get_op_name(ut_file):
        op_name = str(ut_file.split('/')[-1].split('.')[0])
        return op_name[5:] if op_name.startswith("test_") else op_name

    def get_ut_name(ut_file):
        if 'op-plugin' in str(Path(ut_file)):
            return str(Path(ut_file).relative_to(NETWORK_OPS_DIR))[:-3]
        return str(Path(ut_file).relative_to(TEST_DIR))[:-3]

    def get_ut_cmd(ut_type, ut_file):
        cmd = [sys.executable, "run_test.py", "-v"]
        if ut_type == "op_ut_files":
            # do not skip ops related test entries
            return cmd + ["-e"] + SLOW_TEST_BLOCKLIST[1:] + ["-i", "test_ops", "--", "-k", "_" + get_op_name(ut_file)]
        if 'op-plugin' in str(Path(ut_file)):
            cmd = [sys.executable, NETWORK_OPS_DIR / "run_test.py", "-v"]
        return cmd + ["-i", get_ut_name(ut_file)]

    def wait_thread(process, event_timer):
        process.wait()
        event_timer.set()

    def enqueue_output(out, log_queue):
        for line in iter(out.readline, b''):
            log_queue.put(line.decode('utf-8', errors='ignore'))
        out.close()
        return

    def start_thread(fn, *args):
        stdout_t = threading.Thread(target=fn, args=args)
        stdout_t.daemon = True
        stdout_t.start()

    def print_subprocess_log(log_queue):
        while not log_queue.empty():
            print((log_queue.get()).strip())

    def run_cmd_with_timeout(cmd):
        os.chdir(str(TEST_DIR))
        stdout_queue = queue.Queue()
        event_timer = threading.Event()

        p = subprocess.Popen(cmd, stderr=subprocess.STDOUT, stdout=subprocess.PIPE)
        start_thread(wait_thread, p, event_timer)
        start_thread(enqueue_output, p.stdout, stdout_queue)

        try:
            event_timer.wait(EXEC_TIMEOUT)
            ret = p.poll()
            if ret:
                print_subprocess_log(stdout_queue)
            if not event_timer.is_set():
                ret = 1
                parent_process = psutil.Process(p.pid)
                for children_process in parent_process.children(recursive=True):
                    children_process.kill()
                p.kill()
                p.terminate()
                print("Timeout: Command '{}' timed out after {} seconds".format(" ".join(cmd), EXEC_TIMEOUT))
                print_subprocess_log(stdout_queue)
        except Exception as err:
            ret = 1
            print(err)
        return ret

    def run_tests(test_files, test_classes_map=None):
        test_infos = []
        success_durations = {}
        has_failed = 0
        init_method = random.randint(1, 2)
        for ut_type, ut_files in test_files.items():
            classes_map = (test_classes_map or {}).get(ut_type, {})
            for ut_file in ut_files:
                test_key = get_test_key(ut_file, ut_type)
                classes_to_run = classes_map.get(ut_file)

                if classes_to_run:
                    # 类级执行：逐个类执行并记录耗时
                    class_durations = {}
                    for class_name in classes_to_run:
                        cmd = get_ut_cmd(ut_type, ut_file)
                        if ut_type == "op_ut_files":
                            # op_ut_files 不进行类级拆分，理论上不会走到这里
                            ut_info = "test_ops _" + get_op_name(ut_file)
                        elif 'op-plugin' in str(Path(ut_file)):
                            cmd = cmd + ["--", "-k", class_name]
                            ut_info = f"{test_key}.{class_name}"
                        else:
                            cmd = cmd + ["--init_method={}".format(init_method), "--", "-k", class_name]
                            ut_info = f"{test_key}.{class_name}"
                        t_start = time.time()
                        ret = run_cmd_with_timeout(cmd)
                        elapsed = time.time() - t_start
                        duration = "{:.1f}s".format(elapsed)
                        if ret:
                            has_failed = ret
                            test_infos.append("exec ut {} failed. [{}]".format(ut_info, duration))
                        else:
                            test_infos.append("exec ut {} success. [{}]".format(ut_info, duration))
                            class_durations[class_name] = round(elapsed, 1)
                        init_method = 2 if init_method == 1 else 1
                    # 记录类级耗时数据：总耗时为当前机器上执行的各类耗时之和
                    if class_durations:
                        total_time = round(sum(class_durations.values()), 1)
                        success_durations[test_key] = {
                            'total_time': total_time,
                            'classes': class_durations
                        }
                else:
                    # 文件级执行
                    cmd = get_ut_cmd(ut_type, ut_file)
                    ut_info = str(cmd[-1])
                    if ut_type == "op_ut_files":
                        ut_info = "test_ops " + ut_info
                    else:
                        cmd = cmd if 'op-plugin' in str(Path(ut_file)) else cmd + ["--init_method={}".format(init_method)]
                    t_start = time.time()
                    ret = run_cmd_with_timeout(cmd)
                    elapsed = time.time() - t_start
                    duration = "{:.1f}s".format(elapsed)
                    if ret:
                        has_failed = ret
                        test_infos.append("exec ut {} failed. [{}]".format(ut_info, duration))
                    else:
                        test_infos.append("exec ut {} success. [{}]".format(ut_info, duration))
                        success_durations[test_key] = {
                            'total_time': round(elapsed, 1)
                        }
                    init_method = 2 if init_method == 1 else 1
        return has_failed, test_infos, success_durations

    ret_status, exec_infos, success_durations = run_tests(files, test_classes)

    print("***** Total result:")
    for exec_info in exec_infos:
        print(exec_info)

    json_file = str(BASE_DIR / 'temp_time_data.json')
    with open(json_file, 'w', encoding='utf-8') as f:
        json.dump(success_durations, f, indent=2, ensure_ascii=False)
    print(f"***** Duration data saved to: {json_file}")

    return ret_status


def apply_between_version(test_mgr, between_version):
    """按 --between_version 收敛清单；未指定时按 (None, None) 过滤，
    即剔除带版本装饰器的文件，与执行端口径保持一致。"""
    if between_version:
        ci_min, ci_max = parse_between_version(between_version)
    else:
        ci_min, ci_max = None, None
    test_mgr.filter_by_version(ci_min, ci_max)


def write_task_plan(plans):
    """写出 task_plan.json（{输出键: 任务数}），供流水线读取机器数量。"""
    with open(str(BASE_DIR / 'task_plan.json'), 'w', encoding='utf-8') as f:
        json.dump(plans, f, indent=2)


def dump_task_plan(label, key, plan, max_tasks):
    """打印估算结果并写出 task_plan.json，供流水线读取机器数量。"""
    print(f"***** {label} task plan: total={plan['task_count']} (max {max_tasks}), "
          f"total_time={plan['total_time']}s, files({len(plan['files'])}):")
    for ut_file in plan['files']:
        print(f"      {ut_file}")
    write_task_plan({key: plan['task_count']})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Control needed ut cases')
    parser.add_argument('--all', action="store_true", help='Run all testcases')
    parser.add_argument('--distributed', action="store_true", help='Run distributed testcases')
    parser.add_argument('--inductor', action="store_true", help='Run inductor testcases')
    parser.add_argument('--precise_scope', choices=['distributed'],
                        help='Restrict precise selected files to the given scope')
    parser.add_argument('--modify_files', default='modify_files.txt',
                        help='Modify file list used to select testcases')
    parser.add_argument('--unified', action="store_true",
                        help='Run core/select/inductor testcases as one unified pool')
    parser.add_argument('--force_inductor', action="store_true",
                        help='With --unified: merge inductor testcases regardless of modify paths')
    parser.add_argument('--rank', default=0, type=int, help='Index of current ut nodes')
    parser.add_argument('--world_size', default=0, type=int, help='Number of ut nodes')
    parser.add_argument('--npu_core', help='Run core testcases in npu')
    parser.add_argument('--estimate_tasks', action="store_true",
                        help='Estimate task counts and exit: inductor total with --inductor, '
                             'unified total with --unified, core/select task counts otherwise')
    parser.add_argument('--time_data',
                        help='Time data json used by --estimate_tasks, '
                             'default: <repo>/time_data.json')
    parser.add_argument('--network_ops', action="store_true", help='Run network_ops testcases in the op-plugin repo')
    parser.add_argument('--between_version', nargs='+', metavar='VERSION',
                        help='Filter testcases by version. '
                             'min=X means [X, +inf); max=Y means (-inf, Y]; '
                             'two bare values mean a closed range. '
                             'Examples: --between_version min=2.10; '
                             '--between_version max=2.9; '
                             '--between_version min=2.10 max=2.12; '
                             '--between_version 2.10 2.12')

    options = parser.parse_args()
    print(f"options: {options}")
    fetch_acl_headers()
    cur_modify_files = str(BASE_DIR / options.modify_files)
    test_mgr = TestMgr()
    test_mgr.precise_scope = options.precise_scope

    if options.all:
        test_mgr.load_all_ut(options.distributed, options.network_ops)
    elif options.distributed:
        test_mgr.load_distributed_ut()
    elif options.network_ops:
        test_mgr.load_op_plugin_ut()
    elif options.inductor:
        test_mgr.load_inductor_ut()
    elif options.unified:
        if os.path.exists(cur_modify_files):
            test_mgr.load_unified_ut(cur_modify_files,
                                     force_inductor=options.force_inductor)
        else:
            test_mgr.load_core_ut()
    elif os.path.exists(cur_modify_files):
        test_mgr.load(cur_modify_files, world_size=options.world_size)
        test_mgr.analyze()
    else:
        test_mgr.load_core_ut()
    test_mgr.exclude_test_files(not_run_files=NOT_RUN_DIRECTLY, mode="not_run_directly")
    common_files = str(BASE_DIR / 'common_files.txt')
    if os.path.exists(common_files):
        test_mgr.exclude_files_from_list(common_files)

    if options.estimate_tasks:
        time_data_file = str(BASE_DIR / (options.time_data or 'time_data.json'))
        if options.inductor:
            # 版本化 inductor 组（如 2.13）与 core/select 同机型，按真实清单估算需要几台。
            # 时间数据必须可用，否则会退化成默认 10s/文件而严重低估，直接失败让调用方走兜底值。
            if load_and_validate_time_data(time_data_file) is None:
                print(f"Error: time data {time_data_file} is required for inductor estimation")
                sys.exit(1)
            apply_between_version(test_mgr, options.between_version)
            dump_task_plan("Inductor", 'inductor', estimate_total_tasks(
                test_mgr.get_test_files(), time_data_file, max_tasks=4, label="inductor"), 4)
            sys.exit(0)
        if options.precise_scope == 'distributed':
            # 分布式专用任务：清单已按 scope 收敛为 test/distributed。版本化分组（如 2.13）
            # 在执行端也会先按 --between_version 收敛，估算必须同口径，否则空清单仍占机器。
            apply_between_version(test_mgr, options.between_version)
            dump_task_plan("Distributed", 'distributed', estimate_total_tasks(
                test_mgr.get_test_files(), time_data_file, max_tasks=4, label="distributed"), 4)
            sys.exit(0)
        if options.unified:
            # 统一分片：core/select/inductor 不再分类，按合并清单总耗时估算总数（上限 6）
            dump_task_plan("Unified", 'total', estimate_total_tasks(
                test_mgr.get_test_files(), time_data_file), 6)
            sys.exit(0)
        # 动态任务机制：按历史耗时估算 core/select 各自总时长，向上取整得到任务数 m/n，
        # 传给 CI 用于动态创建 core/select 任务（core=m, select=n），避免固定拆分导致的空跑。
        task_plan = estimate_core_select_tasks(
            test_mgr.get_test_files(),
            time_data_file,
        )
        core_task_count = task_plan['core']['task_count']
        select_task_count = task_plan['select']['task_count']
        print(f"***** Dynamic task plan: core={core_task_count}, select={select_task_count}")
        # 打印 core/select 各自命中的用例清单与预估总耗时，便于核对动态估算是否合格
        for group_name in ('core', 'select'):
            group_info = task_plan[group_name]
            print(f"***** {group_name}: task_count={group_info['task_count']}, "
                  f"total_time={group_info['total_time']}s, "
                  f"files({len(group_info['files'])}):")
            for ut_file in group_info['files']:
                print(f"      {ut_file}")
        write_task_plan({'core': core_task_count, 'select': select_task_count})
        sys.exit(0)

    if options.rank > 0 and options.world_size > 0:
        time_data_file = str(BASE_DIR / 'time_data.json')
        timedata = load_and_validate_time_data(time_data_file)
        if timedata is not None:
            print("time_data.json loaded successfully, splitting by time data")
            split_result = split_by_time(
                test_mgr.test_files, timedata, options.rank, options.world_size
            )
            test_mgr.test_files = {
                'ut_files': split_result['ut_files'],
                'op_ut_files': split_result['op_ut_files']
            }
            test_mgr.test_classes = {
                'ut_files': split_result['ut_classes'],
                'op_ut_files': split_result['op_ut_classes']
            }
        else:
            print("time_data.json not valid or not exist, falling back to round-robin split")
            test_mgr.split_test_files(options.rank, options.world_size)
    cur_test_files = test_mgr.get_test_files()

    if options.npu_core in ("yes", "no"):
        npu_dir = str(TEST_DIR / "npu")
        for ut_type in list(cur_test_files.keys()):
            if options.npu_core == "yes":
                cur_test_files[ut_type] = [f for f in cur_test_files[ut_type]
                                           if str(Path(f)).startswith(npu_dir)]
            else:
                cur_test_files[ut_type] = [f for f in cur_test_files[ut_type]
                                           if not str(Path(f)).startswith(npu_dir)]

    if options.between_version:
        ci_min, ci_max = parse_between_version(options.between_version)
        min_desc = ".".join(map(str, ci_min)) if ci_min else "-inf"
        max_desc = ".".join(map(str, ci_max)) if ci_max else "+inf"
        print(f"Filtering testcases by version range: [{min_desc}, {max_desc}]")
        test_mgr.filter_by_version(ci_min, ci_max)
        cur_test_files = test_mgr.get_test_files()

        # Synchronise the runtime decorator so per-test-case skip works.
        set_ci_version_range(ci_min, ci_max)
        if ci_min is not None:
            os.environ["CI_VERSION_MIN"] = ".".join(map(str, ci_min))
        if ci_max is not None:
            os.environ["CI_VERSION_MAX"] = ".".join(map(str, ci_max))
    else:
        # No --between_version: drop files with @runIfVersion decorators,
        # keep only universal test cases (those without version decorators).
        print("No --between_version specified: filtering out version-decorated test cases")
        test_mgr.filter_by_version(None, None)
        cur_test_files = test_mgr.get_test_files()

    test_mgr.print_modify_files()
    test_mgr.print_ut_files()
    test_mgr.print_op_ut_files()

    ret_ut = exec_ut(cur_test_files, test_mgr.test_classes)
    sys.exit(ret_ut)
