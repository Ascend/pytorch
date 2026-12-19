import os
import re
from pathlib import Path
from .strategy import (
    TestFileStrategy,
    CopyOptStrategy,
    OpStrategy,
    DirectoryMappingStrategy,
    FxrtStrategy,
    CoreTestStrategy
)
from .constants import (
    BASE_DIR, TEST_DIR, NETWORK_OPS_DIR, SLOW_TEST_BLOCKLIST, INCLUDE_FILES
)
from .version_filter import filter_test_files


def get_test_torch_version_path():
    import torch_npu
    torch_npu_version = torch_npu.__version__
    version_list = torch_npu_version.split('.')
    if len(version_list) > 2:
        return f'test_v{version_list[0]}r{version_list[1]}_ops'
    else:
        raise RuntimeError("Invalid torch_npu version.")


class TestMgr:
    # master 上 inductor 仅保留这两个子目录下的用例，test/_inductor 顶层与 compile_package 用例不执行
    _MASTER_INDUCTOR_SUBDIRS = ('dvm', 'triton_experimental')

    def __init__(self):
        self.modify_files = []
        self.test_files = {
            'ut_files': [],
            'op_ut_files': []
        }
        # test_classes 用于存储类级拆分信息
        # 格式: {'ut_files': {file_path: [class_name, ...]}, 'op_ut_files': {}}
        self.test_classes = {
            'ut_files': {},
            'op_ut_files': {}
        }
        self.precise_files = []
        # 精准清单是否可用（已加载且至少有一个有效文件），供统一分片判断 inductor 兜底口径
        self.precise_ready = False
        self.world_size = 0
        # 精准清单作用域：'distributed' 时只采纳 test/distributed 下的精准文件，
        # 供分布式专用任务使用，避免把普通用例拉到多卡机器上重复执行
        self.precise_scope = None

    def load(self, modify_files, world_size):
        self.world_size = world_size
        with open(modify_files) as f:
            for line in f:
                line = line.strip()
                self.modify_files.append(line)

    def load_precise_files(self):
        precise_dir = BASE_DIR / 'precise'
        status_file = precise_dir / 'status'
        list_file = precise_dir / 'test_files.txt'
        if not status_file.is_file() or not list_file.is_file():
            return False
        try:
            status = status_file.read_text(encoding='utf-8').strip()
        except OSError:
            return False
        if status != 'success':
            return False
        files = []
        try:
            for line in list_file.read_text(encoding='utf-8').splitlines():
                line = line.strip()
                if line:
                    files.append(line)
        except OSError:
            return False
        self.precise_files = files
        return True

    @staticmethod
    def _normalize_precise_file(path):
        p = path.strip()
        if '::' in p:
            p = p.split('::', 1)[0]
        if not p:
            return None
        p = Path(p)
        if p.is_absolute():
            return str(p)
        if p.parts and p.parts[0] == 'test':
            return str(BASE_DIR / p)
        return str(TEST_DIR / p)

    def _valid_precise_files(self):
        valid_files = []
        roots = (TEST_DIR, NETWORK_OPS_DIR)
        for precise_file in self.precise_files:
            normalized = self._normalize_precise_file(precise_file)
            if not normalized:
                continue
            path = Path(normalized)
            if not path.is_file():
                continue
            if not any(root in path.parents for root in roots):
                continue
            valid_files.append(normalized)
        return valid_files

    def analyze(self):
        precise_ready = self.load_precise_files()
        if precise_ready:
            raw_count = len(self.precise_files)
            self.precise_files = self._valid_precise_files()
            if raw_count and not self.precise_files:
                print(f'Warning: none of the {raw_count} precise selected file(s) is usable, '
                      f'fall back to DirectoryMappingStrategy')
                precise_ready = False
            else:
                print(f'precise selection loaded: {len(self.precise_files)} file(s)')
        for modify_file in self.modify_files:
            self.test_files['ut_files'] += TestFileStrategy().identify(modify_file)
            self.test_files['ut_files'] += CopyOptStrategy().identify(modify_file)
            self.test_files['ut_files'] += OpStrategy().identify(modify_file)
            if not precise_ready or not modify_file.endswith('.py'):
                self.test_files['ut_files'] += DirectoryMappingStrategy().identify(modify_file)
            self.test_files['ut_files'] += FxrtStrategy().identify(modify_file)
            self.test_files['op_ut_files'] += OpStrategy().identify(modify_file)
            self.test_files['ut_files'] += CoreTestStrategy().identify(modify_file)
        if precise_ready:
            self.test_files['ut_files'] += self.precise_files
        self.precise_ready = precise_ready
        unique_files = sorted(set(self.test_files['ut_files']))

        exist_ut_file = [
            changed_file
            for changed_file in unique_files
            if Path(changed_file).exists()
        ]
        self.test_files['ut_files'] = exist_ut_file
        self.exclude_test_files(slow_files=SLOW_TEST_BLOCKLIST)
        if self.precise_scope == 'distributed':
            # 分布式任务只承载 test/distributed：modify_files 的目录映射可能带出普通用例，
            self.test_files['ut_files'] = [
                f for f in self.test_files['ut_files'] if '/test/distributed/' in f
            ]

    def load_core_ut(self):
        self.test_files['ut_files'] += [str(i) for i in (BASE_DIR / 'test/npu').rglob('test_*.py')]

    def load_distributed_ut(self):
        self.test_files['ut_files'] += [str(i) for i in (BASE_DIR / 'test/distributed').rglob('test_*.py')]

    def _filter_master_inductor_files(self, files):
        inductor_dir = (TEST_DIR / '_inductor').resolve()
        filtered = []
        for f in files:
            try:
                rel = Path(f).resolve().relative_to(inductor_dir)
            except ValueError:
                filtered.append(f)
                continue
            if len(rel.parts) >= 2 and rel.parts[0] in self._MASTER_INDUCTOR_SUBDIRS:
                filtered.append(f)
        return filtered

    def load_inductor_ut(self):
        # 2.13 inductor 专用任务按精准清单从完整 test/_inductor 中选，不套用 unified 的
        # master 三子目录过滤；顶层用例会由执行端 --between_version min=2.13 选出，
        # 并在 unified 中按三子目录规则被排除，避免两边重复执行。
        full_files = [str(i) for i in (BASE_DIR / 'test/_inductor').rglob('test_*.py')]
        if self.load_precise_files():
            raw_count = len(self.precise_files)
            self.precise_files = self._valid_precise_files()
            if raw_count and not self.precise_files:
                print(f'Warning: none of the {raw_count} precise selected file(s) is usable, '
                      f'fall back to the full inductor suite')
            else:
                full_set = {os.path.realpath(f) for f in full_files}
                inductor_files = [f for f in self.precise_files
                                  if os.path.realpath(f) in full_set]
                print(f'inductor precise selection loaded: {len(inductor_files)} file(s)')
                self.test_files['ut_files'] += sorted(set(inductor_files))
                return
        self.test_files['ut_files'] += full_files

    def load_unified_ut(self, modify_files, force_inductor=False):
        """统一分片：把 core/select 与 inductor 用例合并成同一份清单。
        Args:
            modify_files: 改动文件清单路径
            force_inductor: 为 True 时无视改动路径，强制并入 inductor 用例
        """
        self.load(modify_files, 0)
        self.analyze()

        # 手动触发优先于精准：force_inductor 时跳过精准筛选，按版本并入 inductor 全量
        # inductor_hit = force_inductor or (
        #     not self.precise_ready
        #     and any(re.search(r'^torch_npu/(_inductor/|.*/interface/)', line) for line in self.modify_files)
        # )
        # if inductor_hit:
        #     print("unified schedule: full inductor suite merged (manual trigger or path hit)")
        #     self.test_files['ut_files'] += [
        #         str(i) for i in (BASE_DIR / 'test/_inductor').rglob('test_*.py')
        #     ]

        # 统一分片不承载 test/distributed：这些用例依赖多卡拓扑，由 UT_distributed_* 专用任务执行
        ut_files = [
            f for f in sorted(set(self.test_files['ut_files']))
            if '/test/distributed/' not in f
        ]
        self.test_files['ut_files'] = self._filter_master_inductor_files(ut_files)

    def load_op_plugin_ut(self):
        if not os.path.exists(BASE_DIR / 'third_party/op-plugin/test'):
            raise Exception("The path of op-plugin did not exist, check whether it had been pulled.")
        version_path = get_test_torch_version_path()
        file_hash = {}
        for file_path in (BASE_DIR / 'third_party/op-plugin/test').rglob('test_*.py'):
            if str(file_path.parts[-2]) in [version_path, "test_custom_ops", "test_base_ops"]:
                file_name = str(file_path.name)
                if file_name in file_hash:
                    if str(file_path.parts[-2]) == version_path:
                        self.test_files['ut_files'].remove(file_hash[file_name])
                        file_hash[file_name] = str(file_path)
                        self.test_files['ut_files'].append(str(file_path))
                else:
                    file_hash[file_name] = str(file_path)
                    self.test_files['ut_files'].append(str(file_path))

    def load_all_ut(self, include_distributed_case=False, include_op_plugin_case=False):
        all_files = [str(i) for i in (BASE_DIR / 'test').rglob('test_*.py') if 'distributed' not in str(i)]
        self.test_files['ut_files'] = all_files
        if include_distributed_case:
            self.load_distributed_ut()
        if include_op_plugin_case:
            self.load_op_plugin_ut()

    def split_test_files(self, rank, world_size):
        if rank > world_size:
            raise Exception(f'rank {rank} is greater than world_size {world_size}')

        def ordered_split(files, start, step):
            return sorted(files)[start::step] if files else []

        # node rank starts from 1
        self.test_files['ut_files'] = ordered_split(self.test_files['ut_files'], rank - 1, world_size)
        self.test_files['op_ut_files'] = ordered_split(self.test_files['op_ut_files'], rank - 1, world_size)

    def exclude_files_from_list(self, exclude_list_file):
        with open(exclude_list_file) as f:
            exclude_names = {line.strip() for line in f if line.strip()}
        self.test_files['ut_files'] = [
            f for f in self.test_files['ut_files']
            if Path(f).name not in exclude_names
        ]

    def exclude_test_files(self, slow_files=None, not_run_files=None, mode="slow_test"):
        """
        Args:
            slow_files: slow test files.
            not_run_files: not_run_directly test files.
            mode: "slow_test" or "not_run_directly". Default: "slow_test".

        Returns:
        """
        def remove_test_files(key):
            block_list = not_run_files.keys() if mode == "not_run_directly" else slow_files
            for test_name in block_list:
                test_files_copy = self.test_files.get(key, [])[:]
                for test_file in test_files_copy:
                    is_remove = False
                    if mode == "slow_test" and test_name + ".py" in test_file:
                        print(f'Excluding slow test: {test_name}')
                        is_remove = True
                    if mode == "not_run_directly":
                        # remove not run directly files
                        is_folder_in = not test_name.endswith(".py") and "/test/" + test_name + "/" in test_file
                        is_file_in = test_name.endswith(".py") and test_name in test_file
                        if is_folder_in or is_file_in:
                            if test_name in ["jit"] and re.search("|".join(INCLUDE_FILES), test_file):
                                continue
                            is_remove = True
                            # add instead file
                            instead_files.add(str(TEST_DIR.joinpath(not_run_files[test_name])))
                    if is_remove:
                        test_files = self.test_files.get(key, [])
                        if test_file in test_files:
                            test_files.remove(test_file)

        for test_files_key in self.test_files.keys():
            instead_files = set()
            remove_test_files(test_files_key)
            for instead_file in instead_files:
                if instead_file not in self.test_files[test_files_key]:
                    self.test_files[test_files_key].append(instead_file)

    def filter_by_version(self, min_ver, max_ver):
        """Filter test files by CI target version range [min_ver, max_ver].

        Args:
            min_ver: CI lower bound tuple, e.g. (2, 10). None for no lower bound.
            max_ver: CI upper bound tuple, e.g. (2, 12). None for no upper bound.
        """
        self.test_files = filter_test_files(self.test_files, min_ver, max_ver)

    def get_test_files(self):
        return self.test_files

    def print_modify_files(self):
        print("modify files:")
        for modify_file in self.modify_files:
            print(modify_file)

    def print_ut_files(self):
        print("ut files:")
        for ut_file in self.test_files.get('ut_files', []):
            print(ut_file)

    def print_op_ut_files(self):
        print("op ut files:")
        for op_ut_file in self.test_files.get('op_ut_files', []):
            print(op_ut_file)
