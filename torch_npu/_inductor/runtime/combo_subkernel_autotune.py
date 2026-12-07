"""Measure isolated NPU subkernels, then benchmark promising whole-combo tiles."""
import copy
import json
import math
import time
from collections import defaultdict
from concurrent.futures import Future
from functools import lru_cache, partial

import torch
from triton import cdiv

from torch._inductor.codecache import CodeCacheFuture, PyCodeCache
from torch._inductor.runtime.hints import HeuristicType
from torch._inductor.runtime.triton_heuristics import Config, config_from_dict, config_to_dict
from .. import config
from ..codegen.triton_utils import NPUKernelType
from .tile_generator import TileGenerator, ub_overflow_retry_configs
from .triton_heuristics import (
    NPUCachingAutotuner, _ub_overflow_failures, build_candidate_plan, resolve_grouped_runtime_block,
)


def _config_key(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'))


def _block_keys(meta):
    names = meta['axis_names']
    return {
        *(names[a].upper() + 'BLOCK' for a in meta['split_axis']),
        *(names[a].upper() + 'BLOCK_SUB' for a in meta['tiling_axis']
          if a not in meta['no_loop_axis'] and not (
              names[a].startswith('r') and meta['persistent_reduction'])),
    }


def _options(cfg, block_keys):
    return ({k: v for k, v in cfg.kwargs.items() if k not in block_keys and 'BLOCK' not in k},
            cfg.num_warps, cfg.num_stages)


def _mode_items(candidates, block_keys, option_key):
    return [item for item in candidates if _config_key(
        _options(config_from_dict(item['config']), block_keys)) == option_key]


def _programs(meta, kwargs):
    return math.prod(
        (meta['size_hints'][meta['axis_names'][a]] + kwargs[meta['axis_names'][a].upper() + 'BLOCK'] - 1)
        // kwargs[meta['axis_names'][a].upper() + 'BLOCK'] for a in meta['split_axis'])


_COMBINATION_WIDTHS = (12, 4, 4)
_MAX_LOCAL_SUM_DEGRADATION = 0.50
_NUMEL_COMBINATIONS = True


def _allocate_budgets(total, weights, minimum):
    """Meet each minimum, then apportion the remainder by integer largest remainder."""
    remaining = total - sum(minimum)
    if remaining < 0:
        return None
    denominator = sum(weights)
    numerators = [remaining * weight for weight in weights]
    budgets = [low + value // denominator for low, value in zip(minimum, numerators)]
    order = sorted(range(len(weights)), key=lambda i: (-(numerators[i] % denominator), i))
    for i in order[:total - sum(budgets)]:
        budgets[i] += 1
    return budgets


def _budget_launch(item, split_extents, budget):
    """Keep the measured SUBs; minimize (SUB tiles per program, actual programs)."""
    cfg = config_from_dict(item['local_config'])
    # Only runtime split blocks with a tunable SUB can be repartitioned.
    axes = [(name, extent, cfg.kwargs[name + '_SUB']) for name, extent in split_extents.items()
            if name + '_SUB' in cfg.kwargs and extent > 0]
    if not axes:
        return item
    grid = math.prod(cdiv(extent, cfg.kwargs[name]) for name, extent, _ in axes)
    fixed_grid = item['programs'] // grid
    if not fixed_grid:
        return item

    @lru_cache(maxsize=None)
    def best(axis, remaining):
        _, extent, sub = axes[axis]
        # For one axis the grouped-shape rule already minimizes both objectives.
        last = axis + 1 == len(axes)
        targets = (remaining,) if last else range(1, min(remaining, cdiv(extent, sub)) + 1)
        optimum = None
        for target in targets:
            block = resolve_grouped_runtime_block(extent, target, sub)
            programs = cdiv(extent, block)
            loops = cdiv(block, sub)
            other_loops, other_programs, blocks = (1, 1, ()) if last else best(axis + 1, remaining // programs)
            candidate = (loops * other_loops, programs * other_programs, (block, *blocks))
            if optimum is None or candidate < optimum:
                optimum = candidate
        return optimum

    loops, programs, blocks = best(0, budget // fixed_grid)
    old_loops = math.prod(cdiv(cfg.kwargs[name], sub) for name, _, sub in axes)
    if (loops, programs) >= (old_loops, grid):
        return item
    cfg.kwargs.update((name, block) for (name, _, _), block in zip(axes, blocks))
    return dict(item, local_config=config_to_dict(cfg), programs=programs * fixed_grid, seed_programs=item['programs'])


def make_subkernel_configs(inductor_meta, triton_meta):
    groups = []
    numels = [math.prod(meta['size_hints'][name] for name in meta['axis_names'])
              for meta in inductor_meta['combo_subkernel_meta']]
    ptrs = sum('ptr' in name for name in (triton_meta or {}).get('signature', {}))
    for index, meta in enumerate(inductor_meta['combo_subkernel_meta']):
        names = meta['axis_names']
        kind = NPUKernelType(meta['npu_kernel_type'])
        modes = (NPUKernelType.SIMT_ONLY, NPUKernelType.SIMT_TEMPLATE) if kind == NPUKernelType.SIMD_SIMT_MIX else (kind,)
        candidates, keys = {}, _block_keys(meta)
        # Use the standalone TileGenerator without changing its program budget,
        # axis rebuilding, split traversal or candidate domain. Keep its shared
        # generator/mode-switch order for SIMD_SIMT_MIX as well.
        generator = TileGenerator(
            [meta['size_hints'][name] for name in names], names,
            list(meta['tiling_axis']), list(meta['no_loop_axis']), list(meta['split_axis']),
            list(meta['low_dims']), meta['persistent_reduction'], meta['split_axis_dtype'],
            npu_kernel_type=kind, input_ptr_num=ptrs, dual_reduction=meta['dual_reduction'])
        generated = []
        for mode in modes:
            generator.set_kernel_type(mode)
            generated.extend(generator.descend_split_tiling())
        extra_seeds = []
        if kind == NPUKernelType.SIMD_SIMT_MIX and not any(
                cfg.kwargs.get('compile_mode') == NPUKernelType.SIMT_ONLY.compile_mode()
                for cfg in generated):
            # MIX initializes the stopping threshold from SIMD UB capacity.
            # With wide fixed axes it can stop before any SIMT tile fits 8 KiB.
            # Keep the native domain, and seed that missing mode with its own
            # native memory threshold; its program budget remains one wave.
            simt_generator = TileGenerator(
                [meta['size_hints'][name] for name in names], names,
                list(meta['tiling_axis']), list(meta['no_loop_axis']), list(meta['split_axis']),
                list(meta['low_dims']), meta['persistent_reduction'], meta['split_axis_dtype'],
                npu_kernel_type=NPUKernelType.SIMT_ONLY, input_ptr_num=ptrs,
                dual_reduction=meta['dual_reduction'])
            extra_seeds = simt_generator.descend_split_tiling()
        for cfg, origins in [*((cfg, ['tilegen']) for cfg in generated),
                             *((cfg, ['simt_mode_seed']) for cfg in extra_seeds)]:
            kwargs = {k: v for k, v in cfg.kwargs.items() if k in keys or 'BLOCK' not in k}
            cfg = Config(kwargs, num_warps=cfg.num_warps, num_stages=cfg.num_stages)
            programs = _programs(meta, kwargs)
            key = _config_key(config_to_dict(cfg))
            item = candidates.setdefault(key, dict(config=config_to_dict(cfg), origins=[], programs=programs))
            item['origins'] = sorted(set(item['origins']).union(origins))
        if not candidates:
            raise RuntimeError(f'No legal tiles for combo subkernel {index}')
        split_extents = {names[a].upper() + 'BLOCK': meta['size_hints'][names[a]]
                         for a in meta['split_axis']
                         if f'{names[a].upper()}BLOCK_{index}' in inductor_meta.get('runtime_block_arg_names', ())}
        groups.append(dict(index=index, block_keys=sorted(keys), candidates=list(candidates.values()),
                           numel=numels[index], runtime_split_extents=split_extents,
                           native_max_programs=generator.max_programs))

    option_sets = []
    for group in groups:
        options = {}
        for item in group['candidates']:
            opt = _options(config_from_dict(item['config']), group['block_keys'])
            options.setdefault(_config_key(opt), opt)
        option_sets.append(options)
    common = [key for key in option_sets[0] if all(key in opts for opts in option_sets)]
    if not common:
        raise RuntimeError('No common NPU compile options for combo subkernels')
    seeds = []
    for key in common:
        shared, warps, stages = option_sets[0][key]
        initial = dict(shared)
        for group in groups:
            local = next(config_from_dict(item['config']) for item in group['candidates']
                         if _config_key(_options(config_from_dict(item['config']), group['block_keys'])) == key)
            initial.update({f'{field}_{group["index"]}': local.kwargs[field] for field in group['block_keys']})
        seeds.append(Config(initial, num_warps=warps, num_stages=stages))
    inductor_meta.update(
        npu_combo_strategy=(
            f'local_kernel_budget_launch:{_COMBINATION_WIDTHS}:'
            f'{_MAX_LOCAL_SUM_DEGRADATION}:{_NUMEL_COMBINATIONS}:'
            f'{config.combo_kernel_max_waves}'),
        npu_combo_beam_width=_COMBINATION_WIDTHS,
        npu_combo_groups=groups,
        npu_combo_mode_seeds=[config_to_dict(seed) for seed in seeds],
        npu_combo_shared_options=[option_sets[0][key] for key in common],
        npu_combo_vector_cores=config.num_vector_core)
    # Keep a whole-combo default for cache lookup and single-config execution.
    return [seeds[0]]


def _combination_metrics(items, cores):
    programs = sum(item['programs'] for item in items)
    # Latency / occupied waves estimates block cost, not measured block time.
    # Actual whole-combo timing always decides the final winner.
    costs = [item['time_ms'] / math.ceil(item.get('seed_programs', item['programs']) / cores) for item in items]
    work = sum(item['programs'] * cost for item, cost in zip(items, costs)) / cores
    return dict(programs=programs, wave_slack=(-programs) % cores,
                independent_sum_ms=sum(item['time_ms'] for item in items),
                estimated_block_spread=max(costs) / min(costs) - 1,
                estimated_makespan_ms=max(work, max(costs)))


def _global_combinations(pools, cores, groups, origins):
    """Bounded joint search retaining fast, wave-aligned and balanced choices."""
    beam = [()]
    best = [min(item['time_ms'] for item in pool) for pool in pools]
    limit = (1 + _MAX_LOCAL_SUM_DEGRADATION) * sum(best)
    for index, pool in enumerate(pools):
        ranked = sorted(pool, key=lambda item: item['time_ms'])
        choices = ranked[:3]
        counts = {x['programs'] for x in choices}
        for item in ranked:
            if item['programs'] not in counts:
                choices.append(item)
                counts.add(item['programs'])
            if len(choices) >= 12:
                break
        trials = [(*prefix, item) for prefix in beam for item in choices]
        metrics = {id(items): _combination_metrics(items, cores) for items in trials}
        scores = (
            lambda m: (m['independent_sum_ms'], m['estimated_makespan_ms']),
            lambda m: (m['wave_slack'], m['estimated_makespan_ms'], m['independent_sum_ms']),
            lambda m: (m['estimated_block_spread'], m['estimated_makespan_ms']),
        )
        selected = {}
        origins.clear()
        for source, (score, width) in enumerate(zip(scores, _COMBINATION_WIDTHS), 1):
            eligible = trials if source == 1 else [
                items for items in trials
                if metrics[id(items)]['independent_sum_ms'] + sum(best[index + 1:]) <= limit
            ]
            for items in sorted(eligible, key=lambda items: score(metrics[id(items)]))[:width]:
                key = tuple(_config_key(item['local_config']) for item in items)
                selected.setdefault(key, items)
                origins.setdefault(key, set()).add(str(source))
        beam = list(selected.values())
    selected = {tuple(_config_key(item['local_config']) for item in items): items for items in beam}
    # Standalone-fast tiles may all be too small, making their combined grid
    # cross a wave boundary. Also retain measured choices under shared program
    # budgets, without benchmarking any whole-kernel initialization seed.
    budgets = {max(1, int(rounding(waves * cores / len(pools))))
               for waves in range(1, config.combo_kernel_max_waves + 1)
               for rounding in (math.floor, math.ceil)}
    budget = 1
    while budget <= config.combo_kernel_max_waves * cores:
        budgets.add(budget)
        budget *= 2
    allocations = [(tuple([budget] * len(pools)), '4_equal') for budget in sorted(budgets)]
    if _NUMEL_COMBINATIONS:
        numels = [group['numel'] for group in groups]
        minimum = [min(item['programs'] for item in pool) for pool in pools]
        for wave in range(1, config.combo_kernel_max_waves + 1):
            allocated = _allocate_budgets(wave * cores, numels, minimum)
            if allocated is not None:
                allocations.append((tuple(allocated), '4_numel'))
    for allocated, source in allocations:
        eligible = [sorted((item for item in pool if item['programs'] <= budget),
                           key=lambda item: item['time_ms']) for pool, budget in zip(pools, allocated)]
        if not all(eligible):
            continue
        for rank in range(2):
            items = tuple(pool[min(rank, len(pool) - 1)] for pool in eligible)
            key = tuple(_config_key(item['local_config']) for item in items)
            selected.setdefault(key, items)
            origins.setdefault(key, set()).add(source)
            adjusted = tuple(_budget_launch(item, group['runtime_split_extents'], budget)
                             for item, group, budget in zip(items, groups, allocated))
            if all(new is old for new, old in zip(adjusted, items)):
                continue
            if sum(item['programs'] for item in adjusted) > cores * config.combo_kernel_max_waves:
                continue
            key = tuple(_config_key(item['local_config']) for item in adjusted)
            selected.setdefault(key, adjusted)
            origins.setdefault(key, set()).add(source + '_launch')
    return list(selected.values())


class _ComboBenchmark(NPUCachingAutotuner):
    def _bench_with_launch_args(self, launcher, launch_args, reset_args, **kwargs):
        from .triton_heuristics import npu_profiler_session_active
        with_profiler = kwargs.get("with_profiler")
        if with_profiler is None:
            with_profiler = self.inductor_meta.get("profile_bandwidth_with_do_bench_using_profiling", False)
        uses_profiler = with_profiler and not npu_profiler_session_active()
        duration = super()._bench_with_launch_args(launcher, launch_args, reset_args, **kwargs)
        return duration / 1000 if uses_profiler else duration

    def _benchmark_kernel_funcs_batch(self, kernel_funcs, benchmark_label):
        timings_us = super()._benchmark_kernel_funcs_batch(kernel_funcs, benchmark_label)
        if timings_us is None:
            return None
        return tuple(time_us / 1000 for time_us in timings_us)


class LocalAutotuner(_ComboBenchmark):
    """One generated member module owns its launchers and per-workload candidate timings."""

    def __init__(self, fn, triton_meta, inductor_meta, mutated, filename):
        super().__init__(fn, triton_meta, [Config({})], None, mutated, True,
                         HeuristicType.TEMPLATE, inductor_meta=inductor_meta, filename=filename)
        self.variants = {}
        self.variant_launchers = {}
        self.errors = {}
        self.timings = {}

    def _compile_missing(self, plan):
        pending = {}
        for variant in plan['variants'].values():
            key = _config_key(variant['config'])
            if key not in self.variants and key not in self.errors:
                pending[key] = config_from_dict(variant['config'])
        if pending:
            compile_batch = (self._precompile_configs_parallel_once if config.precompile_thread_num > 1
                             else self._precompile_configs_once)
            results, errors, _ = compile_batch(list(pending.values()))
            for key, result, error in zip(pending, results, errors):
                if result is None:
                    self.errors[key] = str(error)
                else:
                    self.variants[key] = result

    def _prepare_plan(self, items, meta):
        configs = [config_from_dict(item['config']) for item in items]
        plan = build_candidate_plan(configs, self.runtime_block_arg_names)
        self._compile_missing(plan)
        keys = {vid: _config_key(v['config']) for vid, v in plan['variants'].items()}
        if not any(key in self.variants for key in keys.values()):
            variants = [config_from_dict(plan['variants'][vid]['config']) for vid in keys]
            reports = _ub_overflow_failures(variants, [self.errors[k] for k in keys.values()])
            if reports:
                extra = ub_overflow_retry_configs(
                    configs, reports, meta, {self.fn.arg_names[i] for i in self.fn.constexprs},
                    self.runtime_block_arg_names, persistent_reduction=meta['persistent_reduction'],
                )
                items = [*items, *(dict(config=config_to_dict(cfg), origins=['ub_retry'],
                                        programs=_programs(meta, cfg.kwargs)) for cfg in extra)]
                plan = build_candidate_plan(configs + extra, self.runtime_block_arg_names)
                self._compile_missing(plan)
                keys = {vid: _config_key(v['config']) for vid, v in plan['variants'].items()}

        return items, plan, keys

    def precompile_trials(self, trials, modes):
        with self.lock:
            for candidates, block_keys, meta in trials:
                for mode in modes:
                    self._prepare_plan(_mode_items(candidates, block_keys, mode), meta)

    def measure(self, items, args, kwargs, meta, stage):
        with self.lock:
            items, plan, keys = self._prepare_plan(items, meta)
            for key in keys.values():
                if key in self.variant_launchers or key in self.errors:
                    continue
                try:
                    self.variant_launchers[key] = self.variants[key].make_launcher()
                except Exception as error:
                    self.errors[key] = f'{type(error).__name__}: {error}'

            workload = []
            storages = {}
            for arg in args:
                if isinstance(arg, torch.Tensor):
                    storage = arg.untyped_storage().data_ptr()
                    alias = storages.setdefault(storage, len(storages))
                    workload.append((arg.device, arg.dtype, tuple(arg.size()), tuple(arg.stride()),
                                     arg.data_ptr() % 512, alias, arg.storage_offset()))
                else:
                    workload.append(arg)
            cache = self.timings.setdefault(tuple(workload), ({}, {}))
            entries = [dict(candidate=c, launcher=self.variant_launchers[keys[c['variant_id']]])
                       for c in plan['candidate_entries'] if keys[c['variant_id']] in self.variant_launchers]
            timings = self._benchmark_candidate_plan(plan, entries, args, kwargs, stage, timing_cache=cache)
        records = []
        for item, candidate in zip(items, plan['candidate_entries']):
            record = dict(stage=stage, config=item['config'], local_config=item['config'],
                          origins=item['origins'], programs=item['programs'], runtime_blocks=candidate['runtime_blocks'],
                          time_ms=timings[candidate['candidate_id']])
            key = keys[candidate['variant_id']]
            if key in self.errors:
                record['compile_error'] = self.errors[key]
            records.append(record)
        return records


class _ComboCompileFuture(CodeCacheFuture):
    def __init__(self, outer, jobs):
        self.outer = outer
        self.jobs = jobs

    def result(self, timeout=None):
        deadline = None if timeout is None else time.monotonic() + timeout

        def remaining():
            return None if deadline is None else max(0.0, deadline - time.monotonic())

        for job in self.jobs:
            job.result(timeout=remaining())
        if isinstance(self.outer, CodeCacheFuture):
            return self.outer.result() if deadline is None else self.outer.result(timeout=remaining())
        return self.outer


def async_compile_combo(async_compile, kernel_name, source, device_str):
    outer = async_compile.triton(kernel_name, source, device_str=device_str)
    # Keep the outer kernel on the standard Inductor path. A process-pool
    # future owns a worker's tuner; local variants must be shared in the parent.
    tuner = getattr(PyCodeCache.load(source), kernel_name) if isinstance(outer, CodeCacheFuture) else outer
    if (not isinstance(tuner, NPUComboSubkernelAutotuner)
            or not tuner._use_local_trials() or tuner.best_launcher is not None):
        return outer

    jobs = [job for job in tuner.submit_member_compiles(async_compile) if isinstance(job, Future)]
    return _ComboCompileFuture(outer, jobs) if jobs else outer



class NPUComboSubkernelAutotuner(_ComboBenchmark):
    """Rank standalone member tiles, then compile and benchmark whole-combo finalists."""

    def _use_local_trials(self):
        return not (self.triton_interpret or self.inductor_meta.get('npu_combo_cache_hit')
                    or self._should_skip_autotune_for_determinism())

    def _modes(self):
        for seed, option in zip(self.inductor_meta['npu_combo_mode_seeds'],
                                self.inductor_meta['npu_combo_shared_options']):
            yield config_from_dict(seed), _config_key(option)

    def _local_modules(self):
        return [PyCodeCache.load(source).tuner for source in self.inductor_meta['combo_local_sources']]

    def submit_member_compiles(self, async_compile):
        modules = self._local_modules()
        modes = [key for _, key in self._modes()]
        trials = defaultdict(list)
        for group in self.inductor_meta['npu_combo_groups']:
            idx = group['index']
            source_id, _ = self.inductor_meta['combo_local_bindings'][idx]
            trial = (group['candidates'], group['block_keys'], self.inductor_meta['combo_subkernel_meta'][idx])
            if trial not in trials[source_id]:
                trials[source_id].append(trial)
        return [async_compile.submit(partial(modules[i].precompile_trials, work, modes))
                for i, work in trials.items()]

    def precompile(self, warm_cache_only=False, reload_kernel=None, static_triton_bundle_key=None):
        if self._use_local_trials() and self.best_launcher is None:
            # The whole-kernel candidates depend on device measurements. Local
            # modules own their variant cache, shared by all combo partitions.
            if reload_kernel is not None:
                self._reload_kernel = reload_kernel
            return
        return super().precompile(warm_cache_only, reload_kernel, static_triton_bundle_key)

    def autotuner(self, *args, stream, benchmark_run=False, **kwargs):
        if self.best_launcher is not None:
            return
        if not self._use_local_trials():
            return super().autotuner(*args, stream=stream, benchmark_run=benchmark_run, **kwargs)
        with self.lock:
            if self.best_launcher is None:
                self._tune_subkernels(*args, **kwargs)

    def _tune_subkernels(self, *args, **kwargs):
        self._ensure_kernel_loaded()
        start = time.time_ns()
        groups = self.inductor_meta['npu_combo_groups']
        variants = {_config_key(config_to_dict(x.config)): x for x in self.launchers}
        failures = {}
        global_results, records = {}, []
        self.npu_combo_tuning_records = records

        def prepare_global_variants(configs):
            pending = {}
            for cfg in configs:
                plan = build_candidate_plan([cfg], self.runtime_block_arg_names)
                variant = plan['variants']['v0']['config']
                key = _config_key(variant)
                if key not in variants and key not in failures:
                    pending.setdefault(key, config_from_dict(variant))
            if not pending:
                return
            # Reuse the existing NPU compile pool and its configured parallelism.
            compile_fn = (self._precompile_configs_parallel_once
                          if config.precompile_thread_num > 1 else self._precompile_configs_once)
            results, errors, stacks = compile_fn(list(pending.values()))
            for key, result, error, stack in zip(pending, results, errors, stacks):
                if result is None:
                    failures[key] = f'{error}\n{stack}'
                else:
                    try:
                        variants[key] = result.make_launcher()
                        global_results[key] = result
                    except Exception as error:
                        failures[key] = str(error)

        def resolve(cfg):
            plan = build_candidate_plan([cfg], self.runtime_block_arg_names)
            candidate = plan['candidate_entries'][0]
            variant = plan['variants'][candidate['variant_id']]['config']
            vkey = _config_key(variant)
            launcher = variants.get(vkey)
            if launcher is None:
                failures.setdefault(vkey, 'No launcher for precompiled variant')
            return launcher, candidate, failures.get(vkey)

        def measure(configs, stage):
            configs = list({_config_key(config_to_dict(cfg)): cfg for cfg in configs}.values())
            device = self.get_device_interface()
            stream = device.get_raw_stream(device.current_device())
            functions, measured = [], []
            for cfg in configs:
                launcher, candidate, error = resolve(cfg)
                record = dict(stage=stage, config=config_to_dict(cfg),
                              runtime_blocks=candidate['runtime_blocks'], time_ms=float('inf'))
                records.append(record)
                if launcher is None:
                    record['compile_error'] = error
                    continue
                runtime = tuple(value for _, value in candidate['runtime_blocks'])
                launch_args = self._build_runtime_launch_args(args, runtime)

                def call(launcher=launcher, launch_args=launch_args):
                    if launcher.config.pre_hook is not None:
                        launcher.config.pre_hook({**dict(zip(self.arg_names, launch_args)), **launcher.config.kwargs})
                    cloned_args, cloned_kwargs = self.clone_args(*launch_args, **kwargs)
                    self.reset_to_zero_args(*args, **kwargs)
                    launcher(*cloned_args, **cloned_kwargs, stream=stream)

                functions.append(call)
                measured.append((record, launcher, runtime))
            timings = self._benchmark_kernel_funcs_batch(functions, stage)
            if timings is None:
                timings = [self.bench(launcher, *args, runtime_blocks=runtime, **kwargs)
                           for _, launcher, runtime in measured]
            for (record, _, _), timing in zip(measured, timings):
                record['time_ms'] = float(timing)
            return [record for record, _, _ in measured
                    if math.isfinite(record['time_ms']) and record['time_ms'] > 0]

        modules = self._local_modules()
        bindings = self.inductor_meta['combo_local_bindings']
        global_configs, combination_info = [], {}
        for seed, option_key in self._modes():
            pools = []
            for group in groups:
                idx = group['index']
                source_id, positions = bindings[idx]
                items = _mode_items(group['candidates'], group['block_keys'], option_key)
                measured = modules[source_id].measure(
                    items, tuple(args[i] for i in positions), kwargs,
                    self.inductor_meta['combo_subkernel_meta'][idx],
                    f'isolated_subkernel_{idx}',
                )
                records.extend(measured)
                pool = [r for r in measured if 0 < r['time_ms'] < math.inf]
                if pool:
                    min(pool, key=lambda item: item['time_ms'])['local_winner'] = True
                pools.append(pool)
            if not all(pools):
                continue
            origins = {}
            best_sum = sum(min(item['time_ms'] for item in pool) for pool in pools)
            for items in _global_combinations(
                pools, config.num_vector_core, groups, origins
            ):
                trial = copy.deepcopy(seed)
                for group, item in zip(groups, items):
                    local = config_from_dict(item['local_config'])
                    trial.kwargs.update({f'{key}_{group["index"]}': local.kwargs[key] for key in group['block_keys']})
                global_configs.append(trial)
                metrics = _combination_metrics(items, config.num_vector_core)
                key = tuple(_config_key(item['local_config']) for item in items)
                metrics.update(sources=sorted(origins[key]), local_sum_slowdown=metrics['independent_sum_ms'] / best_sum)
                combination_info[_config_key(config_to_dict(trial))] = metrics
        if not global_configs:
            detail = next((r['compile_error'] for r in records if 'compile_error' in r), None)
            message = 'No compatible measured subkernel configurations'
            raise RuntimeError(f'{message}: {detail}' if detail else message)
        # One global autotune after every isolated measurement. No coordinate
        # search or whole-kernel initialization feeds back into the local stage.
        prepare_global_variants(global_configs)
        measured = measure(global_configs, 'global_combination')
        for record in measured:
            record.update(combination_info[_config_key(record['config'])])
        if not measured:
            raise RuntimeError('No runnable global combo configurations')
        winner = min(measured, key=lambda item: item['time_ms'])
        winner['selected'] = True
        current = config_from_dict(winner['config'])
        best_launcher, best_candidate, _ = resolve(current)
        self._set_best_candidate(best_candidate, best_launcher)
        # Subsequent precompile/bundling must see the selected whole kernel.
        self.compile_results = [global_results[_config_key(config_to_dict(best_launcher.config))]]
        self.launchers = [best_launcher]
        self.configs = [current]
        self.candidate_plan = self._build_candidate_plan(self.configs)
        self._refresh_variant_launchers()
        self.autotune_time_taken_ns = time.time_ns() - start
        if self.save_cache_hook:
            self.save_cache_hook(current, self.autotune_time_taken_ns,
                                 triton_cache_hash=getattr(best_launcher, 'cache_hash', None))
