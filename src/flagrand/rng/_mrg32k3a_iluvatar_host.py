"""CoreX MRG handle-local reuse of a compiled public-call configuration."""

import os
from dataclasses import dataclass, field

import torch

try:
    from triton import knobs
except ImportError:
    knobs = None
from triton.runtime.driver import driver

from flagrand.runtime.backend import supports_cached_binary_launch
from flagrand.runtime.compiled_launcher import _extract_zero_scratch, _requires_regular_jit

_ENV_PORTABLE_KEY = b"FLAGRAND_FORCE_PORTABLE"


@dataclass
class CompiledCall:
    compiled: object
    kernel: object
    run: object
    function: object
    metadata: object
    grid: tuple
    device_index: int
    stream_reader: object
    parameters: tuple
    debug: object
    portable_value: object
    constants: tuple = ()
    zero_scratch: tuple | None = None
    launch_metadata: object = None
    rt_knobs: object = None
    comp_knobs: object = None
    launch_fn: object = None
    coop: bool = False
    pdl: bool = False
    g0: int = 1
    g1: int = 1
    g2: int = 1
    tail: tuple = ()


@dataclass
class HandlePlan:
    n: int
    dtype: object
    device: object
    distribution: int
    nstreams: int
    mean: float
    stddev: float
    state: object
    spare: object = None
    calls: list = field(default_factory=lambda: [None, None, None, None])

    def matches(self, engine, n, dtype, device, distribution, mean, stddev):
        return (
            self.n == n
            and self.dtype == dtype
            and self.device == device
            and self.distribution == distribution
            and self.nstreams == engine.nstreams
            and self.mean is mean
            and self.stddev is stddev
            and self.state is engine._state
            and engine.seed == engine._state_seed
            and engine.offset == engine._state_offset
        )


def capture(engine, out, distribution, mean, stddev, backend, prepared, compiled, has_spare):
    # This is the actual result of this handle's preceding prepared.launch.
    # No ordering assumption about a module-global cache is involved.
    if backend != "iluvatar" or compiled is None or not supports_cached_binary_launch():
        engine._corex_recent_plan = None
        return
    dtype = out.dtype
    if type(mean) is not float or type(stddev) is not float:
        engine._corex_recent_plan = None
        return
    if dtype != (torch.int32 if distribution == 0 else torch.float32):
        engine._corex_recent_plan = None
        return
    kernel = prepared.launcher._kernel
    modern = hasattr(kernel, "device_caches")
    if modern:
        if _requires_regular_jit(kernel) or kernel.debug:
            engine._corex_recent_plan = None
            return
    elif (
        kernel.debug
        or getattr(compiled, "launch_enter_hook", None) is not None
        or getattr(compiled, "launch_exit_hook", None) is not None
    ):
        engine._corex_recent_plan = None
        return
    compiled._init_handles()
    zero_scratch = None
    launch_metadata = None
    device_index = driver.active.get_current_device()
    grid = prepared.grid
    grid3 = (grid[0], grid[1] if len(grid) > 1 else 1, grid[2] if len(grid) > 2 else 1)
    if modern:
        zero_scratch = _extract_zero_scratch(compiled.run)
        if zero_scratch is None:
            engine._corex_recent_plan = None
            return
        stream = driver.active.get_current_stream(device_index)
        if prepared.paired:
            dummy = (engine._state, out, engine._normal_cache[False], prepared.n, engine._cursor, 0)
        else:
            dummy = (engine._state, out, prepared.n, engine._cursor)
        launch_metadata = compiled.launch_metadata(grid3, stream, *(dummy + prepared.parameters + prepared.constants))
    n, device = prepared.n, out.device
    plan = engine._corex_recent_plan
    if plan is None or not plan.matches(engine, n, dtype, device, distribution, mean, stddev):
        spare = engine._normal_cache.get(False) if distribution >= 2 else None
        plan = HandlePlan(n, dtype, device, distribution, engine.nstreams, mean, stddev, engine._state, spare)
        engine._corex_recent_plan = plan
    slot = (int(has_spare) << 1) | int(out.data_ptr() % 16 == 0)
    constants = prepared.constants if modern else ()
    plan.calls[slot] = CompiledCall(
        compiled,
        kernel,
        compiled.run.launch,
        compiled.function,
        compiled.packed_metadata,
        grid3,
        device_index,
        driver.active.get_current_stream,
        prepared.parameters,
        kernel.debug,
        os.environb.get(_ENV_PORTABLE_KEY),
        constants=constants,
        zero_scratch=zero_scratch,
        launch_metadata=launch_metadata,
        rt_knobs=None if knobs is None else knobs.runtime,
        comp_knobs=None if knobs is None else knobs.compilation,
        launch_fn=None if zero_scratch is None else zero_scratch[0],
        coop=False if zero_scratch is None else zero_scratch[1],
        pdl=False if zero_scratch is None else zero_scratch[2],
        g0=grid3[0],
        g1=grid3[1],
        g2=grid3[2],
        tail=prepared.parameters + constants,
    )


_direct_getattribute = object.__getattribute__


def generate_hot(engine, out, distribution, *, seed=None, offset=None, mean=0.0, stddev=1.0, **kwargs):
    plan = engine._corex_recent_plan
    if seed is not None or offset is not None or kwargs:
        engine._corex_recent_plan = None
        return engine._generate_slow(out, distribution, seed=seed, offset=offset, mean=mean, stddev=stddev, **kwargs)
    n = out.numel()
    if (
        plan is not None
        and plan.n == n
        and plan.dtype == out.dtype
        and plan.device == out.device
        and plan.distribution == distribution
        and plan.nstreams == engine.nstreams
        and plan.mean is mean
        and plan.stddev is stddev
        and engine._ascend_normal64_window is None
        and plan.state is engine._raw_state
        and engine.seed == engine._state_seed
        and engine.offset == engine._state_offset
    ):
        paired = distribution >= 2
        has_spare = engine._normal_has_spare.get(False, False) if paired else False
        slot = (int(has_spare) << 1) | int(out.data_ptr() % 16 == 0)
        entry = plan.calls[slot]
        if entry is not None:
            kernel = entry.kernel
            launch_fn = entry.launch_fn
            if launch_fn is not None:
                rt = entry.rt_knobs
                valid = (
                    os.environb.get(_ENV_PORTABLE_KEY) == entry.portable_value
                    and kernel.debug == entry.debug
                    and (
                        (
                            not kernel.pre_run_hooks
                            and not rt.launch_enter_hook.calls
                            and not rt.launch_exit_hook.calls
                            and not entry.comp_knobs.instrumentation_mode
                            and rt.add_stages_inspection_hook is None
                            and kernel.launch_metadata is None
                        )
                        if rt is not None
                        else not _requires_regular_jit(kernel)
                    )
                )
                if valid:
                    state = engine._raw_state
                    cursor = engine._cursor
                    stream = entry.stream_reader(entry.device_index)
                    if paired:
                        spare_index = engine._normal_spare_index.get(False, 0)
                        launch_fn(
                            entry.g0,
                            entry.g1,
                            entry.g2,
                            stream,
                            entry.function,
                            entry.coop,
                            entry.pdl,
                            None,
                            None,
                            entry.metadata,
                            entry.launch_metadata,
                            None,
                            None,
                            state,
                            out,
                            plan.spare,
                            n,
                            cursor,
                            spare_index,
                            *entry.tail,
                        )
                        pairs = (n - int(has_spare) + 1) // 2
                        has_new_spare = (n - int(has_spare)) % 2 != 0
                        engine._normal_has_spare[False] = has_new_spare
                        if has_new_spare:
                            engine._normal_spare_index[False] = 1 - spare_index
                        engine.offset += pairs * 2
                        engine._state_offset = engine.offset
                        engine._cursor = (cursor + pairs) % engine.nstreams
                        return out
                    launch_fn(
                        entry.g0,
                        entry.g1,
                        entry.g2,
                        stream,
                        entry.function,
                        entry.coop,
                        entry.pdl,
                        None,
                        None,
                        entry.metadata,
                        entry.launch_metadata,
                        None,
                        None,
                        state,
                        out,
                        n,
                        cursor,
                        *entry.tail,
                    )
                    engine.offset += n
                    engine._state_offset = engine.offset
                    engine._cursor = (cursor + n) % engine.nstreams
                    return out
            else:
                compiled = entry.compiled
                valid = (
                    os.environb.get(_ENV_PORTABLE_KEY) == entry.portable_value
                    and kernel.debug == entry.debug
                    and _direct_getattribute(compiled, "launch_enter_hook") is None
                    and _direct_getattribute(compiled, "launch_exit_hook") is None
                )
                if valid:
                    state = engine._raw_state
                    if paired:
                        spare_index = engine._normal_spare_index.get(False, 0)
                        arguments = (state, out, plan.spare, n, engine._cursor, spare_index) + entry.parameters
                    else:
                        arguments = (state, out, n, engine._cursor) + entry.parameters
                    stream = entry.stream_reader(entry.device_index)
                    entry.run(*entry.grid, stream, entry.function, entry.metadata, None, None, None, *arguments)
                    if paired:
                        pairs = (n - int(has_spare) + 1) // 2
                        has_new_spare = (n - int(has_spare)) % 2 != 0
                        engine._normal_has_spare[False] = has_new_spare
                        if has_new_spare:
                            engine._normal_spare_index[False] = 1 - spare_index
                        engine.offset += pairs * 2
                        engine._state_offset = engine.offset
                        engine._cursor = (engine._cursor + pairs) % engine.nstreams
                    else:
                        engine.offset += n
                        engine._state_offset = engine.offset
                        engine._cursor = (engine._cursor + n) % engine.nstreams
                    return out
            engine._corex_recent_plan = None
    return engine._generate_slow(out, distribution, mean=mean, stddev=stddev)
