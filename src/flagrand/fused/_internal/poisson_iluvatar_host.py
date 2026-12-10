"""CoreX Poisson fixed-configuration plans from actual cold public calls."""

import os
from dataclasses import dataclass, field

try:
    from triton import knobs
except ImportError:
    knobs = None
from triton.runtime.driver import driver

try:
    from triton.runtime.jit import compute_spec_key, mangle_type
except ImportError:
    compute_spec_key = None
    mangle_type = None

from flagrand import _curand_handle as curand
from flagrand.fused.poisson import generate_poisson as _base_poisson
from flagrand.runtime.backend import supports_cached_binary_launch
from flagrand.runtime.compiled_launcher import _extract_zero_scratch, _requires_regular_jit
from flagrand.runtime.specialization import _integer_signature, integer_specialization_key

_direct_getattribute = object.__getattribute__

KINDS = {
    curand.CURAND_RNG_PSEUDO_PHILOX4_32_10: "philox",
    curand.CURAND_RNG_PSEUDO_XORWOW: "xorwow",
    curand.CURAND_RNG_PSEUDO_MRG32K3A: "mrg32k3a",
}


def _original(handle, out, lam, **kwargs):
    return _base_poisson(handle.engine, out, lam, **kwargs)


def _normalize_grid(grid):
    return (grid, 1, 1) if isinstance(grid, int) else tuple(grid) + (1,) * (3 - len(grid))


@dataclass
class Entry:
    compiled: object
    kernel: object
    launch: object
    function: int
    metadata: tuple
    grid: tuple
    device: int
    stream_reader: object
    debug: object
    args: tuple
    out_index: int
    moving_index: int | None
    out_specialized: bool
    moving_specialized: bool
    modern: bool = False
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

    def active(self):
        if self.kernel.debug != self.debug:
            return False
        if self.modern:
            if self.rt_knobs is None:
                return not _requires_regular_jit(self.kernel)
            return (
                not self.kernel.pre_run_hooks
                and not self.rt_knobs.launch_enter_hook.calls
                and not self.rt_knobs.launch_exit_hook.calls
                and not self.comp_knobs.instrumentation_mode
                and self.rt_knobs.add_stages_inspection_hook is None
                and self.kernel.launch_metadata is None
            )
        return (
            (not self.kernel.pre_run_hooks)
            and (self.kernel.launch_metadata is None)
            and (self.compiled.launch_enter_hook is None)
            and (self.compiled.launch_exit_hook is None)
        )

    def key(self, out, moving, shift):
        if self.modern:
            out_key = (out.data_ptr() % 16 == 0) if self.out_specialized else None
            if self.moving_index is None:
                return out_key
            moving_key = integer_specialization_key(moving) if self.moving_specialized else _integer_signature(moving)
            return (shift, out_key, moving_key)
        out_key = compute_spec_key(out) if self.out_specialized else None
        if self.moving_index is None:
            return out_key
        return (shift, out_key, mangle_type(moving), compute_spec_key(moving) if self.moving_specialized else None)

    def run(self, values):
        stream = self.stream_reader(self.device)
        if self.launch_fn is not None:
            self.launch_fn(
                self.g0,
                self.g1,
                self.g2,
                stream,
                self.function,
                self.coop,
                self.pdl,
                None,
                None,
                self.metadata,
                self.launch_metadata,
                None,
                None,
                *(values + self.constants),
            )
            return
        self.launch(*self.grid, stream, self.function, self.metadata, None, None, None, *values)


@dataclass
class Context:
    engine: object
    kind: str
    config: tuple
    expected_offset: int
    portable_value: object
    state: object = None
    entries: dict = field(default_factory=dict)
    exemplar: object = None


def _record(prepared, compiled, values, out_index, moving_index):
    if compiled is None:
        return None
    kernel = prepared.launcher._kernel
    modern = hasattr(kernel, "device_caches")
    compiled._init_handles()
    grid = _normalize_grid(prepared.grid)
    device = driver.active.get_current_device()
    zero_scratch = None
    constants = ()
    launch_metadata = None
    if modern:
        if _requires_regular_jit(kernel) or kernel.debug:
            return None
        zero_scratch = _extract_zero_scratch(compiled.run)
        if zero_scratch is None:
            return None
        constants = prepared.constants
        stream = driver.active.get_current_stream(device)
        launch_metadata = compiled.launch_metadata(grid, stream, *(values + constants))
    params = kernel.params
    out_specialized = not params[out_index].do_not_specialize
    moving_specialized = moving_index is not None and (not params[moving_index].do_not_specialize)
    return Entry(
        compiled,
        kernel,
        compiled.run.launch,
        compiled.function,
        compiled.packed_metadata if modern else tuple(compiled.packed_metadata),
        grid,
        device,
        driver.active.get_current_stream,
        kernel.debug,
        tuple((None if i == out_index else value for i, value in enumerate(values))),
        out_index,
        moving_index,
        out_specialized,
        moving_specialized,
        modern=modern,
        constants=constants,
        zero_scratch=zero_scratch,
        launch_metadata=launch_metadata,
        rt_knobs=None if knobs is None else knobs.runtime,
        comp_knobs=None if knobs is None else knobs.compilation,
        launch_fn=None if zero_scratch is None else zero_scratch[0],
        coop=False if zero_scratch is None else zero_scratch[1],
        pdl=False if zero_scratch is None else zero_scratch[2],
        g0=grid[0],
        g1=grid[1],
        g2=grid[2],
    )


def generate_poisson(handle, out, lam, **kwargs):
    kind = KINDS.get(handle.rng_type)
    if kwargs or kind is None:
        handle._iluvatar_poisson_context = None
        return _original(handle, out, lam, **kwargs)
    engine = handle.engine
    n = out.numel()
    if n == 0:
        return _original(handle, out, lam)
    lam = float(lam)
    config = (n, lam, engine.seed, out.device, out.dtype, getattr(engine, "nstreams", None))
    context = getattr(handle, "_iluvatar_poisson_context", None)
    portable_value = os.environb.get(b"FLAGRAND_FORCE_PORTABLE")
    moving = engine.offset // 4 if kind == "philox" else engine._cursor if kind == "mrg32k3a" else None
    shift = engine.offset % 4 if kind == "philox" else None
    if (
        context is not None
        and context.portable_value == portable_value
        and context.config == config
        and engine is context.engine
        and engine.offset == context.expected_offset
        and (
            kind == "philox"
            or (
                engine._state is context.state
                and engine._state_seed == engine.seed
                and engine._state_offset == engine.offset
            )
        )
    ):
        exemplar = context.exemplar
        key = exemplar.key(out, moving, shift)
        entry = context.entries.get(key)
        if entry is not None and entry.active():
            if kind == "philox":
                _, threshold, aliases, seed, _, saved_n = entry.args
                values = (out, threshold, aliases, seed, moving, saved_n)
            elif kind == "mrg32k3a":
                _, _, threshold, aliases, saved_n, _ = entry.args
                values = (engine._state, out, threshold, aliases, saved_n, moving)
            else:
                _, _, threshold, aliases, saved_n = entry.args
                values = (engine._state, out, threshold, aliases, saved_n)
            entry.run(values)
            engine.offset += 2 * n
            if kind != "philox":
                engine._state_offset = engine.offset
                if kind == "mrg32k3a":
                    engine._cursor = (engine._cursor + 2 * n) % engine.nstreams
            context.expected_offset = engine.offset
            return out
        if not exemplar.active():
            handle._iluvatar_poisson_context = None
            return _original(handle, out, lam)
    else:
        context = Context(engine, kind, config, engine.offset, portable_value)
    if not supports_cached_binary_launch():
        handle._iluvatar_poisson_context = None
        return _original(handle, out, lam)
    records = []

    def capture(prepared, compiled, values, out_index, moving_index):
        rec = _record(prepared, compiled, values, out_index, moving_index)
        if rec is not None:
            records.append(rec)

    result = _base_poisson(engine, out, lam, _capture=capture)
    if records:
        entry = records[0]
        context.state = None if kind == "philox" else entry.args[0]
        context.exemplar = entry
        observed_moving = None if entry.moving_index is None else entry.args[entry.moving_index]
        key = entry.key(out, observed_moving, shift)
        context.entries[key] = entry
        context.expected_offset = engine.offset
        handle._iluvatar_poisson_context = context
    else:
        handle._iluvatar_poisson_context = None
    return result
