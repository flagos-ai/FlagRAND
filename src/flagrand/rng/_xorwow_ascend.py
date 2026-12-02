"""Ascend 910C prepared launches and staged bounded-math soft64 for XORWOW."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import torch
import triton
import triton.language as tl

from flagrand.runtime.ascend_launcher import PreparedAscendLauncher
from flagrand.runtime.specialization import integer_specialization_key

from ._mrg32k3a_ascend_launcher import POINTER_HELPER, QUEUE_BRIDGE, _clone_function
from ._mrg32k3a_ascend_soft64 import _unpack_standard
from ._mrg32k3a_ascend_stream import create_driver_view
from ._mtgp32_ascend_copy import copy_function
from ._xorwow._binding import bind_kernel
from ._xorwow.api import _compiled_entry, _float_bits, _launch_geometry
from ._xorwow.ascend_bounded_math import bind_bounded_math
from ._xorwow.ascend_kernels import _next_i32

_OPTIONS = (4, False, False)
_WINDOW_MAX_N = 16386
_WINDOW_BUDGET = 262144


def _prepare_queue_source(source: str) -> str:
    begin = source.index("static PyObject* launch(PyObject* self, PyObject* args)")
    prefix, rest = source[:begin], source[begin:]
    end = rest.index("static PyMethodDef ModuleMethods")
    body = rest[:end].replace("getPointer(", "getPointerPrepared(")
    result = prefix + POINTER_HELPER + body + rest[end:]
    if "std::function<rtError_t()> launch_call =" in result:
        start = result.index("static void _launch(")
        head, tail = result[:start], result[start:]
        tail = tail.replace(
            "g_async_launch(static_cast<void*>(&launch_call), name.c_str());",
            "launch_on_current_queue(static_cast<void*>(&launch_call), name.c_str());",
            1,
        )
        result = head + QUEUE_BRIDGE + tail
    return result


@lru_cache(maxsize=1)
def create_ascend_queue_entry_factory():
    import torch_npu
    from triton.runtime.driver import driver

    base = driver.active.launcher_cls
    method = base._make_launcher_stub_path
    owner = method.__globals__
    generate = owner["generate_npu_wrapper_src"]
    stub = owner["make_npu_launcher_stub"]
    build = stub.__globals__["_build_npu_ext"]
    backend = build.__globals__["get_backend_func"]
    torch_root = Path(torch.__file__).resolve().parent
    npu_root = Path(torch_npu.__file__).resolve().parent

    def private_backend(name, *args, **kwargs):
        result = backend(name, *args, **kwargs)
        if name == "get_cc_cmd":
            result = (
                list(result)
                + list(backend("get_cc_cmd_npu_utils"))
                + [
                    f"-I{torch_root / 'include'}",
                    f"-I{torch_root / 'include/torch/csrc/api/include'}",
                    f"-L{torch_root / 'lib'}",
                    f"-Wl,-rpath,{torch_root / 'lib'}",
                    f"-Wl,-rpath,{npu_root / 'lib'}",
                    "-ltorch_python",
                    "-ltorch",
                    "-ltorch_cpu",
                    "-lc10",
                ]
            )
        return result

    private_build = _clone_function(build, dict(build.__globals__, get_backend_func=private_backend))
    private_stub = _clone_function(stub, dict(stub.__globals__, _build_npu_ext=private_build))

    def private_generate(constants, signature, metadata):
        return _prepare_queue_source(generate(constants, signature, metadata))

    private_method = _clone_function(
        method,
        dict(owner, generate_npu_wrapper_src=private_generate, make_npu_launcher_stub=private_stub),
    )

    class QueueNPULauncher(base):
        _make_launcher_stub_path = private_method

    def factory(compiled, original_run):
        private = QueueNPULauncher(compiled.src, compiled.metadata)
        private.compile_only = original_run.compile_only
        private.enable_msprof_register_tensor = original_run.enable_msprof_register_tensor
        return private

    return factory


@lru_cache(maxsize=8)
def _standard_ascend_launcher(transformed: bool, f64: bool, packed_uniform: bool):
    kernel, math_tag = _compiled_entry("ascend", transformed, f64, packed_uniform)
    launcher = PreparedAscendLauncher(
        kernel,
        constexpr_names=(
            "NSTREAMS",
            "BLOCK",
            "ROUNDS",
            "DISTRIBUTION",
            "F64",
            "MATH_TAG",
            "REDUCED_TRIG",
            "ALIGNED",
            "INDEX32",
            "FAST_F32",
            "HCU_SFU",
            "INTRINSIC_TRIG",
            "RANGE_LOG64",
            "RANGE_EXP64",
            "FAST_EXP_F32",
            "TL_SQRT_F64",
            "RSQRT_REFINED_F64",
            "PACKED_INTERLEAVE",
            "XPU_SCALAR_BASE",
        ),
        option_names=("num_warps", "enable_fp_fusion", "sync_solver"),
        entry_factory=create_ascend_queue_entry_factory(),
    )
    launcher.driver = create_driver_view(launcher.driver)
    return launcher, math_tag


def _make_launcher(kernel, constexpr_names):
    launcher = PreparedAscendLauncher(
        kernel,
        constexpr_names=constexpr_names,
        option_names=("num_warps", "enable_fp_fusion", "sync_solver"),
        entry_factory=create_ascend_queue_entry_factory(),
    )
    launcher.driver = create_driver_view(launcher.driver)
    return launcher


@triton.jit(do_not_specialize=["P"])
def _xorwow_raw4_kernel(
    STATE,
    RAW,
    P,
    S: tl.constexpr,
    B: tl.constexpr,
):
    s = tl.program_id(0) * B + tl.arange(0, B)
    present = (s < S) & (s < P)
    x = tl.load(STATE + s, present, other=1)
    y = tl.load(STATE + S + s, present, other=0)
    z = tl.load(STATE + 2 * S + s, present, other=0)
    w = tl.load(STATE + 3 * S + s, present, other=0)
    v = tl.load(STATE + 4 * S + s, present, other=0)
    d = tl.load(STATE + 5 * S + s, present, other=0)
    for k in range(tl.cdiv(P, S)):
        p = k * S + s
        active = present & (p < P)
        a, nx, ny, nz, nw, nv, nd = _next_i32(x, y, z, w, v, d)
        b, nx, ny, nz, nw, nv, nd = _next_i32(nx, ny, nz, nw, nv, nd)
        c, nx, ny, nz, nw, nv, nd = _next_i32(nx, ny, nz, nw, nv, nd)
        q, nx, ny, nz, nw, nv, nd = _next_i32(nx, ny, nz, nw, nv, nd)
        tl.store(RAW + p, a, active)
        tl.store(RAW + P + p, b, active)
        tl.store(RAW + 2 * P + p, c, active)
        tl.store(RAW + 3 * P + p, q, active)
        x = tl.where(active, nx, x)
        y = tl.where(active, ny, y)
        z = tl.where(active, nz, z)
        w = tl.where(active, nw, w)
        v = tl.where(active, nv, v)
        d = tl.where(active, nd, d)
    tl.store(STATE + s, x, present)
    tl.store(STATE + S + s, y, present)
    tl.store(STATE + 2 * S + s, z, present)
    tl.store(STATE + 3 * S + s, w, present)
    tl.store(STATE + 4 * S + s, v, present)
    tl.store(STATE + 5 * S + s, d, present)


@triton.jit(do_not_specialize=["N_ELEMS"])
def _xorwow_window_prefill_kernel(
    STATE,
    SNAP,
    RAW,
    N_ELEMS,
    S: tl.constexpr,
    CALLS: tl.constexpr,
    B: tl.constexpr,
):
    s = tl.program_id(0) * B + tl.arange(0, B)
    active = s < N_ELEMS
    x = tl.load(STATE + s, active, other=1)
    y = tl.load(STATE + S + s, active, other=0)
    z = tl.load(STATE + 2 * S + s, active, other=0)
    w = tl.load(STATE + 3 * S + s, active, other=0)
    v = tl.load(STATE + 4 * S + s, active, other=0)
    d = tl.load(STATE + 5 * S + s, active, other=0)
    total_p = CALLS * N_ELEMS
    for c_idx in range(CALLS):
        p = c_idx * N_ELEMS + s
        a, x, y, z, w, v, d = _next_i32(x, y, z, w, v, d)
        b, x, y, z, w, v, d = _next_i32(x, y, z, w, v, d)
        c_w, x, y, z, w, v, d = _next_i32(x, y, z, w, v, d)
        d_w, x, y, z, w, v, d = _next_i32(x, y, z, w, v, d)
        tl.store(RAW + p, a, active)
        tl.store(RAW + total_p + p, b, active)
        tl.store(RAW + 2 * total_p + p, c_w, active)
        tl.store(RAW + 3 * total_p + p, d_w, active)
        snap_base = c_idx * (6 * N_ELEMS)
        tl.store(SNAP + snap_base + s, x, active)
        tl.store(SNAP + snap_base + N_ELEMS + s, y, active)
        tl.store(SNAP + snap_base + 2 * N_ELEMS + s, z, active)
        tl.store(SNAP + snap_base + 3 * N_ELEMS + s, w, active)
        tl.store(SNAP + snap_base + 4 * N_ELEMS + s, v, active)
        tl.store(SNAP + snap_base + 5 * N_ELEMS + s, d, active)


@triton.jit(do_not_specialize=["N_ELEMS", "POS"])
def _xorwow_state_sync_kernel(
    STATE,
    SNAP,
    N_ELEMS,
    POS,
    S: tl.constexpr,
    B: tl.constexpr,
):
    s = tl.program_id(0) * B + tl.arange(0, B)
    active = s < N_ELEMS
    snap_base = POS * (6 * N_ELEMS)
    for row in tl.static_range(0, 6):
        val = tl.load(SNAP + snap_base + row * N_ELEMS + s, active, other=0)
        tl.store(STATE + row * S + s, val, active)


@lru_cache(maxsize=1)
def _soft64_launchers():
    math = bind_bounded_math()
    from_words = math.from_words53
    log, sqrt, sincos = math.log, math.sqrt, math.sincos_turns
    mul_scaled, pack, exp = math.mul_scaled, math.pack_binary64, math.exp_from_scaled

    def radius_kernel(RAW, R, P, B: tl.constexpr):
        i = tl.program_id(0) * B + tl.arange(0, B)
        mask = i < P
        a = tl.load(RAW + i, mask, other=0)
        b = tl.load(RAW + P + i, mask, other=0)
        u0, u1, u2 = from_words(a, b, True)
        l0, l1, l2 = log(u0, u1, u2)
        r0, r1, r2 = sqrt(-2.0 * l0, -2.0 * l1, -2.0 * l2)
        tl.store(R + i, r0, mask)
        tl.store(R + P + i, r1, mask)
        tl.store(R + 2 * P + i, r2, mask)

    def angle_kernel(RAW, T, P, COS_ONLY: tl.constexpr, B: tl.constexpr):
        i = tl.program_id(0) * B + tl.arange(0, B)
        mask = i < P
        c = tl.load(RAW + 2 * P + i, mask, other=0)
        d = tl.load(RAW + 3 * P + i, mask, other=0)
        t0, t1, t2 = from_words(c, d, False)
        s0, s1, s2, c0, c1, c2 = sincos(t0, t1, t2, True)
        tl.store(T + i, c0, mask)
        tl.store(T + P + i, c1, mask)
        tl.store(T + 2 * P + i, c2, mask)
        if not COS_ONLY:
            tl.store(T + 3 * P + i, s0, mask)
            tl.store(T + 4 * P + i, s1, mask)
            tl.store(T + 5 * P + i, s2, mask)

    def output_kernel(
        R,
        T,
        OUT,
        N,
        P,
        S: tl.constexpr,
        WINDOW: tl.constexpr,
        B: tl.constexpr,
    ):
        pid = tl.program_id(0)
        p = pid * B + tl.arange(0, B)
        mask = p < P
        r0 = tl.load(R + p, mask, other=0)
        r1 = tl.load(R + P + p, mask, other=0)
        r2 = tl.load(R + 2 * P + p, mask, other=0)
        c0 = tl.load(T + p, mask, other=0)
        c1 = tl.load(T + P + p, mask, other=0)
        c2 = tl.load(T + 2 * P + p, mask, other=0)
        m0, m1, m2, e0 = mul_scaled(r0, r1, r2, c0, c1, c2)
        l0, h0 = pack(m0, m1, m2, e0)
        if WINDOW:
            words0 = tl.interleave(l0, h0)
            w_idx = pid * (2 * B) + tl.arange(0, 2 * B)
            tl.store(OUT + w_idx, words0, w_idx < 2 * P)
        else:
            s0 = tl.load(T + 3 * P + p, mask, other=0)
            s1 = tl.load(T + 4 * P + p, mask, other=0)
            s2 = tl.load(T + 5 * P + p, mask, other=0)
            n0, n1, n2, e1 = mul_scaled(r0, r1, r2, s0, s1, s2)
            l1, h1 = pack(n0, n1, n2, e1)
            if S % B == 0:
                k = (pid * B) // S
                s_base = (pid * B) % S
                words0 = tl.interleave(l0, h0)
                words1 = tl.interleave(l1, h1)
                rem = P - pid * B
                valid_words = tl.arange(0, 2 * B) < 2 * rem
                idx0 = 2 * (2 * k * S + s_base) + tl.arange(0, 2 * B)
                idx1 = 2 * ((2 * k + 1) * S + s_base) + tl.arange(0, 2 * B)
                tl.store(OUT + idx0, words0, valid_words & (idx0 < 2 * N))
                tl.store(OUT + idx1, words1, valid_words & (idx1 < 2 * N))
            else:
                k = p // S
                s = p % S
                idx0 = 2 * (2 * k * S + s)
                idx1 = 2 * ((2 * k + 1) * S + s)
                tl.store(OUT + idx0, l0, mask & (2 * k * S + s < N))
                tl.store(OUT + idx0 + 1, h0, mask & (2 * k * S + s < N))
                tl.store(OUT + idx1, l1, mask & ((2 * k + 1) * S + s < N))
                tl.store(OUT + idx1 + 1, h1, mask & ((2 * k + 1) * S + s < N))

    def exp64_kernel(STANDARD, OUT, N, B: tl.constexpr):
        word_index = tl.program_id(0) * (2 * B) + tl.arange(0, 2 * B)
        words = tl.load(STANDARD + word_index, word_index < 2 * N, other=0)
        low, high = tl.split(tl.reshape(words, (B, 2)))
        z0, z1, z2, ze = _unpack_standard(low, high)
        e0, e1, e2, exponent = exp(z0, z1, z2, ze)
        low, high = pack(e0, e1, e2, exponent)
        tl.store(OUT + word_index, tl.interleave(low, high), word_index < 2 * N)

    return (
        _make_launcher(_xorwow_raw4_kernel, ("S", "B")),
        _make_launcher(bind_kernel(radius_kernel, do_not_specialize=["P"]), ("B",)),
        _make_launcher(bind_kernel(angle_kernel, do_not_specialize=["P"]), ("COS_ONLY", "B")),
        _make_launcher(bind_kernel(output_kernel, do_not_specialize=["N", "P"]), ("S", "WINDOW", "B")),
        _make_launcher(bind_kernel(exp64_kernel, do_not_specialize=["N"]), ("B",)),
        _make_launcher(_xorwow_window_prefill_kernel, ("S", "CALLS", "B")),
        _make_launcher(_xorwow_state_sync_kernel, ("S", "B")),
    )


@dataclass
class _AscendSoft64Scratch:
    key: tuple
    raw: torch.Tensor
    radius: torch.Tensor
    angle: torch.Tensor
    standard: torch.Tensor | None


class _XorwowNormal64Window:
    def __init__(self, engine, state: torch.Tensor, n: int, lognormal: bool, device: torch.device):
        import torch_npu

        self.library, self.copy = copy_function()
        self.n = n
        self.streams = engine.nstreams
        self.lognormal = lognormal
        self.device = device
        self.device_index = device.index if device.index is not None else torch.npu.current_device()
        self.state = state
        self.seed = engine.seed
        self.expected_offset = engine.offset
        self.calls = max(1, min(256, _WINDOW_BUDGET // n))
        self.pos = 0
        self.synced_pos = 0
        total_p = self.calls * n
        self.snap = torch.empty(self.calls * 6 * n, dtype=torch.int32, device=device)
        raw = torch.empty(4 * total_p, dtype=torch.int32, device=device)
        r = torch.empty(3 * total_p, dtype=torch.float32, device=device)
        t = torch.empty(3 * total_p, dtype=torch.float32, device=device)
        self.values = torch.empty(2 * total_p, dtype=torch.int32, device=device)

        _, radius_l, angle_l, output_l, exp_l, prefill_l, self.sync_l = _soft64_launchers()
        prefill_b = 128
        prefill_l.launch(
            (triton.cdiv(n, prefill_b),),
            (state, self.snap, raw, n),
            (self.streams, self.calls, prefill_b),
            _OPTIONS,
            specialization_key=("prefill", device, self.streams, self.calls, integer_specialization_key(n)),
        )
        stage_k = ("win_stage", device, integer_specialization_key(total_p))
        radius_l.launch((triton.cdiv(total_p, 128),), (raw, r, total_p), (128,), _OPTIONS, specialization_key=stage_k)
        angle_l.launch(
            (triton.cdiv(total_p, 128),),
            (raw, t, total_p),
            (True, 128),
            _OPTIONS,
            specialization_key=("win_angle", device, integer_specialization_key(total_p)),
        )
        out_b = 64
        std_buf = torch.empty(2 * total_p, dtype=torch.int32, device=device) if lognormal else self.values
        output_l.launch(
            (triton.cdiv(total_p, out_b),),
            (r, t, std_buf, total_p, total_p),
            (self.streams, True, out_b),
            _OPTIONS,
            specialization_key=("win_out", device, self.streams, out_b, integer_specialization_key(total_p)),
        )
        if lognormal:
            exp_l.launch(
                (triton.cdiv(total_p, 128),),
                (std_buf, self.values, total_p),
                (128,),
                _OPTIONS,
                specialization_key=("win_exp", device, integer_specialization_key(total_p)),
            )
        self.stream = torch.npu.current_stream(device)
        self.read_stream = torch_npu._C._npu_getCurrentRawStream
        self.handle = self.read_stream(self.device_index)
        self.values_ptr = self.values.data_ptr()
        self.copy_bytes = n * 8
        self.snap.record_stream(self.stream)
        self.values.record_stream(self.stream)

    def sync_state(self) -> None:
        if self.pos == self.synced_pos or self.pos == 0:
            return
        idx = self.pos - 1
        sync_b = 256
        self.sync_l.launch(
            (triton.cdiv(self.n, sync_b),),
            (self.state, self.snap, self.n, idx),
            (self.streams, sync_b),
            _OPTIONS,
            specialization_key=(
                "sync_state",
                self.device,
                self.streams,
                integer_specialization_key(self.n),
                integer_specialization_key(idx),
            ),
        )
        self.synced_pos = self.pos

    def matches(self, engine, state: torch.Tensor, n: int, lognormal: bool, out: torch.Tensor) -> bool:
        return (
            self.pos < self.calls
            and self.n == n
            and self.lognormal == lognormal
            and self.device == out.device
            and self.state is state
            and self.streams == engine.nstreams
            and self.seed == engine.seed
            and self.expected_offset == engine.offset
            and out.is_contiguous()
        )

    def commit(self, engine, out: torch.Tensor) -> torch.Tensor:
        handle = self.read_stream(self.device_index)
        if handle != self.handle:
            self.sync_state()
            engine._ascend_normal64_window = None
            return _generate_soft64_staged(engine, self.state, out, self.lognormal)
        src_ptr = self.values_ptr + self.pos * self.copy_bytes
        status = self.copy(out.data_ptr(), self.copy_bytes, src_ptr, self.copy_bytes, 3, handle)
        if status:
            raise RuntimeError(f"aclrtMemcpyAsync returned {status}")
        out.record_stream(self.stream)
        self.pos += 1
        self.expected_offset += 4 * self.n
        engine.offset = self.expected_offset
        engine._state_offset = self.expected_offset
        return out


def _generate_soft64_staged(engine, state: torch.Tensor, out: torch.Tensor, lognormal: bool) -> torch.Tensor:
    n = out.numel()
    nstreams = engine.nstreams
    device = out.device
    single_row = n <= nstreams
    rows, tail = divmod(n, 2 * nstreams)
    pairs = rows * nstreams + min(tail, nstreams)
    s_key = (n, pairs, single_row, lognormal, device)
    scratch = getattr(engine, "_ascend_soft64_scratch", None)
    if scratch is None or scratch.key != s_key:
        scratch = _AscendSoft64Scratch(
            s_key,
            torch.empty(4 * pairs, dtype=torch.int32, device=device),
            torch.empty(3 * pairs, dtype=torch.float32, device=device),
            torch.empty((3 if single_row else 6) * pairs, dtype=torch.float32, device=device),
            torch.empty(2 * n, dtype=torch.int32, device=device) if lognormal else None,
        )
        engine._ascend_soft64_scratch = scratch

    raw_l, radius_l, angle_l, output_l, exp_l, _, _ = _soft64_launchers()
    raw_b = 512 if pairs >= 32768 and nstreams >= 512 and nstreams % 512 == 0 else 256
    raw_l.launch(
        (triton.cdiv(min(nstreams, pairs), raw_b),),
        (state, scratch.raw, pairs),
        (nstreams, raw_b),
        _OPTIONS,
        specialization_key=("raw4", device, nstreams, raw_b, integer_specialization_key(pairs)),
    )
    stage_k = ("stage", device, integer_specialization_key(pairs))
    radius_l.launch(
        (triton.cdiv(pairs, 128),),
        (scratch.raw, scratch.radius, pairs),
        (128,),
        _OPTIONS,
        specialization_key=stage_k,
    )
    angle_l.launch(
        (triton.cdiv(pairs, 128),),
        (scratch.raw, scratch.angle, pairs),
        (single_row, 128),
        _OPTIONS,
        specialization_key=("angle", device, single_row, integer_specialization_key(pairs)),
    )
    out_b = 64
    target = out.view(torch.int32)
    std_out = scratch.standard if lognormal else target
    output_l.launch(
        (triton.cdiv(pairs, out_b),),
        (scratch.radius, scratch.angle, std_out, n, pairs),
        (nstreams, single_row, out_b),
        _OPTIONS,
        specialization_key=(
            "out64",
            device,
            nstreams,
            single_row,
            out_b,
            std_out.data_ptr() % 16,
            integer_specialization_key(n),
            integer_specialization_key(pairs),
        ),
    )
    if lognormal:
        exp_l.launch(
            (triton.cdiv(n, 128),),
            (std_out, target, n),
            (128,),
            _OPTIONS,
            specialization_key=("exp64", device, target.data_ptr() % 16, integer_specialization_key(n)),
        )
    engine.offset += 4 * pairs
    engine._state_offset = engine.offset
    return out


def _generate_soft64(engine, state: torch.Tensor, out: torch.Tensor, lognormal: bool) -> torch.Tensor:
    n = out.numel()
    nstreams = engine.nstreams
    window = engine._ascend_normal64_window
    if n <= _WINDOW_MAX_N and n <= nstreams and out.is_contiguous():
        if window is not None and window.matches(engine, state, n, lognormal, out):
            return window.commit(engine, out)
        if window is not None:
            window.sync_state()
        window = _XorwowNormal64Window(engine, state, n, lognormal, out.device)
        engine._ascend_normal64_window = window
        return window.commit(engine, out)
    if window is not None:
        window.sync_state()
    return _generate_soft64_staged(engine, state, out, lognormal)


@dataclass
class _AscendFastPlan:
    config: tuple
    launcher: object
    grid: tuple
    mu_bits: int
    sigma_bits: int
    constants: tuple
    packed_uniform: bool
    consumed: int
    keys: dict


def generate_ascend(engine, out: torch.Tensor, distribution: str, *, mean: float = 0.0, stddev: float = 1.0):
    n = out.numel()
    if n == 0:
        return out
    state = engine._state
    if (
        state is None
        or engine.seed != engine._state_seed
        or engine.offset != engine._state_offset
        or state.device != out.device
    ):
        state = engine.ensure_state(out.device, backend="ascend")

    plan = engine._ascend_fast_plan
    if (
        plan is not None
        and type(mean) is float
        and type(stddev) is float
        and plan.config[0] == n
        and plan.config[1] == out.dtype
        and plan.config[2] == out.device
        and plan.config[3] == distribution
        and plan.config[4] == engine.nstreams
        and plan.config[5] is mean
        and plan.config[6] is stddev
    ):
        if engine._ascend_normal64_window is not None:
            engine._ascend_normal64_window.sync_state()
        kernel_out = out.view(torch.int32) if plan.packed_uniform else out
        align = kernel_out.data_ptr() & 15
        key = plan.keys.get(align)
        if key is None:
            key = ("ascend_std", out.device, kernel_out.dtype, align, plan.config[:5], plan.mu_bits, plan.sigma_bits)
            plan.keys[align] = key
        plan.launcher.launch(
            plan.grid,
            (state, kernel_out, n, plan.mu_bits, plan.sigma_bits),
            plan.constants,
            _OPTIONS,
            specialization_key=key,
        )
        engine.offset += plan.consumed
        engine._state_offset = engine.offset
        return out

    kind = {"raw32": 0, "uniform": 1, "normal": 2, "lognormal": 3}[distribution]
    f64 = kind != 0 and out.dtype == torch.float64

    if f64 and kind >= 2:
        if type(mean) is float and type(stddev) is float and mean == 0.0 and stddev == 1.0:
            return _generate_soft64(engine, state, out, kind == 3)
        if engine._ascend_normal64_window is not None:
            engine._ascend_normal64_window.sync_state()
        from ._xorwow.api import generate as generate_fallback

        generate_fallback(
            state,
            n,
            distribution=distribution,
            dtype=out.dtype,
            mu=mean,
            sigma=stddev,
            out=out,
            backend="ascend",
        )
        rows, tail = divmod(n, 2 * engine.nstreams)
        pairs = rows * engine.nstreams + min(tail, engine.nstreams)
        engine.offset += 4 * pairs
        engine._state_offset = engine.offset
        return out

    if engine._ascend_normal64_window is not None:
        engine._ascend_normal64_window.sync_state()

    nstreams = engine.nstreams
    packed_uniform = f64 and kind == 1
    pair = 2 if kind >= 2 else 1
    if n <= 4096:
        block = 256
        rounds = 1
    else:
        block = 1024 if nstreams >= 1024 and nstreams % 1024 == 0 else 256
        rounds = 2 if kind in (0, 1) else 1
    use_aligned, use_index32, grid = _launch_geometry(n, nstreams, pair, block, rounds, True, True, packed_uniform)
    launcher, math_tag = _standard_ascend_launcher(kind >= 2, f64, packed_uniform)
    kernel_out = out.view(torch.int32) if packed_uniform else out
    mu_bits = _float_bits(mean, False)
    sigma_bits = _float_bits(stddev, False)
    constants = (
        nstreams,
        block,
        rounds,
        kind,
        f64,
        math_tag,
        True,
        use_aligned,
        use_index32,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        packed_uniform,
        False,
    )
    if kind >= 2:
        rows, tail = divmod(n, 2 * nstreams)
        pairs = rows * nstreams + min(tail, nstreams)
        consumed = 2 * pairs
    else:
        consumed = n * (2 if packed_uniform else 1)
    align = kernel_out.data_ptr() & 15
    config = (n, out.dtype, out.device, distribution, nstreams, mean, stddev)
    key = ("ascend_std", out.device, kernel_out.dtype, align, config[:5], mu_bits, sigma_bits)
    if type(mean) is float and type(stddev) is float:
        engine._ascend_fast_plan = _AscendFastPlan(
            config, launcher, grid, mu_bits, sigma_bits, constants, packed_uniform, consumed, {align: key}
        )
    launcher.launch(grid, (state, kernel_out, n, mu_bits, sigma_bits), constants, _OPTIONS, specialization_key=key)
    engine.offset += consumed
    engine._state_offset = engine.offset
    return out
