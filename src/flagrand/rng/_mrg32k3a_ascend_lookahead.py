"""Bounded standard FP64 lookahead with async output copy and lazy state sync.

Each window advances a stream at most once. Outputs copy directly via
aclrtMemcpyAsync, and consumed stream states commit before any external state
observation, stream switch, shape/distribution transition, or window boundary.
"""

from functools import lru_cache

import torch
import triton
import triton.language as tl

from flagrand.runtime.ascend_launcher import PreparedAscendLauncher
from flagrand.runtime.specialization import integer_specialization_key

PREFETCH_CALLS = 512
MAX_PAIRS = 131072
MAX_STREAMS = 131072
MAX_OUTPUTS = 16384
MAX_NORMAL32_OUTPUTS = 4098
MAX_UNIFORM_OUTPUTS = 8192
BLOCK = 256


@triton.jit(do_not_specialize=["PAIRS", "CURSOR"])
def commit_kernel(
    STATE,
    FUTURE,
    PAIRS,
    CURSOR,
    S: tl.constexpr,
    B: tl.constexpr,
):
    # Every selected physical state tile has one owner, including a wrap
    # through a partial final tile. Inactive streams retain their real state.
    pid = tl.program_id(0)
    tile = (CURSOR // B + pid) % tl.cdiv(S, B)
    stream = tile * B + tl.arange(0, B)
    delta = stream - CURSOR
    logical = tl.where(delta < 0, delta + S, delta)
    present = stream < S
    consumed = logical < PAIRS
    for row in tl.static_range(0, 6):
        original = tl.load(STATE + row * S + stream, present, other=0)
        future = tl.load(FUTURE + row * S + stream, present, other=0)
        value = tl.where(consumed, future, original)
        tl.store(STATE + row * S + stream, value, present)


class Normal64Window:
    def __init__(self, engine, out, distribution, calls, refill, launcher, tile_count, block):
        import torch_npu

        from flagrand.rng.mrg32k3a import Mrg32k3aGenerator

        from ._mtgp32_ascend_copy import copy_function

        self.library, self.copy = copy_function()
        self.n = out.numel()
        self.is_uniform = distribution == 1
        self.pairs = self.n if self.is_uniform else self.n // 2
        self.f64 = out.dtype == torch.float64
        self.words_per_pair = 2 if self.is_uniform else (4 if self.f64 else 2)
        self.distribution = distribution
        self.device = out.device
        self.device_index = out.device.index if out.device.index is not None else torch.npu.current_device()
        self.state = engine.ensure_state(out.device)
        self.seed = engine.seed
        self.streams = engine.nstreams
        self.initial_cursor = engine._cursor
        self.expected_offset = engine.offset
        self.expected_cursor = engine._cursor
        self.calls = min(calls, PREFETCH_CALLS, self.streams // self.pairs, MAX_PAIRS // self.pairs)
        self.position = 0
        self.synced_position = 0
        self.block = block
        self.tile_count = tile_count

        # offset is a raw-word count, not a snapshot of mixed-call interleaving.
        # Clone the actual state and copy its cursor explicitly before prefill.
        temporary = Mrg32k3aGenerator(seed=engine.seed, offset=engine.offset, nstreams=self.streams)
        temporary._raw_state = self.state.clone()
        temporary._state_seed = engine._state_seed
        temporary._state_offset = engine._state_offset
        temporary._cursor = engine._cursor
        values = torch.empty(self.calls * self.n, dtype=out.dtype, device=out.device)
        refill(temporary, values, distribution)
        self.future = temporary._raw_state
        self.values = values
        self.values_ptr = values.data_ptr()
        self.copy_bytes = self.n * values.element_size()
        self.launcher = launcher
        self.constants = (self.streams, block)
        self.options = (4, False, False)
        self.signatures = (
            (self.state.dtype, self.state.data_ptr() % 16),
            (self.future.dtype, self.future.data_ptr() % 16),
        )
        self.torch_stream = torch.npu.current_stream(out.device)
        self.read_stream = torch_npu._C._npu_getCurrentRawStream
        self.handle = self.read_stream(self.device_index)
        self.state.record_stream(self.torch_stream)
        self.future.record_stream(self.torch_stream)
        self.values.record_stream(self.torch_stream)

    def sync_state(self) -> None:
        if self.position <= self.synced_position:
            return
        consumed_pairs = (self.position - self.synced_position) * self.pairs
        cursor = (self.initial_cursor + self.synced_position * self.pairs) % self.streams
        grid = (self.tile_count(self.streams, cursor, consumed_pairs, self.block),)
        key = (
            "mrg_window_sync",
            self.device,
            self.signatures,
            self.constants,
            integer_specialization_key(consumed_pairs),
            integer_specialization_key(cursor),
        )
        self.launcher.launch(
            grid,
            (self.state, self.future, consumed_pairs, cursor),
            self.constants,
            self.options,
            specialization_key=key,
        )
        self.synced_position = self.position

    def try_match_stream(self, engine, out, distribution):
        if not (
            self.position < self.calls
            and self.n == out.numel()
            and self.f64 == (out.dtype == torch.float64)
            and self.distribution == distribution
            and self.device == out.device
            and out.is_contiguous()
            and self.state is engine._raw_state
            and self.seed == engine.seed == engine._state_seed
            and self.streams == engine.nstreams
            and self.expected_offset == engine.offset == engine._state_offset
            and self.expected_cursor == engine._cursor
        ):
            return None
        handle = self.read_stream(self.device_index)
        return handle if handle == self.handle else None

    def commit(self, engine, out, handle):
        src_ptr = self.values_ptr + self.position * self.copy_bytes
        status = self.copy(out.data_ptr(), self.copy_bytes, src_ptr, self.copy_bytes, 3, handle)
        if status:
            raise RuntimeError(f"aclrtMemcpyAsync returned {status}")
        out.record_stream(self.torch_stream)
        self.position += 1
        self.expected_offset += self.words_per_pair * self.pairs
        self.expected_cursor = (self.expected_cursor + self.pairs) % self.streams
        engine.offset = self.expected_offset
        engine._state_offset = self.expected_offset
        engine._cursor = self.expected_cursor
        if not self.is_uniform:
            engine._normal_has_spare[self.f64] = False
        if self.position == self.calls:
            self.sync_state()
        return out


@lru_cache(maxsize=1)
def lookahead_launcher():
    from ._mrg32k3a_ascend_launcher import create_entry_factory
    from ._mrg32k3a_ascend_stream import create_driver_view

    launcher = PreparedAscendLauncher(
        commit_kernel,
        constexpr_names=("S", "B"),
        option_names=("num_warps", "enable_fp_fusion", "sync_solver"),
        entry_factory=create_entry_factory(),
    )
    launcher.driver = create_driver_view(launcher.driver)
    return launcher
