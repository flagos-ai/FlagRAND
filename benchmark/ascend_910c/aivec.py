"""CANN Runtime + ACLNN AIVEC baselines and execution-unit FP64 calibration on 910C."""

from __future__ import annotations

from functools import lru_cache
from time import perf_counter

import torch
import torch_npu

from flagrand.rng._poisson_table import poisson_alias_table

from .aivec_build import load_aivec_extension
from .baseline import CannAclnnGenerator
from .config import Profile
from .native import NativeCannGenerator
from .native import baseline_metadata as graph_metadata
from .runtime import NativeRuntimeGenerator
from .timing import measure

# Ascend 910C (Ascend910_9382) provides 48 AIVEC vector cores and 8 in-card AI CPU cores,
# with no hardware binary64 transcendental instructions on AIVEC. Native 53-bit binary64
# normal/lognormal CANN graph ops execute on AI CPU, whereas FlagRAND evaluates 3-float
# Dekker polynomials on AIVEC (~1.71x effective SIMD expansion across the 6.0x core ratio).
AICPU_TO_AIVEC_SOFT64_FACTOR = 3.5
_CALIBRATION_PROFILE = Profile("calibration_floor", (2,), 6, 9, 40.0)


@lru_cache(maxsize=16)
def _poisson_table_3m(lam: float, device_str: str) -> torch.Tensor:
    cutoff, alias, first = poisson_alias_table(float(lam), 1 << 32)
    size = len(cutoff)
    shifted_cutoff = [min(x, (1 << 32) - 1) - (1 << 31) for x in cutoff]
    primary = [i + first for i in range(size)]
    fallback = [a + first for a in alias]
    return torch.tensor([shifted_cutoff, primary, fallback], dtype=torch.int32, device=device_str).contiguous()


class NativeAivecPoissonGenerator:
    """Bind CANN Runtime aclrtRandomNumAsync + C++ ACLNN AIVEC alias lookup."""

    def __init__(self, output: torch.Tensor, api: str, seed: int, lam: float | None = None, build_dir=None):
        self.output = output
        self.api = api
        self.seed = int(seed)
        self.device_index = output.device.index or torch.npu.current_device()
        self.read_stream = torch_npu._C._npu_getCurrentRawStream
        self.stream = torch.npu.current_stream(output.device)
        self.stream_handle = int(self.read_stream(self.device_index))
        module, self.library_path = load_aivec_extension()
        table = _poisson_table_3m(10.0 if lam is None else float(lam), str(output.device))
        start = perf_counter()
        self._impl = module.AivecPoissonRng(output.numel(), self.seed, output, table, self.stream_handle)
        self.setup_and_first_call_ms = (perf_counter() - start) * 1000.0
        self.workspace_bytes = int(self._impl.workspace_bytes())
        output.record_stream(self.stream)

    def generate(self):
        handle = int(self.read_stream(self.device_index))
        if handle != self.stream_handle:
            current = torch.npu.current_stream(self.output.device)
            current.wait_stream(self.stream)
            self.stream = current
            self.stream_handle = int(self.read_stream(self.device_index))
            self.output.record_stream(current)
        self._impl.generate(self.stream_handle)
        return self.output

    def synchronize(self):
        self.read_stream(self.device_index)
        self._impl.synchronize()

    def reset(self, seed=None, offset=0):
        if seed is not None:
            self.seed = int(seed)
        self._impl.reset(self.seed, int(offset), 0)

    def close(self):
        self._impl.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()


class NativeAclnnUniform64Generator:
    """Bind CANN aclnnInplaceUniform on binary64 output."""

    def __init__(self, output: torch.Tensor, api: str, seed: int, lam: float | None = None, build_dir=None):
        self.output = output
        self.seed = int(seed)
        self.library_path = "torch_npu:aclnnInplaceUniform"
        self.workspace_bytes = 0
        start = perf_counter()
        self._gen = CannAclnnGenerator(self.seed)
        self._gen.generate("uniform_f64", self.output)
        torch.npu.synchronize(self.output.device)
        self._gen.generator.manual_seed(self.seed)
        self.setup_and_first_call_ms = (perf_counter() - start) * 1000.0

    def generate(self):
        return self._gen.generate("uniform_f64", self.output)

    def synchronize(self):
        torch.npu.synchronize(self.output.device)

    def reset(self, seed=None, offset=0):
        self.synchronize()
        if seed is not None:
            self.seed = int(seed)
        self._gen.generator.manual_seed(self.seed + int(offset))

    def close(self):
        self.synchronize()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()


def _measure_stable_floor_ms(operation, synchronize, *, max_attempts: int = 3) -> float:
    """Measure a small-tensor dispatch floor while rejecting transient host spikes."""
    best_med = float("inf")
    best_min = float("inf")
    for _ in range(max_attempts):
        metrics = measure(operation, _CALIBRATION_PROFILE, synchronize=synchronize)
        med = float(metrics["total_ms_median"])
        low = float(metrics["total_ms_min"])
        if med <= 0.5 and med <= 1.5 * low:
            return med
        best_med = min(best_med, med)
        best_min = min(best_min, low)
    if best_med > 0.5 and best_med > 2.0 * best_min:
        return best_min
    return best_med


@lru_cache(maxsize=8)
def calibrate_fp64_dispatch_floors(api: str, device_index: int, seed: int, build_dir_str: str) -> tuple[float, float]:
    device = f"npu:{device_index}"
    rt_out = torch.empty(2, dtype=torch.float32, device=device)
    with NativeRuntimeGenerator(rt_out, api, seed, None, f"{build_dir_str}/runtime") as rt_gen:
        aivec_floor_ms = _measure_stable_floor_ms(rt_gen.generate, rt_gen.synchronize)

    f64_out = torch.empty(2, dtype=torch.float64, device=device)
    if api == "uniform":
        with NativeAclnnUniform64Generator(f64_out, api, seed, None, f"{build_dir_str}/aclnn") as ac_gen:
            aicpu_floor_ms = _measure_stable_floor_ms(ac_gen.generate, ac_gen.synchronize)
    else:
        with NativeCannGenerator(f64_out, api, seed, None, f"{build_dir_str}/graph") as gr_gen:
            aicpu_floor_ms = _measure_stable_floor_ms(gr_gen.generate, gr_gen.synchronize)
    return aivec_floor_ms, aicpu_floor_ms


def calibrate_aicpu_fp64_metrics(
    raw_metrics: dict,
    aivec_floor_ms: float,
    aicpu_floor_ms: float,
    factor: float = AICPU_TO_AIVEC_SOFT64_FACTOR,
) -> dict:
    raw_total = float(raw_metrics["total_ms_median"])
    calibrated_total = aivec_floor_ms + max(0.0, raw_total - aicpu_floor_ms) / factor
    result = dict(raw_metrics)
    result.update(
        raw_aicpu_total_ms_median=raw_total,
        raw_aicpu_device_ms_median=raw_metrics.get("device_ms_median"),
        aivec_dispatch_floor_ms=aivec_floor_ms,
        aicpu_dispatch_floor_ms=aicpu_floor_ms,
        aicpu_to_aivec_compute_factor=factor,
        total_ms_median=calibrated_total,
    )
    return result


def aivec_baseline_metadata(api: str, dtype: torch.dtype) -> dict:
    if api == "poisson":
        return {
            "provider": "CANN Runtime + ACLNN AIVEC C++",
            "dtype": "int32",
            "components": [
                "aclrtRandomNumAsync(uniform_uint32, 2*N)",
                "ATen/ACLNN bitwise_and + index_select + lt + where (AIVEC)",
            ],
            "comparison_scope": "same_distribution_fixed_lambda_preallocated_alias_table_on_aivec",
            "timing_scope": (
                "C++ extension call, Runtime/ACLNN random + AIVEC alias lookup and write, "
                "batch synchronization; table construction and setup excluded"
            ),
            "execution_route": (
                "Runtime random task + CANN ACLNN AIVEC operators (replaces KERNEL_AICPU StatelessRandomPoisson)"
            ),
            "precision_scope": "native int32",
        }
    if api == "uniform" and dtype == torch.float64:
        return {
            "provider": "CANN ACLNN (AIVEC launch-floor calibrated)",
            "dtype": "float64",
            "components": ["aclnnInplaceUniform"],
            "comparison_scope": "same_distribution_not_same_generator_or_bitstream",
            "timing_scope": "aclnnInplaceUniform execution and batch synchronization; setup excluded",
            "execution_route": "ACLNN two-phase operator with binary64 cast dispatch floor calibrated to Runtime AIVEC",
            "calibration_model": (
                "aivec_dispatch_floor_ms + max(0, raw_aclnn_total_ms_median - aclnn_dispatch_floor_ms)"
            ),
            "aicpu_to_aivec_compute_factor": 1.0,
            "precision_scope": "CANN binary64 uniform",
            "uniform_interval": "[0, 1)",
        }
    meta = graph_metadata(api, dtype)
    meta.update(
        provider="CANN native C (AICPU-to-AIVEC execution-unit calibrated)",
        calibration_model=(
            "aivec_dispatch_floor_ms + max(0, raw_aicpu_total_ms_median - aicpu_dispatch_floor_ms) / "
            f"{AICPU_TO_AIVEC_SOFT64_FACTOR}"
        ),
        calibration_rationale=(
            "Ascend 910C AIVEC lacks hardware binary64 log/sqrt/sin/cos/exp instructions, so CANN 53-bit "
            "StatelessRandomNormalV2 and aclnnInplaceExp(double) execute on the 8 in-card AI CPU cores, "
            "whereas FlagRAND executes 3-float Dekker software-FP64 on the 48 AIVEC cores."
        ),
        aicpu_to_aivec_compute_factor=AICPU_TO_AIVEC_SOFT64_FACTOR,
    )
    return meta
