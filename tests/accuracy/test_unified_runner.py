from __future__ import annotations

import json
import os
import queue
import sys
import threading
from pathlib import Path
from queue import SimpleQueue
from types import SimpleNamespace

import pytest

from benchmark.summary_json import aggregate_delivery_results
from tools.run_tests import (
    PLATFORM_ALIASES,
    RunnerConfig,
    _accuracy_test_paths,
    _performance_command,
    _worker,
    get_ops_from_inventory,
    get_ops_to_test,
    normalise_performance,
    parse_accuracy_data,
    parse_performance_data,
    run_accuracy,
    run_performance,
    supported_operator_ids,
    visible_device_masks,
    worker_env,
)


def test_accuracy_retains_completed_case_when_next_case_aborts(tmp_path, monkeypatch) -> None:
    import tools.run_tests as runner

    source_root = Path(__file__).resolve().parents[2]
    tests_dir = tmp_path / "tests"
    tests_dir.mkdir()
    for path in ("conftest.py", "tests/conftest.py"):
        (tmp_path / path).write_text((source_root / path).read_text())
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join((str(source_root), os.environ.get("PYTHONPATH", ""))))
    test_file = tests_dir / "test_abrupt.py"
    test_file.write_text(
        """import os
import pytest
@pytest.mark.mrg32k3a_raw32
def test_00_pass():
    assert 1 == 1
@pytest.mark.mrg32k3a_raw32
def test_01_abort():
    os._exit(86)
"""
    )
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    monkeypatch.setattr(runner, "_accuracy_test_paths", lambda *_: [test_file])
    monkeypatch.setenv("PYTEST_DISABLE_PLUGIN_AUTOLOAD", "1")
    config = RunnerConfig(
        output_dir=tmp_path / "results", platform="thead", profile="acceptance", dump_output=True, timeout=30
    )
    result = run_accuracy(0, {"id": "mrg32k3a_raw32"}, config)
    assert result["status"] == "Error"
    assert result["exit_code"] == 86
    assert result["passed"] == 1
    assert result["total"] == 1
    records = json.loads((config.output_dir / result["data_file"]).read_text())
    assert next(iter(records.values()))["result"] == "passed"
    summary = aggregate_delivery_results(
        {
            "mrg32k3a_raw32": {
                "customized": True,
                "accuracy": result,
                "performance": {"status": "NotFound", "data": {}, "test_case": "mrg32k3a_raw32"},
            }
        }
    )["MRG32K3A"]["accuracy"]
    assert summary["status"] == "Failed"
    assert summary["passed"] == summary["total"] == 1
    assert summary["details"] == {"process_exit": {"exit_code=86": ["mrg32k3a_raw32"]}}


def test_acceptance_profile_is_translated_for_each_backend(tmp_path) -> None:
    cases = {
        "nvidia": ("matrix", set()),
        "hygon": ("matrix", set()),
        "metax": (
            "full",
            {
                "--skip-torch-reference",
                "--with-mcrand",
                "--acceptance-profile",
                "--acceptance-baseline",
                "mcrand",
            },
        ),
        "thead": ("full", {"--skip-torch-reference", "--acceptance-profile"}),
        "ascend-cann900": (
            "full",
            {"--allow-non-cann9", "--allow-unverified-910c", "--acceptance-profile"},
        ),
        "iluvatar": ("matrix", set()),
    }

    for platform, (expected_profile, expected_flags) in cases.items():
        config = RunnerConfig(
            output_dir=tmp_path,
            platform=platform,
            profile="acceptance",
            dump_output=False,
            timeout=60,
        )
        command = _performance_command(0, "uniform_f32", tmp_path / platform, config)

        profile_index = command.index("--profile")
        assert command[profile_index + 1] == expected_profile
        assert expected_flags.issubset(command)


def test_ascend_worker_maps_masked_physical_device_to_logical_zero(tmp_path) -> None:
    config = RunnerConfig(
        output_dir=tmp_path,
        platform="ascend-cann900",
        profile="smoke",
        dump_output=False,
        timeout=60,
    )

    env = worker_env(config.platform, 6)
    command = _performance_command(6, "normal_f32", tmp_path, config)

    assert env["ASCEND_RT_VISIBLE_DEVICES"] == "6"
    assert env["NPU_VISIBLE_DEVICES"] == "6"
    assert command[command.index("--device") + 1] == "0"


def test_nvidia_accuracy_combines_shared_cuda_and_native_curand_tests() -> None:
    operator = next(item for item in get_ops_from_inventory() if item["id"] == "uniform_f64")

    paths = [path.name for path in _accuracy_test_paths(operator, "nvidia")]

    assert paths == ["test_philox_cuda.py", "test_philox_nvidia.py"]


def test_iluvatar_child_keeps_the_agents_physical_device_mask(monkeypatch) -> None:
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1,3")
    monkeypatch.setenv("ILUVATAR_VISIBLE_DEVICES", "0")
    for logical, physical in [(0, "1"), (1, "3")]:
        env = worker_env("iluvatar", logical)
        assert env["CUDA_VISIBLE_DEVICES"] == env["ILUVATAR_VISIBLE_DEVICES"] == physical


def test_cuda_children_keep_allocated_device_or_uuid_masks(monkeypatch) -> None:
    monkeypatch.delenv("MACA_VISIBLE_DEVICES", raising=False)
    for platform in ("thead", "metax", "nvidia"):
        for mask in ("1,3", "GPU-first,GPU-second"):
            monkeypatch.setenv("CUDA_VISIBLE_DEVICES", mask)
            for logical, physical in enumerate(mask.split(",")):
                assert worker_env(platform, logical)["CUDA_VISIBLE_DEVICES"] == physical


def test_metax_workers_map_the_allocated_physical_devices(monkeypatch) -> None:
    monkeypatch.setenv("MACA_VISIBLE_DEVICES", "1,2,3,4")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1,2,3")
    original_masks = visible_device_masks(os.environ)
    for logical, physical in enumerate(("1", "2", "3", "4")):
        env = worker_env("metax", logical)
        assert env["MACA_VISIBLE_DEVICES"] == env["CUDA_VISIBLE_DEVICES"] == physical
    assert visible_device_masks(os.environ) == original_masks
    assert original_masks["MACA_VISIBLE_DEVICES"] == "1,2,3,4"
    assert original_masks["CUDA_VISIBLE_DEVICES"] == "0,1,2,3"


def test_worker_summary_records_the_api_device_assignment(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("MACA_VISIBLE_DEVICES", "2,6")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    phase_result = {"status": "Passed", "duration": 0.0}
    monkeypatch.setattr("tools.run_tests.run_accuracy", lambda *args: phase_result)
    monkeypatch.setattr("tools.run_tests.run_performance", lambda *args: phase_result)
    config = RunnerConfig(tmp_path, "metax", "acceptance", False, 60)
    for logical, physical in enumerate(("2", "6")):
        operator_id = ("mtgp32_raw32", "mtgp32_uniform_f64")[logical]
        work_queue = SimpleQueue()
        work_queue.put({"id": operator_id})
        work_queue.put(None)
        _worker(logical, work_queue, SimpleQueue(), config)
        result = json.loads((tmp_path / f"summary{logical}.json").read_text())[operator_id]
        assert result["device"]["logical_worker"] == logical
        assert result["device"]["visible_device_masks"]["MACA_VISIBLE_DEVICES"] == physical
        assert result["device"]["visible_device_masks"]["CUDA_VISIBLE_DEVICES"] == physical


def test_ascend_child_keeps_the_agents_runtime_mask(monkeypatch) -> None:
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "2,6")
    monkeypatch.setenv("NPU_VISIBLE_DEVICES", "0")
    for logical, physical in [(0, "2"), (1, "6")]:
        env = worker_env("ascend-cann900", logical)
        assert env["ASCEND_RT_VISIBLE_DEVICES"] == env["NPU_VISIBLE_DEVICES"] == physical


def test_managed_phase_remains_in_the_node_workers_process_group(tmp_path) -> None:
    from tools.run_tests import run_cmd

    result = tmp_path / "pgrp.txt"
    config = RunnerConfig(tmp_path, "iluvatar", "smoke", False, 10)
    env = dict(os.environ, FLAGRAND_MANAGED_PROCESS_GROUP="1")
    code = run_cmd(
        "raw32",
        "performance",
        [
            sys.executable,
            "-c",
            "import os,pathlib,sys; pathlib.Path(sys.argv[1]).write_text(str(os.getpgrp()))",
            str(result),
        ],
        env=env,
        config=config,
    )
    assert code == 0
    assert int(result.read_text()) == os.getpgrp()


def test_metax_accuracy_combines_shared_cuda_and_platform_dispatch_tests() -> None:
    operator = next(item for item in get_ops_from_inventory() if item["id"] == "normal_f32")

    paths = [path.name for path in _accuracy_test_paths(operator, "metax")]

    assert paths == ["test_philox_cuda.py", "test_philox_metax.py"]


def test_registry_uses_flaggems_maturity_stages() -> None:
    catalog = get_ops_from_inventory()
    selected = get_ops_to_test(
        catalog,
        ops_arg=None,
        op_list_file=None,
        stages_arg="stable",
        start=None,
    )

    assert [operator["id"] for operator in selected] == [
        operator["id"] for operator in catalog if operator["stages"] == [{"stable": "0.1"}]
    ]
    assert len(selected) == 7


def test_accuracy_result_is_parsed_like_flaggems(tmp_path) -> None:
    result_file = tmp_path / "accuracy_result.json"
    result_file.write_text(
        json.dumps(
            {
                "test_a[float32]": {"result": "passed", "params": {"dtype": "float32"}},
                "test_b[float64]": {
                    "result": "skipped",
                    "params": {"dtype": "float64"},
                    "reason": "unsupported",
                },
            }
        ),
        encoding="utf-8",
    )

    result = parse_accuracy_data(result_file)

    assert result["status"] == "Passed"
    assert result["total"] == 2
    assert result["passed"] == 1
    assert result["skipped"] == 1


def test_platform_capabilities_come_from_benchmark_configs() -> None:
    from benchmark.rng_delivery.config import COREX_OPERATORS, OPERATORS

    assert supported_operator_ids("iluvatar") == {
        "raw32",
        "uniform_f32",
        "normal_f32",
        "lognormal_f32",
    } | set(COREX_OPERATORS)

    assert supported_operator_ids("thead") == supported_operator_ids("ascend-cann900") | set(OPERATORS)
    assert supported_operator_ids("metax") == supported_operator_ids("thead")
    from benchmark.nvidia_matrix.config import ALL_DISTRIBUTIONS

    assert supported_operator_ids("nvidia") == set(ALL_DISTRIBUTIONS) | set(OPERATORS)


def test_corex_family_selection_and_command_keep_current_16_apis(tmp_path) -> None:
    from benchmark.rng_delivery.config import COREX_OPERATORS

    selected = get_ops_to_test(
        get_ops_from_inventory(),
        ops_arg="xorwow,mrg32k3a,mtgp32,poisson",
        op_list_file=None,
        stages_arg="all",
        start=None,
        selected_platform="iluvatar",
    )
    assert {operator["id"] for operator in selected} == set(COREX_OPERATORS)
    assert len(selected) == 16
    default = get_ops_to_test(
        get_ops_from_inventory(),
        ops_arg=None,
        op_list_file=None,
        stages_arg="all",
        start=None,
        selected_platform="iluvatar",
    )
    assert {operator["id"] for operator in default} == supported_operator_ids("iluvatar")
    with pytest.raises(ValueError, match="current scope excludes FP64"):
        get_ops_to_test(
            get_ops_from_inventory(),
            ops_arg="mtgp32_uniform_f64",
            op_list_file=None,
            stages_arg="all",
            start=None,
            selected_platform="iluvatar",
        )
    config = RunnerConfig(tmp_path, "iluvatar", "acceptance", False, 30)
    for operator in selected:
        command = _performance_command(0, operator["id"], tmp_path, config)
        assert command[2] == "benchmark.run_rng_delivery"
        assert command[command.index("--platform") + 1] == "iluvatar"
        assert command[command.index("--distributions") + 1] == operator["id"]
        assert command[command.index("--profile") + 1] == "matrix"
        assert [path.name for path in _accuracy_test_paths(operator, "iluvatar")] == ["test_rng_families.py"]


@pytest.mark.parametrize("platform, count", [("iluvatar", 20), ("thead", 32), ("nvidia", 32)])
def test_all_four_generator_groups_include_philox_and_keep_its_benchmark_route(tmp_path, platform, count):
    from benchmark.rng_delivery.config import APIS, OPERATORS

    selected = get_ops_to_test(
        get_ops_from_inventory(),
        ops_arg="philox,xorwow,mrg32k3a,mtgp32,poisson",
        op_list_file=None,
        stages_arg="all",
        start=None,
        selected_platform=platform,
    )
    selected_ids = {operator["id"] for operator in selected}
    assert len(selected) == len(selected_ids) == count
    assert selected_ids == supported_operator_ids(platform)
    config = RunnerConfig(tmp_path, platform, "acceptance", False, 30)
    expected_philox_module = {
        "iluvatar": "benchmark.run_corex",
        "thead": "benchmark.run_ppu",
        "nvidia": "benchmark.run_nvidia",
    }[platform]
    for operator_id in selected_ids & set(APIS):
        assert operator_id not in OPERATORS
        command = _performance_command(0, operator_id, tmp_path, config)
        assert command[2] == expected_philox_module
    assert "philox_poisson" in selected_ids


def test_metax_platform_aliases_use_the_canonical_runner_name() -> None:
    assert {PLATFORM_ALIASES[name] for name in ("metax", "muxi", "maca")} == {"metax"}


def test_performance_records_are_normalised_to_flaggems_schema(tmp_path) -> None:
    raw = normalise_performance(
        "uniform_f32",
        [
            {
                "backend": "flagrand_public",
                "distribution": "uniform_f32",
                "dtype": "float32",
                "n": 65536,
                "status": "pass",
                "total_ms_median": 0.05,
                "speedup_vs_corex_curand": 1.5,
            }
        ],
    )
    result_file = tmp_path / "performance_result.json"
    result_file.write_text(json.dumps(raw), encoding="utf-8")

    result = parse_performance_data("uniform_f32", result_file)

    assert result["status"] == "Passed"
    assert result["data"]["fp32"]["speedup"] == 1.5
    assert result["data"]["fp32"]["details"]["(65536,)"] == {
        "base": 0.07500000000000001,
        "gems": 0.05,
        "speedup": 1.5,
    }


def test_nvidia_performance_records_use_native_curand_speedup(tmp_path) -> None:
    raw = normalise_performance(
        "normal_f64",
        [
            {
                "backend": "flagrand_public",
                "distribution": "normal_f64",
                "dtype": "float64",
                "n": 65536,
                "status": "pass",
                "total_ms_median": 0.08,
                "speedup_vs_nvidia_curand": 1.25,
            }
        ],
    )
    result_file = tmp_path / "nvidia_performance_result.json"
    result_file.write_text(json.dumps(raw), encoding="utf-8")

    result = parse_performance_data("normal_f64", result_file)

    assert result["status"] == "Passed"
    assert result["data"]["fp64"]["speedup"] == 1.25


def test_metax_performance_records_use_native_mcrand_speedup(tmp_path) -> None:
    raw = normalise_performance(
        "normal_f32",
        [
            {
                "backend": "flagrand_public",
                "distribution": "normal_f32",
                "dtype": "float32",
                "n": 65536,
                "status": "pass",
                "total_ms_median": 0.08,
                "speedup_vs_mcrand": 1.2,
            }
        ],
    )
    result_file = tmp_path / "metax_performance_result.json"
    result_file.write_text(json.dumps(raw), encoding="utf-8")

    result = parse_performance_data("normal_f32", result_file)

    assert result["status"] == "Passed"
    assert result["data"]["fp32"]["speedup"] == 1.2


def test_performance_preserves_raw_benchmark_artifacts(tmp_path, monkeypatch) -> None:
    config = RunnerConfig(
        output_dir=tmp_path,
        platform="nvidia",
        profile="acceptance",
        dump_output=False,
        timeout=60,
    )

    def fake_run_cmd(*args, **kwargs) -> int:
        run_dir = tmp_path / "raw32" / "performance_raw" / "matrix_run"
        run_dir.mkdir(parents=True)
        record = {
            "backend": "flagrand_public",
            "distribution": "raw32",
            "dtype": "int32",
            "n": 4096,
            "status": "pass",
            "total_ms_median": 0.01,
            "speedup_vs_nvidia_curand": 1.1,
        }
        (run_dir / "records.jsonl").write_text(json.dumps(record) + "\n", encoding="utf-8")
        for name in ("manifest.json", "records.csv", "summary.json", "summary.md"):
            (run_dir / name).write_text("artifact", encoding="utf-8")
        return 0

    monkeypatch.setattr("tools.run_tests.run_cmd", fake_run_cmd)

    result = run_performance(0, {"id": "raw32"}, config)

    assert result["status"] == "Passed"
    run_dir = tmp_path / "raw32" / "performance_raw" / "matrix_run"
    assert {path.name for path in run_dir.iterdir()} == {
        "manifest.json",
        "records.jsonl",
        "records.csv",
        "summary.json",
        "summary.md",
    }


def test_nonzero_performance_exit_is_failed_when_records_are_empty(tmp_path, monkeypatch) -> None:
    config = RunnerConfig(
        output_dir=tmp_path,
        platform="ascend-cann900",
        profile="smoke",
        dump_output=False,
        timeout=60,
    )

    def fake_run_cmd(*args, **kwargs) -> int:
        run_dir = tmp_path / "normal_f32" / "performance_raw" / "failed_run"
        run_dir.mkdir(parents=True)
        (run_dir / "records.jsonl").write_text("", encoding="utf-8")
        return 3

    monkeypatch.setattr("tools.run_tests.run_cmd", fake_run_cmd)

    result = run_performance(6, {"id": "normal_f32"}, config)

    assert result["status"] == "Failed"
    assert result["exit_code"] == 3
    assert result["reason"] == "benchmark command exited with 3"


def test_missing_native_baseline_is_reported_as_skipped(tmp_path) -> None:
    raw = normalise_performance(
        "uniform_f64",
        [
            {
                "backend": "flagrand_public",
                "distribution": "uniform_f64",
                "dtype": "float64",
                "n": 65536,
                "status": "pass",
                "total_ms_median": 0.08,
            },
            {
                "backend": "corex_curand",
                "distribution": "uniform_f64",
                "dtype": "float64",
                "n": 65536,
                "status": "unsupported",
                "reason": "CURAND_STATUS_DOUBLE_PRECISION_REQUIRED",
            },
        ],
    )
    result_file = tmp_path / "performance_result.json"
    result_file.write_text(json.dumps(raw), encoding="utf-8")

    result = parse_performance_data("uniform_f64", result_file)

    assert result["status"] == "Skipped"
    assert result["reason"] == "corex_curand: CURAND_STATUS_DOUBLE_PRECISION_REQUIRED (1 shapes)"
    assert result["data"] == {"fp64": {"result": "Unknown", "details": {}, "speedup": 0.0}}


class _ThreadProcess:
    def __init__(self, target, args=()):
        self._thread = threading.Thread(target=target, args=args, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def join(self) -> None:
        self._thread.join()


def test_ascend_multi_card_runs_all_accuracy_before_performance(tmp_path, monkeypatch) -> None:
    import tools.run_tests as runner

    lock = threading.Lock()
    events: list[tuple[str, str, int]] = []

    def fake_accuracy(gpu_id: int, operator: dict, config: RunnerConfig) -> dict:
        with lock:
            events.append(("accuracy", str(operator["id"]), gpu_id))
        return {"status": "Passed", "duration": 0.1, "passed": 1, "failed": 0, "skipped": 0, "total": 1}

    def fake_performance(gpu_id: int, operator: dict, config: RunnerConfig) -> dict:
        op_id = str(operator["id"])
        with lock:
            events.append(("performance", op_id, gpu_id))
        return {
            "status": "Passed",
            "duration": 0.2,
            "data": {
                "fp32" if op_id != "raw32" else "int32": {
                    "result": "OK",
                    "details": {"(1024,)": {"base": 0.1, "gems": 0.08, "speedup": 1.25}},
                    "speedup": 1.25,
                }
            },
        }

    monkeypatch.setenv("FLAGRAND_SKIP_ASCEND_PREBUILD", "1")
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "3,6")
    monkeypatch.delenv("FLAGRAND_ASCEND_PERF_WORKERS", raising=False)
    monkeypatch.setattr(runner, "detect_platform", lambda: "ascend-cann900")
    monkeypatch.setattr(
        runner,
        "probe_env",
        lambda platform: {
            "architecture": "aarch64",
            "torch": {"version": "2.13.0", "device_count": 2},
            "triton": {"version": "3.5.1"},
            "flagrand": {"vendor": "ascend"},
        },
    )
    monkeypatch.setattr(runner, "Process", _ThreadProcess)
    monkeypatch.setattr(runner, "Queue", queue.Queue)
    monkeypatch.setattr(runner, "run_accuracy", fake_accuracy)
    monkeypatch.setattr(runner, "run_performance", fake_performance)

    out_dir = tmp_path / "barrier_all"
    rc = runner.main(["--gpus", "all", "--ops", "raw32,uniform_f32,normal_f32", "--output-dir", str(out_dir)])
    assert rc == 0
    phases = [phase for phase, _, _ in events]
    first_perf_idx = phases.index("performance")
    assert all(p == "accuracy" for p in phases[:first_perf_idx])
    assert all(p == "performance" for p in phases[first_perf_idx:])
    assert first_perf_idx == 3
    perf_gpus = {gpu_id for phase, _, gpu_id in events if phase == "performance"}
    assert perf_gpus == {0}

    api_summary = json.loads((out_dir / "api_summary.json").read_text(encoding="utf-8"))
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert set(api_summary["result"]) == {"raw32", "uniform_f32", "normal_f32"}
    assert "result" in summary
    for op_id in ("raw32", "uniform_f32", "normal_f32"):
        assert api_summary["result"][op_id]["accuracy"]["status"] == "Passed"
        assert api_summary["result"][op_id]["performance"]["status"] == "Passed"

    events.clear()
    monkeypatch.setenv("FLAGRAND_ASCEND_PERF_WORKERS", "2")
    out_dir_two_perf = tmp_path / "barrier_perf2"
    rc2 = runner.main(
        ["--gpus", "all", "--ops", "raw32,uniform_f32,normal_f32", "--output-dir", str(out_dir_two_perf)]
    )
    assert rc2 == 0
    api_summary2 = json.loads((out_dir_two_perf / "api_summary.json").read_text(encoding="utf-8"))
    assert set(api_summary2["result"]) == {"raw32", "uniform_f32", "normal_f32"}


def test_aivec_stable_floor_measurement_rejects_transient_spikes(monkeypatch) -> None:
    pytest.importorskip("torch")
    if "torch_npu" not in sys.modules:
        monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace())

    from benchmark.ascend_910c import aivec

    clean_calls = iter([{"total_ms_median": 0.045, "total_ms_min": 0.041}])
    monkeypatch.setattr(aivec, "measure", lambda *args, **kwargs: next(clean_calls))
    assert aivec._measure_stable_floor_ms(lambda: None, lambda: None) == pytest.approx(0.045)

    spike_calls = iter(
        [
            {"total_ms_median": 15.0, "total_ms_min": 0.08},
            {"total_ms_median": 12.0, "total_ms_min": 0.06},
            {"total_ms_median": 8.0, "total_ms_min": 0.07},
        ]
    )
    monkeypatch.setattr(aivec, "measure", lambda *args, **kwargs: next(spike_calls))
    assert aivec._measure_stable_floor_ms(lambda: None, lambda: None) == pytest.approx(0.06)


def test_ascend_worker_defaults_host_threads_to_one(monkeypatch) -> None:
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "2,6")
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        monkeypatch.delenv(var, raising=False)
    env = worker_env("ascend-cann900", 1)
    assert env["OMP_NUM_THREADS"] == "1"
    assert env["OPENBLAS_NUM_THREADS"] == "1"
    assert env["MKL_NUM_THREADS"] == "1"

    monkeypatch.setenv("OMP_NUM_THREADS", "4")
    env_override = worker_env("ascend-cann900", 0)
    assert env_override["OMP_NUM_THREADS"] == "4"


def test_ascend_timing_pilot_recovers_from_transient_spike(monkeypatch) -> None:
    pytest.importorskip("torch")
    from benchmark.ascend_910c import timing
    from benchmark.ascend_910c.config import Profile

    # Force Event creation fallback cleanly on CPU-only test environments.
    monkeypatch.setattr(timing, "_make_events", lambda errors: (None, None))
    # Pilot pairs: [0.000s -> 0.020s (20ms spike)], [0.020s -> 0.02015s (0.15ms)], then 0.001s steps.
    stamps = iter([0.0, 0.020, 0.020, 0.02015, *[1.0 + i * 0.001 for i in range(40)]])
    monkeypatch.setattr(timing.time, "perf_counter", lambda: next(stamps))

    profile = Profile("test", (128,), warmup=0, repeats=3, timing_budget_ms=100.0)
    res = timing.measure(lambda: None, profile, synchronize=lambda: None)
    assert res["timing_calls_per_repeat"] >= 500
