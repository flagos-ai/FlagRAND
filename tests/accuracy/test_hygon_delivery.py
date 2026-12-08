import json

from benchmark.hygon_matrix.config import ALL_DISTRIBUTIONS, MATRIX_SHAPE_MAP
from benchmark.nvidia_matrix.config import MATRIX_SHAPE_MAP as NVIDIA_SHAPES
from benchmark.rng_delivery.config import OPERATORS
from benchmark.summary_json import aggregate_delivery_results, build_performance_statistics, build_summary
from tools.run_tests import (
    RunnerConfig,
    _accuracy_test_paths,
    _performance_command,
    get_ops_from_inventory,
    supported_operator_ids,
    worker_env,
)


def test_hygon_uses_full_32_api_matrix_and_unified_runner(tmp_path):
    assert MATRIX_SHAPE_MAP == NVIDIA_SHAPES
    assert supported_operator_ids("hygon") == set(ALL_DISTRIBUTIONS) | set(OPERATORS)
    config = RunnerConfig(tmp_path, "hygon", "acceptance", True, 60)
    command = _performance_command(0, "normal_f64", tmp_path, config)
    assert command[command.index("-m") + 1] == "benchmark.run_hygon"
    assert command[command.index("--profile") + 1] == "matrix"
    family_command = _performance_command(0, "xorwow_normal_f64", tmp_path, config)
    assert family_command[family_command.index("-m") + 1] == "benchmark.run_rng_delivery"
    assert family_command[family_command.index("--profile") + 1] == "matrix"
    assert family_command[family_command.index("--platform") + 1] == "hygon"
    for op in get_ops_from_inventory():
        if op["id"] in OPERATORS:
            assert [p.name for p in _accuracy_test_paths(op, "hygon")] == ["test_rng_families.py"]
        else:
            assert [p.name for p in _accuracy_test_paths(op, "hygon")] == [
                "test_philox_cuda.py",
                "test_philox_hygon.py",
            ]


def test_hygon_children_keep_the_selected_physical_gpu(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3,6")
    monkeypatch.delenv("HIP_VISIBLE_DEVICES", raising=False)
    env = worker_env("hygon", 1)
    assert env["HIP_VISIBLE_DEVICES"] == env["CUDA_VISIBLE_DEVICES"] == "6"


def test_hygon_shared_summary_uses_native_baseline_and_shape_mean():
    records = []
    for distribution in ALL_DISTRIBUTIONS:
        dtype = "int32" if distribution == "raw32" else ("float64" if distribution.endswith("f64") else "float32")
        for n, base, gems in [(16, 0.04, 0.02), (4096, 0.03, 0.06)]:
            for backend, time in [("flagrand_public", gems), ("hygon_hiprand", base)]:
                records.append(
                    dict(
                        backend=backend,
                        distribution=distribution,
                        n=n,
                        dtype=dtype,
                        status="pass",
                        validation={"status": "pass"},
                        total_ms_median=time,
                    )
                )
    result = build_summary(
        {"platform": "hygon_dtk_hip", "acceptance_baseline": "hygon_hiprand", "distributions": ALL_DISTRIBUTIONS},
        records,
        environment={"test": True},
    )
    assert set(result) == {"timestamp", "env", "result"}
    assert set(result["result"]) == {"PHILOX4_32_10", "RAW_BITS", "UNIFORM", "NORMAL", "LOGNORMAL"}
    for item in result["result"].values():
        assert item["accuracy"]["status"] == item["performance"]["status"] == "Passed"
        for data in item["performance"]["data"].values():
            assert data["speedup"] == 1.25
            assert data["details"]["(4096,)"] == {"base": 0.03, "gems": 0.06, "speedup": 0.5}
    json.dumps(result, allow_nan=False)


def test_hygon_32_api_aggregation_produces_nine_groups_and_strict_arithmetic_stats():
    api_results = {}
    for op_id in tuple(ALL_DISTRIBUTIONS) + OPERATORS:
        dtype = (
            "int32"
            if op_id == "raw32" or op_id.endswith(("raw32", "poisson"))
            else ("fp64" if op_id.endswith("f64") else "fp32")
        )
        point_key = "(1024,);lambda=10" if op_id.endswith("poisson") else "(1024,)"
        api_results[op_id] = {
            "customized": True,
            "accuracy": {"total": 1, "passed": 1, "failed": 0, "skipped": 0, "details": {}, "status": "Passed"},
            "performance": {
                "status": "Passed",
                "complete_shape_set": True,
                "data": {
                    dtype: {
                        "result": "OK",
                        "details": {point_key: {"base": 0.12, "gems": 0.10, "speedup": 1.2}},
                        "speedup": 1.2,
                    }
                },
            },
        }
    summary = aggregate_delivery_results(api_results, platform="hygon")
    assert list(summary) == [
        "PHILOX4_32_10",
        "RAW_BITS",
        "UNIFORM",
        "NORMAL",
        "LOGNORMAL",
        "XORWOW",
        "MRG32K3A",
        "MTGP32",
        "POISSON",
    ]
    stats = build_performance_statistics(api_results, platform="hygon")
    assert set(stats) == {"XORWOW", "MRG32K3A", "MTGP32", "POISSON"}
    for family in stats.values():
        assert family["complete_api_family"] is True
        assert family["arithmetic_mean"] == 1.2
        assert family["target_arithmetic_mean"] == 0.95
        assert family["target_comparison"] == ">"
        assert family["meets_target"] is True
