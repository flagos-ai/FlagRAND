"""CPU-only checks for incomplete, misleading and below-target delivery artifacts."""

import copy
import json
import tempfile
import unittest
from pathlib import Path

from tools.check_acceptance import APIS, check, shape_map


class AcceptanceCheckTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.summary = self.root / "summary.json"
        results = {}
        for api, (operator, dtype) in APIS.items():
            folder = self.root / api
            raw = folder / "performance_raw" / "run"
            raw.mkdir(parents=True)
            shapes = shape_map("hygon")[api]
            self.write(raw / "manifest.json", {"shape_map": {api: shapes}})
            self.write(folder / "accuracy_result.json", {api: {"result": "passed"}})
            self.write(folder / "performance_result.json", {api: {"result": "passed"}})
            records = [
                {"backend": backend, "distribution": api, "n": n, "status": "pass", "total_ms_median": 1.0}
                for n in shapes
                for backend in ("flagrand_public", "hygon_hiprand")
            ]
            (raw / "records.jsonl").write_text("\n".join(json.dumps(r) for r in records))
            entry = results.setdefault(
                operator,
                {
                    "customized": True,
                    "accuracy": {"total": 0, "passed": 0, "skipped": 0, "failed": 0, "status": "Passed", "details": {}},
                    "performance": {"status": "Passed", "test_case": operator, "data": {}},
                },
            )
            entry["accuracy"]["total"] += 1
            entry["accuracy"]["passed"] += 1
            entry["performance"]["data"][dtype] = {
                "result": "OK",
                "speedup": 1.0,
                "details": {f"({n},)": {"base": 1.0, "gems": 1.0, "speedup": 1.0} for n in shapes},
            }
        philox = copy.deepcopy(results["RAW_BITS"])
        philox["performance"]["test_case"] = "PHILOX4_32_10"
        self.payload = {
            "timestamp": "2026-09-14 00:00:00",
            "total_duration": "0:01:00",
            "env": {"flagrand": {"vendor": "hygon"}},
            "result": {"PHILOX4_32_10": philox, **results},
        }
        self.write(self.summary, self.payload)

    def write(self, path, value):
        path.write_text(json.dumps(value))

    def test_complete_artifacts_pass(self):
        self.assertEqual(check(self.summary)["status"], "pass")

    def test_one_slow_shape_is_allowed(self):
        path = self.root / "normal_f32/performance_raw/run/records.jsonl"
        records = [json.loads(line) for line in path.read_text().splitlines()]
        records[1]["total_ms_median"] = 0.5
        path.write_text("\n".join(json.dumps(r) for r in records))
        data = self.payload["result"]["NORMAL"]["performance"]["data"]["fp32"]
        data["details"]["(2,)"].update(base=0.5, speedup=0.5)
        data["speedup"] = 1 - 0.5 / 42
        self.write(self.summary, self.payload)
        self.assertEqual(check(self.summary)["status"], "pass")

    def test_missing_shape_cannot_pass_by_averaging_survivors(self):
        path = self.root / "raw32/performance_raw/run/records.jsonl"
        path.write_text("\n".join(path.read_text().splitlines()[2:]))
        self.assertEqual(check(self.summary)["status"], "fail")

    def test_forged_summary_mean_is_rejected(self):
        self.payload["result"]["NORMAL"]["performance"]["data"]["fp64"]["speedup"] = 8.0
        self.write(self.summary, self.payload)
        self.assertIn("normal_f64: summary mean", "\n".join(check(self.summary)["errors"]))

    def test_slow_api_is_not_hidden_by_other_apis(self):
        path = self.root / "lognormal_f64/performance_raw/run/records.jsonl"
        records = [json.loads(line) for line in path.read_text().splitlines()]
        for record in records:
            if record["backend"] == "hygon_hiprand":
                record["total_ms_median"] = 0.9
        path.write_text("\n".join(json.dumps(r) for r in records))
        data = self.payload["result"]["LOGNORMAL"]["performance"]["data"]["fp64"]
        data["speedup"] = 0.9
        for point in data["details"].values():
            point.update(base=0.9, speedup=0.9)
        self.write(self.summary, self.payload)
        self.assertIn("lognormal_f64: mean 0.900000000 < 0.95", check(self.summary)["errors"])

    def test_unsupported_baseline_is_not_a_pass(self):
        path = self.root / "uniform_f64/performance_raw/run/records.jsonl"
        records = [json.loads(line) for line in path.read_text().splitlines()]
        records[1]["status"] = "unsupported"
        path.write_text("\n".join(json.dumps(r) for r in records))
        self.assertEqual(check(self.summary)["status"], "fail")

    def test_empty_accuracy_is_not_a_pass(self):
        self.write(self.root / "normal_f64/accuracy_result.json", {})
        self.assertEqual(check(self.summary)["status"], "fail")

    def test_full_32_api_summary_with_profile_passes(self):
        self.payload["profile"] = "acceptance"
        for fam in ("XORWOW", "MRG32K3A", "MTGP32", "POISSON"):
            self.payload["result"][fam] = {
                "customized": True,
                "accuracy": {"total": 1, "passed": 1, "skipped": 0, "failed": 0, "status": "Passed", "details": {}},
                "performance": {"status": "Passed", "test_case": fam, "data": {}},
            }
        self.write(self.summary, self.payload)
        self.write(
            self.root / "performance_statistics.json",
            {
                "result": {
                    fam: {"complete_api_family": True, "meets_target": True}
                    for fam in ("XORWOW", "MRG32K3A", "MTGP32", "POISSON")
                }
            },
        )
        self.assertEqual(check(self.summary)["status"], "pass")

    def test_iluvatar_20_non_fp64_apis_pass_with_mixed_baselines(self):
        from benchmark.rng_delivery.config import COREX_OPERATORS, parameter_values, shapes_for

        iluvatar_root = self.root / "iluvatar_run"
        iluvatar_root.mkdir()
        results = {}
        iluvatar_base = {k: v for k, v in APIS.items() if not k.endswith("_f64")}
        for api, (operator, dtype) in iluvatar_base.items():
            folder = iluvatar_root / api
            raw = folder / "performance_raw/run"
            raw.mkdir(parents=True)
            shapes = shape_map("iluvatar")[api]
            self.write(raw / "manifest.json", {"acceptance_baseline": "corex_curand", "shape_map": {api: shapes}})
            self.write(folder / "accuracy_result.json", {api: {"result": "passed"}})
            self.write(folder / "performance_result.json", {api: {"result": "passed"}})
            records = [
                {"backend": backend, "distribution": api, "n": n, "status": "pass", "total_ms_median": 1.0}
                for n in shapes
                for backend in ("flagrand_public", "corex_curand")
            ]
            (raw / "records.jsonl").write_text("\n".join(json.dumps(r) for r in records))
            results[operator] = {
                "customized": True,
                "accuracy": {"total": 1, "passed": 1, "skipped": 0, "failed": 0, "status": "Passed", "details": {}},
                "performance": {
                    "status": "Passed",
                    "test_case": operator,
                    "data": {
                        dtype: {
                            "result": "OK",
                            "speedup": 1.0,
                            "details": {f"({n},)": {"base": 1.0, "gems": 1.0, "speedup": 1.0} for n in shapes},
                        }
                    },
                },
            }
        fam_apis = {
            "XORWOW": [op for op in COREX_OPERATORS if op.startswith("xorwow_") and not op.endswith("poisson")],
            "MRG32K3A": [op for op in COREX_OPERATORS if op.startswith("mrg32k3a_") and not op.endswith("poisson")],
            "MTGP32": [op for op in COREX_OPERATORS if op.startswith("mtgp32_") and not op.endswith("poisson")],
            "POISSON": [op for op in COREX_OPERATORS if op.endswith("poisson")],
        }
        stats_result = {}
        for fam, ops in fam_apis.items():
            for op in ops:
                api = "poisson" if op.endswith("poisson") else op.split("_", 1)[1]
                baseline = (
                    "corex_sdk_raw_alias_poisson"
                    if api == "poisson"
                    else ("corex_sdk_corrected_mrg" if fam == "MRG32K3A" else "corex_curand")
                )
                folder = iluvatar_root / op
                raw = folder / "performance_raw/run"
                raw.mkdir(parents=True)
                lams = parameter_values(api)
                shapes = shapes_for(api, "matrix")
                self.write(
                    raw / "manifest.json",
                    {
                        "acceptance_baseline": "per_operator",
                        "acceptance_baselines": {op: baseline},
                        "shape_map": {op: list(shapes)},
                        "lambda_map": {op: list(lams)},
                    },
                )
                self.write(folder / "accuracy_result.json", {op: {"result": "passed"}})
                self.write(folder / "performance_result.json", {op: {"result": "passed"}})
                records = [
                    {
                        "backend": backend,
                        "distribution": op,
                        "n": n,
                        "lambda": lam,
                        "status": "pass",
                        "total_ms_median": 1.0,
                    }
                    for lam in lams
                    for n in shapes
                    for backend in ("flagrand_public", baseline)
                ]
                (raw / "records.jsonl").write_text("\n".join(json.dumps(r) for r in records))
            results[fam] = {
                "customized": True,
                "accuracy": {"total": 1, "passed": 1, "skipped": 0, "failed": 0, "status": "Passed", "details": {}},
                "performance": {
                    "status": "Passed",
                    "test_case": fam,
                    "data": {},
                    "api_arithmetic_means": {op: 1.0 for op in ops},
                    "complete_api_family": True,
                    "meets_target": True,
                },
            }
            stats_result[fam] = {"complete_api_family": True, "meets_target": True}
        philox = copy.deepcopy(results["RAW_BITS"])
        philox["performance"]["test_case"] = "PHILOX4_32_10"
        summary_path = iluvatar_root / "summary.json"
        self.write(
            summary_path,
            {
                "timestamp": "2026-12-10 00:00:00",
                "total_duration": "0:05:00",
                "profile": "acceptance",
                "env": {"flagrand": {"vendor": "iluvatar"}},
                "result": {"PHILOX4_32_10": philox, **results},
            },
        )
        self.write(iluvatar_root / "performance_statistics.json", {"result": stats_result})
        self.assertEqual(check(summary_path)["status"], "pass")

        # Tampering one baseline row in Poisson must fail acceptance check.
        poisson_raw = iluvatar_root / "philox_poisson/performance_raw/run/records.jsonl"
        lines = [json.loads(line) for line in poisson_raw.read_text().splitlines()]
        lines[1]["status"] = "validation_fail"
        poisson_raw.write_text("\n".join(json.dumps(r) for r in lines))
        self.assertEqual(check(summary_path)["status"], "fail")


if __name__ == "__main__":
    unittest.main()
