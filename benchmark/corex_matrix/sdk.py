"""Select the RNG reference shipped by the active CoreX toolkit."""

import argparse
import json
import os
from functools import lru_cache
from pathlib import Path

PROBE_ENV = "FLAGRAND_COREX_STOCK_PROBE_JSON"
_PROBE_CACHE: tuple[str, int, dict] | None = None


def stock_library_override() -> Path | None:
    for variable in ("FLAGRAND_COREX_CURAND_PATH", "CURAND_LIBRARY_PATH"):
        if value := os.environ.get(variable):
            return Path(value)
    return None


def sdk_root() -> Path:
    # A job may keep COREX_HOME from its image and select a different toolkit's
    # stock library. Use the headers paired with the library actually loaded.
    override = stock_library_override()
    if override is not None:
        root = override.resolve().parent.parent
        if (root / "include/curand_kernel.h").is_file():
            return root
    for variable in ("FLAGRAND_COREX_SDK_ROOT", "COREX_HOME", "COREX_ROOT"):
        if value := os.environ.get(variable):
            return Path(value).resolve()
    root = Path("/usr/local/corex")
    legacy = Path("/usr/local/corex-4.4.0")
    return (legacy if not root.exists() and legacy.exists() else root).resolve()


@lru_cache(maxsize=None)
def has_ixrand_headers(root: Path) -> bool:
    # CoreX 4.5 forwards the public device API to IX; 4.4 defines it inline.
    header = root / "include/curand_kernel.h"
    if not header.is_file():
        return False
    with header.open("rb") as stream:
        return b"IX/curand_kernel.h" in stream.read(4096)


def load_stock_probe() -> dict | None:
    global _PROBE_CACHE
    value = os.environ.get(PROBE_ENV)
    if not value:
        return None
    path = Path(value)
    if not path.is_file():
        return None
    key_path = str(path)
    mtime_ns = path.stat().st_mtime_ns
    if _PROBE_CACHE is not None and _PROBE_CACHE[0] == key_path and _PROBE_CACHE[1] == mtime_ns:
        return _PROBE_CACHE[2]
    data = json.loads(path.read_text(encoding="utf-8"))
    _PROBE_CACHE = (key_path, mtime_ns, data)
    return data


def needs_corrected_reference(engine: str, api: str) -> bool:
    probe = load_stock_probe()
    if probe is not None:
        operator = f"{engine}_{api}"
        if operator in probe.get("defective_operators", ()):
            return True
        if api != "poisson" and engine in probe.get("defective_engines", ()):
            return True
        if operator in probe.get("probed_operators", ()):
            return False
    return (engine == "mrg32k3a" or api == "poisson") and not has_ixrand_headers(sdk_root())


def _run_stock_probe_case(generator_cls, rng_type: int, api: str, n: int, seed: int, lam: float | None = None) -> dict:
    import torch

    from benchmark.rng_delivery.cases import DTYPES, validate_output

    sentinel = -2147483648 if DTYPES[api] == torch.int32 else float("nan")
    output = torch.full((n,), sentinel, dtype=DTYPES[api], device="cuda")
    replay = torch.full_like(output, sentinel)
    try:
        with generator_cls(seed=seed, rng_type=rng_type) as gen:
            gen.generate(api, output, lam=10.0 if lam is None else lam)
        with generator_cls(seed=seed, rng_type=rng_type) as gen:
            gen.generate(api, replay, lam=10.0 if lam is None else lam)
        validation = validate_output(output, replay, api, lam=lam, uniform_interval="(0, 1]")
        return {"n": n, "seed": seed, "lambda": lam, "status": validation["status"], "checks": validation["checks"]}
    except Exception as exc:
        return {"n": n, "seed": seed, "lambda": lam, "status": "error", "error": repr(exc)}


def parse_operator(operator: str) -> tuple[str, str]:
    engine, sep, api = operator.partition("_")
    if sep and engine in ("philox", "xorwow", "mrg32k3a", "mtgp32"):
        return engine, api
    return "philox", operator


def probe_stock_library(operators, output_path: Path | None = None) -> dict:
    from benchmark.corex_matrix.baseline import CorexRngGenerator, corex_curand_library_path, corex_curand_version
    from benchmark.rng_delivery.native import native_rng_type

    root = sdk_root()
    pairs = [parse_operator(op) for op in operators]
    probed_operators = sorted({f"{engine}_{api}" for engine, api in pairs})
    defective_engines: list[str] = []
    defective_operators: list[str] = []
    checks: dict[str, list[dict]] = {}

    if any(engine == "mrg32k3a" and api != "poisson" for engine, api in pairs):
        rng_type = native_rng_type("iluvatar", "mrg32k3a")
        mrg_cases = [
            _run_stock_probe_case(CorexRngGenerator, rng_type, "uniform_f32", n, 20261020) for n in (16384, 65536)
        ]
        checks["engine:mrg32k3a"] = mrg_cases
        if any(item["status"] != "pass" for item in mrg_cases):
            defective_engines.append("mrg32k3a")

    for engine, api in sorted(set(pairs)):
        operator = f"{engine}_{api}"
        rng_type = native_rng_type("iluvatar", engine)
        if api == "poisson":
            cases = [
                _run_stock_probe_case(CorexRngGenerator, rng_type, "poisson", n, 20261020, lam=lam)
                for n, lam in ((64, 10.0), (4194304, 30.0), (16777216, 30.0))
            ]
            checks[operator] = cases
            if any(item["status"] != "pass" for item in cases):
                defective_operators.append(operator)
        elif api == "uniform_f32" and engine in ("xorwow", "mtgp32"):
            cases = [
                _run_stock_probe_case(CorexRngGenerator, rng_type, "uniform_f32", n, seed)
                for n, seed in ((262144, 20261020), (16777216, 20261020), (16777216, 20261021))
            ]
            checks[operator] = cases
            if any(item["status"] != "pass" for item in cases):
                defective_operators.append(operator)

    result = {
        "sdk_root": str(root),
        "rng_headers": "IX" if has_ixrand_headers(root) else "legacy",
        "library_path": corex_curand_library_path(),
        "library_version": corex_curand_version(),
        "probed_operators": probed_operators,
        "defective_engines": defective_engines,
        "defective_operators": defective_operators,
        "checks": checks,
    }
    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def ensure_stock_probe(operators, output_path: Path) -> dict:
    existing = load_stock_probe()
    if existing is not None:
        return existing
    output_path = Path(output_path).resolve()
    result = probe_stock_library(operators, output_path=output_path)
    os.environ[PROBE_ENV] = str(output_path)
    return result


def main() -> None:
    from benchmark.rng_delivery.config import COREX_OPERATORS

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--operators", default=",".join(COREX_OPERATORS))
    args = parser.parse_args()
    operators = [item.strip() for item in args.operators.split(",") if item.strip()]
    result = probe_stock_library(operators, output_path=args.output)
    print(
        json.dumps(
            {
                "output": str(args.output),
                "defective_engines": result["defective_engines"],
                "defective_operators": result["defective_operators"],
            }
        )
    )


if __name__ == "__main__":
    main()
