"""BI-V150 reference selection for the legacy and IX RNG header layouts."""

import pytest

from benchmark.corex_matrix import corrected_build, sdk


@pytest.mark.parametrize("ix_headers", [False, True])
def test_corex_reference_selection(tmp_path, monkeypatch, ix_headers):
    root = tmp_path / "toolkit"
    include = root / "include"
    include.mkdir(parents=True)
    kernel = (
        "#include <IX/mapping_curand.h>\n\n#include <IX/curand_kernel.h>\n"
        if ix_headers
        else "struct curandStateMRG32k3a {};"
    )
    (include / "curand_kernel.h").write_text(kernel)
    monkeypatch.delenv("FLAGRAND_COREX_CURAND_PATH", raising=False)
    monkeypatch.delenv("CURAND_LIBRARY_PATH", raising=False)
    monkeypatch.setenv("FLAGRAND_COREX_SDK_ROOT", str(root))
    distributions = ("raw32", "uniform_f32", "normal_f32", "lognormal_f32", "poisson")
    engines = ("philox", "xorwow", "mrg32k3a", "mtgp32")
    corrected = {(e, a) for e in engines for a in distributions if sdk.needs_corrected_reference(e, a)}
    expected = {("mrg32k3a", a) for a in distributions} | {(e, "poisson") for e in engines}
    assert corrected == (set() if ix_headers else expected)

    builds = []
    monkeypatch.setattr(corrected_build, "prepare_corrected_baseline", builds.append)
    monkeypatch.setattr(corrected_build, "baseline_build_record", lambda: {"status": "compiled"})
    out = tmp_path / "native-build"
    operators = [f"{engine}_{api}" for engine in engines for api in distributions]
    record = corrected_build.prepare_operator_references(operators, out)
    assert builds == ([] if ix_headers else [out])
    assert record == (None if ix_headers else {"status": "compiled"})


@pytest.mark.parametrize("variable", ["FLAGRAND_COREX_CURAND_PATH", "CURAND_LIBRARY_PATH"])
def test_explicit_stock_library_selects_its_own_headers(tmp_path, monkeypatch, variable):
    image_sdk = tmp_path / "corex44"
    active_sdk = tmp_path / "corex45"
    (active_sdk / "include").mkdir(parents=True)
    (active_sdk / "include/curand_kernel.h").write_text("#include <IX/curand_kernel.h>\n")
    (active_sdk / "lib64").mkdir()
    library = active_sdk / "lib64/libcurand.so"
    library.touch()
    monkeypatch.setenv("COREX_HOME", str(image_sdk))
    monkeypatch.delenv("FLAGRAND_COREX_CURAND_PATH", raising=False)
    monkeypatch.setenv(variable, str(library))
    assert sdk.sdk_root() == active_sdk.resolve()
    assert not sdk.needs_corrected_reference("mrg32k3a", "poisson")

    # A standalone library may have no headers alongside it.
    (active_sdk / "include/curand_kernel.h").unlink()
    monkeypatch.setenv("FLAGRAND_COREX_SDK_ROOT", str(image_sdk))
    assert sdk.sdk_root() == image_sdk.resolve()


def test_legacy_prebuilt_corrected_library_is_reused(tmp_path, monkeypatch):
    monkeypatch.delenv("FLAGRAND_COREX_CURAND_PATH", raising=False)
    monkeypatch.delenv("CURAND_LIBRARY_PATH", raising=False)
    monkeypatch.setenv("FLAGRAND_COREX_SDK_ROOT", str(tmp_path))
    existing = tmp_path / "libflagrand_corex_corrected.so"
    existing.touch()
    record = tmp_path / "build.json"
    record.write_text('{"status":"compiled"}')
    monkeypatch.setenv(corrected_build.LIBRARY_ENV, str(existing))
    monkeypatch.setenv(corrected_build.RECORD_ENV, str(record))
    assert corrected_build.prepare_corrected_baseline() == str(existing)
    directory = tmp_path / "new-build"
    assert corrected_build.prepare_operator_references(["mtgp32_poisson"], directory) == {"status": "compiled"}
    assert not directory.exists()


def test_stock_probe_overrides_ix_baseline_selection(tmp_path, monkeypatch):
    import json
    import sys
    import types

    root = tmp_path / "toolkit"
    include = root / "include"
    include.mkdir(parents=True)
    (include / "curand_kernel.h").write_text("#include <IX/curand_kernel.h>\n")
    monkeypatch.setenv("FLAGRAND_COREX_SDK_ROOT", str(root))

    probe_file = tmp_path / "probe.json"
    probe_file.write_text(
        json.dumps(
            {
                "probed_operators": [
                    "philox_uniform_f32",
                    "xorwow_uniform_f32",
                    "mrg32k3a_raw32",
                    "mrg32k3a_uniform_f32",
                    "mtgp32_uniform_f32",
                    "philox_poisson",
                ],
                "defective_engines": ["mrg32k3a"],
                "defective_operators": ["xorwow_uniform_f32", "mtgp32_uniform_f32", "philox_poisson"],
            }
        )
    )
    monkeypatch.setenv(sdk.PROBE_ENV, str(probe_file))

    assert not sdk.needs_corrected_reference("philox", "uniform_f32")
    assert sdk.needs_corrected_reference("mrg32k3a", "raw32")
    assert sdk.needs_corrected_reference("mrg32k3a", "uniform_f32")
    assert sdk.needs_corrected_reference("xorwow", "uniform_f32")
    assert sdk.needs_corrected_reference("mtgp32", "uniform_f32")
    assert sdk.needs_corrected_reference("philox", "poisson")

    # CPU-only baseline name resolution without importing torch runtime kernels.
    monkeypatch.setitem(sys.modules, "torch", types.ModuleType("torch"))
    from benchmark.corex_matrix.corrected import MRG_BASELINE, POISSON_BASELINE, UNIFORM_BASELINE
    from benchmark.rng_delivery.native import native_provider

    assert native_provider("iluvatar", "philox", "uniform_f32")[0] == "corex_curand"
    assert native_provider("iluvatar", "mrg32k3a", "normal_f32")[0] == MRG_BASELINE
    assert native_provider("iluvatar", "xorwow", "uniform_f32")[0] == UNIFORM_BASELINE
    assert native_provider("iluvatar", "mtgp32", "uniform_f32")[0] == UNIFORM_BASELINE
    assert native_provider("iluvatar", "philox", "poisson")[0] == POISSON_BASELINE


def test_philox_poisson_specialization_and_corex_zero_scratch(monkeypatch):
    pytest.importorskip("torch")
    pytest.importorskip("triton")
    import sys
    import types
    from types import SimpleNamespace

    from flagrand.fused.poisson import _philox_poisson
    from flagrand.runtime import compiled_launcher

    assert "counter" in _philox_poisson.do_not_specialize

    class FakeCorexLauncher:
        global_scratch_size = 0
        profile_scratch_size = 0
        launch_cooperative_grid = False
        launch_pdl = False
        launch = abs  # BuiltinFunctionType

    fake_driver = types.ModuleType("triton.backends.iluvatar.driver")
    fake_driver.CorexLauncher = FakeCorexLauncher
    monkeypatch.setitem(sys.modules, "triton.backends.iluvatar.driver", fake_driver)
    monkeypatch.setattr(compiled_launcher, "get_vendor_info", lambda: SimpleNamespace(vendor_name="iluvatar"))
    extracted = compiled_launcher._extract_zero_scratch(FakeCorexLauncher())
    assert extracted is not None and extracted[0] is abs

    from flagrand.fused._internal import poisson_iluvatar_host

    fake_out = SimpleNamespace(data_ptr=lambda: 0x1000)
    entry = poisson_iluvatar_host.Entry(
        compiled=None,
        kernel=None,
        launch=None,
        function=0,
        metadata=(),
        grid=(1, 1, 1),
        device=0,
        stream_reader=None,
        debug=None,
        args=(),
        out_index=0,
        moving_index=4,
        out_specialized=True,
        moving_specialized=False,
        modern=True,
    )
    k0 = entry.key(fake_out, 0, 0)
    k31 = entry.key(fake_out, 1 << 31, 0)
    k32 = entry.key(fake_out, 1 << 32, 0)
    assert len({k0, k31, k32}) == 3


def test_sdk_host_extract_supports_ix_layout(tmp_path):
    from benchmark.corex_matrix.sdk_host_extract import extract_host

    include = tmp_path / "include"
    ix_alea = include / "IX/alea"
    ix_alea.mkdir(parents=True)
    (include / "curand_kernel.h").write_text("#include <IX/curand_kernel.h>\n")
    (include / "IX/curand_kernel.h").write_text('#include "IX/alea/internal/mrg32k3a.h"\n')
    (ix_alea / "mrg32k3a_common.h").write_text("struct ixrandStateMRG32k3a_t { unsigned s1[3], s2[3]; };\n")

    out = tmp_path / "out"
    out.mkdir()
    target = extract_host(include, out)
    text = target.read_text()
    assert '#include "IX/alea/mrg32k3a_common.h"' in text
    assert "for (int p = 0; p < 67; ++p)" in text
    assert "jump1.mul_scaler" in text
    assert "jump2.mul_scaler" in text
    assert "ixrand_init" not in text
    assert (out / "host-extraction.json").is_file()
