"""Compile the optional CANN Runtime C baseline before timing."""

from functools import lru_cache
from pathlib import Path

from .build import ROOT, prepare_shared_baseline


@lru_cache(maxsize=None)
def prepare_runtime_baseline(build_directory=None, cann_root=None):
    return prepare_shared_baseline(
        source=Path(__file__).with_name("runtime_rng.cpp"),
        library_name="libflagrand_cann_runtime_rng.so",
        env_var="FLAGRAND_ASCEND_RUNTIME_BUILD",
        default_build_dir=ROOT / "build/ascend-runtime",
        libraries=("-lopapi", "-lascendcl"),
        label="CANN Runtime C baseline",
        build_directory=build_directory,
        cann_root=cann_root,
    )
