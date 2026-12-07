"""Compile the CANN Runtime + ACLNN AIVEC C++ baseline extension before timing."""

from __future__ import annotations

import hashlib
import importlib.util
import os
import subprocess
import sysconfig
from functools import lru_cache
from pathlib import Path

import torch
from torch.utils import cpp_extension

ROOT = Path(__file__).resolve().parents[2]


@lru_cache(maxsize=1)
def load_aivec_extension(cann_root=None):
    source = Path(__file__).with_name("aivec_rng.cpp")
    cann = Path(
        cann_root
        or os.environ.get("FLAGRAND_ASCEND_CANN_ROOT")
        or os.environ.get("ASCEND_HOME_PATH", "/usr/local/Ascend/ascend-toolkit/latest")
    )
    abi = int(getattr(torch._C, "_GLIBCXX_USE_CXX11_ABI", 0))
    digest = hashlib.sha256(f"{source.read_bytes().hex()}:{torch.__version__}:{cann}:{abi}".encode()).hexdigest()[:16]
    build_dir = Path(os.environ.get("FLAGRAND_ASCEND_AIVEC_BUILD", f"/tmp/flagrand_ascend_aivec_{digest}"))
    build_dir.mkdir(parents=True, exist_ok=True)
    ext_name = f"flagrand_cann_aivec_{digest}"
    ext_suffix = sysconfig.get_config_var("EXT_SUFFIX") or ".so"
    so_path = build_dir / f"{ext_name}{ext_suffix}"

    if not so_path.exists():
        tmp_so = build_dir / f".{ext_name}.tmp{os.getpid()}{ext_suffix}"
        includes = [*cpp_extension.include_paths(), sysconfig.get_paths()["include"], str(cann / "include")]
        lib_dirs = [*cpp_extension.library_paths(), str(cann / "lib64")]
        command = [
            os.environ.get("CXX", "g++"),
            "-std=c++17",
            "-O3",
            "-fPIC",
            "-shared",
            f"-D_GLIBCXX_USE_CXX11_ABI={abi}",
            f"-DTORCH_EXTENSION_NAME={ext_name}",
            *(f"-I{inc}" for inc in includes),
            str(source),
            *(f"-L{lib}" for lib in lib_dirs),
            *(f"-Wl,-rpath,{lib}" for lib in lib_dirs),
            "-ltorch_python",
            "-ltorch_cpu",
            "-ltorch",
            "-lc10",
            "-lascendcl",
            "-o",
            str(tmp_so),
        ]
        log = build_dir / f"build.{os.getpid()}.log"
        with log.open("w", encoding="utf-8") as handle:
            subprocess.run(command, cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT, check=True)
        tmp_so.replace(so_path)

    spec = importlib.util.spec_from_file_location(ext_name, so_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load compiled AIVEC baseline extension from {so_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, str(so_path)
