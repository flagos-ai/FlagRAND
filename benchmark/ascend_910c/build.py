"""Compile the direct CANN C baseline before benchmark timing."""

import hashlib
import json
import os
import subprocess
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


@lru_cache(maxsize=None)
def prepare_native_baseline(build_directory=None, cann_root=None):
    return prepare_shared_baseline(
        source=Path(__file__).with_name("native_rng.cpp"),
        library_name="libflagrand_cann_rng.so",
        env_var="FLAGRAND_ASCEND_NATIVE_BUILD",
        default_build_dir=ROOT / "build/ascend-native",
        libraries=("-lopapi", "-lascendcl", "-lacl_op_compiler"),
        label="CANN native C baseline",
        build_directory=build_directory,
        cann_root=cann_root,
    )


def prepare_shared_baseline(
    *,
    source: Path,
    library_name: str,
    env_var: str,
    default_build_dir: Path,
    libraries: tuple[str, ...],
    label: str,
    build_directory=None,
    cann_root=None,
):
    """Build or reuse a cached C++ baseline shared library."""
    directory = Path(os.environ.get(env_var) or build_directory or default_build_dir).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    cann = Path(
        cann_root
        or os.environ.get("FLAGRAND_ASCEND_CANN_ROOT")
        or os.environ.get("ASCEND_HOME_PATH", "/usr/local/Ascend/ascend-toolkit/latest")
    )
    cann_str = str(cann)
    cxx = os.environ.get("CXX", "g++")
    source_sha256 = hashlib.sha256(source.read_bytes()).hexdigest()
    library = directory / library_name
    meta_path = directory / "build.json"
    if library.exists() and meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            meta = None
        if (
            isinstance(meta, dict)
            and meta.get("source_sha256") == source_sha256
            and meta.get("cann_root") == cann_str
            and meta.get("cxx") == cxx
        ):
            return str(library)

    tmp_library = directory / f".{library.name}.tmp{os.getpid()}"
    command = [
        cxx,
        "-std=c++17",
        "-O3",
        "-fPIC",
        "-shared",
        str(source),
        f"-I{cann / 'include'}",
        f"-I{cann / 'include/aclnnop'}",
        f"-L{cann / 'lib64'}",
        f"-Wl,-rpath,{cann / 'lib64'}",
        *libraries,
        "-o",
        str(tmp_library),
    ]
    log = directory / f"build.{os.getpid()}.log"
    print(f"[910C] Building {label}; log: {log}", flush=True)
    with log.open("w") as output:
        subprocess.run(command, cwd=ROOT, stdout=output, stderr=subprocess.STDOUT, check=True)
    tmp_library.replace(library)
    tmp_meta = directory / f".build.json.tmp{os.getpid()}"
    tmp_meta.write_text(
        json.dumps(
            {
                "source": str(source),
                "source_sha256": source_sha256,
                "cann_root": cann_str,
                "cxx": cxx,
                "library": str(library),
                "library_sha256": hashlib.sha256(library.read_bytes()).hexdigest(),
                "command": command,
            },
            indent=2,
        )
        + "\n"
    )
    tmp_meta.replace(meta_path)
    return str(library)
