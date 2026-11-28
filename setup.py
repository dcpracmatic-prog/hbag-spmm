from __future__ import annotations
import os
import platform
import shutil
import subprocess
import sys
from setuptools import setup, find_packages
from setuptools.command.build_py import build_py

HERE = os.path.abspath(os.path.dirname(__file__))
SRC_C = os.path.join(HERE, "src", "spmm.c")
SO = os.path.join(HERE, "hbag", "libhbag.so")

REQUIRED_SYMBOLS = (
    "spmm_hbag_core",
    "spmm_hbag_core_omp",
    "spmm_hbag_core_omp64",
    "spmm_hbag_core_omp64_adaptive",
)

def _is_aarch64() -> bool:
    m = platform.machine().lower()
    return m in ("aarch64", "arm64") or "android" in sys.platform


def _find_cc() -> str:
    for candidate in ("gcc", "clang", "cc"):
        if shutil.which(candidate):
            return candidate
    return "cc"


def _build_so(cc: str, cflags: list[str], ldflags: list[str]) -> subprocess.CompletedProcess:
    cmd = [cc, *cflags, SRC_C, "-o", SO, *ldflags]
    return subprocess.run(cmd, capture_output=True, text=True)


def _verify_so() -> None:
    nm = subprocess.run(
        ["nm", "-D", "--defined-only", SO],
        capture_output=True,
        text=True,
        check=True,
    )
    syms = set()
    for ln in nm.stdout.splitlines():
        parts = ln.split()
        if len(parts) >= 3 and parts[1] in ("T", "W", "R"):
            syms.add(parts[2])
    missing = [s for s in REQUIRED_SYMBOLS if s not in syms]
    if missing:
        raise RuntimeError(
            "libhbag.so does not export the required symbols: "
            f"{missing}. Build failed."
        )


class BuildWithGCC(build_py):
    def run(self):
        os.makedirs(os.path.dirname(SO), exist_ok=True)
        cc = _find_cc()
        aarch = _is_aarch64()

        # Candidate flag sets, ordered from most optimised to safest.
        # Each entry: (name, cflags, ldflags)
        candidates = []

        if not aarch:
            # x86_64: try full AVX2 + FMA + OpenMP
            candidates.append((
                "x86-avx2-fopenmp",
                ["-O3", "-march=native", "-mavx2", "-mfma", "-fopenmp", "-Wall", "-fPIC", "-shared"],
                ["-lm", "-fopenmp"],
            ))

        # Portable OpenMP attempt (works on many aarch64 Linux systems)
        candidates.append((
            "portable-fopenmp",
            ["-O3", "-march=native", "-fopenmp", "-Wall", "-fPIC", "-shared"],
            ["-lm", "-fopenmp"],
        ))

        # OpenMP with explicit -lomp (some Android/Termux toolchains)
        candidates.append((
            "fopenmp-lomp",
            ["-O3", "-march=native", "-fopenmp", "-Wall", "-fPIC", "-shared"],
            ["-lm", "-lomp"],
        ))

        # Pure serial fallback – always works, symbols still present
        # (the _omp* functions become serial implementations via #ifdef)
        candidates.append((
            "serial",
            ["-O3", "-Wall", "-fPIC", "-shared"],
            ["-lm"],
        ))

        last_err = ""
        for tag, cflags, ldflags in candidates:
            res = _build_so(cc, cflags, ldflags)
            if res.returncode == 0:
                try:
                    _verify_so()
                    print(f"[setup] {cc} ({tag}) ok -> {SO}")
                    super().run()
                    return
                except Exception as e:
                    last_err = str(e)
                    print(f"[setup] {cc} ({tag}) built but verification failed: {e}")
            else:
                err_lines = (res.stderr or res.stdout or "").strip().splitlines()
                last = err_lines[-1] if err_lines else "(no output)"
                print(f"[setup] {cc} ({tag}) FAIL: {last}")
                last_err = last

        raise RuntimeError(
            "Could not compile src/spmm.c with any flag set. "
            f"Last error: {last_err}"
        )


setup(
    name="hbag",
    version="0.3.1",
    packages=find_packages(),
    package_data={"hbag": ["libhbag.so"]},
    exclude_package_data={"hbag": ["__pycache__/*", "*.pyc"]},
    include_package_data=True,
    cmdclass={"build_py": BuildWithGCC},
    install_requires=["numpy", "scipy"],
    python_requires=">=3.9",
    description="Sparse x Dense matrix multiply with adaptive OpenMP scheduling (v0.3.1).",
    long_description="See README.md.",
    long_description_content_type="text/markdown",
    license="Apache-2.0",
)
