"""Driver del benchmark de matrices reales (ver BENCHMARKS.md, seccion 'Matrices reales').

Pasos por matriz:
  1. Matrices reales: lee <csr-dir>/<nombre>.bin (de prepare_real_matrices.py).
     Sintetica: ./real_bench --synthetic N d seed --dump <bin>.
  2. Calcula el schedule adaptativo igual que spmm_hbag_adaptive sin historial:
     TERM_U = 0.55 (valor por defecto del wrapper), CV = irregularidad de nnz
     por fila, y SOLARTEngine.decide_schedule(TERM_U, CV, rows).
  3. Ejecuta ./real_bench (5 kernels, best-of-T, max_err vs std) y anade al CSV.

Uso:
  python3 tools/run_real_bench.py --out results/real_matrices.csv --threads 2
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

from hbag import SOLARTEngine  # noqa: E402

REAL_ORDER = ["web-Google", "amazon0302", "roadNet-CA", "ecology2",
              "bcsstk36", "bcsstk38", "bcsstk39", "pwtk"]
SYNTH = [(2048, 0.02, 42), (20000, 0.008, 42)]
HEADER = ("matrix,rows,cols,nnz,K,threads,chunk,mode,kernel,t_ms,"
          "speedup_vs_std,max_err,max_rel_err,max_abs_C_ref\n")


def read_indptr(bin_path: str) -> np.ndarray:
    with open(bin_path, "rb") as f:
        rows, _cols, _nnz = np.fromfile(f, dtype="<i8", count=3)
        return np.fromfile(f, dtype="<i4", count=int(rows) + 1)


def schedule_for(bin_path: str) -> tuple[int, int, float]:
    eng = SOLARTEngine()
    indptr = read_indptr(bin_path)
    cv = eng.row_nnz_irregularity(indptr)
    chunk, mode = eng.decide_schedule(0.55, cv, len(indptr) - 1)
    return int(chunk), int(mode), float(cv)


def run(binary: str, args: list[str], out_csv: str) -> None:
    cmd = [binary, *args, "--csv", out_csv]
    print("$", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csr-dir", default="/home/user/data/csr")
    ap.add_argument("--binary", default=os.path.join(HERE, "real_bench"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--K", type=int, default=32)
    ap.add_argument("--trials", type=int, default=5)
    ap.add_argument("--threads", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--skip-synthetic", action="store_true")
    args = ap.parse_args()

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    if os.path.exists(args.out):
        os.remove(args.out)
    with open(args.out, "w") as f:
        f.write(HEADER)

    common = ["--K", str(args.K), "--trials", str(args.trials),
              "--threads", str(args.threads)]
    summary = []

    for name in REAL_ORDER:
        bin_path = os.path.join(args.csr_dir, name + ".bin")
        chunk, mode, cv = schedule_for(bin_path)
        with open(os.path.join(args.csr_dir, name + ".json")) as f:
            meta = json.load(f)
        run(args.binary, ["--matrix", bin_path, *common,
                          "--chunk", str(chunk), "--mode", str(mode)], args.out)
        summary.append((name, meta["family"], meta["rows"], meta["nnz"], cv, chunk, mode))

    if not args.skip_synthetic:
        for n, d, seed in SYNTH:
            tag = f"synthetic_N{n}_d{d:g}"
            bin_path = os.path.join(args.csr_dir, tag + ".bin")
            subprocess.run([args.binary, "--synthetic", str(n), str(d), str(seed),
                            "--dump", bin_path, "--trials", "1"],
                           check=True, stdout=subprocess.DEVNULL)
            chunk, mode, cv = schedule_for(bin_path)
            run(args.binary, ["--matrix", bin_path, *common,
                              "--chunk", str(chunk), "--mode", str(mode)], args.out)
            summary.append((tag, "synthetic", n, None, cv, chunk, mode))

    print("\nmatrix | family | rows | nnz | row_nnz_cv | chunk | mode")
    for row in summary:
        print(" | ".join(str(x) for x in row))


if __name__ == "__main__":
    main()
