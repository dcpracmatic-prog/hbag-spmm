"""Agrega las corridas de tools/run_real_bench.py en una tabla markdown.

Uso: python3 tools/aggregate_real_bench.py results/real_matrices_2core_run*.csv > results/real_matrices_summary.md

Por (matriz, kernel): mediana del tiempo (ms) y del speedup frente a std entre
las pasadas, rango min-max del speedup, y el max_rel_err maximo observado.
"""
import csv
import json
import os
import statistics as st
import sys
from collections import OrderedDict

KERNELS = ["std", "hbag_core", "omp", "omp64", "omp64_adaptive"]
CSR_DIR = "/home/user/data/csr"

paths = sys.argv[1:]
rows = OrderedDict()
for p in paths:
    with open(p) as f:
        for r in csv.DictReader(f):
            rows.setdefault(r["matrix"], []).append(r)

print("| Matriz | Familia | Filas | nnz | CV nnz/fila | Kernel | t mediana (ms) | Speedup vs std (mediana) | Rango speedup | max_err abs (máx) | max_rel_err (máx) |")
print("|---|---|---|---|---|---|---|---|---|---|---|")
for name, recs in rows.items():
    meta = {}
    jp = os.path.join(CSR_DIR, name + ".json")
    if os.path.exists(jp):
        with open(jp) as f:
            meta = json.load(f)
    family = meta.get("family", "sintetica")
    nrows = recs[0]["rows"]
    nnz = recs[0]["nnz"]
    cv = meta.get("row_nnz_cv")
    cv_s = f"{cv:.2f}" if cv is not None else "-"
    if name.startswith("synthetic"):
        family = "sintetica"
    for k in KERNELS:
        kr = [r for r in recs if r["kernel"] == k]
        t = [float(r["t_ms"]) for r in kr]
        s = [float(r["speedup_vs_std"]) for r in kr]
        rel = [float(r["max_rel_err"]) for r in kr if "max_rel_err" in r]
        rel_s = f"{max(rel):.2e}" if rel else "n/a"
        ab = [float(r["max_err"]) for r in kr]
        ab_s = f"{max(ab):.2e}"
        print(f"| {name} | {family} | {int(float(nrows)):,} | {int(float(nnz)) if nnz != 'None' else 'n/a'} | {cv_s} | {k} | {st.median(t):.3f} | {st.median(s):.2f}x | {min(s):.2f}-{max(s):.2f}x | {ab_s} | {rel_s} |")
