"""Convierte matrices reales descargadas a CSR binario para tools/real_bench.c.

Entrada (en --src, por defecto /home/user/data):
  web-Google.txt.gz, amazon0302.txt.gz, roadNet-CA.txt.gz   (SNAP, lista de aristas)
  <src>/ss/<name>/<name>.mtx  (SuiteSparse / Matrix Market, FEM y grilla)
    Descarga (espejo UF, el host oficial sparse.tamu.edu puede estar caido):
      curl -fLO https://www.cise.ufl.edu/research/sparse/MM/Boeing/bcsstk36.tar.gz
      (idem bcsstk38, bcsstk39, Boeing/pwtk, McRae/ecology2) y tar xzf en <src>/ss/

Salida (en --dst): <nombre>.bin  +  <nombre>.json (metadatos)
Formato .bin (little-endian):
  int64 rows, cols, nnz
  int32 row_ptr[rows+1]
  int32 col_idx[nnz]
  float32 values[nnz]

Notas de honestidad:
- SNAP no trae valores: se usan valores float32 uniformes en [-1, 1) con
  semilla fija (la estructura es la real; los valores no).
- Las matrices BCSSTK son simetricas: scipy expande la triangular inferior a
  matriz completa. Los valores son los reales del archivo.
- Aristas duplicadas se suman (scipy coo -> csr).
"""
from __future__ import annotations

import argparse
import gzip
import json
import os

import numpy as np
import scipy.io
import scipy.sparse as sp

SNAP = {
    "web-Google": "web-Google.txt.gz",
    "amazon0302": "amazon0302.txt.gz",
    "roadNet-CA": "roadNet-CA.txt.gz",
}
# nombre -> ruta relativa a --src (archivo .mtx ya extraido)
MTX = {
    "bcsstk36": "ss/bcsstk36/bcsstk36.mtx",
    "bcsstk38": "ss/bcsstk38/bcsstk38.mtx",
    "bcsstk39": "ss/bcsstk39/bcsstk39.mtx",
    "pwtk": "ss/pwtk/pwtk.mtx",
    "ecology2": "ss/ecology2/ecology2.mtx",
}


def load_snap(path: str, seed: int = 1) -> sp.csr_matrix:
    n = None
    with gzip.open(path, "rt") as f:
        for line in f:
            if line.startswith("#"):
                if "Nodes:" in line:
                    n = int(line.split("Nodes:")[1].split()[0])
                continue
            break
    edges = np.loadtxt(path, comments="#", dtype=np.int64)
    # Dimension = max id + 1. Some SNAP files have ids above the header's
    # "Nodes:" count (web-Google: header 875713, max id 916427); the SuiteSparse
    # copy of web-Google is 916428 x 916428, so max+1 is the convention used.
    n = max(n or 0, int(edges.max()) + 1)
    rng = np.random.default_rng(seed)
    vals = rng.uniform(-1.0, 1.0, size=len(edges)).astype(np.float32)
    A = sp.coo_matrix((vals, (edges[:, 0], edges[:, 1])), shape=(n, n))
    return A.tocsr()


def load_mtx(path: str) -> sp.csr_matrix:
    # Matrix Market simetrica: mmread expande la triangular a matriz completa.
    A = scipy.io.mmread(path)
    return sp.csr_matrix(A)


def write_bin(A: sp.csr_matrix, out_bin: str) -> dict:
    A = A.astype(np.float32).tocsr()
    A.sum_duplicates()
    # Los .mtx de SuiteSparse traen ceros explicitos; SuiteSparse no los cuenta
    # como no-ceros, asi que se eliminan para que nnz coincida con su listado.
    A.eliminate_zeros()
    A.sort_indices()
    rows, cols = A.shape
    nnz = A.nnz
    assert nnz < 2**31 and rows < 2**31 and cols < 2**31
    with open(out_bin, "wb") as f:
        np.array([rows, cols, nnz], dtype="<i8").tofile(f)
        A.indptr.astype("<i4").tofile(f)
        A.indices.astype("<i4").tofile(f)
        A.data.astype("<f4").tofile(f)
    row_nnz = np.diff(A.indptr).astype(np.float64)
    mean = row_nnz.mean() if rows else 0.0
    cv = float(row_nnz.std() / mean) if mean > 0 else 0.0
    return {
        "rows": int(rows),
        "cols": int(cols),
        "nnz": int(nnz),
        "density": float(nnz / (rows * cols)),
        "row_nnz_mean": float(mean),
        "row_nnz_max": int(row_nnz.max()) if rows else 0,
        "row_nnz_cv": cv,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="/home/user/data")
    ap.add_argument("--dst", default="/home/user/data/csr")
    ap.add_argument("--only", nargs="*", default=None)
    args = ap.parse_args()
    os.makedirs(args.dst, exist_ok=True)

    jobs = []
    for name, fn in SNAP.items():
        jobs.append((name, "snap", os.path.join(args.src, fn), "graph"))
    for name, fn in MTX.items():
        family = "grid" if name == "ecology2" else "fem"
        jobs.append((name, "mtx", os.path.join(args.src, fn), family))

    for name, kind, path, family in jobs:
        if args.only and name not in args.only:
            continue
        if kind == "mtx" and not os.path.exists(path):
            print(f"skip {name}: falta {path}")
            continue
        A = load_snap(path) if kind == "snap" else load_mtx(path)
        meta = write_bin(A, os.path.join(args.dst, name + ".bin"))
        meta.update({"name": name, "family": family, "source": os.path.basename(path)})
        with open(os.path.join(args.dst, name + ".json"), "w") as f:
            json.dump(meta, f, indent=2)
        print(json.dumps(meta))


if __name__ == "__main__":
    main()
