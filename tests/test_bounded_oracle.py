"""Oracle test for spmm_hbag_bounded: the bound must contain the real error.

Reference: exact SpMM over Fraction (rr_pf.oracle.ExactCSR). Every float32
value is converted with Fraction(float(v)), which is its exact binary value.
Inputs are random float32 with full mantissas, so rounding error is nonzero.

Mutants (zeroed bound, bound scaled by 1e-12) must be caught by the same
check; otherwise the check is not an oracle.
"""
from fractions import Fraction

import numpy as np
import pytest
from scipy.sparse import random as sp_random

import hbag

oracle = pytest.importorskip("rr_pf.oracle")

SEEDS = [11, 22, 33, 44, 55, 66]


def _case(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(20, 60))
    m = int(rng.integers(20, 60))
    k = int(rng.integers(1, 6))
    density = float(rng.uniform(0.05, 0.3))
    A = sp_random(n, m, density=density, format="csr", dtype=np.float32,
                  random_state=seed)
    B = rng.standard_normal((m, k)).astype(np.float32)
    B *= np.float32(10.0 ** rng.uniform(-3, 3))
    return A, B


def _exact(A, B):
    M = oracle.ExactCSR(
        A.shape, A.indptr, A.indices,
        [Fraction(float(v)) for v in A.data],
    )
    cols = [M.matvec([Fraction(float(B[j, c])) for j in range(B.shape[0])])
            for c in range(B.shape[1])]
    n, k = A.shape[0], B.shape[1]
    return [[cols[c][i] for c in range(k)] for i in range(n)]


def _check(C, Bound, Y):
    """Return (violations, count of entries with nonzero real error)."""
    bad, nonzero = [], 0
    for i in range(C.shape[0]):
        for c in range(C.shape[1]):
            err = abs(Fraction(float(C[i, c])) - Y[i][c])
            if err != 0:
                nonzero += 1
            if err > Fraction(float(Bound[i, c])):
                bad.append((i, c, float(err), float(Bound[i, c])))
    return bad, nonzero


@pytest.mark.parametrize("seed", SEEDS)
def test_bound_contains_real_error(seed):
    A, B = _case(seed)
    C, Bound = hbag.spmm_hbag_bounded(A, B)
    assert C.dtype == np.float32 and Bound.dtype == np.float64
    assert np.all(np.isfinite(Bound)) and np.all(Bound >= 0)
    assert C.shape == Bound.shape == (A.shape[0], B.shape[1])

    Y = _exact(A, B)
    bad, nonzero = _check(C, Bound, Y)
    assert nonzero > 0, "vacuous case: no rounding error produced"
    assert not bad, f"bound does not contain real error: {bad[:5]}"


@pytest.mark.parametrize("seed", SEEDS)
def test_bounded_C_within_bound_of_plain_kernel(seed):
    # The two kernels run the same operations in the same order, but the
    # compiler may contract a*b+c into an FMA in one and not the other, so
    # they are not bit-identical. The difference must stay inside the bound.
    A, B = _case(seed)
    C, Bound = hbag.spmm_hbag_bounded(A, B)
    P = hbag.spmm_hbag(A, B).astype(np.float64)
    diff = np.abs(C.astype(np.float64) - P)
    assert np.all(diff <= Bound), f"max diff {diff.max()} vs bound {Bound.min()}"


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("mutant", ["zeroed", "scaled_1e-12"])
def test_oracle_catches_broken_bound(seed, mutant):
    A, B = _case(seed)
    C, Bound = hbag.spmm_hbag_bounded(A, B)
    Y = _exact(A, B)
    broken = np.zeros_like(Bound) if mutant == "zeroed" else Bound * 1e-12
    bad, nonzero = _check(C, broken, Y)
    assert nonzero > 0
    assert bad, f"oracle failed to catch mutant {mutant}"
