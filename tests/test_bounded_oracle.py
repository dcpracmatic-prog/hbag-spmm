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
def test_bounded_C_bit_exact_to_plain_kernel(seed):
    # Same operations, same order, same FMA choice (fmaf iff __FMA__, which
    # is also when GCC contracts the plain kernel). So C must match bitwise.
    A, B = _case(seed)
    C, Bound = hbag.spmm_hbag_bounded(A, B)
    P = hbag.spmm_hbag(A, B)
    assert np.array_equal(C, P), f"max diff {np.abs(C - P).max()}"
    assert np.all(np.abs(C.astype(np.float64) - P) <= Bound)


def _big_case(seed, n=3000, k=16, density=0.01):
    # Enough rows that schedule(dynamic,64) really splits work across threads.
    rng = np.random.default_rng(seed)
    A = sp_random(n, n, density=density, format="csr", dtype=np.float32,
                  random_state=seed)
    B = rng.standard_normal((n, k)).astype(np.float32)
    return A, B


@pytest.mark.parametrize("seed", [1, 2])
def test_omp_bounded_equals_serial_bitwise(seed):
    A, B = _big_case(seed)
    C, Bound = hbag.spmm_hbag_bounded(A, B)
    Co, Bo = hbag.spmm_hbag_bounded_omp(A, B)
    assert np.array_equal(C, Co)
    assert np.array_equal(Bound, Bo)


@pytest.mark.parametrize("seed", SEEDS)
def test_omp_bound_contains_real_error(seed):
    A, B = _case(seed)
    C, Bound = hbag.spmm_hbag_bounded_omp(A, B)
    bad, nonzero = _check(C, Bound, _exact(A, B))
    assert nonzero > 0
    assert not bad, f"bound does not contain real error: {bad[:5]}"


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
