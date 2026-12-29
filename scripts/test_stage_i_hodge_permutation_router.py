"""
Unit Test Suite for Stage I Hodge Graph-Laplacian Permutation-Consistent Router,
Conditional Gaussian Quadratic Sibling Scorer, and Doubly-Stochastic Marginal Updater
(`scripts/test_stage_i_hodge_permutation_router.py`).
"""
from __future__ import annotations

import os
import sys
import numpy as np
from scipy.special import softmax

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))

from ntl_ext.stage_i_hodge_permutation_router import (
    apply_doubly_stochastic_hodge_update,
    build_hierarchical_parameter_map,
    compute_relative_length_restoration,
    fit_hodge_permutation_crf,
    hodge_permutation_design,
    permutation_marginal_matrix,
    score_conditional_gaussian_pair,
)


def test_zero_weight_and_exact_unary_recovery() -> None:
    rng = np.random.default_rng(101)
    for k in (2, 3, 4):
        S0 = rng.normal(0.0, 1.4, size=(k, k))
        S_alt = rng.normal(0.0, 1.6, size=(k, k))

        def _edge_fn(ua: int, ub: int, ri: int, rj: int) -> np.ndarray:
            d0 = (S0[ri, ua] + S0[rj, ub]) - (S0[ri, ub] + S0[rj, ua])
            da = (S_alt[ri, ua] + S_alt[rj, ub]) - (S_alt[ri, ub] + S_alt[rj, ua])
            # Channel 0: conservative unary replacement; Channel 1: non-conservative 3-cycle curl perturbation
            curl = np.sin(ri + 2 * ua) - np.sin(rj + 2 * ua) - (np.sin(ri + 2 * ub) - np.sin(rj + 2 * ub)) + (0.4 if (ua == 0 and ub == 1 and ri < rj) else (-0.4 if (ua == 0 and ub == 1 and ri > rj) else 0.0))
            return np.array([da - d0, curl], dtype=np.float64)

        perms, base, H = hodge_permutation_design(S0, _edge_fn)

        # 1. Zero specialist weight reproduces baseline permutation probabilities to < 1e-15
        p_zero = softmax(base + H @ np.zeros(2))
        p_base = softmax(base)
        assert np.max(np.abs(p_zero - p_base)) < 1e-15, f"Zero-weight mismatch for k={k}"

        # 2. Routing weight [1.0, 0.0] recovers alternate unary permutation probabilities to < 1e-13!
        ci = np.arange(k)[None, :]
        alt_true = np.sum(S_alt[perms, ci], axis=1)
        alt_true -= np.mean(alt_true)
        p_routed = softmax(base + H @ np.array([1.0, 0.0]))
        p_alt_true = softmax(alt_true)
        err = float(np.max(np.abs(p_routed - p_alt_true)))
        assert err < 1e-13, f"Exact unary replacement error={err} for k={k}"


def test_doubly_stochastic_marginal_preservation_and_singleton_safety() -> None:
    rng = np.random.default_rng(202)
    # Construct a valid 6x6 doubly-stochastic baseline matrix M0 via convex combination of permutations
    M0 = np.zeros((6, 6), dtype=np.float64)
    for _ in range(15):
        p = rng.permutation(6)
        oh = np.zeros((6, 6))
        oh[np.arange(6), p] = 1.0
        M0 += rng.uniform(0.1, 1.0) * oh
    M0 /= np.sum(M0[0])  # exact row sums = 1, col sums = 1

    S_sub = rng.normal(0.0, 1.0, size=(4, 4))
    perms, base, H = hodge_permutation_design(S_sub, lambda ua, ub, ri, rj: np.array([(ri - rj) * (ub - ua)], dtype=np.float64))
    M_b = permutation_marginal_matrix(perms, base)
    M_h = permutation_marginal_matrix(perms, base + H @ np.array([0.8]))

    M_upd = apply_doubly_stochastic_hodge_update(M0, [0, 2, 3, 5], [1, 2, 4, 5], M_b, M_h)
    assert np.all(M_upd >= -1e-15), "Negative marginal entry!"
    assert np.max(np.abs(M_upd.sum(axis=1) - 1.0)) < 1e-14, "Row sums broken!"
    assert np.max(np.abs(M_upd.sum(axis=0) - 1.0)) < 1e-14, "Column sums broken!"

    # Zero-delta exact preservation
    M_id = apply_doubly_stochastic_hodge_update(M0, [0, 2, 3, 5], [1, 2, 4, 5], M_b, M_b)
    assert np.max(np.abs(M_id - M0)) == 0.0

    # Singleton relative length restoration == exact 0.0
    Bw = rng.normal(size=(5, 3))
    Wt = rng.normal(size=(3, 18))
    L_sing = compute_relative_length_restoration(Bw, Wt, [[0], [1], [2], [3], [4]])
    assert float(np.max(np.abs(L_sing))) == 0.0, "Singleton relative length must be identically 0.0!"


def test_conditional_gaussian_antisymmetry_and_crf_fit() -> None:
    rng = np.random.default_rng(303)
    Z = rng.normal(size=(8, 64))
    gsum = Z.sum(axis=0)
    w = rng.normal(size=64)
    Lv = rng.normal(size=(64, 6))
    Rv = rng.normal(size=(64, 6))
    ma = rng.normal(size=64)
    s_ij = score_conditional_gaussian_pair(Z[1], Z[4], gsum, 8, w, Lv, Rv, ma)
    s_ji = score_conditional_gaussian_pair(Z[4], Z[1], gsum, 8, w, Lv, Rv, ma)
    assert abs(s_ij + s_ji) < 1e-12, f"Conditional Gaussian must be strictly odd: {s_ij} vs {s_ji}"

    pen, imap = build_hierarchical_parameter_map(2, [(0, (0, 9)), (0, (9, 10)), (1, (7, 8))])
    exs = []
    for _ in range(12):
        S0 = rng.normal(0.0, 0.5, size=(3, 3))
        perms, base, H = hodge_permutation_design(S0, lambda ua, ub, ri, rj: rng.normal(size=len(pen)) if ri < rj else -rng.normal(size=len(pen)))
        # Enforce exact antisymmetry in synthetic design test
        E_mat = rng.normal(size=(3, 3, len(pen)))
        E_mat = E_mat - np.swapaxes(E_mat, 0, 1)
        perms, base, H = hodge_permutation_design(S0, lambda ua, ub, ri, rj, E=E_mat: E[ri, rj])
        exs.append((base, H, 0, 1.0))
    th, df_eff = fit_hodge_permutation_crf(exs, pen, lam=10.0)
    assert th.shape == (len(pen),) and 0.0 <= df_eff <= len(pen)


def test_unsorted_clade_order_invariance() -> None:
    """Verify canonicalized `(r1, r2)` edge builder gives identical marginals regardless of clade class ordering."""
    rng = np.random.default_rng(404)
    S_full = rng.normal(0.0, 1.1, size=(6, 18))
    S_alt = rng.normal(0.0, 1.3, size=(6, 18))
    sorted_clade = (0, 9, 10, 16)
    unsorted_clade = (16, 0, 10, 9)
    g_rows = np.array([1, 2, 4, 5], dtype=np.int64)
    specs = [(0, (min(a, b), max(a, b))) for i, a in enumerate(sorted_clade) for b in sorted_clade[i + 1 :]]
    pen, imap = build_hierarchical_parameter_map(1, specs)
    theta = rng.normal(0.0, 0.35, size=len(pen))

    def _marginal_for_clade(ch_c: tuple[int, ...]) -> np.ndarray:
        Sa_sub = S_full[g_rows][:, list(ch_c)]

        def _efn(ua: int, ub: int, ri: int, rj: int) -> np.ndarray:
            ca_o, cb_o = int(ch_c[ua]), int(ch_c[ub])
            ia_a, ib_a = int(g_rows[ri]), int(g_rows[rj])
            pkey = (min(ca_o, cb_o), max(ca_o, cb_o))
            r1, r2 = (ia_a, ib_a) if ca_o < cb_o else (ib_a, ia_a)
            d0 = (S_full[r1, pkey[0]] + S_full[r2, pkey[1]]) - (S_full[r1, pkey[1]] + S_full[r2, pkey[0]])
            da = (S_alt[r1, pkey[0]] + S_alt[r2, pkey[1]]) - (S_alt[r1, pkey[1]] + S_alt[r2, pkey[0]])
            vec = np.zeros(len(pen), dtype=np.float64)
            ig, ic, ip = imap[(0, pkey[0], pkey[1])]
            v = float(da - d0)
            vec[ig] += v
            vec[ic] += v
            vec[ip] += v
            return vec

        perms, base, H = hodge_permutation_design(Sa_sub, _efn)
        M_c = permutation_marginal_matrix(perms, base + H @ theta)
        col_perm = [ch_c.index(c) for c in sorted_clade]
        return M_c[:, col_perm]

    M_sorted = _marginal_for_clade(sorted_clade)
    M_unsorted = _marginal_for_clade(unsorted_clade)
    assert float(np.max(np.abs(M_sorted - M_unsorted))) < 1e-13, "Unsorted clade ordering broke marginal invariance!"


if __name__ == "__main__":
    test_zero_weight_and_exact_unary_recovery()
    test_doubly_stochastic_marginal_preservation_and_singleton_safety()
    test_conditional_gaussian_antisymmetry_and_crf_fit()
    test_unsorted_clade_order_invariance()
    print("[PASS] All Stage I Hodge Permutation-CRF & Conditional Gaussian unit tests passed (< 1e-13)!")
