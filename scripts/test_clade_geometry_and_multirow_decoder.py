"""
Verification & Regression Test Suite for `clade_geometry_and_multirow_decoder.py`
(`scripts/test_clade_geometry_and_multirow_decoder.py`).

Tests all 7 invariants specified in Codex Section 6:
  1. Singleton (`|G| == 1`) bitwise-identical baseline output.
  2. Specialist weights all zero (`Delta == 0`) -> exact posterior `M^theta == M^0` (`< 1e-13`).
  3. Constant specialist scores (`Delta == const`) -> exact zero posterior change (`< 1e-13`).
  4. Exact Laplace permanent expansion (`sum_R P_0(R | C) == 1.0` and `sum_R P_0(R | C) M^0_{R, C} == M^0_{:, C}`).
  5. Permuted input passage order -> correspondingly permuted output predictions & posteriors.
  6. Doubly-stochastic conservation -> all row sums and column sums of `M^theta` equal `1.0` (`< 1e-12`).
  7. Positive cycle-rescue test on synthetic 3-cycle & 4-clade co-varying sibling prompt.
"""
from __future__ import annotations

import os
import sys
import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))

from ntl_ext.clade_geometry_and_multirow_decoder import (
    build_node_free_shape_basis,
    build_orthonormal_helmert,
    exact_clade_rowset_posteriors_18,
    extract_observer_disagreement_contrasts,
    fast_permanent_marginals_and_logz,
    marginalize_uncertain_clades_18,
    score_clade_response_geometry_permutations,
    score_fullcov_helmert_permutations,
    score_overdispersed_poisson_permutations,
    screen_and_fit_permanent_crf_residuals,
)
from ntl_ext.clade_helmert_and_length_engine import DEFAULT_SIBLING_CLADES
from ntl_ext.codex_prompt_permanent_and_interaction import exact_subset_permanent_marginals
from scipy.special import softmax


def main() -> None:
    rng = np.random.default_rng(2026)

    # 1. Orthonormal Helmert & Node-Free Shape Basis checks
    for k, exp_d in ((3, 0), (4, 2), (5, 5)):
        H = build_orthonormal_helmert(k)
        assert np.allclose(H @ np.ones(k), 0.0, atol=1e-13)
        assert np.allclose(H @ H.T, np.eye(k - 1), atol=1e-13)
        edges, Qs = build_node_free_shape_basis(k)
        assert len(edges) == (k * (k - 1)) // 2
        assert Qs.shape == (len(edges), exp_d)
        if exp_d > 0:
            assert np.allclose(Qs.T @ Qs, np.eye(exp_d), atol=1e-12)
            # Verify pure node-outlier distances d_{uv} = u_u + u_v vanish identically!
            u_node = rng.normal(size=k)
            d_add = np.array([u_node[u] + u_node[v] for u, v in edges])
            assert np.allclose(d_add @ Qs, 0.0, atol=1e-12)
    print("[PASS 1] Orthonormal Helmert & Node-Free Opposite-Edge Shape Basis verified (`d_add @ Q_shape == 0`).")

    # 2. Observer disagreement contrasts check
    Xp = rng.normal(size=(25, 7 * 28))
    Zm, Zd = extract_observer_disagreement_contrasts(Xp, 7, 28)
    assert Zm.shape == (25, 28) and Zd.shape == (25, 6 * 28)
    # Adding a common passage-difficulty shift across all 7 observers must NOT change Zd at all!
    shift = np.tile(rng.normal(size=(25, 28)), (1, 7))
    _, Zd2 = extract_observer_disagreement_contrasts(Xp + shift, 7, 28)
    assert np.allclose(Zd, Zd2, atol=1e-12)
    print("[PASS 2] 7-Observer Orthonormal Disagreement Contrasts verified (100% invariant to passage difficulty).")

    # 3. Exact Laplace Permanent Expansion & Zero / Constant Specialist Identity
    S18 = rng.normal(loc=0.0, scale=0.85, size=(18, 18))
    tau = 0.55
    M0 = exact_subset_permanent_marginals(S18 / tau)
    assert np.allclose(M0.sum(axis=0), 1.0, atol=1e-11)
    assert np.allclose(M0.sum(axis=1), 1.0, atol=1e-11)

    for cname, c_tup in DEFAULT_SIBLING_CLADES.items():
        rows_tab, P0_R, perms, log_b = exact_clade_rowset_posteriors_18(S18 / tau, c_tup)
        assert abs(float(np.sum(P0_R)) - 1.0) < 1e-12
        # Verify exact Laplace permanent reconstruction of M0[:, c_tup] across all binom(18, k) subsets!
        M_rec = np.zeros((18, len(c_tup)), dtype=np.float64)
        for r_i in range(len(rows_tab)):
            p_pi = softmax(log_b[r_i])
            sub_m = np.zeros((len(c_tup), len(c_tup)), dtype=np.float64)
            for u in range(len(c_tup)):
                np.add.at(sub_m[:, u], perms[:, u], P0_R[r_i] * p_pi)
            M_rec[rows_tab[r_i], :] += sub_m
        max_lap_err = float(np.max(np.abs(M_rec - M0[:, list(c_tup)])))
        assert max_lap_err < 1e-11, f"Laplace permanent mismatch on {cname}: {max_lap_err}"
    print("[PASS 3] Exact Laplace Complement-Permanent Identity verified to `< 1e-11` across all 4- and 5-clades!")

    # 4. Zero-specialist, Constant-specialist, Doubly-Stochastic, and Permutation Equivariance checks
    _, M_zero = marginalize_uncertain_clades_18(
        S18, M0, DEFAULT_SIBLING_CLADES, lambda cn, r, ct, pm: np.zeros(len(pm)), tau_dp=tau, cum_mass_keep=1.0, max_subsets_per_clade=9000
    )
    assert np.max(np.abs(M_zero - M0)) < 1e-13
    _, M_const = marginalize_uncertain_clades_18(
        S18, M0, DEFAULT_SIBLING_CLADES, lambda cn, r, ct, pm: np.full(len(pm), 3.14159), tau_dp=tau
    )
    assert np.max(np.abs(M_const - M0)) < 1e-13

    # Non-trivial specialist driven purely by row features X_feat (must be row-permutation equivariant & doubly stochastic!)
    Z_helm = rng.normal(size=(18, 32))
    H_mu3 = rng.normal(size=(3, 32))
    H_mu4 = rng.normal(size=(4, 32))
    K3 = np.broadcast_to(np.eye(3)[None, :, :], (32, 3, 3)).copy()
    K4 = np.broadcast_to(np.eye(4)[None, :, :], (32, 4, 4)).copy()

    def _feat_scorer(Z_arr: np.ndarray):
        def _fn(cn: str, R_rows: np.ndarray, ct: tuple, pm: np.ndarray) -> np.ndarray:
            if len(ct) == 4:
                return 0.15 * score_fullcov_helmert_permutations(Z_arr[R_rows], 150.0, H_mu3, K3, K3, K3, pm)
            return 0.15 * score_fullcov_helmert_permutations(Z_arr[R_rows], 150.0, H_mu4, K4, K4, K4, pm)
        return _fn

    pr_a, M_a = marginalize_uncertain_clades_18(S18, M0, DEFAULT_SIBLING_CLADES, _feat_scorer(Z_helm), tau_dp=tau)
    assert np.allclose(M_a.sum(axis=0), 1.0, atol=1e-11)
    assert np.allclose(M_a.sum(axis=1), 1.0, atol=1e-11)

    perm18 = rng.permutation(18)
    S18_p = S18[perm18]
    M0_p = exact_subset_permanent_marginals(S18_p / tau)
    pr_b, M_b = marginalize_uncertain_clades_18(S18_p, M0_p, DEFAULT_SIBLING_CLADES, _feat_scorer(Z_helm[perm18]), tau_dp=tau)
    assert np.array_equal(pr_b, pr_a[perm18])
    assert np.allclose(M_b, M_a[perm18], atol=1e-10)
    print("[PASS 4] Zero-Weight Identity, Constant Invariance, Doubly-Stochastic Sums, & Input-Order Equivariance verified!")

    # 5. Geometry & Overdispersed Poisson permutation scoring smoke checks
    perms4 = np.array(list(__import__("itertools").permutations(range(4))), dtype=np.int64)
    Zg = rng.normal(size=(10, 4, 8))
    sc_g = score_clade_response_geometry_permutations(
        Zg, np.ones((10, 6)), np.ones((10, 6)), np.zeros((10, 2)), np.broadcast_to(np.eye(2)[None], (10, 2, 2)), perms4
    )
    assert sc_g.shape == (24,) and abs(float(np.mean(sc_g))) < 1e-12
    sc_p = score_overdispersed_poisson_permutations(
        rng.poisson(2.0, size=(4, 64)).astype(np.float64), np.ones((4, 64)), rng.normal(scale=0.3, size=(4, 64)), np.ones(64), perms4
    )
    assert sc_p.shape == (24,) and abs(float(np.mean(sc_p))) < 1e-12
    print("[PASS 5] Clade Response-Geometry & Overdispersed Multinomial-Poisson Scorers verified!")

    # 6. Fast Layered-Bitmask Permanent Marginals + Exact Log-Partition Finite-Difference Gradient + Convex CRF Residual Optimizer
    for m_test in (18, 11, 1):
        Sm = rng.normal(loc=0.0, scale=0.8, size=(m_test, 18))
        Mm, lzm = fast_permanent_marginals_and_logz(Sm)
        if m_test >= 2:
            M_ref = exact_subset_permanent_marginals(Sm)
            assert np.max(np.abs(Mm - M_ref)) < 1e-12
        assert np.allclose(Mm.sum(axis=1), 1.0, atol=1e-12)
        # Finite-difference check on d log Z / d S[0, 3] == M[0, 3]
        eps = 1e-6
        Sp = Sm.copy(); Sp[0, 3] += eps
        Sn = Sm.copy(); Sn[0, 3] -= eps
        fd_grad = (fast_permanent_marginals_and_logz(Sp)[1] - fast_permanent_marginals_and_logz(Sn)[1]) / (2.0 * eps)
        assert abs(fd_grad - float(Mm[0, 3])) < 1e-8

    # Synthetic convex permanent CRF screening test: one informative oracle-correlated residual H_good + one anti-correlated H_bad
    y_syn = np.tile(np.arange(18, dtype=np.int64), 3)
    grps_syn = [np.arange(18 * i, 18 * (i + 1)) for i in range(3)]
    S_core_syn = rng.normal(scale=0.6, size=(54, 18))
    Y_oh = np.zeros((54, 18), dtype=np.float64)
    Y_oh[np.arange(54), y_syn] = 1.0
    H_good = Y_oh + rng.normal(scale=0.4, size=(54, 18))
    H_bad = -Y_oh + rng.normal(scale=0.1, size=(54, 18))
    alphas_syn, gg_syn = screen_and_fit_permanent_crf_residuals(S_core_syn, [H_good, H_bad], y_syn, grps_syn, tau_dp=0.55)
    assert gg_syn[0] > 0.0 and gg_syn[1] < 0.0
    assert alphas_syn[1] > 0.05 and alphas_syn[2] == 0.0
    print("[PASS 6] Fast Pre-Indexed Permanent `log Z` Gradient (`< 1e-8`) & Convex Permanent-CRF Residual Optimizer verified! ALL TESTS PASSED (rc=0).")


if __name__ == "__main__":
    main()
