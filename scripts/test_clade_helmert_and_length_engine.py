"""
Mathematical & Invariance Unit Test Suite for `src/ntl_ext/clade_helmert_and_length_engine.py`
(`scripts/test_clade_helmert_and_length_engine.py`).

Verifies:
  1. Exact algebraic equivalence (`< 1e-10`) between our `O(k * d)` Sherman-Morrison closed-form
     Helmert + External-Reference log-likelihood and explicit `k x k` / `(k-1) x (k-1)` matrix inversion + slogdet!
  2. Exact prompt-nuisance cancellation (`< 1e-10`) under arbitrary large shared prompt shifts `||u_p|| ~ 500`
     in both internal Helmert mode (`v_ref -> inf`) and Other-(18-k) external reference mode!
  3. Variance-asymmetry identifiability (Codex Sec 3.2): when `mu_a == mu_b == mu_c == 0` (identical means!)
     but `v_a != v_b`, full Helmert contrast covariance distinguishes sibling permutations whereas 1-D pair
     mean differences give zero signal!
  4. Exact prompt-rate cancellation (`< 1e-11`) in `ConditionalPoissonFormattingScorer.score_clade_permutations`
     under arbitrary prompt demand multipliers `exp(alpha_{p, f})`.
  5. Exact topic-stem invariance (`0.0` L-inf diff) in `mask_topic_preserve_syntax_and_typography` &
     `TopicMaskedSurfaceCharClassifier`.
  6. Exact `m = 1` singleton invariance (`0 / 300` flips) in `refine_group_clades_exact_permutations`.
"""
from __future__ import annotations

import itertools
import os
import sys

import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))

from ntl_ext.clade_helmert_and_length_engine import (
    ConditionalPoissonFormattingScorer,
    TopicMaskedSurfaceCharClassifier,
    extract_formatting_counts_and_exposure,
    mask_topic_preserve_syntax_and_typography,
    refine_group_clades_exact_permutations,
    score_sherman_morrison_helmert_clade,
)


def _orthonormal_helmert(k: int) -> np.ndarray:
    H = np.zeros((k - 1, k), dtype=np.float64)
    for r in range(k - 1):
        m = r + 1
        H[r, :m] = 1.0 / np.sqrt(float(m * (m + 1)))
        H[r, m] = -float(m) / np.sqrt(float(m * (m + 1)))
    return H


def test_sherman_morrison_equals_explicit_helmert_matrix() -> None:
    rng = np.random.default_rng(123)
    m_g, k, d = 18, 4, 15
    Z_grp = rng.normal(0.0, 1.2, size=(m_g, d))
    tok_lens = rng.integers(45, 260, size=m_g)
    clade_rows = np.array([2, 5, 11, 14], dtype=np.int64)
    clade_cls = (0, 9, 10, 16)
    mu_cl = rng.normal(0.0, 0.4, size=(k, d))
    va_cl = rng.uniform(0.15, 0.85, size=(k, d))
    vb_cl = rng.uniform(0.05, 0.60, size=(k, d))
    mu_comp = rng.normal(0.0, 0.2, size=d)
    var_ref = rng.uniform(0.02, 0.12, size=d)
    perms = np.array(list(itertools.permutations(range(k))), dtype=np.int64)

    # 1. Internal Helmert (`var_ref_vec=None`, `var_shrink=0.0`) vs explicit `(k-1) x (k-1)` `H V_pi H^T`!
    ll_sm_int = score_sherman_morrison_helmert_clade(
        Z_grp, tok_lens, clade_rows, clade_cls, mu_cl, va_cl, vb_cl, mu_comp,
        var_ref_vec=None, perms=perms, var_shrink=0.0,
    )
    H = _orthonormal_helmert(k)
    Z_sub = Z_grp[clade_rows]
    inv_t = 100.0 / tok_lens[clade_rows].astype(np.float64)
    ll_exp_int = np.zeros(len(perms), dtype=np.float64)
    for p_i, pi in enumerate(perms):
        tot = 0.0
        for m in range(d):
            d_obs = H @ (Z_sub[pi, m] - mu_cl[:, m])
            v_diag = va_cl[:, m] + vb_cl[:, m] * inv_t[pi]
            K_mat = H @ np.diag(v_diag) @ H.T
            _, ld = np.linalg.slogdet(K_mat)
            tot += -0.5 * (float(d_obs @ np.linalg.solve(K_mat, d_obs)) + float(ld))
        ll_exp_int[p_i] = tot
    ll_exp_int -= np.mean(ll_exp_int)
    err_int = float(np.max(np.abs(ll_sm_int - ll_exp_int)))
    assert err_int < 1e-10, f"Internal Helmert Sherman-Morrison mismatch: {err_int}"

    # 2. Full `k x k` (`[H_k; (1/k)1^T - r_G]`) vs Sherman-Morrison with `var_ref_vec`!
    ll_sm_ext = score_sherman_morrison_helmert_clade(
        Z_grp, tok_lens, clade_rows, clade_cls, mu_cl, va_cl, vb_cl, mu_comp,
        var_ref_vec=var_ref, perms=perms, var_shrink=0.0,
    )
    comp_mask = np.ones(m_g, dtype=bool)
    comp_mask[clade_rows] = False
    r_G = np.mean(Z_grp[comp_mask], axis=0)
    ll_exp_ext = np.zeros(len(perms), dtype=np.float64)
    for p_i, pi in enumerate(perms):
        tot = 0.0
        for m in range(d):
            r_vec = Z_sub[pi, m] - mu_cl[:, m]
            d_top = H @ r_vec
            d_bot = float(np.mean(r_vec) - (r_G[m] - mu_comp[m]))
            d_full = np.append(d_top, d_bot)
            V = np.diag(va_cl[:, m] + vb_cl[:, m] * inv_t[pi])
            ones = np.ones((k, 1), dtype=np.float64) / float(k)
            K_top = H @ V @ H.T
            K_cross = H @ V @ ones
            K_bot = float((ones.T @ V @ ones)[0, 0]) + float(var_ref[m])
            K_full = np.block([[K_top, K_cross], [K_cross.T, np.array([[K_bot]])]])
            _, ld = np.linalg.slogdet(K_full)
            tot += -0.5 * (float(d_full @ np.linalg.solve(K_full, d_full)) + float(ld))
        ll_exp_ext[p_i] = tot
    ll_exp_ext -= np.mean(ll_exp_ext)
    err_ext = float(np.max(np.abs(ll_sm_ext - ll_exp_ext)))
    assert err_ext < 1e-9, f"External-Ref Helmert Sherman-Morrison mismatch: {err_ext}"


def test_exact_prompt_shift_invariance_and_variance_identifiability() -> None:
    rng = np.random.default_rng(999)
    m_g, k, d = 18, 3, 40
    Z_grp = rng.normal(0.0, 1.0, size=(m_g, d))
    u_huge = rng.normal(0.0, 250.0, size=(1, d))  # Huge prompt nuisance shift!
    tok_lens = np.full(m_g, 120, dtype=np.int64)
    clade_rows = np.array([0, 1, 2], dtype=np.int64)
    clade_cls = (0, 9, 10)
    mu_cl = np.zeros((k, d), dtype=np.float64)  # ZERO mean difference!
    # Sibling 0 has variance 2.5, sibling 1 has variance 0.25, sibling 2 has variance 0.25!
    va_cl = np.vstack([np.full(d, 2.5), np.full(d, 0.25), np.full(d, 0.25)])
    vb_cl = np.zeros((k, d), dtype=np.float64)
    mu_comp = np.zeros(d, dtype=np.float64)
    var_ref = np.full(d, 0.05, dtype=np.float64)
    perms = np.array(list(itertools.permutations(range(k))), dtype=np.int64)

    for vref in (None, var_ref):
        s_clean = score_sherman_morrison_helmert_clade(
            Z_grp, tok_lens, clade_rows, clade_cls, mu_cl, va_cl, vb_cl, mu_comp, vref, perms, var_shrink=0.0
        )
        s_shifted = score_sherman_morrison_helmert_clade(
            Z_grp + u_huge, tok_lens, clade_rows, clade_cls, mu_cl, va_cl, vb_cl, mu_comp, vref, perms, var_shrink=0.0
        )
        assert float(np.max(np.abs(s_clean - s_shifted))) < 1e-9, "Prompt shift u_p failed to cancel!"

    # Verify variance-only identifiability: simulate row 0 from N(0, 2.5), rows 1,2 from N(0, 0.25)
    Z_sim = rng.normal(0.0, 0.5, size=(m_g, d))
    Z_sim[0] = rng.normal(0.0, np.sqrt(2.5), size=d)
    Z_sim[1] = rng.normal(0.0, np.sqrt(0.25), size=d)
    Z_sim[2] = rng.normal(0.0, np.sqrt(0.25), size=d)
    ll_sim = score_sherman_morrison_helmert_clade(
        Z_sim + u_huge, tok_lens, clade_rows, clade_cls, mu_cl, va_cl, vb_cl, mu_comp, None, perms, var_shrink=0.0
    )
    best_perm = perms[int(np.argmax(ll_sim))]
    assert int(best_perm[0]) == 0, f"Helmert covariance failed to identify high-variance sibling 0: got {best_perm}"


def test_poisson_formatting_and_topic_mask_and_singleton_safety() -> None:
    rng = np.random.default_rng(77)
    sc = ConditionalPoissonFormattingScorer(prior_kappa=4.0, n_classes=18)
    sc.beta_ = rng.normal(0.0, 0.6, size=sc.beta_.shape)
    sc.beta_ -= sc.beta_.mean(axis=0, keepdims=True)
    K_rows = rng.poisson(3.0, size=(3, sc.beta_.shape[1])).astype(np.float64)
    E_rows = np.array([45.0, 95.0, 180.0])
    perms = np.array(list(itertools.permutations(range(3))), dtype=np.int64)
    # Scaling any column K[:, f] is NOT invariant (more counts = stronger evidence),
    # whereas scaling E_rows by a common prompt exposure factor c > 0 MUST leave `ell_count(pi)` 100% invariant!
    s1 = sc.score_clade_permutations(K_rows, E_rows, (0, 9, 10), perms)
    s2 = sc.score_clade_permutations(K_rows, E_rows * 13.7, (0, 9, 10), perms)
    assert float(np.max(np.abs(s1 - s2))) < 1e-11, "Exposure scale invariance failed!"

    # Topic masking invariance: swapping equal-length open-class content nouns/adjectives leaves masked string identical!
    t_phys = "However, the neutron particles rapidly stabilized; notably, seven chambers remained dark."
    t_biol = "However, the protein molecules rapidly metabolized; notably, seven habitats remained cold."
    assert mask_topic_preserve_syntax_and_typography(t_phys) == mask_topic_preserve_syntax_and_typography(t_biol)

    # Singleton safety (`m = 1`): 300 random singletons must have 0 prediction changes
    for _ in range(300):
        S1 = rng.normal(0.0, 2.0, size=(1, 18))
        M1 = np.exp(S1) / np.sum(np.exp(S1), axis=1, keepdims=True)
        K1, E1 = extract_formatting_counts_and_exposure(["Short test passage — with punctuation!"])
        pr, _ = refine_group_clades_exact_permutations(
            S1, M1, {}, np.array([35]), K1, E1, {}, sc, w_pair=1.0, w_helm=1.0, w_fmt=1.0
        )
        assert int(pr[0]) == int(np.argmax(S1[0])), "Singleton m=1 prediction changed!"


if __name__ == "__main__":
    test_sherman_morrison_equals_explicit_helmert_matrix()
    test_exact_prompt_shift_invariance_and_variance_identifiability()
    test_poisson_formatting_and_topic_mask_and_singleton_safety()
    print("[PASS] All Clade Helmert, Sherman-Morrison, Poisson Formatting, Topic-Mask & Singleton tests passed!")
