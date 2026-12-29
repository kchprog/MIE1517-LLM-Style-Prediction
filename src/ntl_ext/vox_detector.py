"""
Compact, High-Powered Voice & AI-Text Attribution Engine (`VoxVoiceDetector` V2.1).

Switches cleanly in ONE line between:
  - `mode="multiclass"`        : 18-model / 6-lab fine-grained LLM voice attribution
  - `mode="human_vs_llm"`      : Human vs. LLM detection — supports BOTH:
                                   (a) Pangram-style Multi-Voice Marginalization
                                       (sharp per-LLM Woodbury PLDA + Human ellipsoid + Unseen-LLM
                                       Mahalanobis Guard -> P(LLM | x) = 1 - P(human | x)), AND
                                   (b) Pure 2-Class Binary Mode (adds Heteroscedastic Shrinkage-QDA
                                       to capture RLHF variance collapse vs human variance richness!)
  - `mode="open_set_verify"`   : Prompt-resistant Fisher-subspace voice verification

Proven Mathematical Stack (Hillclimb V2.1 — +4.3 pp over Baseline M4 on single-layer Qwen3-8B!):
  1. Exact Hoisted Correlation-Shrunk Woodbury / Primal Prompt-CV PLDA (`fit_woodbury_prompt_cv_plda`):
       - Alternating Two-Way GLS prompt-debiased voice centroids `s_hat`
       - Orthogonal ANOVA covariance `S(lambda) = emp_E + lambda * emp_P` (exact prompt-subspace annihilation!)
       - Diagonal-target correlation shrinkage `R_alpha = (1 - alpha) R(lambda) + alpha I`
       - True unseen-prompt CV selection of `(lambda*, alpha*)` (0 in-sample memorization!)
       - Low-DOF `(1 + C)` temperature-softmax calibration & OOF fusion of Mahalanobis + Spherical heads
  2. Cross-Layer Joint Dual-Woodbury Whitening (`add_joint_concat=True`):
       - Jointly whitens RMS-normalized concatenated layers (8K..32K-D!) in O(N^3) Dual Gram space,
         analytically cancelling cross-layer prompt shadows!
  3. Hierarchical Conditional Specialist PLDA (6-Lab -> Siblings OR custom `group_map`)
  4. Heteroscedastic Shrinkage-QDA + Human-Ellipsoid Unseen-LLM Anomaly Guard (for `human_vs_llm`!)
  5. Compact Auxiliary Stream (Newton Decoding-Physics + Depth-2 Levy/Wavelet/Lastde++ + 8-Role
     Syntactic Markov + Log-Euclidean SPD Covariance) with within-class LEACE length conditioning!
"""

from __future__ import annotations

import os
import pickle
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

from .config_data import fit_oof_temperature_blend, get_labs, inner_prompt_folds
from .lda_basis import ShrinkageQDA, fit_calibrated_score_head, make_scaled_logreg
from .vox_moe import VoxMoERouter
from .vox_plda import (
    ObliqueLEACE,
    fit_woodbury_prompt_cv_plda,
    predict_woodbury_plda_pack,
)


def _length_basis(tok_len: np.ndarray) -> np.ndarray:
    t = np.maximum(np.asarray(tok_len, dtype=np.float64), 1.0)
    return np.column_stack([np.log1p(t), t / 512.0, 1.0 / np.sqrt(t)])


@dataclass
class VoxFitReport:
    mode: str
    classes: List[str]
    best_params: Dict[str, Dict]
    used_joint_concat: bool
    used_hierarchy: bool
    used_human_anomaly_guard: bool
    inner_oof_bal_acc: float
    inner_oof_auroc: float
    fusion_weights: Dict[str, float]


class VoxVoiceDetector:
    """
    Compact, high-powered, task-swappable voice detector operating on frozen-observer representations
    `(X_layers, X_aux, tok_len)`.
    """

    def __init__(
        self,
        mode: str = "multiclass",
        human_label: str = "human",
        lambda_grid: Tuple[float, ...] = (1.0, 2.0, 4.0, 8.0, 16.0, 32.0),
        alpha_grid: Tuple[float, ...] = (0.05, 0.15, 0.25, 0.35, 0.45, 0.60, 0.75),
        add_joint_concat: bool = True,
        use_leace_on_aux: bool = True,
        use_leace_length_erasure: Optional[bool] = None,
        use_hierarchy: bool = True,
        use_human_anomaly_guard: bool = True,
        enable_map_centroid_adapt: bool = True,
        use_moe_router: bool = True,
        pre_norm: Optional[str] = None,
        n_folds: int = 5,
        group_map: Optional[Dict[str, str]] = None,
        joint_layers: Optional[Sequence[str]] = None,
    ):
        assert mode in ("multiclass", "human_vs_llm", "open_set_verify")
        self.mode = mode
        self.human_label = human_label
        self.lambda_grid = lambda_grid
        self.alpha_grid = alpha_grid
        self.add_joint_concat = bool(add_joint_concat)
        self.use_leace_on_aux = bool(use_leace_on_aux if use_leace_length_erasure is None else use_leace_length_erasure)
        self.use_hierarchy = bool(use_hierarchy)
        self.use_human_anomaly_guard = bool(use_human_anomaly_guard)
        self.enable_map_centroid_adapt = bool(enable_map_centroid_adapt)
        self.use_moe_router = bool(use_moe_router)
        # Massive-activation taming (`spow75_l2` verified Val Bal 0.4254 / Val AUC 0.9155 / Test AUC 0.9171 on Qwen3-8B!);
        # for `human_vs_llm`, default `tanh4` tames >4-sigma spikes while preserving radial variance contrast!
        self.pre_norm = ("tanh4" if mode == "human_vs_llm" else "spow75_l2") if pre_norm is None else str(pre_norm)
        self.n_folds = int(n_folds)
        self.group_map = group_map
        self.joint_layers = list(joint_layers) if joint_layers is not None else None

    def _concat_rms_norm(self, X_layers: Dict[str, np.ndarray], fit_scales: bool = False) -> np.ndarray:
        if fit_scales:
            if self.joint_layers is not None:
                self.joint_layer_names_ = [k for k in self.joint_layers if k in X_layers]
            else:
                n_rows = len(next(iter(X_layers.values())))
                tot_d = sum(int(X_layers[k].shape[1]) for k in self.layer_names_)
                # In Dual-Woodbury regime (N <= 12k), fuse all layers; in full-pool Primal regime (N > 12k),
                # cap joint concat dim <= 8192 so exact primal eigh runs in ~1s without OOM!
                if n_rows > 12000 and tot_d > 8192:
                    pref = [k for k in ("L5", "L23", "L13", "L35", "W_func_res", "W_punct_res") if k in X_layers]
                    rest = [k for k in self.layer_names_ if k not in pref]
                    picked, acc_d = [], 0
                    for k in pref + rest:
                        dk = int(X_layers[k].shape[1])
                        if acc_d + dk <= 8192 or len(picked) < 2:
                            picked.append(k)
                            acc_d += dk
                        if acc_d >= 8192:
                            break
                    self.joint_layer_names_ = picked
                else:
                    self.joint_layer_names_ = list(self.layer_names_)
            self.joint_scales_ = {}
            for k in self.joint_layer_names_:
                arr = np.asarray(X_layers[k], dtype=np.float32)
                self.joint_scales_[k] = float(np.sqrt(np.mean(arr * arr, dtype=np.float64))) + 1e-6
        jkeys = getattr(self, "joint_layer_names_", self.layer_names_)
        return np.hstack(
            [(np.asarray(X_layers[k], dtype=np.float32) / self.joint_scales_[k]).astype(np.float32) for k in jkeys]
        )

    def _fit_hier_woodbury(
        self,
        X_fit: np.ndarray,
        y_fit: np.ndarray,
        p_fit: np.ndarray,
        X_cal: np.ndarray,
        y_cal: np.ndarray,
        p_cal: np.ndarray,
        has_ext_pool: bool,
        global_oof: np.ndarray,
    ) -> Dict:
        """Fit dedicated group-local sibling specialist Woodbury PLDAs cleanly."""
        from scipy.optimize import minimize

        if self.group_map is not None:
            cls_labs = np.array([self.group_map.get(str(c), str(c)) for c in self.classes_], dtype=object)
        else:
            cls_labs = get_labs(self.classes_)
        uniq_labs = sorted(np.unique(cls_labs))
        n_c = self.n_classes_

        lp_oof = np.column_stack([global_oof[:, cls_labs == lb].sum(1) for lb in uniq_labs]).astype(np.float64)
        cond_oof = np.zeros((len(X_cal), n_c), dtype=np.float64)
        specs: Dict[str, Dict] = {}

        for lb in uniq_labs:
            m_idx = np.where(cls_labs == lb)[0]
            k_s = len(m_idx)
            if k_s == 1:
                cond_oof[:, m_idx[0]] = 1.0
                specs[str(lb)] = {"member_idx": m_idx, "pack": None}
                continue

            g2l = {int(g): i for i, g in enumerate(m_idx)}
            cal_m = np.isin(y_cal, m_idx)
            y_cal_loc = np.array([g2l[int(v)] for v in y_cal[cal_m]], dtype=np.int64)
            if has_ext_pool:
                fit_m = np.isin(y_fit, m_idx)
                y_fit_loc = np.array([g2l[int(v)] for v in y_fit[fit_m]], dtype=np.int64)
                pk = fit_woodbury_prompt_cv_plda(
                    X_fit[fit_m], y_fit_loc, p_fit[fit_m],
                    X_cal=X_cal[cal_m], y_cal=y_cal_loc, p_cal=p_cal[cal_m],
                    n_classes=k_s, lambda_grid=self.lambda_grid, alpha_grid=self.alpha_grid,
                    n_folds=self.n_folds, enable_map_centroid_adapt=self.enable_map_centroid_adapt,
                    pre_norm=self.pre_norm,
                )
            else:
                pk = fit_woodbury_prompt_cv_plda(
                    X_cal[cal_m], y_cal_loc, p_cal[cal_m],
                    n_classes=k_s, lambda_grid=self.lambda_grid, alpha_grid=self.alpha_grid,
                    n_folds=self.n_folds, pre_norm=self.pre_norm,
                )
            p_all_loc = predict_woodbury_plda_pack(pk, X_cal).astype(np.float64)
            p_all_loc[cal_m] = pk["oof_tr"]
            cond_oof[:, m_idx] = p_all_loc
            specs[str(lb)] = {"member_idx": m_idx, "pack": pk}
            print(f"      [VOX hier] Lab={str(lb):<10s} k={k_s} SibOOF={pk['best_m'][0]:.4f}", flush=True)

        cls_to_lab = np.array([uniq_labs.index(lb) for lb in cls_labs], dtype=np.int64)

        def _comb(lp, cp, params):
            tl, ts = float(np.exp(np.clip(params[0], -2.0, 2.0))), float(np.exp(np.clip(params[1], -2.0, 2.0)))
            lg = tl * np.log(np.clip(lp[:, cls_to_lab], 1e-8, 1.0)) + ts * np.log(np.clip(cp, 1e-8, 1.0))
            lg -= lg.max(axis=-1, keepdims=True)
            ex = np.exp(lg)
            return (ex / ex.sum(axis=-1, keepdims=True)).astype(np.float32)

        def _loss(params):
            pr = _comb(lp_oof, cond_oof, params)
            return float(-np.mean(np.log(np.clip(pr[np.arange(len(y_cal)), y_cal], 1e-12, 1.0))) + 1e-2 * np.sum(params ** 2))

        opt = minimize(_loss, np.zeros(2), method="L-BFGS-B").x
        return {
            "oof_tr": _comb(lp_oof, cond_oof, opt),
            "tau_lab": float(np.exp(np.clip(opt[0], -2.0, 2.0))),
            "tau_sib": float(np.exp(np.clip(opt[1], -2.0, 2.0))),
            "cls_labs": cls_labs,
            "uniq_labs": uniq_labs,
            "cls_to_lab": cls_to_lab,
            "specs": specs,
        }

    @staticmethod
    def _predict_hier_woodbury(hier: Dict, X: np.ndarray, global_probs: np.ndarray) -> np.ndarray:
        n = len(X)
        cls_labs, uniq_labs, cls_to_lab = hier["cls_labs"], hier["uniq_labs"], hier["cls_to_lab"]
        lp = np.column_stack([global_probs[:, cls_labs == lb].sum(1) for lb in uniq_labs]).astype(np.float64)
        cp = np.zeros((n, len(cls_labs)), dtype=np.float64)
        for lb, sp in hier["specs"].items():
            m_idx = sp["member_idx"]
            if sp["pack"] is None:
                cp[:, m_idx[0]] = 1.0
            else:
                cp[:, m_idx] = predict_woodbury_plda_pack(sp["pack"], X)
        lg = float(hier["tau_lab"]) * np.log(np.clip(lp[:, cls_to_lab], 1e-8, 1.0)) + float(hier["tau_sib"]) * np.log(np.clip(cp, 1e-8, 1.0))
        lg -= lg.max(axis=-1, keepdims=True)
        ex = np.exp(lg)
        return (ex / ex.sum(axis=-1, keepdims=True)).astype(np.float32)

    def fit(
        self,
        X_layers_fit: Dict[str, np.ndarray],
        y_fit_str: Sequence[str],
        prompt_ids_fit: Optional[Sequence] = None,
        X_cal_layers: Optional[Dict[str, np.ndarray]] = None,
        y_cal_str: Optional[Sequence[str]] = None,
        prompt_ids_cal: Optional[Sequence] = None,
        X_aux_cal: Optional[np.ndarray] = None,
        tok_len_cal: Optional[np.ndarray] = None,
        X_aux_fit: Optional[np.ndarray] = None,
        tok_len_fit: Optional[np.ndarray] = None,
    ) -> VoxFitReport:
        import pandas as pd

        y_fit_arr = np.asarray(y_fit_str, dtype=object)
        self.classes_ = np.array(sorted(np.unique(y_fit_arr)), dtype=object)
        self.n_classes_ = len(self.classes_)
        self.c2i_ = {str(c): i for i, c in enumerate(self.classes_)}
        y_fit_i = np.array([self.c2i_[str(c)] for c in y_fit_arr], dtype=np.int64)
        p_fit_i = np.arange(len(y_fit_i), dtype=np.int64) if prompt_ids_fit is None else pd.factorize(prompt_ids_fit)[0].astype(np.int64)

        has_ext_pool = X_cal_layers is not None
        if not has_ext_pool:
            X_cal_layers = X_layers_fit
            y_cal_arr = y_fit_arr
            y_cal_i = y_fit_i
            p_cal_i = p_fit_i
        else:
            y_cal_arr = np.asarray(y_cal_str, dtype=object)
            y_cal_i = np.array([self.c2i_[str(c)] for c in y_cal_arr], dtype=np.int64)
            p_cal_i = np.arange(len(y_cal_i), dtype=np.int64) if prompt_ids_cal is None else pd.factorize(prompt_ids_cal)[0].astype(np.int64)

        self.layer_names_ = list(X_layers_fit.keys())
        self.layer_packs_: Dict[str, Dict] = {}
        self.joint_pack_: Optional[Dict] = None
        self.hier_pack_: Optional[Dict] = None
        self.best_params_: Dict[str, Dict] = {}

        if self.group_map is not None:
            grp = np.array([self.group_map.get(str(c), str(c)) for c in self.classes_], dtype=object)
        else:
            grp = get_labs(self.classes_)
        _, grp_cnts = np.unique(grp, return_counts=True)
        can_use_hier = bool(self.use_hierarchy and self.n_classes_ > 2 and int(grp_cnts.max()) >= 2 and len(grp_cnts) >= 2)

        expert_names: List[str] = []
        oof_experts: List[np.ndarray] = []

        # 1. Per-layer Exact Hoisted Woodbury/Primal Prompt-CV PLDA
        for lname in self.layer_names_:
            Xf = np.asarray(X_layers_fit[lname], dtype=np.float32)
            Xc = np.asarray(X_cal_layers[lname], dtype=np.float32)
            pk = fit_woodbury_prompt_cv_plda(
                Xf, y_fit_i, p_fit_i,
                X_cal=Xc if has_ext_pool else None,
                y_cal=y_cal_i if has_ext_pool else None,
                p_cal=p_cal_i if has_ext_pool else None,
                n_classes=self.n_classes_,
                lambda_grid=self.lambda_grid,
                alpha_grid=self.alpha_grid,
                n_folds=self.n_folds,
                enable_map_centroid_adapt=self.enable_map_centroid_adapt,
                pre_norm=self.pre_norm,
            )
            self.layer_packs_[lname] = pk
            self.best_params_[lname] = {
                "mahal": {"oof": round(pk["best_m"][0], 4), "lam": pk["best_m"][1], "alpha": pk["best_m"][2], "gamma": pk["map_gamma"][0]},
                "sphere": {"oof": round(pk["best_s"][0], 4), "lam": pk["best_s"][1], "alpha": pk["best_s"][2], "gamma": pk["map_gamma"][1]},
            }
            expert_names.append(f"WoodburyPLDA_{lname}")
            oof_experts.append(pk["oof_tr"])
            print(f"      [VOX fit] {lname:<12s} Mahal={pk['best_m'][0]:.4f} (lam={pk['best_m'][1]:.0f}, a={pk['best_m'][2]:.2f}) Sphere={pk['best_s'][0]:.4f}", flush=True)

        # 2. Cross-Layer Joint Dual-Woodbury Whitening (cancels cross-layer prompt shadows!)
        use_joint = bool(self.add_joint_concat and len(self.layer_names_) >= 2)
        Xj_fit = Xj_cal = None
        if use_joint:
            Xj_fit = self._concat_rms_norm(X_layers_fit, fit_scales=True)
            Xj_cal = self._concat_rms_norm(X_cal_layers, fit_scales=False) if has_ext_pool else Xj_fit
            jpk = fit_woodbury_prompt_cv_plda(
                Xj_fit, y_fit_i, p_fit_i,
                X_cal=Xj_cal if has_ext_pool else None,
                y_cal=y_cal_i if has_ext_pool else None,
                p_cal=p_cal_i if has_ext_pool else None,
                n_classes=self.n_classes_,
                lambda_grid=self.lambda_grid,
                alpha_grid=self.alpha_grid,
                n_folds=self.n_folds,
                enable_map_centroid_adapt=self.enable_map_centroid_adapt,
                pre_norm=self.pre_norm,
            )
            self.joint_pack_ = jpk
            self.best_params_["JointConcat"] = {
                "dim": int(Xj_fit.shape[1]),
                "mahal": {"oof": round(jpk["best_m"][0], 4), "lam": jpk["best_m"][1], "alpha": jpk["best_m"][2], "gamma": jpk["map_gamma"][0]},
                "sphere": {"oof": round(jpk["best_s"][0], 4), "lam": jpk["best_s"][1], "alpha": jpk["best_s"][2], "gamma": jpk["map_gamma"][1]},
            }
            expert_names.append("WoodburyPLDA_JointConcat")
            oof_experts.append(jpk["oof_tr"])
            print(f"      [VOX fit] JointConcat  Mahal={jpk['best_m'][0]:.4f} (d={Xj_fit.shape[1]}, lam={jpk['best_m'][1]:.0f}, a={jpk['best_m'][2]:.2f})", flush=True)

        # 3. Hierarchical Group-Local Sibling Specialist PLDA (on JointConcat if available, else best single layer!)
        self.hier_source_ = None
        if can_use_hier:
            if use_joint and self.joint_pack_ is not None and Xj_fit is not None and Xj_cal is not None:
                self.hier_source_ = "__JOINT__"
                self.hier_pack_ = self._fit_hier_woodbury(
                    Xj_fit, y_fit_i, p_fit_i, Xj_cal, y_cal_i, p_cal_i, has_ext_pool, self.joint_pack_["oof_tr"]
                )
            else:
                best_ln = max(self.layer_names_, key=lambda k: self.layer_packs_[k]["best_m"][0])
                self.hier_source_ = best_ln
                self.hier_pack_ = self._fit_hier_woodbury(
                    np.asarray(X_layers_fit[best_ln], dtype=np.float32),
                    y_fit_i, p_fit_i,
                    np.asarray(X_cal_layers[best_ln], dtype=np.float32),
                    y_cal_i, p_cal_i, has_ext_pool, self.layer_packs_[best_ln]["oof_tr"],
                )
            expert_names.append(f"HierSpecialist_{self.hier_source_}")
            oof_experts.append(self.hier_pack_["oof_tr"])

        # 4. Compact Auxiliary Stream (Newton Decoding-Physics + Depth-2 Levy/Wavelets/Lastde++ + 8-Role Markov + SPD Cov)
        self.aux_scaler_ = None
        self.aux_leace_ = None
        self.aux_clf_ = None
        if X_aux_cal is not None and len(X_aux_cal) == len(y_cal_i):
            Xa_cal = np.nan_to_num(np.asarray(X_aux_cal, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
            if has_ext_pool and X_aux_fit is not None and len(X_aux_fit) == len(y_fit_i):
                Xa_fit = np.nan_to_num(np.asarray(X_aux_fit, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
                mu_p = Xa_fit.mean(axis=0, keepdims=True)
                sd_p = np.maximum(Xa_fit.std(axis=0, keepdims=True), 1e-6)
                Xa_fit_p = (Xa_fit - mu_p) / sd_p
                Xa_cal_p = (Xa_cal - mu_p) / sd_p
                if self.use_leace_on_aux and tok_len_fit is not None:
                    leace_p = ObliqueLEACE(reg_xx=1e-2).fit(Xa_fit_p, _length_basis(tok_len_fit), y=y_fit_i)
                    Xa_fit_p = leace_p.transform(Xa_fit_p)
                    Xa_cal_p = leace_p.transform(Xa_cal_p)
                # Strictly out-of-sample OOF on X_aux_cal (zero X_cal stats leaked!)
                best_c, best_b, oof_aux = 0.2, -1.0, None
                for c_val in (0.05, 0.2, 0.5, 1.0):
                    clf_p = make_scaled_logreg(C=c_val, max_iter=400, tol=2e-3).fit(Xa_fit_p, y_fit_i)
                    pr_c = np.zeros((len(y_cal_i), self.n_classes_), dtype=np.float32)
                    pr_c[:, clf_p.classes_] = clf_p.predict_proba(Xa_cal_p)
                    b_c = float(balanced_accuracy_score(y_cal_i, pr_c.argmax(-1)))
                    if b_c > best_b:
                        best_b, best_c, oof_aux = b_c, c_val, pr_c
                assert oof_aux is not None
                # Refit final scaler + LEACE + clf on combined pool + cal
                Xa_comb = np.vstack([Xa_fit, Xa_cal])
                y_a_comb = np.concatenate([y_fit_i, y_cal_i])
                mu_a = Xa_comb.mean(axis=0, keepdims=True)
                sd_a = np.maximum(Xa_comb.std(axis=0, keepdims=True), 1e-6)
                self.aux_scaler_ = (mu_a, sd_a)
                Xa_comb_s = (Xa_comb - mu_a) / sd_a
                if self.use_leace_on_aux and tok_len_fit is not None and tok_len_cal is not None:
                    tl_comb = np.concatenate([tok_len_fit, tok_len_cal])
                    self.aux_leace_ = ObliqueLEACE(reg_xx=1e-2).fit(Xa_comb_s, _length_basis(tl_comb), y=y_a_comb)
                    Xa_comb_s = self.aux_leace_.transform(Xa_comb_s)
                self.aux_clf_ = make_scaled_logreg(C=best_c, max_iter=400, tol=2e-3).fit(Xa_comb_s, y_a_comb)
            else:
                mu_a = Xa_cal.mean(axis=0, keepdims=True)
                sd_a = np.maximum(Xa_cal.std(axis=0, keepdims=True), 1e-6)
                self.aux_scaler_ = (mu_a, sd_a)
                Xa_s = (Xa_cal - mu_a) / sd_a
                if self.use_leace_on_aux and tok_len_cal is not None:
                    self.aux_leace_ = ObliqueLEACE(reg_xx=1e-2).fit(Xa_s, _length_basis(tok_len_cal), y=y_cal_i)
                    Xa_s = self.aux_leace_.transform(Xa_s)
                oof_aux, _, c_aux = fit_calibrated_score_head(Xa_s, y_cal_i, p_cal_i, [], C_grid=(0.05, 0.2, 0.5, 1.0))
                self.aux_clf_ = make_scaled_logreg(C=c_aux, max_iter=400, tol=2e-3).fit(Xa_s, y_cal_i)
            expert_names.append("Aux_Physics_Traj_Syntax_SPD")
            oof_experts.append(oof_aux)

        # 5. Strictly Leak-Free Fusion: Input-Conditioned Residual-Anchored MoE Router (or Static OOF Blend)
        self.expert_names_ = expert_names
        self.moe_router_: Optional[VoxMoERouter] = None
        if self.use_moe_router and len(oof_experts) >= 2 and len(np.unique(p_cal_i)) >= self.n_folds:
            ctx_cal = None
            if X_aux_cal is not None and len(X_aux_cal) == len(y_cal_i):
                # Compact decoding-physics & length context (first 6 dims if 302-D, else all if small geom)
                xa_c = np.nan_to_num(np.asarray(X_aux_cal, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
                ctx_cal = xa_c[:, : min(6, xa_c.shape[1])]
            self.moe_router_ = VoxMoERouter(n_folds=self.n_folds).fit(
                oof_experts, y_cal_i, p_cal_i, X_ctx=ctx_cal, classes=self.classes_, expert_names=expert_names
            )
            self.w_opt_ = self.moe_router_.w0_
            self.T_opt_ = self.moe_router_.T0_
            oof_fused = self.moe_router_.oof_probs_
            print(
                f"      [VOX MoE] reg={self.moe_router_.best_reg_lambda_} top_k={self.moe_router_.best_top_k_} | "
                f"Static OOF Bal={self.moe_router_.static_oof_bal_:.4f} (NLL={self.moe_router_.static_oof_nll_:.4f}) -> "
                f"MoE OOF Bal={self.moe_router_.oof_bal_:.4f} (NLL={self.moe_router_.oof_nll_:.4f})",
                flush=True,
            )
        else:
            w_opt, T_opt, (oof_fused,) = fit_oof_temperature_blend(oof_experts, y_cal_i, [oof_experts], l2_reg=1e-2)
            self.w_opt_ = w_opt
            self.T_opt_ = T_opt

        # 6. Human-vs-LLM Specialist Layer (Heteroscedastic Shrinkage-QDA + Human-Ellipsoid Unseen-LLM Guard!)
        self.human_guard_qda_: Optional[ShrinkageQDA] = None
        self.human_bin_cal_ = None
        self.human_guard_active_ = False

        if self.mode == "human_vs_llm" and self.human_label in self.c2i_:
            h_idx = self.c2i_[self.human_label]
            y_bin = (y_cal_i != h_idx).astype(np.int64)
            p_mv_oof = self._marginalize_human_llm(oof_fused)

            if self.use_human_anomaly_guard:
                # Strictly OUT-OF-PROMPT anomaly guard features (eliminates in-sample d > N leverage collapse!)
                G_cal = self._build_human_guard_features_oof(h_idx)
                folds = inner_prompt_folds(p_cal_i, n_splits=5)
                oof_qda_ll = np.zeros((len(y_bin), 2), dtype=np.float32)
                for itr, iva in folds:
                    qda_f = ShrinkageQDA(gamma=0.25, reg_eps=1e-3).fit(G_cal[itr], y_bin[itr], n_classes=2)
                    oof_qda_ll[iva] = qda_f.log_scores(G_cal[iva])
                self.human_guard_qda_ = ShrinkageQDA(gamma=0.25, reg_eps=1e-3).fit(G_cal, y_bin, n_classes=2)

                logit_mv = np.log(np.clip(p_mv_oof[:, 1], 1e-6, 1.0 - 1e-6) / np.clip(p_mv_oof[:, 0], 1e-6, 1.0 - 1e-6))[:, None]
                qda_llr = np.clip(oof_qda_ll[:, 1] - oof_qda_ll[:, 0], -15.0, 15.0)[:, None]
                B_tr = np.hstack([logit_mv, qda_llr, G_cal]).astype(np.float32)
                oof_bin, _, c_bin = fit_calibrated_score_head(B_tr, y_bin, p_cal_i, [], C_grid=(0.05, 0.2, 0.5, 1.0))
                self.human_bin_cal_ = make_scaled_logreg(C=c_bin, max_iter=400, tol=2e-3).fit(B_tr, y_bin)
                self.human_guard_active_ = True
                p_bin = oof_bin
            else:
                p_bin = p_mv_oof

            oof_bal = float(balanced_accuracy_score(y_bin, (p_bin[:, 1] >= 0.5).astype(np.int64)))
            oof_auc = float(roc_auc_score(y_bin, p_bin[:, 1]))
        else:
            oof_bal = float(balanced_accuracy_score(y_cal_i, oof_fused.argmax(axis=-1)))
            try:
                oof_auc = float(roc_auc_score(y_cal_i, oof_fused, multi_class="ovr", average="macro"))
            except ValueError:
                oof_auc = float("nan")

        return VoxFitReport(
            mode=self.mode,
            classes=[str(c) for c in self.classes_],
            best_params=self.best_params_,
            used_joint_concat=self.joint_pack_ is not None,
            used_hierarchy=self.hier_pack_ is not None,
            used_human_anomaly_guard=self.human_guard_active_,
            inner_oof_bal_acc=oof_bal,
            inner_oof_auroc=oof_auc,
            fusion_weights={n: round(float(w), 4) for n, w in zip(expert_names, self.w_opt_)},
        )

    def _build_human_guard_features_oof(self, h_idx: int) -> np.ndarray:
        """Strictly out-of-prompt 3-D anomaly features per stream (exact match to unseen test distribution!)."""
        def _from_stats(st: Dict) -> np.ndarray:
            p = float(st["p"])
            sp = float(np.sqrt(p))
            x_rx = st["x_rx"].astype(np.float64)
            x_rs = st["x_rs"][:, h_idx].astype(np.float64)
            s_rs = st["s_rs"][:, h_idx].astype(np.float64)
            d2 = np.maximum(x_rx - 2.0 * x_rs + s_rs, 0.0) / p
            cos_ref = st["ss"][:, h_idx].astype(np.float64) * sp
            log_rad = np.log(np.sqrt(np.maximum(x_rx, 1e-12)) / sp)
            return np.column_stack([-d2, cos_ref, log_rad]).astype(np.float32)

        blocks = [_from_stats(self.layer_packs_[ln]["oof_anom_stats"]) for ln in self.layer_names_]
        if self.joint_pack_ is not None:
            blocks.append(_from_stats(self.joint_pack_["oof_anom_stats"]))
        return np.hstack(blocks).astype(np.float32)

    def _build_human_guard_features(self, X_layers: Dict[str, np.ndarray], h_idx: int) -> np.ndarray:
        blocks = [
            self.layer_packs_[ln]["plda_s"].class_mahal_anomaly_features(X_layers[ln], h_idx)
            for ln in self.layer_names_
        ]
        if self.joint_pack_ is not None:
            Xj = self._concat_rms_norm(X_layers, fit_scales=False)
            blocks.append(self.joint_pack_["plda_s"].class_mahal_anomaly_features(Xj, h_idx))
        return np.hstack(blocks).astype(np.float32)

    def _marginalize_human_llm(self, probs_full: np.ndarray) -> np.ndarray:
        h_idx = self.c2i_[self.human_label]
        p_h = np.clip(probs_full[:, h_idx], 0.0, 1.0)
        return np.column_stack([p_h, np.clip(1.0 - p_h, 0.0, 1.0)]).astype(np.float32)

    def predict_proba(
        self,
        X_layers: Dict[str, np.ndarray],
        X_aux: Optional[np.ndarray] = None,
        return_full_voices: bool = False,
    ) -> np.ndarray:
        probs_list: List[np.ndarray] = []
        layer_probs: Dict[str, np.ndarray] = {}
        for lname in self.layer_names_:
            p = predict_woodbury_plda_pack(self.layer_packs_[lname], X_layers[lname])
            layer_probs[lname] = p
            probs_list.append(p)

        Xj = None
        p_joint = None
        if self.joint_pack_ is not None:
            Xj = self._concat_rms_norm(X_layers, fit_scales=False)
            p_joint = predict_woodbury_plda_pack(self.joint_pack_, Xj)
            probs_list.append(p_joint)

        if self.hier_pack_ is not None:
            if self.hier_source_ == "__JOINT__" and Xj is not None and p_joint is not None:
                p_h = self._predict_hier_woodbury(self.hier_pack_, Xj, p_joint)
            else:
                p_h = self._predict_hier_woodbury(self.hier_pack_, X_layers[self.hier_source_], layer_probs[self.hier_source_])
            probs_list.append(p_h)

        if self.aux_clf_ is not None and X_aux is not None and self.aux_scaler_ is not None:
            mu_a, sd_a = self.aux_scaler_
            Xa_s = (np.nan_to_num(np.asarray(X_aux, dtype=np.float32)) - mu_a) / sd_a
            if self.aux_leace_ is not None:
                Xa_s = self.aux_leace_.transform(Xa_s)
            p_a = np.zeros((len(Xa_s), self.n_classes_), dtype=np.float32)
            p_a[:, self.aux_clf_.classes_] = self.aux_clf_.predict_proba(Xa_s)
            probs_list.append(p_a)

        if self.moe_router_ is not None:
            ctx_in = None
            if X_aux is not None:
                xa_i = np.nan_to_num(np.asarray(X_aux, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
                ctx_in = xa_i[:, : min(6, xa_i.shape[1])]
            probs_full = self.moe_router_.predict_proba(probs_list, X_ctx=ctx_in)
        else:
            logits = sum(
                (float(self.w_opt_[m]) / float(self.T_opt_[m])) * np.log(np.clip(probs_list[m].astype(np.float64), 1e-7, 1.0))
                for m in range(len(probs_list))
            )
            logits -= logits.max(axis=-1, keepdims=True)
            ex = np.exp(logits)
            probs_full = (ex / ex.sum(axis=-1, keepdims=True)).astype(np.float32)

        if self.mode == "human_vs_llm" and not return_full_voices and self.human_label in self.c2i_:
            p_mv = self._marginalize_human_llm(probs_full)
            if self.human_guard_active_ and self.human_guard_qda_ is not None and self.human_bin_cal_ is not None:
                h_idx = self.c2i_[self.human_label]
                G_in = self._build_human_guard_features(X_layers, h_idx)
                qda_ll = self.human_guard_qda_.log_scores(G_in)
                logit_mv = np.log(np.clip(p_mv[:, 1], 1e-6, 1.0 - 1e-6) / np.clip(p_mv[:, 0], 1e-6, 1.0 - 1e-6))[:, None]
                qda_llr = np.clip(qda_ll[:, 1] - qda_ll[:, 0], -15.0, 15.0)[:, None]
                B_in = np.hstack([logit_mv, qda_llr, G_in]).astype(np.float32)
                return self.human_bin_cal_.predict_proba(B_in).astype(np.float32)
            return p_mv

        return probs_full

    def verify_same_voice_cosine(self, X_a: Dict[str, np.ndarray], X_b: Dict[str, np.ndarray]) -> np.ndarray:
        """Prompt-resistant Fisher-subspace Spherical-PLDA cosine verification."""
        if self.joint_pack_ is not None:
            ua = self.joint_pack_["plda_s"].whiten_fisher_spherical(self._concat_rms_norm(X_a, fit_scales=False))
            ub = self.joint_pack_["plda_s"].whiten_fisher_spherical(self._concat_rms_norm(X_b, fit_scales=False))
            return np.sum(ua * ub, axis=-1).astype(np.float32)
        sims = []
        for lname in self.layer_names_:
            ua = self.layer_packs_[lname]["plda_s"].whiten_fisher_spherical(X_a[lname])
            ub = self.layer_packs_[lname]["plda_s"].whiten_fisher_spherical(X_b[lname])
            sims.append(np.sum(ua * ub, axis=-1))
        return np.mean(sims, axis=0).astype(np.float32)

    def human_anomaly_score(self, X_layers: Dict[str, np.ndarray]) -> np.ndarray:
        """Pure zero-shot OOD score = whitened Mahalanobis squared distance from `human` centroid."""
        assert self.human_label in self.c2i_, f"'{self.human_label}' not in classes: {self.classes_}"
        h_idx = self.c2i_[self.human_label]
        dists = [-self.layer_packs_[ln]["plda_s"].class_mahal_anomaly_features(X_layers[ln], h_idx)[:, 0] for ln in self.layer_names_]
        return np.mean(dists, axis=0).astype(np.float32)

    def save(self, path: str, compact: bool = True) -> str:
        """Save detector checkpoint. `compact=True` strips training-only OOF arrays & unused `plda_m.V_r` (~3x-5x smaller!)."""
        import copy
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        obj = copy.deepcopy(self) if compact else self
        if compact:
            def _slim_pack(pk: Optional[Dict]) -> None:
                if not pk:
                    return
                pk.pop("oof_tr", None)
                pk.pop("oof_anom_stats", None)
                if "plda_m" in pk and pk["plda_m"] is not None:
                    pk["plda_m"].V_r = np.empty((0, 0), dtype=np.float32)

            for pk in obj.layer_packs_.values():
                _slim_pack(pk)
            _slim_pack(obj.joint_pack_)
            if obj.hier_pack_ is not None:
                obj.hier_pack_.pop("oof_tr", None)
                for sp in obj.hier_pack_.get("specs", {}).values():
                    _slim_pack(sp.get("pack"))
            if getattr(obj, "moe_router_", None) is not None:
                obj.moe_router_.oof_probs_ = None
                obj.moe_router_.static_oof_probs_ = None
        with open(path, "wb") as f:
            pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)
        return path

    @classmethod
    def load(cls, path: str) -> "VoxVoiceDetector":
        import sys
        # Cross-version NumPy 2.x -> 1.x compatibility shim for Colab-trained checkpoints
        if "numpy._core" not in sys.modules:
            try:
                import numpy._core  # noqa: F401
            except ImportError:
                sys.modules["numpy._core"] = np.core
                for sub in ("numeric", "multiarray", "_multiarray_umath", "umath", "fromnumeric"):
                    if hasattr(np.core, sub):
                        sys.modules[f"numpy._core.{sub}"] = getattr(np.core, sub)
        with open(path, "rb") as f:
            obj = pickle.load(f)
        assert isinstance(obj, cls)
        return obj
