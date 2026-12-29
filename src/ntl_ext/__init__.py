"""Name That LLM — Extended Attribution & Compact Voice Detection Suite (DRIFT-v2 / VOX-PLDA)."""

from .config_data import (
    LAB_MAP,
    get_labs,
    log_prob_blend,
    make_split_55_25_20,
    score_predictions,
    setup_environment,
)
from .lda_basis import (
    ShrinkageQDA,
    fit_exact_lw_lda,
    fit_exact_lw_lda_streaming,
    fit_leakfree_trajectory_basis,
    lda_scores,
)
try:
    from .sequential_preprompt import (
        KVContrastiveExemplarReranker,
        extract_metalens_bank_features,
        extract_self_echo_features,
    )
    _HAS_TORCH_PREPROMPT = True
except ImportError:
    _HAS_TORCH_PREPROMPT = False
from .vox_detector import VoxFitReport, VoxVoiceDetector
from .vox_moe import SparseMoESupConNet, VoxMoERouter
from .vox_extractor_v2 import (
    VoxCompactExtractor,
    WienerCrossRoleResidualizer,
    apply_wiener_role_residualizers,
    classify_bpe_tokens_8roles,
    compute_syntactic_markov8_features,
    exact_newton_decoding_physics_torch,
    fit_wiener_role_residualizers,
    log_euclidean_spd_cov_vector,
    raw_token_path_signature_and_wavelets,
)
from .vox_plda import (
    ObliqueLEACE,
    SphericalMirrorPLDA,
    TwoFactorMirrorModel,
    WoodburyMirrorPLDA,
    fit_and_eval_vox_plda_layer,
    fit_hierarchical_lab_sibling_plda,
    fit_two_factor_mirror_model_streaming,
    fit_woodbury_prompt_cv_plda,
    oas_shrinkage_alpha,
    predict_hierarchical_plda,
    predict_woodbury_plda_pack,
)

__all__ = [
    "LAB_MAP",
    "get_labs",
    "log_prob_blend",
    "make_split_55_25_20",
    "score_predictions",
    "setup_environment",
    "ShrinkageQDA",
    "fit_exact_lw_lda",
    "fit_exact_lw_lda_streaming",
    "fit_leakfree_trajectory_basis",
    "lda_scores",
    "oas_shrinkage_alpha",
    "ObliqueLEACE",
    "TwoFactorMirrorModel",
    "SphericalMirrorPLDA",
    "WoodburyMirrorPLDA",
    "fit_two_factor_mirror_model_streaming",
    "fit_and_eval_vox_plda_layer",
    "fit_hierarchical_lab_sibling_plda",
    "predict_hierarchical_plda",
    "fit_woodbury_prompt_cv_plda",
    "predict_woodbury_plda_pack",
    "VoxVoiceDetector",
    "VoxFitReport",
    "VoxMoERouter",
    "SparseMoESupConNet",
    "VoxCompactExtractor",
    "WienerCrossRoleResidualizer",
    "fit_wiener_role_residualizers",
    "apply_wiener_role_residualizers",
    "classify_bpe_tokens_8roles",
    "compute_syntactic_markov8_features",
    "log_euclidean_spd_cov_vector",
    "raw_token_path_signature_and_wavelets",
    "exact_newton_decoding_physics_torch",
    "KVContrastiveExemplarReranker",
    "extract_self_echo_features",
    "extract_metalens_bank_features",
]
