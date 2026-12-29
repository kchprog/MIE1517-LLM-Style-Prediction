"""
Full Community Open Pool v23 (~270,528 clean deduplicated passages, 18 models, 59,557 prompts)
Progressive DRIFT-SupLDA + Trajectory Probing + Decoding Temperature + Shared-Variance Audit Runner.

Design:
  - Filters Open Pool v23 cleanly (`flag_near_train_prompt == False`, `flag_train_prompt_regen == False`,
    `kimi-k3` `gen_reasoning == "high"`, deduplicated `(prompt_canon, model)` & normalized text).
  - Carves strictly prompt-disjoint complete 18-model-mirror benchmark splits:
      * tr_cal: 120 complete 18-model prompts = 2,160 passages (calibration + inner-OOF)
      * va_eval: 100 complete 18-model prompts = 1,800 passages (unseen-prompt Val)
      * te_eval: 100 complete 18-model prompts = 1,800 passages (untouched unseen-prompt Test)
      * pool_train: remaining ~264,768 passages across ~59,237 completely disjoint prompts,
                    ordered by prompt mirror completeness (highest completeness first!).
  - Extracts all `5,760` benchmark passages first (~8 min), then extracts `pool_train` in resumable
    2,000-passage shards all the way to the full `~264,768` set, running the COMPLETE leak-free
    apples-to-apples modeling + shared-variance audit + DRIFT-HardSupCon suite automatically at
    milestones `N_pool = 12,000`, `50,000`, `100,000`, and `FULL (~264,768)`!
  - If Google Drive (`/content/drive/MyDrive/name_that_llm_cache`) is mounted, mirrors all milestone
    summaries, predictions, and diagnostic figures to Drive automatically.
"""

from __future__ import annotations

import gc
import json
import os
import shutil
import sys
import time
from typing import List, Tuple

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))

import numpy as np
import pandas as pd
import torch

from ntl_ext.config_data import EnvConfig, normalize_text, setup_environment
from ntl_ext.lda_basis import fit_leakfree_trajectory_basis
from ntl_ext.pipeline import run_trajectory_probing_from_extracted
from ntl_ext.trajectory_extractor import (
    PROBE_MODEL_DEFAULT,
    TARGET_LAYERS_DEFAULT,
    ShardManifest,
    extract_full_sequence_trajectories,
    extract_mean_only_sharded,
    free_gpu,
    load_compact_manifest,
    load_h_bins_manifest,
    load_h_res_manifest,
    load_qwen_observer,
)


def load_and_split_open_pool_v23(
    parquet_path: str = "/kaggle/input/name-that-llm-open-pool/ntl_open_pool.parquet",
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load full clean deduplicated Open Pool v23 and carve strictly prompt-disjoint splits."""
    import pyarrow.parquet as pq

    avail = set(pq.ParquetFile(parquet_path).schema.names)
    wanted = [
        "id", "text", "model", "lab", "prompt_canon", "match_weight", "gen_reasoning",
        "flag_near_train_prompt", "flag_train_prompt_regen",
    ]
    cols = [c for c in wanted if c in avail]
    df = pd.read_parquet(parquet_path, columns=cols)
    df = df[df["text"].notna() & (df["text"].astype(str).str.len() > 20)].copy()

    if "flag_near_train_prompt" in df.columns:
        df = df[~df["flag_near_train_prompt"].fillna(False)]
    if "flag_train_prompt_regen" in df.columns:
        df = df[~df["flag_train_prompt_regen"].fillna(False)]
    if "gen_reasoning" in df.columns:
        df = df[(df["model"] != "kimi-k3") | (df["gen_reasoning"] == "high")]
    if "match_weight" in df.columns:
        df = df.sort_values("match_weight", ascending=False)
    df = df.drop_duplicates(["prompt_canon", "model"])

    df["_norm"] = [normalize_text(t) for t in df["text"].tolist()]
    df = df.drop_duplicates("_norm").drop(columns=["_norm"]).reset_index(drop=True)

    classes = np.array(sorted(df["model"].unique()), dtype=object)
    n_classes = len(classes)
    assert n_classes == 18, f"Expected 18 models, found {n_classes}"

    # Carve complete 18-model prompts for strictly balanced, prompt-disjoint cal / val / untouched test
    p_counts = df.groupby("prompt_canon")["model"].nunique()
    complete_prompts = np.sort(p_counts[p_counts == 18].index.to_numpy())
    rng = np.random.default_rng(seed)
    perm_comp = rng.permutation(complete_prompts)
    assert len(perm_comp) >= 320, f"Expected >=320 complete 18-model prompts, found {len(perm_comp)}"

    p_tr = set(perm_comp[:120])
    p_va = set(perm_comp[120:220])
    p_te = set(perm_comp[220:320])
    bench_prompts = p_tr | p_va | p_te

    bench_df = df[df["prompt_canon"].isin(bench_prompts)].sort_values(["prompt_canon", "model"]).reset_index(drop=True)
    pool_df = df[~df["prompt_canon"].isin(bench_prompts)].copy()

    # Order pool_df by prompt mirror completeness descending (so 12k -> 50k -> 100k -> full 264.8k are strictly nested!)
    pool_p_cnt = pool_df.groupby("prompt_canon")["model"].transform("nunique")
    pool_df["_pcnt"] = pool_p_cnt
    pool_df = pool_df.sort_values(
        ["_pcnt", "prompt_canon", "model"], ascending=[False, True, True], kind="mergesort"
    ).drop(columns=["_pcnt"]).reset_index(drop=True)

    tr_idx = np.where(bench_df["prompt_canon"].isin(p_tr))[0]
    va_idx = np.where(bench_df["prompt_canon"].isin(p_va))[0]
    te_idx = np.where(bench_df["prompt_canon"].isin(p_te))[0]

    # Ironclad zero-overlap assertions
    p_pool = set(pool_df["prompt_canon"])
    assert len(p_tr & p_va) == 0 and len(p_tr & p_te) == 0 and len(p_va & p_te) == 0
    assert len(p_pool & bench_prompts) == 0
    print(
        f"[OpenPool v23 Split] bench={len(bench_df):,} (tr_cal={len(tr_idx):,}, va={len(va_idx):,}, te={len(te_idx):,}) "
        f"| pool_train={len(pool_df):,} ({len(p_pool):,} disjoint prompts)"
    )
    return bench_df, pool_df, tr_idx, va_idx, te_idx, classes


def _slice_manifest(manifest: ShardManifest, n_shards: int) -> Tuple[ShardManifest, int]:
    cp = manifest.compact_paths[:n_shards]
    bp = manifest.bins_paths[:n_shards]
    rp = manifest.res_views_paths[:n_shards] if manifest.res_views_paths is not None else None
    n_rows = sum(len(np.load(p)["tok_len"]) for p in cp)
    return (
        ShardManifest(
            tag=f"{manifest.tag}_k{n_rows}",
            n_total=n_rows,
            shard_size=manifest.shard_size,
            layer_ids=manifest.layer_ids,
            compact_paths=cp,
            bins_paths=bp,
            res_views_paths=rp,
        ),
        n_rows,
    )


def _mirror_to_drive(local_dir: str, rel_sub: str) -> None:
    if os.path.exists("/content/drive/MyDrive"):
        dst = os.path.join("/content/drive/MyDrive/name_that_llm_cache/drift_full_community", rel_sub)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copytree(local_dir, dst, dirs_exist_ok=True)
        print(f"[Drive Sync] Mirrored {local_dir} -> {dst}")


def main() -> None:
    t_start = time.time()
    work_root = "/content/drift_full_community"
    os.makedirs(work_root, exist_ok=True)

    env = setup_environment(mount_drive=False, local_root=work_root)
    # Pin all shards to fast local 253 GB SSD (`/content/drift_full_community`)
    env = EnvConfig(
        in_colab=env.in_colab,
        drive_cache=env.drive_cache,
        feat_dir=os.path.join(work_root, "features"),
        traj_persist_dir=os.path.join(work_root, "persist"),
        traj_scratch_dir=os.path.join(work_root, "scratch"),
        kagglehub_cache=env.kagglehub_cache,
        hf_home=env.hf_home,
        device=env.device,
        native_bf16=env.native_bf16,
        vram_gb=env.vram_gb,
        drive_free_gb=env.drive_free_gb,
        scratch_free_gb=env.scratch_free_gb,
    )
    for d in (env.feat_dir, env.traj_persist_dir, env.traj_scratch_dir):
        os.makedirs(d, exist_ok=True)

    bench_df, pool_df, tr_idx, va_idx, te_idx, classes = load_and_split_open_pool_v23()
    c2i = {c: i for i, c in enumerate(classes)}
    y_bench_str = bench_df["model"].to_numpy(dtype=object)
    y_bench_i = np.array([c2i[c] for c in y_bench_str], dtype=np.int64)
    p_bench_raw = bench_df["prompt_canon"].to_numpy()
    y_pool_i = np.array([c2i[c] for c in pool_df["model"].to_numpy()], dtype=np.int64)
    p_pool_id = pd.factorize(pool_df["prompt_canon"])[0].astype(np.int64)

    layer_ids = TARGET_LAYERS_DEFAULT
    batch_size = 24 if env.vram_gb >= 22.0 else 16
    max_len = 512
    shard_size = 2000

    # ── 1. Load Qwen3-8B-Base & fit leak-free 48-D trajectory projection basis strictly on tr_cal + pilot 12k ──
    tok, model = load_qwen_observer(env, PROBE_MODEL_DEFAULT)
    basis_path = os.path.join(env.traj_persist_dir, "basis_openpool_v23_L5-23_r30.npz")
    if os.path.exists(basis_path):
        raw = np.load(basis_path)
        bases = {lid: {k[len(f"L{lid}_"):]: raw[k] for k in raw.files if k.startswith(f"L{lid}_")} for lid in layer_ids}
        print(f"[Basis] Cache hit: {basis_path}")
    else:
        pilot_dir = os.path.join(env.traj_persist_dir, "pilot_means")
        h_tr = extract_mean_only_sharded(
            "bench_tr", bench_df["text"].iloc[tr_idx].tolist(), tok, model,
            out_dir=pilot_dir, layer_ids=layer_ids, batch_size=batch_size, max_len=max_len, shard_size=500,
        )
        n_pilot = min(12_000, len(pool_df))
        h_pp = extract_mean_only_sharded(
            f"pool_pilot{n_pilot}", pool_df["text"].iloc[:n_pilot].tolist(), tok, model,
            out_dir=pilot_dir, layer_ids=layer_ids, batch_size=batch_size, max_len=max_len, shard_size=2000,
        )
        y_fit = np.concatenate([y_bench_i[tr_idx], y_pool_i[:n_pilot]], axis=0)
        bases, flat = {}, {}
        for j, lid in enumerate(layer_ids):
            b = fit_leakfree_trajectory_basis(
                np.concatenate([h_tr[:, j], h_pp[:, j]], axis=0), y_fit, len(classes), n_res_dims=30, seed=42
            )
            bases[lid] = b
            print(f"  [Basis L{lid}] LW alpha={float(b['lda_alpha']):.4f} on {len(y_fit):,} leak-free passages")
            for k, v in b.items():
                flat[f"L{lid}_{k}"] = v
        np.savez_compressed(basis_path, **flat)

    # ── 2. Extract ALL 5,760 benchmark passages (tr_cal + va + te) once (~8 min) ──
    print("\n=== Extracting 5,760 Benchmark Passages (tr_cal / va / untouched te) ===")
    bench_manifest = extract_full_sequence_trajectories(
        tag="bench5760",
        texts=bench_df["text"].tolist(),
        tok=tok,
        model=model,
        bases=bases,
        env=env,
        layer_ids=layer_ids,
        batch_size=batch_size,
        max_len=max_len,
        shard_size=600,
        save_h_bins=True,
        save_res_views=True,
        save_h_bins_to_drive=False,
    )
    real_compact = load_compact_manifest(bench_manifest)
    real_h_bins = load_h_bins_manifest(bench_manifest)
    real_h_res = load_h_res_manifest(bench_manifest)

    # ── 3. Progressive Extraction & Automatic Milestone Benchmarks across the FULL 264,768 Pool! ──
    # Milestones in number of 2,000-row shards: 6 (12k), 25 (50k), 50 (100k), FULL (133 shards = 264,768!)
    n_pool_tot = len(pool_df)
    total_shards = (n_pool_tot + shard_size - 1) // shard_size
    milestones = [m for m in (6, 25, 50, total_shards) if m <= total_shards]
    if total_shards not in milestones:
        milestones.append(total_shards)

    pool_texts = pool_df["text"].tolist()
    prev_end = 0
    all_compact_paths: List[str] = []
    all_bins_paths: List[str] = []
    all_res_paths: List[str] = []

    for m_shards in milestones:
        target_rows = min(n_pool_tot, m_shards * shard_size)
        if target_rows > prev_end:
            print(f"\n=== Extracting Pool Shards [{prev_end:,} -> {target_rows:,} / {n_pool_tot:,}] ===")
            # Reload observer if it was freed for a previous neural milestone
            if model is None:
                tok, model = load_qwen_observer(env, PROBE_MODEL_DEFAULT)
            sub_manifest = extract_full_sequence_trajectories(
                tag=f"pool_seg_{prev_end:06d}_{target_rows:06d}",
                texts=pool_texts[prev_end:target_rows],
                tok=tok,
                model=model,
                bases=bases,
                env=env,
                layer_ids=layer_ids,
                batch_size=batch_size,
                max_len=max_len,
                shard_size=shard_size,
                save_h_bins=True,
                save_res_views=True,
                save_h_bins_to_drive=False,
            )
            all_compact_paths.extend(sub_manifest.compact_paths)
            all_bins_paths.extend([p for p in sub_manifest.bins_paths if p is not None])
            if sub_manifest.res_views_paths:
                all_res_paths.extend([p for p in sub_manifest.res_views_paths if p is not None])
            prev_end = target_rows

        # Free 8B observer VRAM during neural probe & DRIFT-HardSupCon training at this milestone
        del model
        model = None
        free_gpu()

        cur_manifest = ShardManifest(
            tag=f"openpool_v23_n{target_rows}",
            n_total=target_rows,
            shard_size=shard_size,
            layer_ids=layer_ids,
            compact_paths=list(all_compact_paths),
            bins_paths=list(all_bins_paths),
            res_views_paths=list(all_res_paths),
        )
        m_out_dir = os.path.join(work_root, f"results_milestone_n{target_rows}")
        print(f"\n{'='*78}")
        print(f"RUNNING FULL DRIFT-SupLDA + TRAJECTORY MILESTONE AT N_pool = {target_rows:,} (elapsed={(time.time()-t_start)/60:.1f}m)")
        print(f"{'='*78}")
        summary = run_trajectory_probing_from_extracted(
            real_compact=real_compact,
            real_h_bins=real_h_bins,
            real_h_res=real_h_res,
            pool_manifest=cur_manifest,
            y_pool_i=y_pool_i[:target_rows],
            p_pool_id=p_pool_id[:target_rows],
            y_real_str=y_bench_str,
            prompt_ids_real=p_bench_raw,
            tr55_idx=tr_idx,
            va25_idx=va_idx,
            te20_idx=te_idx,
            classes=classes,
            layer_ids=layer_ids,
            out_dir=m_out_dir,
            device=env.device,
            native_bf16=env.native_bf16,
            markov_states=32,
            pre_epochs=8 if target_rows <= 50_000 else 6,
            ft_epochs=18,
            batch_size=256,
            run_neural=True,
            seed=42,
        )
        _mirror_to_drive(m_out_dir, f"results_milestone_n{target_rows}")

        # Write a live compact progress index so we can inspect scaling curve at any moment!
        prog_path = os.path.join(work_root, "scaling_progress.jsonl")
        with open(prog_path, "a", encoding="utf-8") as f:
            f.write(
                json.dumps(
                    {
                        "n_pool": target_rows,
                        "elapsed_min": round((time.time() - t_start) / 60.0, 2),
                        "headline_test_bal": {
                            k: round(v["test"]["bal_acc"], 4)
                            for k, v in summary["results"].items()
                            if k in (
                                "Baseline_M4_StaticMean_40_60",
                                "S0_PureSyntactic_5StateMarkov48",
                                "S0_PureSyntactic_LengthDeflated",
                                "T0_DecodingTempEst_16D",
                                "T1_PureDrift_Q4minusQ1_L5L23",
                                "T1_MultiStage_Full4096_Stack",
                                "T1_MultiStage_ShrinkageQDA",
                                "DRIFT_SynRes_Full4096_Stack",
                                "Audit_SynRes_Orthogonal_To_M4_And_Len",
                                "ApplesToApples_M4_Plus_SynRes_60_40",
                                "T2a_Markov_Distributional_TopicBlind",
                                "T2_Markov_Ensemble_L5L23Dist",
                                "T3_VAR1_L5L23_Blend",
                                "T4a_TrajectoryTCN_Calibrated",
                                "T4b_TrajectoryBiGRUAttn_Calibrated",
                                "DRIFT_HardSupCon_Calibrated",
                                "T5_OOF_Calibrated_FullTrajectory_Fusion",
                            )
                        },
                    }
                )
                + "\n"
            )

    print(f"\nALL FULL COMMUNITY MILESTONES COMPLETE in {(time.time() - t_start)/60:.1f} min!")


if __name__ == "__main__":
    main()
