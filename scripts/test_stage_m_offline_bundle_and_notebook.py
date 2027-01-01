"""CPU-only Phase 5 Part B regression checks.

Uses temporary artifacts exclusively. Requires NumPy, SciPy, scikit-learn,
pandas and PyArrow. The safetensors fixture uses the documented binary
container layout directly and requires neither torch nor safetensors.

The converter and exporter are independent Phase 5 prerequisites. Missing
converter code or unsafe exporter calls are reported as failures. Independent
checks still run so that a prerequisite failure cannot conceal regressions.
"""
from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import struct
import sys
import tempfile
import traceback
from typing import Any

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

os.environ["VOX_V3_SKIP_AUTORUN"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
BUILDER = SCRIPTS / "build_kaggle_offline_inference_notebook.py"
EXPORTER = SCRIPTS / "export_kaggle_offline_weights_bundle.py"
CONVERTER = SCRIPTS / "convert_deployable_bert_fp16.py"
NOTEBOOK = ROOT / "notebooks" / "vox_v3_kaggle_offline_code_submission.ipynb"
SRC = ROOT / "src" / "ntl_ext"
REFERENCE = SRC / "stage_m_set_transformer_and_domain_adapt.py"

URL = re.compile(r"https?://", re.IGNORECASE)
PIP = re.compile(r"\bpip(?:3(?:\.\d+)?)?\s+install\b", re.IGNORECASE)
NETWORK = {
    "requests", "urllib", "urllib3", "httpx", "aiohttp", "socket",
    "kagglehub", "wget", "gdown",
}


def load_module(path: Path, name: str):
    if not path.is_file():
        raise FileNotFoundError(f"Required source missing: {path}")
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(str(path))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def code_cells(notebook: dict):
    for i, cell in enumerate(notebook["cells"]):
        if cell["cell_type"] == "code":
            yield i, "".join(cell["source"])


def audit_source(source: str, label: str) -> list[str]:
    errors = []
    try:
        tree = ast.parse(source, filename=label)
    except SyntaxError as exc:
        return [f"{label}: {exc}"]

    def error(node, message):
        errors.append(f"{label}:{getattr(node, 'lineno', 0)}: {message}")

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] in NETWORK:
                    error(node, f"network import {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            if (node.module or "").split(".")[0] in NETWORK:
                error(node, f"network import {node.module}")
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            if URL.search(node.value):
                error(node, "network URL")
            if PIP.search(node.value):
                error(node, "package installation command")
        elif isinstance(node, ast.Call):
            fn = node.func
            name = fn.attr if isinstance(fn, ast.Attribute) else getattr(fn, "id", "")
            kwargs = {kw.arg: kw.value for kw in node.keywords}
            if name == "from_pretrained":
                for key, expected in (("local_files_only", True), ("trust_remote_code", False)):
                    value = kwargs.get(key)
                    if not isinstance(value, ast.Constant) or value.value is not expected:
                        error(node, f"from_pretrained requires literal {key}={expected}")
            if "allow_pickle" in kwargs:
                value = kwargs["allow_pickle"]
                if not isinstance(value, ast.Constant) or value.value is not False:
                    error(node, "allow_pickle must be literal False")
            if (
                name == "load" and isinstance(fn, ast.Attribute)
                and isinstance(fn.value, ast.Name) and fn.value.id in ("np", "numpy")
            ):
                value = kwargs.get("allow_pickle")
                if not isinstance(value, ast.Constant) or value.value is not False:
                    error(node, "np.load requires explicit allow_pickle=False")
            if name in ("urlopen", "urlretrieve", "hf_hub_download", "snapshot_download"):
                error(node, f"download function {name}")
            if name in ("run", "Popen", "check_call", "check_output", "system") and node.args:
                command = node.args[0]
                if isinstance(command, (ast.List, ast.Tuple)):
                    tokens = [
                        item.value for item in command.elts
                        if isinstance(item, ast.Constant) and isinstance(item.value, str)
                    ]
                    if PIP.search(" ".join(tokens)):
                        error(node, "package installation subprocess")
    return errors


def test_hygiene(generated: dict):
    errors = []
    for path in (EXPORTER, BUILDER, CONVERTER):
        if not path.is_file():
            errors.append(f"Missing required source: {path}")
            continue
        errors.extend(audit_source(path.read_text(encoding="utf-8-sig"), path.name))

    notebooks = [("generated", generated)]
    if NOTEBOOK.is_file():
        notebooks.append((NOTEBOOK.name, json.loads(NOTEBOOK.read_text(encoding="utf-8-sig"))))
    else:
        errors.append(f"Missing notebook: {NOTEBOOK}")

    for name, notebook in notebooks:
        cells = list(code_cells(notebook))
        if not cells:
            errors.append(f"{name}: no executable cells")
        for i, source in cells:
            errors.extend(audit_source(source, f"{name}#cell_{i}"))

    if errors:
        raise AssertionError("\n".join(errors))


def execute_definitions(notebook: dict) -> dict:
    namespace = {"__name__": "stage_m_offline_test"}
    for i, source in code_cells(notebook):
        errors = audit_source(source, f"generated#cell_{i}")
        if errors:
            raise AssertionError("\n".join(errors))
        exec(compile(source, f"generated#cell_{i}", "exec"), namespace)
    return namespace


def test_namespace(ns: dict):
    rng = np.random.default_rng(275)
    x = rng.normal(size=(41, 127)).astype(np.float32)
    x[0, 0] = 0.0
    stage = ns["stage_m_spow75_unit_l2_rows"]
    legacy = ns["spow75_l2_rows"]
    assert stage is not legacy
    a = np.linalg.norm(stage(x), axis=1)
    b = np.linalg.norm(legacy(x, scale_views=10), axis=1)
    assert float(np.max(np.abs(a - 1.0))) < 1e-6
    assert float(np.max(np.abs(b - 1.0 / np.sqrt(10.0)))) < 1e-6
    zero = np.zeros((2, 7), dtype=np.float32)
    assert np.array_equal(stage(zero), zero)
    assert np.array_equal(legacy(zero, scale_views=10), zero)


def reference_namespace() -> dict:
    """Load the actual reference implementation without importing the GPU package."""
    namespace = {"__name__": "_stage_m_reference_cpu", "__file__": str(REFERENCE)}
    source = REFERENCE.read_text(encoding="utf-8-sig")
    tree = ast.parse(source, filename=str(REFERENCE))
    tree.body = [
        node for node in tree.body
        if not (
            isinstance(node, ast.ImportFrom)
            and node.module == "ntl_ext.stage_k_kaggle_uneven_batch_decoder"
        )
    ]
    exec(compile(tree, str(REFERENCE), "exec"), namespace)
    namespace["_BITMASK_TABLE_CACHE"] = {}
    for filename, name in (
        ("codex_prompt_permanent_and_interaction.py", "_get_bitmask_dp_tables"),
        ("stage_k_kaggle_uneven_batch_decoder.py", "_overmerged_capacity_sinkhorn"),
    ):
        path = SRC / filename
        module = ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
        matches = [
            node for node in module.body
            if isinstance(node, ast.FunctionDef) and node.name == name
        ]
        assert len(matches) == 1, (filename, name)
        exec(compile(ast.Module(body=matches, type_ignores=[]), str(path), "exec"), namespace)
    return namespace


def test_exact_b3(ns: dict):
    reference = reference_namespace()
    target = ns["batched_exact_b3_subset_marginalized_permanent"]
    expected_fn = reference["batched_exact_b3_subset_marginalized_permanent"]
    rng = np.random.default_rng(20261230)
    worst = 0.0
    for m in (4, 6, 10, 18):
        n = 2 * m
        permutation = rng.permutation(n)
        groups = [permutation[:m].tolist(), permutation[m:].tolist()]
        unary = rng.normal(0.0, 0.75, (n, 18))
        gram = rng.normal(0.0, 0.20, (18, 18))
        gram = 0.5 * (gram + gram.T)
        np.fill_diagonal(gram, 0.0)
        for psi in (0.0, 1.0):
            kwargs = {
                "G_by_m": {m: gram},
                "tau": 0.55,
                "psi_scale": psi,
                "dtype": np.float64,
                "scale_singletons_by_tau": True,
            }
            actual = target(unary, groups, **kwargs)
            expected = expected_fn(unary, groups, force_numpy_ref=True, **kwargs)
            difference = float(np.max(np.abs(actual - expected)))
            worst = max(worst, difference)
            assert difference < 1e-12, (m, psi, difference)
            assert actual.dtype == np.float64
            assert actual.shape == (n, 18)
            assert np.isfinite(actual).all()
            assert np.min(actual) >= -1e-14
            assert np.max(actual) <= 1.0 + 1e-12
            assert np.max(np.abs(actual.sum(axis=1) - 1.0)) < 1e-12
            for group in groups:
                columns = actual[group].sum(axis=0)
                assert np.max(columns) <= 1.0 + 1e-12
                assert abs(float(columns.sum()) - m) < 1e-12
                if m == 18:
                    assert np.max(np.abs(columns - 1.0)) < 1e-12
    print(f"  B3 maximum absolute error = {worst:.3e}")


def write_json(path: Path, value: Any):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2), encoding="utf-8")


def test_dispatch(ns: dict, root: Path):
    root.mkdir(parents=True, exist_ok=True)
    qwen = root / "a_adapter"
    modern = root / "b_single_reader"
    roberta = root / "c_voice_reader"
    names = [
        f"L{layer}_{kind}"
        for layer in (24, 30, 36) for kind in ("last", "mean", "att")
    ] + ["z_norm", "L6_eval_mean", "L15_eval_mean"]
    write_json(qwen / "reader_manifest.json", {
        "schema_version": "stage_m_v1", "manifest_revision": 2,
        "backbone": "qwen3_8b", "repo": "Qwen/Qwen3-8B-Base",
        "pool_mode": "reader_b", "layers": [24, 30, 36],
        "extra_eval_layers": [6, 15], "view_names": names,
        "n_views": 12, "z_white_dim": 384,
    })
    (qwen / "adapter_model.safetensors").touch()
    write_json(qwen / "adapter_config.json", {"use_rslora": True})
    nested = qwen / "nested"
    nested.mkdir()
    (nested / "adapter_model.safetensors").touch()

    for folder, tag, model_type in (
        (modern, "modernbert_base", "modernbert"),
        (roberta, "roberta_base", "roberta"),
    ):
        write_json(folder / "reader_manifest.json", {
            "schema_version": "stage_m_v1", "manifest_revision": 2,
            "tag": tag, "n_views": 16, "z_white_dim": 192,
            "rms_oof_frozen_head_fit_only": True,
        })
        write_json(folder / "hf_model" / "config.json", {
            "model_type": model_type, "hidden_size": 768, "num_labels": 18,
            "architectures": ["RobertaForSequenceClassification"],
        })
        (folder / "hf_model" / "model.safetensors").touch()
        (folder / "role_head.pt").touch()
        np.savez(folder / "openpool_multiview_head.npz", n_views=np.array([16]))

    base = root / "qwen8"
    write_json(base / "config.json", {
        "model_type": "qwen3", "hidden_size": 4096, "num_hidden_layers": 36,
        "architectures": ["Qwen3ForCausalLM"],
    })
    (base / "model.safetensors").touch()
    found = ns["discover_kaggle_offline_assets"](
        extra_roots=[str(nested), str(modern / "hf_model"), str(root)]
    )
    readers = {
        Path(item["path"]).resolve(): item for item in found["stage_m_readers"]
        if Path(item["path"]).resolve().is_relative_to(root.resolve())
    }
    assert set(readers) == {qwen.resolve(), modern.resolve(), roberta.resolve()}
    assert {v["tag"] for v in readers.values()} == {
        "qwen3_8b", "modernbert_base", "roberta_base",
    }
    assert readers[qwen.resolve()]["manifest"]["view_names"] == names
    assert Path(readers[qwen.resolve()]["base_dir"]).resolve() == base.resolve()
    legacy = found["qwen3_4b_rslora_ckpt"]
    assert legacy is None or not Path(legacy).resolve().is_relative_to(root.resolve())
    for key in ("compact_reader_dirs", "cross_encoder_twin_dirs", "xperp_observer_dirs"):
        assert not any(Path(p).resolve().is_relative_to(root.resolve()) for p in found[key])

    actual_legacy = root / "z_legacy"
    actual_legacy.mkdir()
    adapter = actual_legacy / "adapter_model.safetensors"
    adapter.touch()
    found = ns["discover_kaggle_offline_assets"](extra_roots=[str(root)])
    assert Path(found["qwen3_4b_rslora_ckpt"]).resolve() == adapter.resolve()


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_safetensors(path: Path, data: np.ndarray):
    data = np.ascontiguousarray(data, dtype="<f4")
    header = {
        "__metadata__": {"format": "pt"},
        "embeddings.word_embeddings.weight": {
            "dtype": "F32", "shape": list(data.shape),
            "data_offsets": [0, data.nbytes],
        },
    }
    encoded = json.dumps(header, separators=(",", ":")).encode("utf-8")
    encoded += b" " * (-len(encoded) % 8)
    path.write_bytes(struct.pack("<Q", len(encoded)) + encoded + data.tobytes())


def read_safetensors(path: Path):
    blob = path.read_bytes()
    assert len(blob) >= 8
    length = struct.unpack("<Q", blob[:8])[0]
    assert 0 < length <= len(blob) - 8
    header = json.loads(blob[8:8 + length].decode("utf-8"))
    payload = memoryview(blob)[8 + length:]
    tensors = {}
    for name, info in header.items():
        if name == "__metadata__":
            continue
        dtype = {"F32": "<f4", "F16": "<f2"}[info["dtype"]]
        start, end = info["data_offsets"]
        assert 0 <= start <= end <= len(payload)
        tensors[name] = np.frombuffer(payload[start:end], dtype=dtype).reshape(info["shape"])
    return tensors


def manifest_hashes(value, prefix=""):
    result = {}
    if isinstance(value, dict):
        for key, item in value.items():
            result.update(manifest_hashes(item, f"{prefix}/{key}"))
    elif isinstance(value, list):
        for i, item in enumerate(value):
            result.update(manifest_hashes(item, f"{prefix}/{i}"))
    elif isinstance(value, str) and re.fullmatch(r"[0-9a-fA-F]{64}", value):
        result[prefix] = value.lower()
    return result


def test_converter(root: Path):
    converter = load_module(CONVERTER, "_stage_m_converter")
    source = root / "deployable_roberta_base"
    destination = root / "deployable_roberta_base_fp16"
    hf = source / "hf_model"
    hf.mkdir(parents=True)
    weights = hf / "model.safetensors"
    rng = np.random.default_rng(271)
    original = rng.normal(size=(512, 128)).astype(np.float32)
    write_safetensors(weights, original)
    write_json(hf / "config.json", {
        "architectures": ["RobertaModel"], "model_type": "roberta",
        "hidden_size": 128, "vocab_size": 512, "torch_dtype": "float32",
    })
    write_json(hf / "tokenizer_config.json", {"model_max_length": 384})
    write_json(hf / "tokenizer.json", {"version": "1.0", "model": {"type": "BPE", "vocab": {}, "merges": []}})
    (source / "role_head.pt").write_bytes(b"opaque-role-head-fixture")
    np.savez(
        source / "openpool_multiview_head.npz",
        n_views=np.array([6]), rms_oof=np.ones(9), w_hat=np.full(9, 1.0 / 9.0),
    )
    write_json(source / "reader_manifest.json", {
        "schema_version": "stage_m_v1", "manifest_revision": 2,
        "tag": "roberta_base", "repo": "FacebookAI/roberta-base",
        "pool_mode": "legacy_6view", "n_views": 6,
        "d_hidden": 128, "d_emb": 768, "z_white_dim": 128,
        "rms_oof_frozen_head_fit_only": True,
    })
    before = {
        p.relative_to(source): sha256(p) for p in source.rglob("*") if p.is_file()
    }
    converter.convert_single_deployable_reader_fp16(str(source), str(destination))
    after = {
        p.relative_to(source): sha256(p) for p in source.rglob("*") if p.is_file()
    }
    assert before == after, "FP16 conversion modified the source"
    converted = destination / "hf_model" / "model.safetensors"
    assert converted.is_file(), converted
    name = "embeddings.word_embeddings.weight"
    src_tensor = read_safetensors(weights)[name]
    dst_tensor = read_safetensors(converted)[name]
    assert src_tensor.dtype == np.dtype("<f4")
    assert dst_tensor.dtype == np.dtype("<f2")
    assert np.array_equal(src_tensor, original)
    assert np.array_equal(dst_tensor, original.astype(np.float16))
    ratio = converted.stat().st_size / weights.stat().st_size
    assert 0.49 < ratio < 0.51, ratio
    config = json.loads((destination / "hf_model" / "config.json").read_text(encoding="utf-8"))
    assert config.get("torch_dtype", config.get("dtype")) == "float16"
    for filename in ("role_head.pt", "openpool_multiview_head.npz"):
        assert sha256(destination / filename) == sha256(source / filename)
    manifest = json.loads((destination / "reader_manifest.json").read_text(encoding="utf-8"))
    assert manifest["schema_version"] == "stage_m_v1"
    hashes = manifest_hashes(manifest)
    assert hashes, "No SHA-256 hashes in converted reader_manifest.json"
    assert sha256(converted) in hashes.values(), "Missing converted weight SHA-256"
    known_hashes = set(before.values()) | {
        sha256(p) for p in destination.rglob("*")
        if p.is_file() and p.name != "reader_manifest.json"
    }
    for key, digest in hashes.items():
        assert digest in known_hashes, f"Unmatched manifest SHA-256 at {key}"
    print(f"  FP16/source size ratio = {ratio:.5f}")


def synthetic_bundle(path: Path):
    rng = np.random.default_rng(20270101)

    def random_weights(*shape):
        return rng.normal(0.0, 0.025, shape).astype(np.float32)

    np.savez_compressed(
        path,
        beta_poisson=random_weights(18, 64),
        w_overdisp=np.ones(64),
        base_rate_64=np.full(64, 0.05),
        struct_mu=np.zeros(152),
        struct_sd=np.ones(152),
        W_struct_unary=random_weights(152, 18),
        b_struct_unary=random_weights(18),
        W_struct_within=random_weights(152, 18),
        W_char8k_unary_f16=random_weights(256, 18).astype(np.float16),
        b_char8k_unary=random_weights(18),
        W_struct_pairs_28=random_weights(152, 28),
        gamma_struct_pairs_28=np.full(28, 0.1),
        gamma_pairs_25600d=np.zeros(29),
        pairs_25600d=np.empty((0, 2), dtype=np.int64),
        gamma_ce_twins_28=np.zeros(28),
        W_cg_29=np.zeros((28, 29)),
        Lv_cg_29=np.zeros((28, 29, 1)),
        Rv_cg_29=np.zeros((28, 29, 1)),
        ma_cg_29=np.zeros((28, 29)),
        W_odd87=np.zeros((28, 87)),
        stream_rms_scales=np.ones(8),
        w_short_lean_triad=np.array([0.72, 0.28, 0, 0, 0, 0, 0, 0]),
        w_long_lean_triad=np.array([0.60, 0.40, 0, 0, 0, 0, 0, 0]),
        Wb_length_trend_lean_2699=np.zeros((3, 18)),
        ce_ambiguity_gate_min=np.array([0.12]),
    )


def test_parquet(ns: dict, root: Path):
    import pandas as pd
    import pyarrow as pa
    import pyarrow.parquet as pq

    root.mkdir(parents=True, exist_ok=True)
    bundle = root / "vox_v3_offline_weights_bundle.npz"
    synthetic_bundle(bundle)
    runner = ns["run_vox_v3_kaggle_offline_submission"]
    classes = set(ns["SORTED_18_MODELS"])
    assert len(classes) == 18
    rng = np.random.default_rng(1842)

    for n in (0, 1, 3, 18, 54, 120, 126, 360):
        texts = []
        for i in range(n):
            topic = i // 18
            label = hashlib.sha256(f"topic-{topic}".encode()).hexdigest()[:12]
            texts.append(
                f"Consider the distinctive subject {label}. "
                f"The observation about {label} has example {i % 18}. "
                f"An independent explanation follows for passage {i}."
            )
        if n == 1:
            texts = [""]
        if n == 3:
            texts = ["", " \n\t ", "Ultra short punctuation-free stub"]
        test_df = pd.DataFrame({
            "id": [f"row-{n:03d}-{i:05d}" for i in range(n)],
            "text": texts,
        }, columns=["id", "text"]).iloc[rng.permutation(n)].reset_index(drop=True)
        csv_path = root / "test.csv"
        test_df[["id", "text"]].to_csv(csv_path, index=False)
        parquet = root / "submission.parquet"
        if parquet.exists():
            parquet.unlink()
        result = runner(
            test_csv_path=str(csv_path),
            bundle_npz_path=str(bundle),
            output_parquet=str(parquet),
            extra_search_roots=[str(root)],
            allow_gpu_backbones=False,
        )
        assert result["n_rows"] == n
        assert parquet.is_file()
        assert parquet.read_bytes()[:4] == b"PAR1"
        table = pq.read_table(parquet)
        assert table.column_names == ["id", "model"]
        assert table.num_rows == n
        assert all(pa.types.is_string(field.type) for field in table.schema)
        assert all(column.null_count == 0 for column in table.columns)
        assert table["id"].to_pylist() == test_df["id"].tolist()
        models = table["model"].to_pylist()
        assert all(isinstance(model, str) and model in classes for model in models)
        readback = table.to_pandas()
        assert not readback.isna().any().any()
        assert list(readback.columns) == ["id", "model"]
        assert readback["id"].tolist() == test_df["id"].tolist()
        print(f"  N={n:3d} verified {table.num_rows} rows")


def main() -> int:
    if not __debug__:
        raise RuntimeError("Run without Python optimization so regression assertions remain enabled")
    builder = load_module(BUILDER, "_stage_m_builder")
    if importlib.util.find_spec("pyarrow") is None:
        private = Path(builder.PRIVATE_PYDEPS_DIR)
        if private.is_dir():
            sys.path.append(str(private))

    failures = []
    original_cwd = Path.cwd()
    with tempfile.TemporaryDirectory(prefix="stage_m_offline_") as temp:
        root = Path(temp).resolve()
        try:
            os.chdir(root)
            generated_path = root / NOTEBOOK.name
            builder.build_notebook(str(generated_path))
            generated = json.loads(generated_path.read_text(encoding="utf-8"))
            ns = execute_definitions(generated)
            checks = (
                ("1 AST and offline hygiene", lambda: test_hygiene(generated)),
                ("2 Stage-M and legacy normalization separation", lambda: test_namespace(ns)),
                ("3 Exact float64 B3 DP parity", lambda: test_exact_b3(ns)),
                ("4 Stage-M manifest dispatch", lambda: test_dispatch(ns, root / "dispatch")),
                ("5 FP16 converter roundtrip", lambda: test_converter(root / "converter")),
                ("6 Offline runner and PyArrow Parquet", lambda: test_parquet(ns, root / "runner")),
            )
            for name, test in checks:
                try:
                    test()
                except Exception as exc:
                    failures.append((name, str(exc)))
                    print(f"FAIL {name}: {exc}", file=sys.stderr, flush=True)
                    traceback.print_exc()
                else:
                    print(f"PASS {name}", flush=True)
        finally:
            os.chdir(original_cwd)

    if failures:
        print(f"FAILED {len(failures)}/6 checks", file=sys.stderr)
        return 1
    print("PASS all 6 Stage-M offline regression checks")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
