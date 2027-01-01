"""
Convert a local Stage-M deployable bidirectional reader to FP16.

The source directory is never modified. Conversion requires only Python and
NumPy. Optional raw-text parity verification additionally requires PyTorch,
Transformers, SciPy and the repository's bidirectional reader implementation.

Examples:
    python scripts/convert_deployable_bert_fp16.py \
        results/stage_m_deployable/deployable_modernbert_base \
        results/stage_m_deployable_fp16/deployable_modernbert_base

    python scripts/convert_deployable_bert_fp16.py \
        results/stage_m_deployable/deployable_roberta_base \
        results/stage_m_deployable_fp16/deployable_roberta_base \
        --verify-parity

All model and tokenizer reloads are local-only.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import struct
import sys
import tempfile
from typing import Any, BinaryIO, Dict, List, Optional, Sequence, Tuple

import numpy as np


_MAX_HEADER_BYTES = 100_000_000
_CHUNK_BYTES = 8 * 1024 * 1024
_MANIFEST_NAME = "reader_manifest.json"

_DTYPE_BYTES = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
    "F8_E8M0": 1,
    "I16": 2,
    "U16": 2,
    "F16": 2,
    "BF16": 2,
    "I32": 4,
    "U32": 4,
    "F32": 4,
    "I64": 8,
    "U64": 8,
    "F64": 8,
    "C64": 8,
    "C128": 16,
}

_PARITY_TEXTS = (
    "The meeting ended early. Everyone went home.",
    "A useful explanation starts with a concrete example and builds from there.",
    "First, gather the necessary materials. Then follow these steps carefully.",
    "Why does the result change when we reverse the order of operations?",
    "There are several plausible explanations, although the evidence remains limited.",
    "In 2024, the group recorded 17 observations across three independent trials.",
    "Hello! What would you like to explore today?",
    "One approach is to compare the two cases directly.\n\nThe second is to test each assumption.",
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(_CHUNK_BYTES), b""):
            h.update(chunk)
    return h.hexdigest()


def _directory_bytes(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def _read_json(path: Path) -> Dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return data


def _write_json(path: Path, value: Dict[str, Any]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(
            value,
            stream,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
            sort_keys=True,
        )
        stream.write("\n")


def _unique_object(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
    result: Dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate safetensors header key: {key!r}")
        result[key] = value
    return result


def _read_exact(stream: BinaryIO, count: int) -> bytes:
    data = stream.read(count)
    if len(data) != count:
        raise ValueError(f"Truncated safetensors file: expected {count} bytes")
    return data


def _read_safetensors_header(
    path: Path,
) -> Tuple[Dict[str, Any], int, List[Tuple[int, int, str]]]:
    file_size = path.stat().st_size
    with path.open("rb") as stream:
        header_len = struct.unpack("<Q", _read_exact(stream, 8))[0]
        if not 2 <= header_len <= _MAX_HEADER_BYTES or header_len > file_size - 8:
            raise ValueError(f"Invalid safetensors header length in {path}")
        raw = _read_exact(stream, header_len)

    if not raw.startswith(b"{"):
        raise ValueError(f"Invalid safetensors JSON header in {path}")
    header = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_object)
    if not isinstance(header, dict):
        raise ValueError(f"Expected a safetensors header object in {path}")

    payload_start = 8 + header_len
    payload_size = file_size - payload_start
    entries: List[Tuple[int, int, str]] = []

    for name, desc in header.items():
        if name == "__metadata__":
            if not isinstance(desc, dict) or not all(
                isinstance(k, str) and isinstance(v, str) for k, v in desc.items()
            ):
                raise ValueError(f"Invalid safetensors metadata in {path}")
            continue
        if not isinstance(desc, dict):
            raise ValueError(f"Invalid descriptor for {name!r}")
        shape = desc.get("shape")
        offsets = desc.get("data_offsets")
        dtype = desc.get("dtype")
        if not isinstance(dtype, str):
            raise ValueError(f"Missing dtype for {name!r}")
        if not isinstance(shape, list) or any(
            type(d) is not int or d < 0 for d in shape
        ):
            raise ValueError(f"Invalid tensor shape for {name!r}")
        if (
            not isinstance(offsets, list)
            or len(offsets) != 2
            or any(type(v) is not int for v in offsets)
        ):
            raise ValueError(f"Invalid data offsets for {name!r}")
        start, end = offsets
        if not 0 <= start <= end <= payload_size:
            raise ValueError(f"Out-of-range payload for {name!r}")

        item_bytes = _DTYPE_BYTES.get(dtype)
        if item_bytes is not None and math.prod(shape) * item_bytes != end - start:
            raise ValueError(f"Tensor byte-size mismatch for {name!r}")
        entries.append((start, end, name))

    entries.sort(key=lambda item: (item[0], item[1], item[2]))
    cursor = 0
    for start, end, name in entries:
        if start != cursor:
            raise ValueError(f"Gap or overlapping payload at tensor {name!r}")
        cursor = end
    if cursor != payload_size:
        raise ValueError(f"Unreferenced safetensors payload bytes in {path}")
    if not entries:
        raise ValueError(f"No tensors in {path}")
    return header, payload_start, entries


def _copy_exact(src: BinaryIO, dst: BinaryIO, count: int) -> None:
    remaining = count
    while remaining:
        chunk = _read_exact(src, min(remaining, _CHUNK_BYTES))
        dst.write(chunk)
        remaining -= len(chunk)


def _convert_numpy(src: Path, dst: Path) -> Dict[str, Any]:
    """Stream little-endian F32 tensors to F16 and preserve all other bytes."""
    header, payload_start, entries = _read_safetensors_header(src)
    updated: Dict[str, Any] = {}
    if "__metadata__" in header:
        updated["__metadata__"] = dict(header["__metadata__"])

    out_offset = 0
    converted = 0
    converted_elements = 0
    for start, end, name in entries:
        desc = dict(header[name])
        size = end - start
        if desc["dtype"] == "F32":
            desc["dtype"] = "F16"
            size //= 2
            converted += 1
            converted_elements += size // 2
        desc["data_offsets"] = [out_offset, out_offset + size]
        out_offset += size
        updated[name] = desc

    encoded = json.dumps(
        updated,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    encoded += b" " * (-len(encoded) % 8)
    if len(encoded) > _MAX_HEADER_BYTES:
        raise ValueError("Converted safetensors header is too large")

    with src.open("rb") as inp, dst.open("xb") as out:
        out.write(struct.pack("<Q", len(encoded)))
        out.write(encoded)
        inp.seek(payload_start)
        for start, end, name in entries:
            remaining = end - start
            if header[name]["dtype"] != "F32":
                _copy_exact(inp, out, remaining)
                continue
            while remaining:
                count = min(remaining, _CHUNK_BYTES)
                raw = _read_exact(inp, count)
                values = np.frombuffer(raw, dtype="<f4")
                if not np.isfinite(values).all():
                    raise ValueError(f"Non-finite F32 source tensor: {name}")
                with np.errstate(over="raise", invalid="raise"):
                    try:
                        half = values.astype("<f2")
                    except FloatingPointError as exc:
                        raise ValueError(f"FP16 overflow in tensor {name!r}") from exc
                out.write(half.tobytes(order="C"))
                remaining -= count
        out.flush()
        os.fsync(out.fileno())

    if dst.stat().st_size != 8 + len(encoded) + out_offset:
        raise RuntimeError(f"Converted payload length mismatch for {dst}")
    return {
        "backend": "numpy",
        "tensor_count": len(entries),
        "converted_f32_tensors": converted,
        "converted_f32_elements": converted_elements,
        "payload_bytes": out_offset,
    }


def _convert_torch(src: Path, dst: Path) -> Dict[str, Any]:
    """Optional safetensors/PyTorch conversion backend."""
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    tensors = {}
    converted = 0
    converted_elements = 0
    payload_bytes = 0
    with safe_open(str(src), framework="pt", device="cpu") as archive:
        metadata = archive.metadata()
        for name in archive.keys():
            tensor = archive.get_tensor(name)
            if tensor.dtype == torch.float32:
                if not bool(torch.isfinite(tensor).all()):
                    raise ValueError(f"Non-finite F32 source tensor: {name}")
                tensor = tensor.to(dtype=torch.float16)
                if not bool(torch.isfinite(tensor).all()):
                    raise ValueError(f"FP16 overflow in tensor {name!r}")
                converted += 1
                converted_elements += tensor.numel()
            tensors[name] = tensor.contiguous()
            payload_bytes += tensor.numel() * tensor.element_size()
        save_file(tensors, str(dst), metadata=metadata)

    return {
        "backend": "torch",
        "tensor_count": len(tensors),
        "converted_f32_tensors": converted,
        "converted_f32_elements": converted_elements,
        "payload_bytes": payload_bytes,
    }


def _verify_tensor_layout(src: Path, dst: Path) -> None:
    """Verify shapes, dtypes, metadata, F16 values and unchanged raw tensors."""
    old, old_start, entries = _read_safetensors_header(src)
    new, new_start, _ = _read_safetensors_header(dst)
    if set(old) != set(new):
        raise ValueError(f"Tensor names differ after conversion: {src.name}")
    if old.get("__metadata__") != new.get("__metadata__"):
        raise ValueError(f"Metadata changed during conversion: {src.name}")

    with src.open("rb") as inp, dst.open("rb") as out:
        for start, end, name in entries:
            before = old[name]
            after = new[name]
            expected_dtype = "F16" if before["dtype"] == "F32" else before["dtype"]
            if after["dtype"] != expected_dtype or after["shape"] != before["shape"]:
                raise ValueError(f"Tensor layout mismatch: {name}")
            new_lo, new_hi = after["data_offsets"]
            expected_size = (end - start) // (2 if before["dtype"] == "F32" else 1)
            if new_hi - new_lo != expected_size:
                raise ValueError(f"Converted tensor size mismatch: {name}")
            inp.seek(old_start + start)
            out.seek(new_start + new_lo)
            remaining = end - start
            while remaining:
                count = min(remaining, _CHUNK_BYTES)
                raw = _read_exact(inp, count)
                if before["dtype"] == "F32":
                    expected = np.frombuffer(raw, dtype="<f4").astype("<f2").tobytes()
                else:
                    expected = raw
                if _read_exact(out, len(expected)) != expected:
                    raise ValueError(f"Converted tensor content mismatch: {name}")
                remaining -= count


def _convert_weights(src: Path, dst: Path, backend: str) -> Dict[str, Any]:
    header, _, _ = _read_safetensors_header(src)
    if backend == "auto":
        try:
            import torch  # noqa: F401
            from safetensors.torch import save_file  # noqa: F401
        except (ImportError, OSError):
            backend = "numpy"
        else:
            # Streaming avoids retaining an entire large model in memory.
            backend = "torch" if src.stat().st_size <= 128 * 1024 * 1024 else "numpy"
            if any(
                desc["dtype"] not in {"F32", "F16", "BF16", "F64", "I32", "I64", "BOOL"}
                for name, desc in header.items() if name != "__metadata__"
            ):
                backend = "numpy"

    if backend == "torch":
        stats = _convert_torch(src, dst)
    elif backend == "numpy":
        stats = _convert_numpy(src, dst)
    else:
        raise ValueError(f"Unsupported conversion backend: {backend}")
    _verify_tensor_layout(src, dst)
    stats.update({
        "before_bytes": src.stat().st_size,
        "after_bytes": dst.stat().st_size,
        "source_sha256": _sha256_file(src),
        "sha256": _sha256_file(dst),
    })
    return stats


def _load_role_head(path: Path, torch: Any) -> Dict[str, Any]:
    """Allow only the NumPy boolean LUT types used by the repository exporter."""
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except Exception as first_error:
        if not hasattr(torch.serialization, "safe_globals"):
            raise RuntimeError(
                "Safe role-head loading requires a PyTorch version with safe_globals."
            ) from first_error
        from numpy.core.multiarray import _reconstruct

        allowed = [
            _reconstruct,
            np.ndarray,
            np.dtype,
            type(np.dtype(np.bool_)),
        ]
        # Older NumPy checkpoints can name the historical numpy.core module.
        if _reconstruct.__module__ != "numpy.core.multiarray":
            allowed.append((_reconstruct, "numpy.core.multiarray._reconstruct"))
        try:
            with torch.serialization.safe_globals(allowed):
                return torch.load(path, map_location="cpu", weights_only=True)
        except Exception as exc:
            raise RuntimeError(f"Unable to safely reload role head {path}") from exc


def _reload_logits(reader_dir: Path, texts: Sequence[str]) -> Tuple[np.ndarray, np.ndarray]:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    try:
        import torch
        from transformers import AutoModel, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError(
            "Raw-text parity requires locally installed torch and transformers."
        ) from exc

    scripts_dir = str(Path(__file__).resolve().parent)
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    try:
        from colab_stage_m_bidirectional_large_backbone import (
            MultiLayerRolePooledBidirectionalReader,
            extract_single_passage_corpus_gpu,
            predict_openpool_multiview_from_pack,
        )
    except ImportError as exc:
        raise RuntimeError(
            "Raw-text parity requires the local Stage-M reader implementation and its dependencies."
        ) from exc

    hf_dir = reader_dir / "hf_model"
    tokenizer = AutoTokenizer.from_pretrained(
        str(hf_dir), local_files_only=True, trust_remote_code=False,
    )
    # Both reloads use CPU FP32 arithmetic to isolate storage quantization error.
    base = AutoModel.from_pretrained(
        str(hf_dir),
        local_files_only=True,
        trust_remote_code=False,
        use_safetensors=True,
        torch_dtype=torch.float32,
    ).float()
    if hasattr(base.config, "reference_compile"):
        base.config.reference_compile = False

    checkpoint = _load_role_head(reader_dir / "role_head.pt", torch)
    model = MultiLayerRolePooledBidirectionalReader(
        base,
        d_hidden=int(checkpoint["d_hidden"]),
        is_func_lut=checkpoint["is_func_lut"],
        is_punct_lut=checkpoint["is_punct_lut"],
        n_classes=int(checkpoint["n_classes"]),
        d_emb=int(checkpoint["d_emb"]),
        pool_mode=str(checkpoint["pool_mode"]),
    )
    missing, unexpected = model.load_state_dict(
        checkpoint["head_state_dict"], strict=False,
    )
    missing_head = [name for name in missing if not name.startswith("base.")]
    if missing_head or unexpected:
        raise ValueError(
            f"Reader head mismatch: missing={missing_head}, unexpected={unexpected}"
        )

    device = torch.device("cpu")
    model = model.to(device).eval()
    logits, views, _ = extract_single_passage_corpus_gpu(
        model,
        tokenizer,
        list(texts),
        device,
        torch.float32,
        False,
        batch_size=min(4, len(texts)),
        max_len=384,
    )
    with np.load(reader_dir / "openpool_multiview_head.npz", allow_pickle=False) as archive:
        pack = {key: np.asarray(archive[key]) for key in archive.files}
    pred = predict_openpool_multiview_from_pack(
        pack, [v.astype(np.float32) for v in views], logits,
    )
    fused = np.asarray(pred["comp_logits_fused"], dtype=np.float64).copy()
    neural = np.asarray(logits, dtype=np.float64).copy()
    del model, base, tokenizer, checkpoint, views, pack, pred
    gc.collect()
    return fused, neural


def _parity_metrics(before: np.ndarray, after: np.ndarray) -> Dict[str, float]:
    if before.ndim != 2 or before.shape != after.shape or not len(before):
        raise ValueError("Invalid parity output shapes")
    if not np.isfinite(before).all() or not np.isfinite(after).all():
        raise ValueError("Non-finite raw-text parity output")

    norm_a = np.linalg.norm(before, axis=1)
    norm_b = np.linalg.norm(after, axis=1)
    denominator = norm_a * norm_b
    cosine = np.divide(
        np.sum(before * after, axis=1),
        denominator,
        out=np.zeros(len(before), dtype=np.float64),
        where=denominator > 0.0,
    )
    cosine[(norm_a == 0.0) & (norm_b == 0.0)] = 1.0
    return {
        "max_abs_diff": float(np.max(np.abs(before - after))),
        "min_row_cosine": float(np.min(np.clip(cosine, -1.0, 1.0))),
    }


def verify_raw_text_parity(
    src_dir: Path,
    dst_dir: Path,
    texts: Sequence[str] = _PARITY_TEXTS,
) -> Dict[str, Any]:
    if not texts:
        raise ValueError("Parity verification requires at least one passage")
    before, neural_before = _reload_logits(src_dir, texts)
    after, neural_after = _reload_logits(dst_dir, texts)
    return {
        **_parity_metrics(before, after),
        "neural_logits": _parity_metrics(neural_before, neural_after),
        "n_texts": len(texts),
        "comparison": "FP32 CPU inference after independent local reloads",
        "before_bytes": _directory_bytes(src_dir),
        "after_bytes": _directory_bytes(dst_dir),
    }


def _asset_inventory(root: Path) -> Dict[str, Dict[str, Any]]:
    inventory: Dict[str, Dict[str, Any]] = {}
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path == root / _MANIFEST_NAME:
            continue
        name = path.relative_to(root).as_posix()
        inventory[name] = {
            "bytes": path.stat().st_size,
            "sha256": _sha256_file(path),
        }
    return inventory


def _write_manifest_with_exact_size(
    root: Path,
    manifest: Dict[str, Any],
) -> None:
    """Include manifest bytes in the directory total without hashing itself."""
    target = root / _MANIFEST_NAME
    assets_bytes = sum(item["bytes"] for item in manifest["files"].values())
    manifest["asset_bytes"] = assets_bytes
    manifest["manifest_bytes"] = 0
    manifest["total_bytes"] = assets_bytes
    manifest["conversion"]["after_bytes"] = assets_bytes

    for _ in range(16):
        _write_json(target, manifest)
        manifest_bytes = target.stat().st_size
        total = assets_bytes + manifest_bytes
        parity = manifest.get("fp16_parity")
        if (
            manifest["manifest_bytes"] == manifest_bytes
            and manifest["total_bytes"] == total
            and manifest["conversion"]["after_bytes"] == total
            and (parity is None or parity["after_bytes"] == total)
        ):
            if _directory_bytes(root) != total:
                raise RuntimeError("Final reader byte accounting mismatch")
            return
        manifest["manifest_bytes"] = manifest_bytes
        manifest["total_bytes"] = total
        manifest["conversion"]["after_bytes"] = total
        if parity is not None:
            parity["after_bytes"] = total

    raise RuntimeError("Reader manifest byte accounting did not converge")


def convert_single_deployable_reader_fp16(
    src_dir: str | os.PathLike[str],
    dst_dir: str | os.PathLike[str],
    *,
    verify_parity: bool = False,
    backend: str = "auto",
    parity_texts: Optional[Sequence[str]] = None,
    max_abs_diff: Optional[float] = None,
    min_row_cosine: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Convert one reader into a new directory and return its updated manifest.

    The destination must not exist. All output is staged in a temporary sibling
    directory and published only after conversion and verification succeed.
    """
    src = Path(src_dir).expanduser().resolve(strict=True)
    requested_dst = Path(dst_dir).expanduser().absolute()
    dst = requested_dst.resolve(strict=False)

    if not src.is_dir():
        raise NotADirectoryError(src)
    if src == dst or src in dst.parents or dst in src.parents:
        raise ValueError("Source and destination directory trees must be disjoint")
    if requested_dst.is_symlink() or dst.exists():
        raise FileExistsError(f"Destination already exists: {requested_dst}")
    if backend not in {"auto", "numpy", "torch"}:
        raise ValueError(f"Unknown backend: {backend}")
    if max_abs_diff is not None and (not math.isfinite(max_abs_diff) or max_abs_diff < 0):
        raise ValueError("max_abs_diff must be finite and nonnegative")
    if min_row_cosine is not None and (
        not math.isfinite(min_row_cosine) or not -1.0 <= min_row_cosine <= 1.0
    ):
        raise ValueError("min_row_cosine must lie in [-1, 1]")
    if not verify_parity and (max_abs_diff is not None or min_row_cosine is not None):
        raise ValueError("Parity thresholds require verify_parity=True")

    required = (
        src / _MANIFEST_NAME,
        src / "role_head.pt",
        src / "openpool_multiview_head.npz",
        src / "hf_model" / "config.json",
    )
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(path)
    for path in src.rglob("*"):
        if path.is_symlink():
            raise ValueError(f"Symlinks are not supported in reader assets: {path}")

    hf_src = src / "hf_model"
    weights = sorted(hf_src.glob("*.safetensors"))
    if not weights:
        raise FileNotFoundError(f"No safetensors weights under {hf_src}")
    if not any(
        (hf_src / name).is_file()
        for name in ("tokenizer.json", "vocab.json", "vocab.txt", "spiece.model", "tokenizer.model")
    ):
        raise FileNotFoundError(f"No tokenizer assets under {hf_src}")

    source_manifest = _read_json(src / _MANIFEST_NAME)
    config = _read_json(hf_src / "config.json")
    before_bytes = _directory_bytes(src)

    dst.parent.mkdir(parents=True, exist_ok=True)
    temp = Path(tempfile.mkdtemp(prefix=f".{dst.name}.", dir=str(dst.parent)))
    published = False
    try:
        hf_dst = temp / "hf_model"
        hf_dst.mkdir()
        for filename in ("role_head.pt", "openpool_multiview_head.npz"):
            shutil.copy2(src / filename, temp / filename)

        for file in sorted(hf_src.rglob("*")):
            if not file.is_file():
                continue
            rel = file.relative_to(hf_src)
            if file.suffix == ".safetensors":
                if file.parent != hf_src:
                    raise ValueError(f"Unexpected nested safetensors file: {file}")
                continue
            if rel.as_posix() == "config.json":
                continue
            if file.name.endswith(".safetensors.index.json"):
                continue
            if file.name.startswith("pytorch_model") and file.suffix in {".bin", ".json"}:
                continue
            if file.suffix in {".pt", ".pth", ".ckpt", ".onnx", ".h5", ".msgpack"}:
                continue
            target = hf_dst / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(file, target)

        config["torch_dtype"] = "float16"
        if "dtype" in config:
            config["dtype"] = "float16"
        _write_json(hf_dst / "config.json", config)

        shard_stats: Dict[str, Any] = {}
        total_converted = 0
        for weight in weights:
            output = hf_dst / weight.name
            stats = _convert_weights(weight, output, backend)
            shard_stats[weight.name] = stats
            total_converted += stats["converted_f32_tensors"]

        if total_converted == 0:
            raise ValueError("No F32 tensors found. The source may already be converted.")

        indexes = sorted(hf_src.glob("*.safetensors.index.json"))
        if len(weights) > 1 and not indexes:
            raise ValueError("Multiple safetensors shards require an index file")
        for index_path in indexes:
            index = _read_json(index_path)
            weight_map = index.get("weight_map")
            if not isinstance(weight_map, dict) or not weight_map:
                raise ValueError(f"Invalid safetensors index: {index_path}")
            referenced = set(weight_map.values())
            if not referenced.issubset(shard_stats):
                raise ValueError(f"Missing indexed weight shards: {referenced - set(shard_stats)}")
            for name in referenced:
                header, _, _ = _read_safetensors_header(hf_dst / name)
                expected_keys = {key for key, filename in weight_map.items() if filename == name}
                if expected_keys != set(header) - {"__metadata__"}:
                    raise ValueError(f"Tensor index mismatch for shard {name}")
            metadata = index.setdefault("metadata", {})
            metadata["total_size"] = sum(
                shard_stats[name]["payload_bytes"] for name in referenced
            )
            _write_json(hf_dst / index_path.name, index)

        with np.load(temp / "openpool_multiview_head.npz", allow_pickle=False) as archive:
            for key in archive.files:
                value = archive[key]
                if value.dtype.hasobject:
                    raise TypeError(f"Object array in multiview head: {key}")

        for filename in ("role_head.pt", "openpool_multiview_head.npz"):
            if _sha256_file(src / filename) != _sha256_file(temp / filename):
                raise RuntimeError(f"Copied asset digest mismatch: {filename}")

        manifest = dict(source_manifest)
        for key in list(manifest):
            if (
                key.startswith("reload_")
                or key.endswith("_sha256")
                or key.endswith("_bytes")
                or key in {
                    "sha256", "files", "file_sizes", "file_hashes", "digests",
                    "checksums", "conversion", "fp16_parity", "artifacts",
                }
            ):
                manifest.pop(key)

        manifest.update({
            "schema_version": "stage_m_v1",
            "manifest_revision": 2,
            "torch_dtype": "float16",
            "storage_dtype": "float16",
            "role_head_dtype_preserved": True,
            "multiview_head_dtype_preserved": True,
            "files": _asset_inventory(temp),
            "conversion": {
                "source_dtype": "float32",
                "target_dtype": "float16",
                "source_manifest_sha256": _sha256_file(src / _MANIFEST_NAME),
                "before_bytes": before_bytes,
                "converted_f32_tensors": total_converted,
                "shards": shard_stats,
                "non_f32_tensors_preserved": True,
                "tensor_content_verified": True,
            },
        })

        _write_manifest_with_exact_size(temp, manifest)

        if verify_parity:
            texts = _PARITY_TEXTS if parity_texts is None else tuple(parity_texts)
            parity = verify_raw_text_parity(src, temp, texts)
            if max_abs_diff is not None and parity["max_abs_diff"] > max_abs_diff:
                raise ValueError(
                    f"Parity max_abs_diff {parity['max_abs_diff']:.8g} exceeds {max_abs_diff}"
                )
            if min_row_cosine is not None and parity["min_row_cosine"] < min_row_cosine:
                raise ValueError(
                    f"Parity min_row_cosine {parity['min_row_cosine']:.8g} below {min_row_cosine}"
                )
            manifest["fp16_parity"] = parity
            manifest["reload_parity_max_abs_diff"] = parity["max_abs_diff"]
            manifest["reload_parity_min_row_cosine"] = parity["min_row_cosine"]
            _write_manifest_with_exact_size(temp, manifest)

        for name, info in manifest["files"].items():
            path = temp / name
            if path.stat().st_size != info["bytes"] or _sha256_file(path) != info["sha256"]:
                raise RuntimeError(f"Final asset verification failed: {name}")

        if dst.exists() or requested_dst.is_symlink():
            raise FileExistsError(f"Destination appeared during conversion: {dst}")
        temp.rename(dst)
        published = True
        return manifest
    finally:
        if not published:
            shutil.rmtree(temp, ignore_errors=True)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Convert one local Stage-M deployable BERT reader to FP16.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("src_dir", type=Path, help="Existing FP32 reader directory")
    parser.add_argument("dst_dir", type=Path, help="New, separate FP16 reader directory")
    parser.add_argument(
        "--backend",
        choices=("auto", "numpy", "torch"),
        default="auto",
        help="Weight conversion backend",
    )
    parser.add_argument(
        "--verify-parity",
        action="store_true",
        help="Reload both readers locally and compare raw-text fused logits",
    )
    parser.add_argument(
        "--parity-text-file",
        type=Path,
        help="Optional UTF-8 file containing one verification passage per line",
    )
    parser.add_argument(
        "--max-abs-diff",
        type=float,
        help="Fail conversion if the fused-logit maximum absolute difference exceeds this value",
    )
    parser.add_argument(
        "--min-row-cosine",
        type=float,
        help="Fail conversion if any fused-logit row cosine falls below this value",
    )
    args = parser.parse_args(argv)

    if not args.verify_parity and (
        args.parity_text_file is not None
        or args.max_abs_diff is not None
        or args.min_row_cosine is not None
    ):
        parser.error("Parity text and threshold options require --verify-parity")

    texts = None
    if args.parity_text_file is not None:
        texts = [
            line.strip()
            for line in args.parity_text_file.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if not texts:
            parser.error("The parity text file contains no nonempty passages")

    try:
        manifest = convert_single_deployable_reader_fp16(
            args.src_dir,
            args.dst_dir,
            verify_parity=args.verify_parity,
            backend=args.backend,
            parity_texts=texts,
            max_abs_diff=args.max_abs_diff,
            min_row_cosine=args.min_row_cosine,
        )
    except (OSError, ValueError, RuntimeError, TypeError, ImportError) as exc:
        parser.exit(1, f"Conversion failed: {exc}\n")

    before = manifest["conversion"]["before_bytes"]
    after = manifest["total_bytes"]
    report = {
        "source": str(args.src_dir.resolve()),
        "destination": str(args.dst_dir.resolve()),
        "before_bytes": before,
        "after_bytes": after,
        "saved_bytes": before - after,
        "before_gb": round(before / 1e9, 6),
        "after_gb": round(after / 1e9, 6),
        "reduction_pct": round(100.0 * (before - after) / max(before, 1), 3),
        "converted_f32_tensors": manifest["conversion"]["converted_f32_tensors"],
        "reader_manifest": str(args.dst_dir.resolve() / _MANIFEST_NAME),
    }
    if "fp16_parity" in manifest:
        report["max_abs_diff"] = manifest["fp16_parity"]["max_abs_diff"]
        report["min_row_cosine"] = manifest["fp16_parity"]["min_row_cosine"]
        report["parity"] = manifest["fp16_parity"]
    print(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
