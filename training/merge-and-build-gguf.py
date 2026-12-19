"""Low-RAM streaming PEFT LoRA merger for safetensors shards (pure NumPy).

Merges a LoRA adapter (adapter_config.json + adapter_model.safetensors) into
base model safetensors shards tensor-by-tensor without loading the full model
into RAM:
    W' = W + (lora_alpha / r) * (B @ A)   (computed in float32)

Supports F16, BF16, and F32 tensors while preserving exact base dtypes and
shard layouts. Writes a JSON merge verification report (per-tensor deltas).
"""

import argparse
import json
import os
import shutil
import struct
import sys
from pathlib import Path

import numpy as np

DTYPE_INFO = {
    "F32": (np.float32, 4),
    "F16": (np.float16, 2),
    "BF16": (np.uint16, 2),
    "I32": (np.int32, 4),
    "I64": (np.int64, 8),
    "U8": (np.uint8, 1),
    "BOOL": (np.bool_, 1),
}


def bf16_to_f32(raw_u16: np.ndarray) -> np.ndarray:
    return (raw_u16.astype(np.uint32) << 16).view(np.float32)


def f32_to_bf16(arr: np.ndarray) -> np.ndarray:
    bits = arr.astype(np.float32, copy=False).view(np.uint32)
    # Round-to-nearest-even to match PyTorch bfloat16 conversion.
    lsb = (bits >> 16) & 1
    rounding_bias = np.uint32(0x7FFF) + lsb
    return ((bits + rounding_bias) >> 16).astype(np.uint16)


def read_safetensors_header(fp):
    fp.seek(0)
    header_len = struct.unpack("<Q", fp.read(8))[0]
    header = json.loads(fp.read(header_len).decode("utf-8"))
    data_start = 8 + header_len
    return header, data_start


def read_tensor_bytes(fp, data_start: int, info: dict) -> bytes:
    start, end = info["data_offsets"]
    fp.seek(data_start + start)
    return fp.read(end - start)


def raw_to_f32(raw: bytes, dtype: str, shape: list) -> np.ndarray:
    if dtype == "BF16":
        return bf16_to_f32(np.frombuffer(raw, dtype=np.uint16)).reshape(shape)
    if dtype == "F16":
        return np.frombuffer(raw, dtype=np.float16).astype(np.float32).reshape(shape)
    if dtype == "F32":
        return np.frombuffer(raw, dtype=np.float32).copy().reshape(shape)
    raise ValueError(f"Unsupported float dtype for LoRA merge: {dtype}")


def f32_to_raw(arr: np.ndarray, dtype: str) -> bytes:
    if dtype == "BF16":
        return f32_to_bf16(arr).tobytes()
    if dtype == "F16":
        return arr.astype(np.float16).tobytes()
    if dtype == "F32":
        return arr.astype(np.float32).tobytes()
    raise ValueError(f"Unsupported float dtype for LoRA merge: {dtype}")


def load_adapter(adapter_dir: Path):
    cfg = json.loads((adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
    if cfg.get("peft_type") != "LORA":
        raise ValueError(f"Expected peft_type='LORA', got {cfg.get('peft_type')}")
    r = cfg["r"]
    alpha = cfg["lora_alpha"]
    if cfg.get("use_rslora"):
        scaling = alpha / (r ** 0.5)
    else:
        scaling = alpha / r

    adapter_path = adapter_dir / "adapter_model.safetensors"
    pairs = {}
    with open(adapter_path, "rb") as fp:
        header, data_start = read_safetensors_header(fp)
        for key, info in header.items():
            if key == "__metadata__":
                continue
            if ".lora_A." in key:
                base_key = key.split(".lora_A.")[0] + ".weight"
                kind = "A"
            elif ".lora_B." in key:
                base_key = key.split(".lora_B.")[0] + ".weight"
                kind = "B"
            else:
                raise ValueError(f"Unexpected adapter tensor key: {key}")
            # Strip PEFT prefix "base_model.model." -> HuggingFace weight name
            if base_key.startswith("base_model.model."):
                base_key = base_key[len("base_model.model."):]
            raw = read_tensor_bytes(fp, data_start, info)
            arr = raw_to_f32(raw, info["dtype"], info["shape"])
            pairs.setdefault(base_key, {})[kind] = arr

    for base_key, ab in pairs.items():
        if "A" not in ab or "B" not in ab:
            raise ValueError(f"Incomplete LoRA A/B pair for {base_key}")
    return cfg, scaling, pairs


def merge_shard(src_path: Path, dst_path: Path, pairs: dict, scaling: float, merged_stats: dict):
    with open(src_path, "rb") as src:
        header, src_data_start = read_safetensors_header(src)
        metadata = header.get("__metadata__")
        keys = [k for k in header.keys() if k != "__metadata__"]

        # Build output header with identical offsets (dtypes & shapes preserved).
        out_header = {}
        if metadata is not None:
            out_header["__metadata__"] = metadata
        offset = 0
        for k in keys:
            info = header[k]
            size = info["data_offsets"][1] - info["data_offsets"][0]
            out_header[k] = {
                "dtype": info["dtype"],
                "shape": info["shape"],
                "data_offsets": [offset, offset + size],
            }
            offset += size

        header_bytes = json.dumps(out_header, separators=(",", ":")).encode("utf-8")
        dst_path.parent.mkdir(parents=True, exist_ok=True)

        with open(dst_path, "wb") as dst:
            dst.write(struct.pack("<Q", len(header_bytes)))
            dst.write(header_bytes)

            for k in keys:
                info = header[k]
                raw = read_tensor_bytes(src, src_data_start, info)
                if k in pairs:
                    ab = pairs[k]
                    w = raw_to_f32(raw, info["dtype"], info["shape"])
                    delta = (ab["B"] @ ab["A"]) * float(scaling)
                    if delta.shape != w.shape:
                        raise ValueError(f"Shape mismatch for {k}: base {w.shape} vs delta {delta.shape}")
                    w_merged = w + delta
                    raw_out = f32_to_raw(w_merged, info["dtype"])
                    if len(raw_out) != len(raw):
                        raise ValueError(f"Byte length mismatch for {k}: {len(raw_out)} != {len(raw)}")
                    dst.write(raw_out)
                    merged_stats[k] = {
                        "dtype": info["dtype"],
                        "shape": list(w.shape),
                        "max_abs_delta": float(np.max(np.abs(delta))),
                        "mean_abs_delta": float(np.mean(np.abs(delta))),
                        "base_fro": float(np.linalg.norm(w)),
                        "delta_fro": float(np.linalg.norm(delta)),
                    }
                else:
                    dst.write(raw)


def main():
    parser = argparse.ArgumentParser(description="Streaming low-RAM LoRA merger for safetensors")
    parser.add_argument("--base-dir", required=True, help="Directory with base HF config & safetensors shards")
    parser.add_argument("--adapter-dir", required=True, help="Directory with adapter_config.json & adapter_model.safetensors")
    parser.add_argument("--out-dir", required=True, help="Output directory for merged HF model")
    parser.add_argument("--delete-base-shards", action="store_true", help="Delete each base shard after merging to save disk")
    args = parser.parse_args()

    base_dir = Path(args.base_dir)
    adapter_dir = Path(args.adapter_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg, scaling, pairs = load_adapter(adapter_dir)
    print(f"Loaded adapter: r={cfg['r']}, alpha={cfg['lora_alpha']}, scaling={scaling}, targets={len(pairs)}")

    # Copy all non-safetensors metadata/tokenizer files verbatim.
    for item in base_dir.iterdir():
        if item.is_file() and not item.name.endswith(".safetensors"):
            shutil.copy2(item, out_dir / item.name)

    shards = sorted(p for p in base_dir.iterdir() if p.is_file() and p.name.endswith(".safetensors"))
    if not shards:
        raise FileNotFoundError(f"No .safetensors shards found in {base_dir}")

    merged_stats = {}
    for shard in shards:
        print(f"Merging shard {shard.name} ...")
        sys.stdout.flush()
        merge_shard(shard, out_dir / shard.name, pairs, scaling, merged_stats)
        if args.delete_base_shards:
            shard.unlink()
            print(f"  Removed source shard {shard.name} to free disk space.")

    missing = sorted(set(pairs.keys()) - set(merged_stats.keys()))
    if missing:
        raise RuntimeError(f"Adapter targets not found in base shards ({len(missing)}): {missing[:5]}")

    max_overall = max(s["max_abs_delta"] for s in merged_stats.values())
    mean_overall = float(np.mean([s["max_abs_delta"] for s in merged_stats.values()]))
    if max_overall <= 0:
        raise RuntimeError("Merge produced zero weight delta across all tensors!")

    report = {
        "base_model": cfg.get("base_model_name_or_path"),
        "peft_type": cfg.get("peft_type"),
        "r": cfg.get("r"),
        "lora_alpha": cfg.get("lora_alpha"),
        "scaling": scaling,
        "target_modules": cfg.get("target_modules"),
        "merged_tensor_count": len(merged_stats),
        "overall_max_abs_delta": max_overall,
        "mean_tensor_max_abs_delta": mean_overall,
        "layer0_q_proj": merged_stats.get("model.layers.0.self_attn.q_proj.weight"),
        "layer0_v_proj": merged_stats.get("model.layers.0.self_attn.v_proj.weight"),
        "layer35_q_proj": merged_stats.get("model.layers.35.self_attn.q_proj.weight"),
        "layer35_v_proj": merged_stats.get("model.layers.35.self_attn.v_proj.weight"),
    }
    report_path = out_dir / "merge_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"DONE: merged {len(merged_stats)} tensors | max_abs_delta={max_overall:.6f}")
    print(f"Report written to {report_path}")


if __name__ == "__main__":
    main()
