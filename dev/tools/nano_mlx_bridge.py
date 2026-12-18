"""Prepare a Splash Nano checkpoint from an oMLX MXFP4/BF16 vision model.

Usage: python nano_mlx_bridge.py MLX_DIRECTORY NEW_SPLASH_DIRECTORY

Requires numpy and same-volume APFS clones. The input is opened read-only.
Supports oMLX mistral_large5 --trunk-bits 16 with Pixtral and MTP, not the
text-only nemochonk or further-quantized MLX layouts. This is a Splash input,
not an archival reconstruction. In particular the unused FP8 reference
qscales are absent. Splash loads BF16 projections directly.
"""

import argparse
import ctypes
import json
import math
import os
import re
import shutil
import struct
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np


def check(ok, label):
    if not ok:
        raise ValueError(f"Unsupported or inconsistent checkpoint at {label}")


def clone(src, dst):
    """Do not fall back to a physical copy if APFS cannot clone these files."""
    libc = ctypes.CDLL(None, use_errno=True)
    if not hasattr(libc, "clonefile"):
        raise OSError(
            "This tool requires macOS and an APFS destination on the source volume"
        )
    libc.clonefile.argtypes = (ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int)
    if libc.clonefile(os.fsencode(src), os.fsencode(dst), 0) != 0:
        errno = ctypes.get_errno()
        raise OSError(errno, os.strerror(errno), src)
    check(not os.path.samefile(src, dst), dst)


@dataclass
class Entry:
    name: str
    dtype: str
    shape: list
    offset: int
    size: int
    rewrite: bytes | None = None


TOP = {
    "language_model.model.embed_tokens.weight": "tok_embeddings.weight",
    "language_model.model.norm.weight": "norm.weight",
    "language_model.model.wide_residual_readout.read_logit": "wide_residual_readout.read_logit",
    "language_model.lm_head.weight": "output.weight",
    "language_model.mtp.norm.weight": "mtp_norm.weight",
    "language_model.mtp.norm_e.weight": "mtp_norm_e.weight",
    "language_model.mtp.norm_h.weight": "mtp_norm_h.weight",
    "language_model.mtp.eagle_linear.weight": "mtp_linear.weight",
    "multi_modal_projector.norm.weight": "pre_mm_projector_norm.weight",
    "multi_modal_projector.linear_1.weight": "vision_language_adapter.w_in.weight",
    "multi_modal_projector.linear_2.weight": "vision_language_adapter.w_out.weight",
    "multi_modal_projector.patch_merger.merging_layer.weight": "patch_merger.merging_layer.weight",
}

LAYER = {
    "input_layernorm.weight": "attention_norm.weight",
    "post_attention_layernorm.weight": "ffn_norm.weight",
    "mlp.shortcut_norm.weight": "shortcut_moe_pre_norm.weight",
    "mlp.shortcut_wide_residual.read_logit": "shortcut_moe_reader.read_logit",
    "self_attn.A_log": "attention.decay.A_log",
    "self_attn.dt_bias": "attention.decay.dt_bias",
    "self_attn.o_proj.weight": "attention.wo.weight",
}

# The fused matrices in this oMLX layout already have the original row
# order. Recreate the individual tensors as ranges in the same file.
FUSED = {
    "wqkv_gate": [("wq", 3072), ("wk", 9216), ("wv", 4608), ("wo_gate", 1536)],
    "qkv_proj": [("wq", 4096), ("wk", 256), ("wv", 256)],
    "w_decay_beta": [("w_decay", 24), ("w_beta", 72)],
    "conv1d": [("q_conv1d", 3072), ("k_conv1d", 9216), ("v_conv1d", 4608)],
}


def records(f, key, dtype, shape, offset, size, pattern):
    """Map one oMLX tensor, retaining the byte positions of large weights."""

    def read_raw():
        check(size <= 8 << 20, key)
        f.seek(offset)
        data = f.read(size)
        check(len(data) == size, key)
        return data

    if key in TOP:
        name = TOP[key]
    elif key.startswith("vision_tower."):
        name = key.replace("vision_tower.", "vision_encoder.")
        for src, target in (
            ("q_proj", "wq"),
            ("k_proj", "wk"),
            ("v_proj", "wv"),
            ("o_proj", "wo"),
            ("gate_proj", "w1"),
            ("down_proj", "w2"),
            ("up_proj", "w3"),
        ):
            name = name.replace(f".{src}.", f".{target}.")
        check(dtype == "BF16", key)
        if name.endswith(
            ("attention.wq.weight", "attention.wk.weight", "patch_conv.weight")
        ):
            raw = np.frombuffer(read_raw(), dtype="<u2").reshape(shape)
            if name.endswith("patch_conv.weight"):
                check(shape == [2048, 14, 14, 3], key)
                raw = raw.transpose(0, 3, 1, 2)
            else:
                # Rotate-half back to interleaved 2-D Pixtral RoPE.
                check(shape == [2048, 2048], key)
                raw = raw.reshape(16, 2, 64, 2048).transpose(0, 2, 1, 3).reshape(shape)
            yield Entry(name, dtype, list(raw.shape), offset, size, raw.tobytes())
            return
    else:
        match = re.fullmatch(r"language_model\.(model|mtp)\.layers\.(\d+)\.(.*)", key)
        check(match, key)
        scope, index, suffix = match.groups()
        if scope == "mtp":
            prefix = f"mtp_layers.{index}."
        else:
            mixers = [i for i, c in enumerate(pattern) if c in "M*"]
            check(int(index) < len(mixers), key)
            layer = mixers[int(index)]
            ffn = suffix.startswith(("ffn_", "post_attention_layernorm.", "mlp."))
            # Dense FFNs have separate layer numbers. Shortcut MoEs share
            # their preceding mixer's number in Mistral checkpoints.
            if ffn and pattern[layer + 1 : layer + 2] == "-":
                layer += 1
            prefix = f"layers.{layer}."

        if suffix.startswith("mlp.switch_mlp."):
            _, _, projection, kind = suffix.split(".")
            check(
                projection in ("w1", "w2") and len(shape) == 3 and shape[0] == 512, key
            )
            if kind == "weight":
                check(dtype == "U32", key)
                dims = [shape[1], 4 * shape[2]]
            else:
                check(kind == "scales" and dtype == "U8", key)
                kind, dims = "weight_scale", shape[1:]
            rows, columns = (4096, 768) if projection == "w1" else (768, 4096)
            check(dims == [rows, columns // (2 if kind == "weight" else 32)], key)
            stride = math.prod(dims)
            for i in range(512):
                name = f"{prefix}experts.{i}.{projection}.{kind}"
                yield Entry(name, "U8", dims, offset + i * stride, stride)
            return

        fused = re.fullmatch(r"self_attn\.(\w+)\.weight", suffix)
        if fused and fused[1] in FUSED:
            columns = 4 if fused[1] == "conv1d" else 3072
            total = sum(n for _, n in FUSED[fused[1]])
            dims = [total, columns, 1] if fused[1] == "conv1d" else [total, columns]
            check(dtype == "BF16" and shape == dims, key)
            for projection, rows in FUSED[fused[1]]:
                count = 2 * rows * columns
                name = f"{prefix}attention.{projection}.weight"
                yield Entry(name, "BF16", [rows, columns], offset, count)
                offset += count
            return

        if suffix in LAYER:
            name = prefix + LAYER[suffix]
        elif "_wide_residual." in suffix:
            branch, field = suffix.split("_wide_residual.")
            path = {
                "retention_logit": "writer.discount",
                "write_logit": "writer",
                "read_logit": "reader",
            }[field]
            name = f"{prefix}{branch}_connection.{path}.{field}"
        elif suffix.startswith("self_attn."):
            name = prefix + "attention." + suffix.removeprefix("self_attn.")
        else:
            check(suffix.startswith("mlp."), key)
            name = prefix + (
                "ffn.ffn." if suffix.startswith(("mlp.w1.", "mlp.w2.")) else ""
            )
            name += suffix.removeprefix("mlp.")

    if dtype == "F32" and not name.endswith("router_biases"):
        check(name.endswith(("_logit", "decay.A_log", "decay.dt_bias")), key)
        # oMLX promotes the scalar gates and decay vectors to float32.
        # Only narrow them if this reverses the promotion exactly.
        data = np.frombuffer(read_raw(), dtype="<u4")
        check(not np.any(data & 0xFFFF), key)
        half = (data >> 16).astype("<u2").tobytes()
        yield Entry(name, "BF16", shape, offset, len(half), half)
        # Keep safetensors contiguous without shifting the rest of a shard.
        yield Entry(
            "_bridge_padding." + name,
            "U8",
            [len(half)],
            offset + len(half),
            len(half),
            bytes(len(half)),
        )
        return
    check(dtype == ("F32" if name.endswith("router_biases") else "BF16"), key)
    yield Entry(name, dtype, shape, offset, size)


def plan(src, pattern):
    with src.open("rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        check(0 < n < 100_000_000, src)
        header = json.loads(f.read(n))
        header.pop("__metadata__", None)
        result = []
        pos = 8 + n
        for key, meta in sorted(
            header.items(), key=lambda kv: kv[1]["data_offsets"][0]
        ):
            a, b = meta["data_offsets"]
            dtype = meta["dtype"]
            shape = meta["shape"]
            width = {"BF16": 2, "U32": 4, "F32": 4, "U8": 1}[dtype]
            check(pos == 8 + n + a and b - a == math.prod(shape) * width, key)
            for entry in records(f, key, dtype, shape, pos, b - a, pattern):
                check(entry.offset == pos and entry.size > 0, key)
                pos += entry.size
                result.append(entry)
            check(pos == 8 + n + b, key)
        check(pos == src.stat().st_size, src)
    return result


def encode(entries):
    h = {}
    pos = 0
    for e in entries:
        check(e.name not in h, e.name)
        h[e.name] = dict(dtype=e.dtype, shape=e.shape, data_offsets=[pos, pos + e.size])
        pos += e.size
    return json.dumps(h, separators=(",", ":")).encode("ascii")


def write_header(f, raw, n):
    check(len(raw) <= n < 100_000_000, f.name)
    f.write(struct.pack("<Q", n))
    f.write(raw.ljust(n, b" "))


def convert(src, dst):
    params = json.loads((src / "params.json").read_text())
    pattern = params["hybrid_layer_pattern"]
    check(
        params["dim"] == 3072 and params["mtp"]["depth"] == 3 and len(pattern) == 72,
        src,
    )
    check(params["vision_encoder"]["hidden_size"] == 2048, src)
    check(params["moe"]["experts_fake_quant"] == "mxfp4", src)
    names = set()
    overflow = []
    files = sorted(src.glob("model-*.safetensors"))
    check(files, src)
    header_bytes = 0
    for path in files:
        check(path.is_file() and not path.is_symlink(), path)
        entries = plan(path, pattern)
        for e in entries:
            check(e.name not in names, e.name)
            names.add(e.name)
        header = encode(entries)
        # If the expanded expert metadata exceeds the old header, put the
        # minimum whole leading records into an auxiliary shard.
        cut = next(
            (i for i, e in enumerate(entries) if e.offset >= 8 + len(header)),
            len(entries),
        )
        if cut:
            overflow.extend((path, e) for e in entries[:cut])
            entries = entries[cut:]
            header = encode(entries)
        if not entries:
            continue
        size = entries[0].offset - 8
        header_bytes += size
        check(size < 100_000_000 and header_bytes < (256 << 20), path)
        out = dst / path.name.replace("model-", "consolidated-")
        clone(path, out)
        with out.open("r+b") as f:
            write_header(f, header, size)
            for e in entries:
                if e.rewrite is not None:
                    check(len(e.rewrite) == e.size, e.name)
                    f.seek(e.offset)
                    f.write(e.rewrite)
    if overflow:
        header = encode(e for _, e in overflow)
        size = (len(header) + 7) // 8 * 8
        check(header_bytes + size < (256 << 20), "metadata size")
        with (dst / "consolidated-aux.safetensors").open("xb") as f:
            write_header(f, header, size)
            for path, e in overflow:
                if e.rewrite is not None:
                    f.write(e.rewrite)
                else:
                    with path.open("rb") as g:
                        g.seek(e.offset)
                        count = e.size
                        while count:
                            data = g.read(min(count, 4 << 20))
                            check(data, path)
                            f.write(data)
                            count -= len(data)
    # 60,861 release tensors less 112 unused dense FP8 qscales.
    count = sum(not key.startswith("_bridge_padding.") for key in names)
    check(count == 60749, f"{count} tensors")
    for name in ("params.json", "tekken.json", "LICENSE.md"):
        if name != "LICENSE.md" or (src / name).is_file():
            shutil.copyfile(src / name, dst / name)
    print(f"Prepared {count} Splash tensors, {len(names) - count} alignment records.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists() or args.output.is_symlink():
        parser.error("Output must be a new directory")
    with tempfile.TemporaryDirectory(dir=args.output.parent, prefix=".nano-") as tmp:
        convert(args.source, Path(tmp))
        os.rename(tmp, args.output)


if __name__ == "__main__":
    main()
