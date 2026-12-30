"""Cartridge shipping-container exporters (Seam 2)."""
from __future__ import annotations

import json
import shutil
import struct
from pathlib import Path
from typing import Any, BinaryIO, Protocol

import torch
from safetensors.torch import save_file

from wsp_workbench.weights.arch import classify_tensor
from wsp_workbench.weights.core import CompiledDelta, SafeTensorReader, sha256_file, torch_dtype

_GGUF_MAGIC = b"GGUF"
_GGUF_VERSION = 3
_GGUF_DEFAULT_ALIGNMENT = 32

_GGUF_VAL_UINT8 = 0
_GGUF_VAL_INT8 = 1
_GGUF_VAL_UINT16 = 2
_GGUF_VAL_INT16 = 3
_GGUF_VAL_UINT32 = 4
_GGUF_VAL_INT32 = 5
_GGUF_VAL_FLOAT32 = 6
_GGUF_VAL_BOOL = 7
_GGUF_VAL_STRING = 8
_GGUF_VAL_ARRAY = 9
_GGUF_VAL_UINT64 = 10
_GGUF_VAL_INT64 = 11
_GGUF_VAL_FLOAT64 = 12

_GGML_TYPE_MAP: dict[str, int] = {
    "fp32": 0,  # GGML_TYPE_F32
    "fp16": 1,  # GGML_TYPE_F16
    "bf16": 30,  # GGML_TYPE_BF16
}

_GGUF_FILE_TYPE_MAP: dict[str, int] = {
    "fp32": 0,  # ALL_F32
    "fp16": 1,  # MOSTLY_F16
    "bf16": 32,  # MOSTLY_BF16
}

_GGUF_MODULE_MAP: dict[str, str] = {
    "q_proj": "attn_q",
    "k_proj": "attn_k",
    "v_proj": "attn_v",
    "o_proj": "attn_output",
    "qkv_proj": "attn_qkv",
    "gate_proj": "ffn_gate",
    "up_proj": "ffn_up",
    "gate_up_proj": "ffn_up",
    "down_proj": "ffn_down",
}

_KNOWN_GGUF_ARCHS: frozenset[str] = frozenset({"qwen2", "qwen3", "llama", "gemma2", "phi3"})
_CONFIG_MODEL_TYPE_TO_GGUF_ARCH: dict[str, str] = {
    "qwen2": "qwen2",
    "qwen3": "qwen3",
    "llama": "llama",
    "gemma2": "gemma2",
    "phi3": "phi3",
}


def _gguf_str(value: str) -> bytes:
    raw = value.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _gguf_align(offset: int, alignment: int = _GGUF_DEFAULT_ALIGNMENT) -> int:
    return (offset + alignment - 1) // alignment * alignment


def _tensor_to_gguf_bytes(tensor: torch.Tensor, dt_name: str) -> bytes:
    if dt_name == "fp32":
        return tensor.to(torch.float32).contiguous().cpu().numpy().astype("<f4", copy=False).tobytes()
    if dt_name == "fp16":
        return tensor.to(torch.float16).contiguous().cpu().numpy().astype("<f2", copy=False).tobytes()
    if dt_name == "bf16":
        return (
            tensor.to(torch.bfloat16)
            .contiguous()
            .view(torch.uint16)
            .cpu()
            .numpy()
            .astype("<u2", copy=False)
            .tobytes()
        )
    raise ValueError(f"Unsupported GGUF LoRA dtype {dt_name!r}; expected one of {sorted(_GGML_TYPE_MAP)}.")


def _llama_rope_permute_b(B_f: torch.Tensor, n_heads: int) -> torch.Tensor:
    out_f, r = B_f.shape
    if n_heads <= 0 or out_f % (n_heads * 2) != 0:
        raise ValueError(f"Cannot apply Llama RoPE permute to shape {tuple(B_f.shape)} with n_heads={n_heads}.")
    return (
        B_f.reshape(n_heads, 2, out_f // n_heads // 2, r)
        .swapaxes(1, 2)
        .reshape(out_f, r)
        .contiguous()
    )


def _read_exact(fh: BinaryIO, n: int) -> bytes:
    data = fh.read(n)
    if len(data) != n:
        raise ValueError(f"Truncated GGUF stream: expected {n} bytes, got {len(data)}.")
    return data


def _read_gguf_str(fh: BinaryIO) -> str:
    (length,) = struct.unpack("<Q", _read_exact(fh, 8))
    return _read_exact(fh, length).decode("utf-8")


_SCALAR_UNPACK: dict[int, tuple[str, int]] = {
    _GGUF_VAL_UINT8: ("<B", 1),
    _GGUF_VAL_INT8: ("<b", 1),
    _GGUF_VAL_UINT16: ("<H", 2),
    _GGUF_VAL_INT16: ("<h", 2),
    _GGUF_VAL_UINT32: ("<I", 4),
    _GGUF_VAL_INT32: ("<i", 4),
    _GGUF_VAL_FLOAT32: ("<f", 4),
    _GGUF_VAL_BOOL: ("<?", 1),
    _GGUF_VAL_UINT64: ("<Q", 8),
    _GGUF_VAL_INT64: ("<q", 8),
    _GGUF_VAL_FLOAT64: ("<d", 8),
}


def _read_gguf_value(fh: BinaryIO, vtype: int) -> Any:
    if vtype == _GGUF_VAL_STRING:
        return _read_gguf_str(fh)
    if vtype == _GGUF_VAL_ARRAY:
        (elem_type, count) = struct.unpack("<IQ", _read_exact(fh, 12))
        return [_read_gguf_value(fh, elem_type) for _ in range(count)]
    spec = _SCALAR_UNPACK.get(vtype)
    if spec is None:
        raise ValueError(f"Unsupported GGUF metadata value type: {vtype}")
    fmt, size = spec
    return struct.unpack(fmt, _read_exact(fh, size))[0]


def read_gguf_metadata(path: Path | str) -> dict[str, Any]:
    """Read header, metadata KVs, tensor descriptors, and data offset from a GGUF v3 file."""
    p = Path(path)
    with p.open("rb") as fh:
        magic = _read_exact(fh, 4)
        if magic != _GGUF_MAGIC:
            raise ValueError(f"Invalid GGUF magic {magic!r} in {p}.")
        version, n_tensors, n_kv = struct.unpack("<IQQ", _read_exact(fh, 20))
        if version != _GGUF_VERSION:
            raise ValueError(f"Unsupported GGUF version {version} in {p}; expected {_GGUF_VERSION}.")
        kv: dict[str, Any] = {}
        for _ in range(n_kv):
            key = _read_gguf_str(fh)
            (vtype,) = struct.unpack("<I", _read_exact(fh, 4))
            kv[key] = _read_gguf_value(fh, vtype)
        tensors: list[dict[str, Any]] = []
        for _ in range(n_tensors):
            name = _read_gguf_str(fh)
            (n_dims,) = struct.unpack("<I", _read_exact(fh, 4))
            dims = list(struct.unpack(f"<{n_dims}Q", _read_exact(fh, 8 * n_dims)))
            ggml_type, offset = struct.unpack("<IQ", _read_exact(fh, 12))
            tensors.append({"name": name, "dims": dims, "ggml_type": ggml_type, "offset": offset})
        alignment = int(kv.get("general.alignment", _GGUF_DEFAULT_ALIGNMENT))
        data_offset = _gguf_align(fh.tell(), alignment)
    return {
        "magic": magic.decode("ascii"),
        "version": version,
        "n_tensors": n_tensors,
        "n_kv": n_kv,
        "kv": kv,
        "tensors": tensors,
        "alignment": alignment,
        "data_offset": data_offset,
    }


class CartridgeExporter(Protocol):
    format_name: str

    def export(self, delta: CompiledDelta, out_dir: Path | str, **kwargs: Any) -> Path:
        ...


def _lora_key_prefix(weight_key: str) -> str:
    base = weight_key[:-7] if weight_key.endswith(".weight") else weight_key
    return f"base_model.model.{base}"


class PeftLoRAExporter:
    """Exports a CompiledDelta as a standard PEFT / vLLM / Unsloth LoRA adapter directory."""

    format_name = "peft"

    def export(
        self,
        delta: CompiledDelta,
        out_dir: Path | str,
        *,
        lora_dtype: str | None = None,
        pad_to_rank: int | None = None,
        **_: Any,
    ) -> Path:
        target = Path(out_dir)
        target.mkdir(parents=True, exist_ok=True)
        dt_name = lora_dtype or delta.lora_dtype
        dt = torch_dtype(dt_name)

        # Compute uniform rank per packed group so fused loaders (qkv_proj, gate_up_proj) align cleanly.
        r_pad = max(delta.effective_rank, pad_to_rank or 0)
        tensors: dict[str, torch.Tensor] = {}
        target_modules: set[str] = set()
        zero_emitted = 0

        for key, (B_f, A_f) in sorted(delta.factors.items()):
            info = classify_tensor(key, delta.arch)
            if info.module_name:
                target_modules.add(info.module_name)
            out_f, cur_r = B_f.shape
            _, in_f = A_f.shape
            if cur_r < r_pad:
                B_pad = torch.zeros((out_f, r_pad), dtype=dt)
                A_pad = torch.zeros((r_pad, in_f), dtype=dt)
                B_pad[:, :cur_r] = B_f.to(dt)
                A_pad[:cur_r, :] = A_f.to(dt)
            else:
                B_pad = B_f[:, :r_pad].to(dt).contiguous()
                A_pad = A_f[:r_pad, :].to(dt).contiguous()
            pref = _lora_key_prefix(key)
            tensors[f"{pref}.lora_A.weight"] = A_pad.contiguous()
            tensors[f"{pref}.lora_B.weight"] = B_pad.contiguous()

        # Emit zero-padded sibling members for any partially populated packed group.
        if delta.arch.packed_groups:
            present_by_layer: dict[int | None, set[str]] = {}
            for key in delta.factors:
                info = classify_tensor(key, delta.arch)
                if info.module_name:
                    present_by_layer.setdefault(info.layer_idx, set()).add(info.module_name)
            for key, (B_f, A_f) in sorted(delta.factors.items()):
                info = classify_tensor(key, delta.arch)
                if not info.module_name:
                    continue
                for group_members in delta.arch.packed_groups.values():
                    if info.module_name in group_members:
                        present = present_by_layer.get(info.layer_idx, set())
                        if present & set(group_members):
                            for sib in group_members:
                                if sib not in present:
                                    sib_key = key.replace(f".{info.module_name}.", f".{sib}.")
                                    sib_pref = _lora_key_prefix(sib_key)
                                    if f"{sib_pref}.lora_A.weight" not in tensors:
                                        tensors[f"{sib_pref}.lora_A.weight"] = torch.zeros(
                                            (r_pad, A_f.shape[1]), dtype=dt
                                        )
                                        tensors[f"{sib_pref}.lora_B.weight"] = torch.zeros(
                                            (B_f.shape[0], r_pad), dtype=dt
                                        )
                                        target_modules.add(sib)
                                        zero_emitted += 1

        save_file(tensors, str(target / "adapter_model.safetensors"))
        adapter_cfg = {
            "peft_type": "LORA",
            "task_type": "CAUSAL_LM",
            "r": r_pad,
            "lora_alpha": r_pad,
            "lora_dropout": 0.0,
            "bias": "none",
            "fan_in_fan_out": False,
            "inference_mode": True,
            "target_modules": sorted(target_modules),
            "modules_to_save": None,
            "use_rslora": False,
            "use_dora": False,
        }
        (target / "adapter_config.json").write_text(json.dumps(adapter_cfg, indent=2) + "\n", encoding="utf-8")
        meta = dict(delta.metadata)
        meta.update(
            {
                "r": r_pad,
                "lora_alpha": r_pad,
                "lora_dtype": dt_name,
                "target_modules": sorted(target_modules),
                "n_tensors": len(tensors),
                "n_zero_emitted": zero_emitted,
                "base_config_sha256": delta.base_config_sha256,
                "per_tensor_norms": delta.per_tensor_norms,
            }
        )
        (target / "wsp_metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        return target


class MergedCheckpointExporter:
    """Streams base checkpoint and merges a CompiledDelta into a full standalone checkpoint."""

    format_name = "merged"

    def export(
        self,
        delta: CompiledDelta,
        out_dir: Path | str,
        *,
        base_dir: Path | str | None = None,
        out_dtype: str = "fp32",
        allow_ulp_loss: bool = False,
        **_: Any,
    ) -> Path:
        if base_dir is None:
            raise ValueError("MergedCheckpointExporter requires base_dir=...")
        bdir = Path(base_dir)
        target = Path(out_dir)
        target.mkdir(parents=True, exist_ok=True)
        dt = torch_dtype(out_dtype)

        cfg_path = bdir / "config.json"
        if delta.base_config_sha256 and cfg_path.exists():
            actual_sha = sha256_file(cfg_path)
            if actual_sha != delta.base_config_sha256:
                raise ValueError(
                    f"Base config SHA mismatch! Expected {delta.base_config_sha256[:12]}, got {actual_sha[:12]}."
                )

        # Compute exact mean relative Frobenius displacement across modified tensors to guard bf16 ULP loss.
        with SafeTensorReader(bdir) as reader:
            if dt == torch.bfloat16 and not allow_ulp_loss:
                rels: list[float] = []
                for key, (B_f, A_f) in delta.factors.items():
                    if not reader.has_key(key):
                        continue
                    wb = reader.get_tensor(key).float()
                    bnorm = float(torch.linalg.vector_norm(wb).item())
                    dnorm = float(torch.linalg.vector_norm(B_f @ A_f).item())
                    if bnorm > 0:
                        rels.append(dnorm / bnorm)
                mean_rel = sum(rels) / len(rels) if rels else 0.0
                if 0.0 < mean_rel < 0.002:
                    raise ValueError(
                        f"Refusing bf16 merge: mean relative displacement ({mean_rel*100:.4f}%) is smaller "
                        "than bf16 rounding (~0.78% ULP) and would snap most of the update to zero. "
                        "Use out_dtype='fp32', out_dtype='fp16', or PeftLoRAExporter ('peft'), "
                        "or pass allow_ulp_loss=True to override."
                    )

            out_tensors: dict[str, torch.Tensor] = {}
            for key in reader.keys():
                wb = reader.get_tensor(key)
                if key in delta.factors:
                    B_f, A_f = delta.factors[key]
                    merged = wb.float() + (B_f.float() @ A_f.float())
                    out_tensors[key] = merged.to(dt).contiguous()
                else:
                    out_tensors[key] = wb.to(dt).contiguous()

        save_file(out_tensors, str(target / "model.safetensors"))
        for sidecar in bdir.iterdir():
            if sidecar.is_file() and sidecar.suffix in (".json", ".model", ".txt") and sidecar.name != "model.safetensors.index.json":
                shutil.copy2(sidecar, target / sidecar.name)
        return target


class GGUFLoRAExporter:
    """Exports a CompiledDelta as a standalone llama.cpp / Ollama GGUF v3 LoRA adapter."""

    format_name = "gguf"

    def export(
        self,
        delta: CompiledDelta,
        out_dir: Path | str,
        *,
        lora_dtype: str | None = None,
        pad_to_rank: int | None = None,
        arch_name: str | None = None,
        allow_arch_override: bool = False,
        base_dir: Path | str | None = None,
        num_attention_heads: int | None = None,
        num_key_value_heads: int | None = None,
        **_: Any,
    ) -> Path:
        dt_name = (lora_dtype or delta.lora_dtype).lower()
        if dt_name not in _GGML_TYPE_MAP:
            raise ValueError(
                f"Unsupported GGUF LoRA dtype {dt_name!r}; expected one of {sorted(_GGML_TYPE_MAP)}."
            )
        ggml_type_id = _GGML_TYPE_MAP[dt_name]
        file_type_id = _GGUF_FILE_TYPE_MAP[dt_name]

        base_cfg: dict[str, Any] = {}
        if base_dir is not None:
            bdir = Path(base_dir)
            cfg_path = bdir / "config.json"
            if cfg_path.exists():
                if delta.base_config_sha256:
                    actual_sha = sha256_file(cfg_path)
                    if actual_sha != delta.base_config_sha256:
                        raise ValueError(
                            f"Base config SHA mismatch! Expected {delta.base_config_sha256[:12]}, "
                            f"got {actual_sha[:12]}."
                        )
                base_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))

        cfg_model_type = str(base_cfg.get("model_type") or "").strip().lower()
        cfg_gguf_arch = _CONFIG_MODEL_TYPE_TO_GGUF_ARCH.get(cfg_model_type, "")
        explicit_arch = arch_name.strip().lower() if arch_name and arch_name.strip() else ""

        if explicit_arch:
            if cfg_gguf_arch and explicit_arch != cfg_gguf_arch and not allow_arch_override:
                raise ValueError(
                    f"Explicit arch_name={explicit_arch!r} contradicts config.json "
                    f"model_type={cfg_model_type!r} (expected {cfg_gguf_arch!r}); "
                    "pass allow_arch_override=True to override."
                )
            gguf_arch = explicit_arch
        elif cfg_gguf_arch:
            gguf_arch = cfg_gguf_arch
        elif base_cfg:
            raise ValueError(
                f"Unrecognized model_type {cfg_model_type!r} in {base_dir}/config.json; "
                "pass an explicit arch_name= (e.g. 'qwen2', 'qwen3', or 'llama')."
            )
        elif len(delta.arch.model_types) > 1:
            raise ValueError(
                f"Ambiguous architecture family {delta.arch.family!r} "
                f"(covers {list(delta.arch.model_types)}); pass base_dir= (with config.json) "
                "or an explicit arch_name= (e.g. 'qwen2', 'qwen3', or 'llama')."
            )
        elif delta.arch.family in _KNOWN_GGUF_ARCHS:
            gguf_arch = delta.arch.family
        else:
            raise ValueError(
                "GGUFLoRAExporter requires an explicit llama.cpp architecture name "
                "(pass arch_name=..., e.g. 'qwen2' or 'llama') for generic_decoder deltas."
            )

        n_head = num_attention_heads
        n_head_kv = num_key_value_heads
        if gguf_arch == "llama":
            if n_head is None and base_cfg.get("num_attention_heads") is not None:
                n_head = int(base_cfg["num_attention_heads"])
            if n_head_kv is None:
                if base_cfg.get("num_key_value_heads") is not None:
                    n_head_kv = int(base_cfg["num_key_value_heads"])
                elif n_head is not None:
                    n_head_kv = n_head

        r_pad = max(delta.effective_rank, pad_to_rank or 0)
        if r_pad <= 0:
            raise ValueError("GGUFLoRAExporter requires positive LoRA rank.")

        tensor_entries: list[tuple[str, tuple[int, int], bytes]] = []
        target_modules: set[str] = set()
        for key, (B_f, A_f) in sorted(delta.factors.items()):
            info = classify_tensor(key, delta.arch)
            if info.layer_idx is None or info.module_name not in _GGUF_MODULE_MAP:
                raise ValueError(
                    f"Cannot map tensor {key!r} (layer={info.layer_idx}, module={info.module_name!r}) "
                    "to a llama.cpp GGUF LoRA tensor name."
                )
            gguf_mod = _GGUF_MODULE_MAP[info.module_name]
            target_modules.add(info.module_name)
            out_f, cur_r = B_f.shape
            _, in_f = A_f.shape
            if cur_r < r_pad:
                B_pad = torch.zeros((out_f, r_pad), dtype=torch.float32)
                A_pad = torch.zeros((r_pad, in_f), dtype=torch.float32)
                B_pad[:, :cur_r] = B_f.float()
                A_pad[:cur_r, :] = A_f.float()
            else:
                B_pad = B_f[:, :r_pad].float().contiguous()
                A_pad = A_f[:r_pad, :].float().contiguous()

            if gguf_arch == "llama" and info.module_name in ("q_proj", "k_proj"):
                if n_head is None:
                    raise ValueError(
                        "GGUFLoRAExporter for 'llama' with q_proj/k_proj requires "
                        "num_attention_heads (pass base_dir=... or num_attention_heads=...) "
                        "to apply llama.cpp RoPE row permutation."
                    )
                heads = n_head if info.module_name == "q_proj" else (n_head_kv or n_head)
                B_pad = _llama_rope_permute_b(B_pad, heads)

            base_name = f"blk.{info.layer_idx}.{gguf_mod}.weight"
            # Row-major PyTorch (r_pad, in_f) maps directly to GGML ne=[in_f, r_pad];
            # row-major PyTorch (out_f, r_pad) maps directly to GGML ne=[r_pad, out_f].
            tensor_entries.append((f"{base_name}.lora_a", (in_f, r_pad), _tensor_to_gguf_bytes(A_pad, dt_name)))
            tensor_entries.append((f"{base_name}.lora_b", (r_pad, out_f), _tensor_to_gguf_bytes(B_pad, dt_name)))

        if not tensor_entries:
            raise ValueError("GGUFLoRAExporter received a CompiledDelta with no exportable LoRA tensors.")

        kv_entries: list[tuple[str, int, bytes]] = [
            ("general.architecture", _GGUF_VAL_STRING, _gguf_str(gguf_arch)),
            ("general.type", _GGUF_VAL_STRING, _gguf_str("adapter")),
            ("general.name", _GGUF_VAL_STRING, _gguf_str(delta.name)),
            ("general.file_type", _GGUF_VAL_UINT32, struct.pack("<I", file_type_id)),
            ("adapter.type", _GGUF_VAL_STRING, _gguf_str("lora")),
            ("adapter.lora.alpha", _GGUF_VAL_FLOAT32, struct.pack("<f", float(r_pad))),
            ("wsp.schema_version", _GGUF_VAL_STRING, _gguf_str("wsp-gguf-lora/v1")),
        ]
        if delta.base_config_sha256:
            kv_entries.append(
                ("wsp.base_config_sha256", _GGUF_VAL_STRING, _gguf_str(delta.base_config_sha256))
            )

        target = Path(out_dir)
        is_file_target = target.suffix.lower() == ".gguf"
        if is_file_target:
            target.parent.mkdir(parents=True, exist_ok=True)
            gguf_path = target
        else:
            target.mkdir(parents=True, exist_ok=True)
            gguf_path = target / "adapter_model.gguf"

        rel_offset = 0
        header_parts: list[bytes] = [
            _GGUF_MAGIC,
            struct.pack("<IQQ", _GGUF_VERSION, len(tensor_entries), len(kv_entries)),
        ]
        for k, vtype, vbytes in kv_entries:
            header_parts.append(_gguf_str(k) + struct.pack("<I", vtype) + vbytes)

        padded_offsets: list[int] = []
        for tname, dims, raw in tensor_entries:
            padded_offsets.append(rel_offset)
            header_parts.append(
                _gguf_str(tname)
                + struct.pack("<I", len(dims))
                + struct.pack(f"<{len(dims)}Q", *dims)
                + struct.pack("<IQ", ggml_type_id, rel_offset)
            )
            rel_offset = _gguf_align(rel_offset + len(raw), _GGUF_DEFAULT_ALIGNMENT)

        header_bytes = b"".join(header_parts)
        data_offset = _gguf_align(len(header_bytes), _GGUF_DEFAULT_ALIGNMENT)
        with gguf_path.open("wb") as fh:
            fh.write(header_bytes)
            if data_offset > len(header_bytes):
                fh.write(b"\x00" * (data_offset - len(header_bytes)))
            cur_rel = 0
            for idx, (_tname, _dims, raw) in enumerate(tensor_entries):
                target_rel = padded_offsets[idx]
                if target_rel > cur_rel:
                    fh.write(b"\x00" * (target_rel - cur_rel))
                    cur_rel = target_rel
                fh.write(raw)
                cur_rel += len(raw)
            if rel_offset > cur_rel:
                fh.write(b"\x00" * (rel_offset - cur_rel))

        if not is_file_target:
            meta = dict(delta.metadata)
            meta.update(
                {
                    "format": "gguf",
                    "gguf_file": gguf_path.name,
                    "general_architecture": gguf_arch,
                    "r": r_pad,
                    "lora_alpha": float(r_pad),
                    "lora_dtype": dt_name,
                    "ggml_type": ggml_type_id,
                    "target_modules": sorted(target_modules),
                    "n_tensors": len(tensor_entries),
                    "base_config_sha256": delta.base_config_sha256,
                    "per_tensor_norms": delta.per_tensor_norms,
                }
            )
            (target / "wsp_metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

        return gguf_path


_EXPORTERS: dict[str, CartridgeExporter] = {
    "peft": PeftLoRAExporter(),
    "merged": MergedCheckpointExporter(),
    "gguf": GGUFLoRAExporter(),
}


def get_exporter(fmt: str = "peft") -> CartridgeExporter:
    key = fmt.lower()
    if key not in _EXPORTERS:
        raise ValueError(f"Unknown exporter format {fmt!r}; available: {sorted(_EXPORTERS)}.")
    return _EXPORTERS[key]
