#!/usr/bin/env python3
"""Regression checks for checkpoint verification and exclusion wiring under app/quantize/src,
runnable anywhere with the Python standard library alone (no GPU, torch, safetensors or modelopt).

This pins both the original FP8 legacy-export trap and the two NVFP4 / weight-only failure modes
that motivated extending verify_checkpoint.py:
  1. An uncast BF16 checkpoint carrying an NVFP4 hf_quant_config.json previously slipped past
     DTYPE_CHECK_SKIPPED without a single packed U8 tensor or weight_scale_2 on disk.
  2. Weight-only calibrated formats (w4a16_nvfp4, awq) keep activations in 16-bit except on
     mixed-precision FP8 attention sublayers, so requiring input_scale unconditionally failed
     valid weight-only exports when CALIBRATE=1."""
from __future__ import annotations

import json
import os
import struct
import sys
import tempfile

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import verify_checkpoint

_passed = 0
_failed = 0


def check(name: str, condition: bool, detail: str = "") -> None:
    """Record and print one check result; failures accumulate rather than abort."""
    global _passed, _failed
    if condition:
        _passed += 1
        print(f"  PASS  {name}")
    else:
        _failed += 1
        print(f"  FAIL  {name}" + (f" — {detail}" if detail else ""))


# Bytes per element for minimal synthetic safetensors payloads.
DTYPE_SIZES = {
    "U8": 1,
    "I8": 1,
    "F8_E4M3": 1,
    "BF16": 2,
    "F16": 2,
    "I32": 4,
    "F32": 4,
}


def write_synthetic_safetensors(path: str, specs: dict[str, str]) -> None:
    """Write a valid minimal .safetensors file mapping tensor_name -> safetensors dtype tag."""
    header: dict[str, dict] = {}
    offset = 0
    for name, dtype in specs.items():
        nbytes = DTYPE_SIZES[dtype] * 4
        header[name] = {
            "dtype": dtype,
            "shape": [2, 2],
            "data_offsets": [offset, offset + nbytes],
        }
        offset += nbytes
    header_bytes = json.dumps(header).encode("utf-8")
    with open(path, "wb") as handle:
        handle.write(struct.pack("<Q", len(header_bytes)))
        handle.write(header_bytes)
        handle.write(b"\x00" * offset)


def make_checkpoint(root: str, tensors: dict[str, str], *,
                    quant_algo: str | None = "FP8",
                    kv_algo: str | None = "FP8",
                    config_claims_quant: bool = False) -> str:
    """Populate a temporary checkpoint directory with config.json, hf_quant_config.json and 1 shard."""
    os.makedirs(root, exist_ok=True)
    write_synthetic_safetensors(os.path.join(root, "model-00001-of-00001.safetensors"), tensors)
    model_cfg: dict = {"architectures": ["Qwen3_5MoeForConditionalGeneration"]}
    if config_claims_quant:
        model_cfg["quantization_config"] = {"quant_method": "modelopt"}
    with open(os.path.join(root, "config.json"), "w", encoding="utf-8") as handle:
        json.dump(model_cfg, handle)
    if quant_algo is not None:
        hf_quant = {
            "producer": {"name": "modelopt", "version": "0.49.0"},
            "quantization": {"quant_algo": quant_algo, "kv_cache_quant_algo": kv_algo},
        }
        with open(os.path.join(root, "hf_quant_config.json"), "w", encoding="utf-8") as handle:
            json.dump(hf_quant, handle)
    return root


def run_fp8_checks(tmp: str) -> None:
    """Pin existing FP8 pass and legacy fake-quant failure behaviour."""
    print("fp8 verification:")
    good = make_checkpoint(
        os.path.join(tmp, "fp8_good"),
        {
            "model.layers.0.self_attn.q_proj.weight": "F8_E4M3",
            "model.layers.0.self_attn.q_proj.weight_scale": "F32",
            "model.layers.0.self_attn.q_proj.input_scale": "F32",
            "lm_head.weight": "BF16",
        },
        quant_algo="FP8",
    )
    problems, _ = verify_checkpoint.verify(good, "fp8", ["*lm_head*"], expect_calibrated=True)
    check("genuine calibrated FP8 checkpoint with BF16 lm_head passes",
          not problems, "; ".join(problems))

    legacy = make_checkpoint(
        os.path.join(tmp, "fp8_legacy"),
        {
            "model.layers.0.self_attn.q_proj.weight": "BF16",
            "model.layers.0.self_attn.q_proj.weight_scale": "F32",
            "model.layers.0.self_attn.q_proj.input_scale": "F32",
        },
        quant_algo=None,
        config_claims_quant=True,
    )
    problems, _ = verify_checkpoint.verify(legacy, "fp8", [], expect_calibrated=True)
    check("legacy uncast BF16 checkpoint claiming FP8 is rejected",
          any("never cast to fp8" in p for p in problems), "; ".join(problems))


def run_nvfp4_checks(tmp: str) -> None:
    """Pin W4A4 nvfp4 and mixed-precision w4a16_nvfp4 checks, plus uncast/scale traps."""
    print("\nnvfp4 and w4a16_nvfp4 verification:")

    # Mixed-precision W4A16_NVFP4 MoE + FP8 attention + BF16 router/conv1d (Qwen3.6-35B-A3B layout).
    mixed = make_checkpoint(
        os.path.join(tmp, "w4a16_mixed"),
        {
            "model.language_model.layers.0.mlp.experts.0.up_proj.weight": "U8",
            "model.language_model.layers.0.mlp.experts.0.up_proj.weight_scale": "F8_E4M3",
            "model.language_model.layers.0.mlp.experts.0.up_proj.weight_scale_2": "F32",
            "model.language_model.layers.3.self_attn.q_proj.weight": "F8_E4M3",
            "model.language_model.layers.3.self_attn.q_proj.weight_scale": "F32",
            "model.language_model.layers.3.self_attn.q_proj.input_scale": "F32",
            "model.language_model.layers.0.mlp.gate.weight": "BF16",
            "model.language_model.layers.0.linear_attn.conv1d.weight": "BF16",
            "model.visual.blocks.0.attn.qkv.weight": "BF16",
            "lm_head.weight": "BF16",
        },
        quant_algo="MIXED_PRECISION",
        kv_algo="FP8",
    )
    exclusions = ["*mlp.gate*", "*conv1d*", "*visual*", "*lm_head*"]
    problems, _ = verify_checkpoint.verify(mixed, "w4a16_nvfp4", exclusions, expect_calibrated=True)
    check("mixed-precision W4A16_NVFP4 + FP8-attn checkpoint with protected router/DeltaNet passes",
          not problems, "; ".join(problems))

    # Pure weight-only W4A16_NVFP4 (no FP8 sublayers, so zero input_scale tensors) must pass CALIBRATE=1.
    pure_w4a16 = make_checkpoint(
        os.path.join(tmp, "w4a16_pure"),
        {
            "model.layers.0.mlp.up_proj.weight": "U8",
            "model.layers.0.mlp.up_proj.weight_scale": "F8_E4M3",
            "model.layers.0.mlp.up_proj.weight_scale_2": "F32",
            "lm_head.weight": "BF16",
        },
        quant_algo="W4A16_NVFP4",
    )
    problems, _ = verify_checkpoint.verify(pure_w4a16, "w4a16_nvfp4", ["*lm_head*"],
                                           expect_calibrated=True)
    check("pure weight-only w4a16_nvfp4 without input_scale passes calibration check",
          not problems, "; ".join(problems))

    # W4A4 nvfp4 STILL requires input_scale when expect_calibrated=True.
    w4a4_missing_input = make_checkpoint(
        os.path.join(tmp, "nvfp4_no_input_scale"),
        {
            "model.layers.0.mlp.up_proj.weight": "U8",
            "model.layers.0.mlp.up_proj.weight_scale": "F8_E4M3",
            "model.layers.0.mlp.up_proj.weight_scale_2": "F32",
        },
        quant_algo="NVFP4",
    )
    problems, _ = verify_checkpoint.verify(w4a4_missing_input, "nvfp4", [], expect_calibrated=True)
    check("static-activation W4A4 nvfp4 missing input_scale is rejected",
          any("no input_scale tensors" in p for p in problems), "; ".join(problems))

    # Trap 1: BF16 weights labelled as NVFP4 (used to pass when nvfp4 sat in DTYPE_CHECK_SKIPPED).
    uncast_nvfp4 = make_checkpoint(
        os.path.join(tmp, "nvfp4_uncast"),
        {
            "model.layers.0.mlp.up_proj.weight": "BF16",
            "model.layers.0.mlp.up_proj.input_scale": "F32",
        },
        quant_algo="NVFP4",
        config_claims_quant=True,
    )
    problems, _ = verify_checkpoint.verify(uncast_nvfp4, "nvfp4", [], expect_calibrated=True)
    check("uncast BF16 checkpoint claiming NVFP4 is now caught (no U8 weights)",
          any("never cast to nvfp4" in p for p in problems), "; ".join(problems))

    # Trap 2: U8 weights exported without weight_scale_2 global scale.
    missing_scale2 = make_checkpoint(
        os.path.join(tmp, "nvfp4_no_scale2"),
        {
            "model.layers.0.mlp.up_proj.weight": "U8",
            "model.layers.0.mlp.up_proj.weight_scale": "F8_E4M3",
            "model.layers.0.mlp.up_proj.input_scale": "F32",
        },
        quant_algo="NVFP4",
    )
    problems, _ = verify_checkpoint.verify(missing_scale2, "nvfp4", [], expect_calibrated=True)
    check("NVFP4 checkpoint missing weight_scale_2 global scale is rejected",
          any("weight_scale_2" in p for p in problems), "; ".join(problems))

    # Trap 3: Excluded router gate accidentally quantized to U8.
    broken_exclusion = make_checkpoint(
        os.path.join(tmp, "nvfp4_bad_router"),
        {
            "model.language_model.layers.0.mlp.experts.0.up_proj.weight": "U8",
            "model.language_model.layers.0.mlp.experts.0.up_proj.weight_scale": "F8_E4M3",
            "model.language_model.layers.0.mlp.experts.0.up_proj.weight_scale_2": "F32",
            "model.language_model.layers.0.mlp.gate.weight": "U8",
        },
        quant_algo="W4A16_NVFP4",
    )
    problems, _ = verify_checkpoint.verify(
        broken_exclusion, "w4a16_nvfp4", ["*mlp.gate*"], expect_calibrated=True)
    check("quantized MoE router violating *mlp.gate* exclusion is rejected",
          any("did not hold" in p for p in problems), "; ".join(problems))


def main() -> int:
    """Run all checkpoint verification checks in a scratch directory; exit nonzero on any failure."""
    with tempfile.TemporaryDirectory() as tmp:
        run_fp8_checks(tmp)
        run_nvfp4_checks(tmp)
    print(f"\n{_passed} passed, {_failed} failed")
    return 1 if _failed else 0


if __name__ == "__main__":
    sys.exit(main())
