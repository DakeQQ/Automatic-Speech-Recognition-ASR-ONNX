"""Optimize & quantize the exported X-ASR streaming ONNX modules (Q8F32 -> Q8F16)."""

import argparse
from dataclasses import replace
from pathlib import Path
import shutil
import sys
import tempfile


_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))
for _candidate in (_SCRIPT_DIR, *_SCRIPT_DIR.parents):
    if (_candidate / "Optimize_ONNX_Common.py").exists():
        sys.path.insert(0, str(_candidate))
        break
else:
    raise RuntimeError("Could not locate Optimize_ONNX_Common.py")

from Optimize_ONNX_Common import (
    consolidate_optimized_model_weights,
    DEFAULT_F16_OP_BLOCK_LIST,
    OptimizerConfig,
    Plan,
    collect_quant_unsafe_nodes,
    run_optimizer,
)

# ============================== USER CONFIG ==============================
# Edit this section only.
# Stage 1 quantizes FP32 exports (X_ASR_ONNX) to Q8F32 (X_ASR_Optimized).
# Stage 2 (ENABLE_Q8F16=True) converts Q8F32 to hardware-tuned Q8F16
# (X_ASR_Optimized_Q8F16) with pure FLOAT16 I/O when F16_KEEP_IO_TYPES=False.
# Keep collect_quant_unsafe_nodes for every low-precision profile of the
# encoder, decoder, and joiner.

ORIGINAL_FOLDER_PATH        = str(_SCRIPT_DIR / "X_ASR_ONNX")
OPTIMIZED_FOLDER_PATH       = str(_SCRIPT_DIR / "X_ASR_Optimized")
OPTIMIZED_Q8F16_FOLDER_PATH = str(_SCRIPT_DIR / "X_ASR_Optimized_Q8F16")

ENABLE_Q8F16 = True  # Produce pure-F16 Q8F16 bundle matching deployed ai_voice_models/asr/XASR.

WEIGHT_ONLY_ALGORITHM = "AFFINE_REFINE_V2"
DYNAMIC_WEIGHT_TYPE  = "QInt8"
DYNAMIC_PER_CHANNEL  = True
DYNAMIC_REDUCE_RANGE = False

FORCE_EXTERNAL_DATA = False
UPGRADE_OPSET       = 0
OPTIMIZER_LEVEL     = 2
OPTIMIZER_ONLY_ONNXRUNTIME = False

F16_KEEP_IO_TYPES      = False  # False: pure FLOAT16 'audio' (0 Casts); True: keep FLOAT32 'audio' + entry Cast.
F16_FORCE_INITIALIZERS = False
F16_OP_BLOCK_LIST = DEFAULT_F16_OP_BLOCK_LIST


MODEL_PLANS = {
    "X_ASR_Encoder": Plan(
        method="Q8",
        num_heads=0,
        hidden_size=0,
        nodes_to_exclude=collect_quant_unsafe_nodes,
    ),
    "X_ASR_Decoder": Plan(
        method="Q8",
        num_heads=0,
        hidden_size=0,
        nodes_to_exclude=collect_quant_unsafe_nodes,
    ),
    "X_ASR_Joiner": Plan(
        method="Q8",
        num_heads=0,
        hidden_size=0,
        nodes_to_exclude=collect_quant_unsafe_nodes,
    ),
    "ASR_Metadata": Plan(
        method="F32",
        optimize=False,
        transformer=False,
    ),
}


CONFIG = OptimizerConfig(
    original_folder_path=ORIGINAL_FOLDER_PATH,
    optimized_folder_path=OPTIMIZED_FOLDER_PATH,
    model_plans=MODEL_PLANS,
    weight_only_algorithm=WEIGHT_ONLY_ALGORITHM,
    dynamic_weight_type=DYNAMIC_WEIGHT_TYPE,
    dynamic_per_channel=DYNAMIC_PER_CHANNEL,
    dynamic_reduce_range=DYNAMIC_REDUCE_RANGE,
    force_external_data=FORCE_EXTERNAL_DATA,
    upgrade_opset=UPGRADE_OPSET,
    optimizer_level=OPTIMIZER_LEVEL,
    optimizer_only_onnxruntime=OPTIMIZER_ONLY_ONNXRUNTIME,
    f16_keep_io_types=F16_KEEP_IO_TYPES,
    f16_force_initializers=F16_FORCE_INITIALIZERS,
    f16_op_block_list=F16_OP_BLOCK_LIST,
    copy_artifacts=("tokens.txt",),
)

# ============================ END USER CONFIG ============================


def _atomic_replace_dir(stage_dir: Path, dst: Path) -> None:
    """Replace `dst` with `stage_dir`, preserving the previous `dst` on failure."""
    backup_dir: Path | None = None
    if dst.exists():
        backup_dir = Path(tempfile.mkdtemp(prefix=f".{dst.name}_backup_", dir=str(dst.parent)))
        backup_dir.rmdir()
        dst.rename(backup_dir)
    try:
        stage_dir.rename(dst)
    except BaseException:
        if backup_dir is not None and backup_dir.exists() and not dst.exists():
            backup_dir.rename(dst)
        raise
    if backup_dir is not None and backup_dir.exists():
        shutil.rmtree(backup_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--q8f32-only", action="store_true", help="Run Stage 1 (Q8F32) only; skip Q8F16 conversion.")
    mode.add_argument("--q8f16-only", action="store_true", help="Run Stage 2 (Q8F16) only from existing X_ASR_Optimized.")
    parser.add_argument(
        "--keep-audio-fp32",
        action=argparse.BooleanOptionalAction,
        default=F16_KEEP_IO_TYPES,
        help="Keep encoder 'audio' input as FLOAT32 with a single hoisted entry Cast (default: pure FLOAT16).",
    )
    args = parser.parse_args()

    if not args.q8f16_only:
        dst = Path(OPTIMIZED_FOLDER_PATH).resolve()
        dst.parent.mkdir(parents=True, exist_ok=True)
        stage_dir = Path(tempfile.mkdtemp(prefix=f".{dst.name}_stage_", dir=str(dst.parent)))
        try:
            staged_config = replace(CONFIG, optimized_folder_path=str(stage_dir))
            run_optimizer(
                staged_config,
                model_names=("X_ASR_Encoder", "X_ASR_Decoder", "X_ASR_Joiner"),
            )
            storage = consolidate_optimized_model_weights(
                stage_dir,
                "X_ASR_SharedInitializers.onnx",
            )
            _atomic_replace_dir(stage_dir, dst)
            print(f"  Consolidated {storage['unique_data_ranges']} unique shared range(s) -> {dst}")
        except BaseException:
            shutil.rmtree(stage_dir, ignore_errors=True)
            raise

    if args.q8f16_only or (ENABLE_Q8F16 and not args.q8f32_only):
        import Quantize_Q8F16

        print(f"\n{'=' * 60}\nConverting Q8F32 -> Q8F16 (keep_audio_fp32={args.keep_audio_fp32})\n{'=' * 60}")
        Quantize_Q8F16.convert(
            Path(OPTIMIZED_FOLDER_PATH),
            Path(OPTIMIZED_Q8F16_FOLDER_PATH),
            keep_audio_fp32=args.keep_audio_fp32,
            force_fp16_initializers=F16_FORCE_INITIALIZERS,
            op_block_list=F16_OP_BLOCK_LIST,
        )


if __name__ == "__main__":
    main()
