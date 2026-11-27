"""Convert the Q8F32 X-ASR graphs (X_ASR_Optimized) to Q8F16 (X_ASR_Optimized_Q8F16).

MatMulNBits keeps its 8-bit weights; every float tensor/initializer becomes float16 through the shared
F16 helper (onnxruntime.transformers convert_float_to_float16 + remove_redundant_casts), after four
exact graph rewrites that remove f16 overflow hazards and runtime Casts:

  * Fbank power pre-scale: DFT Conv kernel * 2^(-1/2), Clip floor * 2^-1 (2^-23 -> 2^-24, exact smallest
    positive f16), and Log(x) + ln(2). Unscaled full-scale DFT bin power reaches ~8.0e4 and mel energy
    reaches ~1.17e5 (> f16 max 65504); halving the power keeps both below 5.9e4 while preserving Kaldi's
    exact -15.94 log-mel silence floor.
  * Softplus(x) -> Relu(x) - Log(Sigmoid(|x|)). ORT lowers f16 Softplus to Log(1 + Exp(x)), which is
    inf for x > 11.09 (X-ASR Softplus inputs reach ~100); the rewritten form never exceeds |x|.
  * ReduceL2(x) -> Sqrt(ReduceSumSquare(x * 2^-k)) * 2^k. BiasNorm sums of squares reach ~1e4; the
    power-of-two pre-scale (exact in f16) moves the f16 overflow point to norm 256 * 2^k.
  * Grouped Conv with a single output step (encoder streaming convs, decoder context conv) ->
    batched MatMul [G,1,C/G*K] x [G,C/G*K,O/G]. Same arithmetic; the device f16 grouped-Conv kernel
    crashes (encoder) or returns wrong values (decoder, group=128 with 4 channels per group).

By default every floating I/O tensor — including encoder 'audio' (FLOAT16[1, 1, 10000]), all 115
recurrent encoder states, 'encoder_out', and decoder/joiner activations — is pure float16 end to end
with 0 Cast nodes in X_ASR_Encoder.onnx and X_ASR_Decoder.onnx (matching the zero-copy inter-model
FLOAT16 pipeline contract in ONNX_MODEL_ADAPTATION_AND_REPRODUCTION_GUIDE.md). Pass --keep-audio-fp32
to retain a float32 'audio' boundary with a single hoisted entry Cast.

Note on external data: consolidate_optimized_model_weights packs all weights into
X_ASR_SharedInitializers.onnx.data, but Encoder/Decoder/Joiner share 0 physical weight spans and reuse
the 3 raw quantizer names affine_refine_v2_q8_{0_weight,1_scales,2_zero_points} at disjoint offsets.
Runtimes must load each session via ORT's native external-data loader rather than attaching
X_ASR_SharedInitializers.onnx via SessionOptions.AddInitializer.
"""

import argparse
import shutil
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto as TP, helper as H, numpy_helper as NH

_SCRIPT_DIR = Path(__file__).resolve().parent
for _candidate in (_SCRIPT_DIR, *_SCRIPT_DIR.parents):
    if (_candidate / "Optimize_ONNX_Common.py").exists():
        sys.path.insert(0, str(_candidate))
        break
else:
    raise RuntimeError("Could not locate Optimize_ONNX_Common.py")

from Optimize_ONNX_Common import (  # noqa: E402
    DEFAULT_F16_OP_BLOCK_LIST,
    OptimizerConfig,
    consolidate_optimized_model_weights,
    remove_redundant_casts,
)

MODELS = ("X_ASR_Encoder", "X_ASR_Decoder", "X_ASR_Joiner")
COPY = ("ASR_Metadata.onnx", "tokens.txt")
FBANK_POWER_SCALE = 0.5  # DFT kernel * sqrt(0.5): halves power (< 5.9e4 < f16 max) and maps 2^-23 floor to exact f16 2^-24
REDUCE_L2_SHIFT = 3  # x * 2^-3 before squaring: f16 sum-of-squares overflow moves from norm 256 to 2048
KEEP_AUDIO_FP32 = False  # False: pure FLOAT16 'audio' (0 Casts, zero-copy pipeline contract); True: FLOAT32 'audio' + entry Cast.


class Rewriter:
    def __init__(self, model: onnx.ModelProto):
        self.model = model
        self.g = model.graph
        self.inits = {i.name: i for i in self.g.initializer}
        self.exact_f16_inits: dict[str, np.ndarray] = {}
        self.n = 0

    def name(self, base: str) -> str:
        self.n += 1
        return f"{base}_q8f16_{self.n}"

    def const(self, base: str, array: np.ndarray) -> str:
        name = self.name(base)
        init = NH.from_array(array, name)
        self.g.initializer.append(init)
        self.inits[name] = init
        return name

    def _apply_replacements(self, replacements: dict[str, list[onnx.NodeProto]]) -> None:
        """Apply a batch of in-place node replacements in one linear pass, keeping topological order."""
        if not replacements:
            return
        remaining = set(replacements)
        rebuilt: list[onnx.NodeProto] = []
        for n in self.g.node:
            rep = replacements.get(n.name)
            if rep is not None:
                if n.name not in remaining:
                    raise RuntimeError(f"node name {n.name!r} matched multiple nodes")
                remaining.remove(n.name)
                rebuilt.extend(rep)
            else:
                copy_node = onnx.NodeProto()
                copy_node.CopyFrom(n)
                rebuilt.append(copy_node)
        if remaining:
            raise RuntimeError(f"node name(s) not found during replacement: {sorted(remaining)}")
        del self.g.node[:]
        self.g.node.extend(rebuilt)

    def fbank_scale(self) -> int:
        """Pre-scale the encoder Kaldi fbank so audio casts directly to float16 without power overflow or floor shift."""
        audio_in = next((i for i in self.g.input if i.name == "audio"), None)
        if audio_in is None:
            return 0
        if audio_in.type.tensor_type.elem_type != TP.FLOAT:
            raise RuntimeError(
                f"X-ASR front-end: expected FLOAT32 'audio' input before Q8F16 conversion, "
                f"got {TP.DataType.Name(audio_in.type.tensor_type.elem_type)}"
            )
        cons: dict[str, list[onnx.NodeProto]] = {}
        for n in self.g.node:
            for inp in n.input:
                cons.setdefault(inp, []).append(n)
        chain: list[onnx.NodeProto] = []
        todo, seen, logs = ["audio"], set(), 0
        while todo:
            for n in cons.get(todo.pop(0), []):
                if n.name in seen:
                    continue
                seen.add(n.name)
                chain.append(n)
                if n.op_type == "Log":
                    logs += 1
                else:
                    todo.extend(n.output)
        if logs != 1 or len(chain) > 16:
            raise RuntimeError(f"X-ASR front-end: expected one fbank Log chain (<=16 nodes), got {logs} Logs / {len(chain)} nodes")
        convs = [n for n in chain if n.op_type == "Conv"]
        clips = [n for n in chain if n.op_type == "Clip"]
        log_nodes = [n for n in chain if n.op_type == "Log"]
        if len(convs) != 1 or len(clips) != 1 or len(log_nodes) != 1:
            raise RuntimeError(f"X-ASR front-end: expected 1 Conv / 1 Clip / 1 Log, got {len(convs)} / {len(clips)} / {len(log_nodes)}")
        conv, clip, log_node = convs[0], clips[0], log_nodes[0]
        if (len(conv.input) > 2 and conv.input[2]) or conv.input[1] not in self.inits:
            raise RuntimeError(f"X-ASR front-end Conv {conv.name!r} must have a constant weight and no bias")
        if len(clip.input) < 2 or clip.input[1] not in self.inits or (len(clip.input) > 2 and clip.input[2]):
            raise RuntimeError(f"X-ASR front-end Clip {clip.name!r} must have a constant min floor only")

        w64 = NH.to_array(self.inits[conv.input[1]]).astype(np.float64) * np.sqrt(FBANK_POWER_SCALE)
        w_name = self.const(f"{conv.name}/weight_scaled", np.ascontiguousarray(w64, dtype=np.float32))
        self.exact_f16_inits[w_name] = np.ascontiguousarray(w64, dtype=np.float16)
        conv.input[1] = w_name

        eps64 = float(NH.to_array(self.inits[clip.input[1]]).astype(np.float64)) * FBANK_POWER_SCALE
        eps16 = np.array(eps64, dtype=np.float16)
        if not (eps16 > 0 and np.isfinite(eps16)):
            raise RuntimeError(f"Scaled fbank Clip floor {eps64} underflows float16 ({eps16})")
        eps_name = self.const(f"{clip.name}/min_scaled", np.array(eps64, dtype=np.float32))
        self.exact_f16_inits[eps_name] = eps16
        clip.input[1] = eps_name

        off64 = -float(np.log(FBANK_POWER_SCALE))
        off_name = self.const(f"{log_node.name}/rescale_offset", np.array(off64, dtype=np.float32))
        self.exact_f16_inits[off_name] = np.array(off64, dtype=np.float16)
        b = log_node.name or self.name("fbank_log")
        scaled_log = f"{b}/scaled"
        attrs = {a.name: H.get_attribute_value(a) for a in log_node.attribute}
        self._apply_replacements({
            log_node.name: [
                H.make_node("Log", list(log_node.input), [scaled_log], name=b, **attrs),
                H.make_node("Add", [scaled_log, off_name], list(log_node.output), name=f"{b}/rescale"),
            ]
        })
        return 1

    def softplus(self) -> int:
        replacements: dict[str, list[onnx.NodeProto]] = {}
        for node in self.g.node:
            if node.op_type != "Softplus":
                continue
            x, y, b = node.input[0], node.output[0], node.name or self.name("softplus")
            relu, absx, sig, log = (f"{b}/relu", f"{b}/abs", f"{b}/sigmoid", f"{b}/log")
            replacements[node.name] = [
                H.make_node("Relu", [x], [relu], name=relu),
                H.make_node("Abs", [x], [absx], name=absx),
                H.make_node("Sigmoid", [absx], [sig], name=sig),
                H.make_node("Log", [sig], [log], name=log),
                H.make_node("Sub", [relu, log], [y], name=f"{b}/sub"),
            ]
        self._apply_replacements(replacements)
        return len(replacements)

    def reduce_l2(self) -> int:
        targets = [n for n in self.g.node if n.op_type == "ReduceL2"]
        if not targets:
            return 0
        down = self.const("reduce_l2_down", np.array(2.0 ** -REDUCE_L2_SHIFT, np.float32))
        up = self.const("reduce_l2_up", np.array(2.0 ** REDUCE_L2_SHIFT, np.float32))
        replacements: dict[str, list[onnx.NodeProto]] = {}
        for node in targets:
            b = node.name or self.name("reduce_l2")
            attrs = {a.name: H.get_attribute_value(a) for a in node.attribute}
            scaled, ssq, root = f"{b}/scaled", f"{b}/sum_sq", f"{b}/sqrt"
            replacements[node.name] = [
                H.make_node("Mul", [node.input[0], down], [scaled], name=scaled),
                H.make_node("ReduceSumSquare", [scaled, *node.input[1:]], [ssq], name=ssq, **attrs),
                H.make_node("Sqrt", [ssq], [root], name=root),
                H.make_node("Mul", [root, up], [node.output[0]], name=f"{b}/rescale"),
            ]
        self._apply_replacements(replacements)
        return len(replacements)

    def multiplier_convs(self) -> int:
        """Grouped Conv(x[1,C,K], w[O,C/G,K], group=G>1) with output length 1 -> MatMul([G,1,C/G*K], [G,C/G*K,O/G])."""
        convs = [n for n in self.g.node if n.op_type == "Conv"]
        if not convs:
            return 0
        shapes = {}
        inferred = onnx.shape_inference.infer_shapes(self.model)
        for v in list(inferred.graph.value_info) + list(inferred.graph.input):
            dims = v.type.tensor_type.shape.dim
            if all(d.HasField("dim_value") for d in dims):
                shapes[v.name] = [d.dim_value for d in dims]
        replacements: dict[str, list[onnx.NodeProto]] = {}
        for node in convs:
            a = {x.name: H.get_attribute_value(x) for x in node.attribute}
            w_init = self.inits.get(node.input[1])
            xs = shapes.get(node.input[0])
            if w_init is None or xs is None or len(xs) != 3 or xs[0] != 1:
                continue
            w = NH.to_array(w_init)
            C, K = xs[1], xs[2]
            G = a.get("group", 1)
            if (G <= 1 or C % G or w.ndim != 3 or w.shape[1] != C // G or w.shape[2] != K or w.shape[0] % G
                    or any(a.get("pads", [0, 0])) or any(s != 1 for s in a.get("strides", [1]))
                    or any(d != 1 for d in a.get("dilations", [1])) or a.get("auto_pad", b"NOTSET") not in (b"NOTSET", "NOTSET")):
                continue
            O, ck = w.shape[0], (C // G) * K
            m = O // G
            b = node.name or self.name("conv")
            # w[g*m + o, i, k] -> W[g, i*K + k, o]; x[1, g*C/G + i, k] -> X[g, 0, i*K + k]
            wm = self.const(f"{b}/weight_gkm", np.ascontiguousarray(w.reshape(G, m, ck).transpose(0, 2, 1)))
            in_shape = self.const(f"{b}/in_shape", np.array([G, 1, ck], np.int64))
            out_shape = self.const(f"{b}/out_shape", np.array([1, O, 1], np.int64))
            xr, mm = f"{b}/x_c1k", f"{b}/matmul"
            nodes = [H.make_node("Reshape", [node.input[0], in_shape], [xr], name=xr),
                     H.make_node("MatMul", [xr, wm], [mm], name=mm)]
            if len(node.input) > 2 and node.input[2]:
                bias = self.const(f"{b}/bias_g1m", NH.to_array(self.inits[node.input[2]]).reshape(G, 1, m))
                nodes.append(H.make_node("Add", [mm, bias], [f"{b}/biased"], name=f"{b}/bias"))
                mm = f"{b}/biased"
            nodes.append(H.make_node("Reshape", [mm, out_shape], [node.output[0]], name=f"{b}/out"))
            replacements[node.name] = nodes
        self._apply_replacements(replacements)
        return len(replacements)

    def prune_initializers(self) -> None:
        used = {i for n in self.g.node for i in n.input}
        keep = [i for i in self.g.initializer if i.name in used]
        del self.g.initializer[:]
        self.g.initializer.extend(keep)


def _apply_exact_f16_initializers(model: onnx.ModelProto, exact_f16_inits: dict[str, np.ndarray]) -> None:
    """Write pre-rounded float16 initializers without convert_np_to_float16's min_positive_val floor clamping."""
    if not exact_f16_inits:
        return
    found = set()
    for init in model.graph.initializer:
        arr = exact_f16_inits.get(init.name)
        if arr is not None:
            init.CopyFrom(NH.from_array(arr, init.name))
            found.add(init.name)
    missing = set(exact_f16_inits) - found
    if missing:
        raise RuntimeError(f"Expected float16 initializers missing after conversion: {sorted(missing)}")


def _hoist_audio_entry_cast(model: onnx.ModelProto) -> None:
    """Ensure 'audio' -> Cast(to=FLOAT16) is the very first node in the encoder and the sole Cast in the graph."""
    casts = [(i, n) for i, n in enumerate(model.graph.node) if n.op_type == "Cast"]
    if len(casts) != 1 or list(casts[0][1].input) != ["audio"]:
        raise RuntimeError(
            f"Expected a single entry Cast from 'audio', got {[(n.name, list(n.input)) for _, n in casts]}"
        )
    idx, cast_node = casts[0]
    if idx != 0:
        nodes = [onnx.NodeProto.FromString(n.SerializeToString()) for n in model.graph.node]
        nodes.insert(0, nodes.pop(idx))
        del model.graph.node[:]
        model.graph.node.extend(nodes)


def _verify_q8f16_graph(name: str, model: onnx.ModelProto, *, keep_audio_fp32: bool) -> None:
    """Validate structural, dtype, and Cast invariants for a converted Q8F16 X-ASR graph."""
    onnx.checker.check_model(model)
    f32_inits = [i.name for i in model.graph.initializer if i.data_type == TP.FLOAT]
    if f32_inits:
        raise RuntimeError(f"{name}: expected 0 FLOAT initializers, found {len(f32_inits)}: {f32_inits[:5]}")
    casts = [n for n in model.graph.node if n.op_type == "Cast"]
    ins = {v.name: v.type.tensor_type.elem_type for v in model.graph.input}
    outs = {v.name: v.type.tensor_type.elem_type for v in model.graph.output}
    if name == "X_ASR_Encoder":
        expected_audio = TP.FLOAT if keep_audio_fp32 else TP.FLOAT16
        if ins.get("audio") != expected_audio:
            raise RuntimeError(
                f"{name}: expected audio dtype {TP.DataType.Name(expected_audio)}, "
                f"got {TP.DataType.Name(ins.get('audio', TP.UNDEFINED))}"
            )
        if outs.get("encoder_out") != TP.FLOAT16:
            raise RuntimeError(f"{name}: expected encoder_out FLOAT16, got {TP.DataType.Name(outs.get('encoder_out', TP.UNDEFINED))}")
        if keep_audio_fp32:
            _hoist_audio_entry_cast(model)
        elif casts:
            raise RuntimeError(f"{name}: expected 0 Cast nodes with pure FLOAT16 audio, got {[n.name for n in casts]}")
        for v in model.graph.input:
            if v.name in ("audio", "processed_lens"):
                continue
            if v.type.tensor_type.elem_type != TP.FLOAT16:
                raise RuntimeError(f"{name}: state input {v.name!r} must be FLOAT16")
    elif name == "X_ASR_Decoder":
        if ins.get("y") != TP.INT32 or outs.get("decoder_out") != TP.FLOAT16:
            raise RuntimeError(f"{name}: unexpected I/O dtypes ins={ins} outs={outs}")
        if casts:
            raise RuntimeError(f"{name}: expected 0 Cast nodes, got {[n.name for n in casts]}")
    elif name == "X_ASR_Joiner":
        if ins.get("encoder_out") != TP.FLOAT16 or ins.get("decoder_out") != TP.FLOAT16 or outs.get("max_token_id") != TP.INT32:
            raise RuntimeError(f"{name}: unexpected I/O dtypes ins={ins} outs={outs}")
        non_int32_casts = [
            n.name for n in casts
            if not any(a.name == "to" and a.i == TP.INT32 for a in n.attribute)
        ]
        if len(casts) != 1 or non_int32_casts:
            raise RuntimeError(f"{name}: expected 1 INT32 Cast (ArgMax), got {[n.name for n in casts]}")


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


def convert(
    src: Path,
    dst: Path,
    *,
    keep_audio_fp32: bool = KEEP_AUDIO_FP32,
    force_fp16_initializers: bool | None = None,
    op_block_list: Sequence[str] | None = None,
) -> None:
    from onnxruntime.transformers.onnx_model import OnnxModel

    src = src.resolve()
    dst = dst.resolve()
    if src == dst:
        raise ValueError("dst must differ from src (the Q8F32 graphs are kept)")
    dst.parent.mkdir(parents=True, exist_ok=True)
    stage_dir = Path(tempfile.mkdtemp(prefix=f".{dst.name}_stage_", dir=str(dst.parent)))
    try:
        cfg = OptimizerConfig(original_folder_path=str(src), optimized_folder_path=str(stage_dir), model_plans={})
        use_force_inits = cfg.f16_force_initializers if force_fp16_initializers is None else force_fp16_initializers
        use_op_block = list(DEFAULT_F16_OP_BLOCK_LIST if op_block_list is None else op_block_list)
        for name in MODELS:
            model = onnx.load(str(src / f"{name}.onnx"))
            for i, n in enumerate(model.graph.node):
                if not n.name:
                    n.name = f"/{n.op_type}_unnamed_{i}"
            rw = Rewriter(model)
            stats = {
                "fbank_scale": rw.fbank_scale(),
                "softplus": rw.softplus(),
                "reduce_l2": rw.reduce_l2(),
                "conv->matmul": rw.multiplier_convs(),
            }
            rw.prune_initializers()
            keep_io = ["audio"] if (keep_audio_fp32 and name == "X_ASR_Encoder") else []
            wrapped = OnnxModel(model)
            wrapped.convert_float_to_float16(
                keep_io_types=keep_io,
                force_fp16_initializers=use_force_inits,
                use_symbolic_shape_infer=cfg.shape_infer,
                max_finite_val=cfg.f16_max_finite_val,
                min_positive_val=cfg.f16_min_positive_val,
                op_block_list=use_op_block,
                node_block_list=None,
            )
            removed = remove_redundant_casts(wrapped.model)
            wrapped.topological_sort()
            out = wrapped.model
            _apply_exact_f16_initializers(out, rw.exact_f16_inits)
            _verify_q8f16_graph(name, out, keep_audio_fp32=keep_audio_fp32)
            casts = [n.name for n in out.graph.node if n.op_type == "Cast"]
            io = {v.name: TP.DataType.Name(v.type.tensor_type.elem_type) for v in list(out.graph.input) + list(out.graph.output)}
            f32_inits = sum(i.data_type == TP.FLOAT for i in out.graph.initializer)
            onnx.save(out, str(stage_dir / f"{name}.onnx"))
            dtypes = sorted({d for d in io.values()})
            print(f"{name}: rewrites {stats}, Cast {len(casts)} {casts}, "
                  f"redundant removed {removed}, f32 initializers {f32_inits}, io dtypes {dtypes}"
                  + (f" (audio {io['audio']}, encoder_out {io['encoder_out']})" if name == "X_ASR_Encoder" else ""))
        for f in COPY:
            shutil.copy2(src / f, stage_dir / f)
        storage = consolidate_optimized_model_weights(str(stage_dir), "X_ASR_SharedInitializers.onnx")
        _atomic_replace_dir(stage_dir, dst)
        print(f"Consolidated {storage['unique_data_ranges']} unique shared range(s) -> {dst}")
    except BaseException:
        shutil.rmtree(stage_dir, ignore_errors=True)
        raise


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--src", type=Path, default=_SCRIPT_DIR / "X_ASR_Optimized")
    p.add_argument("--dst", type=Path, default=_SCRIPT_DIR / "X_ASR_Optimized_Q8F16")
    p.add_argument(
        "--keep-audio-fp32",
        action=argparse.BooleanOptionalAction,
        default=KEEP_AUDIO_FP32,
        help="Keep encoder 'audio' input as FLOAT32 with a single hoisted entry Cast (default: pure FLOAT16).",
    )
    a = p.parse_args()
    if a.src.resolve() == a.dst.resolve():
        raise SystemExit("--dst must differ from --src (the Q8F32 graphs are kept)")
    convert(a.src.resolve(), a.dst.resolve(), keep_audio_fp32=a.keep_audio_fp32)


if __name__ == "__main__":
    main()
