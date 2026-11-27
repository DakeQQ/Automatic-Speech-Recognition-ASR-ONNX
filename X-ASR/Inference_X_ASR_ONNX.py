import argparse
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime
from pydub import AudioSegment


_SCRIPT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPT_DIR.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
from Example_Audio import model_audio_paths
from ORT_IO import (
    filled_for,
    is_dynamic_dim,
    load_special_token_ids,
    metadata_by_name,
    numpy_dtype,
    resolve_shape,
)


# ============================================================================================
#                                       User configuration
# ============================================================================================
# IMPORTANT: CLI options are intentionally limited to model/vocabulary paths.
# Edit this section for demo, audio, streaming display, and ONNX Runtime behavior.
# The default tokens.txt is bundled inside the ONNX folder, so no path override is
# normally needed and inference remains stand-alone.

DEFAULT_ONNX_FOLDER = _SCRIPT_DIR / "X_ASR_Optimized_Q8F16"
TEST_AUDIO    = model_audio_paths("x_asr")
PRINT_STREAMING_PARTIALS = True         # Demo mode: print one partial line after every encoded chunk.

# ONNX Runtime settings (aligned with ONNX_MODEL_ADAPTATION_AND_REPRODUCTION_GUIDE.md §5.2–5.3)
USE_NORMALISE_AUDIO = False             # Apply RMS loudness normalisation before feeding the model. The reference X-ASR pipeline keeps the decoded waveform amplitude unchanged.
ORT_LOG       = False                   # Verbose ORT logging (False = fastest).
ALLOW_SPINNING = False                  # Non-spinning shared performance workers (Guide §5.3 SessionPolicy::XASR).
MAX_THREADS   = 2                       # Intra-op threads (inter-op stays 1 under ORT_SEQUENTIAL); 0 lets ORT choose automatically.
DEVICE_ID     = 0
ORT_Accelerate_Providers = []           # e.g. ['CUDAExecutionProvider'] / ['OpenVINOExecutionProvider'] / ['DmlExecutionProvider']
# Guide §5.3 (kCpuDisabledNchwcOnly): disable NchwcTransformer only so MatmulTransposeFusion,
# MatMulAddFusion, and ConvAddActivationFusion remain active on X_ASR_Encoder.
CPU_DISABLE_NCHWC = True
CPU_EXTRA_DISABLED_OPTIMIZERS = []


def _resolve_default_onnx_folder() -> Path:
    if DEFAULT_ONNX_FOLDER.is_dir():
        return DEFAULT_ONNX_FOLDER
    for fallback in (_SCRIPT_DIR / "X_ASR_Optimized", _SCRIPT_DIR / "X_ASR_ONNX"):
        if fallback.is_dir():
            return fallback
    return DEFAULT_ONNX_FOLDER


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Run X-ASR ONNX inference.")
    parser.add_argument(
        "--onnx-folder",
        "--model-folder",
        dest="onnx_folder",
        type=Path,
        default=None,
        help="Folder containing ONNX graphs, for example X_ASR_Optimized_Q8F16, X_ASR_Optimized, or X_ASR_ONNX.",
    )
    parser.add_argument(
        "--vocab-path",
        "--tokenizer-path",
        dest="vocab_path",
        type=Path,
        default=None,
        help="Optional tokens.txt path; defaults to tokens.txt in the model folder.",
    )
    return parser.parse_args(argv)


# ============================================================================================
#                    ONNX Runtime session / provider / device setup
# ============================================================================================
def _build_metadata_session_opts():
    so = onnxruntime.SessionOptions()
    so.log_severity_level = 0 if ORT_LOG else 4
    so.inter_op_num_threads = 1
    so.intra_op_num_threads = 1
    so.enable_cpu_mem_arena = False
    so.execution_mode = onnxruntime.ExecutionMode.ORT_SEQUENTIAL
    so.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_DISABLE_ALL
    return so


def _build_session_opts():
    so = onnxruntime.SessionOptions()
    so.log_severity_level = 0 if ORT_LOG else 4
    so.log_verbosity_level = 4
    so.inter_op_num_threads = 1
    so.intra_op_num_threads = MAX_THREADS
    so.enable_cpu_mem_arena = True
    so.execution_mode = onnxruntime.ExecutionMode.ORT_SEQUENTIAL
    so.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_ENABLE_ALL
    spin = "1" if ALLOW_SPINNING else "0"
    for k, v in {
        "session.set_denormal_as_zero": "1",
        "session.intra_op.allow_spinning": spin,
        "session.inter_op.allow_spinning": "0",
        "session.enable_quant_qdq_cleanup": "1",
        "session.qdq_matmulnbits_accuracy_level": "4",
        "session.use_device_allocator_for_initializers": "1",
        "session.graph_optimizations_loop_level": "2",
        "optimization.enable_gelu_approximation": "1",
        "optimization.minimal_build_optimizations": "",
        "optimization.enable_cast_chain_elimination": "1",
    }.items():
        so.add_session_config_entry(k, v)
    return so


def _resolve_provider():
    if "OpenVINOExecutionProvider" in ORT_Accelerate_Providers:
        opts = [{
            "device_type":              "CPU",
            "precision":                "ACCURACY",
            "num_of_threads":           MAX_THREADS if MAX_THREADS else 8,
            "num_streams":              1,
            "enable_opencl_throttling": False,
            "enable_qdq_optimizer":     False,
            "disable_dynamic_shapes":   False,
        }]
        return "cpu", opts
    if "CUDAExecutionProvider" in ORT_Accelerate_Providers:
        opts = [{
            "device_id":                        DEVICE_ID,
            "gpu_mem_limit":                    24 * (1024 ** 3),
            "arena_extend_strategy":            "kNextPowerOfTwo",
            "cudnn_conv_algo_search":           "EXHAUSTIVE",
            "sdpa_kernel":                      "2",
            "use_tf32":                         "1",
            "fuse_conv_bias":                   "0",
            "cudnn_conv_use_max_workspace":     "1",
            "cudnn_conv1d_pad_to_nc1d":         "0",
            "tunable_op_enable":                "0",
            "tunable_op_tuning_enable":         "0",
            "tunable_op_max_tuning_duration_ms": 10,
            "do_copy_in_default_stream":        "0",
            "enable_cuda_graph":                "0",
            "prefer_nhwc":                      "0",
            "enable_skip_layer_norm_strict_mode": "0",
            "use_ep_level_unified_stream":      "0",
        }]
        return "cuda", opts
    if "DmlExecutionProvider" in ORT_Accelerate_Providers:
        opts = [{
            "device_id":                  DEVICE_ID,
            "performance_preference":     "high_performance",
            "device_filter":              "gpu",
            "disable_metacommands":       "false",
            "enable_graph_capture":       "false",
            "enable_graph_serialization": "false",
        }]
        return "dml", opts
    return "cpu", None


_META_SESS_OPTS = _build_metadata_session_opts()
_SESS_OPTS = _build_session_opts()
_DEVICE_STR, _PROVIDER_OPTS = _resolve_provider()
_CPU_EP_ONLY = not ORT_Accelerate_Providers or set(ORT_Accelerate_Providers) == {"CPUExecutionProvider"}
_CPU_DISABLED_OPT = []
if _CPU_EP_ONLY and CPU_DISABLE_NCHWC:
    _CPU_DISABLED_OPT.append("NchwcTransformer")
if _CPU_EP_ONLY:
    _CPU_DISABLED_OPT.extend(CPU_EXTRA_DISABLED_OPTIMIZERS)
_CPU_DISABLED_OPT = _CPU_DISABLED_OPT or None
_RUN_OPTS = onnxruntime.RunOptions()
_RUN_OPTS.log_severity_level = 0 if ORT_LOG else 4
_RUN_OPTS.add_run_config_entry(
    "disable_synchronize_execution_providers",
    "1" if (_CPU_EP_ONLY and MAX_THREADS == 1) else "0",
)


def _make_session(path, *, sess_options=_SESS_OPTS, disabled_optimizers=_CPU_DISABLED_OPT):
    # Load each X-ASR session via ORT's native external-data loader (never attach
    # X_ASR_SharedInitializers.onnx via AddInitializer; Guide §5.2).
    return onnxruntime.InferenceSession(
        path,
        sess_options=sess_options,
        providers=ORT_Accelerate_Providers or ["CPUExecutionProvider"],
        provider_options=_PROVIDER_OPTS,
        disabled_optimizers=disabled_optimizers,
    )


def _ort_from(arr):
    return onnxruntime.OrtValue.ortvalue_from_numpy(np.ascontiguousarray(arr), _DEVICE_STR, DEVICE_ID)


def _dynamic_batch_axes(value_meta):
    axes = {axis: 1 for axis, dim in enumerate(value_meta.shape) if is_dynamic_dim(dim)}
    return axes or None


def _resolve_batch_one(value_meta):
    return resolve_shape(value_meta, axes=_dynamic_batch_axes(value_meta))


def _filled_batch_one(value_meta, fill_value=0):
    return filled_for(value_meta, fill_value, axes=_dynamic_batch_axes(value_meta))


def _run(session, binding):
    session.run_with_iobinding(binding, run_options=_RUN_OPTS)


# ============================================================================================
#            kaldi snip_edges=False reflection padding (so the in-graph Conv1d fbank,
#            which frames like snip_edges=True, reproduces the training global fbank)
# ============================================================================================
def snip_edges_false_pad(
    waveform_1d: np.ndarray,
    window_length: int,
    hop_length: int,
    tail_padding_samples: int = 0,
):
    """(num_samples,) waveform -> (padded_waveform, num_frames). Optionally appends
    `tail_padding_samples` zeros and reflection-pads in one allocation, matching Kaldi /
    torchaudio snip_edges=False."""
    wav = np.ascontiguousarray(waveform_1d)
    n_raw = wav.shape[0]
    tail_pad = max(0, int(tail_padding_samples))
    n = n_raw + tail_pad
    num_frames = (n + hop_length // 2) // hop_length
    pad = window_length // 2 - hop_length // 2
    if n == 0:
        return np.zeros(max(0, pad) + window_length, dtype=wav.dtype), 0
    if pad > 0:
        out = np.empty(pad + n + window_length, dtype=wav.dtype)
        body_end = pad + n
        if n_raw > 0:
            out[pad:pad + n_raw] = wav
        if tail_pad > 0:
            out[pad + n_raw:body_end] = 0
        if n >= pad:
            out[:pad] = out[pad:pad + pad][::-1]
        else:
            out[pad - n:pad] = out[pad:body_end][::-1]
            out[:pad - n] = out[pad - n]
        tail_len = min(window_length, n)
        out[body_end:body_end + tail_len] = out[body_end - tail_len:body_end][::-1]
        if tail_len < window_length:
            out[body_end + tail_len:] = out[body_end + tail_len - 1]
        return out, num_frames
    skip = -pad
    eff_n = max(0, n - skip)
    if eff_n == 0:
        return np.zeros(window_length, dtype=wav.dtype), num_frames
    out = np.empty(eff_n + window_length, dtype=wav.dtype)
    if skip < n_raw:
        kept = n_raw - skip
        out[:kept] = wav[skip:]
        if tail_pad > 0:
            out[kept:eff_n] = 0
    else:
        out[:eff_n] = 0
    tail_len = min(window_length, eff_n)
    out[eff_n:eff_n + tail_len] = out[eff_n - tail_len:eff_n][::-1]
    if tail_len < window_length:
        out[eff_n + tail_len:] = out[eff_n + tail_len - 1]
    return out, num_frames


def load_tokens(path):
    table = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            parts = line.split()
            if len(parts) == 2:
                table[int(parts[1])] = parts[0]
            elif len(parts) == 1:
                table[len(table)] = parts[0]
    return table


# ============================================================================================
#          Zero-copy IOBinding streaming inference (2-bank encoder state ping-pong +
#          pre-bound dynamic-T batched joiner with decoder feedback, zero per-chunk copies)
# ============================================================================================
class XasrStreamingRunner:
    def __init__(self, model_folder: str | Path | None = None):
        folder = (
            Path(model_folder).expanduser().resolve()
            if model_folder is not None
            else _resolve_default_onnx_folder().resolve()
        )
        self.model_folder = folder
        self.meta = _make_session(
            str(folder / "ASR_Metadata.onnx"),
            sess_options=_META_SESS_OPTS,
            disabled_optimizers=None,
        )
        self.enc = _make_session(str(folder / "X_ASR_Encoder.onnx"))
        self.dec = _make_session(str(folder / "X_ASR_Decoder.onnx"))
        self.joi = _make_session(str(folder / "X_ASR_Joiner.onnx"))
        enc_input_meta = self.enc.get_inputs()
        enc_output_meta = self.enc.get_outputs()
        dec_input_meta = self.dec.get_inputs()
        dec_output_meta = self.dec.get_outputs()
        joi_input_meta = self.joi.get_inputs()
        joi_output_meta = self.joi.get_outputs()
        enc_inputs = metadata_by_name(enc_input_meta)
        enc_outputs = metadata_by_name(enc_output_meta)
        dec_inputs = metadata_by_name(dec_input_meta)
        dec_outputs = metadata_by_name(dec_output_meta)
        joi_inputs = metadata_by_name(joi_input_meta)
        joi_outputs = metadata_by_name(joi_output_meta)
        self.enc_in_audio = enc_input_meta[0].name
        self.enc_out_name = enc_output_meta[0].name
        self.joi_in = [value.name for value in joi_input_meta]
        # ---- self-configure from ONNX metadata + tensor shapes (nothing to keep in sync with export) ----
        model_meta = self.meta.get_modelmeta().custom_metadata_map or {}
        special_token_ids = load_special_token_ids(model_meta)

        # Dynamically pair every non-audio encoder input with its new_<name> output (Guide §5.2).
        self._state_input_meta = [meta for meta in enc_input_meta if meta.name != "audio"]
        self._state_output_meta = []
        for in_meta in self._state_input_meta:
            out_name = f"new_{in_meta.name}"
            if out_name not in enc_outputs:
                raise RuntimeError(f"Encoder missing paired state output {out_name!r} for input {in_meta.name!r}")
            out_meta = enc_outputs[out_name]
            if _resolve_batch_one(out_meta) != _resolve_batch_one(in_meta) or out_meta.type != in_meta.type:
                raise RuntimeError(
                    f"Encoder state mismatch for {in_meta.name!r}: "
                    f"in={in_meta.type}{in_meta.shape} vs out={out_meta.type}{out_meta.shape}"
                )
            self._state_output_meta.append(out_meta)
        self.n_states = len(self._state_input_meta)

        audio_in = enc_inputs["audio"]
        self.sample_rate = int(model_meta["sample_rate"])
        self.audio_pcm_scale = int(model_meta["audio_pcm_scale"])
        self.window_length = int(model_meta["window_length"])
        self.hop_length = int(model_meta["hop_length"])
        self.stream_stride_samples = int(model_meta["stream_stride_samples"])
        self.tail_padding_samples = int(model_meta["tail_padding_samples"])
        self.inv_sample_rate = 1.0 / self.sample_rate
        audio_shape = _resolve_batch_one(audio_in)
        self.audio_chunk = audio_shape[2]                         # waveform samples per chunk (10000 @ 480ms)
        self.audio_np_dtype = numpy_dtype(audio_in)               # ONNX audio dtype: int16 / float32 / float16
        self.input_audio_is_int16 = self.audio_np_dtype == np.dtype(np.int16)
        self.T = (self.audio_chunk - self.window_length) // self.hop_length + 1
        enc_out_meta = enc_outputs["encoder_out"]
        enc_out_shape = _resolve_batch_one(enc_out_meta)
        # The public encoder output is already output-downsampled; its static time
        # dimension is the exact number of transducer frames emitted per chunk.
        self.frame_advance = enc_out_shape[1]
        self.stride_frames = self.stream_stride_samples // self.hop_length
        self.chunk_ms = int(round(self.stream_stride_samples * 1000 / self.sample_rate))
        dec_in_meta = dec_inputs["y"]
        dec_out_meta = dec_outputs["decoder_out"]
        joi_enc_meta = joi_inputs["encoder_out"]
        joi_out_meta = joi_outputs["max_token_id"]
        dec_in_shape = _resolve_batch_one(dec_in_meta)
        joi_enc_shape = _resolve_batch_one(joi_enc_meta)
        self.context_size = dec_in_shape[1]
        self.joiner_dim = joi_enc_shape[1]
        self._joiner_dynamic_t = is_dynamic_dim(joi_enc_meta.shape[0])
        self.blank_id = special_token_ids["blank"]
        self.sos_eos_id = special_token_ids["sos_eos"]
        self.unknown_id = special_token_ids["unknown"]
        self.decoder_start_id = special_token_ids["decoder_start"]
        print(
            f"\nModel metadata: {len(model_meta)} keys "
            f"(sample_rate={self.sample_rate}, chunk_ms={self.chunk_ms}, "
            f"window/hop={self.window_length}/{self.hop_length}, "
            f"decode_chunk_len={self.frame_advance}, blank_id={self.blank_id})."
        )
        # ---- pre-allocate every buffer once (keep strong NumPy owners for CPU IOBinding views) ----
        self._x_np = _filled_batch_one(audio_in)
        self._x = _ort_from(self._x_np)
        self._state_banks_np = [
            [_filled_batch_one(meta) for meta in self._state_input_meta]
            for _ in range(2)
        ]
        self._state_banks = [
            [_ort_from(arr) for arr in bank]
            for bank in self._state_banks_np
        ]
        self._bank = 0
        self._enc_out_np = _filled_batch_one(enc_out_meta)
        self._enc_out = _ort_from(self._enc_out_np)
        # decoder / joiner shared buffers
        self._y_np = _filled_batch_one(dec_in_meta)
        self._y = _ort_from(self._y_np)
        self._decoder_out_np = _filled_batch_one(dec_out_meta)
        self._decoder_out = _ort_from(self._decoder_out_np)
        self.dec_in = dec_in_meta.name
        self.dec_out = dec_out_meta.name
        self.joi_out = joi_out_meta.name
        self.dec_bind = self.dec.io_binding()
        # ---- bind 2 ping-pong encoder IO bindings ONCE (zero state copies per chunk) ----
        self._enc_binds = [self._build_enc_binding(0, 1), self._build_enc_binding(1, 0)]
        # Decoder: context ids in; decoder_out is written straight into the joiner's
        # decoder_out buffer, so there is no device->host->device hop between decoder and joiner.
        self.dec_bind.bind_ortvalue_input(self.dec_in, self._y)
        self.dec_bind.bind_ortvalue_output(self.dec_out, self._decoder_out)
        # Joiner: on CPU with dynamic-T joiner, pre-bind all `frame_advance` slice views ONCE
        # so greedy decoding executes with zero per-frame copies and zero rebinding.
        self._tok_ids_np = np.zeros(self.frame_advance, dtype=numpy_dtype(joi_out_meta))
        self._joi_binds = None
        self._joi_slice_owners = None
        self._joi_dyn_bind = None
        if _DEVICE_STR == "cpu" and self._joiner_dynamic_t:
            self._joi_binds = []
            self._joi_slice_owners = []
            for pos in range(self.frame_advance):
                enc_view = self._enc_out_np[0, pos:]
                tok_view = self._tok_ids_np[pos:]
                enc_ov = onnxruntime.OrtValue.ortvalue_from_numpy(enc_view, "cpu", DEVICE_ID)
                tok_ov = onnxruntime.OrtValue.ortvalue_from_numpy(tok_view, "cpu", DEVICE_ID)
                b = self.joi.io_binding()
                b.bind_ortvalue_input(self.joi_in[0], enc_ov)
                b.bind_ortvalue_input(self.joi_in[1], self._decoder_out)
                b.bind_ortvalue_output(self.joi_out, tok_ov)
                self._joi_binds.append(b)
                self._joi_slice_owners.append((enc_view, tok_view, enc_ov, tok_ov))
        elif self._joiner_dynamic_t:
            # Non-CPU dynamic-T: reuse one IoBinding with decoder_out pre-bound; output is
            # re-bound per run because T shrinks after each emitted token.
            self._joi_dyn_bind = self.joi.io_binding()
            self._joi_dyn_bind.bind_ortvalue_input(self.joi_in[1], self._decoder_out)
        else:
            self._joi_e_np = _filled_batch_one(joi_enc_meta)
            self._joi_e = _ort_from(self._joi_e_np)
            self._tok_id_np = _filled_batch_one(joi_out_meta)
            self._tok_id = _ort_from(self._tok_id_np)
            self.joi_bind = self.joi.io_binding()
            self.joi_bind.bind_ortvalue_input(self.joi_in[0], self._joi_e)
            self.joi_bind.bind_ortvalue_input(self.joi_in[1], self._decoder_out)
            self.joi_bind.bind_ortvalue_output(self.joi_out, self._tok_id)

    def _build_enc_binding(self, src_bank: int, dst_bank: int):
        b = self.enc.io_binding()
        b.bind_ortvalue_input(self.enc_in_audio, self._x)
        b.bind_ortvalue_output(self.enc_out_name, self._enc_out)
        for index in range(self.n_states):
            b.bind_ortvalue_input(
                self._state_input_meta[index].name,
                self._state_banks[src_bank][index],
            )
            b.bind_ortvalue_output(
                self._state_output_meta[index].name,
                self._state_banks[dst_bank][index],
            )
        return b

    def prepare_audio_input(self, audio_pcm: np.ndarray, target_rms: float = 4096.0) -> np.ndarray:
        """Convert int16 PCM (or already-normalised float audio) into the model's exact audio dtype.
          * int16 input: raw PCM (the encoder graph divides by 32768 internally).
          * float32/float16 input: finite, [-1, 1]-clipped audio normalised by 1 / audio_pcm_scale."""
        is_int = np.issubdtype(audio_pcm.dtype, np.integer)
        if audio_pcm.size == 0:
            return np.empty(0, dtype=self.audio_np_dtype)
        if is_int and not USE_NORMALISE_AUDIO and self.input_audio_is_int16:
            if audio_pcm.dtype == np.int16:
                return np.ascontiguousarray(audio_pcm)
            return np.ascontiguousarray(np.clip(audio_pcm, -32768, 32767), dtype=self.audio_np_dtype)
        # Always own a fresh float32 work buffer so caller-owned arrays are never mutated.
        audio = np.array(audio_pcm, dtype=np.float32, copy=True)
        if not is_int:
            audio[~np.isfinite(audio)] = 0.0
            np.clip(audio, -1.0, 1.0, out=audio)
            if self.input_audio_is_int16:
                audio *= np.float32(self.audio_pcm_scale)
                np.clip(audio, -32768.0, 32767.0, out=audio)
        elif audio_pcm.dtype != np.int16:
            np.clip(audio, -32768.0, 32767.0, out=audio)
        if USE_NORMALISE_AUDIO:
            rms = float(np.sqrt(np.mean(audio.astype(np.float64) ** 2)))
            if rms > 0.0:
                scale = (target_rms if (is_int or self.input_audio_is_int16) else target_rms / self.audio_pcm_scale)
                audio *= np.float32(scale / (rms + 1e-7))
                if is_int or self.input_audio_is_int16:
                    np.clip(audio, -32768.0, 32767.0, out=audio)
        if self.input_audio_is_int16:
            return np.ascontiguousarray(audio, dtype=self.audio_np_dtype)
        if is_int:
            audio *= np.float32(1.0 / self.audio_pcm_scale)
        if USE_NORMALISE_AUDIO:
            np.clip(audio, -1.0, 1.0, out=audio)
        return np.ascontiguousarray(audio, dtype=self.audio_np_dtype)

    def reset(self):
        self._bank = 0
        if _DEVICE_STR == "cpu":
            for arr in self._state_banks_np[0]:
                arr.fill(0)
        else:
            for ov, arr in zip(self._state_banks[0], self._state_banks_np[0]):
                arr.fill(0)
                ov.update_inplace(arr)

    def _run_decoder(self, hyp):
        # Refresh the predictor context; decoder_out is written into the shared buffer (bound once in
        # __init__), so the joiner reads it with no device->host->device round-trip.
        self._y_np[0] = hyp[-self.context_size:]
        if _DEVICE_STR != "cpu":
            self._y.update_inplace(self._y_np)
        _run(self.dec, self.dec_bind)

    def encode_chunk(self, audio_chunk: np.ndarray) -> np.ndarray:
        """audio_chunk: (audio_chunk_samples,) waveform in the model's audio dtype. In-graph
        fbank + 2-bank sliding-cache ping-pong, returns encoder_out (T', 512)."""
        np.copyto(self._x_np[0, 0], audio_chunk)
        if _DEVICE_STR != "cpu":
            self._x.update_inplace(self._x_np)
        _run(self.enc, self._enc_binds[self._bank])
        self._bank ^= 1
        return self._enc_out_np[0] if _DEVICE_STR == "cpu" else self._enc_out.numpy()[0]

    def _greedy_cpu_block(self, encoder_block: np.ndarray, hyp):
        total = encoder_block.shape[0]
        is_inplace_head = (
            encoder_block.ctypes.data == self._enc_out_np.ctypes.data
            and encoder_block.dtype == self._enc_out_np.dtype
            and encoder_block.strides == self._enc_out_np.strides[1:]
        )
        if not is_inplace_head:
            np.copyto(self._enc_out_np[0, :total], encoder_block)
        pos = 0
        while pos < total:
            _run(self.joi, self._joi_binds[pos])
            emitted = np.flatnonzero(self._tok_ids_np[pos:total] != self.blank_id)
            if emitted.size == 0:
                break
            pos += int(emitted[0])
            hyp.append(int(self._tok_ids_np[pos]))
            self._run_decoder(hyp)
            pos += 1
        return hyp

    def greedy(self, encoder_out: np.ndarray, hyp):
        """Advance greedy transducer decoding over the frames of one encoder chunk.
        On CPU with a dynamic-T joiner, one pre-bound run scores all remaining frames [pos:]
        and only re-runs after each emitted non-blank symbol (zero rebinding, zero frame copies)."""
        total = encoder_out.shape[0]
        if total == 0:
            return hyp
        if self._joi_binds is not None:
            if total <= self.frame_advance:
                return self._greedy_cpu_block(encoder_out, hyp)
            for offset in range(0, total, self.frame_advance):
                self._greedy_cpu_block(encoder_out[offset:offset + self.frame_advance], hyp)
            return hyp
        if self._joiner_dynamic_t:
            b = self._joi_dyn_bind
            pos = 0
            while pos < total:
                b.bind_ortvalue_input(self.joi_in[0], _ort_from(encoder_out[pos:]))
                b.bind_output(self.joi_out, _DEVICE_STR, DEVICE_ID)
                _run(self.joi, b)
                ids = b.copy_outputs_to_cpu()[0]
                emitted = np.flatnonzero(ids != self.blank_id)
                if emitted.size == 0:
                    break
                offset = int(emitted[0])
                hyp.append(int(ids[offset]))
                self._run_decoder(hyp)
                pos += offset + 1
            return hyp
        for t in range(total):
            np.copyto(self._joi_e_np[0], encoder_out[t])
            if _DEVICE_STR != "cpu":
                self._joi_e.update_inplace(self._joi_e_np)
            _run(self.joi, self.joi_bind)
            y = int(self._tok_id_np.flat[0] if _DEVICE_STR == "cpu" else self._tok_id.numpy().flat[0])
            if y != self.blank_id:
                hyp.append(y)
                self._run_decoder(hyp)
        return hyp

    def transcribe_stream(self, waveform_1d: np.ndarray, token_table):
        # waveform_1d: raw int16 PCM or [-1, 1] float, matching the model's audio dtype. Append
        # tail zeros and reflection-pad like Kaldi snip_edges=False in a single allocation, then
        # slide raw-audio windows so the encoder's in-graph Conv1d fbank reproduces the training
        # global fbank frame-for-frame. Yields a visible partial after each chunk.
        padded, num_frames = snip_edges_false_pad(
            waveform_1d,
            self.window_length,
            self.hop_length,
            tail_padding_samples=self.tail_padding_samples,
        )
        self.reset()
        hyp = [self.decoder_start_id] * (self.context_size - 1) + [self.blank_id]
        self._run_decoder(hyp)                                 # initialize the decoder output buffer
        decoded = len(hyp)
        partial_text = ""
        pending_ws = ""
        frame_pos = 0                                           # current frame index into the global fbank
        chunk_index = 0
        while num_frames - frame_pos >= self.T:
            start = frame_pos * self.hop_length
            encoder_out = self.encode_chunk(padded[start:start + self.audio_chunk])
            frame_pos += self.stride_frames
            hyp = self.greedy(encoder_out, hyp)
            if decoded < len(hyp):
                delta = "".join(token_table.get(i, "") for i in hyp[decoded:]).replace("\u2581", " ")
                decoded = len(hyp)
                if not partial_text:
                    delta = delta.lstrip()
                if delta:
                    stripped = delta.rstrip()
                    if stripped:
                        partial_text = f"{partial_text}{pending_ws}{stripped}" if partial_text else stripped
                        pending_ws = delta[len(stripped):]
                    else:
                        pending_ws += delta
            chunk_index += 1
            yield chunk_index, frame_pos * self.hop_length * self.inv_sample_rate, partial_text

    def transcribe(self, waveform_1d: np.ndarray, token_table) -> str:
        text = ""
        for _, _, text in self.transcribe_stream(waveform_1d, token_table):
            pass
        return text


# ============================================================================================
#                                            main
# ============================================================================================
def main(argv=None):
    args = _parse_args(argv)
    onnx_folder = (
        args.onnx_folder.expanduser().resolve()
        if args.onnx_folder is not None
        else _resolve_default_onnx_folder().resolve()
    )
    vocab_path = (
        args.vocab_path.expanduser().resolve()
        if args.vocab_path is not None
        else onnx_folder / "tokens.txt"
    )
    print("\n===== X-ASR ONNX inference =====")
    print(f"Loading models from {onnx_folder} with zero-copy IOBinding runtime ...")
    runner = XasrStreamingRunner(onnx_folder)
    token_table = load_tokens(str(vocab_path))
    print(f"Providers: {runner.enc.get_providers()}  |  audio_chunk={runner.audio_chunk}  T={runner.T}  states={runner.n_states}")
    print(f"Auto-detected from ONNX: audio_dtype={np.dtype(runner.audio_np_dtype).name}  frame_advance={runner.frame_advance}  "
          f"context_size={runner.context_size}  joiner_dim={runner.joiner_dim}  blank_id={runner.blank_id}")

    for test in TEST_AUDIO:
        print("----------------------------------------------------------------------------------------------------------")
        print(f"\nTest Input Audio: {test}")
        seg = AudioSegment.from_file(test).set_channels(1).set_frame_rate(runner.sample_rate)
        audio_pcm = np.array(seg.get_array_of_samples(), dtype=np.int16)
        wav = runner.prepare_audio_input(audio_pcm)
        start_time = time.perf_counter()
        text = ""
        if PRINT_STREAMING_PARTIALS:
            print("\nStreaming partials:")
        for chunk_index, audio_seconds, partial in runner.transcribe_stream(wav, token_table):
            text = partial
            if PRINT_STREAMING_PARTIALS:
                print(f"[chunk {chunk_index:04d} | audio {audio_seconds:6.2f}s] {partial or '<blank>'}", flush=True)
        elapsed = time.perf_counter() - start_time
        duration = len(wav) / runner.sample_rate
        real_time_factor = elapsed / duration if duration > 0 else 0.0
        print(f"\nFinal ASR Result:\n{text}\n\nRTF: {real_time_factor:.4f}\n")
        print("----------------------------------------------------------------------------------------------------------")


if __name__ == "__main__":
    main()
