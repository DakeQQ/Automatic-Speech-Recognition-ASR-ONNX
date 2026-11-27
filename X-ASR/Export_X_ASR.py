import gc
import json
import math
import shutil
import subprocess
import sys
import types
from contextlib import contextmanager
from pathlib import Path

import onnx
from onnx import numpy_helper
import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================================================
#                                       User configuration
# ============================================================================================
# Directory of the icefall Zipformer recipe that holds the pure-torch model modules
# (zipformer.py, scaling.py, subsampling.py, decoder.py, joiner.py, scaling_converter.py).
ZIPFORMER_DIR = str(Path.home() / "Downloads" / "X-ASR-main" / "X-ASR-zh-en" / "zipformer")
CHECKPOINT    = ZIPFORMER_DIR + "/checkpoint/fintuned_with_punctuation.pt"
TOKENS_TXT    = ZIPFORMER_DIR + "/data/lang_5000_with_punctuation/tokens.txt"
WEIGHT_KEY    = "model_avg"         # Which weight tensor set to export: "model_avg" (icefall's averaged weights, recommended) or "model".


DYNAMIC_AXES  = False               # Dynamic batch N (streaming still runs batch 1).
CHUNK_MS      = 480                 # Streaming chunk latency in ms; picks the (chunk_size, left_context_frames) pair below.
SAMPLE_RATE   = 16000               # Model parameter, do not edit.
INPUT_AUDIO_DTYPE = "F32"           # ONNX audio input dtype: "INT16", "F32", or "F16". Must match export. "INT16" feeds raw PCM (÷32768 in-graph); "F32"/"F16" feed audio pre-normalised to [-1, 1].
OPSET         = 20

NFFT          = 512                 # kaldi rounds the 400-sample (25 ms) frame up to the next power of two before the FFT.
FEATURE_DIM   = 80                  # kaldi fbank mel bins, do not edit.
WINDOW_LENGTH = 400                 # kaldi frame length (25 ms @ 16 kHz), do not edit.
HOP_LENGTH    = 160                 # kaldi frame shift (10 ms @ 16 kHz), do not edit.
PRE_EMPHASIS  = 0.97                # kaldi pre-emphasis coefficient, do not edit.

onnx_folder = Path(__file__).resolve().parent / "X_ASR_ONNX"
onnx_model_Metadata = str(onnx_folder / "ASR_Metadata.onnx")
onnx_encoder = str(onnx_folder / "X_ASR_Encoder.onnx")
onnx_decoder = str(onnx_folder / "X_ASR_Decoder.onnx")
onnx_joiner = str(onnx_folder / "X_ASR_Joiner.onnx")

_audio_torch_dtype = {"INT16": torch.int16, "F32": torch.float32, "F16": torch.float16}[INPUT_AUDIO_DTYPE]  # export dummy / self-test dtype


# ============================================================================================
#              Standalone shims: import the pure-torch model modules without k2 / icefall
# ============================================================================================
@contextmanager
def _torch_autocast(*_a, **_k):
    # Every inference call site uses torch_autocast(enabled=False); a no-op passthrough is exact.
    yield


def _install_shims():
    _ic = types.ModuleType("icefall")
    _icu = types.ModuleType("icefall.utils")
    _icu.torch_autocast = _torch_autocast
    _ic.utils = _icu
    sys.modules.setdefault("icefall", _ic)
    sys.modules.setdefault("icefall.utils", _icu)

    def _swoosh_l(x):
        return torch.logaddexp(torch.zeros((), dtype=x.dtype, device=x.device), x - 4.0) - 0.08 * x - 0.035

    def _swoosh_r(x):
        return torch.logaddexp(torch.zeros((), dtype=x.dtype, device=x.device), x - 1.0) - 0.08 * x - 0.313261687

    _k2 = types.ModuleType("k2")
    # Exact SwooshL/R (same formulas as scaling.py's tracing branch); *_and_deriv are backward-only stubs.
    _k2.swoosh_l = _swoosh_l
    _k2.swoosh_r = _swoosh_r
    _k2.swoosh_l_forward = _swoosh_l
    _k2.swoosh_r_forward = _swoosh_r
    _k2.swoosh_l_forward_and_deriv = lambda x: (_swoosh_l(x), torch.ones_like(x))
    _k2.swoosh_r_forward_and_deriv = lambda x: (_swoosh_r(x), torch.ones_like(x))
    sys.modules.setdefault("k2", _k2)

_install_shims()
sys.path.insert(0, ZIPFORMER_DIR)

from subsampling import Conv2dSubsampling  # pyright: ignore[reportMissingImports]
from zipformer import Zipformer2  # pyright: ignore[reportMissingImports]
from decoder import Decoder  # pyright: ignore[reportMissingImports]
from joiner import Joiner  # pyright: ignore[reportMissingImports]
from scaling_converter import convert_scaled_to_non_scaled  # pyright: ignore[reportMissingImports]

# ============================================================================================
#                    Exact X-ASR-zh-en architecture (verified against the checkpoint)
# ============================================================================================
# chunk_ms -> (chunk_size @ 50Hz, left_context_frames @ 50Hz). Verified from the released onnx metadata.
CHUNK_TABLE = {160: (8, 96), 480: (24, 256), 960: (48, 256), 1920: (96, 256)}
CHUNK_SIZE, LEFT_CONTEXT_FRAMES = CHUNK_TABLE[CHUNK_MS]

ARCH = dict(
    output_downsampling_factor=2,
    downsampling_factor=(1, 2, 4, 8, 4, 2),
    num_encoder_layers=(2, 2, 4, 5, 4, 2),           # 19 layers total
    encoder_dim=(192, 256, 512, 768, 512, 256),
    encoder_unmasked_dim=(192, 192, 256, 320, 256, 192),   # training-only (no params); matches the released recipe
    query_head_dim=(32,) * 6,
    pos_head_dim=(4,) * 6,
    value_head_dim=(12,) * 6,
    pos_dim=48,
    num_heads=(4, 4, 4, 8, 4, 4),
    feedforward_dim=(512, 768, 1536, 2048, 1536, 768),     # = feed_forward1.in_proj_out * 4 // 3
    cnn_module_kernel=(31, 31, 15, 15, 15, 31),
)
VOCAB_SIZE = 5000
DECODER_DIM = 512
JOINER_DIM = 512
CONTEXT_SIZE = 2
BLANK_ID = 0
SOS_EOS_ID = 1
UNKNOWN_ID = 4015
DECODER_START_ID = -1
TAIL_PADDING_SAMPLES = int(round(0.3 * SAMPLE_RATE))
PAD_LENGTH = 7 + 2 * 3               # encoder_embed subsample (7) + ConvNeXt right pad (2*3)
NUM_LAYERS_TOTAL = sum(ARCH["num_encoder_layers"])   # 19


def build_model():
    """Construct the four sub-modules exactly as train.py.get_model does, then load the
    checkpoint's encoder_embed. / encoder. / decoder. / joiner. sub-state-dicts."""
    encoder_embed = Conv2dSubsampling(
        in_channels=FEATURE_DIM, out_channels=ARCH["encoder_dim"][0], dropout=0.0
    )
    encoder = Zipformer2(
        output_downsampling_factor=ARCH["output_downsampling_factor"],
        downsampling_factor=ARCH["downsampling_factor"],
        num_encoder_layers=ARCH["num_encoder_layers"],
        encoder_dim=ARCH["encoder_dim"],
        encoder_unmasked_dim=ARCH["encoder_unmasked_dim"],
        query_head_dim=ARCH["query_head_dim"],
        pos_head_dim=ARCH["pos_head_dim"],
        value_head_dim=ARCH["value_head_dim"],
        pos_dim=ARCH["pos_dim"],
        num_heads=ARCH["num_heads"],
        feedforward_dim=ARCH["feedforward_dim"],
        cnn_module_kernel=ARCH["cnn_module_kernel"],
        dropout=0.0,
        warmup_batches=4000.0,
        causal=True,
        chunk_size=(CHUNK_SIZE,),
        left_context_frames=(LEFT_CONTEXT_FRAMES,),
    )
    decoder = Decoder(vocab_size=VOCAB_SIZE, decoder_dim=DECODER_DIM, blank_id=BLANK_ID, context_size=CONTEXT_SIZE)
    joiner = Joiner(encoder_dim=max(ARCH["encoder_dim"]), decoder_dim=DECODER_DIM, joiner_dim=JOINER_DIM, vocab_size=VOCAB_SIZE)

    ckpt = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    sd = ckpt[WEIGHT_KEY] if WEIGHT_KEY in ckpt else ckpt.get("model", ckpt)

    def _sub(prefix):
        n = len(prefix) + 1
        return {k[n:]: v for k, v in sd.items() if k.startswith(prefix + ".")}

    encoder_embed.load_state_dict(_sub("encoder_embed"))
    encoder.load_state_dict(_sub("encoder"))
    decoder.load_state_dict(_sub("decoder"))
    joiner.load_state_dict(_sub("joiner"))
    del ckpt, sd
    gc.collect()
    return encoder_embed.eval(), encoder.eval(), decoder.eval(), joiner.eval()


# ============================================================================================
#                                 ONNX-friendly wrapper modules
# ============================================================================================
class XasrEncoder(nn.Module):
    """Zipformer2 streaming encoder + encoder_embed, with the joiner.encoder_proj FUSED so the
    output is already in joiner space. Threads the 6-per-layer sliding caches (+ ConvNeXt left
    pad + processed_lens) as flat graph inputs/outputs."""

    def __init__(self, encoder, encoder_embed, encoder_proj):
        super().__init__()
        self.encoder = encoder
        self.encoder_embed = encoder_embed
        self.encoder_proj = encoder_proj
        self.chunk_size = encoder.chunk_size[0]
        self.left_context_len = encoder.left_context_frames[0]
        self.pad_length = PAD_LENGTH
        # Pre-compute the static per-chunk frame count (no runtime shape reads).
        self.T = self.chunk_size * 2 + self.pad_length
        # One broadcast threshold replaces two Expands plus a Concat in every mask build.  A processed
        # length is never negative, so -1 encodes the all-valid current chunk exactly.
        mask_threshold = torch.cat([
            torch.arange(self.left_context_len - 1, -1, -1, dtype=torch.int64),
            torch.full((self.chunk_size,), -1, dtype=torch.int64),
        ])
        if DYNAMIC_AXES:
            mask_threshold = mask_threshold.reshape(1, 1, -1)
        self.register_buffer("_mask_threshold", mask_threshold, persistent=True)
        # Every Swoosh offset and all but one output constant are folded into adjacent biases below.
        # Keeping the remaining scalar operands as shared buffers prevents duplicate Constant nodes.
        self.register_buffer("_swoosh_slope", torch.tensor(0.08, dtype=torch.float32), persistent=True)
        self.register_buffer(
            "_swoosh_r_folded_constant",
            torch.tensor(0.313261687 + 0.08, dtype=torch.float32),
            persistent=True,
        )
        self.register_buffer("_attention_mask_value", torch.tensor(-1000.0, dtype=torch.float32), persistent=True)
        self.register_buffer("_zero_f32", torch.tensor(0.0, dtype=torch.float32), persistent=True)
        # int16 audio is raw PCM (normalised to [-1, 1] in _fbank via ÷32768); f32/f16 audio is assumed
        # pre-normalised to [-1, 1], so the in-graph division is skipped.
        self.inv_int16 = float(1.0 / 32768.0)
        self.input_audio_is_int16 = (INPUT_AUDIO_DTYPE == "INT16")
        self._build_fbank_frontend()
        # Subsampled chunk length after Conv2dSubsampling: (T - 7) // 2 - 3 (== CHUNK_SIZE). Added as a
        # constant so new_processed_lens never depends on a runtime shape read.
        self.register_buffer("_x_lens_sub", torch.tensor([(self.T - 7) // 2 - 3], dtype=torch.int64), persistent=True)
        # Fold every geometry-dependent constant of the inlined streaming encoder into reusable buffers.
        self._precompute_encoder_constants()

    def _build_fbank_frontend(self):
        # Kaldi-faithful log-Mel front-end folded into the graph (SenseVoice template). ONE Conv1d
        # kernel folds, per frame: DC-offset removal, pre-emphasis (replicate boundary), the povey
        # analysis window and the active one-sided windowed DFT bins. Kaldi's triangular mel bank has
        # NFFT // 2 (256) rows and assigns zero weight to the Nyquist bin, so dropping the dead Nyquist
        # cos/sin pair trims fbank_kernel from 514 to an aligned 512 channels with zero numerical change.
        import torchaudio.compliance.kaldi as kaldi
        self.hop_length = HOP_LENGTH
        mel_banks, _ = kaldi.get_mel_banks(FEATURE_DIM, NFFT, float(SAMPLE_RATE), 20.0, -400.0, 100.0, -500.0, 1.0)
        self.fbank_freq = int(mel_banks.shape[1])                               # active FFT bins (256)
        self.audio_chunk_samples = (self.T - 1) * HOP_LENGTH + WINDOW_LENGTH    # waveform samples per encoder chunk
        window = torch.hann_window(WINDOW_LENGTH, periodic=False, dtype=torch.float32).pow(0.85)   # kaldi 'povey' window
        freqs = torch.arange(self.fbank_freq, dtype=torch.float32).unsqueeze(1)
        samples = torch.arange(WINDOW_LENGTH, dtype=torch.float32).unsqueeze(0)
        omega = (2.0 * torch.pi / NFFT) * freqs * samples
        cos_basis = torch.cos(omega) * window
        sin_basis = -torch.sin(omega) * window

        def fold_frontend(basis):
            shifted = torch.cat([basis[:, 1:], torch.zeros_like(basis[:, :1])], dim=1)   # basis[:, n + 1], zero past the frame edge
            folded = basis - PRE_EMPHASIS * shifted                                       # pre-emphasis: pf[n] = s[n] - c * s[n - 1]
            folded[:, 0] = folded[:, 0] - PRE_EMPHASIS * basis[:, 0]                       # replicate boundary: pf[0] = (1 - c) * s[0]
            return folded - folded.mean(dim=1, keepdim=True)                              # per-frame DC removal (subtract the frame mean)

        fbank_kernel = torch.cat([fold_frontend(cos_basis), fold_frontend(sin_basis)], dim=0).unsqueeze(1)
        if self.input_audio_is_int16:
            fbank_kernel = fbank_kernel * self.inv_int16
        self.register_buffer("fbank_kernel", fbank_kernel.contiguous(), persistent=True)   # (2 * fbank_freq, 1, WINDOW_LENGTH)
        self.log_eps = float(torch.finfo(torch.float32).eps)                              # Kaldi's log floor (FLT_EPSILON)
        # Keep rank-3 (1, fbank_freq, FEATURE_DIM) so collect_quant_unsafe_nodes skips the mel filterbank.
        self.register_buffer("mel_filters", mel_banks.transpose(0, 1).unsqueeze(0).contiguous(), persistent=True)

    def _fbank(self, audio):
        # audio: (N, 1, audio_chunk_samples) waveform. INT16 raw PCM is normalised to [-1, 1] via fbank_kernel;
        # F32/F16 audio is pre-normalised to [-1, 1], and F32 skips the input Cast node completely.
        if audio.dtype != torch.float32:
            audio = audio.float()
        spectrum = torch.nn.functional.conv1d(audio, self.fbank_kernel, stride=self.hop_length)
        real_power, imag_power = torch.split(spectrum * spectrum, self.fbank_freq, dim=1)
        power = (real_power + imag_power).transpose(1, 2)                                   # (N, T, fbank_freq)
        return torch.matmul(power, self.mel_filters).clamp(min=self.log_eps).log()          # (N, T, FEATURE_DIM)

    def get_init_states(self, batch_size: int = 1):
        states = self.encoder.get_init_states(batch_size)
        states.append(self.encoder_embed.get_init_states(batch_size))
        states.append(torch.zeros(batch_size, dtype=torch.int64))
        return states

    def _precompute_encoder_constants(self):
        """Fold every geometry-dependent constant of the inlined streaming encoder into reusable buffers."""
        enc = self.encoder
        ds_factors = [int(d) for d in enc.downsampling_factor]
        dims = [int(d) for d in enc.encoder_dim]
        self._num_stacks = len(ds_factors)
        self._unique_ds = sorted({d for d in ds_factors if d > 1})
        self._stack_meta = []
        self._layer_refs = []
        self._stack_gl_offset = []
        registered_us = set()

        # Determine which stacks need to retain their high channels for _get_full_dim_output when the
        # next stack shrinks channel width, allowing one Split to replace two separate Slices.
        retain_hi = {}
        cur_full = dims[-1]
        for i in range(self._num_stacks - 2, -1, -1):
            if dims[i] > cur_full:
                retain_hi[i] = (cur_full, dims[i])
                cur_full = dims[i]
        self._full_tail_order = [i for i in range(self._num_stacks - 2, -1, -1) if i in retain_hi]

        with torch.no_grad():
            gl = 0
            for s, module in enumerate(enc.encoders):
                ds = ds_factors[s]
                is_downsampled = ds != 1
                inner = module.encoder if is_downsampled else module          # DownsampledZipformer2Encoder wraps the stack
                n_layers = inner.num_layers
                embed_dim = dims[s]
                enter_dim = dims[0] if s == 0 else dims[s - 1]
                pad_channels = max(0, embed_dim - enter_dim)
                seq = self.chunk_size // ds                                    # inner (post-downsample) chunk length
                left = self.left_context_len // ds                            # inner left-context frames
                k_len = seq + left
                seq_len2 = 2 * seq - 1 + left                                  # relative-position axis length
                saw0 = inner.layers[0].self_attn_weights
                heads, qhd, phd = saw0.num_heads, saw0.query_head_dim, saw0.pos_head_dim
                hidden = inner.layers[0].nonlin_attention.hidden_channels
                conv_left_pad = inner.layers[0].conv_module1.depthwise_conv.kernel_size // 2
                # Constant relative-position embedding for this stack (only x.size(0)==seq matters).
                pos_emb = inner.encoder_pos(torch.zeros(seq, 1, embed_dim), left)   # (1, seq_len2, pos_dim)

                if is_downsampled:
                    # Rank-3 (1, 1, ds) weight executes SimpleDownsample as one MatMul without broadcast Mul+ReduceSum.
                    dsw = module.downsample.bias.detach().softmax(dim=0).reshape(1, 1, ds).contiguous()
                    self.register_buffer(f"_dsw_{s}", dsw, persistent=True)
                    if ds not in registered_us:
                        upsample_idx = torch.arange(seq, dtype=torch.int32).unsqueeze(1).expand(seq, ds).reshape(-1)
                        self.register_buffer(f"_us_idx_{ds}", upsample_idx.contiguous(), persistent=True)
                        registered_us.add(ds)
                    comb_scale = module.out_combiner.bypass_scale.detach()
                    # Only the surviving enter_dim channels of src_orig are non-zero at out_combiner.
                    comb_res = (1.0 - comb_scale[: min(enter_dim, embed_dim)]).contiguous()
                    self.register_buffer(f"_comb_res_{s}", comb_res, persistent=True)
                else:
                    comb_scale = None

                if pad_channels > 0:
                    # Zero-pad once at the downsampled inner length `seq` instead of full `chunk_size`.
                    self.register_buffer(f"_layer0_pad_{s}", torch.zeros(seq, 1, pad_channels), persistent=True)

                self._stack_gl_offset.append(gl)
                layer_refs = []
                for l in range(n_layers):
                    layer = inner.layers[l]
                    # linear_pos(pos_emb) -> (heads, 1, phd, seq_len2): removes 19x linear_pos + reshape + permute.
                    pp = layer.self_attn_weights.linear_pos(pos_emb).reshape(-1, seq_len2, heads, phd).permute(2, 0, 3, 1)
                    self.register_buffer(f"_pp_{gl}", pp.detach().contiguous(), persistent=True)
                    # self_attn_weights.in_proj and feed_forward1.in_proj consume the same tensor.
                    # In layer 0 of channel-expanding stacks, the trailing `pad_channels` inputs are
                    # identically zero, so slicing those dead columns saves 3.63 MB of weights and FLOPs.
                    saw = layer.self_attn_weights
                    ff1 = layer.feed_forward1
                    in_cols = enter_dim if (l == 0 and pad_channels > 0) else embed_dim
                    attn_ff1_w = torch.cat([
                        saw.in_proj.weight.detach()[:, :in_cols],
                        ff1.in_proj.weight.detach()[:, :in_cols],
                    ], dim=0)
                    attn_ff1_b = torch.cat([
                        saw.in_proj.bias.detach(),
                        ff1.in_proj.bias.detach() - 4.0,
                    ], dim=0)
                    self.register_buffer(f"_attn_ff1_w_{gl}", attn_ff1_w.contiguous(), persistent=True)
                    self.register_buffer(f"_attn_ff1_b_{gl}", attn_ff1_b.contiguous(), persistent=True)
                    self.register_buffer(
                        f"_ff1_out_b_{gl}", self._fold_swoosh_output_bias(ff1.out_proj, 4.0, 0.035), persistent=True
                    )
                    for ff_num in (2, 3):
                        ff = getattr(layer, f"feed_forward{ff_num}")
                        self.register_buffer(
                            f"_ff{ff_num}_in_b_{gl}", (ff.in_proj.bias.detach() - 4.0).contiguous(), persistent=True
                        )
                        self.register_buffer(
                            f"_ff{ff_num}_out_b_{gl}", self._fold_swoosh_output_bias(ff.out_proj, 4.0, 0.035), persistent=True
                        )
                    # For fixed streaming geometry, causal and scaled chunkwise depthwise convolutions are
                    # one immutable linear map. The Swoosh-R offset is folded into the fused convolution bias.
                    for conv_num in (1, 2):
                        conv = getattr(layer, f"conv_module{conv_num}")
                        dc = conv.depthwise_conv
                        chunk_scale = dc._get_chunk_scale(seq).detach()
                        conv_w, conv_b = self._fuse_streaming_depthwise_conv(dc, chunk_scale, seq)
                        self.register_buffer(f"_conv{conv_num}_w_{gl}", conv_w, persistent=True)
                        self.register_buffer(f"_conv{conv_num}_b_{gl}", (conv_b - 1.0).contiguous(), persistent=True)
                        self.register_buffer(
                            f"_conv{conv_num}_out_b_{gl}", self._fold_swoosh_output_bias(conv.out_proj, 1.0, 0.313261687), persistent=True
                        )
                    bypass_scale = layer.bypass.bypass_scale.detach()
                    norm_bypass = layer.norm.log_scale.detach().exp() * math.sqrt(embed_dim) * bypass_scale
                    norm_res = 1.0 - bypass_scale
                    # Fold DownsampledZipformer2Encoder.out_combiner.bypass_scale into the stack's final
                    # layer output scales at zero runtime cost (upsampling repeats frames and commutes with channel scale).
                    if is_downsampled and l == n_layers - 1:
                        norm_bypass = norm_bypass * comb_scale
                        norm_res = norm_res * comb_scale
                    self.register_buffer(f"_norm_bypass_scale_{gl}", norm_bypass.contiguous(), persistent=True)
                    self.register_buffer(f"_norm_residual_scale_{gl}", norm_res.contiguous(), persistent=True)
                    layer_refs.append(layer)
                    gl += 1
                self._layer_refs.append(layer_refs)
                vdim = inner.layers[0].self_attn1.in_proj.out_features            # heads * value_head_dim
                next_dim = dims[s + 1] if s + 1 < self._num_stacks else None
                split_for_next = None
                if next_dim is not None and next_dim < embed_dim:
                    if s in retain_hi and retain_hi[s] == (next_dim, embed_dim):
                        split_for_next = ("split_retain", next_dim, embed_dim - next_dim)
                    else:
                        split_for_next = ("slice", next_dim, 0)
                self._stack_meta.append({
                    "s": s, "ds": ds, "is_downsampled": is_downsampled, "module": module,
                    "n_layers": n_layers, "embed_dim": embed_dim, "enter_dim": enter_dim,
                    "pad_channels": pad_channels, "seq": seq, "left": left,
                    "k_len": k_len, "seq_len2": seq_len2, "heads": heads, "qhd": qhd, "phd": phd,
                    "vhd": vdim // heads, "vdim": vdim, "hidden": hidden, "conv_left_pad": conv_left_pad,
                    "split_for_next": split_for_next, "retain_hi": retain_hi.get(s),
                })

            # Output SimpleDownsample (rank-3 softmax weights) + its static reshape geometry.
            dso_w = enc.downsample_output.bias.detach().softmax(dim=0).reshape(1, 1, -1).contiguous()
            self.register_buffer("_dso_w", dso_w, persistent=True)
            self._output_ds = int(enc.output_downsampling_factor)
            self._output_dim = max(dims)
            self._output_dseq = self.chunk_size // self._output_ds
            self._first_dim = dims[0]
            # Conv2dSubsampling / ConvNeXt static geometry.
            cx = self.encoder_embed.convnext
            self._sub_pad0 = cx.padding[0]
            self._sub_pad1 = cx.padding[1]
            self._sub_groups = cx.depthwise_conv.groups
            self._sub_conv_T = (self.T - 7) // 2 - self._sub_pad0
            self._sub_feat = self.encoder_embed.out_width * self.encoder_embed.layer3_channels
            self.register_buffer(
                "_sub_norm_scale",
                self.encoder_embed.out_norm.log_scale.detach().exp() * math.sqrt(self.encoder_embed.out_norm.num_channels),
                persistent=True,
            )
            # Inline the subsampling activations and fold each Swoosh offset/constant into neighboring
            # convolution biases. The third Swoosh output feeds a nonlinear residual block, so its final
            # constant remains explicit; all earlier constants disappear from the graph.
            conv0, conv1, conv2 = self.encoder_embed.conv[0], self.encoder_embed.conv[4], self.encoder_embed.conv[7]
            swoosh_r_constant = 0.313261687 + 0.08
            self.register_buffer("_sub_b0", (conv0.bias.detach() - 1.0).contiguous(), persistent=True)
            self.register_buffer(
                "_sub_b1",
                (conv1.bias.detach().double() - swoosh_r_constant * conv1.weight.detach().double().sum((1, 2, 3)) - 1.0).float().contiguous(),
                persistent=True,
            )
            self.register_buffer(
                "_sub_b2",
                (conv2.bias.detach().double() - swoosh_r_constant * conv2.weight.detach().double().sum((1, 2, 3)) - 1.0).float().contiguous(),
                persistent=True,
            )
            self.register_buffer(
                "_cx_pw1_b", (cx.pointwise_conv1.bias.detach() - 4.0).contiguous(), persistent=True
            )
            self.register_buffer(
                "_cx_pw2_b",
                (
                    cx.pointwise_conv2.bias.detach().double()
                    - (0.035 + 0.08 * 4.0) * cx.pointwise_conv2.weight.detach().double().sum((1, 2, 3))
                ).float().contiguous(),
                persistent=True,
            )

    @staticmethod
    def _fold_swoosh_output_bias(proj, offset, constant):
        folded_constant = constant + 0.08 * offset
        bias = proj.bias.detach().double() - folded_constant * proj.weight.detach().double().sum(dim=1)
        return bias.float().contiguous()

    @staticmethod
    def _fuse_streaming_depthwise_conv(dc, chunk_scale, seq):
        """Collapse one fixed-length causal+chunkwise depthwise pair into one grouped Conv1d."""
        left = dc.kernel_size // 2
        channels = dc.causal_conv.weight.shape[0]
        fused = torch.zeros(channels, seq, left + seq, dtype=torch.float64)
        causal_w = dc.causal_conv.weight.detach().double()[:, 0]
        chunk_w = dc.chunkwise_conv.weight.detach().double()[:, 0]
        scale = chunk_scale.double()
        for t in range(seq):
            fused[:, t, t:t + left + 1] += causal_w
            for k in range(2 * left + 1):
                current_index = t + k - left
                if 0 <= current_index < seq:
                    fused[:, t, left + current_index] += chunk_w[:, k] * scale[:, t]
        bias = dc.causal_conv.bias.detach().double()[:, None].expand(channels, seq).clone()
        if dc.chunkwise_conv.bias is not None:
            bias += dc.chunkwise_conv.bias.detach().double()[:, None] * scale
        return (
            fused.reshape(channels * seq, 1, left + seq).float().contiguous(),
            bias.reshape(channels * seq).float().contiguous(),
        )

    def _swoosh_base(self, shifted):
        # Exact overflow-free Swoosh base: softplus(z) - 0.08*z == relu(z) - 0.08*z - log(sigmoid(|z|)).
        # Replaces ORT's scalar Softplus loop with MLAS AVX2 Sigmoid + vectorized Log (~4.4x faster, fp16-safe).
        return (F.relu(shifted) - shifted * self._swoosh_slope) - torch.sigmoid(shifted.abs()).log()

    def _swoosh_r_shifted(self, shifted):
        return self._swoosh_base(shifted) - self._swoosh_r_folded_constant

    def _feed_forward_shifted(self, ff, shifted, output_bias):
        return F.linear(self._swoosh_base(shifted), ff.out_proj.weight, output_bias)

    def _feed_forward(self, ff, x, input_bias, output_bias):
        shifted = F.linear(x, ff.in_proj.weight, input_bias)
        return self._feed_forward_shifted(ff, shifted, output_bias)

    @staticmethod
    def _bias_norm(norm, x, output_scale):
        centered = x - norm.bias
        scales = torch.linalg.vector_norm(centered, dim=norm.channel_dim, keepdim=True).reciprocal()
        return x * (scales * output_scale)

    @staticmethod
    def _bias_norm_bypass(norm, src_orig, src, norm_bypass_scale, residual_scale):
        centered = src - norm.bias
        scales = torch.linalg.vector_norm(centered, dim=norm.channel_dim, keepdim=True).reciprocal()
        return src_orig * residual_scale + (src * scales) * norm_bypass_scale

    def _subsample(self, x, cached_left_pad):
        # Inlined Conv2dSubsampling.streaming_forward with folded Swoosh offsets/constants.
        ee = self.encoder_embed
        cx = ee.convnext
        x = x.unsqueeze(1)
        conv0, conv1, conv2 = ee.conv[0], ee.conv[4], ee.conv[7]
        x = F.conv2d(x, conv0.weight, self._sub_b0, conv0.stride, conv0.padding, conv0.dilation, conv0.groups)
        x = self._swoosh_base(x)
        x = F.conv2d(x, conv1.weight, self._sub_b1, conv1.stride, conv1.padding, conv1.dilation, conv1.groups)
        x = self._swoosh_base(x)
        x = F.conv2d(x, conv2.weight, self._sub_b2, conv2.stride, conv2.padding, conv2.dilation, conv2.groups)
        x = self._swoosh_r_shifted(x)
        T = self._sub_conv_T
        bypass = x[:, :, :T, :]
        x_cat = torch.cat([cached_left_pad, x], dim=2)
        if T == self._sub_pad0:
            new_cached_left_pad = bypass
        elif T > self._sub_pad0:
            new_cached_left_pad = bypass[:, :, T - self._sub_pad0 :, :]
        else:
            new_cached_left_pad = x_cat[:, :, T : T + self._sub_pad0, :]
        x = F.conv2d(x_cat, cx.depthwise_conv.weight, cx.depthwise_conv.bias, padding=(0, self._sub_pad1), groups=self._sub_groups)
        x = F.conv2d(x, cx.pointwise_conv1.weight, self._cx_pw1_b)
        x = self._swoosh_base(x)
        x = F.conv2d(x, cx.pointwise_conv2.weight, self._cx_pw2_b)
        x = bypass + x
        x = x.transpose(1, 2).reshape(-1, T, self._sub_feat)
        x = ee.out(x)
        return self._bias_norm(ee.out_norm, x, self._sub_norm_scale), new_cached_left_pad

    def _build_masks(self, processed_lens):
        # Build one 1-D float additive attention mask over [left_context | current_chunk] and cascade-slice
        # per unique downsampling factor (shared across symmetric stacks), replacing 19 4-D Where masks.
        pm = (processed_lens.reshape(-1, 1, 1) if DYNAMIC_AXES else processed_lens) <= self._mask_threshold
        mb1 = torch.where(pm, self._attention_mask_value, self._zero_f32)
        masks = {1: mb1}
        for ds in self._unique_ds:
            half = ds // 2
            masks[ds] = masks[half][..., ::2] if (ds % 2 == 0 and half in masks) else mb1[..., ::ds]
        new_processed_lens = processed_lens + self._x_lens_sub
        return masks, new_processed_lens

    def _attn_weights(self, layer, gl, meta, src, cached_key, mask_bias):
        heads, qhd, phd = meta["heads"], meta["qhd"], meta["phd"]
        seq, k_len, seq_len2 = meta["seq"], meta["k_len"], meta["seq_len2"]
        qdim = qhd * heads
        ff1_dim = layer.feed_forward1.in_proj.out_features
        q, k, p, ff1_shifted = torch.split(
            F.linear(src, getattr(self, f"_attn_ff1_w_{gl}"), getattr(self, f"_attn_ff1_b_{gl}")),
            [qdim, qdim, heads * phd, ff1_dim],
            dim=-1,
        )
        k = torch.cat([cached_key, k], dim=0)                          # (k_len, N, qdim)
        new_cached_key = k[seq:]
        q = q.reshape(seq, -1, heads, qhd).permute(2, 1, 0, 3)         # (h, N, seq, qhd)
        p = p.reshape(seq, -1, heads, phd).permute(2, 1, 0, 3)         # (h, N, seq, phd)
        if not DYNAMIC_AXES:
            # 2-D matrix transpose dispatches to MLAS AVX2 8x8 MlasTranspose (~6.2x faster than 4-D permute).
            k = k.reshape(k_len, qdim).t().reshape(heads, 1, qhd, k_len)
        else:
            k = k.reshape(k_len, -1, heads, qhd).permute(2, 1, 3, 0)   # (h, N, qhd, k_len)
        attn_scores = torch.matmul(q, k)                               # (h, N, seq, k_len)
        pos_scores = torch.matmul(p, getattr(self, f"_pp_{gl}"))       # (h, N, seq, seq_len2)
        # Exact Toeplitz skew-slice converts relative -> absolute positions with zero index initializers or GatherElements.
        if seq == 2:
            pos_scores = pos_scores.reshape(-1, 2 * seq_len2)[:, 1 : 1 + 2 * k_len].reshape(heads, -1, 2, k_len)
        elif seq > 2:
            row_stride = seq + k_len - 2
            flat = pos_scores.reshape(-1, seq * seq_len2)[:, seq - 1 : seq - 1 + seq * row_stride]
            pos_scores = flat.reshape(heads, -1, seq, row_stride)[:, :, :, :k_len]
        attn_scores = (attn_scores + pos_scores) + mask_bias
        return attn_scores.softmax(dim=-1), new_cached_key, ff1_shifted

    def _self_attn(self, sa, meta, src, attn_weights, cached_val):
        heads, seq, k_len, vhd, vdim = meta["heads"], meta["seq"], meta["k_len"], meta["vhd"], meta["vdim"]
        x = torch.cat([cached_val, sa.in_proj(src)], dim=0)            # (k_len, N, heads*vhd)
        new_cached_val = x[seq:]
        x = x.reshape(k_len, -1, heads, vhd).permute(2, 1, 0, 3)       # (h, N, k_len, vhd)
        x = torch.matmul(attn_weights, x)                              # (h, N, seq, vhd)
        x = x.permute(2, 1, 0, 3).reshape(seq, -1, vdim)               # (seq, N, heads*vhd)
        return sa.out_proj(x), new_cached_val

    def _nonlin_attn(self, na, meta, src, attn_weights0, cached_x):
        hidden, seq = meta["hidden"], meta["seq"]
        s, x, y = torch.split(na.in_proj(src), hidden, dim=2)          # each (seq, N, hidden)
        x = x * na.tanh(s)
        if not DYNAMIC_AXES:
            # For N=1, (seq, 1, hidden) and (1, 1, seq, hidden) share identical memory order: zero Transpose.
            x_pad = torch.cat([cached_x, x.reshape(1, 1, seq, hidden)], dim=2)
            new_cached_x = x_pad[:, :, seq:, :]
            x = torch.matmul(attn_weights0, x_pad).reshape(seq, 1, hidden) * y
        else:
            x = x.reshape(seq, -1, 1, hidden).permute(2, 1, 0, 3)
            x_pad = torch.cat([cached_x, x], dim=2)
            new_cached_x = x_pad[:, :, seq:, :]
            x = torch.matmul(attn_weights0, x_pad)
            x = x.permute(2, 1, 0, 3).reshape(seq, -1, hidden) * y
        return na.out_proj(x), new_cached_x

    def _conv_module(self, conv, fused_weight, fused_bias, output_bias, meta, src, cache):
        ed, left_pad, seq = meta["embed_dim"], meta["conv_left_pad"], meta["seq"]
        x, s = torch.split(conv.in_proj(src), ed, dim=2)               # (seq, N, ed) each
        xg = (x * conv.sigmoid(s)).permute(1, 2, 0)                    # (N, ed, seq)
        x_cat = torch.cat([cache, xg], dim=2)
        if seq == left_pad:
            new_cache = xg
        elif seq > left_pad:
            new_cache = xg[:, :, seq - left_pad :]
        else:
            new_cache = x_cat[:, :, seq:]
        x = F.conv1d(x_cat, fused_weight, fused_bias, groups=ed)
        if seq == 1 and not DYNAMIC_AXES:
            x = x.reshape(1, 1, ed)
        else:
            x = x.reshape(-1, ed, seq).permute(2, 0, 1)                # (seq, N, ed)
        return F.linear(self._swoosh_base(x), conv.out_proj.weight, output_bias), new_cache

    def _simple_downsample(self, meta, src, channels):
        seq, ds = meta["seq"], meta["ds"]
        w = getattr(self, f"_dsw_{meta['s']}")                         # (1, 1, ds)
        return torch.matmul(w, src.reshape(seq, ds, -1)).reshape(seq, -1, channels)

    def _simple_upsample(self, meta, src):
        return torch.index_select(src, 0, getattr(self, f"_us_idx_{meta['ds']}"))

    @staticmethod
    def _bypass(bypass_module, src_orig, src):
        return src_orig + (src - src_orig) * bypass_module.bypass_scale

    def _downsample_output(self, x):
        ds = self._output_ds
        return torch.matmul(self._dso_w, x.reshape(self._output_dseq, ds, -1)).reshape(
            self._output_dseq, -1, self._output_dim
        )

    def _encoder_layer(self, meta, gl, layer, src, layer_states, mask_bias, pad_channels=0):
        cached_key, cached_nonlin, cached_val1, cached_val2, cached_conv1, cached_conv2 = layer_states
        attn_weights, new_key, ff1_shifted = self._attn_weights(layer, gl, meta, src, cached_key, mask_bias)
        if pad_channels > 0:
            pad = getattr(self, f"_layer0_pad_{meta['s']}")
            if DYNAMIC_AXES:
                pad = pad.expand(meta["seq"], src.shape[1], pad_channels)
            src_orig = torch.cat([src, pad], dim=-1)
        else:
            src_orig = src
        src = src_orig + self._feed_forward_shifted(
            layer.feed_forward1, ff1_shifted, getattr(self, f"_ff1_out_b_{gl}")
        )
        na, new_nonlin = self._nonlin_attn(layer.nonlin_attention, meta, src, attn_weights[0:1], cached_nonlin)
        src = src + na
        sa, new_val1 = self._self_attn(layer.self_attn1, meta, src, attn_weights, cached_val1)
        src = src + sa
        sc, new_conv1 = self._conv_module(
            layer.conv_module1,
            getattr(self, f"_conv1_w_{gl}"),
            getattr(self, f"_conv1_b_{gl}"),
            getattr(self, f"_conv1_out_b_{gl}"),
            meta, src, cached_conv1,
        )
        src = src + sc
        src = src + self._feed_forward(
            layer.feed_forward2, src,
            getattr(self, f"_ff2_in_b_{gl}"), getattr(self, f"_ff2_out_b_{gl}"),
        )
        src = self._bypass(layer.bypass_mid, src_orig, src)
        sa, new_val2 = self._self_attn(layer.self_attn2, meta, src, attn_weights, cached_val2)
        src = src + sa
        sc, new_conv2 = self._conv_module(
            layer.conv_module2,
            getattr(self, f"_conv2_w_{gl}"),
            getattr(self, f"_conv2_b_{gl}"),
            getattr(self, f"_conv2_out_b_{gl}"),
            meta, src, cached_conv2,
        )
        src = src + sc
        src = src + self._feed_forward(
            layer.feed_forward3, src,
            getattr(self, f"_ff3_in_b_{gl}"), getattr(self, f"_ff3_out_b_{gl}"),
        )
        src = self._bias_norm_bypass(
            layer.norm, src_orig, src,
            getattr(self, f"_norm_bypass_scale_{gl}"),
            getattr(self, f"_norm_residual_scale_{gl}"),
        )
        return src, [new_key, new_nonlin, new_val1, new_val2, new_conv1, new_conv2]

    def _stack_forward(self, s, x, stack_states, mask_bias):
        meta = self._stack_meta[s]
        pad_ch = meta["pad_channels"]
        if meta["is_downsampled"]:
            src_enter = x
            in_ch = meta["enter_dim"] if pad_ch > 0 else meta["embed_dim"]
            x = self._simple_downsample(meta, x, in_ch)
            x, new_states = self._run_layers(s, meta, x, stack_states, mask_bias, pad_ch)
            y_up = self._simple_upsample(meta, x)                      # already scaled by out_combiner.bypass_scale
            comb_res = getattr(self, f"_comb_res_{s}")
            if pad_ch > 0:
                y_lo, y_hi = torch.split(y_up, [in_ch, pad_ch], dim=-1)
                return torch.cat([src_enter * comb_res + y_lo, y_hi], dim=-1), new_states
            return src_enter * comb_res + y_up, new_states
        return self._run_layers(s, meta, x, stack_states, mask_bias, pad_ch)

    def _run_layers(self, s, meta, x, stack_states, mask_bias, first_layer_pad):
        gl0 = self._stack_gl_offset[s]
        new_states = []
        for l, layer in enumerate(self._layer_refs[s]):
            x, layer_new = self._encoder_layer(
                meta, gl0 + l, layer, x, stack_states[l * 6:(l + 1) * 6], mask_bias,
                pad_channels=first_layer_pad if l == 0 else 0,
            )
            new_states += layer_new
        return x, new_states

    def forward(self, audio, states):
        x = self._fbank(audio)
        x, new_cached_embed_left_pad = self._subsample(x, states[-2])
        masks, new_processed_lens = self._build_masks(states[-1])
        x = x.reshape(self.chunk_size, 1, self._first_dim) if not DYNAMIC_AXES else x.transpose(0, 1)
        retained_pieces = {}
        new_states = []
        offset = 0
        for s in range(self._num_stacks):
            meta = self._stack_meta[s]
            n6 = meta["n_layers"] * 6
            x, stack_new = self._stack_forward(s, x, states[offset:offset + n6], masks[meta["ds"]])
            new_states += stack_new
            offset += n6
            split_next = meta["split_for_next"]
            if split_next is not None:
                mode, lo_ch, hi_ch = split_next
                if mode == "split_retain":
                    x, hi_piece = torch.split(x, [lo_ch, hi_ch], dim=-1)
                    retained_pieces[s] = hi_piece
                else:
                    if meta["retain_hi"] is not None:
                        lo_r, hi_r = meta["retain_hi"]
                        retained_pieces[s] = x[..., lo_r:hi_r]
                    x = x[..., :lo_ch]
            elif meta["retain_hi"] is not None:
                lo_r, hi_r = meta["retain_hi"]
                retained_pieces[s] = x[..., lo_r:hi_r]

        if self._full_tail_order:
            x = torch.cat([x, *(retained_pieces[st] for st in self._full_tail_order)], dim=-1)
        x = self._downsample_output(x)
        x_bn = x.reshape(1, self._output_dseq, self._output_dim) if not DYNAMIC_AXES else x.transpose(0, 1)
        encoder_out = self.encoder_proj(x_bn)
        new_states += [new_cached_embed_left_pad, new_processed_lens]
        return encoder_out, new_states


class XasrDecoder(nn.Module):
    """Stateless predictor + the joiner.decoder_proj FUSED so the output is already in joiner space."""

    def __init__(self, decoder, decoder_proj):
        super().__init__()
        self.context_size = decoder.context_size
        self.decoder_dim = decoder.embedding.embedding_dim
        # Keep one compact embedding table plus the tiny trained grouped context projection.
        embedding_table = torch.cat([
            decoder.embedding.weight.detach(),
            torch.zeros(1, self.decoder_dim, dtype=decoder.embedding.weight.dtype),
        ])
        self.register_buffer("embedding_table", embedding_table.contiguous(), persistent=True)
        self.register_buffer("zero_token_id", torch.tensor(0, dtype=torch.int32), persistent=True)
        self.register_buffer("invalid_token_id", torch.tensor(decoder.vocab_size, dtype=torch.int32), persistent=True)
        if self.context_size > 1:
            groups = decoder.conv.groups
            c_per_g = self.decoder_dim // groups
            # Pack grouped Conv1d(512, 512, k=context_size, groups=128) as one batched MatMul [G, N, K*c] x [G, K*c, c]:
            # faster on CPU and avoids broken device FP16 grouped-Conv kernels without duplicating the embedding table.
            conv_w = (
                decoder.conv.weight.detach()
                .reshape(groups, c_per_g, c_per_g, self.context_size)
                .permute(0, 3, 2, 1)
                .reshape(groups, self.context_size * c_per_g, c_per_g)
                .contiguous()
            )
            self.register_buffer("conv_weight", conv_w, persistent=True)
            self.groups = groups
            self.c_per_g = c_per_g
        else:
            self.groups = 0
            self.c_per_g = 0
        self.decoder_proj = decoder_proj

    def forward(self, y):
        # Map every negative startup ID to the appended zero row, preserving the upstream decoder's
        # clamp-and-mask contract with one Where + one Gather and no runtime integer Cast.
        safe_y = torch.where(y >= self.zero_token_id, y, self.invalid_token_id)
        embedding = F.embedding(safe_y, self.embedding_table)
        if self.context_size > 1:
            g, c, k = self.groups, self.c_per_g, self.context_size
            if not DYNAMIC_AXES:
                x = embedding.reshape(k, g, c).transpose(0, 1).reshape(g, 1, k * c)
                decoder_out = torch.matmul(x, self.conv_weight).reshape(1, self.decoder_dim)
            else:
                x = embedding.reshape(-1, k, g, c).permute(2, 0, 1, 3).reshape(g, -1, k * c)
                decoder_out = torch.matmul(x, self.conv_weight).transpose(0, 1).reshape(-1, self.decoder_dim)
            decoder_out = F.relu(decoder_out)
        else:
            decoder_out = embedding.squeeze(1)
        return self.decoder_proj(decoder_out)                          # (N, joiner_dim)


class XasrJoiner(nn.Module):
    """tanh(encoder_out + decoder_out) -> output_linear, with the greedy ARGMAX folded in so the
    graph emits an int32 token id per frame (no per-frame 5000-way logit transfer).
    encoder_out is [T, D] and decoder_out [1, D] broadcasts, so one run scores every remaining frame of a chunk."""

    def __init__(self, output_linear):
        super().__init__()
        self.output_linear = output_linear

    def forward(self, encoder_out, decoder_out):
        logit = self.output_linear(torch.tanh(encoder_out + decoder_out))   # (N, vocab)
        return logit.argmax(dim=-1).to(torch.int32)                         # (N,) int32 token id


class METADATA_CARRIER(torch.nn.Module):
    def forward(self, marker):
        return marker


# ============================================================================================
#                                          Export
# ============================================================================================
def _encoder_io_spec():
    """Build (input_names, output_names, dynamic_axes) for the 6-per-layer cache contract,
    matching the released sherpa naming (cached_key_i / cached_nonlin_attn_i / cached_val1_i /
    cached_val2_i / cached_conv1_i / cached_conv2_i, then embed_states / processed_lens)."""
    input_names = ["audio"]
    output_names = ["encoder_out"]
    dyn = {"audio": {0: "N"}, "encoder_out": {0: "N"}} if DYNAMIC_AXES else None
    # time-major caches carry batch on dim 1, conv caches carry batch on dim 0, nonlin on dim 1.
    per_layer = [("cached_key", 1), ("cached_nonlin_attn", 1), ("cached_val1", 1),
                 ("cached_val2", 1), ("cached_conv1", 0), ("cached_conv2", 0)]
    for i in range(NUM_LAYERS_TOTAL):
        for base, bdim in per_layer:
            name = f"{base}_{i}"
            input_names.append(name)
            output_names.append(f"new_{name}")
            if dyn is not None:
                dyn[name] = {bdim: "N"}
                dyn[f"new_{name}"] = {bdim: "N"}
    for name in ("embed_states", "processed_lens"):
        input_names.append(name)
        output_names.append(f"new_{name}")
        if dyn is not None:
            dyn[name] = {0: "N"}
            dyn[f"new_{name}"] = {0: "N"}
    return input_names, output_names, dyn


def _cleanup_onnx_graph(path: str) -> None:
    """Lossless post-export ONNX cleanup: materialize & deduplicate Constant nodes into shared
    initializers, fold Identity pass-throughs and consecutive static Reshapes, and prune dead tensors."""
    model = onnx.load(path, load_external_data=False)
    graph = model.graph
    graph_inputs = {v.name for v in graph.input}
    graph_outputs = {v.name for v in graph.output}

    # 1. Materialize Constant tensor nodes and deduplicate small helper initializers (<= 4 KB).
    init_by_name = {init.name: init for init in graph.initializer}
    small_dedup: dict[tuple, str] = {}
    for init in graph.initializer:
        arr = numpy_helper.to_array(init)
        if arr.nbytes <= 4096:
            key = (int(init.data_type), arr.shape, arr.tobytes())
            small_dedup.setdefault(key, init.name)

    remap: dict[str, str] = {}
    for init in list(graph.initializer):
        arr = numpy_helper.to_array(init)
        if arr.nbytes <= 4096 and init.name not in graph_inputs:
            key = (int(init.data_type), arr.shape, arr.tobytes())
            canon = small_dedup[key]
            if canon != init.name:
                remap[init.name] = canon

    const_idx = 0
    kept_nodes = []
    for node in graph.node:
        if node.op_type == "Constant" and len(node.output) == 1 and node.output[0] not in graph_outputs:
            t_attr = next((a.t for a in node.attribute if a.name == "value" and a.HasField("t")), None)
            if t_attr is not None:
                arr = numpy_helper.to_array(t_attr)
                key = (int(t_attr.data_type), arr.shape, arr.tobytes())
                if arr.nbytes <= 4096 and key in small_dedup:
                    remap[node.output[0]] = small_dedup[key]
                    continue
                while True:
                    cname = f"_shared_const_{const_idx}"
                    const_idx += 1
                    if cname not in init_by_name and cname not in graph_inputs:
                        break
                new_init = numpy_helper.from_array(arr, name=cname)
                graph.initializer.append(new_init)
                init_by_name[cname] = new_init
                if arr.nbytes <= 4096:
                    small_dedup[key] = cname
                remap[node.output[0]] = cname
                continue
        if node.op_type == "Identity" and len(node.input) == 1 and len(node.output) == 1:
            src, dst = node.input[0], node.output[0]
            if dst not in graph_outputs:
                remap[dst] = remap.get(src, src)
                continue
        kept_nodes.append(node)

    def _resolve(name: str) -> str:
        while name in remap:
            name = remap[name]
        return name

    for node in kept_nodes:
        for idx, inp in enumerate(node.input):
            if inp:
                node.input[idx] = _resolve(inp)

    # 2. Collapse single-consumer Reshape -> Reshape chains when the second shape contains no 0 copy-dims.
    changed = True
    while changed:
        changed = False
        consumers: dict[str, int] = {out.name: 1 for out in graph.output}
        for node in kept_nodes:
            for inp in node.input:
                if inp:
                    consumers[inp] = consumers.get(inp, 0) + 1
        producer = {node.output[0]: node for node in kept_nodes if len(node.output) == 1}
        to_drop = set()
        for node in kept_nodes:
            if node.op_type != "Reshape" or len(node.input) != 2:
                continue
            prev = producer.get(node.input[0])
            if prev is None or prev.op_type != "Reshape" or consumers.get(prev.output[0], 0) != 1:
                continue
            shape_init = init_by_name.get(node.input[1])
            if shape_init is None:
                continue
            allowzero = any(a.name == "allowzero" and a.i != 0 for a in node.attribute)
            shape_vals = numpy_helper.to_array(shape_init)
            if not allowzero and 0 in shape_vals:
                continue
            node.input[0] = prev.input[0]
            to_drop.add(id(prev))
            changed = True
        if to_drop:
            kept_nodes = [n for n in kept_nodes if id(n) not in to_drop]

    del graph.node[:]
    graph.node.extend(kept_nodes)

    # 3. Prune unused initializers and ensure every node has a unique non-empty name.
    used_inputs = {inp for node in graph.node for inp in node.input if inp} | graph_outputs
    live_inits = [init for init in graph.initializer if init.name in used_inputs or init.name in graph_inputs]
    del graph.initializer[:]
    graph.initializer.extend(live_inits)

    seen_names = set()
    for idx, node in enumerate(graph.node):
        name = node.name or f"/{node.op_type}_{idx}"
        if name in seen_names:
            name = f"{name}_{idx}"
        node.name = name
        seen_names.add(name)

    onnx.checker.check_model(model)
    onnx.save(model, path)


def _add_meta(path, meta, *, replace=False):
    m = onnx.load(path, load_external_data=False)
    if replace:
        del m.metadata_props[:]
    existing = {prop.key: prop for prop in m.metadata_props}
    for k, v in meta.items():
        key, value = str(k), str(v)
        if key in existing:
            existing[key].value = value
        else:
            m.metadata_props.add(key=key, value=value)
    onnx.save(m, path)


def write_metadata_carrier(onnx_path, metadata):
    _add_meta(
        onnx_path,
        {str(key): str(value) for key, value in metadata.items()},
        replace=True,
    )


def _compact_json(value):
    return json.dumps(value, separators=(",", ":"), sort_keys=True)


def _make_metadata(enc: XasrEncoder) -> dict:
    return {
        "sample_rate": str(SAMPLE_RATE),
        "audio_pcm_scale": "32768",
        "window_length": str(WINDOW_LENGTH),
        "hop_length": str(HOP_LENGTH),
        "stream_stride_samples": str((enc.T - enc.pad_length) * HOP_LENGTH),
        "tail_padding_samples": str(TAIL_PADDING_SAMPLES),
        "special_token_ids": _compact_json({
            "blank": BLANK_ID,
            "sos_eos": SOS_EOS_ID,
            "unknown": UNKNOWN_ID,
            "decoder_start": DECODER_START_ID,
        }),
    }


def export_all():
    Path(onnx_encoder).resolve().parent.mkdir(parents=True, exist_ok=True)
    encoder_embed, encoder, decoder, joiner = build_model()

    enc = XasrEncoder(encoder, encoder_embed, joiner.encoder_proj)
    dec = XasrDecoder(decoder, joiner.decoder_proj)
    joi = XasrJoiner(joiner.output_linear)
    # Fold trained scales into weights + drop every training-only op (Balancer / Whiten / Dropout /
    # ScaleGrad -> Identity).  is_onnx is intentionally OFF: for a FIXED chunk the relative-position
    # encoding is traced to constants (it depends only on the static chunk / left-context lengths),
    # which avoids a scripted submodule and pre-computes the whole Fourier position table.
    enc = convert_scaled_to_non_scaled(enc, inplace=True).eval()
    dec = convert_scaled_to_non_scaled(dec, inplace=True).eval()
    joi = convert_scaled_to_non_scaled(joi, inplace=True).eval()

    init_states = enc.get_init_states(1)
    in_names, out_names, dyn = _encoder_io_spec()

    enc_meta = _make_metadata(enc)

    with torch.inference_mode():
        metadata_marker = torch.zeros((1,), dtype=torch.int64)
        torch.onnx.export(
            METADATA_CARRIER(), (metadata_marker,), onnx_model_Metadata,
            input_names=["metadata_marker"], output_names=["metadata_marker_out"],
            dynamic_axes=None, opset_version=OPSET, dynamo=False,
        )
        write_metadata_carrier(onnx_model_Metadata, enc_meta)
        del metadata_marker

        if INPUT_AUDIO_DTYPE == "INT16":
            audio = torch.randint(-32768, 32768, (1, 1, enc.audio_chunk_samples), dtype=torch.int16)
        else:
            audio = torch.randn(1, 1, enc.audio_chunk_samples, dtype=_audio_torch_dtype)
        print(f"\nExporting encoder ({CHUNK_MS}ms, audio_samples={enc.audio_chunk_samples}, T={enc.T}, {len(in_names)} inputs) ...")
        torch.onnx.export(
            enc, (audio, init_states), onnx_encoder,
            input_names=in_names, output_names=out_names, dynamic_axes=dyn,
            do_constant_folding=True, opset_version=OPSET, dynamo=False,
        )
        _cleanup_onnx_graph(onnx_encoder)

        print("Exporting decoder ...")
        y = torch.zeros(1, CONTEXT_SIZE, dtype=torch.int32)
        torch.onnx.export(
            dec, (y,), onnx_decoder,
            input_names=["y"], output_names=["decoder_out"],
            dynamic_axes={"y": {0: "N"}, "decoder_out": {0: "N"}} if DYNAMIC_AXES else None,
            do_constant_folding=True, opset_version=OPSET, dynamo=False,
        )
        _cleanup_onnx_graph(onnx_decoder)

        print("Exporting joiner (argmax folded) ...")
        # Frame axis T is always dynamic (batched greedy search); decoder_out keeps batch N (1 when static).
        eo = torch.randn(2, JOINER_DIM, dtype=torch.float32)
        do = torch.randn(1, JOINER_DIM, dtype=torch.float32)
        torch.onnx.export(
            joi, (eo, do), onnx_joiner,
            input_names=["encoder_out", "decoder_out"], output_names=["max_token_id"],
            dynamic_axes={"encoder_out": {0: "T"}, "max_token_id": {0: "T"},
                          **({"decoder_out": {0: "N"}} if DYNAMIC_AXES else {})},
            do_constant_folding=True, opset_version=OPSET, dynamo=False,
        )
        _cleanup_onnx_graph(onnx_joiner)

    del encoder_embed, encoder, decoder, joiner, enc, dec, joi, init_states
    gc.collect()

if __name__ == "__main__":
    print("\n===== X-ASR ONNX export =====")
    export_all()
    # ── Copy the tokenizer vocab (tokens.txt) into the ONNX folder so the exported folder runs ──
    # inference stand-alone (no external zipformer data path needed at inference time).
    for _asset in ("tokens.txt",):
        _src = Path(TOKENS_TXT)
        _dst = onnx_folder / _asset
        shutil.copy2(_src, _dst)
        print(f"[Tokenizer] Copied {_asset} -> {onnx_folder}")
    print("\nExport done.\n")
    subprocess.run(
        [
            sys.executable,
            str(onnx_folder.parent / "Inference_X_ASR_ONNX.py"),
            "--onnx-folder",
            str(onnx_folder),
        ],
        cwd=str(onnx_folder.parent),
        check=True,
    )
