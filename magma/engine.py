"""
Magma v4 — Native AMD RDNA3 (gfx1100) LLM Inference Engine

End-to-end GPU-resident transformer & hybrid-SSM engine supporting GGUF v3:
  - qwen2 / llama (standard GQA + SwiGLU)
  - muse-glimmer (52L, Q8_0 embeddings/LM head, QK-norm, attn gate, SWA,
                  post-norm eps=1e-8, logit scale + tanh softcap)
  - qwen35 / Qwen3.8-27B (64 trunk layers, 48 Gated DeltaNet + 16 full-attn,
                          interleaved Q+gate, partial IMROPE, head_dim=256)

Key optimizations:
  - Custom COMGR 3.0 + HIP 7 Wave32 kernels (0 register spills)
  - Native RDNA3 v_dot4_i32_iu8 (sudot4) for Q4_K, Q6_K, and Q8_0 decode
  - rocBLAS FP16 WMMA Tensor Core prefill (up to 58.8 TFLOPS on RX 7900 XTX)
  - Full-model HIP Graph capture for decode (1 graph launch per token!)
  - Full sampling pipeline (greedy GPU argmax + temp/top_p/top_k/min_p/penalties)
  - Automatic prefix cache reuse (with exact append-only guard for recurrent models)
"""

from __future__ import annotations

import ctypes
import math
import random
import time
from ctypes import c_float, c_int, c_void_p
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional

from magma.blas import RocBlas, try_create_rocblas
from magma.gguf import (
    GGML_TYPE_F32,
    GGML_TYPE_Q4_K,
    GGML_TYPE_Q6_K,
    GGML_TYPE_Q8_0,
    ByteBPETokenizer,
    GGUFFile,
)
from magma.kernels import KERNEL_NAMES, KERNEL_SOURCE
from magma.runtime import AmdRuntime, DeviceBuffer
from magma.sampler import SamplingParams, sample_logits


@dataclass
class ModelConfig:
    arch: str
    name: str
    n_layers: int
    n_embd: int
    n_ff: int
    n_head: int
    n_kv_head: int
    head_dim: int
    q_dim: int
    vocab_size: int
    max_ctx_train: int
    rms_eps: float
    rope_freq_base: float
    rope_mode: int  # 0 = NeoX/IMROPE split-half, 1 = interleaved NORM
    # Muse-Glimmer
    swa_window: int = 0
    swa_pattern: tuple[bool, ...] = ()
    post_norm_eps: float = 0.0
    logit_scale: float = 1.0
    final_logit_softcap: float = 0.0
    # Qwen3.5 / Qwen3.8 (hybrid Gated DeltaNet)
    n_rot: int = 0
    full_attn_interval: int = 1
    ssm_conv_kernel: int = 0
    ssm_state_size: int = 0
    ssm_group_count: int = 0
    ssm_dt_rank: int = 0
    ssm_inner_size: int = 0
    ssm_conv_dim: int = 0
    has_recurrent: bool = False


@dataclass
class LayerWeights:
    attn_norm: DeviceBuffer
    ffn_norm: DeviceBuffer
    w_gate: DeviceBuffer
    w_gate_type: int
    w_up: DeviceBuffer
    w_up_type: int
    w_down: DeviceBuffer
    w_down_type: int
    is_full_attn: bool = True
    is_swa: bool = False
    # Full attention tensors (None on DeltaNet layers)
    wq: Optional[DeviceBuffer] = None
    wq_type: int = 0
    bq: Optional[DeviceBuffer] = None
    wk: Optional[DeviceBuffer] = None
    wk_type: int = 0
    bk: Optional[DeviceBuffer] = None
    wv: Optional[DeviceBuffer] = None
    wv_type: int = 0
    bv: Optional[DeviceBuffer] = None
    wo: Optional[DeviceBuffer] = None
    wo_type: int = 0
    k_cache: Optional[DeviceBuffer] = None
    v_cache: Optional[DeviceBuffer] = None
    # QK-norm & attention gating (Muse-Glimmer & Qwen3.8 full-attn)
    attn_q_norm: Optional[DeviceBuffer] = None
    attn_k_norm: Optional[DeviceBuffer] = None
    attn_gate: Optional[DeviceBuffer] = None
    attn_gate_type: int = 0
    # Muse-Glimmer post-norms (eps = 1e-8)
    attn_post_norm: Optional[DeviceBuffer] = None
    ffn_post_norm: Optional[DeviceBuffer] = None
    # Qwen3.8 Gated DeltaNet tensors
    w_qkv: Optional[DeviceBuffer] = None
    w_qkv_type: int = 0
    ssm_gate: Optional[DeviceBuffer] = None
    ssm_gate_type: int = 0
    ssm_alpha: Optional[DeviceBuffer] = None
    ssm_alpha_type: int = 0
    ssm_beta: Optional[DeviceBuffer] = None
    ssm_beta_type: int = 0
    ssm_a: Optional[DeviceBuffer] = None
    ssm_dt: Optional[DeviceBuffer] = None
    ssm_conv1d: Optional[DeviceBuffer] = None
    ssm_norm: Optional[DeviceBuffer] = None
    ssm_out: Optional[DeviceBuffer] = None
    ssm_out_type: int = 0
    conv_state: Optional[DeviceBuffer] = None
    ssm_state: Optional[DeviceBuffer] = None


def swa_capacity(max_ctx: int, window: int, chunk: int) -> int:
    """Stores for all rows in a prefill chunk happen before attention reads row zero."""
    if min(max_ctx, chunk) <= 0:
        raise ValueError("Expected positive context and prefill chunk")
    if window <= 0:
        return max_ctx
    # Round rings up for bitmask indexing. A full cache never wraps.
    return min(max_ctx, 1 << (window + chunk - 2).bit_length())


def reusable_prefix(prefix: int, written: int, capacity: int, window: int) -> int:
    """Do not rewind past the oldest surviving key needed by the first new query."""
    if written > capacity and prefix - window + 1 < written - capacity:
        return 0
    return prefix


class MagmaEngine:
    """Native AMD RDNA3 (gfx1100) GGUF inference engine."""

    def __init__(
        self,
        model_path: str | Path,
        max_ctx: int = 4096,
        prefill_chunk: int = 512,
        gemv_mode: str = "auto",
        use_hip_graph: bool = True,
        use_blas: bool = True,
        blas_min_m: int = 16,
        gdn_head_mode: int = 0,
        runtime: Optional[AmdRuntime] = None,
        compact_swa: bool = True,
    ):
        self.model_path = Path(model_path)
        self.rt = runtime or AmdRuntime()
        self._owns_rt = runtime is None
        self.use_hip_graph = use_hip_graph
        self.gemv_mode = gemv_mode
        self.blas_min_m = blas_min_m
        self.gdn_head_mode = gdn_head_mode

        self.blas: Optional[RocBlas] = try_create_rocblas(self.rt) if use_blas else None
        self.use_blas = self.blas is not None
        self.prefill_chunk = max(1, prefill_chunk if self.use_blas else min(prefill_chunk, 64))

        t0 = time.perf_counter()
        self.kernels, _ = self.rt.load_kernels(KERNEL_SOURCE, KERNEL_NAMES)
        self.compile_seconds = time.perf_counter() - t0

        t1 = time.perf_counter()
        with GGUFFile(self.model_path) as gg:
            self.cfg = self._read_config(gg)
            self.max_ctx = min(max_ctx, self.cfg.max_ctx_train)
            window = self.cfg.swa_window if compact_swa and self.cfg.arch == "muse-glimmer" else 0
            self.swa_ctx = swa_capacity(self.max_ctx, window, self.prefill_chunk)
            self.tokenizer = ByteBPETokenizer(gg.metadata)
            self._load_weights(gg)
        self.load_seconds = time.perf_counter() - t1

        self._alloc_scratch()
        self._cached_tokens: list[int] = []
        self._swa_high_water = 0
        self._decode_graph: Optional[c_void_p] = None
        self._q4k_kernel_name = self._pick_q4k_kernel(gemv_mode)
        self._q4k_down_kernel_name = self._pick_q4k_down_kernel()
        self._lm_head_kernel_name = self._pick_lm_head_kernel()

        self.last_stats: dict[str, float | int | str | bool] = {}
        self.weight_bytes_per_token = self._compute_bytes_per_token()

    def _read_config(self, gg: GGUFFile) -> ModelConfig:
        m = gg.metadata
        arch = str(m["general.architecture"])
        if arch not in ("qwen2", "llama", "muse-glimmer", "qwen35"):
            raise ValueError(
                f"Magma v4 supports 'qwen2', 'llama', 'muse-glimmer', and 'qwen35' GGUFs (got '{arch}')."
            )
        n_embd = int(m[f"{arch}.embedding_length"])
        n_head = int(m[f"{arch}.attention.head_count"])
        n_kv_head = int(m[f"{arch}.attention.head_count_kv"])
        head_dim = int(m.get(f"{arch}.attention.key_length", n_embd // n_head))
        q_dim = n_head * head_dim
        block_count = int(m[f"{arch}.block_count"])
        nextn = int(m.get(f"{arch}.nextn_predict_layers", 0))
        n_layers = block_count - nextn
        vocab_size = len(m["tokenizer.ggml.tokens"])
        rms_eps = float(m.get(f"{arch}.attention.layer_norm_rms_epsilon", 1e-6))
        rope_base = float(m.get(f"{arch}.rope.freq_base", 10000.0))

        if arch == "muse-glimmer":
            swa_win = int(m.get(f"{arch}.attention.sliding_window", 0))
            pat = tuple(bool(x) for x in m.get(f"{arch}.attention.sliding_window_pattern", []))
            if len(pat) < n_layers:
                pat = tuple(((i + 1) % 4 != 0) for i in range(n_layers))
            return ModelConfig(
                arch=arch,
                name=str(m.get("general.name", self.model_path.stem)),
                n_layers=n_layers,
                n_embd=n_embd,
                n_ff=int(m[f"{arch}.feed_forward_length"]),
                n_head=n_head,
                n_kv_head=n_kv_head,
                head_dim=head_dim,
                q_dim=q_dim,
                vocab_size=vocab_size,
                max_ctx_train=int(m.get(f"{arch}.context_length", 32768)),
                rms_eps=rms_eps,
                rope_freq_base=rope_base,
                rope_mode=1,  # LLAMA_ROPE_TYPE_NORM (interleaved)
                swa_window=swa_win,
                swa_pattern=pat,
                post_norm_eps=1e-8,
                logit_scale=float(m.get(f"{arch}.logit_scale", 1.0)),
                final_logit_softcap=float(m.get(f"{arch}.final_logit_softcapping", 0.0)),
                n_rot=head_dim,
            )

        if arch == "qwen35":
            n_rot = int(m.get(f"{arch}.rope.dimension_count", head_dim))
            ssm_k = int(m.get(f"{arch}.ssm.conv_kernel", 4))
            ssm_s = int(m.get(f"{arch}.ssm.state_size", 128))
            ssm_g = int(m.get(f"{arch}.ssm.group_count", 16))
            ssm_dt = int(m.get(f"{arch}.ssm.time_step_rank", 48))
            ssm_in = int(m.get(f"{arch}.ssm.inner_size", ssm_s * ssm_dt))
            conv_dim = 2 * ssm_g * ssm_s + ssm_in
            return ModelConfig(
                arch=arch,
                name=str(m.get("general.name", self.model_path.stem)),
                n_layers=n_layers,
                n_embd=n_embd,
                n_ff=int(m[f"{arch}.feed_forward_length"]),
                n_head=n_head,
                n_kv_head=n_kv_head,
                head_dim=head_dim,
                q_dim=q_dim,
                vocab_size=vocab_size,
                max_ctx_train=int(m.get(f"{arch}.context_length", 32768)),
                rms_eps=rms_eps,
                rope_freq_base=rope_base,
                rope_mode=0,  # IMROPE split-half on first n_rot dims
                n_rot=n_rot,
                full_attn_interval=int(m.get(f"{arch}.full_attention_interval", 4)),
                ssm_conv_kernel=ssm_k,
                ssm_state_size=ssm_s,
                ssm_group_count=ssm_g,
                ssm_dt_rank=ssm_dt,
                ssm_inner_size=ssm_in,
                ssm_conv_dim=conv_dim,
                has_recurrent=True,
            )

        return ModelConfig(
            arch=arch,
            name=str(m.get("general.name", self.model_path.stem)),
            n_layers=n_layers,
            n_embd=n_embd,
            n_ff=int(m[f"{arch}.feed_forward_length"]),
            n_head=n_head,
            n_kv_head=n_kv_head,
            head_dim=head_dim,
            q_dim=q_dim,
            vocab_size=vocab_size,
            max_ctx_train=int(m.get(f"{arch}.context_length", 32768)),
            rms_eps=rms_eps,
            rope_freq_base=rope_base,
            rope_mode=0 if arch == "qwen2" else 1,
            n_rot=head_dim,
        )

    def _upload(self, gg: GGUFFile, name: str) -> tuple[DeviceBuffer, int]:
        info = gg.tensors[name]
        if info.ttype not in (GGML_TYPE_F32, GGML_TYPE_Q4_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0):
            raise ValueError(f"Tensor {name} has unsupported quant type {info.ttype}")
        return gg.read_tensor_to_device(name, self.rt, self._pin_ptr, self._pin_arr)

    def _upload_opt(self, gg: GGUFFile, name: str) -> Optional[DeviceBuffer]:
        if name not in gg.tensors:
            return None
        buf, _ = self._upload(gg, name)
        return buf

    def _load_weights(self, gg: GGUFFile) -> None:
        self._pin_ptr, self._pin_arr = self.rt.alloc_pinned(64 * 1024 * 1024)
        try:
            self._load_weights_inner(gg)
        finally:
            self.rt.free_pinned(self._pin_ptr)
            self._pin_ptr = None
            self._pin_arr = None

    def _load_weights_inner(self, gg: GGUFFile) -> None:
        c = self.cfg
        self.token_embd, self.token_embd_type = self._upload(gg, "token_embd.weight")
        if "output.weight" in gg.tensors:
            self.output_w, self.output_w_type = self._upload(gg, "output.weight")
        else:
            self.output_w = self.token_embd
            self.output_w_type = self.token_embd_type
        self.output_norm, _ = self._upload(gg, "output_norm.weight")
        self.rope_freqs = self._upload_opt(gg, "rope_freqs.weight")

        kv_dim = c.n_kv_head * c.head_dim
        kv_bytes = kv_dim * self.max_ctx * 2  # FP16 KV cache

        self.layers: list[LayerWeights] = []
        for i in range(c.n_layers):
            p = f"blk.{i}."
            attn_norm, _ = self._upload(gg, p + "attn_norm.weight")
            wg, wg_t = self._upload(gg, p + "ffn_gate.weight")
            wu, wu_t = self._upload(gg, p + "ffn_up.weight")
            wd, wd_t = self._upload(gg, p + "ffn_down.weight")

            if c.arch == "qwen35":
                ffn_norm, _ = self._upload(gg, p + "post_attention_norm.weight")
                is_full = ((i + 1) % c.full_attn_interval == 0)
                if is_full:
                    wq, wq_t = self._upload(gg, p + "attn_q.weight")
                    wk, wk_t = self._upload(gg, p + "attn_k.weight")
                    wv, wv_t = self._upload(gg, p + "attn_v.weight")
                    wo, wo_t = self._upload(gg, p + "attn_output.weight")
                    qn, _ = self._upload(gg, p + "attn_q_norm.weight")
                    kn, _ = self._upload(gg, p + "attn_k_norm.weight")
                    self.layers.append(LayerWeights(
                        attn_norm=attn_norm, ffn_norm=ffn_norm,
                        w_gate=wg, w_gate_type=wg_t, w_up=wu, w_up_type=wu_t, w_down=wd, w_down_type=wd_t,
                        is_full_attn=True,
                        wq=wq, wq_type=wq_t, wk=wk, wk_type=wk_t, wv=wv, wv_type=wv_t, wo=wo, wo_type=wo_t,
                        attn_q_norm=qn, attn_k_norm=kn,
                        k_cache=self.rt.alloc(kv_bytes), v_cache=self.rt.alloc(kv_bytes),
                    ))
                else:
                    wqkv, wqkv_t = self._upload(gg, p + "attn_qkv.weight")
                    sg, sg_t = self._upload(gg, p + "attn_gate.weight")
                    sa, sa_t = self._upload(gg, p + "ssm_alpha.weight")
                    sb, sb_t = self._upload(gg, p + "ssm_beta.weight")
                    ssm_a, _ = self._upload(gg, p + "ssm_a")
                    ssm_dt, _ = self._upload(gg, p + "ssm_dt.bias")
                    ssm_conv, _ = self._upload(gg, p + "ssm_conv1d.weight")
                    ssm_norm, _ = self._upload(gg, p + "ssm_norm.weight")
                    ssm_out, ssm_out_t = self._upload(gg, p + "ssm_out.weight")
                    conv_st = self.rt.alloc(c.ssm_conv_dim * (c.ssm_conv_kernel - 1) * 4, zero=True)
                    ssm_st = self.rt.alloc(c.ssm_dt_rank * c.ssm_state_size * c.ssm_state_size * 4, zero=True)
                    self.layers.append(LayerWeights(
                        attn_norm=attn_norm, ffn_norm=ffn_norm,
                        w_gate=wg, w_gate_type=wg_t, w_up=wu, w_up_type=wu_t, w_down=wd, w_down_type=wd_t,
                        is_full_attn=False,
                        w_qkv=wqkv, w_qkv_type=wqkv_t,
                        ssm_gate=sg, ssm_gate_type=sg_t,
                        ssm_alpha=sa, ssm_alpha_type=sa_t,
                        ssm_beta=sb, ssm_beta_type=sb_t,
                        ssm_a=ssm_a, ssm_dt=ssm_dt, ssm_conv1d=ssm_conv, ssm_norm=ssm_norm,
                        ssm_out=ssm_out, ssm_out_type=ssm_out_t,
                        conv_state=conv_st, ssm_state=ssm_st,
                    ))
                continue

            # qwen2 / llama / muse-glimmer
            ffn_norm, _ = self._upload(gg, p + "ffn_norm.weight")
            wq, wq_t = self._upload(gg, p + "attn_q.weight")
            wk, wk_t = self._upload(gg, p + "attn_k.weight")
            wv, wv_t = self._upload(gg, p + "attn_v.weight")
            wo, wo_t = self._upload(gg, p + "attn_output.weight")
            sliding = bool(c.swa_pattern and c.swa_pattern[i])
            kv_bytes = kv_dim * (self.swa_ctx if sliding else self.max_ctx) * 2
            lw = LayerWeights(
                attn_norm=attn_norm, ffn_norm=ffn_norm,
                w_gate=wg, w_gate_type=wg_t, w_up=wu, w_up_type=wu_t, w_down=wd, w_down_type=wd_t,
                is_full_attn=True,
                is_swa=sliding,
                wq=wq, wq_type=wq_t, bq=self._upload_opt(gg, p + "attn_q.bias"),
                wk=wk, wk_type=wk_t, bk=self._upload_opt(gg, p + "attn_k.bias"),
                wv=wv, wv_type=wv_t, bv=self._upload_opt(gg, p + "attn_v.bias"),
                wo=wo, wo_type=wo_t,
                k_cache=self.rt.alloc(kv_bytes), v_cache=self.rt.alloc(kv_bytes),
            )
            if c.arch == "muse-glimmer":
                lw.attn_q_norm, _ = self._upload(gg, p + "attn_q_norm.weight")
                lw.attn_k_norm, _ = self._upload(gg, p + "attn_k_norm.weight")
                lw.attn_gate, lw.attn_gate_type = self._upload(gg, p + "attn_gate.weight")
                lw.attn_post_norm, _ = self._upload(gg, p + "post_attention_norm.weight")
                lw.ffn_post_norm, _ = self._upload(gg, p + "post_ffw_norm.weight")
            self.layers.append(lw)

        self.vram_used_bytes = self.rt.allocated_bytes

    def _alloc_scratch(self) -> None:
        c = self.cfg
        m = self.prefill_chunk
        kv_dim = c.n_kv_head * c.head_dim
        max_k = max(c.n_embd, c.n_ff, c.q_dim, c.ssm_inner_size, c.ssm_conv_dim)
        max_out = max(c.n_embd, c.n_ff, c.q_dim, c.q_dim * 2 if c.arch == "qwen35" else 0, c.ssm_conv_dim)

        self.d_x = self.rt.alloc(m * c.n_embd * 4)
        self.d_xn = self.rt.alloc(m * c.n_embd * 4)
        self.d_xq = self.rt.alloc(m * (max_k // 32) * 40)
        self.d_q = self.rt.alloc(m * c.q_dim * 4)
        self.d_k = self.rt.alloc(m * kv_dim * 4)
        self.d_v = self.rt.alloc(m * kv_dim * 4)
        self.d_attn = self.rt.alloc(m * max(c.n_embd, c.q_dim, c.ssm_inner_size) * 4)
        self.d_out_tmp = self.rt.alloc(m * c.n_embd * 4)
        self.d_gate = self.rt.alloc(m * c.n_ff * 4)
        self.d_up = self.rt.alloc(m * c.n_ff * 4)
        self.d_logits = self.rt.alloc(c.vocab_size * 4)

        # Extra scratch for attention gates & Qwen3.8 DeltaNet
        if c.arch in ("muse-glimmer", "qwen35"):
            self.d_ag = self.rt.alloc(m * max(c.q_dim, c.ssm_inner_size) * 4)
        else:
            self.d_ag = None
        if c.arch == "qwen35":
            self.d_qg = self.rt.alloc(m * 2 * c.q_dim * 4)
            self.d_conv_in = self.rt.alloc(m * c.ssm_conv_dim * 4)
            self.d_conv_out = self.rt.alloc(m * c.ssm_conv_dim * 4)
            self.d_ssm_y = self.rt.alloc(m * c.ssm_inner_size * 4)
            self.d_beta_raw = self.rt.alloc(m * c.ssm_dt_rank * 4)
            self.d_alpha_raw = self.rt.alloc(m * c.ssm_dt_rank * 4)
            self.d_beta_ssm = self.rt.alloc(m * c.ssm_dt_rank * 4)
            self.d_g_ssm = self.rt.alloc(m * c.ssm_dt_rank * 4)

        # rocBLAS FP16 WMMA scratch (never dequantize LM head!)
        if self.use_blas:
            max_w_elems = max(
                c.n_ff * c.n_embd,
                c.n_embd * max(c.q_dim * (2 if c.arch == "qwen35" else 1), c.ssm_conv_dim),
            )
            self.d_w_f16 = self.rt.alloc(max_w_elems * 2)
            self.d_x_f16 = self.rt.alloc(m * max_k * 2)
            self.d_y_f16 = self.rt.alloc(m * max_out * 2)
            self.d_y2_f16 = self.rt.alloc(m * max(c.n_ff, c.q_dim) * 2)
        else:
            self.d_w_f16 = self.d_x_f16 = self.d_y_f16 = self.d_y2_f16 = None

        # Scratch shared by all layers. The graph only launches blocks for
        # the current query length, while the cache holds the full context.
        self._tiled_attention = (c.arch == "muse-glimmer" and c.head_dim == 128
                                 and c.swa_window == 2048 and self.rt.arch.startswith("gfx11"))
        self._score_pitch = 0
        if self._tiled_attention:
            self._score_limit = ((self.max_ctx + 127) // 128) * 128
            self._scores = self.rt.alloc(c.n_head * self._score_limit * 4)
            self._peaks = self.rt.alloc(c.n_head * 16 * 4)
        self.d_tok = self.rt.alloc(4)
        self.d_pos = self.rt.alloc(4)
        self.d_out_tok = self.rt.alloc(4)
        self._candidate_cap = 2048
        self._candidate_buf = self.rt.alloc(4 + 8 * self._candidate_cap)
        self.compact_sampling = True
        self.d_toks_batch = self.rt.alloc(m * 4)
        self.d_zero = self.rt.alloc(4, zero=True)
        self._h_tok = c_int(0)
        self._h_pos = c_int(0)
        self._h_out = c_int(0)
        self._h_logits = (c_float * c.vocab_size)()
        self.vram_used_bytes = self.rt.allocated_bytes

    def _compute_bytes_per_token(self) -> int:
        total = self.output_w.nbytes
        for lw in self.layers:
            total += lw.w_gate.nbytes + lw.w_up.nbytes + lw.w_down.nbytes
            if lw.is_full_attn:
                total += lw.wq.nbytes + lw.wk.nbytes + lw.wv.nbytes + lw.wo.nbytes
                if lw.attn_gate is not None:
                    total += lw.attn_gate.nbytes
            else:
                total += (
                    lw.w_qkv.nbytes + lw.ssm_gate.nbytes
                    + lw.ssm_alpha.nbytes + lw.ssm_beta.nbytes + lw.ssm_out.nbytes
                )
        return total

    def _pick_q4k_kernel(self, mode: str) -> str:
        if mode in ("gemv_q4k_u4_nr1", "gemv_q4k_u4_nr2", "gemv_q4k_u4_nr4", "gemv_q4k_u4_2wpr", "gemv_q4k_u4_4wpr"):
            return mode
        # Cold-GDDR6 verified picks:
        # - Muse 6656x4096: 4wpr hits 721.7 GB/s (vs 507.3 2wpr / 511.9 nr4)
        # - Qwen3.8 5120x6144: 2wpr hits 599.0 GB/s (vs 547.5 4wpr / 557.3 nr1)
        if self.cfg.n_embd >= 6144:
            return "gemv_q4k_u4_4wpr"
        if self.cfg.n_embd >= 4096:
            return "gemv_q4k_u4_2wpr"
        target = next((lw for lw in self.layers if lw.is_full_attn and lw.wo_type == GGML_TYPE_Q4_K), None)
        if target is None:
            return "gemv_q4k_u4_nr1"
        M, K, hb = c_int(self.cfg.n_embd), c_int(self.cfg.q_dim), c_int(0)
        candidates = [
            ("gemv_q4k_u4_nr1", ((self.cfg.n_embd + 7) // 8, 1, 1), (256, 1, 1)),
            ("gemv_q4k_u4_nr2", ((self.cfg.n_embd + 15) // 16, 1, 1), (256, 1, 1)),
            ("gemv_q4k_u4_nr4", ((self.cfg.n_embd + 15) // 16, 1, 1), (128, 1, 1)),
        ]
        best_name, best_ms = "gemv_q4k_u4_nr1", 1e9
        for name, grid, block in candidates:
            kn = self.kernels[name]
            args = [target.wo.ptr, self.d_xq.ptr, self.d_zero.ptr, self.d_out_tmp.ptr, M, K, hb]
            ms = self.rt.time_gpu(lambda: kn.launch(grid, block, args, stream=self.rt.stream), warmup=3, iters=15)
            if ms < best_ms:
                best_ms, best_name = ms, name
        return best_name

    def _pick_q4k_down_kernel(self) -> str:
        target = next((lw for lw in self.layers if lw.w_down_type == GGML_TYPE_Q4_K), None)
        if target is None:
            return self._q4k_kernel_name
        # On tall-K small-M shapes (K >= 2*M), split-wave 2wpr avoids warm-cache autotune bias
        # and measured fastest on cold GDDR6 (793.7 vs 743.9 nr1 vs 731.7 nr2 GB/s on Muse 6656x19968).
        if self.cfg.n_ff >= 2 * self.cfg.n_embd:
            return "gemv_q4k_u4_2wpr"
        M, K, hb = c_int(self.cfg.n_embd), c_int(self.cfg.n_ff), c_int(0)
        candidates = [
            ("gemv_q4k_u4_nr1", ((self.cfg.n_embd + 7) // 8, 1, 1), (256, 1, 1)),
            ("gemv_q4k_u4_2wpr", ((self.cfg.n_embd + 3) // 4, 1, 1), (256, 1, 1)),
            ("gemv_q4k_u4_nr2", ((self.cfg.n_embd + 15) // 16, 1, 1), (256, 1, 1)),
        ]
        best_name, best_ms = "gemv_q4k_u4_2wpr", 1e9
        for name, grid, block in candidates:
            kn = self.kernels[name]
            args = [target.w_down.ptr, self.d_xq.ptr, self.d_zero.ptr, self.d_out_tmp.ptr, M, K, hb]
            ms = self.rt.time_gpu(lambda: kn.launch(grid, block, args, stream=self.rt.stream), warmup=3, iters=15)
            if ms < best_ms:
                best_ms, best_name = ms, name
        return best_name

    def _pick_lm_head_kernel(self) -> str:
        M, K, hb = c_int(self.cfg.vocab_size), c_int(self.cfg.n_embd), c_int(0)
        if self.output_w_type == GGML_TYPE_Q8_0:
            candidates = [
                ("gemv_q8_0_sd4_nr1", ((self.cfg.vocab_size + 7) // 8, 1, 1), (256, 1, 1)),
                ("gemv_q8_0_sd4_nr2", ((self.cfg.vocab_size + 15) // 16, 1, 1), (256, 1, 1)),
            ]
        else:
            candidates = [
                ("gemv_q6k_sd4_nr1", ((self.cfg.vocab_size + 7) // 8, 1, 1), (256, 1, 1)),
                ("gemv_q6k_sd4_nr2", ((self.cfg.vocab_size + 15) // 16, 1, 1), (256, 1, 1)),
            ]
        best_name, best_ms = candidates[0][0], 1e9
        for name, grid, block in candidates:
            kn = self.kernels[name]
            args = [self.output_w.ptr, self.d_xq.ptr, self.d_zero.ptr, self.d_logits.ptr, M, K, hb]
            ms = self.rt.time_gpu(lambda: kn.launch(grid, block, args, stream=self.rt.stream), warmup=4, iters=20)
            if ms < best_ms:
                best_ms, best_name = ms, name
        return best_name

    def _launch_gemv(self, W: c_void_p, w_type: int, xq: c_void_p, bias: Optional[c_void_p], out: c_void_p, M: int, K: int, q4k_override: Optional[str] = None) -> None:
        st = self.rt.stream
        b_ptr = bias if bias is not None else self.d_zero.ptr
        hb = c_int(1 if bias is not None else 0)
        if w_type == GGML_TYPE_Q4_K:
            name = q4k_override or self._q4k_kernel_name
            if name == "gemv_q4k_u4_nr2":
                grid, block = ((M + 15) // 16, 1, 1), (256, 1, 1)
            elif name == "gemv_q4k_u4_nr4":
                grid, block = ((M + 15) // 16, 1, 1), (128, 1, 1)
            elif name == "gemv_q4k_u4_2wpr":
                grid, block = ((M + 3) // 4, 1, 1), (256, 1, 1)
            elif name == "gemv_q4k_u4_4wpr":
                grid, block = ((M + 1) // 2, 1, 1), (256, 1, 1)
            else:
                name = "gemv_q4k_u4_nr1"
                grid, block = ((M + 7) // 8, 1, 1), (256, 1, 1)
            self.kernels[name].launch(grid, block, [W, xq, b_ptr, out, c_int(M), c_int(K), hb], stream=st)
        elif w_type == GGML_TYPE_Q6_K:
            self.kernels["gemv_q6k_sd4_nr1"].launch(((M + 7) // 8, 1, 1), (256, 1, 1), [W, xq, b_ptr, out, c_int(M), c_int(K), hb], stream=st)
        else:
            self.kernels["gemv_q8_0_sd4_nr1"].launch(((M + 7) // 8, 1, 1), (256, 1, 1), [W, xq, b_ptr, out, c_int(M), c_int(K), hb], stream=st)

    def _launch_gemm_b8(self, W: c_void_p, w_type: int, xq: c_void_p, bias: Optional[c_void_p], out: c_void_p, N: int, K: int, M: int, add_to_y: int = 0) -> None:
        if w_type == GGML_TYPE_Q4_K:
            kn = self.kernels["gemm_q4k_q8_1_b8"]
        elif w_type == GGML_TYPE_Q6_K:
            kn = self.kernels["gemm_q6k_q8_1_b8"]
        else:
            kn = self.kernels["gemm_q8_0_q8_1_b8"]
        kn.launch(
            ((N + 7) // 8, (M + 7) // 8, 1), (256, 1, 1),
            [W, xq, bias if bias is not None else self.d_zero.ptr, out, c_int(N), c_int(K), c_int(M), c_int(1 if bias is not None else 0), c_int(add_to_y)],
            stream=self.rt.stream,
        )

    def _dequant_to_f16(self, W: c_void_p, w_type: int, N: int, K: int) -> None:
        st = self.rt.stream
        ne = N * K
        if w_type == GGML_TYPE_Q4_K:
            n_sb = ne >> 8
            self.kernels["dequant_q4k_to_f16"].launch(((n_sb + 7) // 8, 1, 1), (256, 1, 1), [W, self.d_w_f16.ptr, c_int(n_sb)], stream=st)
        elif w_type == GGML_TYPE_Q6_K:
            n_sb = ne >> 8
            self.kernels["dequant_q6k_to_f16"].launch(((n_sb + 7) // 8, 1, 1), (256, 1, 1), [W, self.d_w_f16.ptr, c_int(n_sb)], stream=st)
        else:
            n_blk = ne >> 5
            self.kernels["dequant_q8_0_to_f16"].launch(((n_blk + 7) // 8, 1, 1), (256, 1, 1), [W, self.d_w_f16.ptr, c_int(n_blk)], stream=st)

    def _blas_proj(self, W: c_void_p, w_type: int, X_f16: c_void_p, Y_f16: c_void_p, N: int, K: int, M: int) -> None:
        self._dequant_to_f16(W, w_type, N, K)
        self.blas.hgemm_nt(self.d_w_f16.ptr, X_f16, Y_f16, N, M, K, accumulate=False)

    def _embed_dyn(self, out_ptr: c_void_p) -> None:
        c = self.cfg
        name = "embed_q6k_dyn" if self.token_embd_type == GGML_TYPE_Q6_K else ("embed_q8_0_dyn" if self.token_embd_type == GGML_TYPE_Q8_0 else "embed_q4k_dyn")
        self.kernels[name].launch(((c.n_embd + 255) // 256, 1, 1), (256, 1, 1), [self.token_embd.ptr, self.d_tok.ptr, out_ptr, c_int(c.n_embd)], stream=self.rt.stream)

    def _embed_batch(self, out_ptr: c_void_p, M: int) -> None:
        c = self.cfg
        name = "embed_q6k_batch" if self.token_embd_type == GGML_TYPE_Q6_K else ("embed_q8_0_batch" if self.token_embd_type == GGML_TYPE_Q8_0 else "embed_q4k_batch")
        self.kernels[name].launch(((c.n_embd + 255) // 256, M, 1), (256, 1, 1), [self.token_embd.ptr, self.d_toks_batch.ptr, out_ptr, c_int(c.n_embd), c_int(M)], stream=self.rt.stream)

    def _launch_rmsnorm_q8_1(self, x_ptr: c_void_p, w_ptr: c_void_p, yq_ptr: c_void_p) -> None:
        c = self.cfg
        if c.n_embd <= 8192 and (c.n_embd & 31) == 0:
            self.kernels["rmsnorm_q8_1_fast"].launch((1, 1, 1), (1024, 1, 1), [x_ptr, w_ptr, yq_ptr, c_int(c.n_embd), c_float(c.rms_eps)], stream=self.rt.stream)
        else:
            self.kernels["rmsnorm_q8_1"].launch((1, 1, 1), (256, 1, 1), [x_ptr, w_ptr, yq_ptr, c_int(c.n_embd), c_float(c.rms_eps)], stream=self.rt.stream)

    def _launch_add_rmsnorm_q8_1(self, x_ptr: c_void_p, res_ptr: c_void_p, w_ptr: c_void_p, yq_ptr: c_void_p) -> None:
        c = self.cfg
        if c.n_embd <= 8192 and (c.n_embd & 31) == 0:
            self.kernels["add_rmsnorm_q8_1_fast"].launch((1, 1, 1), (1024, 1, 1), [x_ptr, res_ptr, w_ptr, yq_ptr, c_int(c.n_embd), c_float(c.rms_eps)], stream=self.rt.stream)
        else:
            self.kernels["add_rmsnorm_q8_1"].launch((1, 1, 1), (256, 1, 1), [x_ptr, res_ptr, w_ptr, yq_ptr, c_int(c.n_embd), c_float(c.rms_eps)], stream=self.rt.stream)

    def _launch_lm_head_and_finalize(self, last_x_ptr: c_void_p, use_add: bool = False, prev_post_norm_w: Optional[c_void_p] = None) -> None:
        c = self.cfg
        ks = self.kernels
        st = self.rt.stream
        embd_c = c_int(c.n_embd)
        vocab_c = c_int(c.vocab_size)
        if prev_post_norm_w is not None and c.n_embd <= 8192 and (c.n_embd & 31) == 0:
            ks["post_norm_add_rmsnorm_q8_1"].launch(
                (1, 1, 1), (1024, 1, 1),
                [last_x_ptr, self.d_out_tmp.ptr, prev_post_norm_w, self.output_norm.ptr, self.d_xq.ptr, embd_c, c_float(c.post_norm_eps), c_float(c.rms_eps)],
                stream=st,
            )
        elif use_add:
            self._launch_add_rmsnorm_q8_1(last_x_ptr, self.d_attn.ptr, self.output_norm.ptr, self.d_xq.ptr)
        else:
            self._launch_rmsnorm_q8_1(last_x_ptr, self.output_norm.ptr, self.d_xq.ptr)
        lm_k = self._lm_head_kernel_name
        lm_grid = ((c.vocab_size + 15) // 16, 1, 1) if lm_k.endswith("_nr2") else ((c.vocab_size + 7) // 8, 1, 1)
        ks[lm_k].launch(lm_grid, (256, 1, 1), [self.output_w.ptr, self.d_xq.ptr, self.d_zero.ptr, self.d_logits.ptr, vocab_c, embd_c, c_int(0)], stream=st)
        if c.logit_scale != 1.0 or c.final_logit_softcap > 0.0:
            ks["softcap_scale_logits"].launch(
                ((c.vocab_size + 255) // 256, 1, 1), (256, 1, 1),
                [self.d_logits.ptr, vocab_c, c_float(c.logit_scale), c_float(c.final_logit_softcap)],
                stream=st,
            )
        ks["argmax_f32"].launch((1, 1, 1), (256, 1, 1), [self.d_logits.ptr, self.d_out_tok.ptr, vocab_c], stream=st)

    def _launch_ffn_decode_fused(self, lw: LayerWeights, out_ptr: c_void_p, q4k_down_k: str) -> None:
        c = self.cfg
        ks = self.kernels
        st = self.rt.stream
        ff_c = c_int(c.n_ff)
        embd_c = c_int(c.n_embd)
        # On large models (n_embd >= 4096), fused Q8_1 (1024t) beats separate silu+quantize on cold GDDR6;
        # on smaller models (Qwen2.5-3B / Llama-3.2-3B), 256t u4+quantize has far higher WGP occupancy!
        if (c.n_embd >= 4096) and (c.n_ff % 32 == 0) and (c.n_embd % 256 == 0) and lw.w_gate_type == GGML_TYPE_Q4_K and lw.w_up_type == GGML_TYPE_Q4_K:
            ks["fused_gate_up_silu_q8_1_nr1"].launch(
                (c.n_ff // 32, 1, 1), (1024, 1, 1),
                [lw.w_gate.ptr, lw.w_up.ptr, self.d_xq.ptr, self.d_gate.ptr, ff_c, embd_c],
                stream=st,
            )
            self._launch_gemv(lw.w_down.ptr, lw.w_down_type, self.d_gate.ptr, None, out_ptr, c.n_embd, c.n_ff, q4k_override=q4k_down_k)
        else:
            ks["fused_gate_up_silu_u4"].launch(((c.n_ff + 7) // 8, 1, 1), (256, 1, 1), [lw.w_gate.ptr, lw.w_up.ptr, self.d_xq.ptr, self.d_gate.ptr, ff_c, embd_c], stream=st)
            ks["quantize_q8_1"].launch(((c.n_ff + 255) // 256, 1, 1), (256, 1, 1), [self.d_gate.ptr, self.d_xq.ptr, ff_c], stream=st)
            self._launch_gemv(lw.w_down.ptr, lw.w_down_type, self.d_xq.ptr, None, out_ptr, c.n_embd, c.n_ff, q4k_override=q4k_down_k)

    def _record_decode_step(self) -> None:
        """Emit all GPU kernels for 1 full decode step + GPU argmax (HIP Graph safe)."""
        c = self.cfg
        ks = self.kernels
        st = self.rt.stream
        kv_dim = c.n_kv_head * c.head_dim
        scale_c = c_float(1.0 / math.sqrt(c.head_dim))
        has_freqs = c_int(1 if self.rope_freqs is not None else 0)
        freqs_ptr = self.rope_freqs.ptr if self.rope_freqs is not None else self.d_zero.ptr
        eps_c = c_float(c.rms_eps)
        embd_c = c_int(c.n_embd)
        qd_c = c_int(c.q_dim)
        nh_c = c_int(c.n_head)
        nkv_c = c_int(c.n_kv_head)
        hd_c = c_int(c.head_dim)
        mctx_c = c_int(self.max_ctx)
        fbase_c = c_float(c.rope_freq_base)
        rmode_c = c_int(c.rope_mode)
        q4k_k = self._q4k_kernel_name
        q4k_down_k = self._q4k_down_kernel_name

        # 1. Token embedding
        if c.arch == "muse-glimmer":
            self._embed_dyn(self.d_xn.ptr)
            ks["rmsnorm_unit_batch"].launch((1, 1, 1), (256, 1, 1), [self.d_xn.ptr, self.d_x.ptr, embd_c, eps_c], stream=st)
        else:
            self._embed_dyn(self.d_x.ptr)

        # 2. Layers
        for i, lw in enumerate(self.layers):
            if c.arch == "muse-glimmer":
                mctx_c = c_int(self.swa_ctx if lw.is_swa else self.max_ctx)
                if i == 0:
                    self._launch_rmsnorm_q8_1(self.d_x.ptr, lw.attn_norm.ptr, self.d_xq.ptr)
                else:
                    # FUSED previous layer's FFN post_norm_add + current layer's attn pre_norm + Q8_1!
                    ks["post_norm_add_rmsnorm_q8_1"].launch(
                        (1, 1, 1), (1024, 1, 1),
                        [self.d_x.ptr, self.d_out_tmp.ptr, self.layers[i - 1].ffn_post_norm.ptr, lw.attn_norm.ptr,
                         self.d_xq.ptr, embd_c, c_float(c.post_norm_eps), eps_c],
                        stream=st,
                    )
                # FUSED Q + K + V + attn_gate (1 launch instead of 2!)
                ks["fused_qkvg_u4"].launch(
                    ((c.q_dim + 2 * kv_dim + c.q_dim + 7) // 8, 1, 1), (256, 1, 1),
                    [lw.wq.ptr, lw.wk.ptr, lw.wv.ptr, lw.attn_gate.ptr,
                     self.d_xq.ptr, self.d_q.ptr, self.d_k.ptr, self.d_v.ptr, self.d_ag.ptr,
                     qd_c, c_int(kv_dim), qd_c, embd_c, c_int(lw.wk_type), c_int(lw.wv_type)],
                    stream=st,
                )
                # Muse uses RoPE only on sliding layers. Global layers use
                # normalized Q and K without rotation (refs/muse-glimmer.cpp).
                n_rot = c_int(c.n_rot if lw.is_swa else 0)
                ks["qknorm_rope_kv_store_f16_dyn"].launch(
                    (c.n_head, 1, 1), (c.head_dim, 1, 1),
                    [self.d_q.ptr, self.d_k.ptr, self.d_v.ptr, lw.attn_q_norm.ptr, lw.attn_k_norm.ptr,
                     lw.k_cache.ptr, lw.v_cache.ptr, self.d_pos.ptr,
                     nh_c, nkv_c, hd_c, n_rot, mctx_c, fbase_c, rmode_c, eps_c],
                    stream=st,
                )
                swa_c = c_int(c.swa_window if lw.is_swa else 0)
                if self._score_pitch:
                    pitch = min(self._score_pitch, 2048) if lw.is_swa else self._score_pitch
                    ks["muse_scores"].launch(
                        (c.n_head, pitch // 128, 1), (256, 1, 1),
                        [self.d_q.ptr, lw.k_cache.ptr, self._scores.ptr, self._peaks.ptr,
                         self.d_pos.ptr, c_int(c.n_head // c.n_kv_head), mctx_c, scale_c,
                         swa_c, c_int(pitch)], stream=st,
                    )
                    ks["muse_values"].launch(
                        (c.n_head, 1, 1), (256, 1, 1),
                        [self._scores.ptr, self._peaks.ptr, lw.v_cache.ptr, self.d_attn.ptr,
                         self.d_pos.ptr, c_int(c.n_head // c.n_kv_head), mctx_c,
                         swa_c, c_int(pitch)], stream=st,
                    )
                else:
                    attn = "gqa_attn_decode_128_f16_dyn" if c.head_dim == 128 else "gqa_attn_decode_f16_dyn"
                    ks[attn].launch(
                        (c.n_head, 1, 1), (256, 1, 1),
                        [self.d_q.ptr, lw.k_cache.ptr, lw.v_cache.ptr, self.d_attn.ptr,
                         self.d_pos.ptr, nh_c, nkv_c, hd_c, mctx_c, scale_c, swa_c],
                        stream=st,
                    )
                # FUSED attn * sigmoid(gate) + Q8_1 quantize (1 launch instead of 2!)
                ks["mul_sigmoid_quantize_q8_1"].launch(
                    ((c.q_dim + 255) // 256, 1, 1), (256, 1, 1),
                    [self.d_attn.ptr, self.d_ag.ptr, self.d_xq.ptr, qd_c],
                    stream=st,
                )
                self._launch_gemv(lw.wo.ptr, lw.wo_type, self.d_xq.ptr, None, self.d_out_tmp.ptr, c.n_embd, c.q_dim)
                # FUSED attn post_norm_add + FFN pre_norm + Q8_1 (1 launch instead of 2!)
                ks["post_norm_add_rmsnorm_q8_1"].launch(
                    (1, 1, 1), (1024, 1, 1),
                    [self.d_x.ptr, self.d_out_tmp.ptr, lw.attn_post_norm.ptr, lw.ffn_norm.ptr,
                     self.d_xq.ptr, embd_c, c_float(c.post_norm_eps), eps_c],
                    stream=st,
                )
                # FUSED Gate + Up + SiLU + Q8_1 -> Down!
                self._launch_ffn_decode_fused(lw, self.d_out_tmp.ptr, q4k_down_k)
                continue

            # qwen2 / llama / qwen35 pre-attn norm (1024t register-cached + fused with prev FFN residual!)
            if i == 0:
                self._launch_rmsnorm_q8_1(self.d_x.ptr, lw.attn_norm.ptr, self.d_xq.ptr)
            else:
                self._launch_add_rmsnorm_q8_1(self.d_x.ptr, self.d_attn.ptr, lw.attn_norm.ptr, self.d_xq.ptr)

            if c.arch == "qwen35":
                if lw.is_full_attn:
                    ks["fused_qkv_u4"].launch(
                        ((2 * c.q_dim + 2 * kv_dim + 7) // 8, 1, 1), (256, 1, 1),
                        [lw.wq.ptr, self.d_zero.ptr, lw.wk.ptr, self.d_zero.ptr, lw.wv.ptr, self.d_zero.ptr,
                         self.d_xq.ptr, self.d_qg.ptr, self.d_k.ptr, self.d_v.ptr,
                         c_int(2 * c.q_dim), c_int(kv_dim), embd_c, c_int(lw.wk_type), c_int(lw.wv_type), c_int(0)],
                        stream=st,
                    )
                    ks["split_q_gate_f32"].launch((c.n_head, 1, 1), (256, 1, 1), [self.d_qg.ptr, self.d_q.ptr, self.d_ag.ptr, nh_c, hd_c], stream=st)
                    # FUSED Q-norm + K-norm + partial IMROPE + KV-cache store (1 launch instead of 3!)
                    ks["qknorm_rope_kv_store_f16_dyn"].launch(
                        (c.n_head, 1, 1), (c.head_dim, 1, 1),
                        [self.d_q.ptr, self.d_k.ptr, self.d_v.ptr, lw.attn_q_norm.ptr, lw.attn_k_norm.ptr,
                         lw.k_cache.ptr, lw.v_cache.ptr, self.d_pos.ptr,
                         nh_c, nkv_c, hd_c, c_int(c.n_rot), mctx_c, fbase_c, rmode_c, eps_c],
                        stream=st,
                    )
                    ks["gqa_attn_decode_f16_dyn"].launch(
                        (c.n_head, 1, 1), (256, 1, 1),
                        [self.d_q.ptr, lw.k_cache.ptr, lw.v_cache.ptr, self.d_attn.ptr,
                         self.d_pos.ptr, nh_c, nkv_c, hd_c, mctx_c, scale_c, c_int(0)],
                        stream=st,
                    )
                    ks["mul_sigmoid_quantize_q8_1"].launch(
                        ((c.q_dim + 255) // 256, 1, 1), (256, 1, 1),
                        [self.d_attn.ptr, self.d_ag.ptr, self.d_xq.ptr, qd_c],
                        stream=st,
                    )
                    self._launch_gemv(lw.wo.ptr, lw.wo_type, self.d_xq.ptr, None, self.d_attn.ptr, c.n_embd, c.q_dim)
                else:
                    # Separate Q6_K (w_qkv) & Q4_K (ssm_gate/beta/alpha) beats fused_deltanet_proj_u4
                    # (786.3 vs 750.6 GB/s) by avoiding mixed Q6_K/Q4_K warp tail divergence!
                    self._launch_gemv(lw.w_qkv.ptr, lw.w_qkv_type, self.d_xq.ptr, None, self.d_conv_in.ptr, c.ssm_conv_dim, c.n_embd)
                    self._launch_gemv(lw.ssm_gate.ptr, lw.ssm_gate_type, self.d_xq.ptr, None, self.d_ag.ptr, c.ssm_inner_size, c.n_embd, q4k_override="gemv_q4k_u4_2wpr")
                    self._launch_gemv(lw.ssm_beta.ptr, lw.ssm_beta_type, self.d_xq.ptr, None, self.d_beta_raw.ptr, c.ssm_dt_rank, c.n_embd, q4k_override="gemv_q4k_u4_2wpr")
                    self._launch_gemv(lw.ssm_alpha.ptr, lw.ssm_alpha_type, self.d_xq.ptr, None, self.d_alpha_raw.ptr, c.ssm_dt_rank, c.n_embd, q4k_override="gemv_q4k_u4_2wpr")
                    ks["ssm_conv1d_silu_step"].launch(
                        ((c.ssm_conv_dim + 255) // 256, 1, 1), (256, 1, 1),
                        [self.d_conv_in.ptr, lw.conv_state.ptr, lw.ssm_conv1d.ptr, self.d_conv_out.ptr, c_int(c.ssm_conv_dim)],
                        stream=st,
                    )
                    ks["ssm_gate_beta_f32"].launch(
                        ((c.ssm_dt_rank + 63) // 64, 1, 1), (64, 1, 1),
                        [self.d_beta_raw.ptr, self.d_alpha_raw.ptr, lw.ssm_dt.ptr, lw.ssm_a.ptr, self.d_beta_ssm.ptr, self.d_g_ssm.ptr, c_int(c.ssm_dt_rank), c_int(1)],
                        stream=st,
                    )
                    ks["gated_delta_net_batch"].launch(
                        (c.ssm_dt_rank, 16, 1), (256, 1, 1),
                        [self.d_conv_out.ptr, self.d_g_ssm.ptr, self.d_beta_ssm.ptr, lw.ssm_state.ptr, self.d_ssm_y.ptr,
                         c_int(c.ssm_group_count), c_int(c.ssm_dt_rank), c_int(c.ssm_state_size), c_int(1), eps_c, c_int(self.gdn_head_mode)],
                        stream=st,
                    )
                    # FUSED rmsnorm_gated_silu + quantize_q8_1 (1 launch instead of 2!)
                    ks["rmsnorm_gated_silu_q8_1"].launch(
                        (c.ssm_dt_rank, 1, 1), (128, 1, 1),
                        [self.d_ssm_y.ptr, lw.ssm_norm.ptr, self.d_ag.ptr, self.d_xq.ptr, c_int(c.ssm_dt_rank), eps_c],
                        stream=st,
                    )
                    self._launch_gemv(lw.ssm_out.ptr, lw.ssm_out_type, self.d_xq.ptr, None, self.d_attn.ptr, c.n_embd, c.ssm_inner_size)
            else:
                # Standard qwen2 / llama
                has_qkv_bias = 1 if (lw.bq is not None) else 0
                ks["fused_qkv_u4"].launch(
                    ((c.q_dim + 2 * kv_dim + 7) // 8, 1, 1), (256, 1, 1),
                    [lw.wq.ptr, lw.bq.ptr if lw.bq else self.d_zero.ptr,
                     lw.wk.ptr, lw.bk.ptr if lw.bk else self.d_zero.ptr,
                     lw.wv.ptr, lw.bv.ptr if lw.bv else self.d_zero.ptr,
                     self.d_xq.ptr, self.d_q.ptr, self.d_k.ptr, self.d_v.ptr,
                     qd_c, c_int(kv_dim), embd_c, c_int(lw.wk_type), c_int(lw.wv_type), c_int(has_qkv_bias)],
                    stream=st,
                )
                ks["rope_kv_store_f16_dyn"].launch(
                    (c.n_head, 1, 1), (c.head_dim // 2, 1, 1),
                    [self.d_q.ptr, self.d_k.ptr, self.d_v.ptr, lw.k_cache.ptr, lw.v_cache.ptr,
                     freqs_ptr, self.d_pos.ptr, nh_c, nkv_c, hd_c, mctx_c, fbase_c, rmode_c, has_freqs],
                    stream=st,
                )
                ks["gqa_attn_decode_f16_dyn"].launch(
                    (c.n_head, 1, 1), (256, 1, 1),
                    [self.d_q.ptr, lw.k_cache.ptr, lw.v_cache.ptr, self.d_attn.ptr,
                     self.d_pos.ptr, nh_c, nkv_c, hd_c, mctx_c, scale_c, c_int(0)],
                    stream=st,
                )
                ks["quantize_q8_1"].launch((c.q_dim // 256, 1, 1), (256, 1, 1), [self.d_attn.ptr, self.d_xq.ptr, qd_c], stream=st)
                self._launch_gemv(lw.wo.ptr, lw.wo_type, self.d_xq.ptr, None, self.d_attn.ptr, c.n_embd, c.q_dim, q4k_override="gemv_q4k_u4_2wpr" if c.n_embd <= 2048 else q4k_k)

            self._launch_add_rmsnorm_q8_1(self.d_x.ptr, self.d_attn.ptr, lw.ffn_norm.ptr, self.d_xq.ptr)
            self._launch_ffn_decode_fused(lw, self.d_attn.ptr, q4k_down_k)

        # 3. Final norm + LM head (+ softcap for Muse) + argmax
        if c.arch == "muse-glimmer":
            self._launch_lm_head_and_finalize(self.d_x.ptr, prev_post_norm_w=self.layers[-1].ffn_post_norm.ptr)
        else:
            self._launch_lm_head_and_finalize(self.d_x.ptr, use_add=True)

    def _ensure_decode_graph(self) -> Optional[c_void_p]:
        if not self.use_hip_graph:
            return None
        if self._decode_graph is None:
            self._decode_graph = self.rt.capture_graph(self._record_decode_step)
        return self._decode_graph

    def _sample_from_gpu(self, sampling: Optional[SamplingParams], recent: list[int], rng: random.Random) -> int:
        if sampling is None or sampling.is_greedy_gpu_safe():
            self.rt.sync()
            self.d_out_tok.copy_to_host(self._h_out, 4)
            return int(self._h_out.value)
        # Normal chat uses temperature 0.7. Avoid a Python pass over the entire
        # vocabulary per token. Keep the original CPU sampler (including RNG).
        if (self.compact_sampling and 0 < sampling.temperature <= 4 and not sampling.top_k
                and not sampling.logit_bias and sampling.repeat_penalty == 1
                and not sampling.presence_penalty and not sampling.frequency_penalty):
            buf = self._candidate_buf
            limit = self._candidate_cap
            n = self.cfg.vocab_size
            zero = c_int(0)
            buf.copy_from_host_async(zero, self.rt.stream, 4)
            margin = 18.0 * max(0.05, sampling.temperature) + 0.001
            self.kernels["temperature_candidates"].launch(
                ((n + 255) // 256, 1, 1), (256, 1, 1),
                [self.d_logits.ptr, self.d_out_tok.ptr, buf.ptr, c_int(n), c_float(margin), c_int(limit)],
                stream=self.rt.stream,
            )
            self.rt.sync()
            import struct
            raw = buf.copy_to_host_bytes(4 + 8 * limit)
            count, = struct.unpack_from("i", raw)
            if 0 < count <= limit:
                pairs = sorted(struct.iter_unpack("if", memoryview(raw)[4:4+8*count]))
                ix = sample_logits([v for _, v in pairs], sampling, recent, rng)
                return pairs[ix][0]
        self.rt.sync()
        self.d_logits.copy_to_host(self._h_logits, self.cfg.vocab_size * 4)
        return sample_logits(self._h_logits, sampling, recent, rng)

    def decode_step(
        self,
        tok: int,
        pos: int,
        sampling: Optional[SamplingParams] = None,
        recent_tokens: Optional[list[int]] = None,
        rng: Optional[random.Random] = None,
    ) -> int:
        if not 0 <= pos < self.max_ctx:
            raise ValueError("Decode position outside the context")
        # Rebuild only on a length class change. Avoid thousands of idle
        # workgroups on short prompts, including after a long conversation.
        pitch = 0
        if self._tiled_attention and pos >= 512:
            pitch = min(self._score_limit, 1 << pos.bit_length())
        if self._score_pitch != pitch:
            if self._decode_graph is not None:
                self.rt.destroy_graph(self._decode_graph)
                self._decode_graph = None
            self._score_pitch = pitch
        self._h_tok.value = tok
        self._h_pos.value = pos
        self.d_tok.copy_from_host_async(self._h_tok, self.rt.stream, 4)
        self.d_pos.copy_from_host_async(self._h_pos, self.rt.stream, 4)
        graph = self._ensure_decode_graph()
        if graph is not None:
            self.rt.launch_graph(graph)
        else:
            self._record_decode_step()
        return self._sample_from_gpu(sampling, recent_tokens or [], rng or random.Random())

    def prefill_batch(
        self,
        tokens: list[int],
        start_pos: int,
        sampling: Optional[SamplingParams] = None,
        recent_tokens: Optional[list[int]] = None,
        rng: Optional[random.Random] = None,
    ) -> int:
        """Batched prefill (uses rocBLAS FP16 WMMA for M >= blas_min_m, else quantized b8)."""
        c = self.cfg
        ks = self.kernels
        st = self.rt.stream
        kv_dim = c.n_kv_head * c.head_dim
        scale_c = c_float(1.0 / math.sqrt(c.head_dim))
        has_freqs = c_int(1 if self.rope_freqs is not None else 0)
        freqs_ptr = self.rope_freqs.ptr if self.rope_freqs is not None else self.d_zero.ptr
        eps_c = c_float(c.rms_eps)
        embd_c = c_int(c.n_embd)
        ff_c = c_int(c.n_ff)
        qd_c = c_int(c.q_dim)
        nh_c = c_int(c.n_head)
        nkv_c = c_int(c.n_kv_head)
        hd_c = c_int(c.head_dim)
        mctx_c = c_int(self.max_ctx)
        fbase_c = c_float(c.rope_freq_base)
        rmode_c = c_int(c.rope_mode)

        if not tokens or start_pos < 0 or start_pos + len(tokens) > self.max_ctx:
            raise ValueError("Invalid prefill range")
        offset = 0
        total = len(tokens)
        last_M = 1
        while offset < total:
            chunk = tokens[offset : offset + self.prefill_chunk]
            M = len(chunk)
            if M == 1:
                nxt = self.decode_step(chunk[0], start_pos + offset, sampling=sampling if offset + 1 == total else None, recent_tokens=recent_tokens, rng=rng)
                if offset + 1 == total:
                    return nxt
                offset += 1
                continue

            last_M = M
            m_c = c_int(M)
            sp_c = c_int(start_pos + offset)
            use_wmma = self.use_blas and M >= self.blas_min_m
            arr_t = (c_int * M)(*chunk)
            self.d_toks_batch.copy_from_host(arr_t, M * 4)

            if c.arch == "muse-glimmer":
                self._embed_batch(self.d_xn.ptr, M)
                ks["rmsnorm_unit_batch"].launch((M, 1, 1), (256, 1, 1), [self.d_xn.ptr, self.d_x.ptr, embd_c, eps_c], stream=st)
            else:
                self._embed_batch(self.d_x.ptr, M)

            for lw in self.layers:
                mctx_c = c_int(self.swa_ctx if lw.is_swa else self.max_ctx)
                ks["rmsnorm_batch"].launch((M, 1, 1), (256, 1, 1), [self.d_x.ptr, lw.attn_norm.ptr, self.d_xn.ptr, embd_c, eps_c], stream=st)

                if use_wmma:
                    ks["f32_to_f16_vec"].launch(((M * c.n_embd + 255) // 256, 1, 1), (256, 1, 1), [self.d_xn.ptr, self.d_x_f16.ptr, c_int(M * c.n_embd)], stream=st)
                else:
                    ks["quantize_q8_1_batch"].launch((c.n_embd // 256, M, 1), (256, 1, 1), [self.d_xn.ptr, self.d_xq.ptr, embd_c], stream=st)

                if c.arch == "muse-glimmer":
                    if use_wmma:
                        self._blas_proj(lw.wq.ptr, lw.wq_type, self.d_x_f16.ptr, self.d_y_f16.ptr, c.q_dim, c.n_embd, M)
                        ks["f16_to_f32_vec"].launch(((M * c.q_dim + 255) // 256, 1, 1), (256, 1, 1), [self.d_y_f16.ptr, self.d_q.ptr, c_int(M * c.q_dim)], stream=st)
                        self._blas_proj(lw.wk.ptr, lw.wk_type, self.d_x_f16.ptr, self.d_y_f16.ptr, kv_dim, c.n_embd, M)
                        ks["f16_to_f32_vec"].launch(((M * kv_dim + 255) // 256, 1, 1), (256, 1, 1), [self.d_y_f16.ptr, self.d_k.ptr, c_int(M * kv_dim)], stream=st)
                        self._blas_proj(lw.wv.ptr, lw.wv_type, self.d_x_f16.ptr, self.d_y_f16.ptr, kv_dim, c.n_embd, M)
                        ks["f16_to_f32_vec"].launch(((M * kv_dim + 255) // 256, 1, 1), (256, 1, 1), [self.d_y_f16.ptr, self.d_v.ptr, c_int(M * kv_dim)], stream=st)
                        self._blas_proj(lw.attn_gate.ptr, lw.attn_gate_type, self.d_x_f16.ptr, self.d_y2_f16.ptr, c.q_dim, c.n_embd, M)
                    else:
                        self._launch_gemm_b8(lw.wq.ptr, lw.wq_type, self.d_xq.ptr, None, self.d_q.ptr, c.q_dim, c.n_embd, M)
                        self._launch_gemm_b8(lw.wk.ptr, lw.wk_type, self.d_xq.ptr, None, self.d_k.ptr, kv_dim, c.n_embd, M)
                        self._launch_gemm_b8(lw.wv.ptr, lw.wv_type, self.d_xq.ptr, None, self.d_v.ptr, kv_dim, c.n_embd, M)
                        self._launch_gemm_b8(lw.attn_gate.ptr, lw.attn_gate_type, self.d_xq.ptr, None, self.d_ag.ptr, c.q_dim, c.n_embd, M)

                    ks["rmsnorm_heads_f32"].launch((c.n_head, M, 1), (256, 1, 1), [self.d_q.ptr, lw.attn_q_norm.ptr, nh_c, hd_c, eps_c], stream=st)
                    ks["rmsnorm_heads_f32"].launch((c.n_kv_head, M, 1), (256, 1, 1), [self.d_k.ptr, lw.attn_k_norm.ptr, nkv_c, hd_c, eps_c], stream=st)
                    # As in decode, global attention has no RoPE. With
                    # n_rot == 0 the partial kernel stores K/V and leaves Q alone.
                    ks["rope_kv_store_partial_f16_batch"].launch(
                        (c.n_head, M, 1), (c.head_dim, 1, 1),
                        [self.d_q.ptr, self.d_k.ptr, self.d_v.ptr, lw.k_cache.ptr, lw.v_cache.ptr,
                         sp_c, nh_c, nkv_c, hd_c, c_int(c.n_rot if lw.is_swa else 0), mctx_c, fbase_c, rmode_c],
                        stream=st,
                    )
                    swa_c = c_int(c.swa_window if lw.is_swa else 0)
                    ks["gqa_attn_prefill_f16"].launch(
                        (c.n_head, M, 1), (256, 1, 1),
                        [self.d_q.ptr, lw.k_cache.ptr, lw.v_cache.ptr, self.d_attn.ptr,
                         sp_c, nh_c, nkv_c, hd_c, mctx_c, scale_c, swa_c],
                        stream=st,
                    )
                    if use_wmma:
                        ks["f16_gate_sigmoid_mul_f32"].launch(((M * c.q_dim + 255) // 256, 1, 1), (256, 1, 1), [self.d_attn.ptr, self.d_y2_f16.ptr, c_int(M * c.q_dim)], stream=st)
                        ks["f32_to_f16_vec"].launch(((M * c.q_dim + 255) // 256, 1, 1), (256, 1, 1), [self.d_attn.ptr, self.d_x_f16.ptr, c_int(M * c.q_dim)], stream=st)
                        self._blas_proj(lw.wo.ptr, lw.wo_type, self.d_x_f16.ptr, self.d_y_f16.ptr, c.n_embd, c.q_dim, M)
                        ks["f16_to_f32_vec"].launch(((M * c.n_embd + 255) // 256, 1, 1), (256, 1, 1), [self.d_y_f16.ptr, self.d_out_tmp.ptr, c_int(M * c.n_embd)], stream=st)
                    else:
                        ks["mul_sigmoid_f32"].launch(((M * c.q_dim + 255) // 256, 1, 1), (256, 1, 1), [self.d_attn.ptr, self.d_ag.ptr, c_int(M * c.q_dim)], stream=st)
                        ks["quantize_q8_1_batch"].launch(((c.q_dim + 255) // 256, M, 1), (256, 1, 1), [self.d_attn.ptr, self.d_xq.ptr, qd_c], stream=st)
                        self._launch_gemm_b8(lw.wo.ptr, lw.wo_type, self.d_xq.ptr, None, self.d_out_tmp.ptr, c.n_embd, c.q_dim, M)
                    ks["post_norm_add_f32"].launch((M, 1, 1), (256, 1, 1), [self.d_x.ptr, self.d_out_tmp.ptr, lw.attn_post_norm.ptr, embd_c, c_float(c.post_norm_eps)], stream=st)

                    ks["rmsnorm_batch"].launch((M, 1, 1), (256, 1, 1), [self.d_x.ptr, lw.ffn_norm.ptr, self.d_xn.ptr, embd_c, eps_c], stream=st)
                    if use_wmma:
                        ks["f32_to_f16_vec"].launch(((M * c.n_embd + 255) // 256, 1, 1), (256, 1, 1), [self.d_xn.ptr, self.d_x_f16.ptr, c_int(M * c.n_embd)], stream=st)
                        self._blas_proj(lw.w_gate.ptr, lw.w_gate_type, self.d_x_f16.ptr, self.d_y_f16.ptr, c.n_ff, c.n_embd, M)
                        self._blas_proj(lw.w_up.ptr, lw.w_up_type, self.d_x_f16.ptr, self.d_y2_f16.ptr, c.n_ff, c.n_embd, M)
                        ks["f16_silu_mul_f32"].launch(((M * c.n_ff + 255) // 256, 1, 1), (256, 1, 1), [self.d_y_f16.ptr, self.d_y2_f16.ptr, self.d_gate.ptr, c_int(M * c.n_ff)], stream=st)
                        ks["f32_to_f16_vec"].launch(((M * c.n_ff + 255) // 256, 1, 1), (256, 1, 1), [self.d_gate.ptr, self.d_x_f16.ptr, c_int(M * c.n_ff)], stream=st)
                        self._blas_proj(lw.w_down.ptr, lw.w_down_type, self.d_x_f16.ptr, self.d_y_f16.ptr, c.n_embd, c.n_ff, M)
                        ks["f16_to_f32_vec"].launch(((M * c.n_embd + 255) // 256, 1, 1), (256, 1, 1), [self.d_y_f16.ptr, self.d_out_tmp.ptr, c_int(M * c.n_embd)], stream=st)
                    else:
                        ks["quantize_q8_1_batch"].launch((c.n_embd // 256, M, 1), (256, 1, 1), [self.d_xn.ptr, self.d_xq.ptr, embd_c], stream=st)
                        self._launch_gemm_b8(lw.w_gate.ptr, lw.w_gate_type, self.d_xq.ptr, None, self.d_gate.ptr, c.n_ff, c.n_embd, M)
                        self._launch_gemm_b8(lw.w_up.ptr, lw.w_up_type, self.d_xq.ptr, None, self.d_up.ptr, c.n_ff, c.n_embd, M)
                        ks["silu_mul_f32"].launch(((M * c.n_ff + 255) // 256, 1, 1), (256, 1, 1), [self.d_gate.ptr, self.d_up.ptr, c_int(M * c.n_ff)], stream=st)
                        ks["quantize_q8_1_batch"].launch(((c.n_ff + 255) // 256, M, 1), (256, 1, 1), [self.d_gate.ptr, self.d_xq.ptr, ff_c], stream=st)
                        self._launch_gemm_b8(lw.w_down.ptr, lw.w_down_type, self.d_xq.ptr, None, self.d_out_tmp.ptr, c.n_embd, c.n_ff, M)
                    ks["post_norm_add_f32"].launch((M, 1, 1), (256, 1, 1), [self.d_x.ptr, self.d_out_tmp.ptr, lw.ffn_post_norm.ptr, embd_c, c_float(c.post_norm_eps)], stream=st)
                    continue

                if c.arch == "qwen35":
                    if lw.is_full_attn:
                        if use_wmma:
                            self._blas_proj(lw.wq.ptr, lw.wq_type, self.d_x_f16.ptr, self.d_y_f16.ptr, 2 * c.q_dim, c.n_embd, M)
                            ks["f16_to_f32_vec"].launch(((M * 2 * c.q_dim + 255) // 256, 1, 1), (256, 1, 1), [self.d_y_f16.ptr, self.d_qg.ptr, c_int(M * 2 * c.q_dim)], stream=st)
                            self._blas_proj(lw.wk.ptr, lw.wk_type, self.d_x_f16.ptr, self.d_y_f16.ptr, kv_dim, c.n_embd, M)
                            ks["f16_to_f32_vec"].launch(((M * kv_dim + 255) // 256, 1, 1), (256, 1, 1), [self.d_y_f16.ptr, self.d_k.ptr, c_int(M * kv_dim)], stream=st)
                            self._blas_proj(lw.wv.ptr, lw.wv_type, self.d_x_f16.ptr, self.d_y_f16.ptr, kv_dim, c.n_embd, M)
                            ks["f16_to_f32_vec"].launch(((M * kv_dim + 255) // 256, 1, 1), (256, 1, 1), [self.d_y_f16.ptr, self.d_v.ptr, c_int(M * kv_dim)], stream=st)
                        else:
                            self._launch_gemm_b8(lw.wq.ptr, lw.wq_type, self.d_xq.ptr, None, self.d_qg.ptr, 2 * c.q_dim, c.n_embd, M)
                            self._launch_gemm_b8(lw.wk.ptr, lw.wk_type, self.d_xq.ptr, None, self.d_k.ptr, kv_dim, c.n_embd, M)
                            self._launch_gemm_b8(lw.wv.ptr, lw.wv_type, self.d_xq.ptr, None, self.d_v.ptr, kv_dim, c.n_embd, M)
                        ks["split_q_gate_f32"].launch((c.n_head, M, 1), (256, 1, 1), [self.d_qg.ptr, self.d_q.ptr, self.d_ag.ptr, nh_c, hd_c], stream=st)
                        ks["rmsnorm_heads_f32"].launch((c.n_head, M, 1), (256, 1, 1), [self.d_q.ptr, lw.attn_q_norm.ptr, nh_c, hd_c, eps_c], stream=st)
                        ks["rmsnorm_heads_f32"].launch((c.n_kv_head, M, 1), (256, 1, 1), [self.d_k.ptr, lw.attn_k_norm.ptr, nkv_c, hd_c, eps_c], stream=st)
                        ks["rope_kv_store_partial_f16_batch"].launch(
                            (c.n_head, M, 1), (c.head_dim, 1, 1),
                            [self.d_q.ptr, self.d_k.ptr, self.d_v.ptr, lw.k_cache.ptr, lw.v_cache.ptr,
                             sp_c, nh_c, nkv_c, hd_c, c_int(c.n_rot), mctx_c, fbase_c, rmode_c],
                            stream=st,
                        )
                        ks["gqa_attn_prefill_f16"].launch(
                            (c.n_head, M, 1), (256, 1, 1),
                            [self.d_q.ptr, lw.k_cache.ptr, lw.v_cache.ptr, self.d_attn.ptr,
                             sp_c, nh_c, nkv_c, hd_c, mctx_c, scale_c, c_int(0)],
                            stream=st,
                        )
                        ks["mul_sigmoid_f32"].launch(((M * c.q_dim + 255) // 256, 1, 1), (256, 1, 1), [self.d_attn.ptr, self.d_ag.ptr, c_int(M * c.q_dim)], stream=st)
                        if use_wmma:
                            ks["f32_to_f16_vec"].launch(((M * c.q_dim + 255) // 256, 1, 1), (256, 1, 1), [self.d_attn.ptr, self.d_x_f16.ptr, c_int(M * c.q_dim)], stream=st)
                            self._blas_proj(lw.wo.ptr, lw.wo_type, self.d_x_f16.ptr, self.d_y_f16.ptr, c.n_embd, c.q_dim, M)
                            ks["f16_to_f32_add"].launch(((M * c.n_embd + 255) // 256, 1, 1), (256, 1, 1), [self.d_y_f16.ptr, self.d_x.ptr, c_int(M * c.n_embd)], stream=st)
                        else:
                            ks["quantize_q8_1_batch"].launch(((c.q_dim + 255) // 256, M, 1), (256, 1, 1), [self.d_attn.ptr, self.d_xq.ptr, qd_c], stream=st)
                            self._launch_gemm_b8(lw.wo.ptr, lw.wo_type, self.d_xq.ptr, None, self.d_x.ptr, c.n_embd, c.q_dim, M, add_to_y=1)
                    else:
                        if use_wmma:
                            self._blas_proj(lw.w_qkv.ptr, lw.w_qkv_type, self.d_x_f16.ptr, self.d_y_f16.ptr, c.ssm_conv_dim, c.n_embd, M)
                            ks["f16_to_f32_vec"].launch(((M * c.ssm_conv_dim + 255) // 256, 1, 1), (256, 1, 1), [self.d_y_f16.ptr, self.d_conv_in.ptr, c_int(M * c.ssm_conv_dim)], stream=st)
                            self._blas_proj(lw.ssm_gate.ptr, lw.ssm_gate_type, self.d_x_f16.ptr, self.d_y_f16.ptr, c.ssm_inner_size, c.n_embd, M)
                            ks["f16_to_f32_vec"].launch(((M * c.ssm_inner_size + 255) // 256, 1, 1), (256, 1, 1), [self.d_y_f16.ptr, self.d_ag.ptr, c_int(M * c.ssm_inner_size)], stream=st)
                            self._blas_proj(lw.ssm_beta.ptr, lw.ssm_beta_type, self.d_x_f16.ptr, self.d_y_f16.ptr, c.ssm_dt_rank, c.n_embd, M)
                            ks["f16_to_f32_vec"].launch(((M * c.ssm_dt_rank + 255) // 256, 1, 1), (256, 1, 1), [self.d_y_f16.ptr, self.d_beta_raw.ptr, c_int(M * c.ssm_dt_rank)], stream=st)
                            self._blas_proj(lw.ssm_alpha.ptr, lw.ssm_alpha_type, self.d_x_f16.ptr, self.d_y_f16.ptr, c.ssm_dt_rank, c.n_embd, M)
                            ks["f16_to_f32_vec"].launch(((M * c.ssm_dt_rank + 255) // 256, 1, 1), (256, 1, 1), [self.d_y_f16.ptr, self.d_alpha_raw.ptr, c_int(M * c.ssm_dt_rank)], stream=st)
                        else:
                            self._launch_gemm_b8(lw.w_qkv.ptr, lw.w_qkv_type, self.d_xq.ptr, None, self.d_conv_in.ptr, c.ssm_conv_dim, c.n_embd, M)
                            self._launch_gemm_b8(lw.ssm_gate.ptr, lw.ssm_gate_type, self.d_xq.ptr, None, self.d_ag.ptr, c.ssm_inner_size, c.n_embd, M)
                            self._launch_gemm_b8(lw.ssm_beta.ptr, lw.ssm_beta_type, self.d_xq.ptr, None, self.d_beta_raw.ptr, c.ssm_dt_rank, c.n_embd, M)
                            self._launch_gemm_b8(lw.ssm_alpha.ptr, lw.ssm_alpha_type, self.d_xq.ptr, None, self.d_alpha_raw.ptr, c.ssm_dt_rank, c.n_embd, M)
                        ks["ssm_conv1d_silu_batch"].launch(
                            ((c.ssm_conv_dim + 255) // 256, 1, 1), (256, 1, 1),
                            [self.d_conv_in.ptr, lw.conv_state.ptr, lw.ssm_conv1d.ptr, self.d_conv_out.ptr, c_int(c.ssm_conv_dim), m_c],
                            stream=st,
                        )
                        ks["ssm_gate_beta_f32"].launch(
                            ((M * c.ssm_dt_rank + 63) // 64, 1, 1), (64, 1, 1),
                            [self.d_beta_raw.ptr, self.d_alpha_raw.ptr, lw.ssm_dt.ptr, lw.ssm_a.ptr, self.d_beta_ssm.ptr, self.d_g_ssm.ptr, c_int(c.ssm_dt_rank), m_c],
                            stream=st,
                        )
                        ks["gated_delta_net_batch"].launch(
                            (c.ssm_dt_rank, 16, 1), (256, 1, 1),
                            [self.d_conv_out.ptr, self.d_g_ssm.ptr, self.d_beta_ssm.ptr, lw.ssm_state.ptr, self.d_ssm_y.ptr,
                             c_int(c.ssm_group_count), c_int(c.ssm_dt_rank), c_int(c.ssm_state_size), m_c, eps_c, c_int(self.gdn_head_mode)],
                            stream=st,
                        )
                        ks["rmsnorm_gated_silu_f32"].launch(
                            (c.ssm_dt_rank, M, 1), (256, 1, 1),
                            [self.d_ssm_y.ptr, lw.ssm_norm.ptr, self.d_ag.ptr, self.d_attn.ptr, c_int(c.ssm_dt_rank), c_int(c.ssm_state_size), eps_c],
                            stream=st,
                        )
                        if use_wmma:
                            ks["f32_to_f16_vec"].launch(((M * c.ssm_inner_size + 255) // 256, 1, 1), (256, 1, 1), [self.d_attn.ptr, self.d_x_f16.ptr, c_int(M * c.ssm_inner_size)], stream=st)
                            self._blas_proj(lw.ssm_out.ptr, lw.ssm_out_type, self.d_x_f16.ptr, self.d_y_f16.ptr, c.n_embd, c.ssm_inner_size, M)
                            ks["f16_to_f32_add"].launch(((M * c.n_embd + 255) // 256, 1, 1), (256, 1, 1), [self.d_y_f16.ptr, self.d_x.ptr, c_int(M * c.n_embd)], stream=st)
                        else:
                            ks["quantize_q8_1_batch"].launch(((c.ssm_inner_size + 255) // 256, M, 1), (256, 1, 1), [self.d_attn.ptr, self.d_xq.ptr, c_int(c.ssm_inner_size)], stream=st)
                            self._launch_gemm_b8(lw.ssm_out.ptr, lw.ssm_out_type, self.d_xq.ptr, None, self.d_x.ptr, c.n_embd, c.ssm_inner_size, M, add_to_y=1)
                else:
                    # Standard qwen2 / llama
                    if use_wmma:
                        self._blas_proj(lw.wq.ptr, lw.wq_type, self.d_x_f16.ptr, self.d_y_f16.ptr, c.q_dim, c.n_embd, M)
                        ks["f16_to_f32_bias"].launch(((M * c.q_dim + 255) // 256, 1, 1), (256, 1, 1), [self.d_y_f16.ptr, lw.bq.ptr if lw.bq else self.d_zero.ptr, self.d_q.ptr, qd_c, m_c, c_int(1 if lw.bq else 0)], stream=st)
                        self._blas_proj(lw.wk.ptr, lw.wk_type, self.d_x_f16.ptr, self.d_y_f16.ptr, kv_dim, c.n_embd, M)
                        ks["f16_to_f32_bias"].launch(((M * kv_dim + 255) // 256, 1, 1), (256, 1, 1), [self.d_y_f16.ptr, lw.bk.ptr if lw.bk else self.d_zero.ptr, self.d_k.ptr, c_int(kv_dim), m_c, c_int(1 if lw.bk else 0)], stream=st)
                        self._blas_proj(lw.wv.ptr, lw.wv_type, self.d_x_f16.ptr, self.d_y_f16.ptr, kv_dim, c.n_embd, M)
                        ks["f16_to_f32_bias"].launch(((M * kv_dim + 255) // 256, 1, 1), (256, 1, 1), [self.d_y_f16.ptr, lw.bv.ptr if lw.bv else self.d_zero.ptr, self.d_v.ptr, c_int(kv_dim), m_c, c_int(1 if lw.bv else 0)], stream=st)
                    else:
                        self._launch_gemm_b8(lw.wq.ptr, lw.wq_type, self.d_xq.ptr, lw.bq.ptr if lw.bq else None, self.d_q.ptr, c.q_dim, c.n_embd, M)
                        self._launch_gemm_b8(lw.wk.ptr, lw.wk_type, self.d_xq.ptr, lw.bk.ptr if lw.bk else None, self.d_k.ptr, kv_dim, c.n_embd, M)
                        self._launch_gemm_b8(lw.wv.ptr, lw.wv_type, self.d_xq.ptr, lw.bv.ptr if lw.bv else None, self.d_v.ptr, kv_dim, c.n_embd, M)

                    ks["rope_kv_store_f16_batch"].launch(
                        (c.n_head, M, 1), (c.head_dim // 2, 1, 1),
                        [self.d_q.ptr, self.d_k.ptr, self.d_v.ptr, lw.k_cache.ptr, lw.v_cache.ptr,
                         freqs_ptr, sp_c, nh_c, nkv_c, hd_c, mctx_c, fbase_c, rmode_c, has_freqs],
                        stream=st,
                    )
                    ks["gqa_attn_prefill_f16"].launch(
                        (c.n_head, M, 1), (256, 1, 1),
                        [self.d_q.ptr, lw.k_cache.ptr, lw.v_cache.ptr, self.d_attn.ptr,
                         sp_c, nh_c, nkv_c, hd_c, mctx_c, scale_c, c_int(0)],
                        stream=st,
                    )
                    if use_wmma:
                        ks["f32_to_f16_vec"].launch(((M * c.q_dim + 255) // 256, 1, 1), (256, 1, 1), [self.d_attn.ptr, self.d_x_f16.ptr, c_int(M * c.q_dim)], stream=st)
                        self._blas_proj(lw.wo.ptr, lw.wo_type, self.d_x_f16.ptr, self.d_y_f16.ptr, c.n_embd, c.q_dim, M)
                        ks["f16_to_f32_add"].launch(((M * c.n_embd + 255) // 256, 1, 1), (256, 1, 1), [self.d_y_f16.ptr, self.d_x.ptr, c_int(M * c.n_embd)], stream=st)
                    else:
                        ks["quantize_q8_1_batch"].launch((c.q_dim // 256, M, 1), (256, 1, 1), [self.d_attn.ptr, self.d_xq.ptr, qd_c], stream=st)
                        self._launch_gemm_b8(lw.wo.ptr, lw.wo_type, self.d_xq.ptr, None, self.d_x.ptr, c.n_embd, c.q_dim, M, add_to_y=1)

                # Shared SwiGLU FFN (qwen2 / llama / qwen35)
                ks["rmsnorm_batch"].launch((M, 1, 1), (256, 1, 1), [self.d_x.ptr, lw.ffn_norm.ptr, self.d_xn.ptr, embd_c, eps_c], stream=st)
                if use_wmma:
                    ks["f32_to_f16_vec"].launch(((M * c.n_embd + 255) // 256, 1, 1), (256, 1, 1), [self.d_xn.ptr, self.d_x_f16.ptr, c_int(M * c.n_embd)], stream=st)
                    self._blas_proj(lw.w_gate.ptr, lw.w_gate_type, self.d_x_f16.ptr, self.d_y_f16.ptr, c.n_ff, c.n_embd, M)
                    self._blas_proj(lw.w_up.ptr, lw.w_up_type, self.d_x_f16.ptr, self.d_y2_f16.ptr, c.n_ff, c.n_embd, M)
                    ks["f16_silu_mul_f32"].launch(((M * c.n_ff + 255) // 256, 1, 1), (256, 1, 1), [self.d_y_f16.ptr, self.d_y2_f16.ptr, self.d_gate.ptr, c_int(M * c.n_ff)], stream=st)
                    ks["f32_to_f16_vec"].launch(((M * c.n_ff + 255) // 256, 1, 1), (256, 1, 1), [self.d_gate.ptr, self.d_x_f16.ptr, c_int(M * c.n_ff)], stream=st)
                    self._blas_proj(lw.w_down.ptr, lw.w_down_type, self.d_x_f16.ptr, self.d_y_f16.ptr, c.n_embd, c.n_ff, M)
                    ks["f16_to_f32_add"].launch(((M * c.n_embd + 255) // 256, 1, 1), (256, 1, 1), [self.d_y_f16.ptr, self.d_x.ptr, c_int(M * c.n_embd)], stream=st)
                else:
                    ks["quantize_q8_1_batch"].launch((c.n_embd // 256, M, 1), (256, 1, 1), [self.d_xn.ptr, self.d_xq.ptr, embd_c], stream=st)
                    self._launch_gemm_b8(lw.w_gate.ptr, lw.w_gate_type, self.d_xq.ptr, None, self.d_gate.ptr, c.n_ff, c.n_embd, M)
                    self._launch_gemm_b8(lw.w_up.ptr, lw.w_up_type, self.d_xq.ptr, None, self.d_up.ptr, c.n_ff, c.n_embd, M)
                    ks["silu_mul_f32"].launch(((M * c.n_ff + 255) // 256, 1, 1), (256, 1, 1), [self.d_gate.ptr, self.d_up.ptr, c_int(M * c.n_ff)], stream=st)
                    ks["quantize_q8_1_batch"].launch(((c.n_ff + 255) // 256, M, 1), (256, 1, 1), [self.d_gate.ptr, self.d_xq.ptr, ff_c], stream=st)
                    self._launch_gemm_b8(lw.w_down.ptr, lw.w_down_type, self.d_xq.ptr, None, self.d_x.ptr, c.n_embd, c.n_ff, M, add_to_y=1)

            offset += M

        last_off_f32 = (last_M - 1) * c.n_embd * 4
        self._launch_lm_head_and_finalize(self.d_x.view(last_off_f32), use_add=False)
        return self._sample_from_gpu(sampling, recent_tokens or [], rng or random.Random())

    def reset_cache(self) -> None:
        self._cached_tokens.clear()
        self._swa_high_water = 0
        if self.cfg.has_recurrent:
            for lw in self.layers:
                if lw.conv_state is not None:
                    lw.conv_state.zero()
                if lw.ssm_state is not None:
                    lw.ssm_state.zero()

    def generate_tokens(
        self,
        prompt_tokens: list[int],
        max_new_tokens: int = 128,
        stop_on_eog: bool = True,
        sampling: Optional[SamplingParams] = None,
        use_cache: bool = True,
    ) -> Iterator[int]:
        """Stream generated token IDs with prefix cache reuse & optional sampling."""
        if not prompt_tokens:
            return
        if len(prompt_tokens) + max_new_tokens > self.max_ctx:
            raise ValueError(f"Requested {len(prompt_tokens) + max_new_tokens} tokens > max_ctx {self.max_ctx}")

        sp = sampling or SamplingParams()
        rng = random.Random(sp.seed) if sp.seed is not None else random.Random()

        # Prefix cache reuse (recurrent models require exact append-only continuation!)
        if not use_cache:
            prefix = 0
            self.reset_cache()
        elif self.cfg.has_recurrent:
            if (
                self._cached_tokens
                and len(prompt_tokens) > len(self._cached_tokens)
                and prompt_tokens[: len(self._cached_tokens)] == self._cached_tokens
            ):
                prefix = len(self._cached_tokens)
            else:
                prefix = 0
                self.reset_cache()
        else:
            prefix = 0
            limit = min(len(self._cached_tokens), len(prompt_tokens) - 1)
            while prefix < limit and self._cached_tokens[prefix] == prompt_tokens[prefix]:
                prefix += 1

        if self.swa_ctx < self.max_ctx:
            # A short continuation cannot resurrect older rows overwritten
            # before a previous rewind. Keep the furthest write until reset.
            written = max(self._swa_high_water, len(self._cached_tokens))
            prefix = reusable_prefix(prefix, written, self.swa_ctx, self.cfg.swa_window)
            self._swa_high_water = written if prefix else 0
        # A failed prefill may have overwritten any old prefix in the ring.
        self._cached_tokens = []
        new_prompt = prompt_tokens[prefix:]
        recent = list(prompt_tokens)
        t_pp0 = time.perf_counter()
        next_tok = self.prefill_batch(new_prompt, start_pos=prefix, sampling=sp, recent_tokens=recent, rng=rng)
        t_pp = time.perf_counter() - t_pp0
        self._cached_tokens = list(prompt_tokens)

        pos = len(prompt_tokens)
        gen_count = 0
        t_tg0 = time.perf_counter()
        for step in range(max_new_tokens):
            if stop_on_eog and next_tok in self.tokenizer.eog_ids:
                break
            gen_count += 1
            yield next_tok
            recent.append(next_tok)
            if step + 1 >= max_new_tokens:
                break
            cur_tok = next_tok
            try:
                next_tok = self.decode_step(cur_tok, pos, sampling=sp, recent_tokens=recent, rng=rng)
            except Exception:
                self._cached_tokens.clear()
                raise
            self._cached_tokens.append(cur_tok)
            pos += 1
        t_tg = max(1e-6, time.perf_counter() - t_tg0)

        tg_tps = (gen_count - 1) / t_tg if gen_count > 1 else (gen_count / t_tg)
        pp_tps = len(new_prompt) / max(1e-6, t_pp)
        eff_gbps = (self.weight_bytes_per_token * tg_tps) / 1e9
        self.last_stats = {
            "model": self.cfg.name,
            "arch": self.rt.arch,
            "model_arch": self.cfg.arch,
            "q4k_kernel": self._q4k_kernel_name,
            "lm_head_kernel": self._lm_head_kernel_name,
            "hip_graph": self.use_hip_graph,
            "rocblas_wmma": self.use_blas,
            "prompt_tokens": len(prompt_tokens),
            "prefix_reused": prefix,
            "prompt_eval_ms": round(t_pp * 1000, 2),
            "prompt_tok_per_sec": round(pp_tps, 2),
            "gen_tokens": gen_count,
            "gen_ms": round(t_tg * 1000, 2),
            "gen_tok_per_sec": round(tg_tps, 2),
            "effective_bw_gbps": round(eff_gbps, 1),
            "vram_used_mib": round(self.vram_used_bytes / (1024 * 1024), 1),
        }

    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 128,
        stop_on_eog: bool = True,
        sampling: Optional[SamplingParams] = None,
    ) -> str:
        ids = self.tokenizer.encode(prompt)
        out = list(self.generate_tokens(ids, max_new_tokens=max_new_tokens, stop_on_eog=stop_on_eog, sampling=sampling))
        return self.tokenizer.decode(out)

    def _free_all_buffers(self) -> None:
        """Deterministically free every GPU DeviceBuffer owned by this engine (safe for tied weights)."""
        seen: set[int] = set()

        def _drop(obj: object) -> None:
            if isinstance(obj, DeviceBuffer):
                oid = id(obj)
                if oid not in seen:
                    seen.add(oid)
                    obj.free()

        for lw in getattr(self, "layers", ()):
            for val in vars(lw).values():
                _drop(val)
        if hasattr(self, "layers"):
            self.layers.clear()

        for attr, val in list(vars(self).items()):
            if isinstance(val, DeviceBuffer):
                _drop(val)
                setattr(self, attr, None)
        self.vram_used_bytes = 0

    def close(self) -> None:
        if getattr(self, "_decode_graph", None) is not None:
            self.rt.destroy_graph(self._decode_graph)
            self._decode_graph = None
        if getattr(self, "blas", None) is not None:
            self.blas.close()
            self.blas = None
        self._free_all_buffers()
        if getattr(self, "_owns_rt", False) and getattr(self, "rt", None) is not None:
            self.rt.close()
