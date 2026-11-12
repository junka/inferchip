"""Target workloads, expressed as concrete tensor shapes.

Everything downstream (roofline, budget, RTL test vectors) is derived from these
shapes, so changing a number here changes the whole project consistently.

Two workloads, per the spec:

  W1  "MoE-40"   ~40B-parameter sparse MoE LLM, ~4B active params/token,
                  autoregressive decode (this is the latency-critical part).
  W2  "DiT-img"  ~12B-parameter MMDiT image generator, 1024x1024 output,
                  single forward pass per image (this is the compute-critical part).

Shapes are in (M, K, N) GEMM form:  Y[M,N] = X[M,K] @ W[N,K]^T
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List

__all__ = ["Layer", "MoEConfig", "LLMWorkload", "DiTConfig", "DiTWorkload",
           "VideoDiTConfig", "VideoDiTWorkload", "build_moe_llm", "build_dit", "build_video_dit"]


@dataclass(frozen=True)
class Layer:
    """One GEMM-shaped unit of work."""

    name: str
    m: int          # rows (tokens in this step)
    k: int          # reduction dim (input channels)
    n: int          # output channels
    kind: str = "linear"   # linear | gemm | attention

    @property
    def macs(self) -> int:
        return self.m * self.k * self.n

    @property
    def flops(self) -> int:
        return 2 * self.macs

    @property
    def weight_params(self) -> int:
        """Params of the weight matrix itself, independent of m."""
        return self.k * self.n


@dataclass
class MoEConfig:
    """A sparse MoE transformer block stack (dense-attention + MoE FFN).

    Sized to ~38.5B total / ~4.6B active per token, i.e. the "40B-class sparse
    MoE" target.  Shape follows current open 30-40B MoE practice (Qwen3-MoE
    family): many layers, narrow d_model, 128 experts, top-8 + 1 shared.
    """

    name: str = "MoE-40"
    n_layers: int = 48
    d_model: int = 2560
    n_heads: int = 32
    n_kv_heads: int = 8            # GQA, 4x
    head_dim: int = 128
    n_experts: int = 128
    top_k: int = 8
    expert_ffn: int = 768          # per-expert intermediate size
    shared_experts: int = 1
    vocab: int = 151936
    tie_embeddings: bool = False
    max_ctx: int = 32768
    attn_window: "int | None" = None   # None = full causal attention


@dataclass
class LLMWorkload:
    cfg: MoEConfig
    prefill_tokens: int = 4096
    batch: int = 1
    ctx: int = 8192

    # ---- per-token weight bytes -------------------------------------------
    def expert_params(self) -> int:
        c = self.cfg
        # gate/up/down per expert, all layers
        return c.n_layers * c.n_experts * 3 * c.d_model * c.expert_ffn

    def shared_params(self) -> int:
        c = self.cfg
        return c.n_layers * c.shared_experts * 3 * c.d_model * c.expert_ffn

    def attention_params(self) -> int:
        c = self.cfg
        q = c.d_model * c.n_heads * c.head_dim
        k = c.d_model * c.n_kv_heads * c.head_dim
        v = c.d_model * c.n_kv_heads * c.head_dim
        o = c.n_heads * c.head_dim * c.d_model
        return (q + k + v + o) * c.n_layers

    def dense_params(self) -> int:
        c = self.cfg
        emb = 0 if c.tie_embeddings else c.vocab * c.d_model
        norm = 0  # negligible
        return emb + norm

    def total_params(self, router_params: int = 0) -> int:
        return self.expert_params() + self.shared_params() + self.attention_params() + self.dense_params() + router_params

    def active_params(self) -> int:
        """Params actually touched by one token: top_k experts + shared + dense."""
        c = self.cfg
        active_expert = c.n_layers * c.top_k * 3 * c.d_model * c.expert_ffn
        attn = self.attention_params()
        router = c.n_layers * c.d_model * c.n_experts
        return active_expert + self.shared_params() + attn + router + self.dense_params()

    # ---- layers ------------------------------------------------------------
    def decode_layers(self, batch: "int | None" = None) -> List[Layer]:
        """GEMMs for ONE autoregressive step (m = batch, the classic decode GEMV)."""
        c = self.cfg
        B = self.batch if batch is None else batch
        out: List[Layer] = []
        hd = c.n_heads * c.head_dim
        kv = c.n_kv_heads * c.head_dim
        for i in range(c.n_layers):
            out.append(Layer(f"L{i}.qkv", B, c.d_model, hd + 2 * kv, "linear"))
            out.append(Layer(f"L{i}.o", B, hd, c.d_model, "linear"))
            # MoE: only top_k experts active, plus one shared expert
            out.append(Layer(f"L{i}.moe.gate_up", B, c.d_model, 2 * c.expert_ffn * (c.top_k + c.shared_experts), "linear"))
            out.append(Layer(f"L{i}.moe.down", B, c.expert_ffn * (c.top_k + c.shared_experts), c.d_model, "linear"))
        out.append(Layer("lm_head", B, c.d_model, c.vocab, "linear"))
        return out

    def prefill_layers(self, tokens: "int | None" = None) -> List[Layer]:
        """GEMMs for a prefill chunk; note attention is intentionally excluded
        here and costed separately in ``prefill_attention_flops``."""
        c = self.cfg
        T = self.prefill_tokens if tokens is None else tokens
        out: List[Layer] = []
        hd = c.n_heads * c.head_dim
        kv = c.n_kv_heads * c.head_dim
        for i in range(c.n_layers):
            out.append(Layer(f"L{i}.qkv", T, c.d_model, hd + 2 * kv, "linear"))
            out.append(Layer(f"L{i}.o", T, hd, c.d_model, "linear"))
            # steady state: all experts collectively receive T*top_k token-visits
            out.append(Layer(f"L{i}.moe.gate_up", T * c.top_k, c.d_model, 2 * c.expert_ffn, "linear"))
            out.append(Layer(f"L{i}.moe.down", T * c.top_k, c.expert_ffn, c.d_model, "linear"))
        out.append(Layer("lm_head", T, c.d_model, c.vocab, "linear"))
        return out

    def prefill_attention_flops(self, tokens: "int | None" = None, ctx: "int | None" = None) -> int:
        c = self.cfg
        T = self.prefill_tokens if tokens is None else tokens
        C = self.ctx if ctx is None else ctx
        # QK^T and AV, causal => ~half
        per_layer = 2 * (T * C * c.n_heads * c.head_dim) + 2 * (T * C * c.n_heads * c.head_dim)
        return per_layer * c.n_layers // 2

    # ---- KV cache ----------------------------------------------------------
    def kv_bytes(self, bits: int = 16, ctx: "int | None" = None, batch: "int | None" = None) -> float:
        c = self.cfg
        C = self.ctx if ctx is None else ctx
        B = self.batch if batch is None else batch
        elems = 2 * c.n_layers * c.n_kv_heads * c.head_dim * C * B
        return elems * bits / 8.0


@dataclass
class DiTConfig:
    """Diffusion transformer (MMDiT / FLUX-style).

    Sizing follows FLUX.1: 19 double-stream blocks + 38 single-stream blocks at
    d_model=3072, which is ~10.8B params in the DiT core.  Text encoders (T5-XXL,
    CLIP-L) are counted separately because they are a one-off per prompt.
    """

    name: str = "DiT-12B"
    depth_double: int = 19
    depth_single: int = 38
    d_model: int = 3072
    n_heads: int = 24
    head_dim: int = 128
    mlp_ratio: int = 4
    text_tokens: int = 512
    latent: int = 64               # 1024px / 16 VAE downsample / 2 patch
    patch: int = 2
    steps: int = 28                # diffusion sampling steps
    vae_params: int = 84_000_000
    text_encoder_params: int = 4_900_000_000


@dataclass
class DiTWorkload:
    cfg: DiTConfig
    image_tokens: int = 0

    def __post_init__(self):
        if self.image_tokens == 0:
            self.image_tokens = (self.cfg.latent // self.cfg.patch) ** 2

    @property
    def joint_tokens(self) -> int:
        return self.image_tokens + self.cfg.text_tokens

    def layers(self) -> List[Layer]:
        """GEMMs for ONE denoising step.

        Double-stream blocks run image and text streams through separate
        projections, then one joint attention. Single-stream blocks fuse them.
        """
        c = self.cfg
        d = c.d_model
        ff = d * c.mlp_ratio
        Si, St = self.image_tokens, c.text_tokens
        S = Si + St
        out: List[Layer] = []

        for i in range(c.depth_double):
            out.append(Layer(f"D{i}.img.qkv", Si, d, 3 * d, "attention"))
            out.append(Layer(f"D{i}.txt.qkv", St, d, 3 * d, "attention"))
            out.append(Layer(f"D{i}.img.o", Si, d, d, "attention"))
            out.append(Layer(f"D{i}.txt.o", St, d, d, "attention"))
            out.append(Layer(f"D{i}.img.mlp_in", Si, d, 2 * ff, "linear"))
            out.append(Layer(f"D{i}.img.mlp_out", Si, ff, d, "linear"))
            out.append(Layer(f"D{i}.txt.mlp_in", St, d, 2 * ff, "linear"))
            out.append(Layer(f"D{i}.txt.mlp_out", St, ff, d, "linear"))

        for i in range(c.depth_single):
            out.append(Layer(f"S{i}.qkv", S, d, 3 * d, "attention"))
            out.append(Layer(f"S{i}.o", S, d, d, "attention"))
            out.append(Layer(f"S{i}.mlp_in", S, d, 2 * ff, "linear"))
            out.append(Layer(f"S{i}.mlp_out", S, ff, d, "linear"))

        out.append(Layer("final_linear", S, d, c.patch * c.patch * 16, "linear"))
        return out

    def attention_flops(self) -> int:
        """Joint self-attention, per denoising step (bidirectional, full)."""
        c = self.cfg
        S = self.joint_tokens
        # QK^T + AV on the joint sequence, once per block (double blocks attend
        # jointly, single blocks are already fused).
        blocks = c.depth_double + c.depth_single
        return blocks * 4 * S * S * c.d_model

    def params(self) -> int:
        """Weights resident in the DiT core (excludes VAE and text encoders)."""
        return sum(l.weight_params for l in self.layers())

    def total_params(self) -> int:
        return self.params() + self.cfg.vae_params + self.cfg.text_encoder_params

    def per_image_flops(self) -> int:
        return (sum(l.flops for l in self.layers()) + self.attention_flops()) * self.cfg.steps


def build_moe_llm(**kw) -> LLMWorkload:
    return LLMWorkload(cfg=MoEConfig(**kw))


def build_dit(**kw) -> DiTWorkload:
    return DiTWorkload(cfg=DiTConfig(**kw))


@dataclass
class VideoDiTConfig:
    """A video diffusion transformer (Wan2.x / HunyuanVideo class).

    Video changes the problem shape fundamentally. Tokens = frames x H x W after
    VAE spatial (8x) and temporal (4x) compression, then patchify (2x). At 480p
    that is ~33k tokens -- 21x an image model -- and the attention term is O(S^2).

    ``attention_mode`` is the single biggest architectural lever:
      "full"      -- 3D full attention over all S tokens. Best quality, O(S^2).
      "factorized"-- spatial attention within each frame + temporal across
                     frames. O(T*HW^2 + HW*T^2), typically 10-100x cheaper.
      "window"    -- local spatio-temporal windows, linear in S.
    Real shipping models (Wan2.1) use factorized attention for long clips.
    """

    name: str = "VideoDiT-14B"
    depth: int = 40
    d_model: int = 5120
    n_heads: int = 40
    head_dim: int = 128
    ffn_dim: int = 13824           # Wan2.1-14B; NOT 4*d_model
    gated_mlp: bool = True         # SwiGLU: gate + up + down = 3 matrices
    text_tokens: int = 512
    width: int = 832
    height: int = 480
    frames: int = 81
    vae_spatial: int = 8
    vae_temporal: int = 4
    patch: int = 2
    steps: int = 50
    attention_mode: str = "factorized"   # full | factorized | window
    window_frames: int = 8
    vae_params: int = 250_000_000
    text_encoder_params: int = 4_900_000_000


@dataclass
class VideoDiTWorkload:
    cfg: VideoDiTConfig
    _tokens: int = 0

    def __post_init__(self):
        c = self.cfg
        w = c.width // c.vae_spatial // c.patch
        h = c.height // c.vae_spatial // c.patch
        t = (c.frames - 1) // c.vae_temporal + 1
        self._tokens = t * w * h
        self._frames = t
        self._hw = w * h

    @property
    def video_tokens(self) -> int:
        return self._tokens

    @property
    def latent_frames(self) -> int:
        return self._frames

    @property
    def frame_tokens(self) -> int:
        """Spatial tokens per latent frame (H' x W')."""
        return self._hw

    @property
    def joint_tokens(self) -> int:
        return self._tokens + self.cfg.text_tokens

    def layers(self) -> List[Layer]:
        """GEMMs for ONE denoising step (attention costed separately)."""
        c = self.cfg
        d = c.d_model
        ff = c.ffn_dim
        n_up = 2 if c.gated_mlp else 1
        S = self._tokens
        out: List[Layer] = []
        for i in range(c.depth):
            out.append(Layer(f"B{i}.qkv", S, d, 3 * d, "attention"))
            out.append(Layer(f"B{i}.o", S, d, d, "attention"))
            out.append(Layer(f"B{i}.mlp_in", S, d, n_up * ff, "linear"))
            out.append(Layer(f"B{i}.mlp_out", S, ff, d, "linear"))
        out.append(Layer("final_linear", S, d,
                         c.patch * c.patch * 16, "linear"))
        return out

    def attention_flops(self) -> int:
        """Attention FLOPs for one denoising step, by mode.

        QK^T + AV each cost 2*S_a*S_b*d. "full" attends over all S tokens.
        "factorized" does T*HW^2 (spatial) + HW*T^2 (temporal).
        "window" attends within a sliding window of ``window_frames`` frames:
        at most S * (window_frames * HW) pairs.
        """
        c = self.cfg
        d, S = c.d_model, self._tokens
        T, HW = self._frames, self._hw

        if c.attention_mode == "full":
            pairs = S * S
        elif c.attention_mode == "factorized":
            pairs = T * HW * HW + HW * T * T
        elif c.attention_mode == "window":
            pairs = S * min(S, c.window_frames * HW)
        else:
            raise ValueError(f"unknown attention_mode {c.attention_mode!r}")

        # 2 matrix products (QK^T, AV), each 2*d MACs per pair -> 4*d FLOPs/pair
        return c.depth * 4 * d * pairs

    def params(self) -> int:
        return sum(l.weight_params for l in self.layers())

    def total_params(self) -> int:
        return self.params() + self.cfg.vae_params + self.cfg.text_encoder_params

    def per_video_flops(self) -> int:
        per_step = sum(l.flops for l in self.layers()) + self.attention_flops()
        return per_step * self.cfg.steps

    def linear_flops(self) -> int:
        return sum(l.flops for l in self.layers()) * self.cfg.steps

    def attention_share(self) -> float:
        l = self.linear_flops()
        a = self.attention_flops() * self.cfg.steps
        return a / (l + a)


def build_video_dit(**kw) -> VideoDiTWorkload:
    return VideoDiTWorkload(cfg=VideoDiTConfig(**kw))
