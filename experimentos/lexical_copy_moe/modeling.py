"""Implementacion en PyTorch estandar de LexicalCopyMoE Gen-3 para Minigolfo.

Incluye todos los modulos de la arquitectura `lexical-copy-moe-32e`:
- Atencion GQA con QK-Norm, RoPE, Gated Attention y mascara causal intra-documento
- Convolucion causal intra-documento (`k=4`)
- MoE con 32 expertos top-2 + 1 compartido y activacion Spline-KAN5 cuadratica C1
- Memoria lexica causal `v3m` (4 tablas coprimas 64d + reinyeccion `L/2`)
- Skips U-Net por canal, `lm_head` desatado y puntero de copia de 2 cabezas
- Exportacion autocontenida `auto_map` a Hugging Face (`safetensors`)
"""

from __future__ import annotations

import hashlib
import json
import math
import shutil
import unicodedata
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn


def _make_doc_ids(input_ids: torch.Tensor, eos_token_id: int) -> torch.Tensor:
    return (input_ids == eos_token_id).cumsum(dim=1)


def _strip_diacritics(s: str) -> str:
    nfd = unicodedata.normalize("NFD", s)
    return "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn")


def build_lexical_token_maps(
    tokenizer_dir: str | Path | None, vocab_size: int, eos_token_id: int = 1
) -> tuple[torch.Tensor, torch.Tensor]:
    """Construye mapas deterministas (canon_id_map, morph_suf3_map) [vocab_size]."""
    canon_map = torch.arange(vocab_size, dtype=torch.int32)
    morph_map = torch.arange(vocab_size, dtype=torch.int32)
    if tokenizer_dir is None:
        return canon_map, morph_map
    tok_json = Path(tokenizer_dir) / "tokenizer.json"
    if not tok_json.is_file():
        return canon_map, morph_map

    data = json.loads(tok_json.read_text(encoding="utf-8"))
    id_to_piece: dict[int, str] = {}
    vocab = data.get("model", {}).get("vocab", {})
    for piece, tid in vocab.items():
        if 0 <= int(tid) < vocab_size:
            id_to_piece[int(tid)] = str(piece)
    for added in data.get("added_tokens", []):
        tid = int(added["id"])
        if 0 <= tid < vocab_size:
            id_to_piece[tid] = str(added["content"])

    reserved_floor = min(11, vocab_size)
    usable = max(1, vocab_size - reserved_floor)
    canon_str_to_id: dict[str, int] = {}
    next_cid = reserved_floor

    for tid in range(vocab_size):
        piece = id_to_piece.get(tid, "")
        if tid < reserved_floor or tid == eos_token_id or (
            len(piece) >= 2 and piece.startswith("<") and piece.endswith(">")
        ):
            canon_map[tid] = tid
            morph_map[tid] = tid
            continue
        decoded = piece.replace("Ġ", " ").replace("▁", " ").replace("Ċ", "\n")
        nfkc = unicodedata.normalize("NFKC", decoded).strip().lower()
        c_key = _strip_diacritics(nfkc) if nfkc else decoded.lower()
        if c_key not in canon_str_to_id:
            if next_cid < vocab_size:
                canon_str_to_id[c_key] = next_cid
                next_cid += 1
            else:
                h = int.from_bytes(
                    hashlib.blake2b(c_key.encode("utf-8"), digest_size=8).digest(), "little"
                )
                canon_str_to_id[c_key] = reserved_floor + (h % usable)
        canon_map[tid] = canon_str_to_id[c_key]

        suf_src = c_key if c_key else (nfkc if nfkc else piece.lower())
        suf = suf_src[-3:]
        mh = int.from_bytes(
            hashlib.blake2b(suf.encode("utf-8"), digest_size=8).digest(), "little"
        )
        morph_map[tid] = reserved_floor + (mh % usable)
    return canon_map, morph_map


def _compute_ngram_hashes_v3m(
    input_ids: torch.Tensor,
    doc_ids: torch.Tensor,
    canon_id_map: torch.Tensor,
    morph_suf3_map: torch.Tensor,
    buckets: tuple[int, int, int, int],
):
    B, T = input_ids.shape
    dev = input_ids.device
    t0 = input_ids.to(torch.int64)
    c0 = canon_id_map[t0].to(torch.int64)
    m0 = morph_suf3_map[t0].to(torch.int64)
    z = torch.zeros((B, 1), dtype=torch.int64, device=dev)
    t1 = torch.cat([z, t0[:, :-1]], dim=1) if T > 1 else z
    c1 = torch.cat([z, c0[:, :-1]], dim=1) if T > 1 else z
    c2 = torch.cat([z, z, c0[:, :-2]], dim=1) if T > 2 else torch.zeros_like(c0)
    m1 = torch.cat([z, m0[:, :-1]], dim=1) if T > 1 else z
    zd = torch.full((B, 1), -1, dtype=doc_ids.dtype, device=dev)
    d1 = torch.cat([zd, doc_ids[:, :-1]], dim=1) if T > 1 else zd
    d2 = torch.cat([zd, zd, doc_ids[:, :-2]], dim=1) if T > 2 else torch.full_like(doc_ids, -1)
    v2 = d1 == doc_ids
    v3 = (d2 == doc_ids) & v2
    x_r2 = t1 * 131071 + t0 * 16777619
    i_r2 = torch.where(v2, (((x_r2 ^ (x_r2 >> 13)) * 1000003) & 0x7FFFFFFFFFFFFFFF) % buckets[0], 0)
    x_c2 = c1 * 131063 + c0 * 16777619
    i_c2 = torch.where(v2, (((x_c2 ^ (x_c2 >> 13)) * 1000003) & 0x7FFFFFFFFFFFFFFF) % buckets[1], 0)
    x_c3 = c2 * 65537 + c1 * 131059 + c0 * 16777619
    i_c3 = torch.where(v3, (((x_c3 ^ (x_c3 >> 13)) * 1000003) & 0x7FFFFFFFFFFFFFFF) % buckets[2], 0)
    x_m2 = m1 * 131041 + m0 * 16777619
    i_m2 = torch.where(v2, (((x_m2 ^ (x_m2 >> 13)) * 1000003) & 0x7FFFFFFFFFFFFFFF) % buckets[3], 0)
    return i_r2, i_c2, i_c3, i_m2, v2, v3


def build_rope_cache(seq_len: int, head_dim: int, theta: float = 10000.0):
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    pos = torch.arange(seq_len, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)
    emb = torch.cat([freqs, freqs], dim=-1)
    return emb.cos().unsqueeze(0), emb.sin().unsqueeze(0)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def apply_rope(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
    c = cos.unsqueeze(1).to(q.dtype)
    s = sin.unsqueeze(1).to(q.dtype)
    return (q * c) + (_rotate_half(q) * s), (k * c) + (_rotate_half(k) * s)


def apply_spline_kan5(x: torch.Tensor, coeff: torch.Tensor) -> torch.Tensor:
    xf = x.float()
    cf = coeff.float()
    y = (
        cf[0] * xf
        + cf[1] * xf.square()
        + cf[2] * F.relu(xf + 2.0).square()
        + cf[3] * F.relu(xf + 1.0).square()
        + cf[4] * F.relu(xf).square()
        + cf[5] * F.relu(xf - 1.0).square()
        + cf[6] * F.relu(xf - 2.0).square()
    )
    return y.to(x.dtype)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig = x.dtype
        xf = x.float()
        y = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (self.weight.to(orig) * y.to(orig))


class CausalCanonConv(nn.Module):
    def __init__(self, d: int, k: int = 4) -> None:
        super().__init__()
        self.k = int(k)
        self.weight = nn.Parameter(torch.zeros(self.k - 1, d))

    def forward(self, x: torch.Tensor, doc_ids: torch.Tensor) -> torch.Tensor:
        T = x.size(1)
        out = x
        w = self.weight.to(x.dtype)
        for s in range(1, self.k):
            if T <= s:
                break
            x_prev = F.pad(x[:, :-s, :], (0, 0, s, 0))
            same = F.pad(doc_ids[:, s:] == doc_ids[:, :-s], (s, 0), value=False)
            out = out + w[s - 1] * x_prev * same.unsqueeze(-1).to(x.dtype)
        return out


class SplineFFN(nn.Module):
    def __init__(self, d: int, h: int) -> None:
        super().__init__()
        self.w_up = nn.Linear(d, h, bias=False)
        self.w_down = nn.Linear(h, d, bias=False)
        coeff = torch.zeros(7, h, dtype=torch.float32)
        coeff[4].fill_(1.0)
        self.spline_coeff = nn.Parameter(coeff)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(apply_spline_kan5(self.w_up(x), self.spline_coeff))


@dataclass
class LexicalCopyMoEConfig:
    vocab_size: int = 16384
    hidden_size: int = 384
    num_hidden_layers: int = 12
    num_attention_heads: int = 6
    num_key_value_heads: int = 3
    head_dim: int = 64
    first_k_dense_replace: int = 0
    dense_intermediate_size: int = 0
    n_routed_experts: int = 32
    num_experts_per_tok: int = 2
    moe_intermediate_size: int = 448
    n_shared_experts: int = 1
    shared_intermediate_size: int = 512
    ffn_act: str = "splinekan5"
    moe_aux_weight: float = 0.005
    routed_scaling_factor: float = 1.0
    max_position_embeddings: int = 1000
    rope_theta: float = 10000.0
    rms_norm_eps: float = 1e-5
    eos_token_id: int = 1
    residual_init_scale: bool = True
    use_lexical_memory: bool = True
    lex_mode: str = "v3m"
    bigram_buckets: int = 65536
    trigram_buckets: int = 65536
    lex_v3m_buckets: tuple[int, int, int, int] = (131071, 131063, 131059, 131041)
    lexical_dim: int = 64
    lex_mid_inject: bool = True
    use_doc_mask: bool = True
    use_copy_head: bool = True
    copy_dim: int = 128
    copy_heads: int = 2
    copy_dist_buckets: int = 32
    copy_null_key: bool = True
    copy_freq_bias: bool = True
    use_suffix_branch: bool = False
    use_value_res: bool = False
    use_gated_attn: bool = True
    use_canon_conv: bool = True
    canon_kernel: int = 4
    use_unet_skips: bool = True
    untied_lm_head: bool = True

    def resolved_dense_intermediate_size(self) -> int:
        return self.dense_intermediate_size or (self.moe_intermediate_size * self.num_experts_per_tok)

    def resolved_shared_intermediate_size(self) -> int:
        return self.shared_intermediate_size or (self.moe_intermediate_size * self.n_shared_experts)


class SplineMoE(nn.Module):
    """MoE en PyTorch estandar con enrutado FP32 y balanceo dual (bias + aux_loss)."""

    def __init__(self, cfg: LexicalCopyMoEConfig) -> None:
        super().__init__()
        self.d = cfg.hidden_size
        self.moe_h = cfg.moe_intermediate_size
        self.shared_h = cfg.resolved_shared_intermediate_size()
        self.n_experts = cfg.n_routed_experts
        self.top_k = cfg.num_experts_per_tok
        self.routed_scaling_factor = cfg.routed_scaling_factor
        self.moe_aux_weight = cfg.moe_aux_weight

        self.gate_weight = nn.Parameter(torch.empty(self.n_experts, self.d, dtype=torch.float32))
        self.register_buffer("e_score_correction_bias", torch.zeros(self.n_experts, dtype=torch.float32))
        self.register_buffer(
            "step_expert_counts",
            torch.zeros(self.n_experts, dtype=torch.float32),
            persistent=False,
        )
        self.w_up = nn.Parameter(torch.empty(self.n_experts, self.d, self.moe_h))
        self.w_down = nn.Parameter(torch.empty(self.n_experts, self.moe_h, self.d))
        coeff = torch.zeros(7, self.moe_h, dtype=torch.float32)
        coeff[4].fill_(1.0)
        self.spline_coeff = nn.Parameter(coeff)
        self.shared = SplineFFN(self.d, self.shared_h)
        self._last_aux_loss: torch.Tensor | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig = x.shape
        x_flat = x.reshape(-1, self.d)
        n_tok = x_flat.size(0)

        with torch.amp.autocast(x.device.type, enabled=False):
            router_logits = F.linear(x_flat.float(), self.gate_weight.float())
            scores = torch.sigmoid(router_logits)
            with torch.no_grad():
                topk_idx = torch.topk(
                    scores + self.e_score_correction_bias.float().unsqueeze(0),
                    k=self.top_k,
                    dim=-1,
                    sorted=False,
                )[1]
            topk_w_f32 = scores.gather(1, topk_idx)
            topk_w_f32 = topk_w_f32 / (topk_w_f32.sum(dim=-1, keepdim=True) + 1e-20)
            topk_w_f32 = topk_w_f32 * self.routed_scaling_factor

        flat_idx = topk_idx.reshape(-1)
        counts = torch.zeros(self.n_experts, device=x.device, dtype=torch.int64)
        counts.scatter_add_(0, flat_idx, torch.ones_like(flat_idx, dtype=torch.int64))
        if self.training:
            with torch.no_grad():
                self.step_expert_counts.add_(counts.float())
            if self.moe_aux_weight > 0.0:
                with torch.amp.autocast(x.device.type, enabled=False):
                    p_norm = scores / (scores.sum(dim=-1, keepdim=True) + 1e-20)
                    mean_p = p_norm.mean(dim=0)
                    f_frac = counts.detach().float() / float(max(1, n_tok * self.top_k))
                    self._last_aux_loss = float(self.n_experts) * (f_frac * mean_p).sum()
        else:
            self._last_aux_loss = None

        out_fp32 = torch.zeros_like(x_flat, dtype=torch.float32)
        xf = x_flat.float()
        wu = self.w_up.float()
        wd = self.w_down.float()
        for ei in range(self.n_experts):
            tok_m, slot = torch.where(topk_idx == ei)
            if tok_m.numel() == 0:
                continue
            he = apply_spline_kan5(xf[tok_m] @ wu[ei], self.spline_coeff)
            ye = he @ wd[ei]
            out_fp32.index_add_(0, tok_m, ye * topk_w_f32[tok_m, slot].unsqueeze(-1))
        return out_fp32.to(x.dtype).reshape(orig) + self.shared(x)

    @torch.no_grad()
    def finalize_step(self, gamma: float) -> None:
        total = self.step_expert_counts.sum()
        if float(total.item()) > 0.0 and gamma > 0.0:
            avg = total / float(self.n_experts)
            self.e_score_correction_bias.add_(torch.sign(avg - self.step_expert_counts), alpha=gamma)
        self.step_expert_counts.zero_()


class DocGQAAttention(nn.Module):
    def __init__(self, cfg: LexicalCopyMoEConfig) -> None:
        super().__init__()
        self.n_q = cfg.num_attention_heads
        self.n_kv = cfg.num_key_value_heads
        self.head_dim = cfg.head_dim
        self.q_dim = self.n_q * self.head_dim
        self.kv_dim = self.n_kv * self.head_dim
        self.wqkv = nn.Linear(cfg.hidden_size, self.q_dim + 2 * self.kv_dim, bias=False)
        self.o_proj = nn.Linear(self.q_dim, cfg.hidden_size, bias=False)
        self.q_norm = RMSNorm(self.head_dim, eps=cfg.rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, eps=cfg.rms_norm_eps)
        self.attn_gate = (
            nn.Linear(cfg.hidden_size, self.q_dim, bias=True) if cfg.use_gated_attn else None
        )

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, attn_mask=None):
        B, T, _ = x.shape
        q, k, v = self.wqkv(x).split((self.q_dim, self.kv_dim, self.kv_dim), dim=-1)
        q = self.q_norm(q.view(B, T, self.n_q, self.head_dim)).transpose(1, 2)
        k = self.k_norm(k.view(B, T, self.n_kv, self.head_dim)).transpose(1, 2)
        v = v.view(B, T, self.n_kv, self.head_dim).transpose(1, 2)
        q, k = apply_rope(q, k, cos, sin)
        if attn_mask is not None:
            y = F.scaled_dot_product_attention(
                q, k, v, attn_mask=attn_mask, is_causal=False, enable_gqa=(self.n_kv != self.n_q)
            )
        else:
            y = F.scaled_dot_product_attention(
                q, k, v, is_causal=True, enable_gqa=(self.n_kv != self.n_q)
            )
        y = y.transpose(1, 2).contiguous().view(B, T, self.q_dim)
        if self.attn_gate is not None:
            y = y * torch.sigmoid(self.attn_gate(x))
        return self.o_proj(y)


class Block(nn.Module):
    def __init__(self, cfg: LexicalCopyMoEConfig, is_dense: bool = False) -> None:
        super().__init__()
        self.is_dense = is_dense
        self.input_layernorm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.canon_a = CausalCanonConv(cfg.hidden_size, cfg.canon_kernel) if cfg.use_canon_conv else None
        self.self_attn = DocGQAAttention(cfg)
        self.post_attention_layernorm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.canon_c = CausalCanonConv(cfg.hidden_size, cfg.canon_kernel) if cfg.use_canon_conv else None
        self.mlp: nn.Module = (
            SplineFFN(cfg.hidden_size, cfg.resolved_dense_intermediate_size())
            if is_dense
            else SplineMoE(cfg)
        )

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, doc_ids, attn_mask=None):
        h_a = self.input_layernorm(x)
        if self.canon_a is not None and doc_ids is not None:
            h_a = self.canon_a(h_a, doc_ids)
        x = x + self.self_attn(h_a, cos, sin, attn_mask=attn_mask)
        h_c = self.post_attention_layernorm(x)
        if self.canon_c is not None and doc_ids is not None:
            h_c = self.canon_c(h_c, doc_ids)
        return x + self.mlp(h_c)


class LexicalCopyMoEModel(nn.Module):
    def __init__(self, cfg: LexicalCopyMoEConfig, tokenizer_dir: str | Path | None = None) -> None:
        super().__init__()
        self.cfg = cfg
        d = cfg.hidden_size
        self.embed_tokens = nn.Embedding(cfg.vocab_size, d)
        self.lm_head = nn.Linear(d, cfg.vocab_size, bias=False) if cfg.untied_lm_head else None

        b0, b1, b2, b3 = cfg.lex_v3m_buckets
        self.lex_tables = nn.ModuleList(
            [
                nn.Embedding(b0, cfg.lexical_dim),
                nn.Embedding(b1, cfg.lexical_dim),
                nn.Embedding(b2, cfg.lexical_dim),
                nn.Embedding(b3, cfg.lexical_dim),
            ]
        )
        self.lexical_proj = nn.Linear(4 * cfg.lexical_dim, d, bias=False)
        canon_map, morph_map = build_lexical_token_maps(tokenizer_dir, cfg.vocab_size, cfg.eos_token_id)
        self.register_buffer("canon_id_map", canon_map, persistent=True)
        self.register_buffer("morph_suf3_map", morph_map, persistent=True)
        if cfg.lex_mid_inject:
            self.lex_mid_proj = nn.Linear(4 * cfg.lexical_dim, d, bias=False)
            self.lex_mid_gate = nn.Linear(d, d, bias=True)
        else:
            self.lex_mid_proj = None
            self.lex_mid_gate = None

        self.layers = nn.ModuleList(
            [Block(cfg, is_dense=(i < cfg.first_k_dense_replace)) for i in range(cfg.num_hidden_layers)]
        )
        if cfg.use_unet_skips and cfg.num_hidden_layers >= 2:
            half = cfg.num_hidden_layers // 2
            self.unet_gates = nn.Parameter(torch.zeros(cfg.num_hidden_layers - half, d))
        else:
            self.register_parameter("unet_gates", None)
        self.norm = RMSNorm(d, eps=cfg.rms_norm_eps)

        hc = cfg.copy_heads
        hd_c = cfg.copy_dim // hc
        self.copy_q = nn.Linear(d, cfg.copy_dim, bias=False)
        self.copy_k = nn.Linear(d, cfg.copy_dim, bias=False)
        self.copy_q_norm = RMSNorm(hd_c, eps=cfg.rms_norm_eps)
        self.copy_k_norm = RMSNorm(hd_c, eps=cfg.rms_norm_eps)
        self.copy_temp_log = nn.Parameter(torch.zeros(hc))
        self.copy_dist_bias = nn.Parameter(torch.zeros(hc, cfg.copy_dist_buckets))
        self.copy_freq_scale = nn.Parameter(torch.zeros(hc))
        self.copy_null_logit = nn.Parameter(torch.full((hc,), -1.0))
        self.gate_proj = nn.Linear(d + 2, 1 + hc, bias=True)

        cos, sin = build_rope_cache(cfg.max_position_embeddings, cfg.head_dim, cfg.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self._init_weights()

    def _lm_head_weight(self) -> torch.Tensor:
        return self.lm_head.weight if self.lm_head is not None else self.embed_tokens.weight

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
                if isinstance(m, nn.Linear) and m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, SplineMoE):
                nn.init.normal_(m.gate_weight, mean=0.0, std=0.02)
                nn.init.normal_(m.w_up, mean=0.0, std=0.02)
                nn.init.normal_(m.w_down, mean=0.0, std=0.02)
        nn.init.normal_(self.lexical_proj.weight, mean=0.0, std=0.01)
        if self.lex_mid_proj is not None:
            nn.init.normal_(self.lex_mid_proj.weight, mean=0.0, std=0.01)
        if self.lex_mid_gate is not None:
            nn.init.zeros_(self.lex_mid_gate.weight)
            nn.init.constant_(self.lex_mid_gate.bias, -2.0)
        for layer in self.layers:
            if layer.self_attn.attn_gate is not None:
                nn.init.zeros_(layer.self_attn.attn_gate.weight)
                nn.init.constant_(layer.self_attn.attn_gate.bias, 2.0)
            if layer.canon_a is not None:
                nn.init.zeros_(layer.canon_a.weight)
            if layer.canon_c is not None:
                nn.init.zeros_(layer.canon_c.weight)
        with torch.no_grad():
            self.gate_proj.weight.zero_()
            self.gate_proj.bias.copy_(torch.tensor([1.5] + [-0.5] * self.cfg.copy_heads))
        if self.cfg.residual_init_scale:
            res_std = 0.02 / math.sqrt(2 * self.cfg.num_hidden_layers)
            for layer in self.layers:
                nn.init.normal_(layer.self_attn.o_proj.weight, mean=0.0, std=res_std)
                if layer.is_dense:
                    nn.init.normal_(layer.mlp.w_down.weight, mean=0.0, std=res_std)
                else:
                    nn.init.normal_(layer.mlp.w_down, mean=0.0, std=res_std)
                    nn.init.normal_(layer.mlp.shared.w_down.weight, mean=0.0, std=res_std)

    def forward_backbone(self, input_ids: torch.Tensor) -> torch.Tensor:
        _, T = input_ids.shape
        doc_ids = _make_doc_ids(input_ids, self.cfg.eos_token_id)
        x = self.embed_tokens(input_ids)
        i_r2, i_c2, i_c3, i_m2, v2, v3 = _compute_ngram_hashes_v3m(
            input_ids, doc_ids, self.canon_id_map, self.morph_suf3_map, self.cfg.lex_v3m_buckets
        )
        v2d = v2.unsqueeze(-1).to(x.dtype)
        v3d = v3.unsqueeze(-1).to(x.dtype)
        lex_cat = torch.cat(
            [
                self.lex_tables[0](i_r2) * v2d,
                self.lex_tables[1](i_c2) * v2d,
                self.lex_tables[2](i_c3) * v3d,
                self.lex_tables[3](i_m2) * v2d,
            ],
            dim=-1,
        )
        x = x + self.lexical_proj(lex_cat)

        attn_mask = None
        if self.cfg.use_doc_mask and (self.training or not bool((doc_ids == doc_ids[:, :1]).all().item())):
            pos = torch.arange(T, device=input_ids.device)
            attn_mask = (
                (pos.unsqueeze(1) >= pos.unsqueeze(0)).unsqueeze(0)
                & (doc_ids.unsqueeze(2) == doc_ids.unsqueeze(1))
            ).unsqueeze(1)

        cos = self.rope_cos[:, :T, :]
        sin = self.rope_sin[:, :T, :]
        n_layers = len(self.layers)
        half = n_layers // 2
        skips = []
        for idx, layer in enumerate(self.layers):
            if idx == half and self.lex_mid_proj is not None:
                x = x + self.lex_mid_proj(lex_cat) * torch.sigmoid(self.lex_mid_gate(x))
            if self.unet_gates is not None and idx >= half:
                mirror = n_layers - 1 - idx
                if 0 <= mirror < len(skips):
                    x = x + self.unet_gates[idx - half].to(x.dtype) * skips[mirror]
            x = layer(x, cos, sin, doc_ids=doc_ids, attn_mask=attn_mask)
            if self.unet_gates is not None and idx < half:
                skips.append(x)
        return self.norm(x)

    def _compute_copy_weights(self, hidden: torch.Tensor, input_ids: torch.Tensor, doc_ids: torch.Tensor):
        B, T, _ = hidden.shape
        hc = self.cfg.copy_heads
        hd_c = self.cfg.copy_dim // hc
        q_c = self.copy_q_norm(self.copy_q(hidden).view(B, T, hc, hd_c)).transpose(1, 2).float()
        k_c = self.copy_k_norm(self.copy_k(hidden).view(B, T, hc, hd_c)).transpose(1, 2).float()
        temp = self.copy_temp_log.float().exp().clamp(0.25, 4.0).view(1, hc, 1, 1)
        scores = torch.matmul(q_c, k_c.transpose(-2, -1)) * (temp / math.sqrt(hd_c))

        pos = torch.arange(T, device=hidden.device)
        causal = (pos.unsqueeze(1) >= pos.unsqueeze(0)).unsqueeze(0)
        same_doc = doc_ids.unsqueeze(2) == doc_ids.unsqueeze(1)
        allowed = causal & same_doc

        dist = (pos.unsqueeze(1) - pos.unsqueeze(0)).clamp_min(0)
        bucket = torch.floor(torch.log2(dist.float() + 1.0)).long().clamp(0, self.cfg.copy_dist_buckets - 1)
        scores = scores + self.copy_dist_bias.float()[:, bucket].unsqueeze(0)

        same_tok_doc = (input_ids.unsqueeze(2) == input_ids.unsqueeze(1)) & same_doc
        occ_at_j = (same_tok_doc & causal).sum(dim=-1).float()
        scores = scores + self.copy_freq_scale.float().view(1, hc, 1, 1) * torch.log1p(occ_at_j).view(B, 1, 1, T)

        scores = scores.masked_fill(~allowed.unsqueeze(1), float("-inf"))
        null_s = self.copy_null_logit.float().view(1, hc, 1, 1).expand(B, hc, T, 1)
        all_w = torch.softmax(torch.cat([scores, null_s], dim=-1), dim=-1)
        return all_w[..., :T], all_w[..., T]

    def forward_logits(self, input_ids: torch.Tensor) -> torch.Tensor:
        hidden = self.forward_backbone(input_ids)
        B, T, _ = hidden.shape
        doc_ids = _make_doc_ids(input_ids, self.cfg.eos_token_id)
        logits_gen = F.linear(hidden, self._lm_head_weight()).float()
        p_gen = F.softmax(logits_gen, dim=-1)
        zeros = torch.zeros((B, T, 2), dtype=hidden.dtype, device=hidden.device)
        pi = F.softmax(self.gate_proj(torch.cat([hidden, zeros], dim=-1)).float(), dim=-1)
        attn_c, p_null = self._compute_copy_weights(hidden, input_ids, doc_ids)
        hc = self.cfg.copy_heads
        pi_copy = pi[..., 1 : 1 + hc]
        pi_gen_eff = pi[..., 0] + (pi_copy * p_null.transpose(1, 2)).sum(dim=-1)
        p_mix = pi_gen_eff.unsqueeze(-1) * p_gen
        idx_copy = input_ids.unsqueeze(1).expand(B, T, T)
        for h_i in range(hc):
            p_mix = p_mix.scatter_add(2, idx_copy, pi[..., 1 + h_i : 2 + h_i] * attn_c[:, h_i])
        return torch.log(p_mix.clamp_min(1e-30))

    def forward(self, input_ids: torch.Tensor, targets: torch.Tensor | None = None) -> torch.Tensor:
        if targets is None:
            return self.forward_logits(input_ids)
        hidden = self.forward_backbone(input_ids)
        B, T, _ = hidden.shape
        doc_ids = _make_doc_ids(input_ids, self.cfg.eos_token_id)
        logits_gen = F.linear(hidden, self._lm_head_weight()).float()
        log_p_gen = -F.cross_entropy(
            logits_gen.reshape(-1, self.cfg.vocab_size),
            targets.reshape(-1),
            ignore_index=-100,
            reduction="none",
        ).view(B, T)

        zeros = torch.zeros((B, T, 2), dtype=hidden.dtype, device=hidden.device)
        log_pi = F.log_softmax(self.gate_proj(torch.cat([hidden, zeros], dim=-1)).float(), dim=-1)
        pi = log_pi.exp()
        attn_c, p_null = self._compute_copy_weights(hidden, input_ids, doc_ids)
        match_copy = (input_ids.unsqueeze(1) == targets.unsqueeze(2)).float()
        p_copy_heads = (attn_c * match_copy.unsqueeze(1)).sum(dim=-1).transpose(1, 2)
        hc = self.cfg.copy_heads
        pi_copy = pi[..., 1 : 1 + hc]
        pi_gen_eff = pi[..., 0] + (pi_copy * p_null.transpose(1, 2)).sum(dim=-1)
        l_g = torch.log(pi_gen_eff.clamp_min(1e-30)) + log_p_gen
        p_copy_weighted = (pi_copy * p_copy_heads).sum(dim=-1)
        has_c = (p_copy_weighted > 0.0) & (targets != -100)
        l_c = torch.log(torch.where(has_c, p_copy_weighted, torch.ones_like(p_copy_weighted)))
        max_l = torch.where(has_c, torch.maximum(l_g.detach(), l_c.detach()), l_g.detach())
        nll = -(max_l + torch.log(torch.exp(l_g - max_l) + torch.where(has_c, torch.exp(torch.where(has_c, l_c - max_l, torch.zeros_like(l_g))), torch.zeros_like(l_g))))
        valid = targets != -100
        loss = (nll * valid.float()).sum() / valid.float().sum().clamp_min(1.0)

        aux_list = [
            layer.mlp._last_aux_loss
            for layer in self.layers
            if isinstance(layer.mlp, SplineMoE) and layer.mlp._last_aux_loss is not None
        ]
        for layer in self.layers:
            if isinstance(layer.mlp, SplineMoE):
                layer.mlp._last_aux_loss = None
        if self.training and self.cfg.moe_aux_weight > 0.0 and aux_list:
            loss = loss + self.cfg.moe_aux_weight * torch.stack(aux_list).mean()
        return loss

    @torch.no_grad()
    def finalize_moe_step(self, gamma: float) -> None:
        for layer in self.layers:
            if isinstance(layer.mlp, SplineMoE):
                layer.mlp.finalize_step(gamma)

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def param_and_flops_accounting(self, seq_len: int | None = None) -> dict[str, int]:
        cfg = self.cfg
        d = cfg.hidden_size
        q_dim = cfg.num_attention_heads * cfg.head_dim
        kv_dim = cfg.num_key_value_heads * cfg.head_dim
        moe_h = cfg.moe_intermediate_size
        shared_h = cfg.resolved_shared_intermediate_size()
        e = cfg.n_routed_experts
        k = cfg.num_experts_per_tok
        t = seq_len or cfg.max_position_embeddings
        n_ffn_mats = 2

        p_mat_active = cfg.vocab_size * d
        p_lookup_active = cfg.vocab_size * d if cfg.untied_lm_head else 0
        p_1d_active = d
        n_moe = 0
        n_spline_act_units = 0
        n_spline_param_units = 0
        for _ in self.layers:
            p_mat_active += 2 * d * (q_dim + kv_dim)
            if cfg.use_gated_attn:
                p_mat_active += d * q_dim
                p_1d_active += q_dim
            p_1d_active += 2 * d + 2 * cfg.head_dim
            if cfg.use_canon_conv:
                p_mat_active += 2 * (cfg.canon_kernel - 1) * d
            n_moe += 1
            p_mat_active += e * d + n_ffn_mats * d * (k * moe_h + shared_h)
            n_spline_act_units += k * moe_h + shared_h
            n_spline_param_units += moe_h + shared_h

        n_tabs = 4
        p_mat_active += n_tabs * cfg.lexical_dim * d
        p_1d_active += n_tabs * cfg.lexical_dim
        if cfg.lex_mid_inject:
            p_mat_active += n_tabs * cfg.lexical_dim * d + d * d
            p_1d_active += d
        p_mat_active += 2 * d * cfg.copy_dim
        p_1d_active += 2 * (cfg.copy_dim // cfg.copy_heads)
        p_1d_active += cfg.copy_heads * cfg.copy_dist_buckets + 3 * cfg.copy_heads
        out_g = self.gate_proj.out_features
        p_mat_active += (d + 2) * out_g
        p_1d_active += out_g
        if self.unet_gates is not None:
            p_1d_active += self.unet_gates.numel()
        p_1d_active += 7 * n_spline_param_units

        total = self.num_parameters()
        active = p_mat_active + p_lookup_active + p_1d_active
        router_reserve = n_moe * (6 * k * d + 512)
        spline_reserve = 20 * n_spline_act_units
        copy_attn_flops = 6 * cfg.copy_dim * t
        f_tri = (
            6 * p_mat_active
            + 6 * cfg.num_hidden_layers * q_dim * (t + 1)
            + router_reserve
            + spline_reserve
            + copy_attn_flops
        )
        return {
            "total_params": int(total),
            "active_params": int(active),
            "flops_6n_per_tok": int(6 * active),
            "flops_ftri_per_tok": int(f_tri),
        }

    def export_hf(self, out_dir: str | Path, tokenizer_dir: str | Path, dtype: torch.dtype = torch.bfloat16) -> None:
        from safetensors.torch import save_file

        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        cfg = self.cfg
        hf_cfg = {
            "architectures": ["LexicalCopyMoEForCausalLM"],
            "model_type": "lexical_copy_moe",
            "auto_map": {
                "AutoConfig": "configuration_lexical_copy_moe.LexicalCopyMoEHFConfig",
                "AutoModelForCausalLM": "modeling_lexical_copy_moe.LexicalCopyMoEForCausalLM",
            },
            "vocab_size": cfg.vocab_size,
            "hidden_size": cfg.hidden_size,
            "num_hidden_layers": cfg.num_hidden_layers,
            "num_attention_heads": cfg.num_attention_heads,
            "num_key_value_heads": cfg.num_key_value_heads,
            "head_dim": cfg.head_dim,
            "first_k_dense_replace": cfg.first_k_dense_replace,
            "dense_intermediate_size": cfg.resolved_dense_intermediate_size(),
            "n_routed_experts": cfg.n_routed_experts,
            "num_experts_per_tok": cfg.num_experts_per_tok,
            "moe_intermediate_size": cfg.moe_intermediate_size,
            "n_shared_experts": cfg.n_shared_experts,
            "shared_intermediate_size": cfg.resolved_shared_intermediate_size(),
            "ffn_act": cfg.ffn_act,
            "routed_scaling_factor": cfg.routed_scaling_factor,
            "max_position_embeddings": cfg.max_position_embeddings,
            "rope_theta": cfg.rope_theta,
            "rms_norm_eps": cfg.rms_norm_eps,
            "eos_token_id": cfg.eos_token_id,
            "use_lexical_memory": cfg.use_lexical_memory,
            "lex_mode": cfg.lex_mode,
            "bigram_buckets": cfg.bigram_buckets,
            "trigram_buckets": cfg.trigram_buckets,
            "lex_v3m_buckets": list(cfg.lex_v3m_buckets),
            "lexical_dim": cfg.lexical_dim,
            "lex_mid_inject": cfg.lex_mid_inject,
            "use_doc_mask": cfg.use_doc_mask,
            "use_copy_head": cfg.use_copy_head,
            "copy_dim": cfg.copy_dim,
            "copy_heads": cfg.copy_heads,
            "copy_dist_buckets": cfg.copy_dist_buckets,
            "copy_null_key": cfg.copy_null_key,
            "copy_freq_bias": cfg.copy_freq_bias,
            "use_suffix_branch": cfg.use_suffix_branch,
            "use_value_res": cfg.use_value_res,
            "use_gated_attn": cfg.use_gated_attn,
            "use_canon_conv": cfg.use_canon_conv,
            "canon_kernel": cfg.canon_kernel,
            "use_unet_skips": cfg.use_unet_skips,
            "untied_lm_head": cfg.untied_lm_head,
            "tie_word_embeddings": not cfg.untied_lm_head,
            "torch_dtype": "float32",
        }
        (out_path / "config.json").write_text(json.dumps(hf_cfg, indent=2), encoding="utf-8")
        (out_path / "configuration_lexical_copy_moe.py").write_text(_EXPORT_CONFIG_PY, encoding="utf-8")
        (out_path / "modeling_lexical_copy_moe.py").write_text(_EXPORT_MODELING_PY, encoding="utf-8")

        keep_fp32 = (
            "e_score_correction_bias",
            "gate_weight",
            "norm",
            "spline_coeff",
            "canon_",
            "unet_gates",
            "copy_",
            "gate_proj",
            "suffix_",
            "v_res_alpha",
            "lex_mid_gate",
        )
        state = {}
        for k, v in self.state_dict().items():
            if "step_expert_counts" in k or k in ("rope_cos", "rope_sin"):
                continue
            if k in ("canon_id_map", "morph_suf3_map"):
                state[k] = v.detach().cpu().to(torch.int32).contiguous()
            elif any(s in k for s in keep_fp32):
                state[k] = v.detach().cpu().to(torch.float32).contiguous()
            else:
                state[k] = v.detach().cpu().to(dtype).contiguous()
        save_file(state, str(out_path / "model.safetensors"), metadata={"format": "pt"})
        tok_src = Path(tokenizer_dir) / "tokenizer.json"
        if tok_src.is_file():
            shutil.copyfile(tok_src, out_path / "tokenizer.json")
            tok_cfg = {
                "tokenizer_class": "PreTrainedTokenizerFast",
                "bos_token": "<bos>",
                "eos_token": "<eos>",
                "clean_up_tokenization_spaces": False,
            }
            (out_path / "tokenizer_config.json").write_text(json.dumps(tok_cfg, indent=2) + "\n", encoding="utf-8")

_EXPORT_CONFIG_PY = '''"""HuggingFace configuration for LexicalCopyMoE (standard PyTorch, self-contained)."""

from transformers import PretrainedConfig


class LexicalCopyMoEHFConfig(PretrainedConfig):
    model_type = "lexical_copy_moe"

    def __init__(
        self,
        vocab_size=16384,
        hidden_size=512,
        num_hidden_layers=12,
        num_attention_heads=8,
        num_key_value_heads=2,
        head_dim=64,
        first_k_dense_replace=0,
        dense_intermediate_size=1024,
        n_routed_experts=32,
        num_experts_per_tok=2,
        moe_intermediate_size=512,
        n_shared_experts=1,
        shared_intermediate_size=512,
        ffn_act="swiglu",
        routed_scaling_factor=1.0,
        max_position_embeddings=1000,
        rope_theta=10000.0,
        rms_norm_eps=1e-5,
        eos_token_id=1,
        use_lexical_memory=True,
        lex_mode="v2",
        bigram_buckets=65536,
        trigram_buckets=65536,
        lex_v3m_buckets=None,
        lexical_dim=64,
        lex_mid_inject=False,
        use_doc_mask=True,
        use_copy_head=True,
        copy_dim=64,
        copy_heads=1,
        copy_dist_buckets=0,
        copy_null_key=False,
        copy_freq_bias=False,
        use_suffix_branch=True,
        use_value_res=False,
        use_gated_attn=False,
        use_canon_conv=False,
        canon_kernel=4,
        use_unet_skips=False,
        untied_lm_head=False,
        tie_word_embeddings=True,
        **kwargs,
    ):
        super().__init__(
            eos_token_id=eos_token_id,
            tie_word_embeddings=tie_word_embeddings,
            **kwargs,
        )
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = head_dim
        self.first_k_dense_replace = first_k_dense_replace
        self.dense_intermediate_size = dense_intermediate_size
        self.n_routed_experts = n_routed_experts
        self.num_experts_per_tok = num_experts_per_tok
        self.moe_intermediate_size = moe_intermediate_size
        self.n_shared_experts = n_shared_experts
        self.shared_intermediate_size = shared_intermediate_size
        self.ffn_act = ffn_act
        self.routed_scaling_factor = routed_scaling_factor
        self.max_position_embeddings = max_position_embeddings
        self.rope_theta = rope_theta
        self.rms_norm_eps = rms_norm_eps
        self.use_lexical_memory = use_lexical_memory
        self.lex_mode = lex_mode
        self.bigram_buckets = bigram_buckets
        self.trigram_buckets = trigram_buckets
        self.lex_v3m_buckets = list(lex_v3m_buckets) if lex_v3m_buckets is not None else [131071, 131063, 131059, 131041]
        self.lexical_dim = lexical_dim
        self.lex_mid_inject = lex_mid_inject
        self.use_doc_mask = use_doc_mask
        self.use_copy_head = use_copy_head
        self.copy_dim = copy_dim
        self.copy_heads = copy_heads
        self.copy_dist_buckets = copy_dist_buckets
        self.copy_null_key = copy_null_key
        self.copy_freq_bias = copy_freq_bias
        self.use_suffix_branch = use_suffix_branch
        self.use_value_res = use_value_res
        self.use_gated_attn = use_gated_attn
        self.use_canon_conv = use_canon_conv
        self.canon_kernel = canon_kernel
        self.use_unet_skips = use_unet_skips
        self.untied_lm_head = untied_lm_head
'''

_EXPORT_MODELING_PY = '''"""Minimal standard-PyTorch HuggingFace model for LexicalCopyMoE."""

import math
import torch
from torch import nn
import torch.nn.functional as F
from transformers import PreTrainedModel
from transformers.modeling_outputs import CausalLMOutputWithPast

from .configuration_lexical_copy_moe import LexicalCopyMoEHFConfig


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        orig = x.dtype
        xf = x.float()
        y = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (y * self.weight.float()).to(orig)


def _rotate_half(x):
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def _apply_rope(q, k, cos, sin):
    c = cos.unsqueeze(1).to(q.dtype)
    s = sin.unsqueeze(1).to(q.dtype)
    return (q * c) + (_rotate_half(q) * s), (k * c) + (_rotate_half(k) * s)


def _make_doc_ids(input_ids, eos_token_id):
    return (input_ids == eos_token_id).cumsum(dim=1)


def _ngram_hashes(input_ids, doc_ids, bigram_buckets, trigram_buckets):
    B, T = input_ids.shape
    dev = input_ids.device
    t0 = input_ids.to(torch.int64)
    z = torch.zeros((B, 1), dtype=torch.int64, device=dev)
    t1 = torch.cat([z, t0[:, :-1]], dim=1) if T > 1 else z
    t2 = torch.cat([z, z, t0[:, :-2]], dim=1) if T > 2 else torch.zeros_like(t0)
    zd = torch.full((B, 1), -1, dtype=doc_ids.dtype, device=dev)
    d1 = torch.cat([zd, doc_ids[:, :-1]], dim=1) if T > 1 else zd
    d2 = torch.cat([zd, zd, doc_ids[:, :-2]], dim=1) if T > 2 else torch.full_like(doc_ids, -1)
    v2 = d1 == doc_ids
    v3 = (d2 == doc_ids) & v2
    x2 = t1 * 131071 + t0 * 16777619
    h2 = ((x2 ^ (x2 >> 13)) * 1000003) & 0x7FFFFFFFFFFFFFFF
    i2 = torch.where(v2, h2 % bigram_buckets, torch.zeros_like(h2))
    x3 = t2 * 65537 + t1 * 131071 + t0 * 16777619
    h3 = ((x3 ^ (x3 >> 13)) * 1000003) & 0x7FFFFFFFFFFFFFFF
    i3 = torch.where(v3, h3 % trigram_buckets, torch.zeros_like(h3))
    return i2, v2, i3, v3


def _ngram_hashes_v3m(input_ids, doc_ids, canon_id_map, morph_suf3_map, buckets):
    B, T = input_ids.shape
    dev = input_ids.device
    t0 = input_ids.to(torch.int64)
    c0 = canon_id_map[t0].to(torch.int64)
    m0 = morph_suf3_map[t0].to(torch.int64)
    z = torch.zeros((B, 1), dtype=torch.int64, device=dev)
    t1 = torch.cat([z, t0[:, :-1]], dim=1) if T > 1 else z
    c1 = torch.cat([z, c0[:, :-1]], dim=1) if T > 1 else z
    c2 = torch.cat([z, z, c0[:, :-2]], dim=1) if T > 2 else torch.zeros_like(c0)
    m1 = torch.cat([z, m0[:, :-1]], dim=1) if T > 1 else z
    zd = torch.full((B, 1), -1, dtype=doc_ids.dtype, device=dev)
    d1 = torch.cat([zd, doc_ids[:, :-1]], dim=1) if T > 1 else zd
    d2 = torch.cat([zd, zd, doc_ids[:, :-2]], dim=1) if T > 2 else torch.full_like(doc_ids, -1)
    v2 = d1 == doc_ids
    v3 = (d2 == doc_ids) & v2
    xr2 = t1 * 131071 + t0 * 16777619
    ir2 = torch.where(v2, (((xr2 ^ (xr2 >> 13)) * 1000003) & 0x7FFFFFFFFFFFFFFF) % buckets[0], 0)
    xc2 = c1 * 131063 + c0 * 16777619
    ic2 = torch.where(v2, (((xc2 ^ (xc2 >> 13)) * 1000003) & 0x7FFFFFFFFFFFFFFF) % buckets[1], 0)
    xc3 = c2 * 65537 + c1 * 131059 + c0 * 16777619
    ic3 = torch.where(v3, (((xc3 ^ (xc3 >> 13)) * 1000003) & 0x7FFFFFFFFFFFFFFF) % buckets[2], 0)
    xm2 = m1 * 131041 + m0 * 16777619
    im2 = torch.where(v2, (((xm2 ^ (xm2 >> 13)) * 1000003) & 0x7FFFFFFFFFFFFFFF) % buckets[3], 0)
    return ir2, ic2, ic3, im2, v2, v3


def _apply_spline_kan5(x, coeff):
    xf = x.float()
    cf = coeff.float()
    y = (
        cf[0] * xf
        + cf[1] * xf.square()
        + cf[2] * F.relu(xf + 2.0).square()
        + cf[3] * F.relu(xf + 1.0).square()
        + cf[4] * F.relu(xf).square()
        + cf[5] * F.relu(xf - 1.0).square()
        + cf[6] * F.relu(xf - 2.0).square()
    )
    return y.to(x.dtype)


class CausalCanonConv(nn.Module):
    def __init__(self, d, k=4):
        super().__init__()
        self.k = int(k)
        self.weight = nn.Parameter(torch.zeros(self.k - 1, d))

    def forward(self, x, doc_ids):
        T = x.size(1)
        out = x
        w = self.weight.to(x.dtype)
        for s in range(1, self.k):
            if T <= s:
                break
            x_prev = F.pad(x[:, :-s, :], (0, 0, s, 0))
            same = F.pad(doc_ids[:, s:] == doc_ids[:, :-s], (s, 0), value=False)
            out = out + w[s - 1] * x_prev * same.unsqueeze(-1).to(x.dtype)
        return out


class SwiGLU(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.h = h
        self.w_gate_up = nn.Linear(d, 2 * h, bias=False)
        self.w_down = nn.Linear(h, d, bias=False)

    def forward(self, x):
        g, u = self.w_gate_up(x).split(self.h, dim=-1)
        return self.w_down(F.silu(g) * u)


class SplineFFN(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.w_up = nn.Linear(d, h, bias=False)
        self.w_down = nn.Linear(h, d, bias=False)
        coeff = torch.zeros(7, h, dtype=torch.float32)
        coeff[4].fill_(1.0)
        self.spline_coeff = nn.Parameter(coeff)

    def forward(self, x):
        return self.w_down(_apply_spline_kan5(self.w_up(x), self.spline_coeff))


class ReferenceMoE(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.d = cfg.hidden_size
        self.moe_h = cfg.moe_intermediate_size
        self.n_experts = cfg.n_routed_experts
        self.top_k = cfg.num_experts_per_tok
        self.routed_scaling_factor = cfg.routed_scaling_factor
        self.gate_weight = nn.Parameter(torch.empty(self.n_experts, self.d, dtype=torch.float32))
        self.register_buffer("e_score_correction_bias", torch.zeros(self.n_experts, dtype=torch.float32))
        self.w_gate_up = nn.Parameter(torch.empty(self.n_experts, self.d, 2 * self.moe_h))
        self.w_down = nn.Parameter(torch.empty(self.n_experts, self.moe_h, self.d))
        self.shared = SwiGLU(self.d, self.moe_h * cfg.n_shared_experts)

    def forward(self, x):
        orig = x.shape
        xf = x.reshape(-1, self.d).float()
        logits = F.linear(xf, self.gate_weight.float())
        scores = torch.sigmoid(logits)
        topk_idx = torch.topk(scores + self.e_score_correction_bias.float().unsqueeze(0), k=self.top_k, dim=-1, sorted=False)[1]
        topk_w = scores.gather(1, topk_idx)
        topk_w = (topk_w / (topk_w.sum(dim=-1, keepdim=True) + 1e-20)) * self.routed_scaling_factor
        out = torch.zeros_like(xf)
        w_gu = self.w_gate_up.float()
        w_dn = self.w_down.float()
        for ei in range(self.n_experts):
            tok_m, slot = torch.where(topk_idx == ei)
            if tok_m.numel() == 0:
                continue
            gu = xf[tok_m] @ w_gu[ei]
            g, u = gu.split(self.moe_h, dim=-1)
            ye = (F.silu(g) * u) @ w_dn[ei]
            out.index_add_(0, tok_m, ye * topk_w[tok_m, slot].unsqueeze(-1))
        return out.to(x.dtype).reshape(orig) + self.shared(x)


class ReferenceSplineMoE(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.d = cfg.hidden_size
        self.moe_h = cfg.moe_intermediate_size
        self.n_experts = cfg.n_routed_experts
        self.top_k = cfg.num_experts_per_tok
        self.routed_scaling_factor = cfg.routed_scaling_factor
        self.gate_weight = nn.Parameter(torch.empty(self.n_experts, self.d, dtype=torch.float32))
        self.register_buffer("e_score_correction_bias", torch.zeros(self.n_experts, dtype=torch.float32))
        self.w_up = nn.Parameter(torch.empty(self.n_experts, self.d, self.moe_h))
        self.w_down = nn.Parameter(torch.empty(self.n_experts, self.moe_h, self.d))
        coeff = torch.zeros(7, self.moe_h, dtype=torch.float32)
        coeff[4].fill_(1.0)
        self.spline_coeff = nn.Parameter(coeff)
        shared_h = getattr(cfg, "shared_intermediate_size", 0) or (self.moe_h * cfg.n_shared_experts)
        self.shared = SplineFFN(self.d, shared_h)

    def forward(self, x):
        orig = x.shape
        xf = x.reshape(-1, self.d).float()
        logits = F.linear(xf, self.gate_weight.float())
        scores = torch.sigmoid(logits)
        topk_idx = torch.topk(scores + self.e_score_correction_bias.float().unsqueeze(0), k=self.top_k, dim=-1, sorted=False)[1]
        topk_w = scores.gather(1, topk_idx)
        topk_w = (topk_w / (topk_w.sum(dim=-1, keepdim=True) + 1e-20)) * self.routed_scaling_factor
        out = torch.zeros_like(xf)
        wu = self.w_up.float()
        wd = self.w_down.float()
        for ei in range(self.n_experts):
            tok_m, slot = torch.where(topk_idx == ei)
            if tok_m.numel() == 0:
                continue
            he = _apply_spline_kan5(xf[tok_m] @ wu[ei], self.spline_coeff)
            ye = he @ wd[ei]
            out.index_add_(0, tok_m, ye * topk_w[tok_m, slot].unsqueeze(-1))
        return out.to(x.dtype).reshape(orig) + self.shared(x)


class Attention(nn.Module):
    def __init__(self, cfg, has_v_res=False):
        super().__init__()
        self.n_q = cfg.num_attention_heads
        self.n_kv = cfg.num_key_value_heads
        self.head_dim = cfg.head_dim
        self.q_dim = self.n_q * self.head_dim
        self.kv_dim = self.n_kv * self.head_dim
        self.wqkv = nn.Linear(cfg.hidden_size, self.q_dim + 2 * self.kv_dim, bias=False)
        self.o_proj = nn.Linear(self.q_dim, cfg.hidden_size, bias=False)
        self.q_norm = RMSNorm(self.head_dim, eps=cfg.rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, eps=cfg.rms_norm_eps)
        self.attn_gate = nn.Linear(cfg.hidden_size, self.q_dim, bias=True) if getattr(cfg, "use_gated_attn", False) else None
        if has_v_res:
            self.v_res_alpha = nn.Parameter(torch.zeros(1))
        else:
            self.register_parameter("v_res_alpha", None)

    def forward(self, x, cos, sin, attn_mask=None, v0=None, return_v=False):
        B, T, _ = x.shape
        q, k, v = self.wqkv(x).split((self.q_dim, self.kv_dim, self.kv_dim), dim=-1)
        q = self.q_norm(q.view(B, T, self.n_q, self.head_dim)).transpose(1, 2)
        k = self.k_norm(k.view(B, T, self.n_kv, self.head_dim)).transpose(1, 2)
        v = v.view(B, T, self.n_kv, self.head_dim).transpose(1, 2)
        v_raw = v if return_v else None
        if v0 is not None and self.v_res_alpha is not None:
            v = v + self.v_res_alpha.to(v.dtype) * v0
        q, k = _apply_rope(q, k, cos, sin)
        if attn_mask is not None:
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=False, enable_gqa=(self.n_kv != self.n_q))
        else:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=(self.n_kv != self.n_q))
        y = y.transpose(1, 2).contiguous().view(B, T, self.q_dim)
        if self.attn_gate is not None:
            y = y * torch.sigmoid(self.attn_gate(x))
        out = self.o_proj(y)
        return (out, v_raw) if return_v else out


class Block(nn.Module):
    def __init__(self, cfg, is_dense, has_v_res=False):
        super().__init__()
        use_canon = getattr(cfg, "use_canon_conv", False)
        ck = getattr(cfg, "canon_kernel", 4)
        self.input_layernorm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.canon_a = CausalCanonConv(cfg.hidden_size, ck) if use_canon else None
        self.self_attn = Attention(cfg, has_v_res=has_v_res)
        self.post_attention_layernorm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.canon_c = CausalCanonConv(cfg.hidden_size, ck) if use_canon else None
        ffn_act = getattr(cfg, "ffn_act", "swiglu")
        if is_dense:
            self.mlp = SplineFFN(cfg.hidden_size, cfg.dense_intermediate_size) if ffn_act == "splinekan5" else SwiGLU(cfg.hidden_size, cfg.dense_intermediate_size)
        else:
            self.mlp = ReferenceSplineMoE(cfg) if ffn_act == "splinekan5" else ReferenceMoE(cfg)

    def forward(self, x, cos, sin, doc_ids=None, attn_mask=None, v0=None, return_v=False):
        h_a = self.input_layernorm(x)
        if self.canon_a is not None and doc_ids is not None:
            h_a = self.canon_a(h_a, doc_ids)
        if return_v:
            a, v_raw = self.self_attn(h_a, cos, sin, attn_mask=attn_mask, return_v=True)
            x = x + a
            h_c = self.post_attention_layernorm(x)
            if self.canon_c is not None and doc_ids is not None:
                h_c = self.canon_c(h_c, doc_ids)
            return x + self.mlp(h_c), v_raw
        x = x + self.self_attn(h_a, cos, sin, attn_mask=attn_mask, v0=v0)
        h_c = self.post_attention_layernorm(x)
        if self.canon_c is not None and doc_ids is not None:
            h_c = self.canon_c(h_c, doc_ids)
        return x + self.mlp(h_c)


class LexicalCopyMoEForCausalLM(PreTrainedModel):
    config_class = LexicalCopyMoEHFConfig
    _tied_weights_keys = []

    def __init__(self, config):
        super().__init__(config)
        d = config.hidden_size
        self.embed_tokens = nn.Embedding(config.vocab_size, d)
        self.lm_head = nn.Linear(d, config.vocab_size, bias=False) if getattr(config, "untied_lm_head", False) else None
        lex_mode = getattr(config, "lex_mode", "v2")
        if config.use_lexical_memory:
            if lex_mode == "v3m":
                b0, b1, b2, b3 = config.lex_v3m_buckets
                self.lex_tables = nn.ModuleList([
                    nn.Embedding(b0, config.lexical_dim),
                    nn.Embedding(b1, config.lexical_dim),
                    nn.Embedding(b2, config.lexical_dim),
                    nn.Embedding(b3, config.lexical_dim),
                ])
                self.bigram_table = None
                self.trigram_table = None
                self.lexical_proj = nn.Linear(4 * config.lexical_dim, d, bias=False)
                self.register_buffer("canon_id_map", torch.arange(config.vocab_size, dtype=torch.int32), persistent=True)
                self.register_buffer("morph_suf3_map", torch.arange(config.vocab_size, dtype=torch.int32), persistent=True)
                in_lex = 4 * config.lexical_dim
            else:
                self.lex_tables = None
                self.bigram_table = nn.Embedding(config.bigram_buckets, config.lexical_dim)
                self.trigram_table = nn.Embedding(config.trigram_buckets, config.lexical_dim)
                self.lexical_proj = nn.Linear(2 * config.lexical_dim, d, bias=False)
                in_lex = 2 * config.lexical_dim
            if getattr(config, "lex_mid_inject", False):
                self.lex_mid_proj = nn.Linear(in_lex, d, bias=False)
                self.lex_mid_gate = nn.Linear(d, d, bias=True)
            else:
                self.lex_mid_proj = None
                self.lex_mid_gate = None
        else:
            self.lex_tables = None
            self.bigram_table = None
            self.trigram_table = None
            self.lexical_proj = None
            self.lex_mid_proj = None
            self.lex_mid_gate = None

        self.layers = nn.ModuleList([
            Block(config, i < config.first_k_dense_replace, has_v_res=(getattr(config, "use_value_res", False) and i > 0))
            for i in range(config.num_hidden_layers)
        ])
        if getattr(config, "use_unet_skips", False) and config.num_hidden_layers >= 2:
            half = config.num_hidden_layers // 2
            self.unet_gates = nn.Parameter(torch.zeros(config.num_hidden_layers - half, d))
        else:
            self.register_parameter("unet_gates", None)

        self.norm = RMSNorm(d, eps=config.rms_norm_eps)
        hc = getattr(config, "copy_heads", 1)
        if config.use_copy_head:
            hd_c = config.copy_dim // hc
            self.copy_q = nn.Linear(d, config.copy_dim, bias=False)
            self.copy_k = nn.Linear(d, config.copy_dim, bias=False)
            self.copy_q_norm = RMSNorm(hd_c, eps=config.rms_norm_eps)
            self.copy_k_norm = RMSNorm(hd_c, eps=config.rms_norm_eps)
            has_adv = hc > 1 or getattr(config, "copy_dist_buckets", 0) > 0 or getattr(config, "copy_null_key", False) or getattr(config, "copy_freq_bias", False)
            self.copy_temp_log = nn.Parameter(torch.zeros(hc)) if has_adv else None
            self.copy_dist_bias = nn.Parameter(torch.zeros(hc, config.copy_dist_buckets)) if getattr(config, "copy_dist_buckets", 0) > 0 else None
            self.copy_freq_scale = nn.Parameter(torch.zeros(hc)) if getattr(config, "copy_freq_bias", False) else None
            self.copy_null_logit = nn.Parameter(torch.full((hc,), -1.0)) if getattr(config, "copy_null_key", False) else None
        else:
            self.copy_q = None
            self.copy_k = None
            self.copy_q_norm = None
            self.copy_k_norm = None
            self.copy_temp_log = None
            self.copy_dist_bias = None
            self.copy_freq_scale = None
            self.copy_null_logit = None
        if config.use_suffix_branch:
            self.suffix_len_logits = nn.Parameter(torch.tensor([0.0, 2.0, 4.0, 6.0]))
            self.suffix_rec_raw = nn.Parameter(torch.tensor(-0.4328))
        else:
            self.register_parameter("suffix_len_logits", None)
            self.register_parameter("suffix_rec_raw", None)
        if config.use_copy_head or config.use_suffix_branch:
            gate_out = 3 if hc == 1 else (1 + hc)
            self.gate_proj = nn.Linear(d + 2, gate_out, bias=True)
        else:
            self.gate_proj = None
        inv_freq = 1.0 / (config.rope_theta ** (torch.arange(0, config.head_dim, 2, dtype=torch.float32) / config.head_dim))
        pos = torch.arange(config.max_position_embeddings, dtype=torch.float32)
        freqs = torch.outer(pos, inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)
        self.register_buffer("rope_cos", emb.cos().unsqueeze(0), persistent=False)
        self.register_buffer("rope_sin", emb.sin().unsqueeze(0), persistent=False)
        self.post_init()

    def get_input_embeddings(self):
        return self.embed_tokens

    def set_input_embeddings(self, value):
        self.embed_tokens = value

    def get_output_embeddings(self):
        return self.lm_head

    def _suffix_weights(self, input_ids, doc_ids):
        B, T = input_ids.shape
        dev = input_ids.device
        if T < 2:
            z = torch.zeros((B, T, T), dtype=torch.float32, device=dev)
            return z, torch.zeros((B, T), dtype=torch.bool, device=dev), torch.zeros((B, T), dtype=torch.float32, device=dev)
        pos = torch.arange(T, device=dev)
        strict_past = pos.unsqueeze(1) > pos.unsqueeze(0)
        same_tok_doc = (input_ids.unsqueeze(2) == input_ids.unsqueeze(1)) & (doc_ids.unsqueeze(2) == doc_ids.unsqueeze(1))
        m1 = same_tok_doc & strict_past.unsqueeze(0)

        def _prev_m(shift):
            st = torch.zeros((B, T, T), dtype=torch.bool, device=dev)
            dp = torch.zeros((B, T), dtype=torch.bool, device=dev)
            if T > shift:
                st[:, shift:, shift:] = same_tok_doc[:, :-shift, :-shift]
                dp[:, shift:] = doc_ids[:, shift:] == doc_ids[:, :-shift]
            return st & dp.unsqueeze(2)

        m2 = m1 & _prev_m(1)
        m3 = m2 & _prev_m(2)
        m4 = m3 & _prev_m(3)
        match_len = m1.long() + m2.long() + m3.long() + m4.long()
        has_suf = m1.any(dim=-1)
        max_len = match_len.amax(dim=-1).float()
        w_table = torch.cat([torch.zeros((1,), dtype=torch.float32, device=dev), self.suffix_len_logits.float()], dim=0)
        dist = (pos.unsqueeze(1) - pos.unsqueeze(0)).clamp_min(0).float()
        score = w_table[match_len] - F.softplus(self.suffix_rec_raw.float()) * torch.log1p(dist).unsqueeze(0)
        score = score.masked_fill(~m1, -1e9)
        safe = torch.where(has_suf.unsqueeze(-1), score, torch.zeros_like(score))
        return torch.softmax(safe, dim=-1) * has_suf.unsqueeze(-1).float(), has_suf, max_len

    def forward(self, input_ids=None, attention_mask=None, labels=None, **kwargs):
        cfg = self.config
        B, T = input_ids.shape
        doc_ids = _make_doc_ids(input_ids, cfg.eos_token_id)
        x = self.embed_tokens(input_ids)
        lex_cat = None
        if cfg.use_lexical_memory:
            if self.lex_tables is not None:
                i_r2, i_c2, i_c3, i_m2, v2, v3 = _ngram_hashes_v3m(
                    input_ids, doc_ids, self.canon_id_map, self.morph_suf3_map, cfg.lex_v3m_buckets
                )
                v2d = v2.unsqueeze(-1).to(x.dtype)
                v3d = v3.unsqueeze(-1).to(x.dtype)
                lex_cat = torch.cat([
                    self.lex_tables[0](i_r2) * v2d,
                    self.lex_tables[1](i_c2) * v2d,
                    self.lex_tables[2](i_c3) * v3d,
                    self.lex_tables[3](i_m2) * v2d,
                ], dim=-1)
                x = x + self.lexical_proj(lex_cat)
            elif self.bigram_table is not None:
                i2, v2, i3, v3 = _ngram_hashes(input_ids, doc_ids, cfg.bigram_buckets, cfg.trigram_buckets)
                bv = self.bigram_table(i2) * v2.unsqueeze(-1).to(x.dtype)
                tv = self.trigram_table(i3) * v3.unsqueeze(-1).to(x.dtype)
                lex_cat = torch.cat([bv, tv], dim=-1)
                x = x + self.lexical_proj(lex_cat)

        attn_mask = None
        if cfg.use_doc_mask and not bool((doc_ids == doc_ids[:, :1]).all().item()):
            pos = torch.arange(T, device=input_ids.device)
            attn_mask = ((pos.unsqueeze(1) >= pos.unsqueeze(0)).unsqueeze(0) & (doc_ids.unsqueeze(2) == doc_ids.unsqueeze(1))).unsqueeze(1)

        cos = self.rope_cos[:, :T, :]
        sin = self.rope_sin[:, :T, :]
        v0 = None
        n_layers = len(self.layers)
        half = n_layers // 2
        skips = []
        for idx, layer in enumerate(self.layers):
            if idx == half and self.lex_mid_proj is not None and lex_cat is not None:
                x = x + self.lex_mid_proj(lex_cat) * torch.sigmoid(self.lex_mid_gate(x))
            if self.unet_gates is not None and idx >= half:
                mirror = n_layers - 1 - idx
                if 0 <= mirror < len(skips):
                    x = x + self.unet_gates[idx - half].to(x.dtype) * skips[mirror]
            if getattr(cfg, "use_value_res", False) and idx == 0:
                x, v0 = layer(x, cos, sin, doc_ids=doc_ids, attn_mask=attn_mask, return_v=True)
            else:
                x = layer(x, cos, sin, doc_ids=doc_ids, attn_mask=attn_mask, v0=v0)
            if self.unet_gates is not None and idx < half:
                skips.append(x)
        h = self.norm(x)
        w_out = self.lm_head.weight if self.lm_head is not None else self.embed_tokens.weight
        logits_gen = F.linear(h, w_out).float()

        if not cfg.use_copy_head and not cfg.use_suffix_branch:
            log_p = F.log_softmax(logits_gen, dim=-1)
        else:
            p_gen = F.softmax(logits_gen, dim=-1)
            if cfg.use_suffix_branch:
                attn_suf, has_suf, max_len = self._suffix_weights(input_ids, doc_ids)
            else:
                attn_suf = None
                has_suf = torch.zeros((B, T), dtype=torch.bool, device=input_ids.device)
                max_len = torch.zeros((B, T), dtype=torch.float32, device=input_ids.device)
            feats = torch.stack([has_suf.to(h.dtype), (max_len / 4.0).to(h.dtype)], dim=-1)
            g_logits = self.gate_proj(torch.cat([h, feats], dim=-1)).float()
            hc = getattr(cfg, "copy_heads", 1)
            if hc == 1:
                if not cfg.use_copy_head:
                    g_logits[..., 1] = float("-inf")
                if not cfg.use_suffix_branch:
                    g_logits[..., 2] = float("-inf")
                else:
                    g_logits[..., 2] = torch.where(has_suf, g_logits[..., 2], torch.full_like(g_logits[..., 2], float("-inf")))
            pi = F.softmax(g_logits, dim=-1)
            if cfg.use_copy_head:
                hd_c = cfg.copy_dim // hc
                qc = self.copy_q_norm(self.copy_q(h).view(B, T, hc, hd_c)).transpose(1, 2).float()
                kc = self.copy_k_norm(self.copy_k(h).view(B, T, hc, hd_c)).transpose(1, 2).float()
                sc = torch.matmul(qc, kc.transpose(-2, -1)) / math.sqrt(hd_c)
                if self.copy_temp_log is not None:
                    sc = sc * self.copy_temp_log.float().exp().clamp(0.25, 4.0).view(1, hc, 1, 1)
                pos = torch.arange(T, device=input_ids.device)
                causal = (pos.unsqueeze(1) >= pos.unsqueeze(0)).unsqueeze(0)
                same_doc = doc_ids.unsqueeze(2) == doc_ids.unsqueeze(1)
                if self.copy_dist_bias is not None:
                    dist = (pos.unsqueeze(1) - pos.unsqueeze(0)).clamp_min(0)
                    bucket = torch.floor(torch.log2(dist.float() + 1.0)).long().clamp(0, cfg.copy_dist_buckets - 1)
                    sc = sc + self.copy_dist_bias.float()[:, bucket].unsqueeze(0)
                if self.copy_freq_scale is not None:
                    same_tok_doc = (input_ids.unsqueeze(2) == input_ids.unsqueeze(1)) & same_doc
                    occ_at_j = (same_tok_doc & causal).sum(dim=-1).float()
                    sc = sc + self.copy_freq_scale.float().view(1, hc, 1, 1) * torch.log1p(occ_at_j).view(B, 1, 1, T)
                allowed = causal & same_doc
                sc = sc.masked_fill(~allowed.unsqueeze(1), float("-inf"))
                if self.copy_null_logit is not None:
                    null_s = self.copy_null_logit.float().view(1, hc, 1, 1).expand(B, hc, T, 1)
                    all_w = torch.softmax(torch.cat([sc, null_s], dim=-1), dim=-1)
                    attn_c, p_null = all_w[..., :T], all_w[..., T]
                    pi_gen_eff = pi[..., 0] + (pi[..., 1 : 1 + hc] * p_null.transpose(1, 2)).sum(dim=-1)
                else:
                    attn_c = torch.softmax(sc, dim=-1)
                    pi_gen_eff = pi[..., 0]
                p_mix = pi_gen_eff.unsqueeze(-1) * p_gen
                idx_copy = input_ids.unsqueeze(1).expand(B, T, T)
                for h_i in range(hc):
                    p_mix = p_mix.scatter_add(2, idx_copy, pi[..., 1 + h_i : 2 + h_i] * attn_c[:, h_i])
            else:
                p_mix = pi[..., 0:1] * p_gen
            if cfg.use_suffix_branch and attn_suf is not None and T >= 2:
                cont = torch.zeros((B, T), dtype=torch.int64, device=input_ids.device)
                cont[:, :-1] = input_ids[:, 1:]
                p_mix = p_mix.scatter_add(2, cont.unsqueeze(1).expand(B, T, T), pi[..., 2:3] * attn_suf)
            log_p = torch.log(p_mix.clamp_min(1e-30))

        loss = None
        if labels is not None:
            loss = F.cross_entropy(log_p[:, :-1, :].reshape(-1, cfg.vocab_size), labels[:, 1:].reshape(-1), ignore_index=-100)
        return CausalLMOutputWithPast(loss=loss, logits=log_p)
'''
