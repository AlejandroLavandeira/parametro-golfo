"""Optimizador NorMuon + AdamW en PyTorch estandar para LexicalCopyMoE.

Particion exacta de parametros de la configuracion Gen-3 (`lexical-copy-moe-32e`):
- `embed_tokens` y `lm_head` -> AdamW (`embed_lr=0.008`, `embed_wd=0.0`).
- Auxiliares (`lex_tables`, `lexical_proj`, `lex_mid_*`, `copy_*`, `gate_proj`,
  `spline_coeff`, `canon_*`, `unet_gates`) -> AdamW (`embed_lr=0.008`, `wd=0.0`).
- `gate_weight` (enrutado MoE) -> AdamW (`router_lr=0.001`, `wd=0.0`).
- Normas y biases 1D -> AdamW (`norm_lr=0.001`, `wd=0.0`).
- Matrices 2D ocultas (`wqkv` dividida en Q/K/V, `o_proj`, `attn_gate`,
  `shared.w_up`, `shared.w_down`) -> NorMuon (`NS=5`, `muon_lr=0.016`, `CWD=0.02`).
- Expertos 3D MoE (`w_up`, `w_down`) -> NorMuon por experto (`NS=3`, `muon_lr=0.016`, `CWD=0.02`).
"""

from __future__ import annotations

import torch
from torch import nn


def ns_matrix_flops(rows: int, cols: int, steps: int = 5) -> int:
    """FLOPs matriciales de Newton-Schulz quintico para una matriz (rows, cols)."""
    m = min(rows, cols)
    n = max(rows, cols)
    return int(steps * (4 * m * m * n + 2 * m * m * m))


def zeropower_via_newtonschulz5(grad: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Ortogonalizacion aproximada por Newton-Schulz quintico en BF16."""
    if grad.ndim != 2:
        raise ValueError(f"Se esperaba una matriz 2D, se recibio {tuple(grad.shape)}")
    a, b, c = (3.4445, -4.7750, 2.0315)
    x = grad.bfloat16()
    transposed = grad.size(0) > grad.size(1)
    if transposed:
        x = x.T
    x = x / (x.norm() + 1e-7)
    for _ in range(steps):
        gram = x @ x.T
        poly = b * gram + c * (gram @ gram)
        x = a * x + poly @ x
    if transposed:
        x = x.T
    return x


class NorMuonAdamW(torch.optim.Optimizer):
    """NorMuon (con Cautious Weight Decay) + AdamW estandar en PyTorch."""

    def __init__(
        self,
        model: nn.Module,
        muon_lr: float = 0.016,
        muon_wd: float = 0.02,
        embed_lr: float = 0.008,
        embed_wd: float = 0.0,
        norm_lr: float = 0.001,
        router_lr: float = 0.001,
        momentum: float = 0.95,
        nesterov: bool = True,
        beta2: float = 0.95,
        ns_steps: int = 5,
        expert_ns_steps: int = 3,
        betas: tuple[float, float] = (0.9, 0.95),
        use_cwd: bool = True,
        split_qkv: bool = True,
        decoupled_clip: bool = True,
    ) -> None:
        self.base_muon_lr = float(muon_lr)
        self.muon_wd = float(muon_wd)
        self.embed_lr = float(embed_lr)
        self.embed_wd = float(embed_wd)
        self.norm_lr = float(norm_lr)
        self.router_lr = float(router_lr)
        self.momentum = float(momentum)
        self.nesterov = bool(nesterov)
        self.beta2 = float(beta2)
        self.ns_steps = int(ns_steps)
        self.expert_ns_steps = int(expert_ns_steps)
        self.use_cwd = bool(use_cwd)
        self.split_qkv = bool(split_qkv)
        self.decoupled_clip = bool(decoupled_clip)
        self.lr_scale = 1.0

        cfg = getattr(model, "cfg", None)
        if cfg is not None and hasattr(cfg, "num_attention_heads"):
            hd = getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads)
            n_kv = getattr(cfg, "num_key_value_heads", cfg.num_attention_heads)
            self.qkv_splits: tuple[int, int, int] | None = (
                cfg.num_attention_heads * hd,
                n_kv * hd,
                n_kv * hd,
            )
        else:
            self.qkv_splits = None

        self.muon_2d: list[tuple[str, nn.Parameter]] = []
        self.muon_3d: list[tuple[str, nn.Parameter]] = []
        self.embed_params: list[nn.Parameter] = []
        self.aux_params: list[nn.Parameter] = []
        self.router_params: list[nn.Parameter] = []
        self.nodecay_params: list[nn.Parameter] = []

        aux_tokens = (
            "bigram_table",
            "trigram_table",
            "lex_tables",
            "lexical_proj",
            "lex_mid_gate",
            "lex_mid_proj",
            "copy_q",
            "copy_k",
            "copy_temp",
            "copy_dist_bias",
            "copy_freq_scale",
            "copy_null_logit",
            "gate_proj",
            "suffix_",
            "spline_coeff",
            "canon_",
            "unet_gates",
        )

        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if "embed_tokens" in name or "lm_head" in name:
                self.embed_params.append(p)
            elif any(tok in name for tok in aux_tokens):
                self.aux_params.append(p)
            elif "gate_weight" in name:
                self.router_params.append(p)
            elif p.ndim < 2:
                self.nodecay_params.append(p)
            elif p.ndim == 3 and ("w_up" in name or "w_down" in name):
                self.muon_3d.append((name, p))
            elif p.ndim == 2:
                self.muon_2d.append((name, p))
            else:
                self.nodecay_params.append(p)

        self.muon_all_params = [p for _, p in self.muon_2d] + [p for _, p in self.muon_3d]
        self.adam_all_params = (
            self.embed_params + self.aux_params + self.router_params + self.nodecay_params
        )

        adamw_groups: list[dict] = [
            {
                "params": self.embed_params,
                "lr": self.embed_lr,
                "initial_lr": self.embed_lr,
                "weight_decay": self.embed_wd,
            },
            {
                "params": self.nodecay_params,
                "lr": self.norm_lr,
                "initial_lr": self.norm_lr,
                "weight_decay": 0.0,
            },
        ]
        if self.aux_params:
            adamw_groups.append(
                {
                    "params": self.aux_params,
                    "lr": self.embed_lr,
                    "initial_lr": self.embed_lr,
                    "weight_decay": 0.0,
                }
            )
        if self.router_params:
            adamw_groups.append(
                {
                    "params": self.router_params,
                    "lr": self.router_lr,
                    "initial_lr": self.router_lr,
                    "weight_decay": 0.0,
                }
            )
        self.adamw = torch.optim.AdamW(adamw_groups, betas=betas, eps=1e-8)

        super().__init__(
            self.muon_all_params,
            {"lr": self.base_muon_lr, "initial_lr": self.base_muon_lr, "weight_decay": self.muon_wd},
        )
        self.param_groups.extend(self.adamw.param_groups)
        self.buf_by_name: dict[str, torch.Tensor] = {}
        self.v_by_key: dict[tuple[str, int], torch.Tensor] = {}

    def set_lr_scale(self, scale: float) -> None:
        self.lr_scale = float(scale)
        self.param_groups[0]["lr"] = self.param_groups[0]["initial_lr"] * self.lr_scale
        for g in self.adamw.param_groups:
            g["lr"] = g["initial_lr"] * self.lr_scale

    def clip_grads(self, max_norm: float) -> None:
        if max_norm <= 0.0:
            return
        if self.decoupled_clip:
            if self.muon_all_params:
                torch.nn.utils.clip_grad_norm_(self.muon_all_params, max_norm)
            if self.adam_all_params:
                torch.nn.utils.clip_grad_norm_(self.adam_all_params, max_norm)
        else:
            all_p = self.muon_all_params + self.adam_all_params
            if all_p:
                torch.nn.utils.clip_grad_norm_(all_p, max_norm)

    def _row_normalize(self, u: torch.Tensor, key: tuple[str, int], row_dim: int) -> torch.Tensor:
        u_f = u.float()
        mean_sq = u_f.pow(2).mean(dim=row_dim, keepdim=True)
        v = self.v_by_key.get(key)
        if v is None:
            v = torch.zeros_like(mean_sq)
            self.v_by_key[key] = v
        v.mul_(self.beta2).add_(mean_sq, alpha=1.0 - self.beta2)
        orig_norm = u_f.norm(dim=(-2, -1), keepdim=True)
        u_hat = u_f / (v.sqrt() + 1e-8)
        new_norm = u_hat.norm(dim=(-2, -1), keepdim=True).clamp_min(1e-12)
        return u_hat * (orig_norm / new_norm)

    def _apply_update(self, p: torch.Tensor, u: torch.Tensor, lr: float, scale: float) -> None:
        u_dt = u.to(p.dtype)
        if self.muon_wd > 0.0:
            if self.use_cwd:
                mask = (u_dt * p) > 0
                p.add_(p * mask, alpha=-lr * self.muon_wd)
            else:
                p.mul_(1.0 - lr * self.muon_wd)
        p.add_(u_dt, alpha=-lr * scale)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        lr = float(self.param_groups[0]["lr"])

        for name, p in self.muon_2d:
            if p.grad is None:
                continue
            buf = self.buf_by_name.get(name)
            if buf is None:
                buf = torch.zeros_like(p.grad)
                self.buf_by_name[name] = buf
            buf.mul_(self.momentum).add_(p.grad)
            g_eff = p.grad + self.momentum * buf if self.nesterov else buf

            is_split = (
                self.split_qkv
                and self.qkv_splits is not None
                and name.endswith("wqkv.weight")
                and p.size(0) == sum(self.qkv_splits)
            )
            if is_split and self.qkv_splits is not None:
                offset = 0
                for ci, sz in enumerate(self.qkv_splits):
                    g_chunk = g_eff[offset : offset + sz]
                    u = zeropower_via_newtonschulz5(g_chunk, steps=self.ns_steps)
                    u = self._row_normalize(u, (name, ci), row_dim=1)
                    sc = max(1.0, sz / p.size(1)) ** 0.5
                    self._apply_update(p[offset : offset + sz], u, lr, sc)
                    offset += sz
            else:
                u = zeropower_via_newtonschulz5(g_eff, steps=self.ns_steps)
                u = self._row_normalize(u, (name, 0), row_dim=1)
                sc = max(1.0, p.size(0) / p.size(1)) ** 0.5
                self._apply_update(p, u, lr, sc)

        for name, p in self.muon_3d:
            if p.grad is None:
                continue
            buf = self.buf_by_name.get(name)
            if buf is None:
                buf = torch.zeros_like(p.grad)
                self.buf_by_name[name] = buf
            buf.mul_(self.momentum).add_(p.grad)
            g_eff = p.grad + self.momentum * buf if self.nesterov else buf

            e_cnt, d_in, d_out = p.shape
            sc = max(1.0, d_out / d_in) ** 0.5
            u_list = [
                zeropower_via_newtonschulz5(g_eff[ei], steps=self.expert_ns_steps)
                for ei in range(e_cnt)
            ]
            u_stack = torch.stack(u_list, dim=0)
            u_stack = self._row_normalize(u_stack, (name, 0), row_dim=1)
            self._apply_update(p, u_stack, lr, sc)

        self.adamw.step()
        return loss

    def ns_flops_per_step(self) -> int:
        total = 0
        for name, p in self.muon_2d:
            is_split = (
                self.split_qkv
                and self.qkv_splits is not None
                and name.endswith("wqkv.weight")
                and p.size(0) == sum(self.qkv_splits)
            )
            if is_split and self.qkv_splits is not None:
                for sz in self.qkv_splits:
                    total += ns_matrix_flops(sz, p.size(1), self.ns_steps)
            else:
                total += ns_matrix_flops(p.size(0), p.size(1), self.ns_steps)
        for _, p in self.muon_3d:
            total += p.size(0) * ns_matrix_flops(p.size(1), p.size(2), self.expert_ns_steps)
        return int(total)

    def zero_grad(self, set_to_none: bool = True) -> None:
        for p in self.muon_all_params:
            if p.grad is not None:
                if set_to_none:
                    p.grad = None
                else:
                    p.grad.zero_()
        self.adamw.zero_grad(set_to_none=set_to_none)
