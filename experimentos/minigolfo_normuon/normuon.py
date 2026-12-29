"""Optimizador NorMuon + AdamW en PyTorch estandar (sin kernels propios).

Particion exacta por nombre de parametro:
- `embed_tokens` -> AdamW con weight decay (`embed_lr`, `embed_wd`).
- `mlp.gate.weight` (router MoE) -> AdamW sin weight decay (`router_lr`).
- Tensores 1D y `conv.weight` -> AdamW sin weight decay (`norm_lr`).
- Pares `(gate_proj, up_proj)` y `(w1, w3)` -> se concatenan en `(2*h, d)` antes
  de ortogonalizar con Newton-Schulz quintico y se dividen al aplicar la actualizacion.
- Resto de matrices 2D ocultas (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `in_proj`,
  `out_proj`, `down_proj`, `w2`) -> NorMuon con normalizacion por fila/columna.
"""

from __future__ import annotations

import copy

import torch
from torch import nn


def ns5_matrix_flops(rows: int, cols: int, steps: int = 5) -> int:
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
        poly = torch.addmm(gram, gram, gram, beta=b, alpha=c)
        x = torch.addmm(x, poly, x, beta=a, alpha=1.0)
    if transposed:
        x = x.T
    return x


class NorMuonAdamW(torch.optim.Optimizer):
    """NorMuon para matrices ocultas 2D + AdamW estandar para embeddings, router y 1D."""

    def __init__(
        self,
        model: nn.Module,
        muon_lr: float = 0.02,
        muon_wd: float = 0.01,
        embed_lr: float = 0.0015,
        embed_wd: float = 0.1,
        norm_lr: float = 0.0006,
        router_lr: float = 0.0006,
        momentum: float = 0.95,
        nesterov: bool = True,
        beta2: float = 0.95,
        ns_steps: int = 5,
        betas: tuple[float, float] = (0.9, 0.95),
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
        self.decoupled_clip = bool(decoupled_clip)
        self.lr_scale = 1.0

        named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
        param_map = dict(named)

        # Detectar pares (gate_proj, up_proj) y (w1, w3) para ortogonalizar juntos.
        paired_used: set[str] = set()
        self.paired_entries: list[tuple[str, nn.Parameter, nn.Parameter, int]] = []
        for name, p in named:
            if name.endswith(".gate_proj.weight"):
                mate_name = name[: -len(".gate_proj.weight")] + ".up_proj.weight"
            elif name.endswith(".w1.weight"):
                mate_name = name[: -len(".w1.weight")] + ".w3.weight"
            else:
                continue
            if mate_name in param_map and p.ndim == 2 and param_map[mate_name].ndim == 2:
                self.paired_entries.append((name, p, param_map[mate_name], 1))
                paired_used.add(name)
                paired_used.add(mate_name)

        self.single_entries: list[tuple[str, nn.Parameter, int]] = []
        self.embed_params: list[nn.Parameter] = []
        self.router_params: list[nn.Parameter] = []
        self.nodecay_params: list[nn.Parameter] = []

        for name, p in named:
            if name in paired_used:
                continue
            if "embed_tokens" in name:
                self.embed_params.append(p)
            elif name.endswith(".mlp.gate.weight") or ("router" in name and p.ndim >= 2):
                self.router_params.append(p)
            elif p.ndim < 2 or "conv.weight" in name:
                self.nodecay_params.append(p)
            elif p.ndim == 2:
                self.single_entries.append((name, p, 1))
            else:
                self.nodecay_params.append(p)

        self.muon_params: list[nn.Parameter] = []
        for _, p_g, p_u, _ in self.paired_entries:
            self.muon_params.extend([p_g, p_u])
        for _, p, _ in self.single_entries:
            self.muon_params.append(p)

        self.adamw_params: list[nn.Parameter] = (
            self.embed_params + self.router_params + self.nodecay_params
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
            self.muon_params,
            {"lr": self.base_muon_lr, "initial_lr": self.base_muon_lr, "weight_decay": self.muon_wd},
        )
        self.param_groups.extend(self.adamw.param_groups)

        # Estados estables indexados por nombre (no por id()).
        self.momentum_buf: dict[str, torch.Tensor] = {}
        self.row_var: dict[str, torch.Tensor] = {}

    def set_lr_scale(self, scale: float) -> None:
        self.lr_scale = float(scale)
        self.param_groups[0]["lr"] = self.param_groups[0]["initial_lr"] * self.lr_scale
        for group in self.adamw.param_groups:
            group["lr"] = group["initial_lr"] * self.lr_scale

    def clip_grads(self, max_norm: float) -> None:
        if max_norm <= 0.0:
            return
        if self.decoupled_clip:
            if self.muon_params:
                torch.nn.utils.clip_grad_norm_(self.muon_params, max_norm)
            if self.adamw_params:
                torch.nn.utils.clip_grad_norm_(self.adamw_params, max_norm)
        else:
            all_params = self.muon_params + self.adamw_params
            if all_params:
                torch.nn.utils.clip_grad_norm_(all_params, max_norm)

    def _orth_and_normalize(self, name: str, grad: torch.Tensor, row_dim: int) -> torch.Tensor:
        buf = self.momentum_buf.get(name)
        if buf is None:
            buf = torch.zeros_like(grad)
            self.momentum_buf[name] = buf
        buf.mul_(self.momentum).add_(grad)
        g_eff = grad + self.momentum * buf if self.nesterov else buf

        u = zeropower_via_newtonschulz5(g_eff, steps=self.ns_steps).float()
        mean_sq = u.pow(2).mean(dim=row_dim, keepdim=True)
        v = self.row_var.get(name)
        if v is None:
            v = torch.zeros_like(mean_sq)
            self.row_var[name] = v
        v.mul_(self.beta2).add_(mean_sq, alpha=1.0 - self.beta2)

        orig_norm = u.norm(dim=(-2, -1), keepdim=True)
        u_hat = u / (v.sqrt() + 1e-8)
        new_norm = u_hat.norm(dim=(-2, -1), keepdim=True).clamp_min(1e-12)
        return u_hat * (orig_norm / new_norm)

    def _apply_update(self, p: torch.Tensor, u: torch.Tensor, lr: float, scale: float) -> None:
        if self.muon_wd > 0.0:
            p.mul_(1.0 - lr * self.muon_wd)
        p.add_(u.to(p.dtype), alpha=-lr * scale)

    def _run_step(self) -> None:
        lr = float(self.param_groups[0]["lr"])

        for name, p_g, p_u, row_dim in self.paired_entries:
            is_routed_expert = ".mlp.experts." in name
            if p_g.grad is None and p_u.grad is None and not is_routed_expert:
                continue
            g_g = p_g.grad if p_g.grad is not None else torch.zeros_like(p_g)
            g_u = p_u.grad if p_u.grad is not None else torch.zeros_like(p_u)
            g_cat = torch.cat([g_g, g_u], dim=0)
            u_cat = self._orth_and_normalize(name, g_cat, row_dim=row_dim)
            sc = max(1.0, g_cat.size(0) / g_cat.size(1)) ** 0.5
            u_g, u_u = u_cat.split((p_g.size(0), p_u.size(0)), dim=0)
            self._apply_update(p_g, u_g, lr, sc)
            self._apply_update(p_u, u_u, lr, sc)

        for name, p, row_dim in self.single_entries:
            is_routed_expert = ".mlp.experts." in name
            if p.grad is None:
                if not is_routed_expert:
                    continue
                grad = torch.zeros_like(p)
            else:
                grad = p.grad
            u = self._orth_and_normalize(name, grad, row_dim=row_dim)
            sc = max(1.0, p.size(0) / p.size(1)) ** 0.5
            self._apply_update(p, u, lr, sc)

        self.adamw.step()

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        if torch.cuda.is_available() and hasattr(
            torch.backends.cuda.matmul, "allow_bf16_reduced_precision_reduction"
        ):
            mm = torch.backends.cuda.matmul
            prev_bf16_red = (
                mm.allow_bf16_reduced_precision_reduction,
                mm.allow_bf16_reduced_precision_reduction_split_k,
            )
            mm.allow_bf16_reduced_precision_reduction = False
            try:
                self._run_step()
            finally:
                mm.allow_bf16_reduced_precision_reduction = prev_bf16_red
        else:
            self._run_step()
        return loss

    def zero_grad(self, set_to_none: bool = True) -> None:
        for p in self.muon_params:
            if p.grad is not None:
                if set_to_none:
                    p.grad = None
                else:
                    p.grad.zero_()
        self.adamw.zero_grad(set_to_none=set_to_none)

    def ns5_flops_per_step(self) -> int:
        total = 0
        for _, p_g, p_u, _ in self.paired_entries:
            total += ns5_matrix_flops(p_g.size(0) + p_u.size(0), p_g.size(1), self.ns_steps)
        for _, p, _ in self.single_entries:
            total += ns5_matrix_flops(p.size(0), p.size(1), self.ns_steps)
        return int(total)

    def state_dict(self) -> dict:
        return {
            "lr_scale": self.lr_scale,
            "muon_lr": self.param_groups[0]["lr"],
            "momentum_buf": {k: v.clone() for k, v in self.momentum_buf.items()},
            "row_var": {k: v.clone() for k, v in self.row_var.items()},
            "adamw": copy.deepcopy(self.adamw.state_dict()),
        }

    @torch.no_grad()
    def load_state_dict(self, state_dict: dict) -> None:
        self.adamw.load_state_dict(state_dict["adamw"])
        self.param_groups[1:] = self.adamw.param_groups
        self.lr_scale = float(state_dict.get("lr_scale", 1.0))
        self.param_groups[0]["lr"] = float(
            state_dict.get("muon_lr", self.base_muon_lr * self.lr_scale)
        )

        valid_shapes: dict[str, tuple[int, ...]] = {}
        valid_meta: dict[str, tuple[torch.device, torch.dtype]] = {}
        for name, p_g, p_u, _ in self.paired_entries:
            valid_shapes[name] = (p_g.size(0) + p_u.size(0), p_g.size(1))
            valid_meta[name] = (p_g.device, p_g.dtype)
        for name, p, _ in self.single_entries:
            valid_shapes[name] = tuple(p.shape)
            valid_meta[name] = (p.device, p.dtype)

        self.momentum_buf.clear()
        for name, tensor in state_dict["momentum_buf"].items():
            if name not in valid_shapes:
                raise ValueError(f"Buffer NorMuon desconocido: {name}")
            if tuple(tensor.shape) != valid_shapes[name]:
                raise ValueError(
                    f"Forma incompatible para {name}: {tuple(tensor.shape)} != {valid_shapes[name]}"
                )
            device, dtype = valid_meta[name]
            self.momentum_buf[name] = tensor.to(device=device, dtype=dtype, copy=True)

        self.row_var.clear()
        for name, tensor in state_dict["row_var"].items():
            if name not in valid_shapes:
                raise ValueError(f"Varianza NorMuon desconocida: {name}")
            device, _ = valid_meta[name]
            self.row_var[name] = tensor.to(device=device, dtype=torch.float32, copy=True)
