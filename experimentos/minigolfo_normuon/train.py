#!/usr/bin/env python3
"""Entrenador de referencia en PyTorch estandar para Minigolfo con NorMuon + AdamW.

Usa exclusivamente modelos nativos de `transformers` (sin `auto_map` ni codigo remoto):
- `olmo3-52m`: Olmo3ForCausalLM (12L, d=512, ff=1920, GQA 8/2)
- `lfm2-52m`: Lfm2ForCausalLM (12L hibrido conv/atencion, d=512, ff=1792, GQA 8/2)
- `glm4-moe-16e`: Glm4MoeForCausalLM (12L MoE, 16 expertos top-2 + 1 compartido)
- `glm4-moe-32e`: Glm4MoeForCausalLM (12L MoE, 32 expertos top-2 + 1 compartido)

Ejemplo (prueba corta en local):
  python experimentos/minigolfo_normuon/train.py --preset olmo3-52m --pasos 5 --salida /tmp/test
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import random
import shutil
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from normuon import NorMuonAdamW
from torch import nn
from transformers import (
    Glm4MoeConfig,
    Glm4MoeForCausalLM,
    Lfm2Config,
    Lfm2ForCausalLM,
    Olmo3Config,
    Olmo3ForCausalLM,
)
from transformers.models.glm4_moe.modeling_glm4_moe import Glm4MoeTopkRouter

RAIZ_REPO = Path(__file__).resolve().parents[2]
TOKENIZADOR_OFICIAL = RAIZ_REPO / "tokenizer" / "spanislm-16k-baseline"
DATASET_OFICIAL = "rubenfb23/parametro-golfo-train"
REVISION_DATOS = "afaac338583a34e7437504a26f2bfb12f7424285"
VOCAB_SIZE = 16384
CTX_LEN = 1000
CORTES_OFICIALES = (
    (0.10, "ck_010"),
    (0.25, "ck_025"),
    (0.50, "ck_050"),
    (0.75, "ck_075"),
    (1.00, "ck_100"),
)


@dataclass(frozen=True)
class Preset:
    nombre: str
    familia: str
    hidden_size: int
    intermediate_size: int
    num_layers: int
    num_heads: int
    num_kv_heads: int
    head_dim: int
    residual_init_scale: bool
    max_steps: int
    batch_rows: int
    export_dtype: str
    conv_k: int = 3
    n_experts: int = 0
    top_k: int = 0
    n_shared: int = 0
    seed: int = 101
    muon_lr: float = 0.02
    muon_wd: float = 0.01
    embed_lr: float = 0.0015
    embed_wd: float = 0.1
    norm_lr: float = 0.0006
    router_lr: float = 0.0006
    warmup_ratio: float = 0.02
    min_lr_ratio: float = 0.1
    grad_clip: float = 1.0
    moe_gamma: float = 1e-3


PRESETS: dict[str, Preset] = {
    "olmo3-52m": Preset(
        nombre="olmo3-52m",
        familia="olmo3",
        hidden_size=512,
        intermediate_size=1920,
        num_layers=12,
        num_heads=8,
        num_kv_heads=2,
        head_dim=64,
        residual_init_scale=False,
        max_steps=13200,
        batch_rows=64,
        export_dtype="bfloat16",
    ),
    "lfm2-52m": Preset(
        nombre="lfm2-52m",
        familia="lfm2",
        hidden_size=512,
        intermediate_size=1792,
        num_layers=12,
        num_heads=8,
        num_kv_heads=2,
        head_dim=64,
        residual_init_scale=True,
        max_steps=14000,
        batch_rows=64,
        export_dtype="bfloat16",
        conv_k=3,
    ),
    "glm4-moe-16e": Preset(
        nombre="glm4-moe-16e",
        familia="glm4_moe",
        hidden_size=512,
        intermediate_size=512,
        num_layers=12,
        num_heads=8,
        num_kv_heads=2,
        head_dim=64,
        residual_init_scale=True,
        max_steps=15000,
        batch_rows=64,
        export_dtype="float32",
        n_experts=16,
        top_k=2,
        n_shared=1,
    ),
    "glm4-moe-32e": Preset(
        nombre="glm4-moe-32e",
        familia="glm4_moe",
        hidden_size=512,
        intermediate_size=512,
        num_layers=12,
        num_heads=8,
        num_kv_heads=2,
        head_dim=64,
        residual_init_scale=True,
        max_steps=14980,
        batch_rows=64,
        export_dtype="float32",
        n_experts=32,
        top_k=2,
        n_shared=1,
    ),
}


def build_hf_model(preset: Preset, num_layers_override: int | None = None) -> nn.Module:
    n_layers = preset.num_layers if num_layers_override is None else num_layers_override
    if preset.familia == "olmo3":
        cfg = Olmo3Config(
            vocab_size=VOCAB_SIZE,
            hidden_size=preset.hidden_size,
            intermediate_size=preset.intermediate_size,
            num_hidden_layers=n_layers,
            num_attention_heads=preset.num_heads,
            num_key_value_heads=preset.num_kv_heads,
            max_position_embeddings=CTX_LEN,
            rope_theta=10000.0,
            rms_norm_eps=1e-5,
            attention_bias=False,
            sliding_window=4096,
            layer_types=["full_attention"] * n_layers,
            tie_word_embeddings=True,
            bos_token_id=0,
            eos_token_id=1,
            pad_token_id=None,
        )
        model: nn.Module = Olmo3ForCausalLM(cfg)
    elif preset.familia == "lfm2":
        layer_types = ["full_attention" if i % 3 == 2 else "conv" for i in range(n_layers)]
        cfg = Lfm2Config(
            vocab_size=VOCAB_SIZE,
            hidden_size=preset.hidden_size,
            intermediate_size=preset.intermediate_size,
            num_hidden_layers=n_layers,
            num_attention_heads=preset.num_heads,
            num_key_value_heads=preset.num_kv_heads,
            max_position_embeddings=CTX_LEN,
            rope_theta=10000.0,
            norm_eps=1e-5,
            conv_L_cache=preset.conv_k,
            conv_bias=False,
            block_auto_adjust_ff_dim=False,
            layer_types=layer_types,
            tie_word_embeddings=True,
            bos_token_id=0,
            eos_token_id=1,
            pad_token_id=None,
        )
        model = Lfm2ForCausalLM(cfg)
    elif preset.familia == "glm4_moe":
        cfg = Glm4MoeConfig(
            vocab_size=VOCAB_SIZE,
            hidden_size=preset.hidden_size,
            num_hidden_layers=n_layers,
            num_attention_heads=preset.num_heads,
            num_key_value_heads=preset.num_kv_heads,
            head_dim=preset.head_dim,
            intermediate_size=preset.intermediate_size * (preset.top_k + preset.n_shared),
            moe_intermediate_size=preset.intermediate_size,
            n_routed_experts=preset.n_experts,
            n_shared_experts=preset.n_shared,
            num_experts_per_tok=preset.top_k,
            n_group=1,
            topk_group=1,
            first_k_dense_replace=0,
            use_qk_norm=True,
            norm_topk_prob=True,
            partial_rotary_factor=1.0,
            routed_scaling_factor=1.0,
            rms_norm_eps=1e-5,
            rope_theta=10000.0,
            max_position_embeddings=CTX_LEN,
            tie_word_embeddings=True,
            bos_token_id=0,
            eos_token_id=1,
            pad_token_id=None,
        )
        model = Glm4MoeForCausalLM(cfg)
    else:
        raise ValueError(f"Familia no soportada: {preset.familia}")

    init_model_weights(model, n_layers, preset.residual_init_scale)
    if preset.familia == "glm4_moe":
        _enable_fp32_moe_router(model)
    return model


def _enable_fp32_moe_router(model: nn.Module) -> None:
    """Desactiva autocast dentro de Glm4MoeTopkRouter para mantener el enrutado en FP32."""
    for module in model.modules():
        if isinstance(module, Glm4MoeTopkRouter):
            orig_forward = module.forward

            def _fp32_forward(hidden_states: torch.Tensor, _orig=orig_forward):
                with torch.amp.autocast(hidden_states.device.type, enabled=False):
                    return _orig(hidden_states)

            module.forward = _fp32_forward  # type: ignore[method-assign]


def init_model_weights(model: nn.Module, num_layers: int, residual_init_scale: bool) -> None:
    """Inicializacion N(0, 0.02) con escalado residual opcional por profundidad."""
    seen_ids: set[int] = set()
    for module in model.modules():
        if isinstance(module, (nn.Linear, nn.Embedding, nn.Conv1d)):
            if id(module.weight) not in seen_ids:
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                seen_ids.add(id(module.weight))
            if getattr(module, "bias", None) is not None and id(module.bias) not in seen_ids:
                nn.init.zeros_(module.bias)
                seen_ids.add(id(module.bias))
        elif isinstance(module, Glm4MoeTopkRouter):
            if id(module.weight) not in seen_ids:
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                seen_ids.add(id(module.weight))
            if hasattr(module, "e_score_correction_bias"):
                module.e_score_correction_bias.zero_()
    if residual_init_scale:
        res_std = 0.02 / math.sqrt(2 * num_layers)
        for name, param in model.named_parameters():
            if name.endswith(
                (
                    ".self_attn.o_proj.weight",
                    ".self_attn.out_proj.weight",
                    ".conv.out_proj.weight",
                    ".down_proj.weight",
                    ".feed_forward.w2.weight",
                )
            ):
                nn.init.normal_(param, mean=0.0, std=res_std)
    model.tie_weights()


def cosine_lr_scale(
    step_0idx: int, total_steps: int, warmup_steps: int, min_lr_ratio: float = 0.1
) -> float:
    if step_0idx < warmup_steps:
        return (step_0idx + 1) / max(1, warmup_steps)
    if step_0idx >= total_steps:
        return min_lr_ratio
    progress = min(1.0, (step_0idx - warmup_steps) / max(1, total_steps - warmup_steps - 1))
    return min_lr_ratio + 0.5 * (1.0 - min_lr_ratio) * (1.0 + math.cos(math.pi * progress))


def moe_gamma_schedule(step_1idx: int, total_steps: int, gamma_init: float = 1e-3) -> float:
    frac = step_1idx / max(1, total_steps)
    if frac <= 0.70:
        return gamma_init
    if frac >= 0.80:
        return 0.0
    return gamma_init * (0.80 - frac) / 0.10


class AuxLossFreeTracker:
    """Acumula selecciones de expertos via hook estandar y actualiza el bias tras cada paso."""

    def __init__(self, model: nn.Module) -> None:
        self.routers: list[Glm4MoeTopkRouter] = [
            m for m in model.modules() if isinstance(m, Glm4MoeTopkRouter)
        ]
        self.counts: list[torch.Tensor] = []
        self._handles: list[torch.utils.hooks.RemovableHandle] = []
        for idx, router in enumerate(self.routers):
            self.counts.append(
                torch.zeros(
                    router.config.n_routed_experts,
                    dtype=torch.float32,
                    device=router.weight.device,
                )
            )
            self._handles.append(router.register_forward_hook(self._make_hook(idx)))

    def _make_hook(self, idx: int):
        def _hook(module: Glm4MoeTopkRouter, _inputs, output) -> None:
            if not module.training:
                return
            topk_indices = output[0]
            flat = topk_indices.reshape(-1)
            hist = torch.zeros(
                module.config.n_routed_experts, device=flat.device, dtype=torch.int64
            )
            hist.scatter_add_(0, flat, torch.ones_like(flat, dtype=torch.int64))
            if self.counts[idx].device != hist.device:
                self.counts[idx] = self.counts[idx].to(hist.device)
            self.counts[idx].add_(hist.float())

        return _hook

    @torch.no_grad()
    def finalize_step(self, gamma: float) -> None:
        for router, cnt in zip(self.routers, self.counts, strict=True):
            total = cnt.sum()
            if gamma > 0.0 and total > 0:
                avg = total / float(cnt.numel())
                delta = torch.sign(avg - cnt) * gamma
                router.e_score_correction_bias.add_(
                    delta.to(router.e_score_correction_bias.dtype)
                )
            cnt.zero_()

    def close(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()


def compute_accounting(
    preset: Preset, model: nn.Module, opt: NorMuonAdamW, total_steps: int, ctx: int = CTX_LEN
) -> dict[str, int]:
    """Calcula parametros totales/activos, 6ND, F_tri y FLOPs matriciales de NS5."""
    total_params = sum(p.numel() for p in model.parameters())
    d = preset.hidden_size
    q_dim = preset.num_heads * preset.head_dim
    kv_dim = preset.num_kv_heads * preset.head_dim
    n_layers = preset.num_layers
    tokens = total_steps * preset.batch_rows * ctx

    if preset.familia == "olmo3":
        active_params = total_params
        n_1d = sum(p.numel() for p in model.parameters() if p.ndim < 2)
        p_mat_active = total_params - n_1d
        f_tri_per_tok = 6 * p_mat_active + 6 * n_layers * q_dim * (ctx + 1)
    elif preset.familia == "lfm2":
        active_params = total_params
        n_1d = sum(p.numel() for p in model.parameters() if p.ndim < 2)
        n_conv_w = sum(p.numel() for p in model.parameters() if p.ndim == 3)
        p_mat_active = total_params - n_1d - n_conv_w
        n_attn = sum(1 for i in range(n_layers) if i % 3 == 2)
        n_conv = n_layers - n_attn
        f_tri_per_tok = (
            6 * p_mat_active
            + 6 * n_conv * d * preset.conv_k
            + 6 * n_attn * q_dim * (ctx + 1)
        )
    elif preset.familia == "glm4_moe":
        p_mat_active = VOCAB_SIZE * d
        p_1d = d
        for _ in range(n_layers):
            p_mat_active += 2 * d * (q_dim + kv_dim)
            p_1d += 2 * d + 2 * preset.head_dim
            p_mat_active += preset.n_experts * d + 3 * d * preset.intermediate_size * (
                preset.top_k + preset.n_shared
            )
        active_params = p_mat_active + p_1d
        router_reserve = n_layers * (6 * preset.top_k * d + 512)
        f_tri_per_tok = 6 * p_mat_active + 6 * n_layers * q_dim * (ctx + 1) + router_reserve
    else:
        raise ValueError(f"Familia no soportada: {preset.familia}")

    flops_6nd = 6 * active_params * tokens
    flops_ftri = f_tri_per_tok * tokens
    flops_ns5 = opt.ns5_flops_per_step() * total_steps
    return {
        "parametros": int(total_params),
        "parametros_activos": int(active_params),
        "tokens": int(tokens),
        "flops_6nd": int(flops_6nd),
        "flops_ftri": int(flops_ftri),
        "flops_optimizer_ns5": int(flops_ns5),
        "flops_ftri_mas_ns5": int(flops_ftri + flops_ns5),
    }


def save_hf_checkpoint(
    model: nn.Module, out_dir: Path, export_dtype: torch.dtype, tokenizer_dir: Path
) -> None:
    """Guarda pesos en safetensors nativo de transformers y copia el tokenizador oficial."""
    out_dir.mkdir(parents=True, exist_ok=True)
    dt_str = "float32" if export_dtype == torch.float32 else "bfloat16"
    cfg_cls = type(model.config)
    cfg = cfg_cls.from_dict(model.config.to_dict())
    cfg.dtype = dt_str
    export_model = type(model)(cfg).to(export_dtype)
    for module in export_model.modules():
        if hasattr(module, "e_score_correction_bias"):
            module.e_score_correction_bias = module.e_score_correction_bias.to(torch.float32)
    src_sd = {k: v.detach().cpu().to(export_dtype) for k, v in model.state_dict().items()}
    # `e_score_correction_bias` se conserva siempre en FP32.
    for key, val in model.state_dict().items():
        if key.endswith("e_score_correction_bias"):
            src_sd[key] = val.detach().cpu().to(torch.float32)
    export_model.load_state_dict(src_sd, strict=True)
    export_model.tie_weights()
    export_model.save_pretrained(out_dir, safe_serialization=True)

    tok_src = tokenizer_dir / "tokenizer.json"
    if not tok_src.exists():
        raise FileNotFoundError(f"No se encuentra el tokenizador oficial en {tok_src}")
    shutil.copyfile(tok_src, out_dir / "tokenizer.json")
    tok_cfg = {
        "tokenizer_class": "PreTrainedTokenizerFast",
        "bos_token": "<bos>",
        "eos_token": "<eos>",
        "clean_up_tokenization_spaces": False,
    }
    (out_dir / "tokenizer_config.json").write_text(
        json.dumps(tok_cfg, indent=2) + "\n", encoding="utf-8"
    )


def _iter_rows_hf(revision: str):
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    for shard in range(4):
        path = hf_hub_download(
            DATASET_OFICIAL,
            f"data/train-{shard:05d}-of-00004.parquet",
            repo_type="dataset",
            revision=revision,
        )
        pf = pq.ParquetFile(path)
        for batch in pf.iter_batches(batch_size=1024, columns=["tokens"]):
            col = batch.column("tokens")
            flat = col.flatten().to_numpy(zero_copy_only=False)
            arr = flat.reshape(len(col), -1)
            if arr.shape[1] < CTX_LEN + 1:
                raise ValueError(f"Fila mas corta que {CTX_LEN + 1}: {arr.shape[1]}")
            for row in arr:
                yield np.asarray(row[: CTX_LEN + 1], dtype=np.int64)


def next_batch(row_iter, batch_size: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    rows = np.stack([next(row_iter) for _ in range(batch_size)], axis=0)
    t = torch.from_numpy(rows).to(device=device, dtype=torch.long)
    return t[:, :-1].contiguous(), t[:, 1:].contiguous()


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--preset", choices=sorted(PRESETS), required=True)
    ap.add_argument("--salida", type=Path, required=True)
    ap.add_argument("--micro-batch", type=int, default=4)
    ap.add_argument("--pasos", type=int, default=0, help="Si >0, ejecuta una prueba corta")
    ap.add_argument("--semilla", type=int, default=0, help="Si 0, usa la semilla del preset")
    ap.add_argument("--tokenizador", type=Path, default=TOKENIZADOR_OFICIAL)
    ap.add_argument("--sin-checkpoints", action="store_true")
    return ap.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    preset = PRESETS[args.preset]
    if args.micro_batch <= 0 or preset.batch_rows % args.micro_batch != 0:
        raise ValueError(
            f"--micro-batch ({args.micro_batch}) debe dividir a batch_rows ({preset.batch_rows})"
        )
    seed = preset.seed if args.semilla == 0 else args.semilla
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    model = build_hf_model(preset).to(device)
    model.train()

    opt = NorMuonAdamW(
        model,
        muon_lr=preset.muon_lr,
        muon_wd=preset.muon_wd,
        embed_lr=preset.embed_lr,
        embed_wd=preset.embed_wd,
        norm_lr=preset.norm_lr,
        router_lr=preset.router_lr,
        decoupled_clip=True,
    )
    tracker = AuxLossFreeTracker(model) if preset.familia == "glm4_moe" else None

    total_steps = args.pasos if args.pasos > 0 else preset.max_steps
    parcial = args.pasos > 0 and args.pasos != preset.max_steps
    warmup_steps = max(1, int(preset.max_steps * preset.warmup_ratio))
    grad_accum = preset.batch_rows // args.micro_batch
    acct = compute_accounting(preset, model, opt, total_steps)
    export_dtype = torch.float32 if preset.export_dtype == "float32" else torch.bfloat16

    milestone_map = {
        max(1, round(preset.max_steps * frac)): nombre
        for frac, nombre in CORTES_OFICIALES
    }
    if parcial:
        milestone_map = {total_steps: "ck_100"}

    row_iter = _iter_rows_hf(REVISION_DATOS)
    args.salida.mkdir(parents=True, exist_ok=True)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    last_loss = 0.0
    print(
        f"[{preset.nombre}] device={device} steps={total_steps} "
        f"batch={args.micro_batch}x{grad_accum}={preset.batch_rows} "
        f"params={acct['parametros']:,} active={acct['parametros_activos']:,} "
        f"F_tri={acct['flops_ftri']:.3e} NS5={acct['flops_optimizer_ns5']:.3e}",
        flush=True,
    )

    try:
        for step in range(1, total_steps + 1):
            lr_scale = cosine_lr_scale(
                step - 1, preset.max_steps, warmup_steps, preset.min_lr_ratio
            )
            opt.set_lr_scale(lr_scale)
            step_loss = 0.0

            for _ in range(grad_accum):
                x, y = next_batch(row_iter, args.micro_batch, device)
                amp_ctx = (
                    torch.amp.autocast("cuda", dtype=torch.bfloat16)
                    if device.type == "cuda"
                    else contextlib.nullcontext()
                )
                with amp_ctx:
                    logits = model(input_ids=x, use_cache=False).logits
                loss = F.cross_entropy(logits.float().view(-1, VOCAB_SIZE), y.view(-1))
                (loss / grad_accum).backward()
                step_loss += float(loss.detach().item()) / grad_accum

            if not math.isfinite(step_loss):
                raise FloatingPointError(f"Loss no finita en paso {step}: {step_loss}")
            last_loss = step_loss

            opt.clip_grads(preset.grad_clip)
            opt.step()
            opt.zero_grad(set_to_none=True)

            if tracker is not None:
                gamma = moe_gamma_schedule(step, preset.max_steps, preset.moe_gamma)
                tracker.finalize_step(gamma)

            if step == 1 or step % 50 == 0 or step == total_steps:
                elapsed = time.perf_counter() - t0
                tok_s = (step * preset.batch_rows * CTX_LEN) / max(elapsed, 1e-6)
                print(
                    f"  paso {step:>5}/{total_steps} | loss={step_loss:.4f} | "
                    f"lr_scale={lr_scale:.4f} | {tok_s:,.0f} tok/s",
                    flush=True,
                )

            if not args.sin_checkpoints and step in milestone_map:
                ck_name = milestone_map[step]
                save_hf_checkpoint(model, args.salida / ck_name, export_dtype, args.tokenizador)
                print(f"  guardado {args.salida / ck_name}", flush=True)
    finally:
        if tracker is not None:
            tracker.close()

    elapsed_s = time.perf_counter() - t0
    vram_gb = (
        torch.cuda.max_memory_allocated() / (1024**3) if device.type == "cuda" else 0.0
    )
    resumen = {
        "preset": preset.nombre,
        "parcial": parcial,
        "semilla": seed,
        "revision": REVISION_DATOS,
        "pasos": total_steps,
        "loss_final": round(last_loss, 6),
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "horas_gpu": round(elapsed_s / 3600.0, 6),
        "tokens_por_s": round(acct["tokens"] / max(elapsed_s, 1e-6), 1),
        "vram_max_gb": round(vram_gb, 3),
        **acct,
    }
    (args.salida / "resumen.json").write_text(
        json.dumps(resumen, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"Resumen escrito en {args.salida / 'resumen.json'}", flush=True)


if __name__ == "__main__":
    main()
