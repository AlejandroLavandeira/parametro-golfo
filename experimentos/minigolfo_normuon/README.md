# Entrenador de referencia Minigolfo (NorMuon + AdamW)

Implementación mínima y autocontenida en PyTorch estándar que reproduce la arquitectura nativa de `transformers` (sin `auto_map` ni `trust_remote_code`) y la matemática de `NorMuon + AdamW` de los cuatro modelos de Minigolfo.

> Script de referencia en PyTorch estándar equivalente en matemáticas; las trayectorias BF16 bit a bit pueden variar según hardware y kernels, y los tiempos/VRAM registrados en cada `envio.json` corresponden a las ejecuciones completas en H100.

## Modelos y contabilidad exacta

Todos consumen el prefijo en orden estricto de [`rubenfb23/parametro-golfo-train`](https://huggingface.co/datasets/rubenfb23/parametro-golfo-train) (`revision = afaac338583a34e7437504a26f2bfb12f7424285`), sin barajar, con contexto `1000`, lote global de `64` filas (`64.000` tok/paso), semilla `101`, `bf16` + pérdida en `fp32` (y enrutado MoE en `fp32`), `muon_lr=0.02`, `muon_wd=0.01`, `embed_lr=0.0015`, `embed_wd=0.1`, `norm_lr=0.0006`, `warmup=2 %`, `cosine` hasta `10 %` y `decoupled_clip=1.0`.

| Preset | Arquitectura HF nativa | Totales | Activos | Tokens | `6ND` | `F_tri` | `NS5` | `F_tri + NS5` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `olmo3-52m` | `Olmo3ForCausalLM` (12L, d=512, ff=1920) | 51.662.848 | 51.662.848 | 844,8 M | 2,619e17 | 2,929e17 | 6,544e15 | 2,995e17 |
| `lfm2-52m` | `Lfm2ForCausalLM` (12L conv/attn, d=512, ff=1792) | 52.454.400 | 52.454.400 | 896,0 M | 2,820e17 | 2,929e17 | 7,162e15 | 3,001e17 |
| `glm4-moe-16e` | `Glm4MoeForCausalLM` (12L, 16e top-2 + 1s) | 176.797.696 | 44.677.120 | 960,0 M | 2,573e17 | 2,928e17 | 3,437e16 | 3,271e17 |
| `glm4-moe-32e` | `Glm4MoeForCausalLM` (12L, 32e top-2 + 1s) | 327.890.944 | 44.775.424 | 958,7 M | 2,576e17 | 2,929e17 | 6,521e16 | 3,581e17 |

Nota sobre cómputo y datos:
- Las 4 ejecuciones cumplen `F_tri <= 3.0e17` (el criterio de paso hacia adelante + atrás); la columna `NS5` muestra aparte el coste matricial de Newton-Schulz quíntico en `NorMuon` y `F_tri + NS5` la suma conservadora.
- Las 4 ejecuciones superan las 500.000 filas del primer shard y consumen en orden estricto filas del prefijo común (hasta `960.000` filas, `Issue #17` abierta).

## Uso

Desde la raíz del repositorio:

```bash
python experimentos/minigolfo_normuon/train.py --preset olmo3-52m --salida resultados/olmo3-52m
python experimentos/minigolfo_normuon/train.py --preset lfm2-52m --salida resultados/lfm2-52m
python experimentos/minigolfo_normuon/train.py --preset glm4-moe-16e --salida resultados/glm4-moe-16e
python experimentos/minigolfo_normuon/train.py --preset glm4-moe-32e --salida resultados/glm4-moe-32e
```

Para pruebas cortas añade `--pasos 5 --micro-batch 2`.
