# Entrenador de referencia Minigolfo (`lexical-copy-moe-32e`)

Implementación mínima y autocontenida en PyTorch estándar que reproduce la arquitectura `LexicalCopyMoE` Gen-3, la memoria léxica causal `v3m`, el puntero de copia de 2 cabezas y la matemática de `NorMuon + AdamW`.

> Script de referencia en PyTorch estándar equivalente en matemáticas; las trayectorias BF16 bit a bit pueden variar según hardware y kernels, y los tiempos/VRAM registrados en `envio.json` corresponden a la ejecución completa en `1× H100`.

## Arquitectura y contabilidad exacta

Consume las primeras `1.431.424` filas en orden estricto de [`rubenfb23/parametro-golfo-train`](https://huggingface.co/datasets/rubenfb23/parametro-golfo-train) (`revision = afaac338583a34e7437504a26f2bfb12f7424285`), sin barajar ni reponderar fuentes o idiomas, con contexto `1000`, lote global de `64` filas (`64.000` tok/paso), `22.366` pasos (`1.431.424.000` tokens) y semilla `101`.

| Concepto | Valor |
|---|---:|
| Arquitectura (`auto_map` local) | `LexicalCopyMoEForCausalLM` (12L, `d=384`, `GQA 6/3`, `hd=64`) |
| Expertos MoE | 32 enrutados top-2 (`h=448`) + 1 compartido (`h=512`), `Spline-KAN5` C1 |
| Memoria léxica y salida | `v3m` (4 tablas coprimas 64d + reinyeccion `L/2`) + copy 2 cabezas (32 buckets, freq, null key) |
| Parámetros totales / activos | `190.768.847` / `33.355.087` |
| `6ND` (activos) | `2,8647e17` |
| `F_tri` (activos + atención + router + spline + copy) | `2,7287e17` |
| `NS` (`NorMuon`, `NS=5` tronco / `NS=3` en los 32 expertos) | `2,2125e16` |
| **`F_tri + NS` (conservador)** | **`2,9499e17` (`<= 3,0e17`)** |

## Notas de fidelidad

- Este código conserva exactamente el comportamiento empleado en la ejecución `lexical-copy-moe-32e`: `canon_id_map` / `morph_suf3_map` deterministas sobre `tokenizer.json` y los grupos de parámetros `NorMuonAdamW` descritos en `normuon.py`.
- El directorio `auto_map` exportado (`configuration_lexical_copy_moe.py` y `modeling_lexical_copy_moe.py`) usa únicamente PyTorch estándar y `transformers`, sin referencias externas entre repositorios.

## Uso

Desde la raíz del repositorio:

```bash
python experimentos/lexical_copy_moe/train.py --salida resultados/lexical-copy-moe-32e
```

Para una comprobación corta sintética en CPU:

```bash
python experimentos/lexical_copy_moe/train.py --pasos 2 --micro-batch 1 --lote 2 --dispositivo cpu --sintetico --salida /tmp/test_gen3
```
