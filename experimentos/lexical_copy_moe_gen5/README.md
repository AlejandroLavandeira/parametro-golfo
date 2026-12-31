# Entrenador de referencia Minigolfo (`lexical-copy-moe-gen5`)

Implementación mínima y autocontenida en PyTorch estándar que reproduce la arquitectura `LexicalCopyMoE` Gen-5 (`gen5_m1_15ep_full_s101`), la memoria léxica causal `v6` con proyección PLE por capa, el puntero de copia multicapa de 4 cabezas, la rama de sufijos `v5_dirichlet` y la matemática de `NorMuon + DenseAdEMAMix + AdamW`.

> Script de referencia en PyTorch estándar equivalente en matemáticas; las trayectorias BF16 bit a bit pueden variar según hardware y kernels, y los tiempos/VRAM registrados en `envio.json` corresponden a la ejecución completa en `1× H100`.

## Arquitectura y contabilidad exacta (estricto 500k filas)

Consume únicamente las primeras `500.000` filas en orden estricto de [`rubenfb23/parametro-golfo-train`](https://huggingface.co/datasets/rubenfb23/parametro-golfo-train) (`revision = afaac338583a34e7437504a26f2bfb12f7424285`), sin barajar, dando **`1,50` épocas** secuenciales (`750.000` filas servidas, **`250.000` filas repetidas**, `750.000.000` tokens), contexto `1000`, lote global `50` (`50.000` tok/paso), `15.000` pasos y semilla `101`.

| Concepto | Valor |
|---|---:|
| Arquitectura (`auto_map` local) | `LexicalCopyMoEForCausalLM` (`18L`, `d=512`, `GQA 8/2`, `hd=64`) |
| Expertos MoE | 48 enrutados top-3 (`h=288`) + 1 compartido con puerta (`h=448`), `Spline-KAN7` C1 |
| Léxico y salida | `v6` (9 tablas coprimas 96d + RMSNorm + gates + `PLE` r=48) + copy 4h multicapa + `v5_dirichlet` |
| Parámetros totales / activos | `525.082.912` / `59.742.304` |
| `6ND` (activos) | `2,6884e17` |
| `F_tri` (activos + atención + router + spline + copy) | `2,7305e17` |
| `NS` (`NorMuon`, `NS=5` tronco / `NS=3` en los 48 expertos) | `2,1883e16` |
| **`F_tri + NS` (conservador)** | **`2,9494e17` (`<= 3,0e17`)** |

## Notas de fidelidad

- `canon_id_map`, `morph_suf3_map`, `morph_pref3_map` y `morph_suf4_map` se calculan de forma determinista sobre el `tokenizer.json` oficial.
- `CausalLangRouterWeighter` usa una tabla LUT cerrada estrictamente causal a partir de `tokenizer.json` solo para balanceo de carga MoE durante el entrenamiento; nunca se usa en inferencia ni evaluación.
- Los archivos exportados (`configuration_lexical_copy_moe.py` y `modeling_lexical_copy_moe.py`) usan únicamente PyTorch estándar y `transformers`, sin dependencias externas.
- Créditos de la comunidad: esquema de tablas léxicas `lex_v6` de `@Iznardo`, regularización léxica/residual (`dropout 0,10 / resid 0,03 / wd 0,03`) inspirada en `llull-v2` (`@Greg3001`), y exclusión de tablas hash dispersas en AdEMAMix (AdamW dedicado) confirmada junto a `@DAG00DAG33` y la comunidad.

## Uso

Desde la raíz del repositorio:

```bash
python experimentos/lexical_copy_moe_gen5/train.py --salida resultados/lexical-copy-moe-gen5
```
