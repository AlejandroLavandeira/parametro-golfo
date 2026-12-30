# Baseline

GPT causal denso, entrenado con el [dataset común](../README.md#datos). El código está en [model.py](model.py) y [train.py](train.py).

## Arquitectura

12 capas, ancho 768, 12 cabezas de 64, MLP de 3.072 y contexto de 1.000 tokens. Cada capa aplica LayerNorm antes de la atención causal con RoPE (θ = 10.000) y antes del MLP con GELU. La matriz de embeddings es también la de salida.

| Parte | Parámetros |
|---|---:|
| Embeddings (16.384 × 768) | 12.582.912 |
| Atención | 28.348.416 |
| MLP | 56.669.184 |
| LayerNorm | 38.400 |
| **Total** | **97.638.912** |

## Entrenamiento

| | |
|---|---|
| Lote | 128 bloques de 1.000 tokens |
| Pasos | 3.906 en minigolfo y 15.625 en golfo |
| Optimizador | AdamW, β = (0,9, 0,95), weight decay 0,1 en las matrices |
| Learning rate | 6 × 10⁻⁴, warmup del 2 % y coseno hasta el 10 % |
| Recorte de gradiente | 1,0 |
| Precisión y semilla | BF16 y 101 |

El cómputo del minigolfo es 6 × 97.638.912 × 499.968.000 ≈ 2,93 × 10¹⁷ FLOPs.

## Ejecutar

Desde la raíz del repositorio y con el entorno de [Empezar](../README.md#empezar).

```bash
torchrun --nproc_per_node=4 baseline/train.py                # resultados/baseline/minigolfo/base-s101/
torchrun --nproc_per_node=4 baseline/train.py --etapa golfo  # resultados/baseline/golfo/base-s101/
```

Sirve con 1, 2, 4 u 8 GPUs. Si falta memoria, baja `--microbatch` (16 por defecto, unos 11 GB por GPU).

La ruta por defecto separa etapa, variante y semilla. `--variante` identifica el experimento, sin modificar la arquitectura. Por ejemplo, `--variante prueba --semilla 102 --pasos 40` guarda la prueba corta en `resultados/baseline/minigolfo/prueba-s102-p40/`. Con `--salida` eliges la carpeta exacta.

Para reanudar, usa el código y el comando originales. El entrenador comprueba la configuración (incluidos el número de GPUs y el microbatch) y las huellas del código de `model.py`, del calendario de aprendizaje (`lr_at`) y del optimizador (`build_optimizer`). Si cambia alguna, usa una carpeta nueva. Para continuar un `resume.pt` antiguo sin configuración o sin estas huellas, usa la versión del entrenador que lo creó.

En cada carpeta quedan estas salidas.

- `ck_010`, `ck_025`, `ck_050`, `ck_075` y `ck_100`, en formato Hugging Face (GPT-NeoX) y listos para evaluar.
- `resume.pt`, con la configuración, los pesos y el estado del optimizador del último checkpoint.
- `log.jsonl`, con la pérdida y los tokens por segundo.
- `resumen.json`, con parámetros, tokens, FLOPs, horas de GPU y VRAM máxima.

## Resultados del minigolfo

BPB en el [examen v1.2](../evals/bpb_heldout/README.md) con `prefix_token_id=1`, lm-eval 0.4.13 y transformers 4.57.6.

| Tokens | ES | CA | GL | EU | Ponderado |
|---:|:---:|:---:|:---:|:---:|:---:|
| 50 M | 1,6533 | 1,8592 | 1,9561 | 2,1495 | 1,8543 |
| 125 M | 1,2605 | 1,4199 | 1,4866 | 1,6364 | 1,4128 |
| 250 M | 1,1342 | 1,2703 | 1,3304 | 1,4559 | 1,2650 |
| 375 M | 1,0736 | 1,2014 | 1,2596 | 1,3797 | 1,1976 |
| **500 M** | **1,0491** | **1,1735** | **1,2297** | **1,3424** | **1,1688** |

Los [pesos de los cinco checkpoints](https://huggingface.co/rubenfb23/parametro-golfo-baseline) están en Hugging Face. La ejecución usó 4 RTX 3090 y tardó 38 minutos (2,52 horas de GPU), a 220.044 tokens por segundo y con 11,12 GiB de VRAM por GPU. El resto de datos está en [resumen_minigolfo.json](resumen_minigolfo.json).

### COPA

Es opcional y no entra en la métrica principal. El checkpoint final se ha evaluado en zero-shot con las semillas por defecto de lm-eval y la versión 1 de cada tarea.

| Tarea | Lengua | Acierto |
|---|---|:---:|
| `copa_es` | Castellano | 52,8 % |
| `copa_ca` | Catalán | 53,8 % |
| `xcopa_eu` | Euskera | 49,2 % |

COPA tiene dos opciones, así que responder al azar da un 50 % y este modelo apenas se distingue de eso. lm-eval 0.4.13 no tiene una tarea de COPA en gallego.

```bash
lm_eval --model hf --model_args pretrained=RUTA_DEL_MODELO,prefix_token_id=1 \
  --tasks copa_es,copa_ca,xcopa_eu --output_path resultados/NOMBRE_copa
```

## Probar otra arquitectura

Cambia `model.py` y la exportación `save_hf` de `train.py`. Mantén la [ventana de contexto](../README.md#reglas) en 1.000 tokens al entrenar y al evaluar. Los datos, su orden, el tokenizador y el presupuesto de FLOPs no cambian.
