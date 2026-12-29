# IberoBench en el checkpoint final

Resumen de las siete tareas propuestas en la [#23](https://github.com/cervanteslabs/parametro-golfo/issues/23). No entra en la métrica principal, que sigue siendo el [BPB ponderado](../../README.md#reglas). Es opcional en el minigolfo y complementario en el golfo.

| Tarea | Lengua | Preguntas | Opciones | Azar | Versión |
|---|---|---:|---:|---:|---:|
| `belebele_spa_Latn` | Castellano | 900 | 4 | 25 % | 0.0 |
| `belebele_cat_Latn` | Catalán | 900 | 4 | 25 % | 0.0 |
| `belebele_glg_Latn` | Gallego | 900 | 4 | 25 % | 1.0 |
| `belebele_eus_Latn` | Euskera | 900 | 4 | 25 % | 0.0 |
| `copa_es` | Castellano | 500 | 2 | 50 % | 1.0 |
| `copa_ca` | Catalán | 500 | 2 | 50 % | 1.0 |
| `xcopa_eu` | Euskera | 500 | 2 | 50 % | 1.0 |

Las versiones son las de lm-eval 0.4.13. La tarea gallega de Belebele evalúa los 900 ejemplos de `train` de [proxectonos/belebele_gl](https://huggingface.co/datasets/proxectonos/belebele_gl), y las otras tres usan `test` de [facebook/belebele](https://huggingface.co/datasets/facebook/belebele). lm-eval 0.4.13 no tiene COPA en gallego.

## Evaluar

Se evalúa solo `ck_100`, sin ejemplos y sin plantilla de chat. `--log_samples` es obligatorio, porque el resumen necesita la respuesta a cada pregunta.

```bash
lm_eval --model hf --model_args pretrained=RUTA_A_CK_100,prefix_token_id=1 \
  --tasks belebele_spa_Latn,belebele_cat_Latn,belebele_glg_Latn,belebele_eus_Latn,copa_es,copa_ca,xcopa_eu \
  --num_fewshot 0 --seed 0,1234,1234,1234 --batch_size auto \
  --log_samples --output_path resultados/NOMBRE_iberobench
python evals/iberobench/tools/resumen_iberobench.py resultados/NOMBRE_iberobench
```

Usa una carpeta nueva por evaluación. Si contiene varios resultados, pasa la ruta del `results_*.json` concreto. Las respuestas incluyen el texto de las preguntas, así que se quedan en `resultados/`, que Git ignora.

## Qué publica

Imprime una tabla en Markdown encabezada por el modelo, las versiones de lm-eval y transformers y las semillas. Por cada tarea muestra:

- El acierto (`acc` de lm-eval) y el número de preguntas.
- El intervalo de confianza del 95 % de Wilson.
- Si supera el azar, es decir, si el extremo inferior del intervalo queda por encima. Las tareas que no lo superan solo sirven como diagnóstico. Con las siete tareas, un modelo que responde al azar supera el azar en al menos una en torno al 18 % de las ejecuciones, así que un «sí» aislado no basta.
- La opción más elegida y su frecuencia. A es la primera opción, que en COPA es `choice1`. Una frecuencia muy alta indica que el modelo elige por posición y no por contenido.
- La huella, que son los 12 primeros caracteres del sha256 de los hashes de documento, prompt y respuesta correcta que guarda lm-eval, ordenados por `doc_id`. No depende del modelo ni del número de GPUs, así que debe coincidir entre equipos. Si no coincide, no se evaluaron los mismos datos o las mismas plantillas.

## Qué comprueba

Termina con error y sin tabla si la ejecución se sale del protocolo:

- lm-eval distinto de 0.4.13, otra versión de alguna tarea, ejemplos few-shot, plantilla de chat o instrucción de sistema.
- Falta `prefix_token_id=1`. Usa la misma comprobación que [bpb_ponderado.py](../bpb_heldout/tools/bpb_ponderado.py).
- Ejecuciones con `--limit`, subconjuntos de `--samples`, recuentos distintos de los de la tabla o tareas que no están en ella.
- Respuestas que no reproducen el acierto de su pregunta, el `acc` del JSON o los `task_hashes` que lm-eval calcula al guardar.

Admite un subconjunto de las tareas, como los tres COPA del [baseline](../../baseline/README.md#copa) evaluados con `--log_samples`, e indica cuáles faltan.
