# Leaderboard de minigolfo

Mejor marca histórica por persona. Cuenta el BPB ponderado del último checkpoint en el examen v1.2. Cuanto más bajo, mejor. La referencia queda fuera del ranking. [Cómo participar](README.md).

«Δ base» es la diferencia con el envío sobre el que parte cada uno, así que mide lo que aportan sus cambios. «Sin verificar» indica que el BPB se calculó con los datos publicados. «Verificado» indica que el equipo ha reproducido y confirmado el resultado. El baseline tiene una sola semilla y todavía no sabemos qué diferencia de BPB se debe al azar.

## Clasificación histórica

| # | Participante | Envío | BPB | Mejora frente al baseline | Estado |
|---:|---|---|---:|---:|---|
| 1 | [EduardGilM](https://github.com/EduardGilM) | [cauce-lexico](https://github.com/cervanteslabs/parametro-golfo/pull/48) | **1,0387** | +11,13 % | Sin verificar |
| 2 | [AlejandroDopico2](https://github.com/AlejandroDopico2) | [loop-69m-k2-muon](https://github.com/cervanteslabs/parametro-golfo/pull/57) | **1,1142** | +4,67 % | Sin verificar |

## Todos los envíos

| # | Envío | Estado | BPB | ES | CA | GL | EU | Δ base | Qué aporta | Parámetros | FLOPs | Pesos |
|---:|---|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---|
| 1 | [cauce-lexico](https://github.com/cervanteslabs/parametro-golfo/pull/48) | Sin verificar | **1,0387** | 0,9351 | 1,0358 | 1,0909 | 1,1964 | — | [Evaluación final](https://github.com/EduardGilM/parametro-golfo/releases/download/cauce-lexico-s101/results_ck_100.json) | — | — | — |
| 2 | [cauce-libre](https://github.com/cervanteslabs/parametro-golfo/pull/44) | Sin verificar | **1,0461** | 0,9425 | 1,0414 | 1,0998 | 1,2043 | — | [Evaluación final](https://github.com/EduardGilM/parametro-golfo/releases/download/cauce-libre-s101/results_ck_100.json) | — | — | — |
| 3 | [cauce-pares](https://github.com/cervanteslabs/parametro-golfo/pull/47) | Sin verificar | **1,0626** | 0,9562 | 1,0606 | 1,1174 | 1,2229 | — | [Evaluación final](https://github.com/EduardGilM/parametro-golfo/releases/download/cauce-pares-s101/results_ck_100.json) | — | — | — |
| 4 | [hnet](https://github.com/cervanteslabs/parametro-golfo/pull/36) | Sin verificar | **1,0698** | 0,9625 | 1,0689 | 1,1251 | 1,2299 | — | [Evaluación final](https://github.com/EduardGilM/parametro-golfo/releases/download/hnet-minigolfo-s101/results_ck_100.json) | — | — | — |
| 5 | [cauce](https://github.com/cervanteslabs/parametro-golfo/pull/37) | Sin verificar | **1,0765** | 0,9688 | 1,0750 | 1,1316 | 1,2383 | — | [Evaluación final](https://github.com/EduardGilM/parametro-golfo/releases/download/cauce-minigolfo-s101/results_ck_100.json) | — | — | — |
| 6 | [doryneon](https://github.com/cervanteslabs/parametro-golfo/pull/59) | Sin verificar | **1,0902** | 0,9793 | 1,0881 | 1,1465 | 1,2578 | — | [Evaluación final](https://github.com/EduardGilM/parametro-golfo/releases/download/doryneon-minigolfo-s101/results_ck_100.json) | — | — | — |
| 7 | [dory2](https://github.com/cervanteslabs/parametro-golfo/pull/54) | Sin verificar | **1,1039** | 0,9926 | 1,1010 | 1,1605 | 1,2730 | — | [Evaluación final](https://github.com/EduardGilM/parametro-golfo/releases/download/dory2-minigolfo-s101/results_ck_100.json) | — | — | — |
| 8 | [loop-69m-k2-muon](https://github.com/cervanteslabs/parametro-golfo/pull/57) | Sin verificar | **1,1142** | 0,9991 | 1,1160 | 1,1705 | 1,2864 | -0,0545 | Transformer con loop de bloques centrales (2+4×2+2, 69,2M únicos / 97,5M ejecutados), RMSNorm, QK-Norm, SwiGLU y Muon nativo de PyTorch. | 69,2 M | 2,926e17 | [HF](https://huggingface.co/AlexDopico/minigolfo-loop-69m-k2-muon/tree/9aab621280322fd571c7138c57d06c2108be6758) |
| 9 | [dpcnet-5to1](https://github.com/cervanteslabs/parametro-golfo/pull/41) | Sin verificar (1/5 cortes) | **1,1367** | 1,0185 | 1,1344 | 1,1995 | 1,3127 | — | [Evaluación final](https://github.com/EduardGilM/parametro-golfo/releases/download/dpcnet-5to1-minigolfo-s101/results_ck_100.json) | — | — | — |

## Referencia

| # | Envío | Estado | BPB | ES | CA | GL | EU | Δ base | Qué aporta | Parámetros | FLOPs | Pesos |
|---:|---|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---|
| — | [baseline](referencia/baseline/envio.json) (referencia) | — | **1,1688** | 1,0491 | 1,1735 | 1,2297 | 1,3424 |  | Modelo de referencia, un GPT denso de 12 capas | 97,6 M | 2,929e17 | [HF](https://huggingface.co/rubenfb23/parametro-golfo-baseline/tree/c189f59ea71dba6ea6024bca417bad80d575182a) |
