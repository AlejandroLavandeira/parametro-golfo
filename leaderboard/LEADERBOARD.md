# Leaderboard de minigolfo

Mejor marca histórica por persona. Cuenta el BPB ponderado del último checkpoint en el examen v1.2. Cuanto más bajo, mejor. La referencia queda fuera del ranking. [Cómo participar](README.md).

«Δ base» es la diferencia con el envío sobre el que parte cada uno, así que mide lo que aportan sus cambios. «Sin verificar» indica que el BPB se calculó con los datos publicados. «Verificado» indica que el equipo ha reproducido y confirmado el resultado. El baseline tiene una sola semilla y todavía no sabemos qué diferencia de BPB se debe al azar.

## Clasificación histórica

| # | Participante | Envío | BPB | Mejora frente al baseline | Estado |
|---:|---|---|---:|---:|---|
| 1 | [EduardGilM](https://github.com/EduardGilM) | [cauce-lexico](https://github.com/cervanteslabs/parametro-golfo/pull/48) | **1,0387** | +11,13 % | Sin verificar |
| 2 | [maarcoscuesta18](https://github.com/maarcoscuesta18) | [normuon-v4-s101](https://github.com/cervanteslabs/parametro-golfo/pull/67) | **1,0830** | +7,34 % | Sin verificar |
| 3 | [jsancs](https://github.com/jsancs) | [qwen3-muon-5080](https://github.com/cervanteslabs/parametro-golfo/pull/69) | **1,0955** | +6,27 % | Sin verificar |
| 4 | [fj-blanco](https://github.com/fj-blanco) | [batan-98m](https://github.com/cervanteslabs/parametro-golfo/pull/63) | **1,0976** | +6,09 % | Sin verificar |
| 5 | [gomjota](https://github.com/gomjota) | [qwen3-muon-eq-r](https://github.com/cervanteslabs/parametro-golfo/pull/64) | **1,0989** | +5,98 % | Sin verificar |
| 6 | [maurovidal23](https://github.com/maurovidal23) | [normuon-plus-s101](https://github.com/cervanteslabs/parametro-golfo/pull/65) | **1,1089** | +5,12 % | Sin verificar |
| 7 | [AlejandroDopico2](https://github.com/AlejandroDopico2) | [loop-69m-k2-muon](https://github.com/cervanteslabs/parametro-golfo/pull/57) | **1,1142** | +4,67 % | Sin verificar |

## Todos los envíos

| # | Envío | Estado | BPB | ES | CA | GL | EU | Δ base | Qué aporta | Parámetros | FLOPs | Pesos |
|---:|---|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---|
| 1 | [cauce-lexico](https://github.com/cervanteslabs/parametro-golfo/pull/48) | Sin verificar | **1,0387** | 0,9351 | 1,0358 | 1,0909 | 1,1964 | — | [Evaluación final](https://github.com/EduardGilM/parametro-golfo/releases/download/cauce-lexico-s101/results_ck_100.json) | — | — | — |
| 2 | [cauce-libre](https://github.com/cervanteslabs/parametro-golfo/pull/44) | Sin verificar | **1,0461** | 0,9425 | 1,0414 | 1,0998 | 1,2043 | — | [Evaluación final](https://github.com/EduardGilM/parametro-golfo/releases/download/cauce-libre-s101/results_ck_100.json) | — | — | — |
| 3 | [cauce-pares](https://github.com/cervanteslabs/parametro-golfo/pull/47) | Sin verificar | **1,0626** | 0,9562 | 1,0606 | 1,1174 | 1,2229 | — | [Evaluación final](https://github.com/EduardGilM/parametro-golfo/releases/download/cauce-pares-s101/results_ck_100.json) | — | — | — |
| 4 | [hnet](https://github.com/cervanteslabs/parametro-golfo/pull/36) | Sin verificar | **1,0698** | 0,9625 | 1,0689 | 1,1251 | 1,2299 | — | [Evaluación final](https://github.com/EduardGilM/parametro-golfo/releases/download/hnet-minigolfo-s101/results_ck_100.json) | — | — | — |
| 5 | [cauce](https://github.com/cervanteslabs/parametro-golfo/pull/37) | Sin verificar | **1,0765** | 0,9688 | 1,0750 | 1,1316 | 1,2383 | — | [Evaluación final](https://github.com/EduardGilM/parametro-golfo/releases/download/cauce-minigolfo-s101/results_ck_100.json) | — | — | — |
| 6 | [normuon-v4-s101](https://github.com/cervanteslabs/parametro-golfo/pull/67) | Sin verificar | **1,0830** | 0,9710 | 1,0818 | 1,1409 | 1,2505 | -0,0857 | Estudia NorMuon V4 con grupos QK y escalado por proyección en el GPT denso de referencia. | 97,6 M | 2,929e17 | [HF](https://huggingface.co/maarcoscuesta18/parametro-golfo-minigolfo-normuon-v4-s101/tree/f6f76cd6291359617608c47a96b6bdf4346abde3) |
| 7 | [doryneon](https://github.com/cervanteslabs/parametro-golfo/pull/59) | Sin verificar | **1,0902** | 0,9793 | 1,0881 | 1,1465 | 1,2578 | — | [Evaluación final](https://github.com/EduardGilM/parametro-golfo/releases/download/doryneon-minigolfo-s101/results_ck_100.json) | — | — | — |
| 8 | [qwen3-muon-5080](https://github.com/cervanteslabs/parametro-golfo/pull/69) | Sin verificar | **1,0955** | 0,9825 | 1,0945 | 1,1525 | 1,2655 | -0,0733 | Reduce el BPB ponderado con un Qwen3 denso de 76,9 M, Muon y AdamW. | 76,9 M | 2,933e17 | [HF](https://huggingface.co/Javixy/parametro-golfo-minigolfo-qwen3-muon-5080/tree/b63c3d19264c9b5647381d239cec4339f7421b6a) |
| 9 | [batan-98m](https://github.com/cervanteslabs/parametro-golfo/pull/63) | Sin verificar | **1,0976** | 0,9836 | 1,0988 | 1,1547 | 1,2671 | -0,0712 | Referencia causal compartida por el softmax y seis cabezas de atención | 99,3 M | 2,956e17 | [HF](https://huggingface.co/fj-blanco/batan-98m/tree/fe658d081c53fc43b30a4463f55adaea8172e66b) |
| 10 | [qwen3-muon-eq-r](https://github.com/cervanteslabs/parametro-golfo/pull/64) | Sin verificar | **1,0989** | 0,9865 | 1,1001 | 1,1542 | 1,2671 | -0,0699 | Arquitectura Qwen3 estándar de Hugging Face entrenada desde cero con MuonEq-R en lugar de AdamW: 1,0989 de BPB ponderado en la semilla 101 (media de dos semill… | 97,5 M | 2,926e17 | [HF](https://huggingface.co/gomjota/parameter-golfo-qwen3-muon/tree/279cd8b3121a50f142d8612b5653784bbcd1d7e8) |
| 11 | [dory2](https://github.com/cervanteslabs/parametro-golfo/pull/54) | Sin verificar | **1,1039** | 0,9926 | 1,1010 | 1,1605 | 1,2730 | — | [Evaluación final](https://github.com/EduardGilM/parametro-golfo/releases/download/dory2-minigolfo-s101/results_ck_100.json) | — | — | — |
| 12 | [normuon-plus-s101](https://github.com/cervanteslabs/parametro-golfo/pull/65) | Sin verificar | **1,1089** | 0,9935 | 1,1089 | 1,1680 | 1,2805 | -0,0599 | Optimizador NorMuon++ (Polar Express T=5, Split QKV, Cautious Weight Decay y AdamW desacoplado) sobre el baseline GPT-98M intacto, logrando 1,1089 BPB (−0,0599… | 97,6 M | 2,929e17 | [HF](https://huggingface.co/maurovidal/parametro-golfo-minigolfo-normuon-plus-s101/tree/c7affa101c220179cb41d4aa829160e97c9cd317) |
| 13 | [loop-69m-k2-muon](https://github.com/cervanteslabs/parametro-golfo/pull/57) | Sin verificar | **1,1142** | 0,9991 | 1,1160 | 1,1705 | 1,2864 | -0,0545 | Transformer con loop de bloques centrales (2+4×2+2, 69,2M únicos / 97,5M ejecutados), RMSNorm, QK-Norm, SwiGLU y Muon nativo de PyTorch. | 69,2 M | 2,926e17 | [HF](https://huggingface.co/AlexDopico/minigolfo-loop-69m-k2-muon/tree/9aab621280322fd571c7138c57d06c2108be6758) |
| 14 | [normuon-101](https://github.com/cervanteslabs/parametro-golfo/pull/56) | Sin verificar | **1,1317** | 1,0132 | 1,1350 | 1,1926 | 1,3044 | -0,0371 | Compara NorMuon con QKV fusionada frente a AdamW en el mismo GPT denso. | 97,6 M | 2,929e17 | [HF](https://huggingface.co/maarcoscuesta18/parametro-golfo-minigolfo-normuon-101/tree/c4ba1478a1c5dfebd70a3e1448fd2ecb56453820) |
| 15 | [dpcnet-5to1](https://github.com/cervanteslabs/parametro-golfo/pull/41) | Sin verificar (1/5 cortes) | **1,1367** | 1,0185 | 1,1344 | 1,1995 | 1,3127 | — | [Evaluación final](https://github.com/EduardGilM/parametro-golfo/releases/download/dpcnet-5to1-minigolfo-s101/results_ck_100.json) | — | — | — |

## Referencia

| # | Envío | Estado | BPB | ES | CA | GL | EU | Δ base | Qué aporta | Parámetros | FLOPs | Pesos |
|---:|---|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---|
| — | [baseline](referencia/baseline/envio.json) (referencia) | — | **1,1688** | 1,0491 | 1,1735 | 1,2297 | 1,3424 |  | Modelo de referencia, un GPT denso de 12 capas | 97,6 M | 2,929e17 | [HF](https://huggingface.co/rubenfb23/parametro-golfo-baseline/tree/c189f59ea71dba6ea6024bca417bad80d575182a) |
