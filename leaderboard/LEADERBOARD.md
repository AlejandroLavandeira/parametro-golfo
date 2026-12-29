# Leaderboard de minigolfo

Mejor marca histórica por persona. Cuenta el BPB ponderado del último checkpoint en el examen v1.2. Cuanto más bajo, mejor. La referencia queda fuera del ranking. [Cómo participar](README.md).

«Δ base» es la diferencia con el envío sobre el que parte cada uno, así que mide lo que aportan sus cambios. «Sin verificar» indica que el BPB se calculó con los datos publicados. «Verificado» indica que el equipo ha reproducido y confirmado el resultado. El baseline tiene una sola semilla y todavía no sabemos qué diferencia de BPB se debe al azar.

## Clasificación histórica

| # | Participante | Envío | BPB | Mejora frente al baseline | Estado |
|---:|---|---|---:|---:|---|
| 1 | [EduardGilM](https://github.com/EduardGilM) | [cauce-lexico](https://github.com/cervanteslabs/parametro-golfo/pull/48) | **1,0387** | +11,13 % | Sin verificar |
| 2 | [rubenfb23](https://github.com/rubenfb23) | [bretema](https://github.com/cervanteslabs/parametro-golfo/pull/75) | **1,0610** | +9,22 % | Sin verificar |
| 3 | [hsilvosa](https://github.com/hsilvosa) | [loop-74m-k2-copy](https://github.com/cervanteslabs/parametro-golfo/pull/72) | **1,0677** | +8,65 % | Sin verificar |
| 4 | [maarcoscuesta18](https://github.com/maarcoscuesta18) | [normuon-v4-s101](https://github.com/cervanteslabs/parametro-golfo/pull/67) | **1,0830** | +7,34 % | Sin verificar |
| 5 | [jsancs](https://github.com/jsancs) | [qwen3-muon-5080](https://github.com/cervanteslabs/parametro-golfo/pull/69) | **1,0955** | +6,27 % | Sin verificar |
| 6 | [fj-blanco](https://github.com/fj-blanco) | [batan-98m](https://github.com/cervanteslabs/parametro-golfo/pull/63) | **1,0976** | +6,09 % | Sin verificar |
| 7 | [gomjota](https://github.com/gomjota) | [qwen3-muon-eq-r](https://github.com/cervanteslabs/parametro-golfo/pull/64) | **1,0989** | +5,98 % | Sin verificar |
| 8 | [maurovidal23](https://github.com/maurovidal23) | [PR 74](https://github.com/cervanteslabs/parametro-golfo/pull/74) | **1,1027** | +5,66 % | Sin verificar |
| 9 | [AlejandroDopico2](https://github.com/AlejandroDopico2) | [loop-69m-k2-muon](https://github.com/cervanteslabs/parametro-golfo/pull/57) | **1,1142** | +4,67 % | Sin verificar |

## Todos los envíos

| # | Envío | Estado | BPB | ES | CA | GL | EU | Δ base | Qué aporta | Parámetros | FLOPs | Pesos |
|---:|---|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---|
| 1 | [cauce-lexico](https://github.com/cervanteslabs/parametro-golfo/pull/48) | Sin verificar | **1,0387** | 0,9351 | 1,0358 | 1,0909 | 1,1964 | — | [Evaluación final](https://github.com/EduardGilM/parametro-golfo/releases/download/cauce-lexico-s101/results_ck_100.json) | — | — | — |
| 2 | [cauce-libre](https://github.com/cervanteslabs/parametro-golfo/pull/44) | Sin verificar | **1,0461** | 0,9425 | 1,0414 | 1,0998 | 1,2043 | — | [Evaluación final](https://github.com/EduardGilM/parametro-golfo/releases/download/cauce-libre-s101/results_ck_100.json) | — | — | — |
| 3 | [bretema](https://github.com/cervanteslabs/parametro-golfo/pull/75) | Sin verificar | **1,0610** | 0,9635 | 1,0546 | 1,1160 | 1,2072 | -0,1078 | Brétema aprende a combinar generación, copia causal y continuaciones de sufijos de hasta cuatro tokens. | 95,4 M | 2,861e17 | [HF](https://huggingface.co/rubenfb23/bretema-minigolfo-s101/tree/df5f42c4d3c1711d27bc5bca642f42393f053bec) |
| 4 | [cauce-pares](https://github.com/cervanteslabs/parametro-golfo/pull/47) | Sin verificar | **1,0626** | 0,9562 | 1,0606 | 1,1174 | 1,2229 | — | [Evaluación final](https://github.com/EduardGilM/parametro-golfo/releases/download/cauce-pares-s101/results_ck_100.json) | — | — | — |
| 5 | [loop-74m-k2-copy](https://github.com/cervanteslabs/parametro-golfo/pull/72) | Sin verificar | **1,0677** | 0,9591 | 1,0644 | 1,1223 | 1,2335 | -0,1011 | Looped Transformer 2+4x2+2 (K=2, 73,7M únicos / 97,8M ejecutados) con GQA-6, Gated Attention, XSA, SmearGate, BigramHash(65k), CausalCopyHead intra-documento, … | 73,7 M | 2,929e17 | [HF](https://huggingface.co/hsilvosa/minigolfo-loop-74m-k2-copy/tree/13c7361d14839673c5afde240513aeba5701670c) |
| 6 | [hnet](https://github.com/cervanteslabs/parametro-golfo/pull/36) | Sin verificar | **1,0698** | 0,9625 | 1,0689 | 1,1251 | 1,2299 | — | [Evaluación final](https://github.com/EduardGilM/parametro-golfo/releases/download/hnet-minigolfo-s101/results_ck_100.json) | — | — | — |
| 7 | [cauce](https://github.com/cervanteslabs/parametro-golfo/pull/37) | Sin verificar | **1,0765** | 0,9688 | 1,0750 | 1,1316 | 1,2383 | — | [Evaluación final](https://github.com/EduardGilM/parametro-golfo/releases/download/cauce-minigolfo-s101/results_ck_100.json) | — | — | — |
| 8 | [normuon-v4-s101](https://github.com/cervanteslabs/parametro-golfo/pull/67) | Sin verificar | **1,0830** | 0,9710 | 1,0818 | 1,1409 | 1,2505 | -0,0857 | Estudia NorMuon V4 con grupos QK y escalado por proyección en el GPT denso de referencia. | 97,6 M | 2,929e17 | [HF](https://huggingface.co/maarcoscuesta18/parametro-golfo-minigolfo-normuon-v4-s101/tree/f6f76cd6291359617608c47a96b6bdf4346abde3) |
| 9 | [doryneon](https://github.com/cervanteslabs/parametro-golfo/pull/59) | Sin verificar | **1,0902** | 0,9793 | 1,0881 | 1,1465 | 1,2578 | — | [Evaluación final](https://github.com/EduardGilM/parametro-golfo/releases/download/doryneon-minigolfo-s101/results_ck_100.json) | — | — | — |
| 10 | [qwen3-muon-5080](https://github.com/cervanteslabs/parametro-golfo/pull/69) | Sin verificar | **1,0955** | 0,9825 | 1,0945 | 1,1525 | 1,2655 | -0,0733 | Reduce el BPB ponderado con un Qwen3 denso de 76,9 M, Muon y AdamW. | 76,9 M | 2,933e17 | [HF](https://huggingface.co/Javixy/parametro-golfo-minigolfo-qwen3-muon-5080/tree/b63c3d19264c9b5647381d239cec4339f7421b6a) |
| 11 | [batan-98m](https://github.com/cervanteslabs/parametro-golfo/pull/63) | Sin verificar | **1,0976** | 0,9836 | 1,0988 | 1,1547 | 1,2671 | -0,0712 | Referencia causal compartida por el softmax y seis cabezas de atención | 99,3 M | 2,956e17 | [HF](https://huggingface.co/fj-blanco/batan-98m/tree/fe658d081c53fc43b30a4463f55adaea8172e66b) |
| 12 | [qwen3-muon-eq-r](https://github.com/cervanteslabs/parametro-golfo/pull/64) | Sin verificar | **1,0989** | 0,9865 | 1,1001 | 1,1542 | 1,2671 | -0,0699 | Arquitectura Qwen3 estándar de Hugging Face entrenada desde cero con MuonEq-R en lugar de AdamW: 1,0989 de BPB ponderado en la semilla 101 (media de dos semill… | 97,5 M | 2,926e17 | [HF](https://huggingface.co/gomjota/parameter-golfo-qwen3-muon/tree/279cd8b3121a50f142d8612b5653784bbcd1d7e8) |
| 13 | [PR 74](https://github.com/cervanteslabs/parametro-golfo/pull/74) | Sin verificar | **1,1027** | 0,9884 | 1,1038 | 1,1609 | 1,2718 | — | [Evaluación final](https://raw.githubusercontent.com/cervanteslabs/parametro-golfo/02210d3352a8d9d137872cbc90fafc08c767192c/experimentos/exp02_optimizadores/s101_soap/results_ck_100.json) | — | — | — |
| 14 | [dory2](https://github.com/cervanteslabs/parametro-golfo/pull/54) | Sin verificar | **1,1039** | 0,9926 | 1,1010 | 1,1605 | 1,2730 | — | [Evaluación final](https://github.com/EduardGilM/parametro-golfo/releases/download/dory2-minigolfo-s101/results_ck_100.json) | — | — | — |
| 15 | [normuon-plus-s101](https://github.com/cervanteslabs/parametro-golfo/pull/65) | Sin verificar | **1,1089** | 0,9935 | 1,1089 | 1,1680 | 1,2805 | -0,0599 | Optimizador NorMuon++ (Polar Express T=5, Split QKV, Cautious Weight Decay y AdamW desacoplado) sobre el baseline GPT-98M intacto, logrando 1,1089 BPB (−0,0599… | 97,6 M | 2,929e17 | [HF](https://huggingface.co/maurovidal/parametro-golfo-minigolfo-normuon-plus-s101/tree/c7affa101c220179cb41d4aa829160e97c9cd317) |
| 16 | [loop-69m-k2-muon](https://github.com/cervanteslabs/parametro-golfo/pull/57) | Sin verificar | **1,1142** | 0,9991 | 1,1160 | 1,1705 | 1,2864 | -0,0545 | Transformer con loop de bloques centrales (2+4×2+2, 69,2M únicos / 97,5M ejecutados), RMSNorm, QK-Norm, SwiGLU y Muon nativo de PyTorch. | 69,2 M | 2,926e17 | [HF](https://huggingface.co/AlexDopico/minigolfo-loop-69m-k2-muon/tree/9aab621280322fd571c7138c57d06c2108be6758) |
| 17 | [loop-55m-k3-qwen3](https://github.com/cervanteslabs/parametro-golfo/pull/73) | Sin verificar | **1,1143** | 0,9985 | 1,1141 | 1,1720 | 1,2883 | -0,0545 | Looped Transformer puro 2+3x3+1 (K=3, r=0, 55,1M únicos / 97,5M ejecutados) exportado como Qwen3ForCausalLM nativo sin trust\_remote\_code, entrenado con lote 25… | 55,1 M | 2,926e17 | [HF](https://huggingface.co/hsilvosa/minigolfo-loop-55m-k3-qwen3/tree/32a80b214f9605a3ae10b1bae9ed63fe9e11cc99) |
| 18 | [normuon-101](https://github.com/cervanteslabs/parametro-golfo/pull/56) | Sin verificar | **1,1317** | 1,0132 | 1,1350 | 1,1926 | 1,3044 | -0,0371 | Compara NorMuon con QKV fusionada frente a AdamW en el mismo GPT denso. | 97,6 M | 2,929e17 | [HF](https://huggingface.co/maarcoscuesta18/parametro-golfo-minigolfo-normuon-101/tree/c4ba1478a1c5dfebd70a3e1448fd2ecb56453820) |
| 19 | [dpcnet-5to1](https://github.com/cervanteslabs/parametro-golfo/pull/41) | Sin verificar (1/5 cortes) | **1,1367** | 1,0185 | 1,1344 | 1,1995 | 1,3127 | — | [Evaluación final](https://github.com/EduardGilM/parametro-golfo/releases/download/dpcnet-5to1-minigolfo-s101/results_ck_100.json) | — | — | — |

## Referencia

| # | Envío | Estado | BPB | ES | CA | GL | EU | Δ base | Qué aporta | Parámetros | FLOPs | Pesos |
|---:|---|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---|
| — | [baseline](referencia/baseline/envio.json) (referencia) | — | **1,1688** | 1,0491 | 1,1735 | 1,2297 | 1,3424 |  | Modelo de referencia, un GPT denso de 12 capas | 97,6 M | 2,929e17 | [HF](https://huggingface.co/rubenfb23/parametro-golfo-baseline/tree/c189f59ea71dba6ea6024bca417bad80d575182a) |
