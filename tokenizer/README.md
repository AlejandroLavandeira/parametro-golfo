# Tokenizador de referencia `16k` (`spanislm-16k-bpe-code10`)

Propuesta de tokenizador para **Parámetro Minigolfo / Golfo**: ByteLevel BPE de **16.384** entradas (`12,6 %` de embeddings `tied` en `100M`, `d=768`).

![Comparativa de variantes 16k frente a referencias compactas](minigolfo_16k_comparison.png)

## Receta y licencias verificadas

- **Mezcla (50 MB UTF-8):** `45 %` ES, `15 %` CA, `15 %` GL, `15 %` EU (`HuggingFaceFW/fineweb-2`, rev `af9c1333`, split `train`, licencia `ODC-BY`) + `10 %` Python OSS (`bigcode/the-stack-smol-xl`, rev `e782ebf3`, `data/python/data.json`, filtrado a `MIT`, `Apache-2.0`, `BSD-3-Clause`, `BSD-2-Clause`, `ISC`).
- **Espacios consecutivos:** semilla sintética de `16,6 KB` (`256` líneas × `64` espacios) para aprender fusiones `2/4/8/16/32/64` sin penalizar prosa ibérica.
- **Código del script:** `Apache-2.0`.
- **Artefactos:** `spanislm-16k-bpe-code10/{tokenizer.json, tokenizer_config.json, train_meta.json}`. `artifact_sha256` = `871c822f2b73bf24f012b5b98959b64b4fd6839e40d0a49e27d08e79fc056453`.

## Resultados (FLORES-200, 997 frases paralelas + código/mates)

- **Compresión ibérica:** `3,793` B/tok (IC95 `[3,764, 3,824]`) — vs `3,844` `upsampled`, `3,179` `yvyrai-24k`, `2,987` `mistral-v0.3-32k`.
- **Por idioma (B/tok):** ES `4,134` · CA `3,510` · GL `3,938` · EU `3,619` · EN `3,017`.
- **Equidad ibérica (`Gini4`, 4 lenguas):** `0,0207` (el más bajo de las 4 variantes probadas; `Gini5` con EN `0,0297`).
- **Código y mates:** código `2,458` B/tok (`+25,7 %` vs `upsampled` `1,956`), indentación `0,29` tok/4sp (`abs_esp=0,00`), operadores compuestos `0,452`, mates `1,063`.
- **Integridad:** round-trip `1,000` (17/17 casos estrés), `0` coincidencias exactas y `0` shingles de 10 palabras frente a FLORES-200.

## Contrato de integración (importante antes de pretokenizar)

- **IDs reservados (`0..10`):** `<|unk|>=0`, `<|bos|>=1`, `<|endoftext|>=2`, `<|pad|>=3`, `<|im_start|>=4`, `<|im_end|>=5`, `<|fim_prefix|>=6`, `<|fim_middle|>=7`, `<|fim_suffix|>=8`, `<think>=9`, `</think>=10`.
- **EOS explícito:** `encode(..., add_special_tokens=True)` **no** inserta `EOS` automáticamente en ByteLevel BPE. El empaquetador de documentos debe añadir `eos_token_id=2` de forma explícita.
- **Literales especiales:** al codificar texto ordinario/usuario, usar `split_special_tokens=True` para evitar que cadenas literales como `<|im_end|>` emitan el ID reservado `5`.
- **Fijar versión:** nunca mezclar este tokenizador con checkpoints pretokenizados con otra variante; los IDs cambian al reentrenar.
- **Compatibilidad:** `tokenizer_config.json` usa `PreTrainedTokenizerFast` (probado en `transformers 4.x` y `5.x`).

## Verificación y reproducción

```bash
uv run tokenizer/train_tokenizer_16k.py --verify
uv run tokenizer/train_tokenizer_16k.py --train   # descarga con revisiones fijadas y reentrena en CPU
```

*Nota: este PR no modifica el `README.md` raíz para evitar conflictos con PR #1.*
