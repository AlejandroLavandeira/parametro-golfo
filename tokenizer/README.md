# Tokenizador de referencia `16k` (`spanislm-16k-bpe-code10`)

Propuesta de tokenizador para **Parámetro Minigolfo / Golfo**: ByteLevel BPE de **16.384** entradas (`12,6 %` de embeddings `tied` en `100M`, `d=768`).

![Comparativa de variantes 16k frente a referencias compactas](minigolfo_16k_comparison.png)

## Receta y licencias

- **Mezcla (50 MB UTF-8):** `45 %` ES, `15 %` CA, `15 %` GL, `15 %` EU (`HuggingFaceFW/fineweb-2`, rev `af9c1333`, split `train`, licencia `ODC-BY`) + `10 %` Python (`bigcode/the-stack-smol-xl`, rev `e782ebf3`, `data/python/data.json`, filtrado por licencia de **repositorio** `MIT/Apache-2.0/BSD-3-Clause/BSD-2-Clause/ISC` excluyendo rutas `venv/site-packages` y archivos con avisos `GPL/LGPL/AGPL/CC/LLVM`).
  - *Nota:* al proceder de The Stack, este filtrado es heurístico y no constituye una auditoría jurídica individual de cada fichero.
- **Espacios consecutivos:** semilla sintética de `16,6 KB` (`256` líneas × `64` espacios) para aprender fusiones `2/4/8/16/32/64` sin penalizar prosa ibérica.
- **Código del script:** `Apache-2.0`.
- **Artefactos:** `spanislm-16k-bpe-code10/{tokenizer.json, tokenizer_config.json, train_meta.json}`. SHA-256 de referencia fijado en `train_tokenizer_16k.py`: `9d9d4ca7076c3a70446a74568046fb4568e133bca7f04f0b8712092374120da8`.

## Resultados (benchmark externo: FLORES-200 + código/mates)

- **Compresión ibérica (997 frases paralelas):** `3,793` B/tok (IC95 `[3,764, 3,825]`) — vs `3,844` `upsampled`, `3,179` `yvyrai-24k`, `2,987` `mistral-v0.3-32k`.
- **Por idioma (B/tok):** ES `4,135` · CA `3,511` · GL `3,934` · EU `3,622` · EN `3,014`.
- **Equidad ibérica (`Gini4`, 4 lenguas):** `0,0205` (el más bajo de las 4 variantes probadas; `Gini5` con EN `0,0298`).
- **Código y mates:** código `2,437` B/tok (`+24,6 %` vs `upsampled` `1,956` sobre 7 fragmentos), indentación `0,29` tok/4sp (`1` token por cada nivel `4..24` espacios, `6/21`, `abs_esp=0,00`), operadores compuestos `0,452`, mates `1,061`.
- **Integridad:** round-trip `1,000` (17/17 casos de estrés en el benchmark externo), `0` coincidencias exactas y `0` shingles de 10 palabras detectadas frente a FLORES-200.

## Contrato de integración (importante antes de pretokenizar)

- **IDs reservados (`0..10`):** `<|unk|>=0`, `<|bos|>=1`, `<|endoftext|>=2`, `<|pad|>=3`, `<|im_start|>=4`, `<|im_end|>=5`, `<|fim_prefix|>=6`, `<|fim_middle|>=7`, `<|fim_suffix|>=8`, `<think>=9`, `</think>=10`.
- **EOS explícito:** `encode(..., add_special_tokens=True)` **no** inserta `EOS` automáticamente en ByteLevel BPE. El empaquetador de documentos debe añadir `eos_token_id=2` de forma explícita.
- **Literales especiales:** al codificar texto ordinario/usuario, usar `split_special_tokens=True` para evitar que cadenas literales como `<|im_end|>` emitan el ID reservado `5`.
- **Compatibilidad:** `tokenizer_config.json` usa `PreTrainedTokenizerFast` (probado en `transformers 4.x` y `5.x`). Nunca mezclar IDs de un tokenizador reentrenado con checkpoints previos.

## Verificación y reproducción

```bash
uv run tokenizer/train_tokenizer_16k.py --verify
uv run tokenizer/train_tokenizer_16k.py --train   # entrena en temp y exige el SHA-256 oficial
```

*`--verify` comprueba estructura, SHA-256 independiente y 7 textos de estrés locales; el benchmark completo (FLORES, 17 casos, IC95 y solape) corre aparte. Este PR no modifica el `README.md` raíz para evitar conflictos con PR #1.*
