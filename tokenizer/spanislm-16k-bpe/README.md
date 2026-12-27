# Tokenizador 16k (`spanislm-16k-bpe`)

ByteLevel BPE de **16.384** entradas para **Parámetro Minigolfo** (200 MB, sin código añadido).

## Receta y licencias

- **Mezcla (200 MB UTF-8):** `40 %` ES, `20 %` CA, `20 %` GL, `20 %` EU (`80 %` [FineWeb-2](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2), rev `af9c1333`, `ODC-BY`; `20 %` [FineWiki](https://huggingface.co/datasets/HuggingFaceFW/finewiki), rev `8bd13e72`, distribución procesada `CC BY-SA 4.0` + licencias originales de Wikipedia).
- **Pre-tokenizador:** `(?:\r?\n){1,2}| {2,16}| ?[ldsnmtLDSNMT]'| ?\p{L}+(?:·\p{L}+)*| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+` (limita espacios a `16`, aprende `\n\n` como 1 token `ĊĊ` con bloques de ~512 KB, agrupa clíticos catalanes y `l·l`, sin afectar `"don't"`).
- **Semilla de espacios:** `256 × 16` (`4.352` bytes; total `200.002.318` bytes). Código: `Apache-2.0`.
- **SHA-256 (`tokenizer.json`):** `cc302369e7595dc79b5a172caa757eca206d90ba2e7828d877e8215ac65def5f`.

## Comparativa vs PR #4 (compresión B/tok, mayor es mejor)

Evaluado sobre el **FLORES-200 original de Meta** y textos de **PR #3** (compresión B/tok, **no** BPB).

| Artefacto | dev 40/20 | dev 70/10 | devtest 40/20 | Textos PR #3 40/20 |
|---|---:|---:|---:|---:|
| PR #2 anterior (50 MB + code10) | 3,8657 | 3,9986 | 3,8586 | 3,4688 |
| PR #4 baseline Rubén (200 MB 70/10) | 3,9456 | **4,1464** | 3,9342 | 3,6763 |
| **`spanislm-16k-bpe` (200 MB 40/20)** | **4,0055** | 4,1060 | **3,9945** | **3,7442** |

- **Vs PR #4:** `+0,0599` B/tok en `dev 40/20` (IC95 `[+0,0527, +0,0667]`, `-2,17 %` tok/kB); `+0,44 %` tok/kB en `dev 70/10`.
- **FLORES `dev` por idioma:** ES `4,207` · CA `3,714` · GL `4,065` · EU `3,836` (PR #4: `4,347` · `3,452` · `4,014` · `3,568`). `Gini4` en `dev` alineado: `0,0179` vs `0,0331`.
- **Solape PR #3 (13-gramas):** `10` GL y `2` EU > `1 %` (máx. `2,95 %`, bajo el umbral del `10 %`); sin ellos: `3,7495` vs `3,6835`.
- **Piloto `9M` (BPB real, menor es mejor):** `12,29M` tokens, eval `40/20` → `2,2889` vs `2,3090` (PR #3) y `2,1928` vs `2,2096` (FineWeb-2 extra). Orientativo hasta probar en `100M`; SuperBPE queda fuera por dar peor BPB en esos pilotos.

## Integración y verificación

- **IDs especiales:** `UNK=0, BOS=1, EOS=2, PAD=3` (`4..10`: ChatML/FIM/think). **Difiere de PR #4 (`BOS=0, EOS=1`)**: leer `bos_token_id`/`eos_token_id` del artefacto y regenerar pretokenizado *(adaptable a `0/1` si se prefiere)*.
- **EOS explícito, texto literal y NFC:** `add_special_tokens=True` no inserta `BOS`/`EOS`; usar `split_special_tokens=True` en texto normal. Sin normalización: la entrada debe ir en **NFC** (como en PR #4). Compatible con `transformers 4.57.6` y `5.27.1` (`PreTrainedTokenizerFast`).

```bash
uv run tokenizer/spanislm-16k-bpe/train_tokenizer_16k.py --verify
uv run tokenizer/spanislm-16k-bpe/train_tokenizer_16k.py --train   # exige SHA-256 oficial
```
