# Tokenizador 16k (`champi-16k`)

ByteLevel BPE de **16.384** entradas para **Parámetro Minigolfo** (200 MB, `55/15/15/15`, sin código añadido).

## Receta y licencias

- **Mezcla (200 MB UTF-8):** `55 %` ES, `15 %` CA, `15 %` GL, `15 %` EU (`80 %` [FineWeb-2](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2), rev `af9c1333`, `ODC-BY`; `20 %` [FineWiki](https://huggingface.co/datasets/HuggingFaceFW/finewiki), rev `8bd13e72`, distribución procesada `CC BY-SA 4.0` + licencias originales de Wikipedia).
- **Pre-tokenizador:** `(?:\r?\n){1,2}| {2,64}| ?[ldsnmtLDSNMT]'| ?\p{L}+(?:·\p{L}+)*| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+` (limita espacios a `64`, `\n\n` en 1 token `ĊĊ` vía bloques ~512 KB, clíticos catalanes y `l·l`, sin afectar `"don't"`).
- **Semilla de espacios:** `128 × 64` (`8.320` B; total `200.006.531` B). Código: `Apache-2.0`.
- **SHA-256 (`tokenizer.json`):** `50e4c2d288594a78d716b6797e92ceb1054e199e624f83dbc3e96d7c06d1d8e4`.

## Resultados vs PR #4

| Métrica | PR #4 (70/10) | **`champi-16k` (55/15)** |
|---|---:|---:|
| FLORES `dev` `40/20` (B/tok ↑) | 3,9456 | **4,0045** |
| FLORES `dev` `70/10` (B/tok ↑) | 4,1464 | **4,1481** |
| FLORES `devtest` `40/20` (B/tok ↑) | 3,9342 | **3,9930** |
| Textos PR #3 `40/20` (B/tok ↑) | 3,6763 | **3,7457** |
| **BPB `100M × 50M` PR #3 `40/20` ↓** | 1,8236 | **1,8153** |
| **BPB `100M × 50M` PR #3 `70/10` ↓** | 1,7240 | **1,7200** |
| **BPB `27M × 50M` 2 sem. PR #3 `40/20` ↓** | 1,8142 | **1,8098** |

- **Vs PR #4 (FLORES `dev`):** `+0,0588` B/tok en `40/20` (IC95 `[+0,0528, +0,0648]`, `-1,92 %` tok/kB; `-0,40 %` en `70/10`); `Gini4` alineado `0,0201` vs `0,0331`.
- **BPB por lengua (`100M × 50M`, PR #3):** `ES 1,625` vs `1,624` · **`CA 1,792`** vs `1,803` · **`GL 1,952`** vs `1,970` · **`EU 2,083`** vs `2,097`; Val fresca `40/20`: `1,7362` vs `1,7393`. En `27M` (2 semillas `42`/`123`) gana `40/20` en ambas y empata `70/10` (`1,7144`).
- **Solape PR #3 (13-gramas):** `0` ES, `0` CA, `10` GL (máx. `2,95 %`), `1` EU (`1,84 %`); ninguno llega al `10 %`.

## Integración y verificación

- **IDs especiales:** `UNK=0, BOS=1, EOS=2, PAD=3` (`4..10`: ChatML/FIM/think), distinto de PR #4 (`BOS=0, EOS=1`): leer `bos_token_id`/`eos_token_id` y regenerar pretokenizado *(adaptable a `0/1` si se prefiere)*.
- **EOS explícito, texto literal y NFC:** `add_special_tokens=True` no inserta `BOS`/`EOS`; usar `split_special_tokens=True` en texto normal. Entrada en **NFC**. Compatible con `transformers 4.57.6` y `5.27.1` (`PreTrainedTokenizerFast`).

```bash
uv run tokenizer/champi-16k/train_tokenizer_16k.py --verify
uv run tokenizer/champi-16k/train_tokenizer_16k.py --train   # exige SHA-256 oficial
```
