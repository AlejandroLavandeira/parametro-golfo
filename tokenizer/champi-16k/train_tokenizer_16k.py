# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "huggingface-hub==2.8.0",
#     "pyarrow==27.0.0",
#     "tokenizers==0.23.3",
#     "transformers==5.27.1",
# ]
# ///
# SPDX-License-Identifier: Apache-2.0
"""Standalone trainer and verifier for the SpaniSLM 16k ByteLevel BPE tokenizer (200 MB)."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import tempfile
from collections.abc import Iterator
from pathlib import Path

VOCAB_SIZE = 16_384
TOTAL_TRAIN_BYTES = 200_000_000
FW2_FRACTION = 0.80
FWIKI_FRACTION = 0.20
WHITESPACE_SEED_LINES = 128
WHITESPACE_SEED_SPACES = 64

# Independent reference SHA-256 of the official tokenizer.json checked into this PR.
EXPECTED_ARTIFACT_SHA256 = "50e4c2d288594a78d716b6797e92ceb1054e199e624f83dbc3e96d7c06d1d8e4"

BPE_PRETOKENIZE_REGEX = (
    r"(?:\r?\n){1,2}| {2,64}| ?[ldsnmtLDSNMT]'| ?\p{L}+(?:·\p{L}+)*| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+"
)

SPECIAL_TOKENS = [
    "<|unk|>",
    "<|bos|>",
    "<|endoftext|>",
    "<|pad|>",
    "<|im_start|>",
    "<|im_end|>",
    "<|fim_prefix|>",
    "<|fim_middle|>",
    "<|fim_suffix|>",
    "<think>",
    "</think>",
]

WEIGHTS = {"es": 0.55, "ca": 0.15, "gl": 0.15, "eu": 0.15}

FW2_REVISION = "af9c13333eb981300149d5ca60a8e9d659b276b9"
FWIKI_REVISION = "8bd13e72e6a002407649b3e898535f42ceb1aeb9"

FW2_TRAIN_SHARDS = {
    "es": f"datasets/HuggingFaceFW/fineweb-2@{FW2_REVISION}/data/spa_Latn/train/000_00000.parquet",
    "ca": f"datasets/HuggingFaceFW/fineweb-2@{FW2_REVISION}/data/cat_Latn/train/000_00000.parquet",
    "gl": f"datasets/HuggingFaceFW/fineweb-2@{FW2_REVISION}/data/glg_Latn/train/000_00000.parquet",
    "eu": f"datasets/HuggingFaceFW/fineweb-2@{FW2_REVISION}/data/eus_Latn/train/000_00000.parquet",
}
FWIKI_TRAIN_SHARDS = {
    "es": f"datasets/HuggingFaceFW/finewiki@{FWIKI_REVISION}/data/eswiki/000_00000.parquet",
    "ca": f"datasets/HuggingFaceFW/finewiki@{FWIKI_REVISION}/data/cawiki/000_00000.parquet",
    "gl": f"datasets/HuggingFaceFW/finewiki@{FWIKI_REVISION}/data/glwiki/000_00000.parquet",
    "eu": f"datasets/HuggingFaceFW/finewiki@{FWIKI_REVISION}/data/euwiki/000_00000.parquet",
}

EXPECTED_SPACE_TOKEN_COUNTS = {
    2: 1,
    4: 1,
    8: 1,
    12: 1,
    16: 1,
    24: 1,
    32: 1,
    48: 1,
    64: 1,
    96: 2,
    128: 2,
}

STRESS_STRINGS = (
    "¿Cómo estás, niño? ¡Qué año tan extraño! «España» — ñÑ çÇ áéíóúü.",
    "L'aigua d'hivern n'hi ha prou; s'ha obert el col·legi d'enginyeria. Barça.",
    "Coidado coa auga fría do río; na aldea ao pé da montaña hai néboa.",
    "Euskal Herriko ikertzaileek eredu txikiagoak entrenatzen dituzte.",
    '{\n  "lang": "es",\n  "bpb": 1.2345,\n  "ok": true\n}\r\n',
    "def f(x):\n    return int(num_bytes) + 123456\n",
    "Prueba Unicode: € 300, ∑ α β γ ≤ ≥ ≠ 🧪 canción vs canción",
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify(model_dir: Path, check_official_sha: bool = True) -> None:
    """Verify SHA-256, portable config, vocab, specials, spaces, newlines, clitics, round-trip."""
    from transformers import AutoTokenizer

    meta = json.loads((model_dir / "train_meta.json").read_text(encoding="utf-8"))
    tok_json = model_dir / "tokenizer.json"
    actual_sha = sha256_file(tok_json)
    assert actual_sha == meta["artifact_sha256"], (
        f"Metadata SHA-256 mismatch: expected {meta['artifact_sha256']}, got {actual_sha}"
    )
    if check_official_sha:
        assert actual_sha == EXPECTED_ARTIFACT_SHA256, (
            f"Official reference SHA-256 mismatch: expected {EXPECTED_ARTIFACT_SHA256}, "
            f"got {actual_sha}"
        )

    cfg = json.loads((model_dir / "tokenizer_config.json").read_text(encoding="utf-8"))
    assert cfg.get("tokenizer_class") == "PreTrainedTokenizerFast", cfg.get("tokenizer_class")
    assert "backend" not in cfg, "Non-portable transformers 5.x key 'backend' found"
    assert "extra_special_tokens" not in cfg, (
        "Non-portable transformers 5.x key 'extra_special_tokens' found"
    )

    forbidden = b"/" + b"home/"
    for fname in ("tokenizer.json", "tokenizer_config.json", "train_meta.json"):
        assert forbidden not in (model_dir / fname).read_bytes(), f"Path leak in {fname}"

    tok = AutoTokenizer.from_pretrained(str(model_dir), use_fast=True)
    assert len(tok) == VOCAB_SIZE, f"Expected vocab_size={VOCAB_SIZE}, got {len(tok)}"
    assert (tok.unk_token_id, tok.bos_token_id, tok.eos_token_id, tok.pad_token_id) == (0, 1, 2, 3)

    vocab = tok.get_vocab()
    for idx, piece in enumerate(SPECIAL_TOKENS):
        assert vocab.get(piece) == idx, f"Expected {piece} -> {idx}, got {vocab.get(piece)}"

    # Confirm explicit-EOS contract: add_special_tokens=True does NOT auto-insert BOS/EOS
    assert tok.encode("Hola mundo", add_special_tokens=True) == tok.encode(
        "Hola mundo", add_special_tokens=False
    ), "Unexpected auto BOS/EOS insertion"

    tok_safe = AutoTokenizer.from_pretrained(
        str(model_dir), use_fast=True, split_special_tokens=True
    )
    safe_ids = tok_safe.encode("Texto <|im_end|> fin", add_special_tokens=False)
    assert vocab["<|im_end|>"] not in safe_ids, "split_special_tokens=True must isolate literals"

    # Space-run contract matches {2,64} pre-tokenizer cap
    for n_spaces, expected_toks in EXPECTED_SPACE_TOKEN_COUNTS.items():
        ids = tok.encode(" " * n_spaces, add_special_tokens=False)
        assert len(ids) == expected_toks, (
            f"Expected {expected_toks} tokens for {n_spaces} spaces, got {len(ids)}"
        )

    # Double-newline paragraph break contract
    nn_ids = tok.encode("\n\n", add_special_tokens=False)
    assert len(nn_ids) == 1, f"Expected 1 token for '\\n\\n', got {len(nn_ids)}"
    prose_nn = [
        tok.decode([tid], skip_special_tokens=False)
        for tid in tok.encode("hola.\n\nmundo", add_special_tokens=False)
    ]
    assert "\n\n" in prose_nn, f"Expected '\\n\\n' token in prose, got {prose_nn}"

    # Catalan clitics stay 1 token and English apostrophe contractions do not capture n'
    ca_pieces = [
        tok.decode([tid], skip_special_tokens=False)
        for tid in tok.encode("L'aigua d'hivern", add_special_tokens=False)
    ]
    assert "L'" in ca_pieces and " d'" in ca_pieces, ca_pieces
    en_pieces = [
        tok.decode([tid], skip_special_tokens=False)
        for tid in tok.encode("don't", add_special_tokens=False)
    ]
    assert "don" in en_pieces and not any(p.strip() == "n'" for p in en_pieces), en_pieces

    q_pieces = [tok.decode([tid], skip_special_tokens=False) for tid in tok.encode("¿Cómo")]
    assert all(not ("¿" in p and any(ch.isalpha() for ch in p)) for p in q_pieces), q_pieces
    c_pieces = [
        tok.decode([tid], skip_special_tokens=False) for tid in tok.encode("int(num_bytes)")
    ]
    assert all(not ("(" in p and any(ch.isalpha() for ch in p)) for p in c_pieces), c_pieces

    for sample in STRESS_STRINGS:
        ids = tok.encode(sample, add_special_tokens=False)
        decoded = tok.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        assert decoded == sample, f"Round-trip failed for: {sample!r}"

    print(f"OK: {model_dir.name} verified (V={len(tok)}, sha256={actual_sha[:12]}...)")


def _append_doc_lines(
    chunks: list[bytes], acc: int, doc: str, budget_bytes: int
) -> tuple[int, bool]:
    """Slice on exact UTF-8 line boundaries (matching byte-prefix slicing)."""
    payload = doc + "\n"
    for line in payload.splitlines(keepends=True):
        line_b = line.encode("utf-8")
        if acc + len(line_b) > budget_bytes and acc > 0:
            return acc, True
        chunks.append(line_b)
        acc += len(line_b)
        if acc >= budget_bytes:
            return acc, True
    return acc, False


def _stream_parquet_text(fs, shard_path: str, budget_bytes: int) -> str:
    import pyarrow.parquet as pq

    chunks: list[bytes] = []
    acc = 0
    with fs.open(shard_path, "rb") as remote_f:
        pf = pq.ParquetFile(remote_f)
        cols = pf.schema_arrow.names
        text_col = "text" if "text" in cols else cols[0]
        for rg_idx in range(pf.num_row_groups):
            for raw in pf.read_row_group(rg_idx, columns=[text_col])[text_col].to_pylist():
                if not raw:
                    continue
                doc = str(raw).replace("\x00", "").strip()
                if len(doc) < 50:
                    continue
                acc, done = _append_doc_lines(chunks, acc, doc, budget_bytes)
                if done:
                    return b"".join(chunks).decode("utf-8", errors="ignore")
    return b"".join(chunks).decode("utf-8", errors="ignore")


def _read_prefix_bytes(path: Path, max_bytes: int) -> str:
    chunks: list[bytes] = []
    acc = 0
    with path.open("rb") as f:
        for line in f:
            if acc + len(line) > max_bytes and acc > 0:
                break
            chunks.append(line)
            acc += len(line)
            if acc >= max_bytes:
                break
    if acc < max_bytes - 100_000:
        raise ValueError(
            f"Local pool {path.name} is undersized: got {acc:,} bytes, need ~{max_bytes:,}"
        )
    return b"".join(chunks).decode("utf-8", errors="ignore")


def _iter_safe_chunks(path: Path, target_bytes: int = 512_000) -> Iterator[str]:
    r"""Yield ~512 KB UTF-8 chunks without splitting words or '\n\n' runs.

    `tokenizers 0.23.3` preserves '\n' on file input, but isolates each line as a
    separate training example; chunking keeps '\n\n' inside the same example so
    `(?:\r?\n){1,2}` learns the 'ĊĊ' merge.
    """
    buf: list[bytes] = []
    size = 0
    prev_was_nl = False
    with path.open("rb") as fh:
        for line in fh:
            is_blank = line in (b"\n", b"\r\n")
            if size >= target_bytes and not prev_was_nl and not is_blank:
                yield b"".join(buf).decode("utf-8", errors="ignore")
                buf = []
                size = 0
            buf.append(line)
            size += len(line)
            prev_was_nl = is_blank
    if buf:
        yield b"".join(buf).decode("utf-8", errors="ignore")


def _write_portable_config(out_dir: Path) -> None:
    """Write a transformers 4.x and 5.x compatible tokenizer_config.json."""
    cfg_path = out_dir / "tokenizer_config.json"
    existing = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
    max_len = existing.get("model_max_length", 1000000000000000019884624838656)
    cfg = {
        "tokenizer_class": "PreTrainedTokenizerFast",
        "bos_token": "<|bos|>",
        "eos_token": "<|endoftext|>",
        "pad_token": "<|pad|>",
        "unk_token": "<|unk|>",
        "additional_special_tokens": SPECIAL_TOKENS[4:],
        "model_max_length": max_len,
        "clean_up_tokenization_spaces": False,
    }
    cfg_path.write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def train(
    out_dir: Path,
    overwrite: bool = False,
    local_pools_dir: Path | None = None,
) -> None:
    """Train in a temp dir, compare against EXPECTED_ARTIFACT_SHA256, and copy only if valid."""
    from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast

    fs = None
    if local_pools_dir is None:
        from huggingface_hub import HfFileSystem

        fs = HfFileSystem()

    actual_bytes: dict[str, int] = {}
    with tempfile.TemporaryDirectory() as stage_root:
        mix_path = Path(stage_root) / "train_mix.txt"
        with mix_path.open("w", encoding="utf-8") as tmp:
            for lang, weight in WEIGHTS.items():
                lang_budget = TOTAL_TRAIN_BYTES * weight
                fw2_budget = round(lang_budget * FW2_FRACTION)
                fwiki_budget = round(lang_budget * FWIKI_FRACTION)

                for prefix, shards, budget in (
                    ("fw2", FW2_TRAIN_SHARDS, fw2_budget),
                    ("fwiki", FWIKI_TRAIN_SHARDS, fwiki_budget),
                ):
                    key = f"{prefix}_{lang}"
                    if local_pools_dir is not None:
                        text = _read_prefix_bytes(local_pools_dir / f"{key}.txt", budget)
                    else:
                        print(f"Streaming [{key}] (~{budget / 1e6:.1f} MB)...", flush=True)
                        text = _stream_parquet_text(fs, shards[lang], budget)
                    tmp.write(text)
                    if not text.endswith("\n"):
                        tmp.write("\n")
                    actual_bytes[key] = len(text.encode("utf-8"))

            seed_block = (" " * WHITESPACE_SEED_SPACES + "\n") * WHITESPACE_SEED_LINES
            tmp.write(seed_block)
            actual_bytes["whitespace_seed_bytes"] = len(seed_block.encode("utf-8"))

        stage_dir = Path(stage_root) / out_dir.name
        stage_dir.mkdir(parents=True, exist_ok=True)
        tok = Tokenizer(models.BPE(unk_token="<|unk|>"))
        tok.pre_tokenizer = pre_tokenizers.Sequence(
            [
                pre_tokenizers.Split(Regex(BPE_PRETOKENIZE_REGEX), behavior="isolated"),
                pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
            ]
        )
        tok.decoder = decoders.ByteLevel()
        trainer = trainers.BpeTrainer(
            vocab_size=VOCAB_SIZE,
            min_frequency=2,
            special_tokens=SPECIAL_TOKENS,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            show_progress=False,
        )
        tok.train_from_iterator(_iter_safe_chunks(mix_path), trainer=trainer)
        mix_path.unlink(missing_ok=True)

        hf_tok = PreTrainedTokenizerFast(
            tokenizer_object=tok,
            unk_token="<|unk|>",
            bos_token="<|bos|>",
            eos_token="<|endoftext|>",
            pad_token="<|pad|>",
            additional_special_tokens=SPECIAL_TOKENS[4:],
        )
        hf_tok.save_pretrained(str(stage_dir))
        _write_portable_config(stage_dir)

        new_sha = sha256_file(stage_dir / "tokenizer.json")
        meta = {
            "id": out_dir.name,
            "algo": "bytelevel_bpe",
            "weights": WEIGHTS,
            "source_fractions": {"fineweb-2": FW2_FRACTION, "finewiki": FWIKI_FRACTION},
            "actual_bytes": actual_bytes,
            "total_bytes": sum(actual_bytes.values()),
            "vocab_size": VOCAB_SIZE,
            "dataset_revisions": {
                "HuggingFaceFW/fineweb-2": FW2_REVISION,
                "HuggingFaceFW/finewiki": FWIKI_REVISION,
            },
            "artifact_sha256": new_sha,
        }
        (stage_dir / "train_meta.json").write_text(
            json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        verify(stage_dir, check_official_sha=False)

        if new_sha != EXPECTED_ARTIFACT_SHA256 and not overwrite:
            raise SystemExit(
                f"ERROR: trained SHA-256 ({new_sha}) does not match official reference "
                f"({EXPECTED_ARTIFACT_SHA256}); leaving {out_dir} untouched. "
                "Use --overwrite to replace intentionally."
            )

        out_dir.mkdir(parents=True, exist_ok=True)
        for fname in ("tokenizer.json", "tokenizer_config.json", "train_meta.json"):
            shutil.copyfile(stage_dir / fname, out_dir / fname)

    verify(out_dir, check_official_sha=not overwrite)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    default_dir = Path(__file__).resolve().parent
    parser.add_argument("--model-dir", type=Path, default=default_dir)
    parser.add_argument(
        "--local-pools-dir",
        type=Path,
        default=None,
        help="Optional local directory containing fw2_{es,ca,gl,eu}.txt and fwiki_*.txt",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow writing model-dir even if SHA-256 differs from official reference",
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--verify", action="store_true", help="Verify checked-in tokenizer")
    group.add_argument("--train", action="store_true", help="Retrain from HF or local pools")
    args = parser.parse_args()
    if args.verify:
        verify(args.model_dir)
    else:
        train(args.model_dir, overwrite=args.overwrite, local_pools_dir=args.local_pools_dir)


if __name__ == "__main__":
    main()
