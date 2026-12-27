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
"""Standalone trainer and verifier for the SpaniSLM 16k ByteLevel BPE tokenizer."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import tempfile
from pathlib import Path

VOCAB_SIZE = 16_384
TOTAL_TRAIN_BYTES = 50_000_000
WHITESPACE_SEED_LINES = 256
WHITESPACE_SEED_SPACES = 64

# Independent reference SHA-256 of the official tokenizer.json checked into this PR.
EXPECTED_ARTIFACT_SHA256 = "9d9d4ca7076c3a70446a74568046fb4568e133bca7f04f0b8712092374120da8"

BPE_PRETOKENIZE_REGEX = r"\r?\n| {2,}| ?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+|\s+"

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

WEIGHTS = {"es": 0.45, "ca": 0.15, "gl": 0.15, "eu": 0.15, "code_en": 0.10}

FW2_REVISION = "af9c13333eb981300149d5ca60a8e9d659b276b9"
CODE_STACK_REVISION = "e782ebf35c7e4cafccb08ca680b0a76706533067"

FW2_TRAIN_SHARDS = {
    "es": f"datasets/HuggingFaceFW/fineweb-2@{FW2_REVISION}/data/spa_Latn/train/000_00000.parquet",
    "ca": f"datasets/HuggingFaceFW/fineweb-2@{FW2_REVISION}/data/cat_Latn/train/000_00000.parquet",
    "gl": f"datasets/HuggingFaceFW/fineweb-2@{FW2_REVISION}/data/glg_Latn/train/000_00000.parquet",
    "eu": f"datasets/HuggingFaceFW/fineweb-2@{FW2_REVISION}/data/eus_Latn/train/000_00000.parquet",
}
CODE_STACK_PATH = f"datasets/bigcode/the-stack-smol-xl@{CODE_STACK_REVISION}/data/python/data.json"
CODE_PERMISSIVE_LICENSES = frozenset({"MIT", "Apache-2.0", "BSD-3-Clause", "BSD-2-Clause", "ISC"})
CODE_EXCLUDED_PATH_PARTS = (
    "site-packages",
    "dist-packages",
    "/venv/",
    "venv/",
    "/env/",
    "env/",
    ".venv",
    "node_modules",
)
CODE_EXCLUDED_NOTICE_TERMS = (
    "gnu general public",
    "gnu lesser general public",
    "agpl",
    "lgpl",
    "gpl-",
    "creative commons",
    "cc-by-nc",
    "by-nc",
    "llvm-exception",
)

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
    """Verify SHA-256, portable config, vocab, specials, space merges, punct, and round-trip."""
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

    for n_spaces in (2, 4, 8, 12, 16, 24, 32, 64):
        ids = tok.encode(" " * n_spaces, add_special_tokens=False)
        assert len(ids) == 1, f"Expected 1 token for {n_spaces} spaces, got {len(ids)}"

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


def _stream_fw2(fs, shard_path: str, budget_bytes: int) -> str:
    import pyarrow.parquet as pq

    chunks: list[bytes] = []
    acc = 0
    with fs.open(shard_path, "rb") as remote_f:
        pf = pq.ParquetFile(remote_f)
        for rg_idx in range(pf.num_row_groups):
            for raw in pf.read_row_group(rg_idx, columns=["text"])["text"].to_pylist():
                if not raw:
                    continue
                doc = str(raw).replace("\x00", "").strip()
                if len(doc) < 50:
                    continue
                acc, done = _append_doc_lines(chunks, acc, doc, budget_bytes)
                if done:
                    return b"".join(chunks).decode("utf-8", errors="ignore")
    return b"".join(chunks).decode("utf-8", errors="ignore")


def _is_clean_permissive_code(obj: dict, doc: str) -> bool:
    lics = obj.get("max_stars_repo_licenses") or []
    if not lics or not all(lic in CODE_PERMISSIVE_LICENSES for lic in lics):
        return False
    path_lower = str(obj.get("max_stars_repo_path") or "").lower()
    if any(part in path_lower for part in CODE_EXCLUDED_PATH_PARTS):
        return False
    doc_lower = doc.lower()
    return not any(term in doc_lower for term in CODE_EXCLUDED_NOTICE_TERMS)


def _stream_permissive_python(fs, budget_bytes: int) -> str:
    chunks: list[bytes] = []
    acc = 0
    with fs.open(CODE_STACK_PATH, "rb") as remote_f:
        for raw_line in remote_f:
            obj = json.loads(raw_line)
            doc = str(obj.get("content") or "").replace("\x00", "").strip()
            if len(doc) < 50 or not _is_clean_permissive_code(obj, doc):
                continue
            acc, done = _append_doc_lines(chunks, acc, doc, budget_bytes)
            if done:
                break
    return b"".join(chunks).decode("utf-8", errors="ignore")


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


def train(out_dir: Path, overwrite: bool = False) -> None:
    """Train in a temp dir, compare against EXPECTED_ARTIFACT_SHA256, and copy only if valid."""
    from huggingface_hub import HfFileSystem
    from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast

    fs = HfFileSystem()
    actual_bytes: dict[str, int] = {}
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", suffix=".txt", delete=False) as tmp:
        mix_path = Path(tmp.name)
        for pool, weight in WEIGHTS.items():
            budget = round(TOTAL_TRAIN_BYTES * weight)
            print(f"Streaming [{pool}] (~{budget / 1e6:.1f} MB)...", flush=True)
            if pool == "code_en":
                text = _stream_permissive_python(fs, budget)
            else:
                text = _stream_fw2(fs, FW2_TRAIN_SHARDS[pool], budget)
            tmp.write(text)
            if not text.endswith("\n"):
                tmp.write("\n")
            actual_bytes[pool] = len(text.encode("utf-8"))
        seed_block = (" " * WHITESPACE_SEED_SPACES + "\n") * WHITESPACE_SEED_LINES
        tmp.write(seed_block)
        actual_bytes["whitespace_seed_bytes"] = len(seed_block.encode("utf-8"))

    with tempfile.TemporaryDirectory() as stage_root:
        stage_dir = Path(stage_root) / out_dir.name
        stage_dir.mkdir(parents=True, exist_ok=True)
        try:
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
            tok.train([str(mix_path)], trainer=trainer)
        finally:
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
            "actual_bytes": actual_bytes,
            "total_bytes": sum(actual_bytes.values()),
            "vocab_size": VOCAB_SIZE,
            "dataset_revisions": {
                "HuggingFaceFW/fineweb-2": FW2_REVISION,
                "bigcode/the-stack-smol-xl": CODE_STACK_REVISION,
            },
            "artifact_sha256": new_sha,
        }
        (stage_dir / "train_meta.json").write_text(
            json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        verify(stage_dir, check_official_sha=False)

        if out_dir.exists() and new_sha != EXPECTED_ARTIFACT_SHA256 and not overwrite:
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
    default_dir = Path(__file__).resolve().parent / "spanislm-16k-bpe-code10"
    parser.add_argument("--model-dir", type=Path, default=default_dir)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow replacing an existing model-dir even if SHA-256 differs from official",
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--verify", action="store_true", help="Verify checked-in tokenizer")
    group.add_argument("--train", action="store_true", help="Retrain from HF sources")
    args = parser.parse_args()
    if args.verify:
        verify(args.model_dir)
    else:
        train(args.model_dir, overwrite=args.overwrite)


if __name__ == "__main__":
    main()
