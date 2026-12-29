#!/usr/bin/env python3
"""Analiza el examen held-out BPB v1.2 del repo parametro-golfo.

Calcula, con scripts propios sobre los jsonl congelados:
  - documentos y bytes por lengua y por source_set (boletines_v0 / persus_v1)
  - longitudes en bytes y en tokens (tokenizer oficial spanislm-16k-baseline)
  - concentracion de bytes/tokens en los textos mas largos de cada lengua
  - cuantos documentos exceden 1.000 tokens y cuantas ventanas de eval
    genera cada uno (replica del ventaneo de lm-eval 0.4.13 loglikelihood_rolling
    con max_seq_len=1000, context_len=1, prefix_token_id=1)
  - fraccion de tokens que caen en ventanas posteriores a la primera
    (los unicos que podrian beneficiarse de contexto > 1.000 tokens)
  - verificacion de los numeros del issue #19 (peso de Wikipedia y top-5 de gallego)

Uso (desde la raíz del repo):
  python evals/bpb_heldout/tools/analizar_examen.py --repo . [--json salida.json]

Solo necesita la biblioteca estandar + `tokenizers`.
No modifica nada del repo.
"""
import argparse
import json
import math
import unicodedata
from collections import Counter
from pathlib import Path

from tokenizers import Tokenizer

LANGS = ["es", "ca", "gl", "eu"]
PESOS = {"es": 0.4, "ca": 0.2, "gl": 0.2, "eu": 0.2}
CTX = 1000  # max_position_embeddings del baseline; tamano de ventana de lm-eval


def n_ventanas_lm_eval(n_tokens, max_seq_len=CTX, context_len=1):
    """Replica exacta de get_rolling_token_windows + make_disjoint_window de
    lm-eval 0.4.13 (lm_eval/utils.py) para loglikelihood_rolling.

    Devuelve (n_ventanas, [ (ctx_len, pred_len), ... ]) por ventana.
    """
    if n_tokens == 0:
        return 0, []
    pred_len = max_seq_len - context_len + 1
    windows = []
    predicted = 0
    first_seq_len = min(max_seq_len, n_tokens)
    # primera ventana: input = [prefix] + tokens[:first_seq_len-1]; tras make_disjoint_window
    # el contexto queda en [prefix] (1 token) y se predicen first_seq_len tokens
    windows.append((1, first_seq_len))
    predicted += first_seq_len
    while predicted < n_tokens:
        window_pred_len = min(n_tokens - predicted, pred_len)
        window_end = predicted + window_pred_len
        # contexto crudo: token_list[window_end-max_seq_len-1 : window_end-1]
        raw_ctx_len = min(max_seq_len, window_end - 1)
        # make_disjoint_window: a[:len(a)-(len(b)-1)]
        ctx_len = raw_ctx_len - (window_pred_len - 1)
        windows.append((ctx_len, window_pred_len))
        predicted += window_pred_len
    return len(windows), windows


def percentiles(xs, ps=(0.5, 0.9, 0.95, 0.99)):
    xs = sorted(xs)
    if not xs:
        return {}
    out = {}
    for p in ps:
        k = (len(xs) - 1) * p
        f = math.floor(k)
        c = math.ceil(k)
        out[f"p{int(p*100)}"] = xs[f] if f == c else xs[f] + (xs[c] - xs[f]) * (k - f)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True, help="raiz del repo clonado")
    ap.add_argument("--json", type=Path, default=None, help="donde guardar el JSON de resultados")
    args = ap.parse_args()

    data = args.repo / "evals" / "bpb_heldout" / "data"
    tok = Tokenizer.from_file(str(args.repo / "tokenizer" / "spanislm-16k-baseline" / "tokenizer.json"))

    docs = []
    for lang in LANGS:
        path = data / f"bpb_{lang}.jsonl"
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            d = json.loads(line)
            text = d["text"]
            b = len(text.encode("utf-8"))
            n_tok = len(tok.encode(text).ids)
            nw, wins = n_ventanas_lm_eval(n_tok)
            docs.append({
                "id": d["id"], "lang": lang, "domain": d.get("domain"),
                "source": d.get("source"), "source_set": d.get("source_set"),
                "title": d.get("title", ""),
                "bytes_field": d.get("bytes"), "bytes": b,
                "bytes_ok": (d.get("bytes") == b),
                "nfc": (text == unicodedata.normalize("NFC", text)),
                "tokens": n_tok, "ventanas": nw,
                "window_detail": wins,
                "tokens_en_ventanas_posteriores": sum(p for _, p in wins[1:]),
            })

    res = {"n_docs_total": len(docs), "por_lengua": {}, "issues19": {}}

    for lang in LANGS:
        ds = [d for d in docs if d["lang"] == lang]
        tot_bytes = sum(d["bytes"] for d in ds)
        tot_tokens = sum(d["tokens"] for d in ds)
        tot_wins = sum(d["ventanas"] for d in ds)
        por_ss = {}
        for ss in sorted({d["source_set"] for d in ds}):
            sub = [d for d in ds if d["source_set"] == ss]
            por_ss[ss] = {
                "n_docs": len(sub),
                "bytes": sum(d["bytes"] for d in sub),
                "tokens": sum(d["tokens"] for d in sub),
                "ventanas": sum(d["ventanas"] for d in sub),
                "bytes_pct": 100 * sum(d["bytes"] for d in sub) / tot_bytes,
            }
        por_domain = {}
        for dom in sorted({d["domain"] for d in ds}):
            sub = [d for d in ds if d["domain"] == dom]
            por_domain[dom] = {"n_docs": len(sub), "bytes": sum(d["bytes"] for d in sub)}

        by_bytes = sorted(ds, key=lambda d: -d["bytes"])
        by_tokens = sorted(ds, key=lambda d: -d["tokens"])
        conc = {}
        for k in (1, 5, 10, 20):
            conc[f"top{k}_bytes_pct"] = 100 * sum(d["bytes"] for d in by_bytes[:k]) / tot_bytes
            conc[f"top{k}_tokens_pct"] = 100 * sum(d["tokens"] for d in by_tokens[:k]) / tot_tokens

        largos = [d for d in ds if d["tokens"] > CTX]

        # Distribucion de la posicion dentro de ventana y del contexto efectivo
        # (tokens de contexto con los que se predice cada token) en lm-eval 0.4.13:
        # ventana 0: ctx=[prefix] (1 token); ventanas completas: ctx=1 token;
        # ultima parcial de p tokens: ctx=1001-p. Contexto efectivo de la posicion
        # j dentro de la ventana = ctx_len + j (max 1000).
        pos_j_hist = Counter()
        ctx_eff_hist = Counter()
        tipos_ventana = Counter()
        for d in ds:
            for wi, (ctx_len, pred_len) in enumerate(d["window_detail"]):
                if wi == 0:
                    tipos_ventana["primera_ctx_prefix"] += 1
                elif ctx_len <= 1:
                    tipos_ventana["completa_ctx_1token"] += 1
                else:
                    tipos_ventana["ultima_parcial"] += 1
                for j in range(pred_len):
                    pos_j_hist[min(j // 100, 9)] += 1
                    ctx_eff_hist[min((ctx_len + j - 1) // 100, 9)] += 1
        res["por_lengua"][lang] = {
            "n_docs": len(ds),
            "bytes": tot_bytes,
            "tokens": tot_tokens,
            "bytes_por_token": tot_bytes / tot_tokens,
            "ventanas_totales": tot_wins,
            "por_source_set": por_ss,
            "por_domain": por_domain,
            "bytes_stats": {"media": tot_bytes / len(ds), "max": by_bytes[0]["bytes"], **percentiles([d["bytes"] for d in ds])},
            "tokens_stats": {"media": tot_tokens / len(ds), "max": by_tokens[0]["tokens"], **percentiles([d["tokens"] for d in ds])},
            "concentracion": conc,
            "top5_por_bytes": [{"id": d["id"], "bytes": d["bytes"], "tokens": d["tokens"], "source_set": d["source_set"], "title": d["title"][:80]} for d in by_bytes[:5]],
            "docs_mas_1000_tokens": {
                "n": len(largos),
                "pct_docs": 100 * len(largos) / len(ds),
                "bytes": sum(d["bytes"] for d in largos),
                "pct_bytes": 100 * sum(d["bytes"] for d in largos) / tot_bytes,
                "tokens": sum(d["tokens"] for d in largos),
                "pct_tokens": 100 * sum(d["tokens"] for d in largos) / tot_tokens,
                "ventanas": sum(d["ventanas"] for d in largos),
            },
            "tokens_en_ventanas_posteriores": sum(d["tokens_en_ventanas_posteriores"] for d in ds),
            "pct_tokens_en_ventanas_posteriores": 100 * sum(d["tokens_en_ventanas_posteriores"] for d in ds) / tot_tokens,
            "hist_tokens": dict(Counter(
                "<=1000" if d["tokens"] <= 1000 else
                "1001-2000" if d["tokens"] <= 2000 else
                "2001-3000" if d["tokens"] <= 3000 else
                "3001-5000" if d["tokens"] <= 5000 else ">5000"
                for d in ds)),
            "ventanas_por_doc": dict(Counter(d["ventanas"] for d in ds)),
            "tipos_ventana": dict(tipos_ventana),
            "pos_dentro_ventana_hist": {f"{k*100}-{(k+1)*100-1}": pos_j_hist.get(k, 0) for k in range(10)},
            "contexto_efectivo_hist": {f"{k*100+1}-{(k+1)*100}": ctx_eff_hist.get(k, 0) for k in range(10)},
            "bytes_field_ok": all(d["bytes_ok"] for d in ds),
            "todo_nfc": all(d["nfc"] for d in ds),
        }

    # --- Verificacion de los numeros del issue #19 ---
    # Interpretacion A: suma sobre lenguas de w_L * (bytes_wiki_L / bytes_L)
    # (peso de Wikipedia en el BPB ponderado suponiendo BPB uniforme por byte)
    pesa_wiki_A = sum(PESOS[l] * res["por_lengua"][l]["por_source_set"].get("persus_v1", {}).get("bytes_pct", 0) / 100 for l in LANGS)
    # Interpretacion B: bytes wiki / bytes totales de todo el examen
    wiki_bytes = sum(res["por_lengua"][l]["por_source_set"].get("persus_v1", {}).get("bytes", 0) for l in LANGS)
    tot_bytes_all = sum(res["por_lengua"][l]["bytes"] for l in LANGS)
    pesa_wiki_B = wiki_bytes / tot_bytes_all
    # Interpretacion C: peso por tokens (misma formula que A pero con tokens)
    pesa_wiki_C = sum(PESOS[l] * res["por_lengua"][l]["por_source_set"].get("persus_v1", {}).get("tokens", 0) / res["por_lengua"][l]["tokens"] for l in LANGS)

    gl = res["por_lengua"]["gl"]
    res["issues19"] = {
        "wikipedia_peso_A_bytes_ponderado": pesa_wiki_A,
        "wikipedia_peso_B_bytes_brutos": pesa_wiki_B,
        "wikipedia_peso_C_tokens_ponderado": pesa_wiki_C,
        "gl_top5_bytes_pct": gl["concentracion"]["top5_bytes_pct"],
        "gl_top5_tokens_pct": gl["concentracion"]["top5_tokens_pct"],
        "boletines_peso_A": sum(PESOS[l] * res["por_lengua"][l]["por_source_set"].get("boletines_v0", {}).get("bytes_pct", 0) / 100 for l in LANGS),
    }

    # totales globales
    res["totales"] = {
        "docs": len(docs),
        "bytes": sum(d["bytes"] for d in docs),
        "tokens": sum(d["tokens"] for d in docs),
        "ventanas": sum(d["ventanas"] for d in docs),
        "docs_mas_1000_tokens": sum(1 for d in docs if d["tokens"] > CTX),
        "tokens_en_ventanas_posteriores": sum(d["tokens_en_ventanas_posteriores"] for d in docs),
    }
    res["totales"]["pct_tokens_en_ventanas_posteriores"] = 100 * res["totales"]["tokens_en_ventanas_posteriores"] / res["totales"]["tokens"]

    # --- salida por pantalla ---
    print(f"Documentos totales: {res['n_docs_total']}")
    print(f"{'lengua':6} {'docs':>5} {'bytes':>10} {'tokens':>9} {'B/tok':>6} {'ventanas':>8} {'>1000tok':>9} {'%tok post':>9}")
    for lang in LANGS:
        r = res["por_lengua"][lang]
        print(f"{lang:6} {r['n_docs']:5} {r['bytes']:10} {r['tokens']:9} {r['bytes_por_token']:6.3f} "
              f"{r['ventanas_totales']:8} {r['docs_mas_1000_tokens']['n']:9} {r['pct_tokens_en_ventanas_posteriores']:8.2f}%")
    t = res["totales"]
    print(f"{'TOTAL':6} {t['docs']:5} {t['bytes']:10} {t['tokens']:9} {'':6} {t['ventanas']:8} {t['docs_mas_1000_tokens']:9} {t['pct_tokens_en_ventanas_posteriores']:8.2f}%")
    print()
    for lang in LANGS:
        r = res["por_lengua"][lang]
        print(f"== {lang} == docs={r['n_docs']} bytes={r['bytes']} tokens={r['tokens']}")
        for ss, v in r["por_source_set"].items():
            print(f"   {ss:14} docs={v['n_docs']:4} bytes={v['bytes']:9} ({v['bytes_pct']:5.2f}%) tokens={v['tokens']:8} ventanas={v['ventanas']}")
        c = r["concentracion"]
        print(f"   concentracion bytes: top1={c['top1_bytes_pct']:.2f}% top5={c['top5_bytes_pct']:.2f}% top10={c['top10_bytes_pct']:.2f}% top20={c['top20_bytes_pct']:.2f}%")
        print(f"   concentracion tokens: top1={c['top1_tokens_pct']:.2f}% top5={c['top5_tokens_pct']:.2f}% top10={c['top10_tokens_pct']:.2f}% top20={c['top20_tokens_pct']:.2f}%")
        print(f"   tokens: media={r['tokens_stats']['media']:.0f} p50={r['tokens_stats']['p50']:.0f} p90={r['tokens_stats']['p90']:.0f} p99={r['tokens_stats']['p99']:.0f} max={r['tokens_stats']['max']}")
        print(f"   docs>1000 tokens: {r['docs_mas_1000_tokens']['n']} ({r['docs_mas_1000_tokens']['pct_docs']:.1f}% docs, {r['docs_mas_1000_tokens']['pct_bytes']:.1f}% bytes, {r['docs_mas_1000_tokens']['pct_tokens']:.1f}% tokens)")
        print(f"   hist tokens: {r['hist_tokens']}")
        print(f"   ventanas/doc: {dict(sorted(r['ventanas_por_doc'].items()))}")
        print(f"   tipos de ventana: {r['tipos_ventana']}")
        print(f"   pos dentro de ventana (tokens): {r['pos_dentro_ventana_hist']}")
        print(f"   contexto efectivo (tokens): {r['contexto_efectivo_hist']}")
        print(f"   bytes_field_ok={r['bytes_field_ok']} todo_nfc={r['todo_nfc']}")
    print()
    i19 = res["issues19"]
    print("== Issue #19 ==")
    print(f"   Wikipedia peso (A: bytes ponderados por lengua): {100*i19['wikipedia_peso_A_bytes_ponderado']:.2f}%")
    print(f"   Wikipedia peso (B: bytes brutos globales):      {100*i19['wikipedia_peso_B_bytes_brutos']:.2f}%")
    print(f"   Wikipedia peso (C: tokens ponderados):          {100*i19['wikipedia_peso_C_tokens_ponderado']:.2f}%")
    print(f"   Boletines peso (A):                             {100*i19['boletines_peso_A']:.2f}%")
    print(f"   GL top-5 bytes: {i19['gl_top5_bytes_pct']:.2f}%   GL top-5 tokens: {i19['gl_top5_tokens_pct']:.2f}%")

    if args.json:
        args.json.write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"\nJSON guardado en {args.json}")


if __name__ == "__main__":
    main()
