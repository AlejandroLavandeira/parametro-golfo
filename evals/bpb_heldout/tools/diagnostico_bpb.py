#!/usr/bin/env python3
"""Diagnóstico de BPB por lengua y fuente sobre una ejecución de lm-eval (issue #19).

A partir de la salida de lm-eval con --log_samples (results_*.json + samples_*.jsonl):
  1. Valida la ejecución contra el examen congelado v1.2 (recuentos por lengua,
     prefix_token_id=1, sin --limit/--samples parciales) — endurecido como piden #12/#21.
  2. BPB por lengua (4 valores) y ponderado, cruzado con el results_*.json.
  3. BPB por lengua y source_set (8 valores: boletines_v0 / persus_v1), con bits y
     bytes totales de cada grupo.
  4. Sensibilidad: BPB tras excluir los K textos más largos de cada lengua
     (--orden bytes|tokens); si se pasa --comparar OTRA_EJECUCION, indica si cambia
     el ganador por lengua y en el ponderado.
  5. Concentración de bits en los textos más largos (top-1/5/10 por lengua).
  6. --docs-salida CSV con ID, fuente, bits y bytes por documento (lo que pide #19).

Uso (desde la raíz del repo):
  python evals/bpb_heldout/tools/diagnostico_bpb.py --run resultados/mi_eval --repo . \
      [--comparar resultados/otra_eval] [--orden bytes|tokens] [--excluir-top 5] \
      [--docs-salida docs.csv] [--json salida.json]

Solo biblioteca estándar (+ `tokenizers` si se pide --orden tokens o --repo para tokens).
No modifica nada del repo ni de las ejecuciones.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from contexto_core import (LANGS, PESOS, bpb_por_grupo, cargar_run, esperados_desde_manifiesto,
                           ponderado, validar_run)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="carpeta de salida de lm-eval (con --log_samples)")
    ap.add_argument("--comparar", default=None, help="segunda ejecución para comprobar si cambia el ganador")
    ap.add_argument("--repo", default=None, help="raíz del repo clonado (manifiesto y tokenizador)")
    ap.add_argument("--orden", choices=["bytes", "tokens"], default="bytes",
                    help="criterio de 'textos más largos' para la exclusión (default: bytes)")
    ap.add_argument("--excluir-top", type=int, default=5, help="K textos más largos a excluir por lengua")
    ap.add_argument("--docs-salida", default=None, help="CSV por documento (id, fuente, bits, bytes, ...)")
    ap.add_argument("--json", default=None, help="guardar todos los resultados en JSON")
    ap.add_argument("--sin-validar", action="store_true", help="no fallar por errores de validación (solo avisar)")
    args = ap.parse_args()
    if args.orden == "tokens" and not args.repo:
        ap.error("--orden tokens necesita --repo (para cargar el tokenizador oficial)")

    esperados, version = (None, None)
    tok = None
    byte_len = None
    if args.repo:
        esperados, version = esperados_desde_manifiesto(args.repo)
        if args.orden == "tokens" or args.docs_salida:
            from tokenizers import Tokenizer
            from contexto_core import tabla_bytes_token
            tok = Tokenizer.from_file(str(Path(args.repo) / "tokenizer" / "spanislm-16k-baseline" / "tokenizer.json"))
            byte_len = tabla_bytes_token(tok)

    def enriquecer(run):
        """Añade tokens/ventanas por doc si hay tokenizador."""
        if tok is None:
            return
        from contexto_core import resumen_ventanas
        for d in run["docs"]:
            enc = tok.encode(d["text"])
            d["tokens"] = len(enc.ids)
            d["ventanas"] = resumen_ventanas(d["tokens"])[0]
            d["bytes_tokens"] = sum(byte_len[t] for t in enc.ids)

    run = cargar_run(args.run)
    enriquecer(run)
    errores, avisos = validar_run(run, esperados, version)
    print(f"== Validación de {args.run} ==")
    for e in errores:
        print(f"  ERROR: {e}")
    for a in avisos[:20]:
        print(f"  aviso: {a}")
    if errores and not args.sin_validar:
        print("\nLa ejecución no es válida como puntuación oficial. Corrige o usa --sin-validar para solo diagnosticar.")
        sys.exit(1)
    if not errores:
        print("  OK: recuentos, prefix_token_id y completitud correctos")

    out = {"run": args.run, "validacion": {"errores": errores, "avisos": avisos}}

    # --- 2. BPB por lengua y ponderado, cruzado con results ---
    por_lang = bpb_por_grupo(run["docs"], lambda d: d["lang"])
    bpb_lang = {l: por_lang[l]["bpb"] for l in LANGS if l in por_lang}
    pond = ponderado(bpb_lang) if len(bpb_lang) == 4 else None
    print("\n== BPB por lengua (bits totales / bytes totales) ==")
    print(f"{'lengua':6} {'docs':>5} {'bytes':>10} {'bits':>12} {'BPB':>8} {'BPB results':>12} {'dif':>8}")
    cruz = {}
    for l in LANGS:
        if l not in por_lang:
            continue
        g = por_lang[l]
        ref = run["bpb_results"].get(l)
        dif = (g["bpb"] - ref) if ref is not None else None
        cruz[l] = dif
        print(f"{l:6} {g['n']:5} {g['bytes']:10} {g['bits']:12.1f} {g['bpb']:8.4f} "
              f"{ref if ref is not None else float('nan'):12.4f} {dif if dif is not None else float('nan'):8.5f}")
    if pond is not None:
        print(f"ponderado calculado: {pond:.4f}")
    out["bpb_por_lengua"] = {l: por_lang[l] for l in por_lang}
    out["ponderado"] = pond
    out["cruce_results"] = cruz

    # --- 3. BPB por lengua y source_set (8 valores) ---
    print("\n== BPB por lengua y source_set (issue #19) ==")
    print(f"{'lengua':6} {'source_set':14} {'docs':>5} {'bytes':>10} {'%bytes':>7} {'bits':>12} {'BPB':>8}")
    por_ls = bpb_por_grupo(run["docs"], lambda d: (d["lang"], d["source_set"]))
    tabla_ls = {}
    for l in LANGS:
        tot_b = por_lang.get(l, {}).get("bytes", 0)
        for ss in ("boletines_v0", "persus_v1"):
            g = por_ls.get((l, ss))
            if not g:
                continue
            tabla_ls[f"{l}/{ss}"] = g
            print(f"{l:6} {ss:14} {g['n']:5} {g['bytes']:10} {100*g['bytes']/tot_b:6.2f}% {g['bits']:12.1f} {g['bpb']:8.4f}")
    out["bpb_lengua_source"] = tabla_ls

    # --- 5. concentración de bits ---
    print("\n== Concentración de bits en los textos más largos ==")
    conc = {}
    for l in LANGS:
        ds = sorted([d for d in run["docs"] if d["lang"] == l], key=lambda d: -d["bits"])
        tot = sum(d["bits"] for d in ds)
        if not tot:
            continue
        conc[l] = {f"top{k}": 100 * sum(d["bits"] for d in ds[:k]) / tot for k in (1, 5, 10)}
        print(f"{l:6} top1={conc[l]['top1']:5.2f}% top5={conc[l]['top5']:5.2f}% top10={conc[l]['top10']:5.2f}% de los bits")
    out["concentracion_bits"] = conc

    # --- 4. sensibilidad a los K textos más largos ---
    def bpb_sin_top(run_, k, orden):
        docs = []
        for l in LANGS:
            ds = [d for d in run_["docs"] if d["lang"] == l]
            clave = (lambda d: d["bytes"]) if orden == "bytes" else (lambda d: d.get("tokens", 0))
            ds.sort(key=clave, reverse=True)
            excluidos = {d["id"] for d in ds[:k]}
            docs.extend(d for d in ds if d["id"] not in excluidos)
        g = bpb_por_grupo(docs, lambda d: d["lang"])
        return {l: g[l]["bpb"] for l in LANGS if l in g}, docs

    k = args.excluir_top
    bpb_rec, _ = bpb_sin_top(run, k, args.orden)
    pond_rec = ponderado(bpb_rec) if len(bpb_rec) == 4 else None
    print(f"\n== Sensibilidad: excluyendo los {k} textos más largos por lengua (orden: {args.orden}) ==")
    print(f"{'lengua':6} {'BPB completo':>12} {'BPB sin top-K':>14} {'delta':>9}")
    sens = {}
    for l in LANGS:
        if l in bpb_lang and l in bpb_rec:
            sens[l] = {"completo": bpb_lang[l], "sin_top": bpb_rec[l], "delta": bpb_rec[l] - bpb_lang[l]}
            print(f"{l:6} {bpb_lang[l]:12.4f} {bpb_rec[l]:14.4f} {bpb_rec[l]-bpb_lang[l]:+9.4f}")
    if pond is not None and pond_rec is not None:
        print(f"ponderado: {pond:.4f} -> {pond_rec:.4f} (delta {pond_rec-pond:+.4f})")
    out["sensibilidad"] = {"k": k, "orden": args.orden, "por_lengua": sens,
                           "ponderado_completo": pond, "ponderado_sin_top": pond_rec}

    # --- comparar con otra ejecución: ¿cambia el ganador? ---
    if args.comparar:
        run_b = cargar_run(args.comparar)
        enriquecer(run_b)
        err_b, avi_b = validar_run(run_b, esperados, version)
        if err_b:
            print(f"\nAVISO: la ejecución comparar tiene errores de validación: {err_b}")
        gb = bpb_por_grupo(run_b["docs"], lambda d: d["lang"])
        bpb_b = {l: gb[l]["bpb"] for l in LANGS if l in gb}
        bpb_b_rec, _ = bpb_sin_top(run_b, k, args.orden)
        print(f"\n== Comparación A={args.run} vs B={args.comparar} ==")
        print(f"{'lengua':6} {'BPB_A':>8} {'BPB_B':>8} {'gana':>6} {'gana sin top-K':>15}")
        cmp_out = {}
        for l in LANGS:
            if l in bpb_lang and l in bpb_b:
                gana = "A" if bpb_lang[l] < bpb_b[l] else ("B" if bpb_b[l] < bpb_lang[l] else "empate")
                gana_rec = "A" if bpb_rec.get(l, 9e9) < bpb_b_rec.get(l, 9e9) else ("B" if bpb_b_rec.get(l, 9e9) < bpb_rec.get(l, 9e9) else "empate")
                cmp_out[l] = {"bpb_a": bpb_lang[l], "bpb_b": bpb_b[l], "gana": gana, "gana_sin_top": gana_rec}
                print(f"{l:6} {bpb_lang[l]:8.4f} {bpb_b[l]:8.4f} {gana:>6} {gana_rec:>15}")
        pa = ponderado(bpb_lang) if len(bpb_lang) == 4 else None
        pb = ponderado(bpb_b) if len(bpb_b) == 4 else None
        pra = ponderado(bpb_rec) if len(bpb_rec) == 4 else None
        prb = ponderado(bpb_b_rec) if len(bpb_b_rec) == 4 else None
        if None not in (pa, pb, pra, prb):
            gana_p = "A" if pa < pb else "B"
            gana_pr = "A" if pra < prb else "B"
            print(f"ponderado: A={pa:.4f} B={pb:.4f} -> gana {gana_p}; sin top-K: A={pra:.4f} B={prb:.4f} -> gana {gana_pr}")
            print(f"¿cambia el ganador del ponderado al excluir los top-{k}? {'SÍ' if gana_p != gana_pr else 'no'}")
            cmp_out["ponderado"] = {"a": pa, "b": pb, "gana": gana_p, "a_sin_top": pra, "b_sin_top": prb,
                                    "gana_sin_top": gana_pr, "cambia_ganador": gana_p != gana_pr}
        out["comparacion"] = cmp_out

    # --- 6. CSV por documento ---
    if args.docs_salida:
        campos = ["lang", "id", "source_set", "domain", "source", "bytes", "tokens", "ventanas",
                  "ll_nats", "bits", "bpb_doc", "title"]
        with open(args.docs_salida, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=campos, extrasaction="ignore")
            w.writeheader()
            for d in sorted(run["docs"], key=lambda d: (d["lang"], d["id"] or "")):
                w.writerow(d)
        print(f"\nCSV por documento guardado en {args.docs_salida} ({len(run['docs'])} filas)")

    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=1, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
        print(f"JSON guardado en {args.json}")


if __name__ == "__main__":
    main()
