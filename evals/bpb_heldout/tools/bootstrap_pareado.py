#!/usr/bin/env python3
"""Intervalos de confianza con bootstrap EMPAREJADO por lengua y fuente (issue #19).

Compara dos ejecuciones de lm-eval (p. ej. baseline vs variante) documento a documento:
  - Emparejamiento: los documentos se cruzan por (lengua, id); en cada réplica se
    remuestrea con reemplazo DENTRO de cada estrato (lengua, source_set) usando los
    MISMOS índices para ambos modelos (bootstrap pareado).
  - En cada réplica el BPB de un grupo es bits totales / bytes totales (no la media
    de BPB por documento), como pide el issue #19 y como hace lm-eval.
  - Se informa del delta (A - B) por lengua, por (lengua, source_set) y del
    ponderado 0,4/0,2/0,2/0,2, con IC del 95 % por percentiles y la fracción de
    réplicas en las que A es peor (delta > 0).
  - Con una sola ejecución (--run-a sin --run-b) da ICs del BPB de cada lengua y
    del ponderado.

Uso (desde la raíz del repo):
  python evals/bpb_heldout/tools/bootstrap_pareado.py --run-a resultados/base --run-b resultados/variante \
      --repo . [--replicates 5000] [--seed 20261228] [--json out.json]

Solo biblioteca estándar. Semilla fijada para reproducibilidad.
"""
import argparse
import json
import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from contexto_core import LANGS, PESOS, cargar_run, esperados_desde_manifiesto, ponderado, validar_run


def percentil(xs, p):
    xs = sorted(xs)
    k = (len(xs) - 1) * p
    f = math.floor(k)
    c = math.ceil(k)
    return xs[f] if f == c else xs[f] + (xs[c] - xs[f]) * (k - f)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-a", required=True, help="ejecución A (referencia, p. ej. baseline)")
    ap.add_argument("--run-b", default=None, help="ejecución B (variante); si falta, ICs de una sola ejecución")
    ap.add_argument("--repo", default=None, help="raíz del repo (validación contra el manifiesto)")
    ap.add_argument("--replicates", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=20261228)
    ap.add_argument("--json", default=None)
    ap.add_argument("--sin-validar", action="store_true")
    args = ap.parse_args()

    esperados, version = esperados_desde_manifiesto(args.repo) if args.repo else (None, None)
    run_a = cargar_run(args.run_a)
    ea, aa = validar_run(run_a, esperados, version)
    if ea and not args.sin_validar:
        print("ERRORES en --run-a:", *ea, sep="\n  ")
        sys.exit(1)

    docs_a = {(d["lang"], d["id"]): d for d in run_a["docs"]}
    run_b = None
    docs_b = {}
    if args.run_b:
        run_b = cargar_run(args.run_b)
        eb, ab = validar_run(run_b, esperados, version)
        if eb and not args.sin_validar:
            print("ERRORES en --run-b:", *eb, sep="\n  ")
            sys.exit(1)
        docs_b = {(d["lang"], d["id"]): d for d in run_b["docs"]}
        faltan_b = set(docs_a) - set(docs_b)
        faltan_a = set(docs_b) - set(docs_a)
        if faltan_b or faltan_a:
            print(f"ERROR: documentos sin pareja: solo en A={len(faltan_a)}, solo en B={len(faltan_b)}")
            sys.exit(1)

    # estratos (lengua, source_set) con docs ordenados por id (determinista)
    estratos = {}
    for key in sorted(docs_a):
        d = docs_a[key]
        est = (d["lang"], d["source_set"])
        estratos.setdefault(est, []).append(key)

    # arrays alineados por estrato
    datos = {}
    for est, keys in estratos.items():
        a_bits = [docs_a[k]["bits"] for k in keys]
        a_bytes = [docs_a[k]["bytes"] for k in keys]
        if run_b:
            b_bits = [docs_b[k]["bits"] for k in keys]
            b_bytes = [docs_b[k]["bytes"] for k in keys]
        else:
            b_bits = b_bytes = None
        datos[est] = (keys, a_bits, a_bytes, b_bits, b_bytes)

    def bpb_grupo(tb, tby):
        """BPB de un grupo a partir de bits y bytes YA sumados."""
        return tb / tby if tby else float("nan")

    # estimaciones puntuales
    def sumar(datos_, idx_por_est, cual):
        """cual='a' o 'b'; devuelve dict est -> (bits, bytes) con los índices remuestreados."""
        out = {}
        for est, (keys, a_bits, a_bytes, b_bits, b_bytes) in datos_.items():
            bits = a_bits if cual == "a" else b_bits
            byts = a_bytes if cual == "a" else b_bytes
            idx = idx_por_est[est]
            out[est] = (sum(bits[i] for i in idx), sum(byts[i] for i in idx))
        return out

    idx_full = {est: list(range(len(keys))) for est, (keys, *_) in datos.items()}
    sa = sumar(datos, idx_full, "a")

    def bpb_langs_de(s):
        por_lang = {}
        for l in LANGS:
            tb = sum(v[0] for e, v in s.items() if e[0] == l)
            tby = sum(v[1] for e, v in s.items() if e[0] == l)
            if tby:
                por_lang[l] = tb / tby
        return por_lang

    bpb_a_lang = bpb_langs_de(sa)
    pond_a = ponderado(bpb_a_lang) if len(bpb_a_lang) == 4 else None
    if run_b:
        sb = sumar(datos, idx_full, "b")
        bpb_b_lang = bpb_langs_de(sb)
        pond_b = ponderado(bpb_b_lang) if len(bpb_b_lang) == 4 else None
    else:
        bpb_b_lang, pond_b = None, None

    print("== Estimaciones puntuales ==")
    print(f"{'grupo':22} {'BPB_A':>9}" + (f" {'BPB_B':>9} {'delta A-B':>10}" if run_b else ""))
    punto = {}
    for l in LANGS:
        if l in bpb_a_lang:
            linea = f"{l:22} {bpb_a_lang[l]:9.4f}"
            punto[l] = {"a": bpb_a_lang[l]}
            if run_b:
                d = bpb_a_lang[l] - bpb_b_lang[l]
                punto[l]["b"] = bpb_b_lang[l]
                punto[l]["delta"] = d
                linea += f" {bpb_b_lang[l]:9.4f} {d:+10.4f}"
            print(linea)
    for est in sorted(datos):
        l, ss = est
        va = bpb_grupo(*sa[est])
        linea = f"{l+'/'+str(ss):22} {va:9.4f}"
        punto[f"{l}/{ss}"] = {"a": va}
        if run_b:
            vb = bpb_grupo(*sb[est])
            punto[f"{l}/{ss}"]["b"] = vb
            punto[f"{l}/{ss}"]["delta"] = va - vb
            linea += f" {vb:9.4f} {va-vb:+10.4f}"
        print(linea)
    if pond_a is not None:
        linea = f"{'ponderado':22} {pond_a:9.4f}"
        punto["ponderado"] = {"a": pond_a}
        if run_b:
            punto["ponderado"]["b"] = pond_b
            punto["ponderado"]["delta"] = pond_a - pond_b
            linea += f" {pond_b:9.4f} {pond_a-pond_b:+10.4f}"
        print(linea)

    # bootstrap
    rng = random.Random(args.seed)
    R = args.replicates
    muestras = {l: [] for l in LANGS}
    muestras_est = {est: [] for est in datos}
    muestras_pond = []
    deltas_lang = {l: [] for l in LANGS}
    deltas_est = {est: [] for est in datos}
    deltas_pond = []
    for r in range(R):
        idx = {est: [rng.randrange(len(keys)) for _ in keys] for est, (keys, *_) in datos.items()}
        sa_r = sumar(datos, idx, "a")
        la = bpb_langs_de(sa_r)
        for l in LANGS:
            if l in la:
                muestras[l].append(la[l])
        for est in datos:
            muestras_est[est].append(bpb_grupo(*sa_r[est]))
        pa = ponderado(la) if len(la) == 4 else None
        if pa is not None:
            muestras_pond.append(pa)
        if run_b:
            sb_r = sumar(datos, idx, "b")  # MISMOS índices: bootstrap pareado
            lb = bpb_langs_de(sb_r)
            for l in LANGS:
                if l in la and l in lb:
                    deltas_lang[l].append(la[l] - lb[l])
            for est in datos:
                deltas_est[est].append(bpb_grupo(*sa_r[est]) - bpb_grupo(*sb_r[est]))
            pb = ponderado(lb) if len(lb) == 4 else None
            if pa is not None and pb is not None:
                deltas_pond.append(pa - pb)

    def informe(nombre, xs, punto_delta=None):
        if not xs:
            return None
        lo, hi = percentil(xs, 0.025), percentil(xs, 0.975)
        p_pos = sum(1 for x in xs if x > 0) / len(xs)
        return {"n": len(xs), "media": sum(xs) / len(xs), "ic95": [lo, hi], "p_delta_positivo": p_pos,
                "punto": punto_delta}

    print(f"\n== Bootstrap pareado ({R} réplicas, seed={args.seed}, estratos = lengua × source_set) ==")
    res = {"replicates": R, "seed": args.seed, "grupal": {}, "por_lengua": {}, "por_estrato": {}, "ponderado": {}}
    if run_b:
        print("delta = BPB_A - BPB_B (positivo: A peor). IC95 por percentiles.")
        print(f"{'grupo':22} {'delta':>9} {'IC95':>20} {'P(delta>0)':>11}")
        for l in LANGS:
            if deltas_lang[l]:
                inf = informe(l, deltas_lang[l], punto.get(l, {}).get("delta"))
                res["por_lengua"][l] = inf
                print(f"{l:22} {punto[l]['delta']:+9.4f} [{inf['ic95'][0]:+8.4f},{inf['ic95'][1]:+8.4f}] {inf['p_delta_positivo']:11.3f}")
        for est in sorted(datos):
            if deltas_est[est]:
                nom = f"{est[0]}/{est[1]}"
                inf = informe(nom, deltas_est[est], punto.get(nom, {}).get("delta"))
                res["por_estrato"][nom] = inf
                print(f"{nom:22} {punto[nom]['delta']:+9.4f} [{inf['ic95'][0]:+8.4f},{inf['ic95'][1]:+8.4f}] {inf['p_delta_positivo']:11.3f}")
        if deltas_pond:
            inf = informe("ponderado", deltas_pond, punto["ponderado"]["delta"])
            res["ponderado"] = inf
            print(f"{'ponderado':22} {punto['ponderado']['delta']:+9.4f} [{inf['ic95'][0]:+8.4f},{inf['ic95'][1]:+8.4f}] {inf['p_delta_positivo']:11.3f}")
    else:
        print("IC95 del BPB de cada grupo (una sola ejecución).")
        print(f"{'grupo':22} {'BPB_A':>9} {'IC95':>20}")
        for l in LANGS:
            if muestras[l]:
                inf = informe(l, muestras[l], bpb_a_lang.get(l))
                res["por_lengua"][l] = inf
                print(f"{l:22} {bpb_a_lang[l]:9.4f} [{inf['ic95'][0]:8.4f},{inf['ic95'][1]:8.4f}]")
        for est in sorted(datos):
            nom = f"{est[0]}/{est[1]}"
            if muestras_est[est]:
                va = bpb_grupo(*sa[est])
                inf = informe(nom, muestras_est[est], va)
                res["por_estrato"][nom] = inf
                print(f"{nom:22} {va:9.4f} [{inf['ic95'][0]:8.4f},{inf['ic95'][1]:8.4f}]")
        if muestras_pond:
            inf = informe("ponderado", muestras_pond, pond_a)
            res["ponderado"] = inf
            print(f"{'ponderado':22} {pond_a:9.4f} [{inf['ic95'][0]:8.4f},{inf['ic95'][1]:8.4f}]")

    res["punto"] = punto
    if args.json:
        Path(args.json).write_text(json.dumps(res, indent=1, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
        print(f"\nJSON guardado en {args.json}")


if __name__ == "__main__":
    main()
