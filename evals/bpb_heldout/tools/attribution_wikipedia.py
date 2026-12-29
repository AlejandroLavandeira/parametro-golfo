#!/usr/bin/env python3
"""Genera data/atribucion_wikipedia.jsonl con la URL de cada articulo de Wikipedia del examen.

Los textos de Wikipedia del examen estan bajo CC BY-SA 4.0, asi que quien los redistribuya
tiene que citar la autoría, enlazar la licencia, enlazar cada original y avisar de los cambios.
Este tool recoge los documentos de Wikipedia de los cuatro JSONL del examen (517) con su URL
permanente (oldid), titulo y fecha, y coteja el examen entero contra data/manifest.json: la huella
de cada documento en orden (asi detecta duplicados, ausencias y sustituciones), el recuento de
articulos de wikipedia de cada lengua y que todas las URL son validas. Con --online consulta la
API de Wikipedia para verificar que cada oldid existe y coincide con el titulo (una peticion por
documento, con pausa).

Solo usa la biblioteca estandar. No modifica ningun fichero del examen.

Uso desde la raiz del repositorio:
  python evals/bpb_heldout/tools/attribution_wikipedia.py               # genera y verifica
  python evals/bpb_heldout/tools/attribution_wikipedia.py --online      # ademas comprueba oldids
  python evals/bpb_heldout/tools/attribution_wikipedia.py --online --limite 10   # prueba corta
"""
import argparse
import hashlib
import json
import re
import sys
import time
from pathlib import Path
from urllib import request

DATA = Path(__file__).resolve().parent.parent / "data"
LANGS = ["es", "ca", "gl", "eu"]
LICENCIA = "CC BY-SA 4.0"
OLDID = re.compile(r"^https?://([a-z-]+)\.wikipedia\.org/w/index\.php\?oldid=(\d+)$")
CAMPOS = ("id", "lang", "title", "date", "source_set", "source")


def cargar():
    """Todos los documentos del examen, en el orden de cada fichero."""
    docs = []
    for lang in LANGS:
        for line in (DATA / f"bpb_{lang}.jsonl").read_text(encoding="utf-8").splitlines():
            if line.strip():
                docs.append(json.loads(line))
    return docs


def comprobar(docs, man):
    """Coteja el examen con el manifest: huella por documento en orden, recuento de wikipedia y URL."""
    fallos = []
    for lang in LANGS:
        lv = man["languages"][lang]
        de_lengua = [d for d in docs if d["lang"] == lang]
        huellas = [hashlib.sha256(d["text"].encode("utf-8")).hexdigest() for d in de_lengua]
        if huellas != lv["doc_sha256"]:
            fallos.append(f"{lang}: las huellas de los documentos no coinciden con el manifest "
                          "(habria un articulo duplicado, ausente o cambiado)")
        wiki = [d for d in de_lengua if d["domain"] == "wikipedia"]
        esperados = lv["by_domain"]["wikipedia"]["n_docs"]
        if len(wiki) != esperados:
            fallos.append(f"{lang}: {len(wiki)} articulos de wikipedia != {esperados} en el manifest")
        ids = [d["id"] for d in wiki]
        if len(set(ids)) != len(ids):
            fallos.append(f"{lang}: articulos de wikipedia con id repetido")
        for d in wiki:
            m = OLDID.match(d["source"])
            if not m:
                fallos.append(f"{d['id']}: URL no valida: {d['source']}")
            elif m.group(1) != d["lang"]:
                fallos.append(f"{d['id']}: URL de {m.group(1)}.wikipedia.org pero lang={d['lang']}")
            if any(not d.get(c) for c in CAMPOS):
                fallos.append(f"{d['id']}: falta alguno de los campos {CAMPOS}")
    return fallos


def consultar(url, cabecera, pausa):
    """Pide la URL reintentando si la API limita la tasa (429 o 5xx); devuelve el JSON o relanza."""
    for intento in range(4):
        try:
            with request.urlopen(request.Request(url, headers=cabecera), timeout=30) as r:
                return json.loads(r.read().decode("utf-8"))
        except Exception as e:
            recarga = getattr(e, "headers", {}).get("Retry-After") if hasattr(e, "headers") else None
            espera = float(recarga) if recarga else min(2 ** intento * 5, 60)
            limite = isinstance(e, request.HTTPError) and e.code in (429, 500, 502, 503, 504)
            if not limite or intento == 3:
                raise
            print(f"    la API limita la tasa; espero {espera:.0f} s", flush=True)
            time.sleep(espera + pausa)


def online(docs, pausa):
    fallos, cabecera = [], {"User-Agent": "parametro-golfo-atribucion/1.0"}
    for i, d in enumerate(docs):
        m = OLDID.match(d["source"])
        if not m:  # ya descartado por comprobar(); no deberia ocurrir
            fallos.append(f"{d['id']}: URL no valida: {d['source']}")
            continue
        url = (f"https://{d['lang']}.wikipedia.org/w/api.php?action=query&revids={m.group(2)}"
               f"&prop=info&format=json")
        try:
            res = consultar(url, cabecera, pausa)
        except Exception as e:
            fallos.append(f"{d['id']}: no se pudo consultar la API ({e})")
            continue
        paginas = list((res.get("query") or {}).get("pages", {}).values())
        titulo = next((p.get("title") for p in paginas if p.get("title") and not p.get("missing")), None)
        if titulo is None:
            fallos.append(f"{d['id']}: el oldid {m.group(2)} no existe o no es consultable")
        elif titulo.replace("_", " ").casefold() != d["title"].replace("_", " ").casefold():
            fallos.append(f"{d['id']}: titulo {d['title']!r} != Wikipedia {titulo!r}")
        if i % 25 == 0:
            print(f"  {i}/{len(docs)}", flush=True)
        time.sleep(pausa)
    return fallos


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--online", action="store_true", help="consulta la API de Wikipedia para verificar cada oldid")
    ap.add_argument("--limite", type=int, help="con --online, comprueba solo los N primeros documentos")
    ap.add_argument("--pausa", type=float, default=1.0, help="segundos entre peticiones con --online")
    ap.add_argument("--sin-salida", action="store_true", help="no escribe el JSONL, solo verifica")
    args = ap.parse_args()

    man = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
    docs = cargar()
    wiki = [d for d in docs if d["domain"] == "wikipedia"]
    fallos = comprobar(docs, man)
    if args.online:
        fallos += online(wiki[: args.limite] if args.limite else wiki, args.pausa)

    por_lengua = {l: sum(d["lang"] == l for d in wiki) for l in LANGS}
    print("articulos de wikipedia:", sum(por_lengua.values()), por_lengua)

    if fallos:
        for f in fallos[:20]:
            print("FALLO", f, file=sys.stderr)
        sys.exit(f"{len(fallos)} problemas; no se escribe la atribucion")

    if not args.sin_salida:
        salida = DATA / "atribucion_wikipedia.jsonl"
        with salida.open("w", encoding="utf-8", newline="\n") as f:
            for d in wiki:
                f.write(json.dumps({
                    "id": d["id"], "lang": d["lang"], "title": d["title"], "url": d["source"],
                    "date": d["date"], "license": LICENCIA, "source_set": d["source_set"],
                }, ensure_ascii=False) + "\n")
        print(f"escrito {salida}")
    print("ATRIBUCION: ok")


if __name__ == "__main__":
    main()
