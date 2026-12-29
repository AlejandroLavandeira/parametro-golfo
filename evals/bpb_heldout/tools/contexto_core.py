#!/usr/bin/env python3
"""Núcleo compartido de los scripts de diagnóstico de contexto/evals de parametro-golfo.

Contiene:
  - réplica VERBATIM de get_rolling_token_windows y make_disjoint_window de
    lm-evaluation-harness 0.4.13 (lm_eval/utils.py, © EleutherAI, Apache-2.0),
    que es lo que usa loglikelihood_rolling para partir los documentos en ventanas;
  - reconstrucción de los bytes UTF-8 de cada token con la tabla ByteLevel
    (validada: la suma de bytes por token coincide con los bytes del documento
    en los 600 documentos del examen v1.2);
  - carga y validación de ejecuciones de lm-eval (results_*.json + samples_*.jsonl).

Solo biblioteca estándar + `tokenizers`.
"""
import json
import math
import re
from pathlib import Path

LANGS = ["es", "ca", "gl", "eu"]
PESOS = {"es": 0.4, "ca": 0.2, "gl": 0.2, "eu": 0.2}
CTX = 1000  # max_position_embeddings del baseline
PREFIX_TOKEN_ID = 1  # <eos>; el dataset termina cada documento en <eos> (issue #13)
LN2 = math.log(2)

# ---------------------------------------------------------------- ventaneo lm-eval
# Copia literal de lm-evaluation-harness v0.4.13, lm_eval/utils.py
# (https://github.com/EleutherAI/lm-evaluation-harness/blob/v0.4.13/lm_eval/utils.py),
# Apache License 2.0, © EleutherAI. Se copia para replicar exactamente el ventaneo
# de loglikelihood_rolling sin depender de la instalación de lm-eval.


def get_rolling_token_windows(token_list, prefix_token, max_seq_len, context_len):
    """lm-eval 0.4.13 (verbatim). Genera pares (input_tokens, pred_tokens)."""
    assert 1 <= context_len <= max_seq_len
    if not token_list:
        return
    # +1 offset, going from input->preds
    pred_len = max_seq_len - context_len + 1
    predicted = 0

    # Special handling for first window: predict all tokens
    first_seq_len = min(max_seq_len, len(token_list))
    yield [prefix_token] + token_list[: first_seq_len - 1], token_list[:first_seq_len]
    predicted += first_seq_len

    while predicted < len(token_list):
        window_pred_len = min(len(token_list) - predicted, pred_len)
        window_end = predicted + window_pred_len

        yield (
            token_list[window_end - max_seq_len - 1 : window_end - 1],
            token_list[window_end - window_pred_len : window_end],
        )
        predicted += window_pred_len


def make_disjoint_window(pair):
    """lm-eval 0.4.13 (verbatim). Hace que el contexto no solape con la continuación."""
    a, b = pair
    return a[: len(a) - (len(b) - 1)], b


def ventanas_doc(token_list, max_seq_len=CTX, prefix_token=PREFIX_TOKEN_ID, context_len=1):
    """Ventanas de eval de un documento, como las genera lm-eval 0.4.13.

    Devuelve lista de dicts con:
      ctx, cont        : listas de ids (contexto y tokens predichos de la ventana)
      ini, fin         : rango [ini, fin) de índices del documento que predice la ventana
      ctx_len, pred_len: longitudes
    Se verifica que las ventanas predicen ranges consecutivos y disjuntos.
    """
    out = []
    cursor = 0
    for ctx, cont in map(make_disjoint_window,
                         get_rolling_token_windows(token_list, prefix_token, max_seq_len, context_len)):
        assert cont == token_list[cursor:cursor + len(cont)], "ventana no consecutiva"
        out.append({"ctx": ctx, "cont": cont, "ini": cursor, "fin": cursor + len(cont),
                    "ctx_len": len(ctx), "pred_len": len(cont)})
        cursor += len(cont)
    assert cursor == len(token_list)
    return out


def resumen_ventanas(n_tokens, max_seq_len=CTX, context_len=1):
    """(n_ventanas, [(ctx_len, pred_len), ...]) para un documento de n_tokens tokens."""
    if n_tokens == 0:
        return 0, []
    dummy = list(range(n_tokens))
    ws = ventanas_doc(dummy, max_seq_len=max_seq_len, context_len=context_len)
    return len(ws), [(w["ctx_len"], w["pred_len"]) for w in ws]


# ---------------------------------------------------------------- bytes por token
def bytes_to_unicode():
    """Tabla byte->unicode de ByteLevel (la misma que usa GPT-2/tokenizers)."""
    bs = (list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1))
          + list(range(ord("®"), ord("ÿ") + 1)))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


_B2U = bytes_to_unicode()
_U2B = {v: k for k, v in _B2U.items()}


def tabla_bytes_token(tokenizer):
    """Devuelve lista byte_len[id] = nº de bytes UTF-8 que cubre ese token.

    Reconstruye los bytes de cada token invirtiendo la tabla ByteLevel sobre el
    string del token en el vocab. Validado sobre el examen v1.2: la suma por
    documento coincide con len(texto.encode('utf-8')) en 600/600 documentos.
    Lanza ValueError si algún token no se puede reconstruir.
    """
    vocab = tokenizer.get_vocab()
    id2tok = {i: t for t, i in vocab.items()}
    n = max(id2tok) + 1
    out = [0] * n
    for i, t in id2tok.items():
        total = 0
        for ch in t:
            b = _U2B.get(ch)
            if b is None:
                raise ValueError(f"token {t!r} (id {i}) con carácter fuera de la tabla ByteLevel")
            total += 1
        out[i] = total
    return out


# ---------------------------------------------------------------- carga de runs lm-eval
def _parse_model_args(model_args):
    """Devuelve dict de model_args (acepta string 'k=v,k=v' o dict)."""
    if model_args is None:
        return {}
    if isinstance(model_args, dict):
        return dict(model_args)
    out = {}
    for parte in str(model_args).split(","):
        if "=" in parte:
            k, v = parte.split("=", 1)
            out[k.strip()] = v.strip()
    return out


def _task_a_lang(task):
    m = re.match(r"^spanislm_bpb_([a-z]+)$", task)
    return m.group(1) if m else None


def cargar_run(path):
    """Carga una ejecución de lm-eval (carpeta con results_*.json y samples_*.jsonl).

    Devuelve dict con:
      path, results (dict), config, model_args (dict), limit, samples_cfg,
      n_samples {task: {original, effective}},
      docs: lista de records por documento:
        {lang, task, doc_id, id, source_set, domain, source, title, text,
         bytes, bytes_metric, ll_nats, bits, bpb_doc}
      bpb_results {lang: bits_per_byte del results_*.json}
    """
    path = Path(path)
    if path.is_file() and path.suffix == ".json":
        results_files = [path]
        base = path.parent
    else:
        results_files = sorted(path.rglob("results_*.json"), key=lambda f: f.name)
        base = path
    if not results_files:
        raise FileNotFoundError(f"no hay results_*.json en {path}")
    results = json.loads(results_files[-1].read_text(encoding="utf-8"))
    config = results.get("config", {})
    model_args = _parse_model_args(config.get("model_args"))

    docs = []
    bpb_results = {}
    for task, res in results.get("results", {}).items():
        lang = _task_a_lang(task)
        if lang and "bits_per_byte,none" in res:
            bpb_results[lang] = res["bits_per_byte,none"]

    muestras = sorted(base.rglob("samples_*.jsonl"))
    if not muestras:
        raise FileNotFoundError(f"no hay samples_*.jsonl en {base} (¿se ejecutó con --log_samples?)")
    for f in muestras:
        m = re.match(r"^samples_(.+?)_\d{4}-\d{2}-\d{2}", f.name)
        task = m.group(1) if m else f.stem.replace("samples_", "")
        lang = _task_a_lang(task)
        for linea in f.read_text(encoding="utf-8").splitlines():
            if not linea.strip():
                continue
            s = json.loads(linea)
            doc = s.get("doc", {})
            target = s.get("target", doc.get("text", ""))
            bpb = s.get("bits_per_byte")
            if bpb is not None:
                ll, bytes_metric = bpb[0], bpb[1]
            else:
                fr = s.get("filtered_resps") or s.get("resps")
                ll = fr[0][0] if fr and isinstance(fr[0], (list, tuple)) else fr[0]
                bytes_metric = len(str(target).encode("utf-8"))
            nbytes = len(str(target).encode("utf-8"))
            docs.append({
                "lang": lang or doc.get("lang"), "task": task,
                "doc_id": s.get("doc_id"), "id": doc.get("id"),
                "source_set": doc.get("source_set"), "domain": doc.get("domain"),
                "source": doc.get("source"), "title": doc.get("title", ""),
                "text": doc.get("text", target),
                "bytes": nbytes, "bytes_metric": bytes_metric,
                "bytes_doc": doc.get("bytes"),
                "ll_nats": float(ll), "bits": -float(ll) / LN2,
            })
    for d in docs:
        d["bpb_doc"] = d["bits"] / d["bytes"] if d["bytes"] else float("nan")

    return {
        "path": str(path), "results": results, "config": config,
        "model_args": model_args, "limit": config.get("limit"),
        "samples_cfg": config.get("samples"),
        "n_samples": results.get("n-samples", {}),
        "docs": docs, "bpb_results": bpb_results,
        "results_file": str(results_files[-1]),
    }


def esperados_desde_manifiesto(repo):
    """{lang: n_docs} del manifest.json del examen (v1.2: 159/117/138/186)."""
    man = json.loads((Path(repo) / "evals" / "bpb_heldout" / "data" / "manifest.json").read_text(encoding="utf-8"))
    return {l: man["languages"][l]["n_docs"] for l in LANGS}, man.get("version")


def validar_run(run, esperados=None, version_esperada=None, exigir_prefix=PREFIX_TOKEN_ID):
    """Comprueba una ejecución contra el examen congelado (endurecido como pide #21/#12).

    Devuelve (errores, avisos). Los errores invalidan la puntuación.
    """
    errores, avisos = [], []
    docs = run["docs"]
    por_lang = {}
    for d in docs:
        por_lang.setdefault(d["lang"], []).append(d)

    if run["limit"] is not None:
        errores.append(f"ejecución parcial: config.limit={run['limit']} (issue #12/#21)")
    if run["samples_cfg"] is not None:
        avisos.append(f"config.samples presente: {run['samples_cfg']}")

    ma = run["model_args"]
    prefix = ma.get("prefix_token_id")
    if exigir_prefix is not None:
        if prefix is None:
            errores.append("falta prefix_token_id en model_args: lm-eval antepondría <bos>=0 en vez de <eos>=1 (issue #13)")
        elif str(prefix) != str(exigir_prefix):
            errores.append(f"prefix_token_id={prefix}, se exige {exigir_prefix}")

    if esperados:
        for lang in LANGS:
            n = len(por_lang.get(lang, []))
            if n != esperados.get(lang):
                errores.append(f"{lang}: {n} documentos en samples, el examen v1.2 tiene {esperados.get(lang)}")
        for task, ns in run["n_samples"].items():
            lang = _task_a_lang(task)
            if lang and lang in esperados:
                if ns.get("effective") != esperados[lang] or ns.get("original") != esperados[lang]:
                    errores.append(f"{task}: n-samples original={ns.get('original')} effective={ns.get('effective')}, esperado {esperados[lang]}")
    if version_esperada:
        v = run["results"].get("config", {}).get("task_version") or run["results"].get("versions", {})
        avisos.append(f"versión de tarea en results: {v} (examen esperado {version_esperada}; verificar a mano)")

    for lang in LANGS:
        if lang not in por_lang:
            errores.append(f"falta la lengua {lang} en las samples")
    for d in docs:
        if not math.isfinite(d["ll_nats"]):
            errores.append(f"doc {d['id']}: loglikelihood no finita")
        elif d["ll_nats"] > 0:
            avisos.append(f"doc {d['id']}: loglikelihood positiva ({d['ll_nats']:.3f})")
        if d["bytes_metric"] != d["bytes"]:
            avisos.append(f"doc {d['id']}: bytes de la métrica ({d['bytes_metric']}) != bytes del target ({d['bytes']})")
        if d["bytes_doc"] is not None and d["bytes_doc"] != d["bytes"]:
            avisos.append(f"doc {d['id']}: campo bytes del jsonl ({d['bytes_doc']}) != bytes del target ({d['bytes']})")
    return errores, avisos


def bpb_por_grupo(docs, clave):
    """Agrupa docs por clave(doc) y devuelve {grupo: {n, bytes, bits, bpb}}.

    BPB del grupo = bits totales / bytes totales (como lm-eval: -weighted_mean/ln2).
    """
    grupos = {}
    for d in docs:
        g = clave(d)
        acc = grupos.setdefault(g, {"n": 0, "bytes": 0, "bits": 0.0})
        acc["n"] += 1
        acc["bytes"] += d["bytes"]
        acc["bits"] += d["bits"]
    for acc in grupos.values():
        acc["bpb"] = acc["bits"] / acc["bytes"] if acc["bytes"] else float("nan")
    return grupos


def ponderado(bpb_por_lang):
    """BPB ponderado 0,4·ES + 0,2·CA + 0,2·GL + 0,2·EU a partir de {lang: bpb}."""
    return sum(PESOS[l] * bpb_por_lang[l] for l in LANGS)
