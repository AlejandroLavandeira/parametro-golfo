#!/usr/bin/env python3
"""Resumen de IberoBench a partir de una ejecución de lm-eval con --log_samples.

Uso:  python evals/iberobench/tools/resumen_iberobench.py CARPETA_O_JSON
Si recibe una carpeta, exige un único results_*.json y busca junto a él los samples_*.jsonl.
Comprueba el protocolo y publica, por tarea y lengua, el acierto, el número de preguntas,
el IC del 95 % (Wilson), si supera el azar y la opción más elegida.
"""
import hashlib
import json
import math
import sys
from pathlib import Path
from statistics import NormalDist

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "bpb_heldout" / "tools"))
from bpb_ponderado import has_eos_prefix  # noqa: E402

LM_EVAL = "0.4.13"
TAREAS = {
    "belebele_spa_Latn": {"lengua": "es", "preguntas": 900, "opciones": 4, "version": "0.0"},
    "belebele_cat_Latn": {"lengua": "ca", "preguntas": 900, "opciones": 4, "version": "0.0"},
    "belebele_glg_Latn": {"lengua": "gl", "preguntas": 900, "opciones": 4, "version": "1.0"},
    "belebele_eus_Latn": {"lengua": "eu", "preguntas": 900, "opciones": 4, "version": "0.0"},
    "copa_es": {"lengua": "es", "preguntas": 500, "opciones": 2, "version": "1.0"},
    "copa_ca": {"lengua": "ca", "preguntas": 500, "opciones": 2, "version": "1.0"},
    "xcopa_eu": {"lengua": "eu", "preguntas": 500, "opciones": 2, "version": "1.0"},
}
Z = NormalDist().inv_cdf(0.975)


def sha256(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def wilson(hits, n):
    p = hits / n
    den = 1 + Z * Z / n
    centro = (p + Z * Z / (2 * n)) / den
    margen = Z * math.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n)) / den
    return centro - margen, centro + margen


def pct(x):
    return f"{100 * x:.1f}".replace(".", ",")


def load_results(arg):
    p = Path(arg)
    if p.is_dir():
        found = list(p.rglob("results_*.json"))
        if not found:
            sys.exit(f"No hay results_*.json en {p}")
        if len(found) > 1:
            sys.exit("Varios resultados en la carpeta. Indica el JSON de la ejecución concreta.")
        p = found[0]
    try:
        r = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        sys.exit(f"No se pudo leer {p}: {exc}")
    if not isinstance(r, dict) or not isinstance(r.get("config", {}), dict):
        sys.exit("Se esperaba un JSON de resultados de lm-eval.")
    return p, r


def check_run(r):
    config = r.get("config", {})
    if config.get("limit") is not None:
        sys.exit("Ejecución parcial (--limit). No es una puntuación.")
    if not has_eos_prefix(config.get("model_args")):
        sys.exit("Se requiere prefix_token_id=1 en config.model_args. Repite la evaluación con ese prefijo.")
    if r.get("lm_eval_version") != LM_EVAL:
        sys.exit(f"Se requiere lm-eval {LM_EVAL}, se recibió {r.get('lm_eval_version')}.")
    if r.get("chat_template") or r.get("system_instruction"):
        sys.exit("La evaluación va sin plantilla de chat ni instrucción de sistema.")
    tasks = r.get("results")
    if not isinstance(tasks, dict) or not tasks:
        sys.exit("El JSON no tiene resultados de tareas.")
    extra = sorted(set(tasks) - set(TAREAS))
    if extra:
        sys.exit(f"Tareas fuera del protocolo: {', '.join(extra)}.")
    if not isinstance(r.get("task_hashes"), dict):
        sys.exit("Falta task_hashes. Repite la evaluación con --log_samples.")
    return [task for task in TAREAS if task in tasks]


def read_samples(path, task):
    samples = []
    try:
        with path.open(encoding="utf-8") as file:
            for line in file:
                if line.strip():
                    samples.append(json.loads(line))
        file_hash = sha256("".join(s["doc_hash"] + s["prompt_hash"] + s["target_hash"] for s in samples))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        sys.exit(f"{task}: no se pudo leer {path.name} ({exc}).")
    return samples, file_hash


def find_samples(folder, task, expected_hash):
    paths = sorted(folder.glob(f"samples_{task}_*.jsonl"))
    if not paths:
        sys.exit(f"{task}: faltan las respuestas (samples_{task}_*.jsonl). Repite la evaluación con --log_samples.")
    for path in paths:
        samples, file_hash = read_samples(path, task)
        if file_hash == expected_hash:
            return samples
    sys.exit(f"{task}: ningún samples_{task}_*.jsonl coincide con task_hashes del JSON de resultados.")


def gold_index(target, continuations):
    for i, continuation in enumerate(continuations):
        if continuation.strip() == target.strip():
            return i
    if target.isdigit() and int(target) < len(continuations):
        return int(target)
    raise ValueError(f"respuesta correcta {target!r} fuera de las opciones")


def check_sample(s, k):
    if s["filter"] != "none":
        raise ValueError(f"filtro {s['filter']!r}")
    doc_id = s["doc_id"]
    if type(doc_id) is not int:
        raise ValueError(f"doc_id {doc_id!r}")
    lls = [float(resp[0]) for resp in s["filtered_resps"]]
    continuations = [s["arguments"][f"gen_args_{i}"]["arg_1"] for i in range(k)]
    if len(lls) != k or len(s["arguments"]) != k or not all(map(math.isfinite, lls)):
        raise ValueError(f"se esperan {k} opciones con log-verosimilitud finita")
    if s["acc"] not in (0, 1) or type(s["acc"]) not in (int, float):
        raise ValueError(f"acierto {s['acc']!r}")
    pred = max(range(k), key=lls.__getitem__)
    if (pred == gold_index(s["target"], continuations)) != (s["acc"] == 1):
        raise ValueError("no reproduce su acierto")
    return doc_id, pred, s["acc"] == 1


def summarize(task, r, folder):
    spec = TAREAS[task]
    n, k = spec["preguntas"], spec["opciones"]
    try:
        counts = r["n-samples"][task]
        if counts["original"] != n or counts["effective"] != n:
            sys.exit(f"{task}: se esperan {n} preguntas originales y evaluadas, se recibió {counts}.")
        shots = r["n-shot"][task]
        task_version = r["versions"][task]
        acc = r["results"][task]["acc,none"]
    except (KeyError, TypeError) as exc:
        sys.exit(f"{task}: resultado incompleto o inválido ({exc}).")
    if shots != 0:
        sys.exit(f"{task}: se requiere --num_fewshot 0, se recibió {shots}.")
    if str(task_version) != spec["version"]:
        sys.exit(f"{task}: versión {task_version} de la tarea, se espera {spec['version']} (lm-eval {LM_EVAL}).")
    if type(acc) not in (int, float) or not 0 <= acc <= 1:
        sys.exit(f"{task}: acierto ausente o inválido.")
    if not r["task_hashes"].get(task):
        sys.exit(f"{task}: falta task_hashes. Repite la evaluación con --log_samples.")
    samples = find_samples(folder, task, r["task_hashes"][task])

    doc_ids, picks, hits = set(), [0] * k, 0
    for line, s in enumerate(samples, 1):
        try:
            doc_id, pred, hit = check_sample(s, k)
        except (KeyError, TypeError, ValueError, IndexError, AttributeError) as exc:
            sys.exit(f"{task}: la respuesta {line} no es válida ({exc}).")
        if doc_id in doc_ids:
            sys.exit(f"{task}: doc_id {doc_id} repetido.")
        doc_ids.add(doc_id)
        picks[pred] += 1
        hits += hit
    if doc_ids != set(range(n)):
        sys.exit(f"{task}: se esperan las respuestas de los {n} doc_id, se recibieron {len(doc_ids)}.")
    if not math.isclose(hits / n, acc, rel_tol=0, abs_tol=1e-9):
        sys.exit(f"{task}: el acierto de las respuestas ({hits / n}) no coincide con el del JSON ({acc}).")

    by_doc = sorted(samples, key=lambda s: s["doc_id"])
    lo, hi = wilson(hits, n)
    top = max(range(k), key=picks.__getitem__)
    return {
        "tarea": task, "lengua": spec["lengua"], "n": n, "acierto": hits / n, "ic": (lo, hi),
        "azar": 1 / k, "supera": lo > 1 / k, "opcion": "ABCD"[top], "frecuencia": picks[top] / n,
        "huella": sha256("".join(s["doc_hash"] + s["prompt_hash"] + s["target_hash"] for s in by_doc))[:12],
    }


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    path, r = load_results(sys.argv[1])
    tasks = check_run(r)
    rows = [summarize(task, r, path.parent) for task in tasks]
    config = r["config"]
    seeds = ",".join(str(config.get(f"{s}_seed")) for s in ("random", "numpy", "torch", "fewshot"))
    print(f"Modelo: {r.get('model_name') or config.get('model')}")
    print(f"lm-eval {LM_EVAL}, transformers {r.get('transformers_version')}, 0-shot, semillas {seeds}")
    print()
    print("| Tarea | Lengua | Preguntas | Acierto | IC 95 % | Azar | Supera el azar | Más elegida | Huella |")
    print("|---|---|---:|---:|---:|---:|---|---|---|")
    for x in rows:
        lo, hi = x["ic"]
        print(f"| {x['tarea']} | {x['lengua']} | {x['n']} | {pct(x['acierto'])} % | {pct(lo)}-{pct(hi)} % "
              f"| {pct(x['azar'])} % | {'sí' if x['supera'] else 'no'} | {x['opcion']} ({pct(x['frecuencia'])} %) "
              f"| {x['huella']} |")
    if not all(x["supera"] for x in rows):
        print("\nLas tareas que no superan el azar se usan solo como diagnóstico.")
    missing = [task for task in TAREAS if task not in tasks]
    if missing:
        print(f"Sin evaluar: {', '.join(missing)}.")


if __name__ == "__main__":
    main()
