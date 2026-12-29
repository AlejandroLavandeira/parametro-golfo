#!/usr/bin/env python3
"""BPB ponderado (0,4 es y 0,2 ca, gl y eu) a partir del JSON de resultados de lm-eval.

Uso:  python evals/bpb_heldout/tools/bpb_ponderado.py CARPETA_O_JSON
Si recibe una carpeta, exige un único results_*.json. Comprueba el prefijo de evaluación
y valida las cuatro lenguas contra el manifiesto.
"""
import json
import math
import sys
from pathlib import Path

PESOS = {"es": 0.4, "ca": 0.2, "gl": 0.2, "eu": 0.2}
MANIFEST = Path(__file__).resolve().parents[1] / "data" / "manifest.json"


def has_eos_prefix(model_args):
    """lm-eval guarda model_args como diccionario o como argumentos separados por comas."""
    if isinstance(model_args, dict):
        prefix = model_args.get("prefix_token_id")
        return type(prefix) is int and prefix == 1
    if isinstance(model_args, str):
        args = (arg.partition("=") for arg in model_args.strip().split(","))
        prefixes = [value.strip() for key, _, value in args if key == "prefix_token_id"]
        return prefixes == ["1"]
    return False


def errores_validacion(r, frozen=None):
    """Errores de una ejecución de lm-eval contra el examen congelado (lista vacía si es válida).

    Son las comprobaciones del agregador: estructura del JSON, --limit, prefix_token_id=1
    y validez del BPB de cada lengua; si se pasa el manifiesto (frozen), también los
    recuentos n-samples y la versión de tarea por lengua. Otras herramientas (p. ej.
    contexto_core.validar_run) la reutilizan para no duplicar las comprobaciones.
    """
    if not isinstance(r, dict) or not isinstance(r.get("config", {}), dict):
        return ["Se esperaba un JSON de resultados de lm-eval."]
    errores = []
    config = r.get("config", {})
    if config.get("limit") is not None:
        errores.append("Ejecución parcial (--limit). No es una puntuación.")
    if not has_eos_prefix(config.get("model_args")):
        errores.append("Se requiere prefix_token_id=1 en config.model_args. Repite la evaluación con ese prefijo.")
    version = frozen["version"].split("-", 1)[0].removeprefix("v") if frozen is not None else None
    for lang in PESOS:
        task = f"spanislm_bpb_{lang}"
        expected = frozen["languages"][lang]["n_docs"] if frozen is not None else None
        try:
            counts = r["n-samples"][task]
            if expected is not None and (counts["original"] != expected or counts["effective"] != expected):
                errores.append(f"{task}: se esperan {expected} documentos originales y evaluados, se recibió {counts}.")
            task_version = r["versions"][task]
            score = r["results"][task]["bits_per_byte,none"]
        except (KeyError, TypeError) as exc:
            errores.append(f"{task}: resultado incompleto o inválido ({exc}).")
            continue
        if version is not None and str(task_version) != version:
            errores.append(f"{task}: falta la versión de la tarea o no coincide con {version}.")
        if type(score) not in (int, float) or not math.isfinite(score) or score < 0:
            errores.append(f"{task}: BPB ausente o inválido.")
    return errores


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    p = Path(sys.argv[1])
    if p.is_dir():
        found = list(p.rglob("results_*.json"))
        if not found:
            sys.exit(f"No hay results_*.json en {p}")
        if len(found) > 1:
            sys.exit("Varios resultados en la carpeta. Indica el JSON del checkpoint concreto.")
        p = found[0]
    try:
        r = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        sys.exit(f"No se pudo leer {p}: {exc}")
    frozen = json.loads(MANIFEST.read_text(encoding="utf-8"))
    errores = errores_validacion(r, frozen)
    if errores:
        sys.exit(errores[0])
    bpb = {lang: r["results"][f"spanislm_bpb_{lang}"]["bits_per_byte,none"] for lang in PESOS}
    for lang, x in bpb.items():
        print(f"{lang}: {x:.4f}")
    print(f"ponderado: {sum(PESOS[l] * bpb[l] for l in PESOS):.4f}")


if __name__ == "__main__":
    main()
