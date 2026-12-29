"""Pruebas del resumen de IberoBench con ejecuciones sintéticas en el formato de lm-eval 0.4.13."""
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

TOOLS = Path(__file__).resolve().parents[1] / "evals/iberobench/tools"
TAREAS = {"belebele_spa_Latn": (900, 4, 0.0), "belebele_cat_Latn": (900, 4, 0.0),
          "belebele_glg_Latn": (900, 4, 1.0), "belebele_eus_Latn": (900, 4, 0.0),
          "copa_es": (500, 2, 1.0), "copa_ca": (500, 2, 1.0), "xcopa_eu": (500, 2, 1.0)}
FECHA = "2026-12-29T10-00-00.000000"

with patch.object(sys, "path", [str(TOOLS), *sys.path]):
    import resumen_iberobench


def sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sample(task, doc_id, k):
    """Belebele elige siempre A (25 % de acierto) y COPA acierta las 400 primeras (80 %)."""
    gold = doc_id % k
    pred = 0 if k == 4 else gold if doc_id < 400 else 1 - gold
    choices = ["A", "B", "C", "D"] if k == 4 else [f"opción {j} del {doc_id}" for j in range(k)]
    target = choices[gold] if task.startswith("copa") else str(gold)
    lls = [-1.0 if j == pred else -2.5 - j for j in range(k)]
    doc = {"id": doc_id, "task": task}
    acc = 1.0 if pred == gold else 0.0
    return {
        "doc_id": doc_id, "doc": doc, "target": target,
        "arguments": {f"gen_args_{j}": {"arg_0": f"{task} {doc_id}", "arg_1": f" {c}"} for j, c in enumerate(choices)},
        "resps": [[[str(ll), "False"]] for ll in lls],
        "filtered_resps": [[str(ll), "False"] for ll in lls],
        "filter": "none", "metrics": ["acc", "acc_norm"] if k == 4 else ["acc"],
        "doc_hash": sha(json.dumps(doc, indent=2, ensure_ascii=False)),
        "prompt_hash": sha(f"{task} {doc_id}"), "target_hash": sha(target),
        "acc": acc, **({"acc_norm": acc} if k == 4 else {}),
    }


class Resumen(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        config = {"model": "hf", "model_args": "pretrained=modelo,prefix_token_id=1", "limit": None,
                  "random_seed": 0, "numpy_seed": 1234, "torch_seed": 1234, "fewshot_seed": 1234}
        self.data = {"results": {}, "versions": {}, "n-shot": {}, "n-samples": {}, "task_hashes": {},
                     "config": config, "lm_eval_version": "0.4.13", "transformers_version": "4.57.6",
                     "model_name": "modelo", "chat_template": None, "system_instruction": None}
        self.samples = {}
        for task, (n, k, version) in TAREAS.items():
            self.samples[task] = [sample(task, i, k) for i in range(n)]
            self.data["versions"][task] = version
            self.data["n-shot"][task] = 0
            self.data["n-samples"][task] = {"original": n, "effective": n}

    def write(self, update=True):
        for task, samples in self.samples.items():
            if update:
                acc = sum(s["acc"] for s in samples) / len(samples)
                self.data["results"][task] = {"alias": task, "acc,none": acc, "acc_stderr,none": 0.01}
                hashes = "".join(s["doc_hash"] + s["prompt_hash"] + s["target_hash"] for s in samples)
                self.data["task_hashes"][task] = sha(hashes)
            lines = "".join(json.dumps(s, ensure_ascii=False) + "\n" for s in samples)
            (self.dir / f"samples_{task}_{FECHA}.jsonl").write_text(lines, encoding="utf-8")
        self.path = self.dir / f"results_{FECHA}.json"
        self.path.write_text(json.dumps(self.data, ensure_ascii=False), encoding="utf-8")

    def run_tool(self, path=None):
        return subprocess.run([sys.executable, TOOLS / "resumen_iberobench.py", path or self.dir],
                              capture_output=True, encoding="utf-8", env={**os.environ, "PYTHONUTF8": "1"})

    def summary(self):
        self.write()
        result = self.run_tool()
        self.assertEqual(result.returncode, 0, result.stderr)
        return result.stdout

    def reject(self, reason, update=True):
        self.write(update)
        result = self.run_tool()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(reason, result.stderr)
        self.assertEqual(result.stdout, "")

    def test_resumen_completo(self):
        out = self.summary()
        self.assertIn("| belebele_spa_Latn | es | 900 | 25,0 % | 22,3-27,9 % | 25,0 % | no | A (100,0 %) |", out)
        self.assertIn("| copa_es | es | 500 | 80,0 % | 76,3-83,3 % | 50,0 % | sí | A (50,0 %) |", out)
        self.assertIn("| xcopa_eu | eu | 500 | 80,0 % |", out)
        self.assertIn("semillas 0,1234,1234,1234", out)
        self.assertIn("solo como diagnóstico", out)
        self.assertNotIn("Sin evaluar", out)

    def test_solo_copa(self):
        for task in [task for task in TAREAS if task.startswith("belebele")]:
            del self.samples[task]
        out = self.summary()
        self.assertIn("Sin evaluar: belebele_spa_Latn, belebele_cat_Latn, belebele_glg_Latn, belebele_eus_Latn.", out)
        self.assertNotIn("diagnóstico", out)

    def test_huella_no_depende_del_orden(self):
        out = self.summary()
        for samples in self.samples.values():
            random.Random(0).shuffle(samples)
        self.assertEqual(self.summary(), out)

    def test_wilson(self):
        self.assertEqual([round(x, 4) for x in resumen_iberobench.wilson(0, 10)], [0, 0.2775])
        self.assertEqual([round(x, 4) for x in resumen_iberobench.wilson(5, 10)], [0.2366, 0.7634])

    def test_configuracion(self):
        cases = [("limit", 2, "--limit"), ("model_args", "pretrained=modelo", "prefix_token_id=1"),
                 ("model_args", "pretrained=modelo,prefix_token_id=0", "prefix_token_id=1")]
        for key, value, reason in cases:
            with self.subTest(key=key, value=value):
                old = self.data["config"][key]
                self.data["config"][key] = value
                self.reject(reason)
                self.data["config"][key] = old
        for key, value, reason in [("lm_eval_version", "0.4.12", "0.4.13"), ("chat_template", "{{x}}", "chat"),
                                   ("system_instruction", "Responde", "chat")]:
            with self.subTest(key=key):
                old = self.data[key]
                self.data[key] = value
                self.reject(reason)
                self.data[key] = old

    def test_tarea_fuera_del_protocolo(self):
        self.data["results"]["arc_ca"] = {"acc,none": 0.5}
        self.reject("arc_ca")

    def test_fewshot_version_y_recuentos(self):
        self.data["n-shot"]["copa_ca"] = 5
        self.reject("--num_fewshot 0")
        self.data["n-shot"]["copa_ca"] = 0
        self.data["versions"]["belebele_glg_Latn"] = 0.0
        self.reject("belebele_glg_Latn")
        self.data["versions"]["belebele_glg_Latn"] = 1.0
        self.data["n-samples"]["xcopa_eu"]["effective"] = 499
        self.reject("xcopa_eu")

    def test_sin_log_samples(self):
        self.write()
        (self.dir / f"samples_copa_es_{FECHA}.jsonl").unlink()
        result = self.run_tool()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("--log_samples", result.stderr)
        self.data["task_hashes"] = {}
        self.reject("--log_samples", update=False)

    def test_respuestas_que_no_cuadran(self):
        self.write()
        eus = self.samples["belebele_eus_Latn"]
        eus.pop()
        self.reject("task_hashes", update=False)
        self.reject("900 doc_id")
        eus.append(sample("belebele_eus_Latn", 899, 4))
        self.write()
        for change, reason in [(lambda s: s.update(acc=1 - s["acc"]), "acierto"),
                               (lambda s: s["filtered_resps"].reverse(), "acierto"),
                               (lambda s: s.update(filter="strict-match"), "filtro"),
                               (lambda s: s["filtered_resps"].pop(), "opciones")]:
            with self.subTest(reason=reason):
                original = json.loads(json.dumps(eus[0]))
                change(eus[0])
                self.reject(reason, update=False)
                eus[0] = original
        eus[1]["doc_id"] = 0
        self.reject("repetido")

    def test_acierto_del_json_distinto(self):
        self.write()
        self.data["results"]["copa_es"]["acc,none"] = 0.81
        self.reject("no coincide", update=False)

    def test_carpeta_ambigua(self):
        self.write()
        (self.dir / "results_otro.json").write_text("{}", encoding="utf-8")
        self.assertNotEqual(self.run_tool().returncode, 0)
        result = self.run_tool(self.path)
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
