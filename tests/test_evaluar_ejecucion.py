"""Pruebas unitarias para evals/bpb_heldout/tools/evaluar_ejecucion.py."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import textwrap
import unittest
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
TOOLS = ROOT / "evals" / "bpb_heldout" / "tools"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import evaluar_ejecucion as ev  # noqa: E402
from bpb_ponderado import MANIFEST  # noqa: E402

BASELINE_BPB = {
    "ck_010": {"es": 1.6533, "ca": 1.8592, "gl": 1.9561, "eu": 2.1495},
    "ck_025": {"es": 1.2605, "ca": 1.4199, "gl": 1.4866, "eu": 1.6364},
    "ck_050": {"es": 1.1342, "ca": 1.2703, "gl": 1.3304, "eu": 1.4559},
    "ck_075": {"es": 1.0736, "ca": 1.2014, "gl": 1.2596, "eu": 1.3797},
    "ck_100": {"es": 1.0491, "ca": 1.1735, "gl": 1.2297, "eu": 1.3424},
}


def resultado_lmeval(scores: dict[str, float], frozen: dict, pretrained: str | Path = "modelo", **overrides) -> dict:
    version = frozen["version"].split("-", 1)[0].removeprefix("v")
    data = {
        "config": {
            "limit": None,
            "model_args": {"pretrained": str(pretrained), "prefix_token_id": 1},
        },
        "versions": {f"spanislm_bpb_{l}": version for l in ("es", "ca", "gl", "eu")},
        "n-samples": {
            f"spanislm_bpb_{l}": {
                "original": frozen["languages"][l]["n_docs"],
                "effective": frozen["languages"][l]["n_docs"],
            }
            for l in ("es", "ca", "gl", "eu")
        },
        "results": {
            f"spanislm_bpb_{l}": {"bits_per_byte,none": scores[l]}
            for l in ("es", "ca", "gl", "eu")
        },
    }
    data.update(overrides)
    return data


def escribir_muestras(carpeta: Path, frozen: dict) -> None:
    for lang in ("es", "ca", "gl", "eu"):
        n = frozen["languages"][lang]["n_docs"]
        (carpeta / f"samples_spanislm_bpb_{lang}_2026-12-29T10-00-00.jsonl").write_text(
            "".join(f'{{"doc_id": {i}}}\n' for i in range(n)),
            encoding="utf-8",
        )


def crear_checkpoint(carpeta: Path, tok_data: dict, *, reformatear: bool = False, cfg: dict | None = None) -> None:
    carpeta.mkdir(parents=True, exist_ok=True)
    config = {"vocab_size": 16384, "bos_token_id": 0, "eos_token_id": 1}
    if cfg is not None:
        config.update(cfg)
    (carpeta / "config.json").write_text(json.dumps(config), encoding="utf-8")
    (carpeta / "model.safetensors").write_bytes(b"weights")
    if reformatear:
        (carpeta / "tokenizer.json").write_text(json.dumps(tok_data, indent=2), encoding="utf-8")
        (carpeta / "tokenizer_config.json").write_text(
            json.dumps({
                "tokenizer_class": "PreTrainedTokenizerFast",
                "bos_token": "<bos>",
                "eos_token": "<eos>",
                "clean_up_tokenization_spaces": False,
            }),
            encoding="utf-8",
        )
    else:
        (carpeta / "tokenizer.json").write_text(json.dumps(tok_data), encoding="utf-8")


class TestEvaluarEjecucion(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frozen = json.loads(MANIFEST.read_text(encoding="utf-8"))
        cls.tok_data = json.loads(ev.TOKENIZADOR_OFICIAL.read_text(encoding="utf-8"))

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)
        self.run_dir = self.tmp / "run d'abril, v1"
        self.eval_dir = self.tmp / "eval_base"
        for i, corte in enumerate(ev.CORTES):
            crear_checkpoint(self.run_dir / corte, self.tok_data, reformatear=(i % 2 == 1))
        (self.run_dir / "resumen.json").write_text(
            json.dumps({"etapa": "minigolfo", "parcial": False, "tokens": 499_968_000, "semilla": 101}),
            encoding="utf-8",
        )

    def _fake_runner(
        self,
        llamadas: list[list[str]],
        *,
        fail_on: str | None = None,
        omitir_muestras: bool = False,
        scores_override: dict[str, dict[str, float]] | None = None,
    ):
        def runner(cmd, cwd=None, check=False):
            llamadas.append(cmd)
            out_path = Path(cmd[cmd.index("--output_path") + 1])
            model_args = json.loads(cmd[cmd.index("--model_args") + 1])
            corte = Path(model_args["pretrained"]).name
            if fail_on == corte:
                return SimpleNamespace(returncode=1)
            sub = out_path / "modelo_hf"
            sub.mkdir(parents=True, exist_ok=True)
            scores = (scores_override or BASELINE_BPB)[corte]
            payload = resultado_lmeval(scores, self.frozen, pretrained=model_args["pretrained"])
            payload["config"]["model_args"] = model_args
            (sub / "results_2026-12-29T10-00-00.json").write_text(json.dumps(payload), encoding="utf-8")
            if "--log_samples" in cmd and not omitir_muestras:
                escribir_muestras(sub, self.frozen)
            return SimpleNamespace(returncode=0)

        return runner

    def test_flujo_completo_con_ruta_con_comilla_y_coma_reproduce_baseline(self):
        llamadas: list[list[str]] = []
        res = ev.evaluar_ejecucion(
            self.run_dir,
            self.eval_dir,
            log_samples=True,
            model_args_extra="dtype=bfloat16,trust_remote_code=True",
            runner=self._fake_runner(llamadas),
        )
        self.assertEqual(len(llamadas), 5)
        self.assertTrue(res["completo"])
        self.assertEqual(res["final"]["corte"], "ck_100")
        self.assertEqual(res["final"]["tokens"], 499_968_000)

        for cmd in llamadas:
            model_args = json.loads(cmd[cmd.index("--model_args") + 1])
            self.assertEqual(model_args["prefix_token_id"], 1)
            self.assertIs(type(model_args["prefix_token_id"]), int)
            self.assertEqual(model_args["dtype"], "bfloat16")
            self.assertIs(model_args["trust_remote_code"], True)
            self.assertIn("--log_samples", cmd)

        tabla = (self.eval_dir / "tabla_bpb.md").read_text(encoding="utf-8")
        for esperado in ("1,8543", "1,4128", "1,2650", "1,1976", "**1,1688**", "**499.968.000**"):
            self.assertIn(esperado, tabla)

        # Redondeo ROUND_HALF_EVEN coincide con bpb_ponderado.py (:4f)
        self.assertEqual(ev._fmt_es(Decimal("1.00105")), "1,0010")
        for corte in ev.CORTES:
            self.assertEqual(len(list((self.eval_dir / corte).rglob("results_*.json"))), 1)

    def test_reanudacion_rechaza_corte_ajeno_checkpoint_modificado_y_muestras_ausentes(self):
        # 1) Resultado de ck_100 copiado en ck_010 -> rechazado por pretrained distinto
        sub = self.eval_dir / "ck_010"
        sub.mkdir(parents=True)
        (sub / "results_ajeno.json").write_text(
            json.dumps(resultado_lmeval(BASELINE_BPB["ck_100"], self.frozen, pretrained=self.run_dir / "ck_100")),
            encoding="utf-8",
        )
        with self.assertRaisesRegex(ValueError, "pretrained"):
            ev.evaluar_ejecucion(self.run_dir, self.eval_dir, runner=self._fake_runner([]))

        # 2) Evaluación normal completa sin --log-samples
        llamadas: list[list[str]] = []
        ev.evaluar_ejecucion(self.run_dir, self.eval_dir, forzar=True, runner=self._fake_runner(llamadas))
        self.assertEqual(len(llamadas), 5)

        # 3) Pedir --log-samples sobre cortes sin muestras debe fallar
        with self.assertRaisesRegex(ValueError, "muestras"):
            ev.evaluar_ejecucion(self.run_dir, self.eval_dir, log_samples=True, runner=self._fake_runner([]))

        # 4) Si lm_eval omite guardar muestras pese a --log-samples, también falla
        with self.assertRaisesRegex(ValueError, "muestras"):
            ev.evaluar_ejecucion(
                self.run_dir,
                self.eval_dir,
                forzar=True,
                log_samples=True,
                runner=self._fake_runner([], omitir_muestras=True),
            )

        # 5) Modificar pesos en ck_025 -> huella cambia -> rechaza reutilización sin --forzar
        (self.run_dir / "ck_025" / "model.safetensors").write_bytes(b"weights_nuevos_mas_largos")
        with self.assertRaisesRegex(ValueError, "huella_checkpoint"):
            ev.evaluar_ejecucion(self.run_dir, self.eval_dir, runner=self._fake_runner([]))

        # 6) Sidecar ausente o corrupto ([]) -> rechazado al reanudar
        (self.eval_dir / ".meta_ck_010.json").unlink()
        with self.assertRaisesRegex(ValueError, "identidad|meta"):
            ev.evaluar_ejecucion(self.run_dir, self.eval_dir, cortes=("ck_010",), runner=self._fake_runner([]))
        (self.eval_dir / ".meta_ck_010.json").write_text("[]", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "objeto JSON"):
            ev.evaluar_ejecucion(self.run_dir, self.eval_dir, cortes=("ck_010",), runner=self._fake_runner([]))

        # 7) Resultado con tokenizer=otro / max_length=2048 en model_args -> rechazado aunque coincida el sidecar
        ev.evaluar_ejecucion(self.run_dir, self.eval_dir, cortes=("ck_010",), forzar=True, runner=self._fake_runner([]))
        ck010_json = next((self.eval_dir / "ck_010").rglob("results_*.json"))
        tampered = json.loads(ck010_json.read_text(encoding="utf-8"))
        tampered["config"]["model_args"]["tokenizer"] = "otro"
        tampered["config"]["model_args"]["max_length"] = 2048
        ck010_json.write_text(json.dumps(tampered), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "no permitidos"):
            ev.evaluar_ejecucion(self.run_dir, self.eval_dir, cortes=("ck_010",), runner=self._fake_runner([]))

    def test_forzar_preserva_salida_si_falla_invalida_resumen_parcial_y_rechaza_enlaces(self):
        # Ejecución inicial completa
        ev.evaluar_ejecucion(self.run_dir, self.eval_dir, runner=self._fake_runner([]))
        ck025_antes = next((self.eval_dir / "ck_025").rglob("results_*.json")).read_text(encoding="utf-8")

        # --forzar falla en ck_025 tras actualizar ck_010:
        # ck_025 previo debe seguir intacto y evolucion_bpb.json obsoleto debe invalidarse
        nuevos = {**BASELINE_BPB, "ck_010": {"es": 1.5, "ca": 1.5, "gl": 1.5, "eu": 1.5}}
        with self.assertRaisesRegex(RuntimeError, "ck_025"):
            ev.evaluar_ejecucion(
                self.run_dir,
                self.eval_dir,
                forzar=True,
                runner=self._fake_runner([], fail_on="ck_025", scores_override=nuevos),
            )
        ck025_despues = next((self.eval_dir / "ck_025").rglob("results_*.json")).read_text(encoding="utf-8")
        self.assertEqual(ck025_antes, ck025_despues)
        self.assertFalse((self.eval_dir / "evolucion_bpb.json").exists())
        self.assertFalse((self.eval_dir / "tabla_bpb.md").exists())
        self.assertEqual(list(self.eval_dir.glob(".tmp_*")), [])

        # Enlace simbólico / junction en dir_corte se rechaza antes de ejecutar nada
        with patch.object(ev, "_es_enlace_o_junction", side_effect=lambda p: p.name == "ck_050"):
            with self.assertRaisesRegex(ValueError, "enlace simbólico|junction"):
                ev.evaluar_ejecucion(self.run_dir, self.eval_dir, forzar=True, runner=self._fake_runner([]))

        # --salida == run_dir, dentro de cualquier checkpoint (incluso con --cortes distinto) u otro run se rechaza
        with self.assertRaisesRegex(ValueError, "coincidir|sobrescribiría"):
            ev.evaluar_ejecucion(self.run_dir, self.run_dir, runner=self._fake_runner([]))
        with self.assertRaisesRegex(ValueError, "solapa"):
            ev.evaluar_ejecucion(self.run_dir, self.run_dir / "ck_010", cortes=("ck_100",), runner=self._fake_runner([]))

        otro_run = self.tmp / "otro_entrenamiento"
        crear_checkpoint(otro_run / "ck_010", self.tok_data)
        with self.assertRaisesRegex(ValueError, "ajenos a lm-eval"):
            ev.evaluar_ejecucion(self.run_dir, otro_run, cortes=("ck_010",), runner=self._fake_runner([]))
        self.assertTrue((otro_run / "ck_010" / "model.safetensors").is_file())

    def test_validacion_tokenizador_completa_y_lista_blanca_extra(self):
        # 1) model.dropout distinto en tokenizer.json -> rechazado
        tok_drop = json.loads(json.dumps(self.tok_data))
        tok_drop["model"]["dropout"] = 0.1
        (self.run_dir / "ck_010" / "tokenizer.json").write_text(json.dumps(tok_drop), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "tokenizer.json"):
            ev.evaluar_ejecucion(self.run_dir, self.eval_dir, runner=self._fake_runner([]))

        # 2) added_tokens: null -> ValueError limpio (no TypeError)
        tok_null = json.loads(json.dumps(self.tok_data))
        tok_null["added_tokens"] = None
        (self.run_dir / "ck_010" / "tokenizer.json").write_text(json.dumps(tok_null), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "added_tokens"):
            ev.evaluar_ejecucion(self.run_dir, self.eval_dir, runner=self._fake_runner([]))

        # 3) add_prefix_space=True o fast_tokenizer_files / additional_special_tokens en tokenizer_config.json -> rechazado
        crear_checkpoint(self.run_dir / "ck_010", self.tok_data)
        for cfg_malo, patron in (
            ({"bos_token": "<bos>", "eos_token": "<eos>", "add_prefix_space": True}, "add_prefix_space"),
            ({"bos_token": "<bos>", "eos_token": "<eos>", "fast_tokenizer_files": ["otro.json"]}, "fast_tokenizer_files"),
            ({"bos_token": "<bos>", "eos_token": "<eos>", "additional_special_tokens": ["<x>"]}, "additional_special_tokens"),
        ):
            with self.subTest(cfg=cfg_malo):
                (self.run_dir / "ck_010" / "tokenizer_config.json").write_text(json.dumps(cfg_malo), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, patron):
                    ev.evaluar_ejecucion(self.run_dir, self.eval_dir, runner=self._fake_runner([]))

        # 4) special_tokens_map.json con pad_token extra -> rechazado
        (self.run_dir / "ck_010" / "tokenizer_config.json").unlink()
        (self.run_dir / "ck_010" / "special_tokens_map.json").write_text(
            json.dumps({"bos_token": "<bos>", "eos_token": "<eos>", "pad_token": "<pad>"}),
            encoding="utf-8",
        )
        with self.assertRaisesRegex(ValueError, "pad_token"):
            ev.evaluar_ejecucion(self.run_dir, self.eval_dir, runner=self._fake_runner([]))

        # 5) Lista blanca de --model-args-extra bloquea tokenizer/peft/subfolder/prefix/max_length
        for malo in (
            "tokenizer=otro",
            "subfolder=foo",
            "peft=adaptador",
            "delta=weights",
            "max_length=4096",
            "prefix_token_id=0",
            "pretrained=/otro",
            "trust_remote_code=si",
        ):
            with self.subTest(extra=malo), self.assertRaises(ValueError):
                ev.parsear_model_args_extra(malo)

    def test_dry_run_solo_resumen_y_bpb_extremo(self):
        # BPB 1e24 y 10**400 producen ValueError gestionado (no InvalidOperation ni OverflowError)
        sub = self.eval_dir / "ck_010"
        sub.mkdir(parents=True)
        for extremo_val in (1e24, 10**400):
            with self.subTest(extremo=extremo_val):
                extremo = resultado_lmeval(BASELINE_BPB["ck_010"], self.frozen, pretrained=self.run_dir / "ck_010")
                extremo["results"]["spanislm_bpb_es"]["bits_per_byte,none"] = extremo_val
                (sub / "results_extremo.json").write_text(json.dumps(extremo), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "fuera de rango|formatear|inválido"):
                    ev.leer_resultado_corte(sub, self.frozen)

        # Muestras JSONL corruptas ('{') o con doc_id desplazados (1..n en vez de 0..n-1) -> rechazadas
        for lang in ("es", "ca", "gl", "eu"):
            n = self.frozen["languages"][lang]["n_docs"]
            (sub / f"samples_spanislm_bpb_{lang}_bad.jsonl").write_text("{\n" * n, encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "JSON inválido"):
            ev.validar_muestras_corte(sub, self.frozen)
        for lang in ("es", "ca", "gl", "eu"):
            n = self.frozen["languages"][lang]["n_docs"]
            (sub / f"samples_spanislm_bpb_{lang}_bad.jsonl").write_text(
                "".join(f'{{"doc_id": {i}}}\n' for i in range(1, n + 1)),
                encoding="utf-8",
            )
        with self.assertRaisesRegex(ValueError, "0\\.\\."):
            ev.validar_muestras_corte(sub, self.frozen)
        for p in sub.glob("samples_*.jsonl"):
            p.unlink()

        # Claves duplicadas con distinta capitalización en model_args -> rechazadas
        dup_args = resultado_lmeval(BASELINE_BPB["ck_010"], self.frozen, pretrained=self.run_dir / "ck_010")
        dup_args["config"]["model_args"]["dtype"] = "float32"
        dup_args["config"]["model_args"]["DTYPE"] = "bfloat16"
        (sub / "results_extremo.json").write_text(json.dumps(dup_args), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "duplicada"):
            ev.leer_resultado_corte(
                sub,
                self.frozen,
                ruta_modelo_esperada=self.run_dir / "ck_010",
                meta_esperada={"model_args_extra": {"dtype": "bfloat16"}},
            )

        # Sustituye por resultado válido con sidecar y prueba --dry-run
        (sub / "results_extremo.json").write_text(
            json.dumps(resultado_lmeval(BASELINE_BPB["ck_010"], self.frozen, pretrained=self.run_dir / "ck_010")),
            encoding="utf-8",
        )
        (self.eval_dir / ".meta_ck_010.json").write_text(
            json.dumps({
                "corte": "ck_010",
                "pretrained": str((self.run_dir / "ck_010").resolve()),
                "huella_checkpoint": ev.huella_checkpoint(self.run_dir / "ck_010"),
                "model_args_extra": {},
                "log_samples": False,
            }),
            encoding="utf-8",
        )
        dr = ev.evaluar_ejecucion(
            self.run_dir, self.eval_dir, dry_run=True, device="cuda:0", runner=self._fake_runner([])
        )
        self.assertEqual(dr["acciones"][0]["accion"], "reutilizar")
        self.assertEqual(dr["acciones"][1]["accion"], "ejecutar")
        self.assertIn("--device", dr["acciones"][1]["comando"])

        # Rellena los 4 restantes con rutas trasladadas y verifica --solo-resumen
        for corte in ev.CORTES[1:]:
            d = self.eval_dir / corte
            d.mkdir(parents=True)
            (d / "results_1.json").write_text(
                json.dumps(resultado_lmeval(BASELINE_BPB[corte], self.frozen, pretrained=f"/otra/maquina/{corte}")),
                encoding="utf-8",
            )
        res = ev.evaluar_ejecucion(self.tmp / "run_inexistente", self.eval_dir, solo_resumen=True)
        self.assertTrue(res["completo"])
        self.assertIn("**1,1688**", res["tabla_md"])

    def test_cli_end_to_end_con_stub_lm_eval(self):
        stub_dir = self.tmp / "stub_pkg"
        (stub_dir / "lm_eval").mkdir(parents=True)
        (stub_dir / "lm_eval" / "__init__.py").write_text("", encoding="utf-8")
        (stub_dir / "lm_eval" / "__main__.py").write_text(
            textwrap.dedent(
                f"""\
                import json, sys
                from pathlib import Path
                args = sys.argv[1:]
                out = Path(args[args.index("--output_path") + 1])
                model_args = json.loads(args[args.index("--model_args") + 1])
                assert model_args["prefix_token_id"] == 1 and type(model_args["prefix_token_id"]) is int
                corte = Path(model_args["pretrained"]).name
                scores = {BASELINE_BPB!r}[corte]
                frozen = json.loads(Path({str(MANIFEST)!r}).read_text(encoding="utf-8"))
                ver = frozen["version"].split("-", 1)[0].removeprefix("v")
                payload = {{
                    "config": {{"limit": None, "model_args": model_args}},
                    "versions": {{f"spanislm_bpb_{{l}}": ver for l in ("es", "ca", "gl", "eu")}},
                    "n-samples": {{
                        f"spanislm_bpb_{{l}}": {{
                            "original": frozen["languages"][l]["n_docs"],
                            "effective": frozen["languages"][l]["n_docs"],
                        }}
                        for l in ("es", "ca", "gl", "eu")
                    }},
                    "results": {{f"spanislm_bpb_{{l}}": {{"bits_per_byte,none": scores[l]}} for l in ("es", "ca", "gl", "eu")}},
                }}
                out.mkdir(parents=True, exist_ok=True)
                (out / "results_stub.json").write_text(json.dumps(payload), encoding="utf-8")
                """
            ),
            encoding="utf-8",
        )
        env = dict(os.environ)
        env["PYTHONPATH"] = str(stub_dir) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        proc = subprocess.run(
            [
                sys.executable,
                str(TOOLS / "evaluar_ejecucion.py"),
                str(self.run_dir),
                "--salida",
                str(self.eval_dir),
            ],
            text=True,
            capture_output=True,
            cwd=ROOT,
            env=env,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("**1,1688**", proc.stdout)
        self.assertTrue((self.eval_dir / "evolucion_bpb.json").is_file())
        self.assertTrue((self.eval_dir / "tabla_bpb.md").is_file())


if __name__ == "__main__":
    unittest.main()
