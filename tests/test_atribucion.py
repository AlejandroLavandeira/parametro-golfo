"""Pruebas del tool de atribución de Wikipedia con datos sintéticos y el examen real."""
import os
import subprocess
import sys
import unittest
from hashlib import sha256
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[1] / "evals/bpb_heldout/tools"
sys.path.insert(0, str(TOOLS))

import attribution_wikipedia as atrib  # ty: ignore[import-not-found]


def run_tool(name, *args):
    return subprocess.run([sys.executable, TOOLS / name, *args], capture_output=True,
                          encoding="utf-8", env={**os.environ, "PYTHONUTF8": "1"})


def doc(lang, oldid, text, domain="wikipedia"):
    return {"id": f"wiki-{lang}-{oldid}", "lang": lang, "domain": domain,
            "source": f"https://{lang}.wikipedia.org/w/index.php?oldid={oldid}",
            "date": "2026-01-01", "title": f"Título {oldid}", "text": text,
            "source_set": "persus_v1", "sha256": sha256(text.encode("utf-8")).hexdigest()}


def manifiesto(docs):
    """Un manifest mínimo con las huellas en orden y el recuento de wikipedia por lengua."""
    man = {"languages": {}}
    for lang in atrib.LANGS:
        de_lengua = [d for d in docs if d["lang"] == lang]
        man["languages"][lang] = {
            "doc_sha256": [sha256(d["text"].encode("utf-8")).hexdigest() for d in de_lengua],
            "by_domain": {"wikipedia": {"n_docs": sum(d["domain"] == "wikipedia" for d in de_lengua)}},
        }
    return man


class Comprobar(unittest.TestCase):
    def setUp(self):
        self.docs = [doc(lang, 1000 * (i + 1), f"{lang} texto de prueba número {i}")
                     for lang in atrib.LANGS for i in range(2)]

    def test_examen_valido(self):
        self.assertEqual(atrib.comprobar(self.docs, manifiesto(self.docs)), [])

    def test_articulo_sustituido_por_duplicado(self):
        """Sustituir un artículo por una copia de otro de su lengua debe fallar."""
        atacado = [dict(d) for d in self.docs]
        wiki_es = [d for d in atacado if d["lang"] == "es" and d["domain"] == "wikipedia"]
        wiki_es[0].update(text=wiki_es[1]["text"], sha256=wiki_es[1]["sha256"])
        self.assertNotEqual(atrib.comprobar(atacado, manifiesto(self.docs)), [])

    def test_articulo_ausente(self):
        docs = [d for d in self.docs if d["id"] != "wiki-gl-2000"]
        self.assertNotEqual(atrib.comprobar(docs, manifiesto(self.docs)), [])

    def test_url_invalida_y_de_otra_lengua(self):
        docs = [dict(d) for d in self.docs]
        docs[0]["source"] = "https://es.wikipedia.org/wiki/Algo"
        docs[1]["source"] = docs[1]["source"].replace("es", "ca")
        self.assertEqual(len(atrib.comprobar(docs, manifiesto(self.docs))), 2)

    def test_campo_ausente(self):
        docs = [dict(d) for d in self.docs]
        del docs[0]["title"]
        self.assertNotEqual(atrib.comprobar(docs, manifiesto(self.docs)), [])

    def test_id_repetido(self):
        docs = [dict(d) for d in self.docs]
        docs[1]["id"] = docs[0]["id"]
        self.assertNotEqual(atrib.comprobar(docs, manifiesto(self.docs)), [])


class ExamenReal(unittest.TestCase):
    def test_la_herramienta_valida_el_examen_publicado(self):
        result = run_tool("attribution_wikipedia.py", "--sin-salida")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("517", result.stdout)
        self.assertIn("ATRIBUCION: ok", result.stdout)


if __name__ == "__main__":
    unittest.main()
