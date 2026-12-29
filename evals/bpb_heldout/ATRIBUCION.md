# Atribución del examen BPB

El examen está congelado y se puede redistribuir cumpliendo la licencia de cada parte.

| Parte | Documentos | Licencia | Qué hay que hacer al redistribuir |
|---|---:|---|---|
| Boletines oficiales (BOE, DOGC, DOG y BOPV) | 83 | Excluidos de propiedad intelectual (art. 13 TRLPI) | Nada obligatorio; se agradece citar la fuente |
| Artículos de Wikipedia (Persus) | 517 | CC BY-SA 4.0 | Crédito, enlace a la licencia y al original, y aviso de cambios |

## Wikipedia (CC BY-SA 4.0)

Cada artículo del examen procede de una revisión concreta de Wikipedia, con su URL permanente
(`oldid`) en el campo `source` de los JSONL. La lista completa está en
[`data/atribucion_wikipedia.jsonl`](data/atribucion_wikipedia.jsonl), una línea por artículo con
`id`, `lang`, `title`, `url`, `date`, `license` y `source_set`. El fichero se genera y verifica con:

```bash
python evals/bpb_heldout/tools/attribution_wikipedia.py
```

El tool comprueba contra `data/manifest.json` que no falta ningún artículo (517 en total) y que
todas las URL tienen su `oldid`. Con `--online` consulta además la API de Wikipedia para confirmar
que cada revisión existe y su título coincide (una petición por artículo, con pausa y reintentos).

## Cómo cumplir la licencia si redistribuyes los textos

- **Crédito**: cita a los contribuyentes de cada artículo (el historial está en la URL de cada
  revisión) y a Wikipedia.
- **Enlace a la licencia**: <https://creativecommons.org/licenses/by-sa/4.0/deed.es>.
- **Enlace al original**: la `url` de cada documento en el fichero de atribución.
- **Aviso de cambios**: los textos del examen son extractos sin modificar de la revisión citada;
  el sha256 de cada texto está en el JSONL del examen y en `data/manifest.json`.
- **Compartir igual**: cualquier obra derivada debe distribuirse también bajo CC BY-SA 4.0.

## Recuento por lengua

| Lengua | Boletines | Wikipedia | Total |
|---|---:|---:|---:|
| Español | 17 | 142 | 159 |
| Catalán | 14 | 103 | 117 |
| Gallego | 26 | 112 | 138 |
| Euskera | 26 | 160 | 186 |
| **Total** | **83** | **517** | **600** |
