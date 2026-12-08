# Pasos del experimento

Un documento por paso, todos con la misma plantilla: **qué representa · datos y generación · variabilidad · balance de clases · entrenamiento · evaluación y compuerta · controles · estado**. El método completo y su justificación están en [`paper/paper.html`](../../paper/paper.html); el grafo con el estado de control de cada nodo, en [`pipeline.yaml`](../../pipeline.yaml). Las cifras salen siempre de un informe versionado en `experiments/`, que se cita en cada documento.

| Paso | Documento | Red | Representa |
|---|---|---|---|
| 0 | [00_lexico.md](00_lexico.md) | — | El vocabulario, su pronunciación y la opacidad de cada ortografía |
| — | [01_audio.md](01_audio.md) | — | El habla que el niño oyó antes de leer |
| 1 | [02_jueces.md](02_jueces.md) | TinyEars-Fonemas, TinyEars-Palabras | El lenguaje oral previo a la lectura |
| 2 | [03_tinyeyes.md](03_tinyeyes.md) | TinyEyes | Decodificar: imaginar el sonido de una letra |
| 3 | [04_tinyreader.md](04_tinyreader.md) | TinyReader | Síntesis y reparación: de la serie de sonidos a la palabra |
| — | [05_comparacion.md](05_comparacion.md) | — | El efecto de la ortografía entre idiomas |
| — | [06_espacios_latentes.md](06_espacios_latentes.md) | — | Complementario: cómo organizan los jueces fonemas y palabras, y a dónde van los errores de TinyReader |

## Cómo se corre cada cosa

Todas las corridas registran commit, versiones de paquetes, GPU y semilla, y se niegan a correr con cambios sin commitear (salvo `--allow-dirty`, que guarda el diff). Los checkpoints van a `runs/` (no versionado) y la copia citable a `experiments/` (versionada).

```bash
.venv/bin/python scripts/build_letter_rules.py                       # paso 0: reglas por letra
.venv/bin/python scripts/render_letters.py                           # letras para TinyEyes
.venv/bin/python scripts/run_judge.py words_eq3 --langs es fr en     # paso 1: jueces
.venv/bin/python scripts/build_centroids.py runs/judges/words_eq3/es/s0
.venv/bin/python scripts/run_step.py eyes rule --langs es fr en      # paso 2
.venv/bin/python scripts/run_step.py reader lectura oraculo --langs es fr en --seeds 0 1 2 3 4   # paso 3
.venv/bin/python scripts/analyze_latent.py                           # complementario: espacios latentes
```

Hardware: RTX 3080 de 12 GB; PyTorch 2.9, PyTorch Lightning 2.5.5, Python 3.14 (los DataLoader con procesos usan *forkserver*: los scripts que entrenan necesitan `if __name__ == "__main__":`).

## Documentos anteriores

`TESIS.md` (marco teórico, ya incorporado al paper), `PLAN_IPA.md`, `PLAN_DATOS.md` y `MIGRACION.md` quedan como registro de decisiones fechadas; lo vigente es lo que dicen estos documentos y el paper. `PREREGISTRO.md` no se reescribe: es el registro de la opacidad antes de entrenar.
