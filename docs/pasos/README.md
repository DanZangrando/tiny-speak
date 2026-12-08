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

## El experimento: una corrida de punta a punta

Los resultados que se citan (paper, app, reuniones) salen **sólo** de una corrida completa del experimento, con número:

```bash
.venv/bin/python scripts/run_experiment.py            # EXP-NNN: configs/experiment/completo.json, ~3 h en la RTX 3080
.venv/bin/python scripts/run_experiment.py --prueba   # PRUEBA-NNN: pocas épocas, sólo para ver que todo corre (no se cita)
```

- Exige el árbol de git limpio; el commit queda en `corridas/<ID>/manifest.json`, junto con las huellas de las entradas y de cada configuración.
- Corre todas las etapas en orden (reglas → letras → jueces → centroides y compuertas → TinyEyes → TinyReader y controles → compuerta del oráculo → análisis → espacios latentes → paquete), cada una en su proceso, dentro de `corridas/<ID>/`. Ninguna etapa lee resultados de otra corrida ni de la exploración (`workspace.py`).
- Durante la corrida, cada lanzador comprueba que el código y las configuraciones sean los del commit de inicio. Se pueden commitear documentos o la app; no código.
- Si una etapa falla, la corrida queda `fallida` y no se retoma: se corrige y se corre una nueva. Nunca hay dos a la vez; una que se cortó queda `interrumpida`.
- Al final publica el paquete de resultados (tablas, comparaciones, espacios latentes, figuras y paper) para mirarlo en cualquier computadora sin GPU.

## Exploración: cada paso por separado

Para reentrenar con otros parámetros y probar, siguen los lanzadores de cada paso (y la app en modo procesamiento). Escriben en `runs/` y `experiments/` del repo, fuera de las corridas del experimento, y **no se citan**.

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
