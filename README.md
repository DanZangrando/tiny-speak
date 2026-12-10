# TinySpeak

Modelo computacional de la síntesis fonémica en la adquisición de la lectura, en español, francés e inglés. Pasantía de grado.

**Pregunta:** ¿aprender a pasar de una serie de fonemas imaginados a partir de letras a la imagen auditiva de la palabra cuesta más cuanto más opaca es la ortografía?

**Modelo (cuatro redes, tres pasos):**
1. **TinyEars-Fonemas** y **TinyEars-Palabras**: jueces auditivos entrenados con habla (Piper + MSWC) y congelados; representan el lenguaje oral previo a la lectura.
2. **TinyEyes**: imagen de una letra suelta → sonido imaginado por regla, en el espacio del juez de fonemas.
3. **TinyReader**: serie de sonidos imaginados → imagen auditiva de la palabra, juzgada por el juez de palabras; se mide en 200 palabras que conoce de oído y nunca leyó, frente a una condición con los fonemas reales (oráculo).

| Dónde | Qué |
|---|---|
| [`paper/paper.html`](paper/paper.html) ([PDF](paper/paper.pdf)) | El método y su justificación (borrador con la forma final) |
| [`docs/pasos/`](docs/pasos/README.md) | Un documento por paso: qué representa, datos, variabilidad, balance, entrenamiento, evaluación, controles y estado |
| [`pipeline.yaml`](pipeline.yaml) | El grafo del experimento con el estado de control de cada nodo |
| [`PREREGISTRO.md`](PREREGISTRO.md) | La opacidad medida y registrada antes de entrenar |
| `configs/` | La configuración de cada corrida (jueces, TinyEyes, TinyReader) |
| `experiments/` | Los informes citables de cada corrida (las cifras salen de acá) |
| [`referencias.md`](referencias.md) | Bibliografía revisada |

`TESIS.md`, `PLAN_IPA.md`, `PLAN_DATOS.md`, `MIGRACION.md`, `FONEMAS.md` y `walkthrough.md` son registros fechados de decisiones anteriores; lo vigente está en el paper y en `docs/pasos/`.

## Cómo revisar este trabajo

El paper, la aplicación y el código están en este repositorio, y se corresponden uno a uno (paper, sección «Cómo revisar este trabajo»). Hay tres maneras de revisarlo, de menos a más exigente:

1. **Ver los resultados, sin instalar nada pesado** (sólo Python 3): `python3 ver_resultados.py`. Abre la app en modo resultados en el **Recorrido**: el trabajo entero resumido para presentarlo (la pregunta, el modelo, las palabras y su opacidad, los grafemas, las reglas por letra, el audio de Piper y MSWC fonema por fonema, los entrenamientos y el resultado central), con sus datos en `web/public/recorrido/` (`scripts/publish_recorrido.py`). Desde la barra se llega al resto: las tablas y figuras de la corrida citable (EXP-002), el paper y muestras de los datos. En *Datos → Segmentación en fonemas* se escuchan y se ven, sobre el mismo espectrograma de mel que usa el juez, 40 palabras por idioma con 4 voces de Piper y 2 hablantes reales de MSWC, cada una con los límites de sus fonemas; cada fonema se reproduce como el corte con que se entrenó el juez.
2. **Explorar con la API** (Python + Node, y `data/` completo, unas decenas de GB que no van al repositorio): la app en modo procesamiento (ver «App nueva» más abajo).
3. **Reproducir el experimento** (GPU de 12 GB): generar los datos y correr `scripts/run_experiment.py`, que hace todas las etapas desde un commit limpio en unas 3,5 horas y publica el paquete de resultados.

| Paper | App | Código | Cifras (en `corridas/EXP-002/`) |
|---|---|---|---|
| §3 El modelo | Método → Modelo y pasos | `models/`, `training/` | `configs/` |
| §4.1–4.2 Vocabulario, alineación y opacidad | Datos → Vocabulario y opacidad · Reglas por letra | `scripts/build_lexicon.py`, `build_letter_rules.py` | `PREREGISTRO.md`, `experiments/letter_rules/` |
| §4.3 Voces y variaciones | Datos → Audio · Diccionario y voces | `scripts/generate_audio_piper.py` | `data/audios/*/report.json` |
| §4.4 Segmentación en fonemas | Datos → Segmentación en fonemas · Fonemas | `generate_audio_piper.py`, `align_mswc_phonemes.py` | `web/public/muestras/segmentacion/` |
| §7.1 Jueces y compuerta | Entrenamiento → 1 · Jueces · Compuerta · Centroides | `scripts/run_judge.py`, `build_centroids.py` | `experiments/judges/` |
| §7.2 TinyEyes | Entrenamiento → 2 · TinyEyes | `training/step2_eyes.py` | `experiments/eyes/` |
| §7.3–7.4 TinyReader y efecto ortográfico | Resultados → Entre idiomas · Entrenamiento → 3 · TinyReader | `training/step3_reader.py`, `scripts/analyze_transparency.py` | `experiments/reader/`, `transparency/` |
| §7.6 Espacios de los jueces | Resultados → Espacios latentes | `scripts/analyze_latent.py` | `experiments/latent/` |
| §7.7 Análisis estadístico | (paper) | `scripts/analyze_statistics.py`, `utils/glmm.py` | `experiments/estadistica/` |
| §7.8 Autoencoder | (paper) | `scripts/analyze_autoencoder.py` | `experiments/autoencoder/` |
| La corrida | Resultados → Experimento | `scripts/run_experiment.py` | `manifest.json` |

Las figuras del paper salen todas de `scripts/paper_figures.py` (más `scripts/figures_data.py` para las de datos), con el estilo de `utils/figstyle.py`: los mismos colores por idioma que la app (español `#1f8a70`, francés `#7a5cc2`, inglés `#d9622b`, validados para daltonismo). El PDF se arma con Chrome desde `paper/paper.html`, y `scripts/check_pdf_layout.py` avisa si una figura deja un hueco en la página anterior.

## Mirar los resultados en cualquier computadora (sin GPU)

Cada corrida del experimento (`scripts/run_experiment.py`, número `EXP-NNN`) termina publicando su **paquete de resultados**: las respuestas de la API que usan las páginas (tablas, informes de test, comparación entre idiomas, espacios latentes, método, paper), las figuras de la corrida y su manifiesto (fechas, commit, parámetros, huellas de entradas, pesos y de cada archivo). Queda en `corridas/<ID>/paquete/`, en `web/public/paquete/<ID>/` y en el visor `visor/paquete/<ID>/`. Las corridas `PRUEBA-NNN` también se publican, marcadas como no citables, pero no se versionan.

Para mirarlo en una laptop (en una reunión), después de `git clone` (o `git pull`), elegí uno de estos dos caminos:

1. **Sólo con Python 3** (sin Node, sin torch, sin instalar nada):
   ```bash
   python3 ver_resultados.py          # sirve visor/ en http://127.0.0.1:<puerto libre>/ y abre el navegador
   ```
2. **Con Node 22**, sin la API:
   ```bash
   cd web && npm ci && npm run resultados    # http://127.0.0.1:3001 (lee web/public/paquete/)
   ```

La barra de arriba dice que es el **modo resultados**, qué corrida se mira (selector), si es citable o de prueba, las fechas de la corrida y de la publicación y el commit. Nada que necesite la API aparece (lanzar, parámetros, cancelar, filtrar el audio); si una página pide algo que no está en el paquete, lo dice. *Resultados → Experimento* muestra el manifiesto, las etapas con su log, las figuras y el paper. Las imágenes son para mirar; las cifras salen de las tablas.

Para escuchar y mirar los datos sin `data/` (los ~23 GB de audio no se versionan), el repositorio trae **muestras de datos** en `web/public/muestras/` (unos 50 MB, versionados):

- `segmentacion/` (~15 MB): 40 palabras de entrenamiento por idioma, cada una con 4 voces de Piper y 2 clips de MSWC a 16 kHz y los límites de cada fonema, la alineación letra → fonemas y la lectura por regla. La usa *Datos → Segmentación en fonemas*. Se regenera con `.venv/bin/python scripts/publish_segmentation_samples.py`.
- el resto (~37 MB): las primeras entradas del diccionario con 2 variaciones por voz y sus cortes de fonema, cortes de cada fonema, la primera vista de cada tipo de audio (Piper y MSWC), 8 imágenes de cada letra por partición y el piloto de Piper (WAV originales). Se regenera con `.venv/bin/python scripts/publish_samples.py`.

No son resultados de una corrida: son una selección fija de las entradas.

Para llevarlo a otra computadora sin clonar el repo: `dist/TinySpeak-visor.zip` (no se versiona) trae el visor, los paquetes EXP y las muestras; en macOS se abre con doble clic en «Abrir TinySpeak.command» (necesita `python3`).

- Publicar a mano: `.venv/bin/python scripts/publish_results.py --experiment EXP-001` (o `PRUEBA-002`). Por defecto, el último `EXP` completo. Un `EXP` fallido o interrumpido no se publica.
- Regenerar el visor después de cambiar la web: `cd web && npm run build:resultados` (export estático a `web/out-resultados/` y de ahí a `visor/`). Publicar una corrida nueva no exige regenerarlo: el script copia el paquete también a `visor/paquete/`.
- Después de publicar un `EXP`, commitear `web/public/paquete/`, `visor/paquete/` y `corridas/<ID>/`: así lo recibe quien hace `git pull`.

## App nueva: Next.js + FastAPI

Tres capas: la ciencia en `models/`, `training/` y `utils/`; la API en `api/` (FastAPI); la interfaz en `web/` (Next.js, App Router). El método está en `pipeline.yaml` y el plan de la migración en `MIGRACION.md`.

### Instalar (una vez)

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements-app.txt      # torch, Lightning, FastAPI… (sin Streamlit)
cd web && npm ci && npm run build; cd ..           # genera web/out (estático)
```

> Aviso: con `next` 16.4.4 (versión fijada) `next build` compila y exporta `web/out` completo, pero termina con código 1 por un aviso de seguridad de Next (GHSA-mfr8-8qww-v76h, GHSA-vc7v-qv4w-wrv8, GHSA-7qx7-33qx-rqx2; corregidos en 16.4.6). Afectan `use cache` y la optimización de imágenes, que esta app no usa. Subir la versión es una decisión pendiente.

### Usar

```bash
.venv/bin/python -m api            # API + worker + app en http://127.0.0.1:8000 (abre el navegador)
```

- `python -m api --no-browser` no abre el navegador; `--no-worker` no lanza el worker (se puede correr aparte con `.venv/bin/python -m api.worker`).
- Las tareas largas (generar datos, entrenar) corren en el worker, en otro proceso, con dos colas de a una tarea (`gpu` y `cpu`). El estado de cada corrida queda en `runs/<id>/` (`status.json`, `history.jsonl`, `provenance.json`, `log.txt`) y sobrevive a recargar la página o reiniciar.
- Una corrida nueva nunca pisa la oficial: se promueve desde *Resultados → Modelos* o *Corridas*.
- *Resultados → Experimento* lista las corridas de `corridas/` (estado por etapa, duración, log) y lanza otra (`EXP` o `PRUEBA`) como tarea de la cola `gpu`: exige el árbol de git limpio y nunca corre dos a la vez. Al terminar publica el paquete de resultados.
- Hoy no hay `.wav`, `.jpg` ni `.ckpt` en disco: la app arranca igual y dice qué falta generar (*Datos → Audio* e *Imágenes*).

### Desarrollo

```bash
.venv/bin/uvicorn api.main:app --reload --port 8000   # API
.venv/bin/python -m api.worker                        # worker (otra terminal)
cd web && npm run dev                                 # http://localhost:3000, /api va a :8000 por rewrites
```

- Tipos TypeScript desde el OpenAPI: `.venv/bin/python -m api.export_openapi && cd web && npm run gen:types:file`.
- Tests: `.venv/bin/python -m pytest -q tests/` (la API se prueba con un doble del cálculo: `TINYSPEAK_FAKE_COMPUTE=1`). `tests/test_visor.py` recorre el visor con Chrome sin ventana y falla si alguna página pide `/api` (se salta sin Chrome).
- La clave de cada consulta en el paquete es la misma en Python (`api/package_key.py`) y TypeScript (`web/components/packageKey.ts`): vectores compartidos en `tests/fixtures/package_keys.json` (`npm run test:keys`).
- Los rangos y textos de los parámetros viven sólo en `api/schema.py`; los colores de estados e idiomas, en `api/states.py`.

## Streamlit (en retiro)

`app.py`, `pages/` y `components/` quedan en el repo hasta que la app nueva cubra todo, y después se retiran. No se mantienen.
Streamlit 1.51 pide `pyarrow<22`, que no tiene rueda para Python 3.14: para correrla hace falta Python 3.12 o 3.13 con `pip install -r requirements.txt` y `streamlit run app.py`.
