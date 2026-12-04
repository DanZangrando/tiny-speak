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
- Hoy no hay `.wav`, `.jpg` ni `.ckpt` en disco: la app arranca igual y dice qué falta generar (*Datos → Audio* e *Imágenes*).

### Desarrollo

```bash
.venv/bin/uvicorn api.main:app --reload --port 8000   # API
.venv/bin/python -m api.worker                        # worker (otra terminal)
cd web && npm run dev                                 # http://localhost:3000, /api va a :8000 por rewrites
```

- Tipos TypeScript desde el OpenAPI: `.venv/bin/python -m api.export_openapi && cd web && npm run gen:types:file`.
- Tests: `.venv/bin/python -m pytest -q tests/` (la API se prueba con un doble del cálculo: `TINYSPEAK_FAKE_COMPUTE=1`).
- Los rangos y textos de los parámetros viven sólo en `api/schema.py`; los colores de estados e idiomas, en `api/states.py`.

## Streamlit (en retiro)

`app.py`, `pages/` y `components/` quedan en el repo hasta que la app nueva cubra todo, y después se retiran. No se mantienen.
Streamlit 1.51 pide `pyarrow<22`, que no tiene rueda para Python 3.14: para correrla hace falta Python 3.12 o 3.13 con `pip install -r requirements.txt` y `streamlit run app.py`.
