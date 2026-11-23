# TinySpeak

Modelo computacional de la conciencia fonológica y la adquisición de la lectura (español, francés e inglés). Pasantía de grado.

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

---

## Estructura heredada (descripción original)

TinySpeak es un experimento de modelado cognitivo que explora la adquisición del lenguaje y la lectura desde una perspectiva 100% personalizada y modular. Basado en la teoría de la **Codificación Predictiva**, el sistema integra vías auditivas (TinyEars) y visuales (TinyEyes) para simular el aprendizaje de la lectura.

## 🏗️ Estructura del Proyecto (Refactorizada)

La arquitectura ha sido simplificada y centralizada para máxima prolijidad y modularidad:

```text
.
├── 📁 components/              # Componentes UI de Streamlit (Premium Aesthetics)
├── 📁 data/                    # Activos estáticos, Datasets y Configuración
│   ├── 📁 audios/              # Dataset auditivo (fonemas/palabras)
│   ├── 📁 checkpoints/         # Pesos de modelos y metadatos (Gros de la IA)
│   ├── 📁 visual/              # Dataset visual (grafemas)
│   └── 📄 master_dataset_config.json  # Configuración maestra (Verdad Absoluta)
├── 📁 experiments/             # Resultados, Métricas y Logs
│   ├── 📁 logs/                # Logs de entrenamiento (Lightning)
│   ├── 📁 metrics/             # Reportes JSON de rendimiento
│   └── 📄 informe_final.md     # Hallazgos y conclusiones
├── 📁 models/                  # Arquitecturas 100% Custom (No Black-Boxes)
│   ├── 📄 tiny_ears.py         # Vía Auditiva (V1, V2, Transformer)
│   ├── 📄 tiny_eyes.py         # Vía Visual (V1, V2, V4, IT)
│   └── 📄 tiny_reader.py       # Interfaz G2P y P2W (Seq2Seq)
├── 📁 pages/                   # Módulos de la aplicación Streamlit (01-08)
├── 📁 training/                # Motor de entrenamiento y lógica de datos
├── 📁 utils/                   # Herramientas de soporte y procesamiento
├── 📄 app.py                   # Dashboard Principal (TinyDashboard)
└── 📄 requirements.txt         # Dependencias del proyecto
```

## 🧠 Arquitecturas Tiny

- **TinyEars**: Procesa audio bruto y espectrogramas para identificar fonemas y palabras.
- **TinyEyes**: Procesa imágenes de grafemas simulando el flujo ventral de la corteza visual humana.
- **TinySpeller (Stage 1 G2P)**: Aprende a asociar grafemas visuales con sus correspondientes "imágenes fonémicas".
- **TinyReader (Stage 2 P2W)**: Acceso léxico completo. De sonidos imaginados a significados de palabras.

## Cómo empezar con Streamlit (en retiro)

1. Con Python 3.12/3.13: `pip install -r requirements.txt`
2. `streamlit run app.py`

---
*Este proyecto ya no depende de modelos pre-entrenados como Wav2Vec o CorNet. Todo el aprendizaje ocurre desde cero dentro del ecosistema TinySpeak.*