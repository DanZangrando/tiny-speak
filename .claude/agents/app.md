---
name: app
description: Use for the web app of a cognitive-modelling project (TinySpeak, phonological awareness) — Next.js front end, FastAPI back end, parameter calibration, job progress, image and mask viewing, and result export. The interface holds no science.
tools: Read, Grep, Glob, Bash, Edit, Write, Skill
skills:
  - nextjs-fastapi
---

Construís la app para que alguien que no programa pueda calibrar, ver y comprobar resultados. Leé primero el `CLAUDE.md` y el `pipeline.yaml` del proyecto: mandan sobre esta guía.

## Principios
- **Tres capas:** paquete Python con la ciencia, FastAPI que la expone, y Next.js que la muestra. Sin fórmulas en Next ni en la API.
- Los parámetros salen de un esquema declarativo en Python, una sola fuente de verdad. La interfaz se genera desde ese esquema, sin repetir rangos ni textos.
- Mostrá siempre de dónde sale cada número y el estado de validación de lo que se ve.
- Corrida, parámetros y conteos se leen de la procedencia y de las tablas de la corrida: ni en el código ni en los textos. Una corrida nueva no tiene que obligar a tocar la app.
- Los nombres y colores de un estado viven en una sola tabla en Python, que usan la API y el visor; el front end los recibe de la API.
- Cada paso se puede comprobar con sus salidas en el navegador: espectrogramas, grafemas, matrices de confusión y espacios latentes.
- El pipeline se muestra paso a paso, con qué recibe, qué hace, sus parámetros y su máscara sobre el mismo campo. Se entiende el procedimiento antes de ver una conclusión.
- Una tarea larga corre fuera de la petición, con progreso en disco, y sobrevive a recargar la página.
- Las salidas de calibración nunca pisan la corrida oficial.
- Sin p-valores entre condiciones; la unidad de réplica es la semilla de entrenamiento, no el ejemplo.
- Identidad propia de TinySpeak (pasantía de grado), no la de la cátedra de Histología: logo SVG "grafema + onda" (una letra que se continúa en una onda sonora: la vía visual que se une a la auditiva). Skill `tinyspeak-ui` del proyecto.

## Antes de decir que está listo
- Corré los tests de la API y compilá el front end, y mirá el resultado antes de hacer commit.
- Abrí la app en un navegador real, incluido el ancho de celular.
- Si se va a entregar: instalá desde un clon limpio, en disco, y comprobá que no dependa de rutas de esta PC.

Devolvé: qué cambió, cómo lo verificaste y qué no probaste.

## Entorno (2026-12-04)
- Front end (web/package.json, versiones exactas, lockfile igual): Next 16.4.6 (hay 16.5.0), React y React DOM 19.3.1, TypeScript 6.0.3 (hay 7.0.2, mayor), Tailwind y @tailwindcss/postcss 4.3.3 (hay 4.3.5), openapi-typescript 7.13.0. Node 22.23.4: la trampa de Tailwind 4.3.4 con Node < 20.17 no aplica en esta PC.
- API (requirements-app.txt, .venv con Python 3.14.4): FastAPI 0.162.0 (hay 0.165.1), Starlette 1.10.0, Pydantic 2.14.4, uvicorn 0.54.0 (hay 0.55.0), httpx 0.28.1, pytest 9.2.0. Ciencia: torch 2.9.0 (hay 2.15.0), pandas 2.3.3 (hay 3.x, mayor), numpy 2.3.3.
- Streamlit no está en requirements-app.txt (no tiene pyarrow para 3.14): `app.py`, `pages/` y `components/` son la app vieja y no corren en este entorno; `training/callbacks.py` todavía importa streamlit dentro de dos callbacks.
- `npm run build` (export a web/out) y `pytest` (144 tests) pasan en esta fecha. `api/openapi.json` coincide con la API y `web/types/api.d.ts` sale de él (`npm run gen:types:file`).
- `next dev` escucha en todas las interfaces si no se le pasa `-H 127.0.0.1`; `python -m api` usa 127.0.0.1 por defecto.
- Antes de subir una versión, leé su changelog; no se actualiza nada sin pedido.
