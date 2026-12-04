# Migración de Streamlit a Next.js + FastAPI

> **Registro histórico (2026-12-04).** El diseño vigente está en [`paper/paper.html`](paper/paper.html) y en [`docs/pasos/`](docs/pasos/README.md); este documento se conserva por las decisiones fechadas que registra.

Plan de `pipeline-architect` (2026-11-23). El grafo del proceso está en `pipeline.yaml`; este archivo dice cómo lo muestra la app. Streamlit (`app.py`, `pages/`, `components/`) queda en el repo hasta que la app nueva cubra todo, y después se retira.

## Rutas

Con `output: "export"` no hay rutas dinámicas: idioma, modelo y corrida van en query string (`?lang=es&run=...`). El orden sigue el proceso de la conciencia fonológica: de lo sensorial a lo léxico.

| Ruta | Reemplaza a | Endpoints | Tarea larga |
|---|---|---|---|
| `/` | `app.py` | `GET /api/status` | no |
| `/pipeline` | `components/diagrams` | `GET /api/pipeline` | no |
| `/experimento` | 00 (diccionario, split, estado) | `GET /api/steps?group=experimento`, `GET /api/dictionaries`, `GET /api/params`, `PUT /api/params/{step}`, `GET /api/status` | no |
| `/datos/audio` | 01 + audio de 00 | `GET /api/datasets/audio`, `GET /api/datasets/audio/samples`, `GET /api/media/audio`, `GET /api/series/audio/preview`, `POST /api/runs {step: generate_audio}` | sí, cola CPU (gTTS, red) |
| `/datos/visual` | 02 + visual de 00 | `GET /api/datasets/visual`, `GET /api/datasets/visual/samples`, `GET /api/media/image`, `POST /api/runs {step: render_graphemes}` | sí, cola CPU |
| `/via-auditiva/fonemas` | 03 | `POST /api/runs {step: train_ears_phonemes}`, `GET /api/models?type=tiny_ears_phonemes`, `GET /api/results/{history,confusion,report,latent,samples}`, `POST /api/infer`, `GET /api/architecture?model=` | sí, GPU |
| `/via-auditiva/palabras` | 04 | igual, `train_ears_words` | sí, GPU |
| `/via-visual/grafemas` | 05 | igual, `train_eyes` | sí, GPU |
| `/lectura/g2p` | 06 | igual, `train_speller` | sí, GPU |
| `/lectura/p2w` | 07 | igual, `train_reader` | sí, GPU |
| `/lectura/recorrido` | nuevo; reemplaza los laboratorios de 06 y 07 | `POST /api/infer/read` | no |
| `/resultados/modelos` | 08 | `GET /api/models`, `GET /api/results/*` | no |
| `/resultados/transparencia` | 08 + `experiments/` (legado) | `GET /api/results/transparency` | planificado |
| `/corridas` | nuevo: cola y procedencia (`?id=`) | `GET /api/runs`, `GET /api/runs/{id}`, `GET /api/runs/{id}/history`, `POST /api/runs/{id}/cancel`, `POST /api/models/promote` | no |
| `/datos/diccionario` | nuevo: diccionario con el audio de Piper (`?lang=&id=&kind=&ph=`) | `GET /api/lexicon/{lang}`, `GET /api/lexicon/{lang}/entry/{id}`, `GET /api/audio/piper`, `GET /api/audio/piper/preview?marks=` | no |
| `/datos/fonemas` | nuevo: inventario de fonemas y `FONEMAS.md` | `GET /api/phonemes/{lang}`, `GET /api/phonemes/{lang}/samples`, `GET /api/docs/fonemas` | no |
| `/tesis` | nuevo: marco teórico (`TESIS.md`) | `GET /api/docs/tesis` | no |

Las pestañas de 03 a 07 (entrenar, resultados, laboratorio, arquitectura) son secciones de una misma ruta, dibujadas desde `/api/steps`.

## Endpoints

- `GET /api/steps` → `[{id, node_id, label, group, route, kind: generate|train|eval, long, queue: gpu|cpu, depends_on, params:[{key, label, type, default, min, max, step, choices, help, source}]}]`. Única fuente de rangos y textos; `node_id` = `id` del `pipeline.yaml`.
- `GET /api/pipeline` → el YAML como JSON.
- `GET /api/status` → conteos por idioma, modelo oficial por tipo e idioma, GPU libre u ocupada.
- `GET /api/dictionaries`, `GET /api/params`, `PUT /api/params/{step}` (422 si no pasa el esquema; el split suma 1).
- `POST /api/runs {step, params, languages, seeds, inputs:{<tipo>: run_id}}` → 202 `{batch_id, run_ids}`; una corrida por paso × idioma × semilla. Las dependencias se resuelven por `run_id`, no por `best_model.ckpt`.
- `GET /api/runs`, `GET /api/runs/{id}` (`status`, `progress`, `error`, `outputs`, `provenance: {commit, dirty, params, dataset_hash, input_runs, versions, started, finished}`), `GET /api/runs/{id}/history` (JSONL por época), `POST /api/runs/{id}/cancel`.
- Datos: `GET /api/datasets/audio?lang&kind=words|units`, `.../samples`, `GET /api/media/audio?sample_id`, `GET /api/series/audio/preview?sample_id&view=waveform|mel` (PNG, mel calculado en Python), `GET /api/datasets/visual?lang`, `.../samples?grapheme`, `GET /api/media/image?sample_id`.
- Modelos: `GET /api/models?type&lang`, `POST /api/models/promote {ckpt_id}`.
- Resultados: `GET /api/results/history|confusion|report|latent|samples?model&lang&run&split=test` (con `chance` y `provenance`; PCA en Python), `GET /api/results/transparency` (media y sd entre semillas, sin p-valores).
- Inferencia: `POST /api/infer` y `POST /api/infer/read` (`def`, no `async`; CPU si la GPU está ocupada). `GET /api/architecture?model`.

## Tareas largas (una RTX 3080)

- Worker en otro proceso con dos colas, `gpu` y `cpu`, de a una tarea.
- Por corrida: `runs/<id>/status.json`, `history.jsonl`, `provenance.json`, `log.txt`.
- `generate_audio` y `render_graphemes` reescriben `data/`: no arrancan si hay un entrenamiento que lee esos datos. Cada entrenamiento guarda `dataset_hash`.
- Orden: ears_ph, ears_w y eyes; después speller (eyes + ears_ph); después reader (speller + eyes + ears_w).
- `training/runner.py` recibe placeholders de Streamlit: pasa a un `progress_callback` que escribe a disco y un callback de Lightning que escribe el JSONL (reemplaza `RealTimePlotCallback`). Semilla con `pl.seed_everything`. Salida en `runs/<id>/`.

## Estado de los datos

En disco no hay `.wav`, `.jpg` ni `.ckpt`: sólo los `.ckpt.meta.json`. La app arranca sin corridas para mostrar y tiene que decirlo con claridad.

## Problemas detectados (no los arregla la migración salvo que se diga)

Errores de código:
1. `training/runner.py:46` usa `st.error` sin importar streamlit. (arreglado en 5538829)
2. `runner.evaluate_and_save` (rama reader): el código de embeddings y confusión queda después de un `continue`.
3. `evaluate_and_save` evalúa en val, el split que elige el checkpoint: el test no se usa.
4. `pages/06` no pasa `w_mse`; `runner.py:451` guarda `"structural_mse": w_perceptual`. (arreglado en 5538829)
5. `pages/00`: `new_ratios` sin definir si el split no suma 100; volumen guardado 1.7 > máximo 1.5.
6. Lo que se muestra (el `.meta.json` más reciente) y lo que se usa (`best_model.ckpt`) pueden no coincidir.
7. Los laboratorios de 06 y 07 reproducen un embedding como audio.

De método (decisión de la persona):
8. Los audios no se separan por idioma en disco ni en los bancos de centroides.
9. Los "fonemas" son grafemas; gTTS probablemente dice el nombre de la letra.
10. La partición no mide generalización (variaciones del mismo audio en train y test; P2W sobre palabras vistas).
11. TinyEars-palabras está en azar; ninguna cifra del lector es interpretable todavía.
12. Métricas de speller y reader en en/fr salen de otra versión del código; unidades % vs fracción.
13. Sin réplica: seed 42 fija, sin `seed_everything`.
14. Índice de opacidad escrito a mano, sin fuente.

## Hipótesis (del usuario, 2026-11-23)

El evento de conciencia fonológica que interesa es pasar de reconocer una serie de fonemas a la imagen auditiva de la palabra. Ese paso es más simple y directo cuanto más transparente es la ortografía: cuanto menos varía la pronunciación de cada grafema según la palabra. En español las palabras se dicen como se leen; en inglés lo escrito y lo dicho divergen, y aprender ese paso debería costar más.

Consecuencias para el diseño (a decidir antes de entrenar):
- La unidad fonológica es el **fonema** (IPA), no el nombre de la letra.
- La opacidad se **mide** (entropía H(fonema | grafema) sobre el vocabulario transcripto y alineado), no se escribe a mano: nodo `t_opacity`, planificado.
- El blanco de TinySpeller tiene que ser el fonema que el grafema tiene **en esa palabra**. Con un fonema fijo por grafema, como hoy, el modelo nunca ve la variabilidad que define la hipótesis, y es, fr y en quedan iguales por construcción.
- La app tiene que mostrar la opacidad medida al lado de cada resultado de transparencia.

El plan completo de este cambio, con fases, controles y decisiones pendientes, está en `PLAN_IPA.md`; de dónde salen las letras, los audios y los fonemas, en `PLAN_DATOS.md`.

## Preguntas abiertas

1. ~~¿Unidad fonológica?~~ Fonema IPA. Queda: ¿transcriptor (espeak-ng) y alineador?
2. ¿La dificultad se juzga en épocas hasta criterio, en exactitud en palabras no vistas / pseudopalabras, o en las dos?
3. ¿Cuántas semillas? ¿Qué criterio de "épocas hasta criterio"?
4. ¿El diccionario base está equiparado entre idiomas?
5. ~~¿Una sola voz de gTTS por idioma?~~ Decidido: Piper multivoz (`PLAN_DATOS.md` §6).
6. ¿TinyEyes aprende a segmentar dígrafos o se los da hechos?
7. ¿Codificación predictiva = MSE contra el centroide, o lazo top-down explícito?
8. ¿Hace falta el modo "resultados" publicado en `public/` desde el principio?
9. ¿`experiments/` se conserva como rama de comparación o se archiva?
