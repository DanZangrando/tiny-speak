# Paso 1 · Jueces auditivos (TinyEars-Fonemas y TinyEars-Palabras)

## Qué representa
El lenguaje oral del niño antes de leer: reconoce los fonemas y las palabras de oído. Los jueces se entrenan primero y se **congelan**; su espacio interno da el blanco (la *imagen auditiva*) y la medida de los pasos 2 y 3.

## Modelo
`models/tiny_ears.py`: espectrograma de mel (80 bandas) → 3 capas convolucionales 1D → Transformer de 2 capas (4 cabezas, dimensión 256) → promedio enmascarado sobre el tiempo → clasificador lineal. La **imagen auditiva** de un enunciado es ese promedio (`TinyEars.embed`), la entrada exacta del clasificador. La escala de mel emula la tonotopía de la cóclea; la convolución detecta patrones locales de tiempo y frecuencia. Normalización por hablante: media y desvío del log-mel de toda la voz (no del enunciado).

## Datos
- Fonemas: cortes de Piper (y del pool para clases raras) + cortes de MSWC igualados. Clases: los fonemas del idioma + `sil`.
- Palabras: las 1200 palabras del vocabulario como clases (8 ejemplos de Piper por palabra en train) + clips de MSWC igualados.
- Partición: voces de Piper y hablantes de MSWC distintos en train, val y test (ver [01_audio.md](01_audio.md)).

## Entrenamiento
`scripts/run_judge.py <config>` con `configs/judges/*.json` (llama a `training/runner.train_judge`):

| Config | Juez | Épocas | lr | Igualación | Aumento |
|---|---|---|---|---|---|
| `words_eq3` | palabras | 10 | 3e-4 | train, val, test | no |
| `words_eq3_aug` | palabras | 10 | 3e-4 | train, val, test | tono + ruido |
| `phonemes_eq3` | fonemas | 15 | 1e-3 | train, val, test + cortes | no |
| `phonemes_eq3_aug` | fonemas | 15 | 1e-3 | idem | tono + ruido |

Lote 64, normalización por hablante, TF32, `deterministic="warn"`, el checkpoint con menor `val_loss`. Las configuraciones `*_mswc_eq` y `phonemes_piper` reproducen las rondas 5–7 del piloto.

## Evaluación y compuerta
Una sola vez en test, con voces y hablantes no escuchados (`test_report.json`): κ, exactitud, exactitud balanceada, por fuente (Piper / MSWC), por voz, por clase y confusiones. Compuerta (`training/judge_gate.py`): fonemas κ ≥ 0,8; palabras ≥ 90 %. **Decisión abierta:** sobre qué hablantes se exige (MSWC es más estable que 2 voces de Piper), si los umbrales son absolutos o relativos al azar, y si se agrega el criterio de centroides.

## Centroides (imágenes auditivas de referencia)
`scripts/build_centroids.py <carpeta del juez>`: por clase, el promedio de las imágenes auditivas de train, con la normalización del juez. Junto a cada juez quedan `centroids.pt` (con el clasificador) y `centroids.json` con tres controles: el clasificador del juez reconoce cada centroide como su clase; la separación entre centroides respecto de la dispersión dentro de cada clase; y la exactitud en test asignando al centroide más cercano.

## Controles
- Test con voces y hablantes nunca escuchados; hablantes disjuntos verificados.
- Igualación entre idiomas (hablantes, clips, cortes) en todos los roles.
- Pendiente: un segundo juez de otra semilla, nunca usado en la pérdida, para evaluar sin circularidad; la varianza entre semillas de los jueces; la exactitud del juez de palabras sobre las 200 palabras de test de TinyReader.

## Estado (piloto, una semilla, árboles sin commitear: se repiten con el lanzador)
| | es | fr | en |
|---|---|---|---|
| Palabras, hablantes nuevos de MSWC | 82,9 % | 86,4 % | 82,1 % |
| Palabras, total | 69,9 % | 81,7 % | 80,6 % |
| Fonemas, voces Piper de test (sólo Piper) | 55 / 59 % | 65 / 70 % | 46 / 55 % |
| Fonemas, voces Piper de test (+ MSWC) | 57 / 70 % | 62 / 69 % | 38 / 52 % |
| Centroides de fonemas bien clasificados | 88 % | — | — |
| Centroides de palabras bien clasificados | 99,8 % | 99,7 % | — |

Ningún juez pasa la compuerta. Fuente: `experiments/judges_pilot/README.md` (rondas 5–7) y los `centroids.json` del piloto.
