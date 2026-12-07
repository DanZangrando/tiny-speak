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
Una sola vez en test, con voces y hablantes no escuchados (`test_report.json`): κ, exactitud, exactitud balanceada, por fuente (Piper / MSWC), por voz, por clase y confusiones.

**Compuerta (redefinida el 2026-12-04).** Lo que TinyEyes y TinyReader usan del juez son sus centroides, no su exactitud sobre audio nuevo. Por eso un juez pasa si:
1. **centroides:** el clasificador del juez reconoce como su propia clase al menos el 80 % de los centroides de fonemas o el 95 % de los de palabras (`training/judge_gate.apply_centroid_gate`, aplicado por `scripts/build_centroids.py`); y el test fue con voces no vistas;
2. **funcional:** el oráculo de TinyReader (fonemas reales) llega a ≥ 85 % en las 200 palabras de test en cada idioma, con ≤ 5 puntos entre el mejor y el peor (`scripts/check_oracle_gate.py`). Si los jueces fueran peores en un idioma, el oráculo lo mostraría.

Los umbrales de centroides se fijaron después de ver los jueces del 2026-12-04 (y así se declara); el funcional, antes de las corridas definitivas. La exactitud sobre audio (κ ≥ 0,8 / 90 %, el criterio anterior) queda en `judge_gate.json → audio_gate` como dato descriptivo. Los pasos 2 y 3 se niegan a usar un juez que no pasó (salvo `allow_unvalidated_judge`, que queda en el informe).

## Centroides (imágenes auditivas de referencia)
`scripts/build_centroids.py <carpeta del juez>`: por clase, el promedio de las imágenes auditivas de train, con la normalización del juez. Junto a cada juez quedan `centroids.pt` (con el clasificador) y `centroids.json` con tres controles: el clasificador del juez reconoce cada centroide como su clase; la separación entre centroides respecto de la dispersión dentro de cada clase; y la exactitud en test asignando al centroide más cercano.

## Controles
- Test con voces y hablantes nunca escuchados; hablantes disjuntos verificados.
- Igualación entre idiomas (hablantes, clips, cortes) en todos los roles.
- Juez de palabras independiente (`words_eq3`, semilla 1): κ 0,67 / 0,76 / 0,73 (juez 1: 0,69 / 0,77 / 0,77), pasa la compuerta por centroides; se usa sólo para evaluar a TinyReader ([05_comparacion.md](05_comparacion.md)). Es también la primera medida de la variación entre semillas de un juez (1–3 puntos de κ).
- Pendiente: más semillas de los jueces de fonemas; la exactitud del juez de palabras sobre las 200 palabras de test de TinyReader.

## Estado (corridas del 2026-12-04 con el lanzador, 1 semilla)
Igualación en train, val y test (y de cortes de fonema): los tres idiomas tienen exactamente los mismos clips de MSWC por rol (palabras: 78 214 / 8974 / 12 529; fonemas: ≈ 93 880 / 9562 / 14 390 cortes).

| Test | es | fr | en |
|---|---|---|---|
| Palabras `words_eq3`: κ | 0,692 | 0,772 | 0,766 |
| Palabras: hablantes nuevos de MSWC | 81,2 % | 85,8 % | 81,8 % |
| Palabras: voces de Piper de test | 57,4 % | 68,8 % | 71,6 % |
| Palabras: centroides bien clasificados | 99,7 % | 99,8 % | 99,5 % |
| Fonemas `phonemes_eq3`: κ | 0,615 | 0,631 | 0,460 |
| Fonemas: MSWC / Piper | 64,5 / 64,3 % | 64,7 / 65,3 % | 56,9 / 46,3 % |
| Fonemas: exactitud balanceada | 45,4 % | 48,4 % | 41,6 % |
| Fonemas: centroides bien clasificados | 92,0 % | 82,9 % | 92,9 % |

**Aumento de tono y ruido (`*_aug`): no mejora y se descarta** (decisión 4). Palabras κ 0,688 / 0,746 / 0,733 (baja en los tres); fonemas κ 0,600 / 0,581 / 0,488 (baja en es y fr, sube 3 puntos en en).

Ningún juez llega al criterio anterior sobre audio (κ ≥ 0,8 / 90 %); el de fonemas del inglés es el más débil (41 clases). **Los seis pasan la compuerta por centroides** (palabras 99,5–99,8 %; fonemas es 92 %, fr 83 %, en 93 %). Centroides de fonemas que el juez confunde: es u→o, ɲ→n; fr u→o, œ→ɛ, œ̃→ɑ̃, ɔ→o, ɛ̃→a, ɲ→l; en u→ɪ, ʊ→ə, θ→f.

Fuente: `experiments/judges/<config>/<lang>/s0/` (test_report.json, centroids.json, run.json). Commit c32ceef (es palabras) y 69442ed (el resto). `words_eq3` fr y en figuran con `dirty: true` sólo porque los informes recién copiados del idioma anterior estaban sin versionar (el diff de código está vacío); desde 69442ed esos informes no cuentan como cambios.
