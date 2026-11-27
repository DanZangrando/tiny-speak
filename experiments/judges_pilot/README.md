# Piloto de los jueces (F3), español, 2026-11-27

Primera corrida de `training.runner.train_judge` con el audio de Piper (`training/piper_dataset.py`). No es la corrida de F3: un idioma, una semilla, sin ajustar nada. Sirve para ver si el entrenamiento anda y dónde está el problema. Los checkpoints no se guardaron; cada carpeta tiene `test_report.json`, `judge_gate.json` y `history.jsonl`.

**Partición:**
- **train:** 2 voces (claude F, davefx M), variaciones v00–v03.
- **val:** las mismas 2 voces, variación v04.
- **test:** 2 voces que el juez nunca escuchó (daniela F, sharvard M).

| Corrida | Épocas, lr, lote | Val (voces vistas) | Test (voces no vistas) | Compuerta |
|---|---|---|---|---|
| `es_phonemes`: juez 1, 25 clases | 15, 1e-3, 64 | 92,3 % | 52,7 % (κ = 0,49) | no pasa (κ ≥ 0,8) |
| `es_words`: juez 2, 1200 clases | 30, 1e-3, 64 | 0,08 % (azar) | 0,08 % | no pasa (≥ 90 %) |
| `es_words_lr0.0003` | 15, 3e-4, 32 | 21,6 % (subiendo) | 1,4 % | no pasa |

**Lectura:**
- **Juez 1:** aprende bien los fonemas de las voces que escuchó (92 %), pero en voces nuevas cae a la mitad. Las confusiones son sobre todo de vocales (i → l, o → a, e → a) y de nasales (n → m): justo lo que más depende del timbre y del tracto vocal de cada hablante. Con 2 voces de entrenamiento el juez aprende las voces, no los fonemas.
- **Juez 2 con lr 1e-3:** no aprende ni las palabras de train; predice siempre la misma palabra. Con lr 3e-4 empieza a aprender, lento: 8 ejemplos por palabra (2 voces × 4 variaciones) y 1200 clases. En voces nuevas, 1,4 % (17 veces el azar, lejos del 90 %).
- **Conclusión:** antes de entrenar los tres idiomas hay que resolver la generalización a voces nuevas. Opciones, de menor a mayor cambio:
  1. normalizar cada espectrograma por hablante o por enunciado (CMVN);
  2. aumentar los datos al entrenar (perturbación de velocidad y de tono, SpecAugment);
  3. más voces por idioma (Piper no tiene más voces francesas que pasen el filtro);
  4. validación cruzada dejando una voz afuera, para usar las 4 voces en el entrenamiento.
