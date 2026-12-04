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
| `es_phonemes_cmvn`: normalización por enunciado | 15, 1e-3, 64 | 85,4 % | 43,0 % (κ = 0,39) | no pasa |
| `es_phonemes_cmvn_aug`: + SpecAugment + velocidad 0,85–1,15 | 15, 1e-3, 64 | 57,6 % | 40,4 % (κ = 0,36) | no pasa |
| `es_phonemes_voicenorm`: normalización por hablante | 15, 1e-3, 64 | 91 % | **56,5 % (κ = 0,53)** | no pasa |
| `es_phonemes_voicenorm_speed`: + velocidad 0,85–1,15 | 30, 1e-3, 64 | 89 % | 56,0 % (κ = 0,53) | no pasa |
| `es_words_voicenorm`: normalización por hablante | 30, 3e-4, 32 | 97 % | **20,9 %** | no pasa |
| `es_words_mswc`: + habla real de MSWC (6412 hablantes de train) | 10, 3e-4, 64 | 86 % | **71,7 %** (MSWC 84 %; daniela 41 %, sharvard 70 %) | no pasa |
| `fr_words_mswc`: francés, igual que el anterior (7700 hablantes de train) | 10, 3e-4, 64 | 88,5 % | **86,4 %** (MSWC 90 %; siwis 75 %, tom 77 %) | no pasa |
| `en_words_mswc`: inglés, igual que el anterior (32 990 hablantes de train) | 10, 3e-4, 64 | 89,4 % | **89,7 %** (MSWC 89 %; libritts #373 97 %, #618 95 %) | no pasa (por 0,3 puntos) |
| `{es,fr,en}_words_mswc_eq`: MSWC igualado entre idiomas (≈ 6400 hablantes, 78 214 clips) | 10, 3e-4, 64 | 85 / 86 / 84 % | es 69,9 %, fr 81,7 %, en 83,9 % (MSWC 83 / 86 / 83 %) | no pasa |
| `en_words_mswc_eq_hfc`: igualado, con voces de test del inglés que no son de libritts | 10, 3e-4, 64 | 84 % | **80,6 %** (MSWC 82 %; hfc_female 51 %, hfc_male 85 %) | no pasa |

**Lectura:**
- **Juez 1:** aprende bien los fonemas de las voces que escuchó (92 %), pero en voces nuevas cae a la mitad. Las confusiones son sobre todo de vocales (i → l, o → a, e → a) y de nasales (n → m): justo lo que más depende del timbre y del tracto vocal de cada hablante. Con 2 voces de entrenamiento el juez aprende las voces, no los fonemas.
- **Juez 2 con lr 1e-3:** no aprende ni las palabras de train; predice siempre la misma palabra. Con lr 3e-4 empieza a aprender, lento: 8 ejemplos por palabra (2 voces × 4 variaciones) y 1200 clases. En voces nuevas, 1,4 % (17 veces el azar, lejos del 90 %).
- **Conclusión:** antes de entrenar los tres idiomas hay que resolver la generalización a voces nuevas. Opciones, de menor a mayor cambio:
  1. normalizar cada espectrograma por hablante o por enunciado (CMVN);
  2. aumentar los datos al entrenar (perturbación de velocidad y de tono, SpecAugment);
  3. más voces por idioma (Piper no tiene más voces francesas que pasen el filtro);
  4. validación cruzada dejando una voz afuera, para usar las 4 voces en el entrenamiento.

## Segunda ronda: normalización y aumento de datos

- **Normalización por enunciado (CMVN):** empeora el juez de fonemas (κ 0,49 → 0,39). Un fonema dura unos 100 ms. Restarle su propia media espectral le borra justamente lo que lo identifica (los formantes de una vocal), y crecen las confusiones e → a y o → a. La CMVN se pensó para enunciados largos.
- **SpecAugment y perturbación de velocidad:** no mejoran el test. Con 15 épocas el modelo ni siquiera aprende bien las voces de train.
- **Normalización por hablante:** es lo que ayuda. Cada voz se normaliza con la media y el desvío del log-mel de 200 palabras suyas, sin etiquetas, así que también se puede hacer con una voz nueva. Juez 1: κ 0,49 → 0,53. Juez 2: 1,4 % → 20,9 % en voces nuevas. Queda por defecto en `train_judge` (`voice_norm`).
- **Sigue lejos del umbral.** Con 2 voces de entrenamiento el juez memoriza a sus hablantes: 91–97 % con ellos, 21–57 % con voces nuevas. Lo que falta es variedad de hablantes, no un ajuste del modelo.

Opciones que quedan:

1. **Entrenar los jueces con más voces.** Los jueces representan el oído previo del niño, que escuchó a miles de personas. Hay dos caminos:
   - usar más hablantes en los jueces que en el resto del experimento (en inglés, libritts tiene 904);
   - igualar los tres idiomas con un corpus multihablante de habla real.
2. **Validación cruzada dejando una voz afuera:** entrenar con 3 voces y probar con la cuarta, 4 veces.
3. **Revisar qué tiene que garantizar la compuerta.** El juez juzga fonemas imaginados en su propio espacio oculto. El requisito podría ser que reconozca bien variaciones y palabras retenidas de las voces que conoce, y declarar aparte su generalización a voces nuevas. Cambia el criterio de PLAN_IPA §5: es una decisión de diseño.

## Tercera ronda: voces reales de MSWC (2026-12-01)

Se sumaron al juez de palabras los clips de MSWC de las palabras del vocabulario (`scripts/fetch_mswc.py`): 158 721 clips de 1062 palabras. Los hablantes se reparten por hash, sin que ninguno quede en dos particiones: train 6412, val 885, test 1225. Train = 2 voces de Piper + los hablantes de MSWC de train. Test = las 2 voces de Piper de test + los 1225 hablantes de MSWC de test.

- **Exactitud en test:** sube de 20,9 % a **71,7 %** con 10 épocas, todavía mejorando (val 85,9 %). La variedad de hablantes era lo que faltaba.
- **Por fuente:**
  - hablantes nuevos de MSWC: 84 %;
  - voces nuevas de Piper: sharvard 70 %, daniela 41 %.
- **Por qué las voces de Piper quedan más bajas:** las 138 palabras que no están en MSWC sólo se aprendieron de 2 voces, y en test aciertan **30 %**, contra **74 %** las 1062 que sí están.
  - MSWC deja afuera las palabras de 1 o 2 letras (*no*, *si*, *te*, *ya*: 13 del vocabulario) y las poco frecuentes en Common Voice.
  - Sólo 5 aparecen escritas sin tilde, y no se juntan: *termino* no es *término*.
  - Además, la voz de daniela (41 %) queda más lejos de lo escuchado que la de sharvard (70 %).
- **Sigue sin pasar el 90 %.** Lo que falta:
  - más épocas;
  - el juez de fonemas con MSWC, cortando fonemas por alineación forzada;
  - bajar francés e inglés, para que los tres idiomas tengan la misma fuente.

## Cuarta ronda: francés e inglés con MSWC (2026-12-03)

Misma configuración que `es_words_mswc` (10 épocas, lr 3e-4, lote 64, normalización por hablante, semilla 0). El título del archivo dice "español"; estas dos corridas son de fr y en.

| | es | fr | en |
|---|---|---|---|
| Hablantes MSWC de train | 6412 | 7700 | 32 990 |
| Muestras de train | 141 756 | 186 396 | 455 786 |
| Test total | 71,7 % | 86,4 % | 89,7 % |
| Hablantes MSWC de test | 84 % | 90 % | 89 % |
| Voces de Piper de test | 41 % / 70 % | 75 % / 77 % | 97 % / 95 % |
| Palabras sin MSWC (cuántas, acierto) | 138, 30 % | 66, 34 % | 17, 87 % |
| Val por época | se aplana en la época 7 | en la 6 | en la 5 |

- **Ninguno pasa el 90 %**; el inglés queda a 0,3 puntos.
- **Más épocas no alcanzan:** en los tres idiomas la validación deja de subir antes de la época 10.
- **El orden en > fr > es no se puede leer como un efecto del idioma.** Sigue a la cantidad de datos: el inglés tiene 5 veces más hablantes de entrenamiento que el español.
- **Las voces de Piper de test del inglés no son voces nuevas de verdad.** Las cuatro son hablantes del mismo modelo multihablante (libritts), y las dos de train también, así que el juez escuchó el mismo modelo con otro hablante. En español y francés las voces de test son modelos distintos. Eso explica el 95–97 % y el 87 % de las palabras sin MSWC en inglés.
- **Las confusiones más frecuentes son palabras funcionales cortas:** es *los*/*del*, *son*/*con*; fr *qui*/*que*, *deux*/*que*; en *out*/*how*, *was*/*who*. Los clips de MSWC duran ≈ 0,3 s, están recortados de habla continua y a veces traen un pedazo de la palabra vecina.

**Consecuencia para el experimento:** el juez de palabras es el oído con el que se compara a TinyReader entre idiomas. Si el juez del inglés es mejor porque tuvo más datos, sesga la comparación transparente/opaca (P1) en contra de la hipótesis. Antes de F3 hay que igualar a los jueces en hablantes y clips por palabra, por ejemplo submuestreando fr y en al nivel del español, y ver si las diferencias se mantienen.

## Quinta ronda: jueces igualados entre idiomas (2026-12-03)

`train_judge(..., config={"mswc_equate": ["es", "fr", "en"]})` (`training/piper_dataset.equate_mswc`) iguala el MSWC de train en dos pasos:
1. **Hablantes:** cada idioma se queda con una muestra al azar de 6412 hablantes de train, los que tiene el español.
2. **Clips por palabra:** con esos hablantes, las palabras se ordenan por cuántos clips tienen, y en cada rango se toma el mínimo entre idiomas. Dentro de cada palabra va primero un clip por hablante.

Resultado: los tres idiomas entrenan con 78 214 clips de 1062 palabras (138 sin clips) y 6287–6411 hablantes. Piper, val y test no cambian. Misma configuración que antes (10 épocas, lr 3e-4, lote 64, semilla 0).

| Test | es | fr | en |
|---|---|---|---|
| Total | 69,9 % (antes 71,7) | 81,7 % (antes 86,4) | 83,9 % (antes 89,7) |
| Hablantes nuevos de MSWC | **82,9 %** | **86,4 %** | **82,5 %** |
| Voces de Piper de test | 39 % / 66 % | 67 % / 69 % | 96 % / 94 % |

- **Con los datos igualados, en habla real los tres jueces quedan parecidos:** 83 / 86 / 83 %. La ventaja del inglés en la ronda anterior era la cantidad de datos.
- **La diferencia que queda en el total viene de las voces de Piper de test**, y no se puede leer como efecto del idioma:
  - en inglés no son voces nuevas de verdad: son del mismo modelo libritts que las de train;
  - en español, daniela (39 %) queda lejos de todo lo escuchado.
- **Para comparar idiomas conviene medir al juez sobre los hablantes de test de MSWC**, que son reales, muchos y separados por hash en los tres idiomas. Las voces de Piper de test sirven como chequeo aparte, no como la cifra de la compuerta. Otra opción es reemplazar las voces de test del inglés por un modelo distinto de libritts.
- **Ninguno pasa el 90 %.** Igualar baja los tres, porque el español pone el techo de datos.

## Sexta ronda: voces de test del inglés de otro modelo (2026-12-03)

Las 4 voces del inglés eran hablantes de `en_US-libritts_r-medium`, así que las de test no eran voces nuevas como en es y fr. `scripts/swap_en_test_voices.py`:
- bajó 6 voces estadounidenses de un solo hablante (md5 del índice de rhasspy/piper-voices);
- las midió con el filtro: pasan las 6, pero ryan queda sin género por F0;
- sorteó con semilla 1 F + 1 M: **hfc_female** y **hfc_male**.

Train sigue en libritts #29 y #78. El audio de #373 y #618 salió de los índices y se guardó en `data/audios/en/_retiradas_20261203/`. El registro de es y fr no cambia: volver a correr `build_voice_registry.py` lo habría cambiado, porque desde el 2026-11-26 cambiaron las medidas (carlfm ahora pasa el filtro).

| Test (MSWC igualado) | es | fr | en (antes, libritts) | en (ahora) |
|---|---|---|---|---|
| Total | 69,9 % | 81,7 % | 83,9 % | **80,6 %** |
| Hablantes nuevos de MSWC | 82,9 % | 86,4 % | 82,5 % | 82,1 % |
| Voces de Piper de test | 39 % / 66 % | 67 % / 69 % | 96 % / 94 % | **51 % / 85 %** |

- **Con voces nuevas de verdad, el inglés queda en el mismo rango que es y fr.** Las de Piper bajan de 94–97 % a 51–85 %. El 95 % de antes era por compartir modelo con train.
- **Hablantes de MSWC:** no cambian (82,1 % frente a 82,5 %); es la diferencia entre dos corridas.
- **Las voces de Piper de test varían mucho de una a otra** (39–85 %) y son solo 2 por idioma. Siguen siendo una medida ruidosa para comparar idiomas; la de MSWC es más estable.
- **hfc_female empieza con ≈ 250 ms de silencio** y deja muchos más cortes `sil` (7926, contra 185–1826 de las otras voces). Solo afecta al juez de fonemas.

## Séptima ronda: juez de fonemas con fonemas de MSWC (2026-12-04)

`scripts/align_mswc_phonemes.py` corta en fonemas los clips de MSWC de las palabras de train, por alineación forzada:
- **Alineador:** wav2vec2-xlsr-53-espeak-cv-ft con `torchaudio forced_align`, el mismo que valida los límites de Piper. Cuadros de 20 ms; ɝ se alinea como ɜː.
- **Límites:** cada fonema termina donde empieza el siguiente; el último, en su tramo + 80 ms.
- **Filtro por clip:** se descarta si la distancia de edición entre el reconocimiento libre y la transcripción, dividida por los fonemas, pasa de 0,5.
- **Recorte:** no se escriben wavs. El índice apunta al clip con `start_ms`/`end_ms` y `piper_dataset` recorta al cargar (±20 ms, mínimo 60 ms).

| Alineación | es | fr | en |
|---|---|---|---|
| Clips alineados | 93 941 | 150 646 | 423 105 |
| Pasan el filtro | 41 807 (45 %) | 54 337 (36 %) | 167 910 (40 %) |
| Cortes de fonema | 222 514 | 270 475 | 878 528 |

Las palabras cortas (2–3 fonemas) pasan peor (≈ 24 %): el reconocedor libre se equivoca más en ellas.

**Juez.** Con `mswc_equate`, el juez de fonemas usa solo los cortes de los clips que el juez de palabras igualado conserva. Como el filtro no pasa igual en todos los idiomas, la igualación no es exacta: es 23 713 clips de train, fr 17 966, en 22 239. Configuración: 15 épocas, lr 1e-3, lote 64, normalización por hablante, semilla 0. La referencia es la misma configuración sin MSWC.

| Test | es | fr | en |
|---|---|---|---|
| κ solo Piper | 0,533 | **0,657** | 0,474 |
| κ con MSWC (test incluye MSWC) | **0,615** | 0,626 | 0,504 |
| Voces Piper de test, solo Piper | 55 % / 59 % | 65 % / 70 % | 46 % / 55 % |
| Voces Piper de test, con MSWC | **57 % / 70 %** | 62 % / 69 % | 38 % / 52 % |
| Hablantes nuevos de MSWC | 68 % | 63 % | 56 % |

- **Los κ de las dos filas no son comparables:** el test con MSWC suma los hablantes de MSWC. La comparación justa son las mismas voces de Piper.
- **MSWC ayuda en español y no en francés ni inglés.** En las voces de Piper de test, el español sube (sharvard 59 → 70 %) y el francés y el inglés bajan entre 1 y 8 puntos. En el juez de palabras, en cambio, MSWC ayudó en los tres idiomas.
- **Clases que caen con MSWC:**
  - `sil`: MSWC no aporta cortes de silencio. Pesa sobre todo en inglés, porque hfc_female deja muchos cortes `sil` (sexta ronda): `sil` cae de 0,56 a 0,19.
  - Las vocales nasales y abiertas del francés: ɛ̃ de 0,60 a 0,02, ɔ y ɛ.
  - En inglés, h, æ, ð y tʃ.
  - En español, f (0,46 a 0,03).
  Son clases donde el alineador entrenado con espeak/Common Voice puede poner mal los límites, o donde el habla real de MSWC difiere de la pronunciación de espeak.
- **Mejoran** n, k, ɾ, i (es), ə, p, n, ø (fr) y t, ə, ɪ, aʊ (en).
- **Ninguno pasa κ ≥ 0,8.**
- **Pendiente:**
  - sumar cortes `sil` de los bordes de los clips de MSWC;
  - escuchar una muestra de los cortes de las clases que caen;
  - decidir si el juez de fonemas usa MSWC solo en español, lo que rompería la igualdad entre idiomas, o en ninguno.
