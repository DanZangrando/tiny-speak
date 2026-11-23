# Pre-registro: opacidad medida y predicciones (fase F1e)

Generado por `scripts/build_lexicon.py` el 2026-11-23T17:25:11, **antes de entrenar ningún modelo** con este vocabulario. Commit base `9fb60527bb5e3548f952539f2f049ac4487b83e5` (rama `nextjs-migration`, con cambios sin commitear: el commit que agrega este archivo es el que vale). Huella de entradas `b837499dc1dcfc2f`; espeak-ng 1.52.0; normalización 1.0.0; voces es=es-419, fr=fr, en=en-us; semilla 0; bootstrap B = 2000.

Las cifras salen de `experiments/opacity/opacity.json` y `validation.json`; nada se escribió a mano. El script sólo reescribe este archivo con `--write-preregistro` y se niega a pisar una versión commiteada distinta salvo `--force`: lo que vale es la versión commiteada antes de la primera corrida de F3.

## 1. Qué se midió

- Pool: hasta 3000 palabras frecuentes por idioma (wordfreq), una sola palabra, letras del idioma, transcriptas con espeak-ng y normalizadas a nivel fonémico (`utils/ipa.py`, tabla versionada). Se descartaron homógrafos heterófonos (lista explícita), préstamos (marca de cambio de idioma o fonema fuera del inventario) y palabras más frecuentes en otro idioma.
- Formas repetidas o no léxicas (`utils/vocab_builder.FormFilter`), ANTES de equiparar y partir, para que ninguna forma escrita ni hablada se comparta dentro del idioma (y por lo tanto entre train y test): nombres propios (es 68, fr 65, en 114); siglas y abreviaturas (es 9, fr 8, en 19); números romanos (es 3, fr 4, en 2); variantes que difieren sólo en tildes (es 66, fr 109, en 0); homófonos (es 11, fr 977, en 38). Criterios en `opacity.json` → `form_filter_criteria`; en los homófonos y variantes con tilde se queda la palabra más frecuente.
- Alineación letra → {ε, 1, 2 fonemas} por EM con 5 reinicios (`utils/g2p_align.py`). La EM de alineación letra→fonemas se ajusta sobre todo el pool del idioma, que incluye las palabras de val y test: la alineación es una etiqueta (cómo se reparten los fonemas conocidos entre las letras), no una entrada del modelo. La lectura por regla (rule_reading) y las pseudopalabras (onsets, rimas y correspondencias fonema→grafema) usan sólo las palabras de train.
- H(P|G) en bits, Miller–Madow, sobre pares letra → trozo de fonemas. Por tipo (cada palabra una vez, la medida principal) y por token (frecuencia). IC 95 % por bootstrap sobre palabras, percentil desplazado: [p2,5 + d; p97,5 + d] con d = valor con todos los datos − media de las réplicas (corrige el sesgo hacia abajo de la entropía remuestreada, que repite palabras). Cada réplica remuestrea palabras hasta juntar el mismo número de letras en todos los idiomas. Los percentiles crudos van en ci_percentile_raw.
- Vocabulario del experimento: 300 palabras por idioma equiparadas en n_letras, n_fonemas y Zipf; partición por palabras 200/50/50. Formas compartidas entre train y test (grafía, grafía sin tildes, IPA): es 0, fr 0, en 0.
- Pseudopalabras: recombinación onset–rima de train; su forma fonológica no coincide con ninguna palabra del pool ni de todo el léxico de wordfreq transcripto (es 289009 formas, fr 172043 formas, en 241501 formas), y su grafía derivada no está en wordfreq.
- Acento para la síntesis (F2): el de espeak sobre la grafía, ubicado en las unidades normalizadas; regla por idioma sólo de respaldo. Palabras con acento de espeak: es 100,0 %, fr 100,0 %, en 100,0 %; pseudopalabras: es 76,0 %, fr 66,0 %, en 42,0 % (el resto, regla).
- Referencia de transcripción: WikiPron, commit `d282e848a211` de https://github.com/CUNY-CL/wikipron (sha256 de los TSV en `validation.json`).

## 2a. Vocabulario del experimento (300 palabras)

| Idioma | H(P\|G) tipo [IC 95 %] | H(P\|G) token [IC 95 %] | H(G\|P) tipo | H(P\|G, ±1) | H(P\|G, ±2) | Techo de Bayes S0 | Techo con ±1 |
|---|---|---|---|---|---|---|---|
| es | 0,410 [0,380; 0,440] | 0,232 [0,154; 0,334] | 0,446 [0,408; 0,486] | 0,002 | 0,000 | 0,871 [0,857; 0,885] | 0,999 |
| fr | 0,976 [0,923; 1,028] | 0,675 [0,486; 0,858] | 0,591 [0,538; 0,644] | 0,082 | 0,001 | 0,734 [0,716; 0,752] | 0,976 |
| en | 1,375 [1,325; 1,424] | 1,171 [0,919; 1,374] | 0,737 [0,682; 0,790] | 0,245 | 0,022 | 0,656 [0,640; 0,672] | 0,923 |

| Idioma | Palabras | Letras | Letras distintas | Fonemas distintos | % letras → ε | % letras → 2 fonemas | % palabras con igual nº de letras y fonemas |
|---|---|---|---|---|---|---|---|
| es | 300 | 1910 | 31 | 24 | 6,2 | 0,2 | 61,0 |
| fr | 300 | 1974 | 33 | 31 | 15,0 | 3,5 | 40,0 |
| en | 300 | 1941 | 25 | 39 | 13,4 | 4,4 | 46,0 |

## 2b. Pool (caracteriza la ortografía)

| Idioma | H(P\|G) tipo [IC 95 %] | H(P\|G) token [IC 95 %] | H(G\|P) tipo | H(P\|G, ±1) | H(P\|G, ±2) | Techo de Bayes S0 | Techo con ±1 |
|---|---|---|---|---|---|---|---|
| es | 0,295 [0,284; 0,306] | 0,236 [0,197; 0,274] | 0,318 [0,306; 0,331] | 0,004 | 0,000 | 0,912 [0,908; 0,917] | 0,999 |
| fr | 1,160 [1,144; 1,177] | 1,230 [1,142; 1,312] | 1,010 [0,989; 1,032] | 0,183 | 0,023 | 0,669 [0,663; 0,675] | 0,949 |
| en | 1,496 [1,480; 1,511] | 1,527 [1,444; 1,601] | 0,933 [0,915; 0,952] | 0,391 | 0,062 | 0,631 [0,626; 0,636] | 0,885 |

| Idioma | Palabras | Letras | Letras distintas | Fonemas distintos | % letras → ε | % letras → 2 fonemas | % palabras con igual nº de letras y fonemas |
|---|---|---|---|---|---|---|---|
| es | 3000 | 20370 | 33 | 24 | 1,7 | 0,2 | 87,8 |
| fr | 3000 | 20794 | 37 | 34 | 26,3 | 1,7 | 11,4 |
| en | 3000 | 18749 | 26 | 41 | 18,5 | 3,0 | 26,5 |

Lectura por regla (cada letra → su trozo más frecuente en train; es la salida de un speller S0 perfecto):

| Idioma | Distancia fonémica media (val+test) | Normalizada por largo | % palabras exactas (val+test) | % exactas en train |
|---|---|---|---|---|
| es | 0,77 | 0,126 | 48,0 | 46,5 |
| fr | 1,81 | 0,302 | 17,0 | 23,0 |
| en | 2,09 | 0,358 | 6,0 | 7,0 |

## 3. Orden medido

- Vocabulario, por tipo: **es < fr < en**; IC sin solapamiento.
- Pool, por tipo: **es < fr < en**; IC sin solapamiento.
- vocab, por token: es < fr < en; IC sin solapamiento.
- pool, por token: es < fr < en; IC sin solapamiento.

El orden esperado es < fr < en se confirma en el vocabulario del experimento con IC sin solapamiento. Las predicciones de abajo usan este orden medido (es < fr < en).

## 4. Hipótesis y predicciones

**Hipótesis principal: decisión pendiente del usuario** (PLAN_IPA.md §1, decisión 1; la propuesta del plan es H2). Se miden las dos.

Orden de dificultad predicho en todas las medidas: **es < fr < en** (de más fácil a más difícil), igual al orden de H(P|G) por tipo del vocabulario.

**H1 — speller con contexto (S1, ventana ±k).** "En un modelo que aprende a convertir letras en fonemas según la palabra, la dificultad de aprendizaje aumenta con H(P|G), con la fonología del léxico fija."
- Qué se mide: épocas hasta criterio del speller (0,80 de exactitud por token en val durante 3 épocas, máximo 200, censura declarada) y exactitud por token y por palabra en las 50 palabras de test y en las 50 pseudopalabras; área bajo la curva de val.
- Predicción: épocas hasta criterio es < fr < en; exactitud en test en el orden inverso. El techo de S1 con ventana ±1 está cerca de es 0,999, fr 0,976, en 0,923 (techo de Bayes con ±1 en el vocabulario; optimista por escasez de contextos).

**H2 — lector con speller puntual (P2W(S0)).** "Cuando la decodificación usa correspondencias letra-fonema sin contexto, acceder a la forma hablada de la palabra cuesta más cuanto más se aleja la pronunciación por regla de la real, y esa distancia crece con H(P|G)."
- Qué se mide: efecto ortográfico = exactitud de lectura en test de P2W(S0) menos la del oráculo (mismo formato, fonemas verdaderos), por idioma, media y dispersión entre ≥ 5 semillas; épocas hasta criterio del lector; rango de las pseudopalabras entre 20 distractores; y, por ítem, la distancia fonémica entre la lectura por regla y la real como predictor (modelo mixto con palabra y semilla aleatorias).
- Predicción: el costo P2W(S0) − oráculo crece en el orden es < fr < en; la exactitud por token de S0 en test queda dentro de ±0,05 del techo de Bayes (es 0,871, fr 0,734, en 0,656); a nivel de ítem, más distancia por regla → menos exactitud, con pendiente del mismo signo en los tres idiomas.
- Si el oráculo ya ordena los idiomas igual que P2W(S0), el efecto no es ortográfico.

## 5. Criterios y controles (de PLAN_IPA.md §5)

- Jueces válidos antes de juzgar: TinyEars-fonemas κ ≥ 0,8 en test por idioma; TinyEars-palabras ≥ 90 % en test; TinyEyes ≥ 98 % y ≥ 90 % con una fuente no vista. Juez independiente (otra semilla) y centroide más cercano para evaluar.
- Réplica: ≥ 5 semillas por idioma y variante; cadena entera por semilla; mismos hiperparámetros en los tres idiomas; el test se evalúa una vez.
- Nulos: speller barajado ≈ max p(fonema); speller transparentizado; lector con pesos al azar ≈ 1/N; lector con orden barajado por debajo del normal.
- Vías aisladas: si TinyEars o TinyEyes ya ordenan los idiomas igual, el efecto no se atribuye a la ortografía.
- Sin p-valores entre tres idiomas: media e IC entre semillas, análisis por ítem y, si se aprueba, ortografías artificiales (F7).

## 6. Controles de esta fase y lo que no cumple

| Control | es | fr | en | Criterio |
|---|---|---|---|---|
| Error por fonema contra WikiPron (vocabulario) | 1,2 % | 2,4 % | 3,1 % | ≤ 5 % |
| Palabras exactas contra WikiPron (vocabulario) | 93,1 % | 87,4 % | 84,3 % | — |
| sd de H entre reinicios de EM (pool) | 0,0000 | 0,0056 | 0,0019 | < 0,02 bits |
| % palabras sin alineación (pool) | 0,00 % | 0,00 % | 0,00 % | ≤ 2 % |
| max \|SMD\| entre idiomas (n_letras, n_fonemas, Zipf) | 0,100 | | | < 0,1 |
| Clases fonémicas con ≥ 20 tokens en train / clases en el vocabulario | 18/24 | 19/31 | 19/39 | todas |
| Acuerdo con 30 alineaciones a mano | pendiente | pendiente | pendiente | ≥ 95 % |
| Escucha de 20 palabras | pendiente | pendiente | pendiente | — |

Desvíos y avisos:
- es: clases con menos de 20 tokens en train: ɲ (1), w (7), f (8), tʃ (11), x (13), ɡ (15).
- fr: clases con menos de 20 tokens en train: ø (1), u (5), œ (5), ɡ (6), ɛ̃ (8), ɑ̃ (12), ʒ (12), z (15), f (17), b (18), w (18), ə (19).
- en: clases con menos de 20 tokens en train: θ (1), ɔɪ (2), aʊ (3), ʊ (3), ɝ (4), oʊ (6), tʃ (6), ŋ (7), j (7), dʒ (8), h (8), ɔ (12), w (12), ʃ (13), u (14), f (15), ʌ (15), ɡ (15), v (18), b (19).
- El filtro de homófonos (se queda la forma más frecuente) pesa distinto por idioma: es 11, fr 977, en 38 formas descartadas. En francés son sobre todo flexiones que difieren sólo en letras mudas (autre/autres, avait/avais/avaient): el pool y el vocabulario quedan con menos letras mudas de las que tiene el francés escrito, así que su H(P|G) es una cota baja de la opacidad francesa. Es necesario para el juez de palabras (dos clases con el mismo audio no se pueden distinguir).
- La equiparación en n_letras y n_fonemas favorece, en inglés y francés, palabras con menos letras mudas: compará H del vocabulario con la del pool (tablas 2a y 2b).
- La opacidad medida es la de las reglas de espeak-ng normalizadas; el cruce con WikiPron acota ese sesgo pero no lo elimina.
- H con contexto ±1/±2 está sesgada hacia abajo por la escasez de contextos (Miller–Madow no alcanza); sirve para ordenar, no como valor absoluto.

