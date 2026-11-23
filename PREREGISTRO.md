# Pre-registro: opacidad medida y predicciones (fase F1e)

Generado por `scripts/build_lexicon.py` el 2026-11-23T17:00:53, **antes de entrenar ningún modelo** con este vocabulario. Commit base `a1f85b2b62be40bdfd785e202d160150ca2f85ec` (rama `nextjs-migration`, con cambios sin commitear: el commit que agrega este archivo es el que vale). Huella de entradas `c5cfa9dbc2377511`; espeak-ng 1.52.0; normalización 1.0.0; voces es=es-419, fr=fr, en=en-us; semilla 0; bootstrap B = 2000.

Las cifras salen de `experiments/opacity/opacity.json` y `validation.json`; nada se escribió a mano. Si se vuelve a correr el script con otros parámetros, este archivo se reescribe: lo que vale es la versión commiteada antes de la primera corrida de F3.

## 1. Qué se midió

- Pool: hasta 3000 palabras frecuentes por idioma (wordfreq), una sola palabra, letras del idioma, transcriptas con espeak-ng y normalizadas a nivel fonémico (`utils/ipa.py`, tabla versionada). Se descartaron homógrafos heterófonos (lista explícita), préstamos (marca de cambio de idioma o fonema fuera del inventario) y palabras más frecuentes en otro idioma.
- Alineación letra → {ε, 1, 2 fonemas} por EM con 5 reinicios (`utils/g2p_align.py`).
- H(P|G) en bits, Miller–Madow, sobre pares letra → trozo de fonemas; IC 95 % por bootstrap sobre palabras con el mismo número de letras por réplica en los tres idiomas (percentil desplazado por el sesgo del bootstrap). Por tipo (cada palabra una vez, la medida principal) y por token (frecuencia).
- Vocabulario del experimento: 300 palabras por idioma equiparadas en n_letras, n_fonemas y Zipf; partición por palabras 200/50/50.

## 2a. Vocabulario del experimento (300 palabras)

| Idioma | H(P\|G) tipo [IC 95 %] | H(P\|G) token [IC 95 %] | H(G\|P) tipo | H(P\|G, ±1) | H(P\|G, ±2) | Techo de Bayes S0 | Techo con ±1 |
|---|---|---|---|---|---|---|---|
| es | 0,429 [0,392; 0,466] | 0,256 [0,190; 0,337] | 0,438 [0,396; 0,479] | 0,009 | 0,000 | 0,868 [0,852; 0,883] | 0,998 |
| fr | 1,005 [0,949; 1,062] | 0,897 [0,582; 1,150] | 0,655 [0,595; 0,715] | 0,091 | 0,005 | 0,729 [0,709; 0,750] | 0,975 |
| en | 1,410 [1,358; 1,463] | 1,113 [0,884; 1,343] | 0,741 [0,690; 0,794] | 0,201 | 0,017 | 0,644 [0,627; 0,661] | 0,936 |

| Idioma | Palabras | Letras | Letras distintas | Fonemas distintos | % letras → ε | % letras → 2 fonemas | % palabras con igual nº de letras y fonemas |
|---|---|---|---|---|---|---|---|
| es | 300 | 1797 | 30 | 24 | 6,8 | 0,1 | 60,0 |
| fr | 300 | 1856 | 33 | 34 | 15,2 | 2,8 | 38,7 |
| en | 300 | 1820 | 26 | 41 | 13,2 | 3,7 | 47,0 |

## 2b. Pool (caracteriza la ortografía)

| Idioma | H(P\|G) tipo [IC 95 %] | H(P\|G) token [IC 95 %] | H(G\|P) tipo | H(P\|G, ±1) | H(P\|G, ±2) | Techo de Bayes S0 | Techo con ±1 |
|---|---|---|---|---|---|---|---|
| es | 0,302 [0,290; 0,314] | 0,239 [0,202; 0,277] | 0,332 [0,319; 0,345] | 0,006 | 0,000 | 0,911 [0,907; 0,915] | 0,999 |
| fr | 1,183 [1,167; 1,199] | 1,247 [1,168; 1,323] | 1,103 [1,080; 1,125] | 0,187 | 0,025 | 0,656 [0,649; 0,663] | 0,948 |
| en | 1,491 [1,474; 1,507] | 1,528 [1,446; 1,597] | 0,922 [0,903; 0,941] | 0,392 | 0,059 | 0,630 [0,625; 0,636] | 0,885 |

| Idioma | Palabras | Letras | Letras distintas | Fonemas distintos | % letras → ε | % letras → 2 fonemas | % palabras con igual nº de letras y fonemas |
|---|---|---|---|---|---|---|---|
| es | 3000 | 20048 | 33 | 24 | 1,7 | 0,2 | 87,7 |
| fr | 3000 | 19932 | 38 | 34 | 28,5 | 1,8 | 10,7 |
| en | 3000 | 18461 | 26 | 41 | 18,4 | 2,9 | 27,3 |

Lectura por regla (cada letra → su trozo más frecuente en train; es la salida de un speller S0 perfecto):

| Idioma | Distancia fonémica media (val+test) | Normalizada por largo | % palabras exactas (val+test) | % exactas en train |
|---|---|---|---|---|
| es | 0,91 | 0,157 | 48,0 | 49,5 |
| fr | 1,66 | 0,357 | 18,0 | 23,0 |
| en | 2,32 | 0,431 | 5,0 | 7,0 |

## 3. Orden medido

- Vocabulario, por tipo: **es < fr < en**; IC sin solapamiento.
- Pool, por tipo: **es < fr < en**; IC sin solapamiento.
- vocab, por token: es < fr < en; IC CON solapamiento.
- pool, por token: es < fr < en; IC sin solapamiento.

El orden esperado es < fr < en se confirma en el vocabulario del experimento con IC sin solapamiento. Las predicciones de abajo usan este orden medido (es < fr < en).

## 4. Hipótesis y predicciones

**Hipótesis principal: decisión pendiente del usuario** (PLAN_IPA.md §1, decisión 1; la propuesta del plan es H2). Se miden las dos.

Orden de dificultad predicho en todas las medidas: **es < fr < en** (de más fácil a más difícil), igual al orden de H(P|G) por tipo del vocabulario.

**H1 — speller con contexto (S1, ventana ±k).** "En un modelo que aprende a convertir letras en fonemas según la palabra, la dificultad de aprendizaje aumenta con H(P|G), con la fonología del léxico fija."
- Qué se mide: épocas hasta criterio del speller (0,80 de exactitud por token en val durante 3 épocas, máximo 200, censura declarada) y exactitud por token y por palabra en las 50 palabras de test y en las 50 pseudopalabras; área bajo la curva de val.
- Predicción: épocas hasta criterio es < fr < en; exactitud en test en el orden inverso. El techo de S1 con ventana ±1 está cerca de es 0,998, fr 0,975, en 0,936 (techo de Bayes con ±1 en el vocabulario; optimista por escasez de contextos).

**H2 — lector con speller puntual (P2W(S0)).** "Cuando la decodificación usa correspondencias letra-fonema sin contexto, acceder a la forma hablada de la palabra cuesta más cuanto más se aleja la pronunciación por regla de la real, y esa distancia crece con H(P|G)."
- Qué se mide: efecto ortográfico = exactitud de lectura en test de P2W(S0) menos la del oráculo (mismo formato, fonemas verdaderos), por idioma, media y dispersión entre ≥ 5 semillas; épocas hasta criterio del lector; rango de las pseudopalabras entre 20 distractores; y, por ítem, la distancia fonémica entre la lectura por regla y la real como predictor (modelo mixto con palabra y semilla aleatorias).
- Predicción: el costo P2W(S0) − oráculo crece en el orden es < fr < en; la exactitud por token de S0 en test queda dentro de ±0,05 del techo de Bayes (es 0,868, fr 0,729, en 0,644); a nivel de ítem, más distancia por regla → menos exactitud, con pendiente del mismo signo en los tres idiomas.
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
| Error por fonema contra WikiPron (vocabulario) | 0,4 % | 2,2 % | 3,1 % | ≤ 5 % |
| Palabras exactas contra WikiPron (vocabulario) | 98,0 % | 89,0 % | 86,4 % | — |
| sd de H entre reinicios de EM (pool) | 0,0015 | 0,0100 | 0,0077 | < 0,02 bits |
| % palabras sin alineación (pool) | 0,00 % | 0,00 % | 0,00 % | ≤ 2 % |
| max \|SMD\| entre idiomas (n_letras, n_fonemas, Zipf) | 0,092 | | | < 0,1 |
| Clases fonémicas con ≥ 20 tokens en train / clases en el vocabulario | 16/24 | 19/34 | 18/41 | todas |
| Acuerdo con 30 alineaciones a mano | pendiente | pendiente | pendiente | ≥ 95 % |
| Escucha de 20 palabras | pendiente | pendiente | pendiente | — |

Desvíos y avisos:
- es: clases con menos de 20 tokens en train: ɲ (1), x (8), w (10), tʃ (11), f (12), r (13), ɡ (16), ʝ (19).
- fr: clases con menos de 20 tokens en train: ɲ (0), ø (1), œ̃ (1), ʃ (3), u (4), œ (5), ʒ (7), ɛ̃ (8), w (11), ɑ̃ (13), ɡ (13), z (17), f (18), b (19), ə (19).
- en: clases con menos de 20 tokens en train: ð (1), ɔɪ (1), ʒ (1), ɝ (2), θ (2), tʃ (3), ʊ (3), aʊ (6), ʃ (8), j (8), ɔ (9), oʊ (9), u (9), w (9), ŋ (10), dʒ (10), h (12), ɚ (15), eɪ (15), f (15), ʌ (15), v (16), ɡ (17).
- La equiparación en n_letras y n_fonemas favorece, en inglés y francés, palabras con menos letras mudas: compará H del vocabulario con la del pool (tablas 2a y 2b).
- La opacidad medida es la de las reglas de espeak-ng normalizadas; el cruce con WikiPron acota ese sesgo pero no lo elimina.
- H con contexto ±1/±2 está sesgada hacia abajo por la escasez de contextos (Miller–Madow no alcanza); sirve para ordenar, no como valor absoluto.

