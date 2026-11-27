# Los fonemas de los tres idiomas

La base antes de entrenar los modelos: qué cuenta como fonema en cada idioma, cómo se escribe cada uno, qué variación tiene el audio y qué decisiones quedan abiertas. Las cifras salen de `data/lexicon/<lang>/units.json` y `data/audios/` (F1 y F2 del 2026-11-26). En la app, **Datos → Fonemas** muestra el inventario con sus grafías y sus cortes para escuchar, y **Datos → Diccionario** cada palabra con todas sus voces y variaciones.

<!-- section:definicion -->
## 1. Qué cuenta como fonema

- La transcripción es la de **espeak-ng 1.52** (voces `es-419`, `fr`, `en-us`), pasada por una tabla de normalización explícita y versionada (`utils/ipa.py`, versión 1.0.0).
- La normalización es **fonémica amplia**: junta los alófonos en un solo fonema y saca el acento de los segmentos. Una palabra con un símbolo fuera del inventario (préstamos) se descarta.
- El acento no es una clase, pero sí se usa al sintetizar: Piper recibe la IPA con la marca de acento de espeak.
- Consecuencia para el juez 1: cada clase es un fonema, y la variación alofónica queda **adentro** de la clase como variabilidad acústica que el juez tiene que generalizar. La /b/ de *lobo* y la de *bomba* son la misma clase aunque suenen distinto.

<!-- section:inventarios -->
## 2. Inventarios y cómo se escriben

### Español (24 fonemas)

- **Vocales:** a e i o u, más las semivocales j w de los diptongos crecientes (*tierra*, *cuatro*).
- **Consonantes:** p b t d k ɡ f s x tʃ ʝ m n ɲ l ɾ r.
- **La variedad es latinoamericana:** con seseo (no hay θ) y yeísmo (ll e y → ʝ).
- **Normalización:** β ð ɣ → b d ɡ (alófonos aproximantes); ŋ → n; ɛ ɔ → e o; los diptongos decrecientes se escriben como vocal más i/u (*hay* → a i).
- **Fuentes de opacidad:**
  - c/qu/k → k
  - c/s/z → s
  - g/j → x
  - b/v → b
  - la h muda
  - r/rr → r o ɾ
  - la u muda de *gue*, *qui*
- Casi todas se resuelven mirando la letra siguiente: con una letra de contexto, la entropía baja de 0,30 a 0,004 bits.

### Francés (35 fonemas en el pool)

- **Vocales orales:** a ɑ e ɛ i o ɔ u y ø œ ə.
- **Vocales nasales:** ɑ̃ ɛ̃ ɔ̃ œ̃.
- **Semivocales:** j w ɥ.
- **Consonantes:** p b t d k ɡ f v s z ʃ ʒ m n ɲ ŋ l ʁ.
- **Normalización:** se saca el largo; n j → ɲ sólo si la grafía tiene *gn*.
- **Fuentes de opacidad:**
  - muchas grafías por vocal (o: o, au, eau, ô; ɛ̃: in, ain, ein, un…)
  - letras finales mudas (en la alineación, ε)
  - homófonos por flexión (*parle*, *parles*, *parlent*), que el filtro de formas saca del pool
- **Fusiones en el habla actual:** en muchos hablantes a/ɑ y œ̃/ɛ̃ ya no se distinguen, y e/ɛ se neutraliza en sílaba abierta. espeak sí los distingue, pero puede que las voces de Piper no los realicen. Hay que escuchar los cortes antes de exigirle al juez 1 que los separe.

### Inglés (41 fonemas)

- **Vocales:** i ɪ eɪ ɛ æ ɑ ɔ oʊ ʊ u ʌ ə ɚ ɝ, y los diptongos aɪ aʊ ɔɪ.
- **Consonantes:** p b t d k ɡ f v θ ð s z ʃ ʒ h tʃ dʒ m n ŋ l ɹ j w.
- **La variedad es la estadounidense** (en-us).
- **Normalización:** se saca el largo; la vocal reducida ᵻ → ɪ y ɐ → ə; las consonantes silábicas pasan a ə + consonante; el flap ɾ → t o d según la letra; la ɹ que espeak funde con la vocal va aparte.
- **Fuentes de opacidad:**
  - las vocales (la letra a puede ser æ, eɪ, ɑ, ɔ, ə)
  - la e muda, que cambia la vocal anterior (*hat*/*hate*): un efecto de grano mayor que la letra
  - dígrafos (th, sh, ch, gh)
  - terminaciones como *-ough*
- Con una letra de contexto la entropía baja de 1,47 a 0,33 bits, pero no desaparece.

<!-- section:variaciones -->
## 3. Variaciones del audio

| Fuente | Cómo se trata | Para qué |
|---|---|---|
| Hablante | 4 voces por idioma (2 F + 2 M), 2 de ellas de test, nunca vistas al entrenar | Que el juez reconozca el fonema y no la voz |
| Variación de síntesis | 5 por voz y palabra, con semilla: `noise_scale` y `noise_w_scale` × 0,75–1,25 sobre el valor de la voz, `length_scale` 0,85–1,15 | Variabilidad de pronunciación, de duración y de velocidad |
| Coarticulación | Los fonemas se cortan de palabras, con ±20 ms de margen; la /k/ de *quien* no es la de *cuna* | Variación natural que el juez tiene que generalizar |
| Alófonos | Juntados en la transcripción; quedan en el sonido | Igual que la coarticulación |
| Acento | Sale de espeak en todas las palabras; en las pseudopalabras, de espeak o de una regla de respaldo | La sílaba tónica cambia la duración y la calidad de la vocal |
| Variedad dialectal | Una por idioma: las voces de España reciben la IPA latinoamericana (con seseo) | Que el idioma no se confunda con el dialecto. **Hay que escucharlas para ver si suenan naturales** |

No varía: la velocidad más allá de ±15 %, el ruido, la reverberación, las voces infantiles ni el habla continua.

<!-- section:sesgo -->
## 4. Qué se equipara entre idiomas

Hasta el 2026-11-26 el vocabulario se equiparaba a la vez en número de **letras**, número de **fonemas** y frecuencia. Eso empujaba la diferencia letras − fonemas hacia el mismo valor en los tres idiomas. Esa diferencia es, justamente, una parte de la opacidad: los dígrafos y las letras mudas. Ahora se equipara **sólo por número de fonemas y frecuencia** (Zipf). El número de letras queda como covariable informada.

| | Español | Francés | Inglés |
|---|---|---|---|
| Letras − fonemas en el pool | 0,10 | 1,78 | 0,97 |
| … en el vocabulario equiparando letras y fonemas (antes) | 0,36 | 0,79 | 0,56 |
| … en el vocabulario equiparando fonemas y Zipf (ahora) | 0,14 | 1,71 | 0,96 |
| H(P\|G) por tipo en el vocabulario, antes | 0,40 | 0,95 | 1,37 |
| H(P\|G) por tipo en el vocabulario, ahora [IC 95 %] | 0,30 [0,28; 0,32] | 1,12 [1,10; 1,15] | 1,47 [1,44; 1,49] |
| H(P\|G) por tipo en el pool de 10 000 | 0,29 | 1,15 | 1,49 |

- **Antes:** la selección dejaba afuera las palabras francesas e inglesas con dígrafos (en el vocabulario, ʃ, u y ɲ del francés y ð del inglés eran entre 5 y 7 veces más raros que en el pool). También sobrerrepresentaba las españolas con ch, ll y rr. El francés y el inglés estudiados eran más transparentes que los reales.
- **Ahora:** el vocabulario tiene la misma opacidad que el pool y la misma proporción de dígrafos.
  - Los tres idiomas quedan igualados en fonemas (diferencia estandarizada ≤ 0,04) y en frecuencia (≤ 0,10).
  - En letras difieren: 6,4 por palabra en español, 7,9 en francés y 7,2 en inglés. Es lo esperable, porque leer en francés o en inglés es, también, leer más letras por sonido.
- **Al analizar:** el número de letras entra como covariable cuando se compare la dificultad de leer palabras entre idiomas. En el lado auditivo (los jueces y el lector) no hace falta: ahí las palabras ya están igualadas en fonemas.

<!-- section:clases-chicas -->
## 5. Clases con pocos ejemplos

Con N = 1200 tienen menos de 20 tokens de entrenamiento:

| Idioma | Equiparando letras y fonemas (antes) | Equiparando fonemas y Zipf (ahora) |
|---|---|---|
| Español | 23 de 24: ɲ (11) | 22 de 24: ɲ (10), tʃ (15) |
| Francés | 28 de 34: ɲ (1), œ̃ (2), ʃ (4), ø (5), u (10), œ (16) | 30 de 34: œ̃ (1), ɲ (3), œ (14), ø (15) |
| Inglés | 34 de 41: ð (1), ɔɪ (4), ʒ (5), aʊ (12), ʊ (13), θ (13), ɝ (16) | 37 de 41: ʒ (1), ð (5), ɔɪ (7), θ (19) |

Las que quedan son fonemas raros de verdad, no un efecto de la selección: también son raros en el pool. Subir N no las cierra: con N = 2100 el francés sigue con œ̃ (4) y ɲ (15), y el inglés con ð, ʒ (8) y ɔɪ (16).

**Decidido (2026-11-27): se completan con palabras del pool, sólo para el juez de fonemas** (`scripts/augment_rare_phonemes.py`).

- **Qué se agrega:** palabras del pool que no están en el vocabulario, de la más frecuente a la menos frecuente, hasta que cada fonema llegue a 20 apariciones de entrenamiento.
- **Cómo se graban:** con las mismas 4 voces y 5 variaciones, y se cortan sólo en los fonemas reforzados. Van en carpetas aparte (`data/audios/<lang>/pool_words/` y `phonemes_pool/`).
- **Quién las ve:** el lector no, y la partición del vocabulario no cambia. Los fonemas que el juez 1 escucha mejor no le enseñan al lector ninguna palabra.

| Idioma | Palabras del pool | Fonemas reforzados (antes → después) |
|---|---|---|
| Español | 15 (*años*, *mucho*, *niño*…) | ɲ 10 → 20, tʃ 15 → 20 |
| Francés | 40 (*un*, *peut*, *leur*, *ligne*…) | ɲ 3 → 20, ø 15 → 20, œ 14 → 21, **œ̃ 1 → 13** |
| Inglés | 48 (*the*, *that*, *think*, *boy*, *vision*…) | ð 5 → 20, θ 19 → 20, ɔɪ 7 → 20, ʒ 1 → 20 |

- **œ̃ en francés no llega:** aparece sólo 21 veces en las 10 000 palabras del pool, y se excluyeron *und*, *brunswick*, *hunter*, *duncan* y *verdun* por ser nombres propios o palabras de otro idioma. Que sea tan raro es coherente con su fusión con ɛ̃ en el francés actual: queda la opción de juntarlas si el juez no las separa.
- **Palabras de función en inglés:** las que refuerzan ð (*the*, *that*, *with*) son palabras de función. Es lo esperable, porque en inglés ð casi sólo aparece ahí.
- **En la app:** las palabras del pool se escuchan en el diccionario, en la opción «Pool (juez 1)». En Fonemas, los cortes del pool aparecen marcados con *.

<!-- section:escuchar -->
## 6. Qué escuchar antes de entrenar

1. **Los cortes de las clases que se fusionan o son raras:** a/ɑ, œ̃/ɛ̃, e/ɛ en francés; ð/θ, ʒ y los diptongos en inglés; ɲ en español.
2. **Las voces de España leyendo la IPA latinoamericana**, para ver si el seseo suena natural.
3. **Las variaciones extremas:** `length_scale` cerca de 0,85 o 1,15 y `noise_scale` alto, para ver si alguna se vuelve ininteligible.
4. **Unas 20 palabras por idioma enteras, con los cortes dibujados encima**, para comprobar que cada límite cae donde se oye el cambio. Sólo las palabras de entrenamiento tienen cortes.
