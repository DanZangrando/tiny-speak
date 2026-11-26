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
- Casi todas se resuelven mirando la letra siguiente: con una letra de contexto, la entropía baja de 0,40 a 0,01 bits.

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
- Con una letra de contexto la entropía baja de 1,37 a 0,31 bits, pero no desaparece.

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
## 4. Lo que el vocabulario equiparado le hace al inventario

Al igualar entre idiomas a la vez el número de **letras** y el de **fonemas** de cada palabra, la selección empuja la diferencia letras − fonemas hacia el mismo valor en los tres idiomas. Esa diferencia es, justamente, una parte de la opacidad: los dígrafos y las letras mudas.

| Idioma | Letras − fonemas, pool | Letras − fonemas, vocabulario | Fonemas que quedan subrepresentados (proporción en el vocabulario / en el pool) |
|---|---|---|---|
| Español | 0,10 | 0,36 | sobrerrepresenta tʃ (3,5), ʝ (2,9) y r (1,7): las palabras con ch, ll/y y rr |
| Francés | 1,78 | 0,79 | ʃ (0,14), u (0,18), ɲ (0,19), ø (0,30), ɑ̃ (0,35), ɛ̃ (0,57): las de ch, ou, gn, eu, an/en, in |
| Inglés | 0,97 | 0,56 | ð (0,21), ɝ (0,48), tʃ (0,55), aʊ (0,60), θ (0,61): las de th, ir/ur, ch, ou/ow |

Efectos:

- **Achica la diferencia de opacidad entre idiomas.** En el pool, H(fonema|letra) es 0,29 en español, 1,15 en francés y 1,49 en inglés. En el vocabulario es 0,40, 0,95 y 1,37. El orden se mantiene, así que el diseño es conservador, pero el francés y el inglés que se estudian son más transparentes que los reales.
- **Explica la mayoría de las clases con pocos ejemplos** (§5): son los fonemas que se escriben con dígrafos.

**Propuesta (decisión pendiente):** equiparar por número de fonemas y frecuencia, y no por número de letras, que se informa como covariable. El lado auditivo (jueces y lector) trabaja en fonemas, y la diferencia letras − fonemas es parte de lo que se quiere estudiar.

<!-- section:clases-chicas -->
## 5. Clases con pocos ejemplos

Con N = 1200 tienen menos de 20 tokens de entrenamiento:

- **español:** ɲ (11)
- **francés:** ɲ (1), œ̃ (2), ʃ (4), ø (5), u (10), œ (16)
- **inglés:** ð (1), ɔɪ (4), ʒ (5), aʊ (12), ʊ (13), θ (13), ɝ (16)

Opciones, en orden de preferencia:

1. **Cambiar la equiparación (§4).** Probablemente resuelve casi todas, porque devuelve las palabras con dígrafos.
2. **Juntar sólo donde la fonología lo justifica.** Por ejemplo, œ̃ con ɛ̃, que en el francés actual se fusionan. No conviene juntar para llegar a un número.
3. **Cortar fonemas de palabras del pool que no están en el vocabulario**, sólo para el juez 1. El juez no es el aprendiz de lectura, y esas palabras no tocan la partición del lector.

<!-- section:escuchar -->
## 6. Qué escuchar antes de entrenar

1. **Los cortes de las clases que se fusionan o son raras:** a/ɑ, œ̃/ɛ̃, e/ɛ en francés; ð/θ, ʒ y los diptongos en inglés; ɲ en español.
2. **Las voces de España leyendo la IPA latinoamericana**, para ver si el seseo suena natural.
3. **Las variaciones extremas:** `length_scale` cerca de 0,85 o 1,15 y `noise_scale` alto, para ver si alguna se vuelve ininteligible.
4. **Unas 20 palabras por idioma enteras, con los cortes dibujados encima**, para comprobar que cada límite cae donde se oye el cambio. Sólo las palabras de entrenamiento tienen cortes.
