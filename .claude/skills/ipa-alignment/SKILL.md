---
name: ipa-alignment
description: "Cómo transcribir un vocabulario a IPA con espeak-ng, normalizarlo a nivel fonémico, alinear letras con fonemas por EM y medir la opacidad ortográfica (H(P|G), H(G|P), contexto, techo de Bayes) con IC. Usar al construir o cambiar el léxico, la alineación o la medida de opacidad (fase F1)."
---

# Transcripción IPA, alineación letra-fonema y opacidad

- `pinned: espeak-ng==1.52.0` (libespeak-ng.so.1 del sistema, por ctypes; no hace falta el comando)
- `pinned: wordfreq==3.1.1`
- `pinned: WikiPron (scrape/tsv, *_broad_filtered) bajado el 2026-11-23`

Versiones de referencia al escribir esto. Si cambia espeak o la tabla de normalización, cambia la opacidad medida: subí `NORMALIZATION_VERSION` y volvé a correr todo.

## Dónde está
```
utils/ipa.py            transcribir + tabla NORMALIZATION (versionada) + inventarios admitidos
utils/g2p_align.py      EM letra → {ε, 1, 2 fonemas}, reinicios, Viterbi
utils/opacity.py        H(P|G), H(G|P), ±k, techo de Bayes, Miller–Madow, bootstrap
utils/vocab_builder.py  pool, selección equiparada, partición, pseudopalabras
scripts/build_lexicon.py  corre todo y escribe data/lexicon/<lang>/, experiments/opacity/, PREREGISTRO.md
```
Correr: `.venv/bin/python scripts/build_lexicon.py` (~30 s con B = 2000). Tests: `tests/test_ipa.py`, `tests/test_g2p_align.py`, `tests/test_opacity.py`.

## Transcripción
- `espeak_TextToPhonemes(&p, 1, 2 | (ord('_') << 8))`: IPA con `_` entre fonemas. Inicializar con `espeak_Initialize(2, 0, None, 0)` (salida a buffer, sin audio).
- Voces: `es-419` (seseo, yeísmo [ʝ]; la alternativa `es` da θ y ʎ y cambia H), `fr`, `en-us`. Es parámetro (`--voice-es`): decisión del usuario.
- Una palabra por llamada, en minúsculas. El acento va pegado a la vocal (`ˈa`); los diptongos ingleses y los del español a final de palabra salen como una unidad (`aɪ`, `eɪ`).

## Normalización (tabla explícita en `utils/ipa.py`)
- Común: quitar `ˈ ˌ`, la marca de enlace `-` (fr `l_ˈe-`), la ligadura; `g` ASCII → `ɡ` (U+0261). Palabra con `(en)`, `(fr)`… = préstamo leído con otra voz → se descarta.
- es: β ð ɣ → b d ɡ; ŋ → n; ɛ ɔ → e o; `pː` (septiembre) → p; diptongos decrecientes `aɪ eɪ oɪ aʊ eʊ` → vocal + i/u; **`j j` entre vocales → ʝ** (calle sale `k_ˈa_j_j_e`); `j` final tras vocal → i (muy).
- fr: quitar ː; `n j` → ɲ sólo si la grafía tiene `gn` (agneau sí, panier no).
- en: quitar ː; ɜ → ɝ; vocal + ɹ fundida (`ɑːɹ`, `ɪɹ`, `aɪɚ`) → se parte; `əl ən əm n̩` → ə + consonante; `ᵻ` → ɪ; `ɐ` → ə; `iə`, `aɪə` → se parten; **ɾ (flap) y ʔ → t o d según la letra**: la t/d (no `th`) de la grafía con posición relativa más cercana; sin t/d, t.
- Inventario admitido por idioma (`INVENTORIES`): un símbolo fuera → la palabra se descarta (préstamos: es `ʃ`, `dʒ`; fr `dʒ`). 0 símbolos fuera del inventario en el léxico final.

## Pool y vocabulario
- wordfreq `top_n_list`, filtro: una palabra, minúsculas, letras del idioma con tildes, sin dígitos/apóstrofos/guiones, ≥ 2 letras, alguna vocal.
- Descartes: homógrafos heterófonos (lista explícita en `HETEROPHONIC_HOMOGRAPHS`; espeak da una sola lectura y la opacidad no los vería), palabras con Zipf en otro idioma > 1 por encima (the, de, la en el idioma equivocado), abreviaturas leídas por extenso (n_fonemas > 2·n_letras: etc, iii).
- Selección: celdas n_letras × n_fonemas × banda Zipf comunes a los tres idiomas, asignación proporcional a la capacidad común, y cambios dentro de la celda hasta |SMD| < 0,1 en los tres pares.
- Partición por palabras 200/50/50: bloques ordenados por (n_letras, Zipf), reparto al azar dentro del bloque con semilla.

## Alineación (EM)
- Probabilidad conjunta θ(g, p) de pares (letra, trozo); un trozo es ε, 1 fonema o 2 (`k+s`). Todo fonema sale de alguna letra.
- Forward-backward vectorizado sobre todas las palabras (tensor palabras × posición × arista × posición); 3000 palabras en ~3 s.
- Reinicios con ruido log-normal sobre θ inicial y semilla; se queda el de mayor verosimilitud. Control: sd de H entre reinicios < 0,02 bits y acuerdo por letra con el mejor.
- Nivel letra (`max_g=1`) por defecto; `max_g=2` (grafemas) degenera: la EM conjunta junta sílabas CV (`de:d+e`). No usar sin restricciones.

## Opacidad
- H(P|G) = Σ p(g)·H(P|G=g) con Miller–Madow por letra. Tipo (principal) y token (frecuencia, reescalada al mismo N).
- IC 95 %: bootstrap sobre palabras, con el mismo número de letras por réplica en todos los idiomas, percentil **desplazado** por (estimación − media de réplicas): remuestrear con reposición baja el número de trozos distintos y sesga la entropía hacia abajo.
- Techo de Bayes Σ p(g)·max p(p|g) = exactitud máxima del speller puntual S0. Con ±k da el techo de S1.
- H(G|P): letra dado el trozo de fonemas, sobre los mismos pares.
- Lectura por regla (letra → trozo más frecuente en train) y su distancia de edición a la real: predictor por ítem de H2.

## Validación
- Contra WikiPron (`data/reference/wikipron/`, en .gitignore): variante más cercana, con tabla de mapeo explícita (en `scripts/build_lexicon.py`). **Las secuencias (`e ɪ` → eɪ, `d ʒ` → dʒ) se mapean antes que las unidades**, si no `e` → `eɪ` deja un `ɪ` suelto.
- Patrón oro: `experiments/opacity/gold_template_<lang>.tsv`, 30 palabras por idioma; el usuario completa `gold_letter_targets` y se mide el acuerdo por letra (≥ 95 %).

## Trampas encontradas
- La `ll` del español sale como dos fonemas `j j` y la `y` como ʝ: sin normalizar, H(es) sube de forma espuria.
- espeak `fr` lee préstamos con voz inglesa entre `(en)…(fr)`: hay que descartarlos, no normalizarlos.
- En nivel letra, las dobles (rr, ll, tt) dan una letra → ε: sube H del español (r → ε 11 % en el vocabulario). Es propio del nivel letra; con grafemas dados desaparece.
- espeak fr usa `o` donde WikiPron pone ɔ en sílaba átona (société) y `y i` donde WikiPron pone `ɥ i`: son la mayoría del error fr contra WikiPron.
- wordfreq tiene casi toda cadena corta: las pseudopalabras de 2–3 fonemas casi nunca están ausentes. Se completa con largos a ≤ 2 fonemas del pedido y se informa la distribución.
- La grafía de una pseudopalabra por "correspondencia más frecuente" sin contexto rompe reglas posicionales (es `gierra` para /ɡjera/, `rru`): la columna `rule_consistent` dice si leerla con reglas ±1 de train devuelve sus fonemas.
- Equiparar n_letras y n_fonemas entre idiomas elige palabras inglesas y francesas con menos letras mudas: el vocabulario es menos opaco que el pool en fr y en. Reportar los dos alcances.
- Con pocas palabras (200 de train) muchas clases fonémicas tienen < 20 tokens: mirar `units.json` (`n_train_tokens`).
- `utils/__init__.py` importa torch: importar `utils.ipa` tarda ~2 s.
