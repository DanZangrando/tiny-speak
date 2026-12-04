# Paso 0 · Léxico, pronunciación y opacidad

## Qué representa
Las palabras que el modelo conoce y lee, cómo se pronuncian y cuánto se aleja su escritura de su pronunciación. Es la variable independiente del experimento (la ortografía) y lo que se mantiene fijo entre idiomas (cantidad de fonemas y frecuencia de las palabras).

## Datos y generación
| Qué | Cómo | Dónde |
|---|---|---|
| Pool de 10 000 palabras por idioma | wordfreq; sin nombres propios, siglas, homógrafos heterófonos, préstamos, homófonos | `data/lexicon/<lang>/pool.tsv` |
| Transcripción IPA | espeak-ng (es-419, fr, en-us) y normalización fonémica (`utils/ipa.py`) | `pool.tsv`, `vocab.tsv` |
| Alineación letra → 0, 1 o 2 fonemas | EM con 5 reinicios (`utils/g2p_align.py`) | `align.tsv` |
| Vocabulario | 1200 palabras equiparadas en n.º de fonemas y Zipf; 800 train / 200 val / 200 test | `vocab.tsv` |
| Opacidad | H(P\|G), H(G\|P), con contexto, techo de Bayes, IC por bootstrap | `experiments/opacity/opacity.json`, [`PREREGISTRO.md`](../../PREREGISTRO.md) |
| Reglas por letra | `scripts/build_letter_rules.py` | `letter_rules.json`, `experiments/letter_rules/summary.json` |

Generación: `scripts/build_lexicon.py` (pool, IPA, alineación, vocabulario, opacidad; escribe el PREREGISTRO) y `scripts/build_letter_rules.py`.

## Las reglas por letra
La regla de una letra es el sonido que TinyEyes aprende a imaginar (paso 2):
- se recalcula la alineación EM **sin las palabras de val ni de test**, para que nada de lo que TinyReader lee en test influya en las reglas;
- con las 800 palabras de train: si la letra calla en **más del 50 %** de sus apariciones, su regla es el silencio; si no, el trozo de fonemas más frecuente (puede ser de dos: `x` → /k s/);
- una letra que no aparece en train toma la regla de la letra sin diacrítico (`ú` → `u`) y, si tampoco, la del pool fuera del vocabulario (`w` del francés).

Con las reglas, por palabra: la **lectura por regla**, la **distancia de reparación** (distancia de edición fonémica entre lectura por regla y pronunciación real) y las **colisiones** (palabras que por regla suenan igual a otra).

## Variabilidad
No aplica: el léxico es fijo. La variabilidad que importa es la de la correspondencia letra → fonema, que se mide.

## Balance
El vocabulario se equipara entre idiomas en n.º de fonemas y frecuencia (|SMD| < 0,10). El n.º de letras no se iguala porque es parte de la opacidad (es 6,4, fr 7,9, en 7,2 letras por palabra): entra como covariable.

## Controles
- Transcripción contra WikiPron: error por fonema es 0,8 %, fr 3,1 %, en 3,5 % (criterio ≤ 5 %).
- Estabilidad de la EM entre reinicios: sd de H < 0,02 bits.
- Prerregistro antes de entrenar (commit f01568c, 2026-11-26).
- Pendiente: escucha de 20 palabras por idioma; patrón oro de 30 alineaciones por idioma.

## Estado y cifras
| | es | fr | en |
|---|---|---|---|
| H(P\|G) por tipo [IC 95 %] | 0,30 [0,28; 0,32] | 1,12 [1,10; 1,15] | 1,47 [1,44; 1,49] |
| Letras mudas por regla | h | e, n, h, î | h, g |
| Palabras exactas por regla | 64,5 % | 7,8 % | 4,2 % |
| Distancia de reparación media | 0,49 | 2,34 | 2,83 |
| Techo de recuperabilidad (vocabulario) | 1,00 | 0,98 | 0,99 |
| Techo dentro de test | 1,00 | 0,99 | 1,00 |

Fuente: `experiments/letter_rules/summary.json` (commit 23f3d22, árbol limpio) y `PREREGISTRO.md`.

Notas:
- El reajuste de la EM sin val ni test cambió dos reglas: fr `n` (→ silencio) e `î`, y en `o` (/ɑ/ → /ə/). Las reglas cerca del umbral (fr `n`, en `e`, con 49 % de silencio) son frágiles: se informan.
- La H del francés es una cota baja (se filtraron 4744 homófonos) y está medida sobre letras, no grafemas.
