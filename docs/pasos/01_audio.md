# Audio: el habla que el modelo oyó antes de leer

## Qué representa
La experiencia auditiva previa a la lectura: muchas voces diciendo las palabras del vocabulario y los fonemas de esas palabras. Con ella se entrenan los jueces (paso 1).

## Datos y generación
| Tipo | Origen | Script | Dónde |
|---|---|---|---|
| Palabras sintéticas | Piper desde la IPA normalizada; 4 voces por idioma × 5 variaciones | `scripts/generate_audio_piper.py` | `data/audios/<lang>/words` |
| Fonemas sintéticos | cortados de las palabras de Piper con sus límites | idem | `data/audios/<lang>/phonemes`, `phonemes_pool` |
| Palabras reales | MSWC (CC BY 4.0), clips de las palabras del vocabulario | `scripts/fetch_mswc.py` | `data/audios/<lang>/mswc_words` |
| Fonemas reales | alineación forzada wav2vec2-xlsr-53-espeak sobre los clips de MSWC de palabras de train | `scripts/align_mswc_phonemes.py` | `data/audios/<lang>/mswc_phonemes` (índice con `start_ms`/`end_ms`; el audio se recorta al cargar) |

Voces de Piper (`data/voices/registry.json`):

| | train | test |
|---|---|---|
| es | es_MX-claude (F), es_ES-davefx (M) | es_AR-daniela (F), es_ES-sharvard (M) |
| fr | fr_FR-upmc #0 (F), #1 (M) | fr_FR-siwis (F), fr_FR-tom (M) |
| en | libritts_r #29 (F), #78 (M) | hfc_female (F), hfc_male (M) |

MSWC: el rol de cada hablante (train 75 %, val 10 %, test 15 %) sale de un hash del hablante; ningún hablante está en dos roles (verificado).

## Variabilidad
- Entre hablantes: 2 voces sintéticas de train y miles de hablantes reales de MSWC.
- Dentro de una voz: 5 variaciones de velocidad y entonación por palabra en Piper.
- Aumento en el entrenamiento de los jueces (`augment` en `configs/judges/*_aug.json`; `training/piper_dataset.augment_waveform`): cambio de tono de ±2 semitonos sin cambiar la duración (p = 0,5) y ruido blanco a 10–30 dB de SNR (p = 0,5). Sólo en train. Se probó el 2026-12-04 frente a la misma corrida sin aumento y **no mejora** (palabras: baja en los tres idiomas; fonemas: baja en es y fr): queda descartado, como el SpecAugment anterior ([02_jueces.md](02_jueces.md)).

## Balance e igualación entre idiomas
MSWC tiene muchos más hablantes de inglés. `training/piper_dataset.equate_mswc` iguala, por separado en train, val y test:
1. hablantes: cada idioma se queda con tantos como el que menos tiene;
2. clips por palabra: el mismo perfil de clips por palabra (por rango) en los tres idiomas;
3. cortes de fonema: clips enteros al azar hasta el total de cortes del idioma con menos (el filtro de alineación deja pasar 45 / 36 / 40 % de los clips).

Piper es igual en los tres idiomas por construcción. Dentro de un idioma **no** se balancean las clases: los fonemas siguen su frecuencia natural (dominan `sil` y las vocales); se informa la exactitud balanceada.

## Controles
- Piper: límites de los cortes contra wav2vec2, error mediano 16–21 ms (piso del alineador 27 ms).
- MSWC: filtro por clip (PER ≤ 0,5 entre reconocimiento libre y transcripción); hablantes disjuntos por rol.
- Pendiente: escucha de muestras (Piper, cortes, MSWC de las clases que caen); umbral de PER validado en fr y en; cortes de silencio desde los bordes de los clips de MSWC; procedencia de la primera descarga de MSWC en inglés.

## Estado
| | es | fr | en |
|---|---|---|---|
| Clips de MSWC | 158 721 | 235 488 | 602 528 |
| Clips alineados que pasan el filtro | 41 807 (45 %) | 54 337 (36 %) | 167 910 (40 %) |
| Cortes de fonema de MSWC | 222 514 | 270 475 | 878 528 |

Fuentes: `experiments/judges_pilot/README.md` (séptima ronda) y `data/audios/<lang>/mswc_phonemes/report_*.json`.
