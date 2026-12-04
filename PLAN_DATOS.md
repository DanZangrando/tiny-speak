# Plan de datos: grafemas, fonemas y palabras habladas

> **Registro histórico (2026-12-04).** El diseño vigente está en [`paper/paper.html`](paper/paper.html) y en [`docs/pasos/`](docs/pasos/README.md); este documento se conserva por las decisiones fechadas que registra.

Revisión de `methods-evidence-reviewer` (2026-11-23), en dos partes: imágenes de letras y audio. Completa las fases F1 y F2 de `PLAN_IPA.md`. **No implementado.** Las pruebas se hicieron fuera del proyecto, en un directorio temporal.

<!-- section:resumen -->
## Resumen

| Qué hace falta | Principal | Respaldo | Validación externa |
|---|---|---|---|
| Imágenes de letras (TinyEyes) | Google Fonts: cientos de familias OFL, incluidas ~200 manuscritas con acentos, **partidas por familia** | Las fuentes del sistema actuales | Manuscrito real sólo en test: UJI Pen v2 (es), EMNIST ByClass (letras base), T-H-E (ç é ü…) |
| Palabras habladas (TinyEars-palabras) | **Piper** (VITS) con el mismo número de voces por idioma, desde la transcripción IPA normalizada | espeak-ng con variantes de voz | MSWC (palabras recortadas de Common Voice, miles de hablantes) |
| Fonemas con límites (TinyEars-fonemas, banco) | Cortes de las palabras de Piper con sus alineaciones por fonema | Eventos de fonema de espeak-ng (exactos, probados) | Montreal Forced Aligner sobre ~100 palabras por idioma |
| Transcripción IPA | espeak-ng con normalización versionada | — | WikiPron, CMUdict (en), Lexique 3.83 (fr) |
| Frecuencias para equiparar | wordfreq (Zipf igual en los tres idiomas) | — | SUBTLEX-US, Lexique, EsPal |
| Pseudopalabras | Recombinación onset-rima **en fonemas**, sintetizadas con la misma voz | Wuggy (genera ortografía) | — |

<!-- section:grafemas -->
## 1. Grafemas

**No hay un dataset manuscrito abierto con las 47 letras de los tres idiomas** (26 base + ñ á í ó ú ü + à â ç é è ê ë î ï ô ù û ÿ œ æ).

- EMNIST: 62 clases sin acentos; c/C, o/O, s/S, etc. ambiguas por tamaño; sin id de escritor en los archivos; orientación transpuesta (verificar a ojo).
- UJI Pen v2 (CC BY 4.0): 60 escritores × 2, con ñ á é í ó ú ü en mayúscula y minúscula; trazos en línea, rasterizan bien a 64×64. Split oficial por escritor.
- T-H-E: ç á é í ó ú ü y a–z/A–Z, 200 participantes, sin ids de escritor visibles: sólo test.
- RIMES, UNIPEN, Chars74K, Kaggle A–Z: sin acentos o con licencias restrictivas. IRONOFF: sin descarga encontrada.
- Para œ æ à â è ê ë î ï ô ù û ÿ manuscritas **no hay test disponible**.

**La literatura de modelos de lectura usa fuentes, no manuscrito:** Hannagan et al. 2021 (2 fuentes de train, 3 no vistas de test), Agrawal & Dehaene 2024, Testolin et al. 2017 (14 fuentes, señalan que poca variabilidad limita los rasgos). El manuscrito aparece como trabajo futuro.

Propuesta:
1. **Clase = identidad de la letra** (47 clases); mayúscula y minúscula son variantes de la misma clase. Las letras con acento son clases propias.
2. **Google Fonts** (1961 familias; 359 manuscritas, 202 con latin-ext). Filtrar por cobertura del cmap **y** por render (la letra puede estar en el cmap y salir mal), excluir caligráficas ilegibles, estratificar por categoría (Sans, Serif, Handwriting, Mono), normalizar por bounding box a 64×64.
3. **Split por familia** (70/15/15), con las variantes de una familia del mismo lado; aumentación después de partir.
4. **Test manuscrito fuera de distribución** con UJI, EMNIST y T-H-E, nunca en train. Igualar grosor y escala para no medir el preprocesamiento.
5. **No pegar acentos sobre EMNIST**: la red puede aprender la costura.
6. **Opcional:** juntar 10–20 personas × 47 letras × 2 casos. Es lo único que da test manuscrito para el francés.
7. Tamaño: medirlo con una curva de aprendizaje por número de familias (25/50/100/200).

Encontrado en el código: `utils/visual.py` hace `letter.upper()` (hoy no hay minúsculas) y cae a DejaVu sin avisar si una fuente falla.

<!-- section:audio -->
## 2. Audio de palabras y fonemas

**Piper** (OHF-Voice/piper1-gpl ≥ 1.5) acepta fonemas crudos `[[...]]` y devuelve, con `include_alignments=True`, las muestras de audio de cada fonema (resolución ≈ 11,6 ms; marcado como experimental). Eso da etiqueta y audio de la misma fuente, con voces naturales.

- Voces disponibles: es 9 (es_AR daniela, es_MX claude/ald, es_ES davefx/carlfm/mls ×2, sharvard ×2); fr `fr_FR-mls` con 125 hablantes más otras 5; en `en_US-libritts_r` con 904 más vctk y otros.
- **Igualar voces y género entre idiomas**: propuesta 9 por idioma, 7 para train y 2 retenidas para test de hablante no visto, con 5–10 versiones por voz (`noise_scale`, `length_scale`). Unas 45–90 versiones por palabra.
- Las duraciones de VITS se validan con MFA (porcentaje de límites dentro de 20 ms).
- Licencias: las voces son CC BY / CC BY-SA / Apache; hay que atribuirlas.
- Instalación: `pip install "piper-tts[alignment]"` y modelos de 63–137 MB por voz. No se probó en esta PC.

**espeak-ng** (ya está la biblioteca): eventos de fonema exactos, probados en 12 palabras. Los límites tienen sentido acústico (fricativas con muchos cruces por cero, nasales con pocos). Observaciones: el evento de una oclusiva cae en la explosión; hay eventos vacíos (pausas) a filtrar; las oclusivas duran 17–24 ms (hace falta duración mínima o padding); 104 variantes de timbre.

**MSWC** (CC BY 4.0; en 1957 h, fr 754 h, es 349 h; clips de 1 s de Common Voice): miles de hablantes reales, pero **sólo límites de palabra**, alineados con grafemas, recortados de habla continua y con 5–21 % de errores en escucha. Para fonemas habría que correr MFA (acierta dentro de 25 ms en ~60–72 % de los fonemas). Sirve como validación natural, no como fuente principal. Descargas de 5–26 GB.

Descartados como principal: MMS-TTS (no comercial, entra por letras, sin duraciones), XTTS (no comercial, sin alineación), Common Voice "Single Word" (14 palabras), MLS (sin alineación, 651 GB en inglés).

Dato de la literatura: EARSHOT (Magnuson et al. 2020) entrenó con 10 voces sintéticas y 1000 palabras, y generalizó a voces no vistas sólo 33 %. El test de hablante no visto se reporta aparte.

<!-- section:transcripcion -->
## 3. Transcripción: lo que hay que normalizar

Prueba de espeak contra WikiPron (400 palabras al azar por idioma, mayormente raras):

| Idioma | Error por fonema | Palabras exactas |
|---|---|---|
| es (es-419) | 2,0 % | 90 % |
| fr | 9,4 % | 76 % |
| en-us | 10,1 % | 61 % |

Hay que repetirlo sobre las palabras frecuentes reales, contra Lexique y CMUdict, con una tabla de mapeo explícita. Normalizaciones nuevas que agregar a F1b:
- es-419: la "ll" sale como dos fonemas (calle = k a j j e) y la "y" como ʝ: **j j → ʝ**. Si no, sube H(P|G) del español de forma espuria. También ɛ → e y ŋ → n.
- fr: nj → ɲ.
- Descartar palabras con marcas de cambio de idioma `(en)…(fr)` (préstamos).
- Validar que ningún símbolo se trunque (el nombre del evento ocupa 8 bytes).

Dialecto: daniela (es_AR) y claude (es_MX) usan `es-419`; las voces es_ES usan `es` (θ, ʎ). Si se pasa a Piper la transcripción es-419 como `[[...]]`, todas las voces dicen los mismos fonemas, pero una voz es_ES seseando hay que escucharla.

<!-- section:pseudopalabras -->
## 4. Pseudopalabras

Wuggy genera ortografía, y fonemizarla con espeak mete justo la ambigüedad que se quiere medir. Mejor: generar la pseudopalabra **en fonemas** (onset-rima sobre el léxico IPA de train), sintetizarla con la misma voz desde `[[fonemas]]`, y guardar la grafía aparte.

<!-- section:riesgos -->
## 5. Riesgos

1. Distinto número de voces por idioma confunde el efecto: igualar número y género.
2. Las voces de un modelo multivoz comparten vocoder: menos variabilidad que hablantes reales.
3. Alineación de Piper experimental y cuantizada: validar con MFA antes de usarla.
4. Desajuste entre la variante de la transcripción y la de la voz.
5. Sin test manuscrito para la mayoría de los acentos franceses.
6. Licencias: atribución de voces y fuentes; MBROLA, MMS y XTTS restringen el uso.

<!-- section:piloto -->
## 6. Piloto de Piper (2026-11-23)

`scripts/pilot_piper.py` y `scripts/pilot_piper_report.py`; salidas en `experiments/pilot_piper/` (los wav no se versionan). Piper 1.8.0, 20 palabras por idioma elegidas por su ortografía difícil (perro/pero, gente, guerra, pingüino; oiseau, femme, fils; through, knight, colonel, yacht), 2 voces por idioma, y espeak-ng 1.52 con eventos como referencia de límites exactos. Los dos audios son distintos, así que no se comparan instantes: se compara si cada segmento tiene la firma acústica de su clase.

Resultados:
- **Fonemas:** los de Piper coinciden con los de espeak en las 60 palabras y las 6 voces. La única discrepancia fue de espeak contra sí mismo ("one": acento ˈ en el evento, ˌ en la transcripción).
- **Entrada IPA cruda:** `[[kˈaʝe]]` funciona: Piper dice la "ll" normalizada y la alinea como un solo fonema. Se puede pasar la transcripción normalizada a todas las voces.
- **Cobertura:** la alineación suma exactamente la duración del audio en todas las palabras. Resolución de 256 muestras (11,6 ms); el acento ˈ recibe muestras propias y se suma a su vocal.

| Voz | Fricativa sorda con más cruces por cero que las vocales | Oclusiva con menos energía que las vocales | Duración mínima / mediana |
|---|---|---|---|
| espeak (referencia) | 27/27 | 33/33 | 15 / 93 ms |
| es_AR-daniela-high | 10/10 | 10/13 | 23 / 58 ms |
| es_MX-claude-high | 8/10 | 4/13 | 35 / 93 ms |
| fr_FR-upmc-medium jessica | 10/10 | 6/8 | 23 / 81 ms |
| fr_FR-upmc-medium pierre | 10/10 | 7/8 | 23 / 93 ms |
| en_US-libritts_r-medium #0 | 6/7 | 12/12 | 35 / 116 ms |
| en_US-libritts_r-medium #1 | 5/7 | 12/12 | 35 / 104 ms |

Lectura de los espectrogramas (`experiments/pilot_piper/spectrograms.png`):
- En español los límites caen donde se ve la fricción y los formantes (chancho, queso), con corrimientos de algunas decenas de ms en daniela.
- En inglés (libritts) los límites tienden a caer tarde: la fricción de /ʃ/ en "ship" empieza unos 50 ms antes que su segmento.
- En claude, la mayoría de las oclusivas no tienen menos energía que las vocales (4/13): el segmento parece incluir parte de la vocal vecina.
- **fr_FR-mls-medium quedó descartada:** audio con mucho ruido de fondo y fonemas de unos 400 ms ("tasse" dura 1,2 s). La voz jessica de upmc también tiene ruido y en "chapeau" arranca después de 0,4 s de silencio.

Conclusión:
- **Piper sirve para las palabras habladas** (voz natural, varias voces, los mismos fonemas que la transcripción y entrada IPA normalizada). Hace falta filtrar voces por calidad (relación señal/ruido, duración) antes de usarlas.
- **Sus límites de fonema son aproximados:** plausibles en español, corridos en algunas voces. Para cortar fonemas no alcanza todavía: hay que validarlos con un alineador independiente (MFA, o un reconocedor de fonemas wav2vec2 con `forced_align`) y medir el corrimiento por voz.
- Mientras tanto, el banco de fonemas puede salir de espeak-ng (límites exactos), sabiendo que eso mete una diferencia de voz entre palabras y fonemas.
- Falta la escucha humana: los wav están en `experiments/pilot_piper/wav/`.

<!-- section:validacion -->
### Validación con un alineador independiente (2026-11-23)

`scripts/validate_piper_alignment.py`: wav2vec2-xlsr-53-espeak-cv-ft (Xu et al. 2021), un reconocedor CTC de fonemas de espeak, con alineación forzada sobre la secuencia de fonemas conocida (`torchaudio.functional.forced_align`, pasos de 20 ms). Primero se calibra sobre el audio de espeak, cuyos límites son exactos; después se aplica a Piper. Error = límite de la fuente − límite del alineador, sólo límites internos. Salidas: `experiments/pilot_piper/boundary_errors.csv` y `boundary_summary.csv`.

| Voz | Límites | Sesgo (mediana) | Error absoluto mediano | ≤ 20 ms | ≤ 40 ms |
|---|---|---|---|---|---|
| **espeak (límites exactos: piso del alineador)** | 169 | −25 ms | 27 ms | 38 % | 82 % |
| es_AR-daniela-high | 73 | −2 ms | 12 ms | 73 % | 88 % |
| es_MX-claude-high | 73 | +15 ms | 21 ms | 49 % | 89 % |
| fr_FR-upmc-medium jessica | 51 | −7 ms | 19 ms | 53 % | 88 % |
| fr_FR-upmc-medium pierre | 51 | −3 ms | 19 ms | 51 % | 80 % |
| en_US-libritts_r-medium #0 | 45 | −16 ms | 19 ms | 51 % | 73 % |
| en_US-libritts_r-medium #1 | 45 | −12 ms | 22 ms | 42 % | 78 % |

Por clase de fonema (error absoluto mediano; sesgo entre paréntesis):

| Clase | espeak (exacto) | Piper |
|---|---|---|
| Vocal | 23 ms (−22) | 14 ms (−1) |
| Oclusiva | 5 ms (+1) | 41 ms (−40) |
| Fricativa | 44 ms (−44) | 28 ms (−22) |
| Nasal | 36 ms (−36) | 21 ms (+8) |
| Líquida y otras | 32 ms (−25) | 19 ms (+9) |

Lectura:
- **El alineador no es más fino que lo que se quiere medir.** Sobre audio con límites exactos se equivoca 27 ms en mediana y llega tarde a las fricativas (−44 ms). Además espeak es voz robótica, fuera de lo que vio en su entrenamiento (Common Voice), así que este piso probablemente es pesimista.
- **A esta resolución, Piper no se distingue de límites exactos:** todas sus voces tienen error mediano de 12–22 ms contra el alineador, menor que el de espeak. No hay ninguna voz con un corrimiento grande.
- **Oclusivas, una diferencia de convención:** Piper empieza la oclusiva en el cierre (silencio) y el alineador y espeak en la explosión, unos 40 ms después. No es un error, pero hay que fijar la convención: la oclusiva cortada incluye cierre y explosión.
- **Lo que esto no prueba:** que los límites de Piper sean buenos por debajo de ~25 ms. Para eso hace falta un alineador con pasos de 10 ms y límites modelados, como MFA (conda), o anotación manual de unas decenas de palabras.

Decisión práctica propuesta: usar Piper para palabras **y** para cortar fonemas, con la convención de oclusivas de arriba, un margen de contexto de ±20 ms en cada corte, duración mínima, y filtrar voces con ruido (descartada `fr_FR-mls`). Revalidar con MFA cuando se instale conda.

<!-- section:decisiones -->
## 7. Decisiones del usuario

1. ~~¿Piper o espeak-ng?~~ **Decidido (2026-11-23): Piper para palabras y fonemas**, con la convención de oclusivas, margen de ±20 ms, duración mínima y filtro de voces. espeak-ng queda como respaldo.
2. ~~¿Autorizás instalar `piper-tts[alignment]`?~~ Instalado (1.8.0). ~~¿Bajamos el resto de las voces?~~ **Bajadas (2026-11-26)**: 6 españolas y 4 francesas más (~610 MB, md5 del índice). Pasan el filtro 6 en español y sólo 4 en francés (gilles y mls_1840 fallan por duración). **Decidido (2026-11-26): 4 voces por idioma** (2 F + 2 M; 1 F + 1 M de test, 2 de entrenamiento), porque el francés no tiene más voces que pasen el filtro y una cantidad distinta de voces confundiría el efecto del idioma con la variedad de hablantes. En español y en inglés las voces se eligen al azar con semilla entre las que pasan. **Actualización (2026-12-03):** las 4 del inglés eran hablantes de libritts_r, así que las de test no eran voces nuevas para el juez. Ahora test es hfc_female + hfc_male (sorteadas entre 6 voces de un solo hablante que pasan el filtro, `scripts/swap_en_test_voices.py`); train sigue en libritts #29 y #78.
3. ¿Bajamos MSWC del español (4,9 GB) para la validación natural, o lo dejamos para después? **Actualización (2026-12-01):** se bajaron sólo los metadatos de es, fr y en (537 MB, `data/reference/mswc/`, sin versionar) para ver si sirve como fuente de voces para los jueces (con 2 voces de Piper no generalizan, `experiments/judges_pilot/`). Cobertura del vocabulario de 1200, con clips válidos: es 1062 (891 con ≥ 10 hablantes), fr 1134 (1000), en 1183 (1169); el género declarado es mayoría masculino y casi siempre falta (`experiments/mswc/coverage.json`, `scripts/mswc_coverage.py`). Audio: 7,4 / 13,4 / 35 GB; los clips del vocabulario son ≈ 1,0 / 1,3 / 3,2 GB si los archivos se pueden filtrar por palabra. **Prueba con un archivo (es/dev/2, 70 MB):** cada archivo tiene 60 000 clips en orden alfabético de palabra, así que las palabras del vocabulario caen en todos (475, 490 y 97 en los tres de es/dev): hay que bajar todo el idioma, pero se puede procesar archivo por archivo, guardar sólo nuestras palabras y borrar el archivo (quedan ≈ 1,0 / 1,3 / 3,2 GB). Los clips son opus de 48 kHz, de 1 s exacto con relleno de silencio digital y ≈ 0,3 s de habla (mediana); se oye ruido de fondo y en varios queda un pedazo de la palabra siguiente, porque se cortaron de oraciones con alineación automática. En el archivo de prueba, 1017 clips del vocabulario de 769 hablantes distintos. **Bajado el español (2026-12-01):** 158 721 clips de 1062 palabras, 8522 hablantes, 2,3 GB guardados en `data/audios/es/mswc_words/` (los 7,4 GB de archivos se borraron al procesarlos). Con ellos el juez de palabras pasa de 20,9 % a 71,7 % en voces no escuchadas (`experiments/judges_pilot/README.md`). **Bajados francés e inglés (2026-12-02/03):** fr 235 488 clips de 1134 palabras, 10 188 hablantes (train 7700, val 985, test 1503), 3,8 GB; en 602 528 clips de 1183 palabras, 44 118 hablantes (train 32 990, val 4463, test 6665), 9,4 GB. Los wav de 16 kHz ocupan unas 2–3 veces lo que el opus estimado. El inglés se cortó en 90 de 112 archivos y se retomó con `--resume`. Los tres idiomas tienen ahora la misma fuente de habla real para el juez de palabras; falta entrenar fr y en.
4. ¿Autorizás bajar fuentes de Google Fonts (el repo completo pesa >1 GB; se puede bajar sólo la selección)?
5. ¿Te interesa juntar letras manuscritas propias (10–20 personas) para el test del francés?
6. ¿Mayúsculas y minúsculas como variantes de la misma clase?

## Referencias

Detalle de lo que se abrió de cada una en los informes de esta revisión; las principales:
- Cohen et al. 2017, EMNIST, arXiv:1702.05373.
- UJI Pen Characters v2: https://archive.ics.uci.edu/dataset/177
- Ediboğlu Bartos et al. 2020, T-H-E: https://github.com/bartosgaye/thedataset
- Google Fonts: https://github.com/google/fonts y https://fonts.google.com/metadata/fonts
- Hannagan et al. 2021, PNAS 118(46) e2104779118. Agrawal & Dehaene 2024, arXiv:2403.06159. Testolin, Stoianov & Zorzi 2017, Nat Hum Behav 1:657–664. Janini et al. 2022, PLoS Comput Biol 18(9) e1010522.
- Piper: https://github.com/OHF-Voice/piper1-gpl (`docs/ALIGNMENTS.md`) y https://huggingface.co/rhasspy/piper-voices
- Mazumder et al. 2021, MSWC, NeurIPS Datasets & Benchmarks. https://huggingface.co/datasets/MLCommons/ml_spoken_words
- Montreal Forced Aligner: https://montreal-forced-aligner.readthedocs.io · Rousso et al. 2024, arXiv:2406.19363.
- Magnuson et al. 2020, EARSHOT, Cognitive Science 44:e12823.
- WikiPron: https://github.com/CUNY-CL/wikipron · CMUdict · Lexique 3.83 · wordfreq · SUBTLEX-US · EsPal · Wuggy.
