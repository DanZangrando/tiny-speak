# Plan: fonemas IPA, blanco alineado y opacidad medida

> **Registro histórico (2026-12-04).** El diseño vigente está en [`paper/paper.html`](paper/paper.html) y en [`docs/pasos/`](docs/pasos/README.md); este documento se conserva por las decisiones fechadas que registra.

Planificado el 2026-11-23 por `pipeline-architect`, contrastado con la literatura por `methods-evidence-reviewer` (fuentes en `referencias.md`). **Estado al 2026-11-23:** F1 implementada y corrida (vocabulario, IPA, alineación y opacidad; cifras en `PREREGISTRO.md` y nodos `t_ipa`, `t_align`, `p_vocab` y `t_opacity` en `pipeline.yaml`); F2 (audio con Piper) corrida completa el 2026-11-26 con 4 voces por idioma (2 F + 2 M), 2 de test (`data/voices/registry.json`, informes en `data/audios/<lang>/report.json`); F3 con el entrenamiento de los jueces adaptado al audio de Piper (`training/piper_dataset.py`, `training/runner.train_judge`, compuerta en test con voces no escuchadas) y un piloto en español que no pasa la compuerta por falta de generalización a voces nuevas (`experiments/judges_pilot/README.md`); F4–F7 sin implementar; el speller y el lector todavía leen el formato viejo. Los demás nodos de la sección 9 se agregan a `pipeline.yaml` al implementar su fase, sin renombrar ids existentes (los usa `api/schema.py`).

<!-- section:hipotesis -->
## 0. Dónde vive el efecto

La hipótesis del usuario: pasar de reconocer una serie de fonemas a la imagen auditiva de la palabra es más simple cuanto más transparente es la ortografía.

La literatura ubica el efecto de la profundidad ortográfica en la **decodificación grafema → fonema** (Seymour et al. 2003; Katz & Frost 1992; Ziegler & Goswami 2005). Si el speller entrega el fonema correcto de cada palabra, el lector recibe fonología limpia, y en el paso fonemas → palabra ya no hay ortografía: lo que cambia entre idiomas es fonología, largo, sílabas y voz. Por eso hay dos formas de la hipótesis, y el diseño mide las dos con tres variantes:

| Variante | Qué es | Predicción |
|---|---|---|
| **S0, speller puntual** | Cada letra aislada → fonema. No puede usar contexto; su techo es el de Bayes, Σ_g p(g)·max_p p(p\|g). En inglés transmite la ambigüedad al lector. | **H2**: el efecto aparece en P2W (reparar una secuencia "por regla" hacia la palabra real). Es la lectura literal de la hipótesis. |
| **S1, speller con ventana ±k** | Reglas sensibles al contexto local (c ante e/i). | **H1**: el efecto aparece en el speller (más épocas, menos exactitud en palabras no vistas en inglés); P2W(S1) se acerca al oráculo. |
| **P2W oráculo** | El lector recibe los fonemas verdaderos. | Control: mide la dificultad fonológica y léxica sin ortografía. |

**Efecto ortográfico = diferencia entre idiomas de P2W(S0) − la del oráculo**, con su dispersión entre semillas. Para H2 el predictor por palabra es la distancia de edición fonémica entre la pronunciación por regla y la real.

Redacción defendible:
- **H2 (principal propuesta):** "Cuando la decodificación usa correspondencias grafema-fonema sin contexto, acceder a la forma hablada de la palabra cuesta más cuanto más se aleja la pronunciación por regla de la real, y esa distancia crece con la opacidad H(fonema|grafema) de la ortografía."
- **H1:** "En un modelo que aprende a convertir grafemas en fonemas según la palabra, la dificultad de aprendizaje aumenta con H(fonema|grafema), con la fonología del léxico fija."
- **Predicción para idiomas reales:** es ≤ fr < en en lectura; la diferencia es–fr puede ser chica (OTEANN: 85 % vs 80 % de palabras correctas).
- **Conclusión permitida:** la estadística del mapeo ortográfico alcanza para producir, en este modelo, diferencias de aprendibilidad en el mismo orden que en niños. **No permitida:** que demuestra un mecanismo de la conciencia fonológica humana (el modelo no tiene tareas metafonológicas), o que la diferencia entre idiomas reales es sólo ortográfica, salvo que se sostenga con ortografías artificiales y no aparezca en las vías aisladas.

<!-- section:jueces -->
## 0b. Cómo se entrena y se comprueba: los expertos como jueces

Así funciona hoy, según `components/diagrams.py` (`get_reader_diagram`, `get_tiny_reader_diagram`) y `training/reader_module.py`, y según el usuario (2026-11-23). El plan lo conserva; los cambios de las fases F3–F5 se montan sobre este esquema.

1. **Expertos sensoriales, entrenados primero y después congelados:**
   - TinyEyes: imagen de una letra → identidad de la letra (el "ojo").
   - TinyEars-fonemas (**juez 1**): espectrograma mel de un fonema → fonema.
   - TinyEars-palabras (**juez 2**): espectrograma mel de una palabra hablada → palabra.
2. **Bancos de "imágenes auditivas":** el centroide del embedding oculto de cada juez sobre audio real, por fonema (juez 1) y por palabra (juez 2).
3. **TinySpeller (G2P):** cada letra de la palabra pasa por TinyEyes congelado, y el proyector la lleva al espacio oculto del juez 1: una serie de fonemas imaginados, uno por letra. Pérdida = `w_mse` · MSE contra el centroide del fonema blanco + `w_perceptual` · entropía cruzada del clasificador del juez 1 aplicado al fonema imaginado.
4. **TinyReader (P2W):** recibe esa serie de fonemas imaginados (del speller congelado) y la integra con una Bi-LSTM en una imagen auditiva de la palabra, en el espacio oculto del juez 2. Pérdida = MSE contra el centroide de la palabra + entropía cruzada del clasificador del juez 2.
5. **Comprobación del aprendizaje:** un fonema imaginado está bien si el juez 1 lo reconoce como el fonema correcto; una palabra leída está bien si el juez 2 la reconoce. La lectura se mide por si "el oído" reconoce lo que la vista imaginó.

Qué cambia con este plan, dentro del mismo esquema:
- **Blanco del juez 1 en G2P:** el fonema que la letra tiene **en esa palabra** (alineación IPA), no un fonema fijo por letra. El juez 1 tiene que haber aprendido fonemas reales, cortados de palabras (Piper), no nombres de letras.
- **Jueces válidos antes de juzgar:** un juez en el azar no puede comprobar nada (hoy TinyEars-palabras está en 2 %). Umbrales de la sección 5, medidos en voces y variaciones que el juez no vio. El cuaderno 02 de la versión anterior entrenaba y evaluaba a los expertos sobre el 100 % de los datos: eso no dice si el juez es confiable.
- **El juez 2 conoce todas las palabras** (las 1200), porque el niño ya conoce la palabra hablada; el speller y el lector se entrenan sólo con las de train y se prueban en las retenidas.
- **Juez independiente para evaluar (control nuevo):** el lector se entrena para que el juez 2 lo apruebe, así que medir con ese mismo juez es en parte circular: puede encontrar embeddings que el juez acepta pero que no se parecen a ninguna palabra real. Se evalúa también con:
  - un **segundo juez** del mismo tipo, entrenado con otra semilla y nunca usado en la pérdida;
  - el **centroide más cercano** en el espacio del juez (sin su clasificador).
  
  Si el juez de entrenamiento aprueba y el independiente no, el aprendizaje es del juez, no de la palabra.
- **Oráculo:** en lugar de los fonemas imaginados, el lector recibe los centroides del juez 1 de los fonemas verdaderos. Mismo formato, mismo juez 2.

<!-- section:decisiones -->
## 1. Decisiones del usuario (bloquean la fase 1)

1. ¿Hipótesis principal H2 (P2W con speller puntual) o H1 (speller con contexto)? Se miden las dos; se pre-registra cuál es la principal.
2. ¿Unidad visual = letra (la segmentación se aprende) o grafema multiletra (dado)?
3. ¿Español con voz `es-419` (seseo, [ʝ]) o castellano `es` (θ)? No hay rioplatense con [ʃ].
4. ¿Transcripción fonémica (alófonos β ð ɣ ɾ normalizados) o fonética?
5. ~~¿Fuente de audio?~~ **Decidido (2026-11-23): Piper multivoz para palabras y fonemas**, desde la transcripción IPA normalizada, con los cortes de fonema que da su alineación. Ver `PLAN_DATOS.md` §6.
6. ¿Autorizás instalar `espeak-ng` (apt) o `phonemizer` (pip), y descargar SUBTLEX-ESP/EsPal, Lexique 3.83, SUBTLEX-US, CMUdict y Wuggy?
7. ¿Vocabulario equiparado independiente por idioma (N = 300) en lugar de las traducciones de `basico_español`?
8. ¿Cinco semillas con la cadena entera por semilla, o vías aisladas fijas?
9. ¿Criterio = 0,80 durante 3 épocas, máximo 200? ¿Dificultad por épocas hasta criterio, por exactitud en palabras retenidas y pseudopalabras, o ambas (recomendado, más área bajo la curva)?
10. ¿Podés alinear a mano 30 palabras por idioma (patrón oro) y escuchar 20 por idioma?
11. ¿Se incluyen ortografías artificiales (F7)? La revisión de literatura las recomienda como prueba principal (Smith, Monaghan & Huettig 2021).
12. ~~¿Equiparar el vocabulario por número de fonemas y frecuencia, sin el número de letras?~~ **Decidido (2026-11-26): sí.** El número de letras queda como covariable. Igualarlo dejaba afuera los dígrafos del francés y del inglés y sobrerrepresentaba los del español (`FONEMAS.md` §4).
13. ¿Muestrear el entrenamiento según la frecuencia de las palabras? Hace falta para probar la interacción frecuencia × consistencia que predice el conexionismo (`TESIS.md` §4, P2).
14. ~~¿Qué hacer con las clases de fonema con menos de 20 ejemplos de entrenamiento?~~ **Decidido (2026-11-27):** se completan con palabras del pool fuera del vocabulario, sólo para el juez de fonemas (`FONEMAS.md` §5). Al adaptar `training/` (F3), el juez 1 tiene que leer también `data/audios/<lang>/phonemes_pool/`.

<!-- section:comprobado -->
## 2. Lo que se comprobó en esta PC

- El comando `espeak-ng` no está; `libespeak-ng.so.1` (1.52.0) sí, con voces es, es-419, fr, en-US. Probado por ctypes: `es-419` perro→pˈero, cielo→sjˈelo; `fr` oiseau→wazˈo; `en-us` through→θɹˈuː.
- **Eventos de fonema de espeak:** sintetizar "chancho" da el instante de cada fonema (tS@48, 'a@108, n@218, tS@336, o@395 ms). Es alineación forzada exacta y gratis sobre su propio audio.
- El fonema aislado con `[[...]]` es frágil (vocal epentética, deletreo).
- torchaudio 2.9 tiene `forced_align` y `MMS_FA`. No están phonemizer, epitran, transformers ni panphon.
- Los diccionarios son traducciones (50/49/49 palabras), con expresiones de varias palabras, español sin tildes y homógrafos ("fils").

<!-- section:fases -->
## 3. Fases

```
F0 decisiones + instalación ─┬─> F1a pool y frecuencias ─> F1b IPA ─> F1c alineación ─> F1d vocabulario equiparado + partición + pseudopalabras ─> F1e opacidad (pre-registro)
                             └─> F2-código (audio por idioma, eventos espeak, letras)   (paralelo con F1a–c)
F1d ─> F2-corrida (síntesis de palabras y pseudopalabras, cortes de fonema, render de letras)
F2 ─> F3 vías aisladas × idioma × semilla (ears_ph ‖ ears_w ‖ eyes) ─> bancos por idioma ─> control de vías aisladas
F3 ─┬─> F4 speller (S0 ‖ S1 ‖ barajado) ─> F5 lector (P2W(S0) ‖ P2W(S1) ‖ nulos)
    ├─> F5-oráculo (paralelo con F4)
    └─> F7 ortografías artificiales (paralelo con F4/F5)
F1e + F4 + F5 + oráculo + F7 ─> F6 comparación (idioma × variante × semilla, y por ítem)
```

**F1. Vocabulario, IPA, alineación y opacidad (CPU).**
- F1a: unas 10 000 palabras frecuentes por idioma (eran 3000; se subió el 2026-11-26 para que el vocabulario equiparado cubra las clases de fonema), una sola palabra, con tildes, sin homógrafos heterófonos.
- F1b: espeak-ng con separador `_`; normalización fonémica explícita y versionada (es β→b, ð→d, ɣ→g; fr `nj`→ɲ si Lexique lo confirma; en ɾ→t/d; sin acentos). Inventario `data/fonemas/phonemes_ipa.json`; el `phonemes.json` actual queda como rama de comparación.
- F1c: alineación letra→{ε, 1, 2 fonemas} por EM propia (`utils/g2p_align.py`, ~150 líneas, con reinicios y semilla). m2m-aligner o Phonetisaurus sólo como referencia de validación. Restringida al inventario del modelo.
- F1d: muestreo estratificado (n_letras × n_fonemas × banda Zipf), mismo N por idioma, **partición por palabras**, 50 pseudopalabras por idioma (recombinación onset-rima o Wuggy).
- F1e: opacidad registrada **antes de entrenar**; las predicciones se escriben con el orden medido.

**F2. Audio y letras por idioma.** **Piper** (decidido 2026-11-23, ver `PLAN_DATOS.md` §6) para palabras, pseudopalabras y cortes de fonema:
- Entrada: la transcripción IPA normalizada de F1b como `[[...]]`, igual para todas las voces de un idioma.
- Voces: el mismo número por idioma y el mismo reparto de género, filtradas por calidad (ruido, duración); unas 2 retenidas para test de hablante no visto. Descartada `fr_FR-mls`.
- Variación dentro de cada voz: `noise_scale`, `noise_w_scale` y `length_scale`, con semilla.
- Cortes de fonema desde la alineación de Piper sobre el audio base (la aumentación va después), agrupando los puntos de código en los fonemas de espeak y sumando el acento a su vocal. Convención: la oclusiva incluye cierre y explosión. Margen de contexto de ±20 ms y duración mínima.
- espeak-ng con eventos queda como respaldo y referencia de límites exactos; gTTS como rama de comparación.
- Revalidar los límites con MFA (pasos de 10 ms) cuando se instale conda.

Rutas `data/audios/<lang>/{words,pseudowords,phonemes}/<id>/`, con ids ASCII y el mapa en `data/lexicon/<lang>/units.json` (arregla el bug 8). Unidad visual = letra del idioma, con diacríticos; imágenes de Google Fonts partidas por familia (ver `PLAN_DATOS.md` §1).

**F3. Vías aisladas por idioma y semilla.** TinyEars-fonemas (cortes, con clase silencio para ε), TinyEars-palabras (todas las palabras: el niño conoce la palabra hablada) y TinyEyes. Bancos por idioma con M = 20 muestras al azar de palabras de train, guardados como artefacto de la corrida.

**F4. Speller.** Nuevo `WordSpellerDataset`: cada ítem es una palabra con una imagen por letra y el fonema alineado por posición; las palabras de test usan imágenes del split de test de TinyEyes. `models/tiny_speller.py` con `context: none | window | bilstm`. BiLSTM sólo como cota superior: puede memorizar la palabra y hacer el trabajo del lector. Métricas: exactitud por token, en letras ambiguas, palabra entera, κ, y techo de Bayes en el meta.

**F5. Lector.** P2W(S0), P2W(S1), oráculo (mismo formato y largo de entrada) y nulos. `evaluate_and_save` evalúa en test y pseudopalabras (arregla los bugs 2 y 3). Pseudopalabras: rango del audio correcto entre 20 distractores del mismo largo (azar 1/21).

**F6. Comparación.** Tabla idioma × variante × semilla, con media e IC entre semillas, el azar y el techo de Bayes al lado, y H(P|G) y H(G|P). Sin p-valores entre 3 idiomas: la evidencia dosis–respuesta sale del análisis por ítem (modelo mixto, palabra y semilla aleatorias) y de F7.

**F7. Ortografías artificiales (recomendada).** Fonología y audio del español fijos; grafías artificiales con H(P|G) de 0; 0,5; 1,0 y 1,5 bits, más un control barajado. Separa la ortografía de la voz, el léxico y la estructura silábica.

<!-- section:opacidad -->
## 4. Opacidad (`t_opacity`)

- Principal: H(P|G) = Σ_g p(g)·H(P|G=g) en bits, dirección **lectura**, ponderada por tipo (y por token como dato).
- Por letra: H, p(g), tabla de contingencia y techo de Bayes (predicción numérica directa para S0).
- Con contexto: H(P | G, ±1) y ±2: predice cuánto gana S1.
- H(G|P) (escritura) reportada aparte: el francés se lee bastante consistente pero se escribe muy inconsistente (Schmalz et al. 2026; OTEANN: escritura fr 28 %).
- Complejidad aparte de impredictibilidad (Schmalz et al. 2026): tamaño del inventario, % de grafemas multiletra, % de palabras con igual cantidad de letras y fonemas.
- Estimación: Miller–Madow, IC 95 % por bootstrap sobre palabras (B = 2000), mismo número de tokens por idioma. Se calcula sobre el pool grande (caracteriza la ortografía) y sobre el vocabulario del experimento.
- Referencias para comparar: Shavit 2026 (preprint) da H(P|G) en 0,936 y es 0,323 bits.

<!-- section:controles -->
## 5. Controles y criterios de aceptación

| Control | Criterio |
|---|---|
| Transcripción | Error por fonema ≤ 5 % contra un léxico de referencia; 0 símbolos fuera del inventario; escucha de 20 palabras por idioma. **Desvío registrado (2026-11-23):** se validó contra WikiPron (los tres idiomas con la misma fuente) en lugar de CMUdict y Lexique; queda pendiente cruzar con esos dos |
| Alineación | La EM se ajusta sobre todo el pool, incluidas las palabras de test: son etiquetas del speller, no entradas del modelo; la lectura por regla y las pseudopalabras usan sólo train. Acuerdo ≥ 95 % por letra con 30 palabras alineadas a mano por idioma; sd de H entre reinicios < 0,02 bits; ≤ 2 % sin alineación |
| Vocabulario | Mismo N; SMD < 0,1 entre idiomas en n_letras, n_fonemas y Zipf; ninguna forma compartida entre train y test |
| Audio | Eventos de fonema = fonemas IPA en el 100 % de las palabras; ≥ 20 tokens de train por clase fonémica |
| TinyEyes | Test ≥ 98 % por idioma; ≥ 90 % con una fuente no vista |
| TinyEars-fonemas | κ en test ≥ 0,8 por idioma; calidad del banco reportada |
| TinyEars-palabras | Test ≥ 90 % por idioma (hoy está en azar) |
| Speller S0 | Test dentro de ±0,05 del techo de Bayes; si lo supera, hay fuga |
| Nulos | Speller barajado ≈ max p(fonema); speller transparentizado (en con el fonema más frecuente por letra) como manipulación causal; lector al azar ≈ 1/N; lector con orden barajado por debajo del normal |
| Oráculo | Si ya ordena los idiomas como P2W(S0), el efecto no es ortográfico |
| Opacidad | Registrada antes de entrenar; si no da es < fr < en con IC sin solapamiento, se avisa antes de seguir |
| Réplica | ≥ 5 semillas por idioma y variante; cadena entera por semilla |
| Criterio | 0,80 en val durante 3 épocas, máximo 200, sin early stopping; censura declarada (mediana y fracción censurada); umbral absoluto, igual en los tres idiomas; más área bajo la curva |
| Hiperparámetros | Los mismos en los tres idiomas |

<!-- section:riesgos -->
## 6. Riesgos

1. Vocabulario chico: con 50 palabras H está sesgada y el test tiene 10 palabras.
2. Circularidad de espeak: la opacidad medida es la de sus reglas. Cruce con léxicos de referencia.
3. Dialecto y normalización cambian H; dejar alófonos sube la del español de forma espuria.
4. El español también tiene ambigüedad por letra (c, g, h, qu/gu, y, r/rr): S0 no llega a 100 % ni en español.
5. Clases raras (ε, k+s) dan bancos ruidosos.
6. Cortes de oclusivas de 50–60 ms: hace falta duración mínima o padding.
7. Inventarios distintos (es ~24–28, fr ~35, en ~40): usar κ y mostrar el azar.
8. Sólo tres idiomas: no hay inferencia entre idiomas sin F7 y el análisis por ítem.
9. La diferencia es–fr puede no separarse del ruido entre semillas.
10. Cómputo: ~165 corridas (3 idiomas × 5 semillas × variantes) en la RTX 3080. Estimar con una corrida piloto.

## 7. Archivos por fase

- **F1:** nuevos `utils/ipa.py`, `utils/g2p_align.py`, `utils/opacity.py`, `utils/vocab_builder.py`, `data/lexicon/<lang>/{pool,vocab,align,pseudowords}.tsv`, `units.json`, `data/fonemas/phonemes_ipa.json`. Cambian `utils/vocabulary.py`, `api/schema.py`, `training/runner.py` y tests.
- **F2:** `utils/audio.py` (síntesis espeak con eventos, cortes, `save_audio_file(lang, kind, unit_id, …)`), `training/audio_dataset.py`, `training/config.py`, `utils/graphemes.py`, `utils/visual.py`, `training/visual_dataset.py`.
- **F3:** `training/reader_module.py` (bancos por idioma como artefactos), `training/audio_module.py` (clase silencio), `training/runner.py` (cadena por semilla).
- **F4:** `training/reader_dataset.py` (`WordSpellerDataset`), `models/tiny_speller.py` (`context`, `ventana_k`), `training/reader_module.py`, `training/callbacks.py` (criterio y área bajo la curva desde `history.jsonl`).
- **F5:** `training/reader_module.py` (`speller_fuente`), `training/reader_dataset.py`, `runner.evaluate_and_save`.
- **F6:** nuevo `training/transparency.py`, `GET /api/results/transparency`, `/resultados/transparencia`.
- **F7:** nuevo `utils/artificial_orthography.py`.

Agentes: todo lo de entrenamiento en `model-trainer` (a traer del gremio). Skill nueva `ipa-alignment` (transcripción, normalización, EM, entropías); actualizar `tts-stimuli` para espeak con eventos. Supervisan `methods-evidence-reviewer` y `protocol-auditor` (que H se registre antes de entrenar y que se evalúe en test). `app` agrega la opacidad al lado de cada resultado y la tabla por letra.

## 8. Parámetros nuevos para `api/schema.py`

- `transcribe_vocab` (generate, cpu, `t_ipa`): `voz_es` (es-419 | es), `voz_fr` (fr-fr | fr-BE), `voz_en` (en-us | en-gb-x-rp), `nivel` (fonemico | fonetico), `quitar_acento`.
- `build_vocab` (config, `p_vocab`): `n_palabras` 1200 (60–2700; antes 300, subido el 2026-11-26 por la cobertura de clases), `fraccion_val`, `fraccion_test`, `n_pseudopalabras` 50, `generador_pseudo` (recombinacion | wuggy), `smd_max` 0.1, `seed`.
- `align_g2p` (cpu, `t_align`): `nivel_unidad` (letra | grafema), `max_fonemas_por_letra` 2 (1–3), `permitir_epsilon`, `em_iter` 50, `em_reinicios` 5, `seed`.
- `measure_opacity` (eval, cpu, `t_opacity`): `ponderacion` (tipo, token), `estimador` (miller_madow | plugin), `bootstrap_B` 2000, `contexto_k` (0, 1, 2), `igualar_tokens`.
- `generate_audio` suma `sintetizador` (piper | espeak-ng | gtts; defecto piper), `voces` (lista por idioma, con `voces_test`), `variaciones_por_voz`, `noise_scale`, `noise_w_scale`, `length_scale` (rangos), `fuente_fonema` (cortes_de_palabras | aislado_espeak), `margen_ms` 20, `duracion_min_ms`, `incluir_silencio`, `seed`; borra sólo `<lang>/<kind>`, no todo `data/audios/`.
- `train_speller` suma `blanco` (alineado | fijo), `contexto` (none | window | bilstm), `ventana_k`, `muestreo`, `criterio` 0.8, `epocas_consecutivas` 3; `epochs` pasa a ser máximo (200).
- `train_reader` suma `speller_fuente` (S0 | S1 | oraculo | barajado | azar), `criterio`, `epocas_consecutivas`, `n_distractores_pseudo` 20.
- `transparency` (eval): `seeds` 5, `cadena_por_semilla`, `metricas`.
- Banco: `n_muestras_banco` 20.

Las variantes (S0, S1, nulos, oráculo) son parámetros de corrida, no pasos nuevos, y quedan en `provenance.params`.

## 9. Nodos para `pipeline.yaml` (pegar al arrancar F1)

Nodos nuevos:

```yaml
    - {id: in_freq, type: imagen, label: "Listas de frecuencia y léxicos de referencia por idioma (SUBTLEX-ESP/EsPal, Lexique 3.83, SUBTLEX-US, CMUdict) — a descargar"}
    - id: t_ipa
      type: herramienta
      label: "PLANIFICADO — Transcripción IPA del pool de candidatos con espeak-ng y normalización fonémica"
      agent: model-trainer
      skills: [ipa-alignment]
      needs: []
      track: cuantificacion
      params:
        - {key: transcriptor, default: espeak-ng 1.52}
        - {key: voz_es, default: es-419, help: "Seseo y yeísmo [ʝ]; 'es' da [θ] y cambia la opacidad medida"}
        - {key: voz_fr, default: fr-fr}
        - {key: voz_en, default: en-us}
        - {key: nivel, default: fonemico}
        - {key: quitar_acento, default: true}
      control: {status: sin control, detail: "Planificado. Error por fonema ≤ 5 % contra CMUdict y Lexique; 0 símbolos fuera del inventario; escucha de 20 palabras por idioma."}
    - {id: d_ipa, type: dato, label: "PLANIFICADO — data/lexicon/<lang>/pool.tsv e inventario phonemes_ipa.json", track: cuantificacion}
    - id: t_align
      type: herramienta
      label: "PLANIFICADO — Alineación letra→fonema por EM (letra→ε | 1 | 2 fonemas)"
      agent: model-trainer
      skills: [ipa-alignment]
      needs: []
      track: cuantificacion
      params:
        - {key: nivel_unidad, default: letra}
        - {key: max_fonemas_por_letra, default: 2, min: 1, max: 3}
        - {key: permitir_epsilon, default: true}
        - {key: em_iter, default: 50, min: 5, max: 500}
        - {key: em_reinicios, default: 5, min: 1, max: 20}
        - {key: seed, default: 0}
      control: {status: sin control, detail: "Planificado. Acuerdo ≥ 95 % con 30 palabras por idioma alineadas a mano; sd de H entre reinicios < 0,02 bits; ≤ 2 % sin alineación."}
    - {id: d_align, type: dato, label: "PLANIFICADO — Alineaciones por palabra (data/lexicon/<lang>/align.tsv)", track: cuantificacion}
    - id: p_vocab
      type: preproceso
      label: "PLANIFICADO — Vocabulario equiparado por idioma, partición por palabras y pseudopalabras"
      agent: model-trainer
      skills: [ipa-alignment]
      needs: []
      track: cuantificacion
      params:
        - {key: n_palabras, default: 300, min: 60, max: 2000}
        - {key: fraccion_val, default: 0.167}
        - {key: fraccion_test, default: 0.167}
        - {key: n_pseudopalabras, default: 50, min: 0, max: 500}
        - {key: generador_pseudo, default: "recombinación onset-rima (o Wuggy)"}
        - {key: smd_max, default: 0.1}
        - {key: seed, default: 0}
      control: {status: sin control, detail: "Planificado. Mismo N; SMD < 0,1 en n_letras, n_fonemas y Zipf; ninguna forma compartida entre train y test."}
    - {id: d_vocab, type: dato, label: "PLANIFICADO — data/lexicon/<lang>/vocab.tsv y pseudowords.tsv", track: cuantificacion}
    - id: t_reader_oracle
      type: herramienta
      label: "PLANIFICADO — P2W oráculo: centroides de los fonemas alineados → imagen auditiva de la palabra (sin ortografía)"
      agent: model-trainer
      skills: [cognitive-model-eval]
      needs: []
      track: cuantificacion
      params:
        - {key: epochs_max, default: 200, min: 1, max: 1000}
        - {key: criterio, default: 0.8}
        - {key: epocas_consecutivas, default: 3}
      control: {status: sin control, detail: "Planificado. Si el oráculo ya ordena los idiomas como P2W(S0), el efecto no es ortográfico."}
    - {id: d_reader_oracle, type: dato, label: "PLANIFICADO — Métricas de P2W oráculo por idioma y semilla", track: cuantificacion}
    - id: t_nulls
      type: herramienta
      label: "PLANIFICADO — Nulos: speller barajado, speller transparentizado, lector al azar, lector con orden barajado"
      agent: model-trainer
      skills: [cognitive-model-eval]
      needs: []
      track: cuantificacion
      params:
        - {key: variantes, default: [speller_barajado, speller_transparente, lector_azar, lector_orden_barajado]}
      control: {status: sin control, detail: "Planificado. Speller barajado ≈ max p(fonema); lector al azar ≈ 1/N; orden barajado por debajo del lector normal."}
    - {id: d_nulls, type: dato, label: "PLANIFICADO — Métricas de los nulos", track: cuantificacion}
    - id: t_artificial
      type: herramienta
      label: "PLANIFICADO — Ortografías artificiales sobre la fonología del español con H(P|G) controlada"
      agent: model-trainer
      skills: [cognitive-model-eval, ipa-alignment]
      needs: []
      track: cuantificacion
      params:
        - {key: niveles_H, default: [0.0, 0.5, 1.0, 1.5], help: bits}
      control: {status: sin control, detail: "Planificado. H medida de cada ortografía dentro de ±0,05 bits de la pedida."}
    - {id: d_artificial, type: dato, label: "PLANIFICADO — Dificultad por nivel de H artificial y semilla", track: cuantificacion}
```

Nodos que cambian (mismo id): `p_tts_words` y `p_tts_phon` (siguen describiendo gTTS, que es lo implementado; su control ya dice que se reemplazan por Piper), `t_opacity` (H(P|G) y H(G|P), techo de Bayes, contexto, Miller–Madow, bootstrap), `t_speller` (blanco alineado, `contexto`, criterio), `t_reader` (`speller_fuente`, palabras retenidas y pseudopalabras), `t_transp` (efecto ortográfico = P2W(S0) − oráculo, análisis por ítem). `p_split`, `t_bank_ph`, `t_bank_w` y `t_concat` cambian sólo su texto: partición por palabras, bancos por idioma con M = 20 al azar, segmentación por letras desde `d_align`.

Aristas nuevas:

```yaml
    - {from: in_freq, to: t_ipa}
    - {from: t_ipa, to: d_ipa}
    - {from: d_ipa, to: t_align}
    - {from: t_align, to: d_align}
    - {from: d_align, to: p_vocab}
    - {from: in_freq, to: p_vocab}
    - {from: p_vocab, to: d_vocab}
    - {from: d_vocab, to: t_opacity}
    - {from: d_align, to: t_opacity}
    - {from: d_vocab, to: p_tts_words}
    - {from: d_align, to: p_tts_phon}
    - {from: d_audio_w, to: p_tts_phon}
    - {from: d_vocab, to: p_split}
    - {from: d_align, to: t_speller}
    - {from: d_align, to: t_concat}
    - {from: d_bank_ph, to: t_reader_oracle}
    - {from: d_align, to: t_reader_oracle}
    - {from: d_bank_w, to: t_reader_oracle}
    - {from: d_ears_w, to: t_reader_oracle}
    - {from: t_reader_oracle, to: d_reader_oracle}
    - {from: d_reader_oracle, to: t_transp}
    - {from: d_speller, to: t_nulls}
    - {from: d_seq, to: t_nulls}
    - {from: t_nulls, to: d_nulls}
    - {from: d_nulls, to: t_transp}
    - {from: d_bank_ph, to: t_artificial}
    - {from: d_bank_w, to: t_artificial}
    - {from: t_artificial, to: d_artificial}
    - {from: d_artificial, to: t_transp}
```

Se quitan `in_dic → t_opacity`, `in_inv → t_opacity` y `c_aud → p_tts_phon`. `in_dic` e `in_inv` quedan como rama de comparación ("vocabulario traducido; unidades = grafemas").

Medidas nuevas: techo de Bayes del speller puntual (de `d_opacity`), efecto ortográfico = P2W(S0) − oráculo (de `d_transp`), rango de pseudopalabras (de `d_lex`). Controles nuevos: cruce de transcripciones contra léxicos, patrón oro de alineación, pre-registro de H antes de entrenar.
