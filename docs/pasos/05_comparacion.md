# Comparación entre idiomas: el efecto de la ortografía

## Qué representa
La respuesta a la pregunta: ¿aprender a pasar de la serie de sonidos imaginados a la palabra cuesta más cuanto más opaca es la ortografía?

## Definición
**Efecto ortográfico** = diferencia entre idiomas en la condición de lectura − la misma diferencia en la condición oráculo. Lo que difiere en el oráculo es fonológico (largo, sílabas, vecinos), no ortográfico.

## Medidas
- Exactitud en las 200 palabras de test (`judge_acc`), por idioma, condición y semilla.
- Curva de aprendizaje: épocas hasta un criterio fijo en validación (relativo a la asíntota del oráculo, con máximo y censura declarados) y área bajo la curva.
- Por palabra: acierto frente a la distancia de reparación, el n.º de letras y el acierto del juez en esa palabra.

## Análisis previsto (escrito antes de las corridas definitivas; no se registró formalmente con fecha y commit propios)
- Medida principal única: `judge_acc` en test.
- Modelo mixto: acierto ~ idioma × condición + n_letras + distancia de reparación + acierto del juez en la palabra + (1 | semilla) + (1 | palabra), con la palabra anidada en el idioma.
- IC por bootstrap jerárquico (semillas y palabras).
- ≥ 5 semillas por idioma y condición; si la dispersión entre semillas es grande frente a la diferencia es–fr, 10.
- Las predicciones secundarias (gradualidad, tamaño de grano, frecuencia × consistencia) se marcan como exploratorias.
- Con tres ortografías un orden monótono tiene probabilidad 1/6 bajo el nulo: la evidencia fuerte está en el análisis por palabra.

## Resultados (2026-12-04, 5 semillas; `scripts/analyze_transparency.py` → `experiments/transparency/`)

**Efecto ortográfico** (lectura − oráculo en las 200 palabras de test; IC 95 % por bootstrap jerárquico sobre semillas y palabras):

| | es | fr | en |
|---|---|---|---|
| Lectura − oráculo | −0,2 [−1,6; +1,3] | −8,6 [−10,7; −6,6] | −13,8 [−16,4; −11,3] |

| Contraste | Diferencia [IC 95 %] |
|---|---|
| fr − es | −8,4 [−10,9; −5,9] puntos |
| en − es | −13,6 [−16,6; −10,7] puntos |
| en − fr | −5,2 [−8,6; −1,8] puntos |

- **Se cumple la predicción principal:** con los fonemas reales los tres idiomas leen igual (95–96 %); leyendo por regla, el español no pierde nada y el francés y el inglés pierden 9 y 14 puntos. El orden es < fr < en y los tres contrastes tienen IC lejos de 0.
- **Curvas de aprendizaje** (`curvas.png`): las tres condiciones aprenden rápido (meseta hacia la época 20). La diferencia está en la **asíntota**, no en la velocidad: en fr y en la lectura nunca llega al criterio (90 % del máximo del oráculo en val; 5 de 5 semillas censuradas en 150 épocas), en es llega en 9 épocas como el oráculo.
- **TinyEyes casi no agrega error:** la lectura queda igual o por encima de la regla con centroides exactos (fr 87,3 vs 85,4; en 81,5 vs 80,2): la pérdida viene de la ortografía, no de la decodificación visual.

**Por palabra (exploratorio, `por_palabra.png`):** dentro de cada idioma, la distancia de reparación de la palabra predice poco su error (Spearman es −0,11, fr −0,14, en −0,02). La curva no es monótona: las palabras largas y con mucha distancia se leen bien (son más distintivas). En una regresión logística con el n.º de letras y el idioma, la distancia sí resta (−0,16 por edición, EE 0,05) y cada letra suma (+0,21). Lo más llamativo: en inglés, **las palabras que se leen exactas por regla también salen peor** (78 %, frente a 96 % en español). El efecto parece del sistema completo, no de cada palabra: en una ortografía opaca el sonido por regla es una pista menos confiable para todas las palabras, y el lector aprende una correspondencia más ruidosa en general.

**Modelo mixto** (`summary.json → mixed_model`; cada serie de prueba es un acierto o un error, 36 000 observaciones; condición ∈ {oráculo, lectura}; covariables estandarizadas):
acierto ~ idioma × condición + n_letras + distancia de reparación + acierto del juez en la palabra + (1 | semilla) + (1 | palabra).

| Término (logit) | GLM binomial, errores robustos por palabra [IC 95 %] |
|---|---|
| lectura (en español) | −0,05 [−0,33; 0,23] |
| francés × lectura | **−1,32 [−1,91; −0,73]** |
| inglés × lectura | **−1,67 [−2,24; −1,11]** |
| distancia de reparación | 0,03 [−0,32; 0,38] |
| n.º de letras | −0,03 [−0,32; 0,27] |
| acierto del juez en la palabra | **+0,98 [0,74; 1,22]** |

- Con las covariables por palabra controladas, el efecto ortográfico se mantiene: leer cuesta en francés e inglés y no en español.
- La distancia de reparación de cada palabra no agrega una vez que están el idioma y la condición: el efecto es del idioma (de la ortografía como sistema), no de cuánto hay que reparar cada palabra.
- El acierto del juez sobre el audio de la palabra predice mucho el acierto de lectura. Es esperable (el mismo juez mide), y es la razón para evaluar con un segundo juez independiente.
- El ajuste bayesiano variacional con efectos aleatorios de semilla y palabra (`BinomialBayesMixedGLM`) da los mismos signos para las interacciones (fr −3,27, en −3,54), pero está mal escalado: casi todas las palabras se aciertan siempre (desvío de la palabra 6,9 en logit, intercepto 13,8), así que sus magnitudes y desvíos no son interpretables. Se informa el GLM robusto como estimación principal.

**Juez independiente** (`scripts/eval_independent_judge.py` → `experiments/reader/independent_judge/`). Un segundo juez de palabras (`words_eq3`, semilla 1, nunca usado en ninguna pérdida; κ 0,67 / 0,76 / 0,73, contra 0,69 / 0,77 / 0,77 del juez 1) evalúa las mismas corridas. Las salidas de TinyReader se traducen al espacio del juez 2 con un mapa lineal (ridge) ajustado con pares de imágenes auditivas del mismo audio, **sólo de palabras de train**. La traducción es fiel: con audio de test de las palabras de test, el juez 2 acierta casi igual sobre la imagen traducida del juez 1 que sobre la suya (es 79,4 vs 79,4 %; fr 90,6 vs 93,2 %; en 85,0 vs 85,6 %; R² de train 0,78–0,81).

| Juez 2 (independiente), 200 palabras de test | es | fr | en |
|---|---|---|---|
| Oráculo | 94,4 ± 0,8 % | 92,3 ± 1,4 % | 93,8 ± 0,8 % |
| Regla | 94,2 ± 1,0 % | 79,5 ± 2,5 % | 72,8 ± 1,1 % |
| Lectura | 93,5 ± 0,6 % | 84,4 ± 0,8 % | 74,3 ± 1,4 % |
| **Lectura − oráculo (juez 2)** | **−0,9** | **−7,9** | **−19,5** |
| Lectura − oráculo (juez 1) | −0,2 | −8,6 | −13,8 |

El efecto ortográfico y su orden se mantienen con un juez que nunca participó del entrenamiento; en inglés es incluso mayor. El recálculo con el juez 1 reproduce exactamente las cifras de los informes (chequeo del procedimiento).

**Tamaño de grano: condición contexto** (TinyEyes ve la letra con sus vecinas ±1 y su blanco es la regla con contexto, sacada de las palabras de train; 5 semillas).

| `judge_acc` test | es | fr | en |
|---|---|---|---|
| Lectura (letra sola) | 95,0 % | 87,3 % | 81,5 % |
| Contexto (TinyEyes ±1) | 95,7 % | 88,4 % | 82,7 % |
| Regla con contexto (centroides exactos) | 95,0 % | 84,0 % | 77,4 % |
| **Contexto − lectura** [IC 95 %] | +0,7 [−0,7; 2,2] | +1,2 [−0,8; 3,0] | +1,2 [−1,2; 3,6] |
| Juez independiente: contexto / lectura | 93,8 / 93,5 % | 83,2 / 84,4 % | 74,5 / 74,3 % |

- **La predicción de tamaño de grano no se cumple en esta forma:** ver una letra de contexto a cada lado no achica la pérdida de francés e inglés (ganancia ≈ 1 punto, IC con 0, y con el juez independiente ninguna).
- Y eso que, sobre el papel, las reglas con contexto reparan mucho más: palabras de test exactas por regla es 92,5, fr 41, en 28,5 % (letra sola: 62,5 / 9,5 / 6 %).
- La explicación más probable es **sobreajuste de las reglas de contexto a las palabras de train**: en train leen exactas el 74 % (fr) y 54 % (en) de las palabras, en test el 41 % y 28,5 %, y el 14–16 % de las letras de test caen en contextos nunca vistos. TinyReader aprende con entradas casi limpias y en las palabras nuevas recibe entradas más sucias; con la regla de letra sola, en cambio, train y test son igual de sucios y aprende a reparar. Con 800 palabras de experiencia, las unidades mayores no generalizan.
- TinyEyes con contexto imagina bien el 92,5 / 81,7 / 69,9 % de las letras en fuentes nunca vistas: su blanco depende de si el contexto apareció en train, algo que no puede ver.

**Pendiente:** reglas de contexto ajustadas con más palabras (todo el conjunto inicial fuera de val y test) para separar el sobreajuste del tamaño de grano; más semillas de los jueces.

## Interpretación permitida
Si se cumple, la estadística del mapeo ortográfico alcanza para producir en este aprendiz diferencias en la síntesis y reparación que van en la misma dirección que en niños. No se puede afirmar un mecanismo de la conciencia fonológica humana, ni que la diferencia entre idiomas reales sea sólo ortográfica si el oráculo también difiere.

## Estado
Corridas definitivas hechas el 2026-12-04 (5 semillas). Pendiente: modelo mixto, segundo juez independiente, condición contexto y nulos adicionales.
