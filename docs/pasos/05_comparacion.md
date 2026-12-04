# Comparación entre idiomas: el efecto de la ortografía

## Qué representa
La respuesta a la pregunta: ¿aprender a pasar de la serie de sonidos imaginados a la palabra cuesta más cuanto más opaca es la ortografía?

## Definición
**Efecto ortográfico** = diferencia entre idiomas en la condición de lectura − la misma diferencia en la condición oráculo. Lo que difiere en el oráculo es fonológico (largo, sílabas, vecinos), no ortográfico.

## Medidas
- Exactitud en las 200 palabras de test (`judge_acc`), por idioma, condición y semilla.
- Curva de aprendizaje: épocas hasta un criterio fijo en validación (relativo a la asíntota del oráculo, con máximo y censura declarados) y área bajo la curva.
- Por palabra: acierto frente a la distancia de reparación, el n.º de letras y el acierto del juez en esa palabra.

## Análisis a prerregistrar (antes de las corridas definitivas)
- Medida principal única: `judge_acc` en test.
- Modelo mixto: acierto ~ idioma × condición + n_letras + distancia de reparación + acierto del juez en la palabra + (1 | semilla) + (1 | palabra), con la palabra anidada en el idioma.
- IC por bootstrap jerárquico (semillas y palabras).
- ≥ 5 semillas por idioma y condición; si la dispersión entre semillas es grande frente a la diferencia es–fr, 10.
- Las predicciones secundarias (gradualidad, tamaño de grano, frecuencia × consistencia) se marcan como exploratorias.
- Con tres ortografías un orden monótono tiene probabilidad 1/6 bajo el nulo: la evidencia fuerte está en el análisis por palabra.

## Interpretación permitida
Si se cumple, la estadística del mapeo ortográfico alcanza para producir en este aprendiz diferencias en la síntesis y reparación que van en la misma dirección que en niños. No se puede afirmar un mecanismo de la conciencia fonológica humana, ni que la diferencia entre idiomas reales sea sólo ortográfica si el oráculo también difiere.

## Estado
Planificado. Faltan jueces que pasen la compuerta y las corridas con varias semillas en los tres idiomas.
