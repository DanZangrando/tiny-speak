# Paso 3 · TinyReader: de la serie de sonidos imaginados a la palabra

## Qué representa
El centro del trabajo. El lector novato decodifica letra por letra y tiene que llegar a una palabra que ya conoce de oído: unir los sonidos (síntesis fonémica) y, cuando la ortografía es opaca, **reparar** una pronunciación aproximada (*set for variability*). Se mide sobre palabras que conoce de oído y nunca leyó, el análogo del autoaprendizaje de Share.

## Datos
- Palabras: las 800 de train para aprender, las 200 de val para elegir la época, las **200 de test** para la medida central. Los jueces conocen las 1200 de oído.
- Entrada por palabra: por cada letra, en orden, una o dos imágenes auditivas de fonemas, según la condición:

| Condición (`input`) | Qué recibe por letra | Para qué |
|---|---|---|
| `lectura` | lo que imagina TinyEyes (congelado) para una imagen de esa letra, al azar entre las fuentes de la partición | la condición principal |
| `regla` | el centroide del sonido por regla | separa el error de TinyEyes del efecto ortográfico |
| `oraculo` | el centroide de los fonemas **reales** de esa letra en esa palabra (una muda → `sil`) | control: mismo largo que la lectura, sin ortografía |

- Blanco (`target`): `juez` = el centroide de la palabra en el juez de palabras; `azar` = un vector al azar por palabra con la misma media y desvío (control nulo).

## Variabilidad
En la lectura, cada época toma otra imagen (otra fuente, tamaño, rotación) de cada letra. Val y test usan 5 series fijas por palabra con sus propias fuentes.

## Balance
Cada palabra de train se ve una vez por época.

## Modelo y entrenamiento
`models/tiny_reader.TinyReaderSynthesis`: proyección → BiLSTM de 2 capas (256) con secuencias empaquetadas (el relleno no entra) → imagen auditiva de la palabra.
`training/step3_reader.py`, `scripts/run_step.py reader <config>` (`configs/reader/*.json`):
- pérdida = MSE al blanco + entropía cruzada **sólo sobre las 800 palabras de train** (las de val y test nunca aparecen como respuesta incorrecta); con `ce = juez`, el clasificador congelado del juez restringido a train; con `ce = prototipo`, −distancia² a los blancos de train (la única posible con blancos al azar);
- AdamW, lr 1e-3, 150 épocas, el checkpoint con mejor medida en val.

## Evaluación
Con las 200 palabras de test como candidatas (azar = 0,5 %):
- `judge_acc`: el juez de palabras, restringido a esas 200, elige la correcta (**medida central**);
- `nearest_acc`: el blanco más cercano es el correcto (sirve también con blancos al azar).

`test_report.json` guarda además el resultado por palabra con sus covariables (n.º de letras y de fonemas, distancia de reparación, colisión por regla) para el análisis del paso 05. La curva de validación por época queda en `history.jsonl`.

## Controles
- **Blancos al azar** (`lectura_azar`, `oraculo_azar`): si generalizara igual, el espacio del juez no aportaría y la medida no diría nada.
- Oráculo alineado a letras (mismo largo que la lectura).
- Pérdidas comparables: `lectura_proto` y `oraculo_proto` usan la misma pérdida que los controles al azar.
- **Sin entrenar** (`oraculo_sin_entrenar`, `lectura_sin_entrenar`): TinyReader con sus pesos iniciales. Prerregistrado: ≈ 1/200.
- **Orden barajado** (`oraculo_barajado`, `lectura_barajado`): las letras en orden al azar en cada acceso (cada una con sus fonemas), en entrenamiento y evaluación. Prerregistrado: por debajo del orden normal. Si llegara igual, la medida no exigiría síntesis sino reconocer un conjunto de sonidos.
- **Sonda de orden** (`scripts/eval_order_probe.py`): los modelos ya entrenados en orden normal, evaluados con la misma serie barajada. Calcula también el techo por anagramas (palabras de test con el mismo multiconjunto de sonidos que otra).

## Estado: corridas definitivas (2026-12-04)
Jueces `words_eq3` y `phonemes_eq3` (pasan la compuerta por centroides), TinyEyes `rule`, 150 épocas, 5 semillas por idioma y condición, todo desde commits limpios. `judge_acc` en las 200 palabras de test (azar 0,5 %), media ± desvío entre semillas:

| Condición | es | fr | en |
|---|---|---|---|
| oráculo (fonemas reales) | 95,2 ± 0,8 % | 95,9 ± 0,7 % | 95,3 ± 1,4 % |
| regla (centroides por regla) | 94,7 ± 0,7 % | 85,4 ± 1,6 % | 80,2 ± 2,4 % |
| lectura (TinyEyes) | 95,0 ± 1,3 % | 87,3 ± 0,6 % | 81,5 ± 1,1 % |
| lectura, blancos al azar (`nearest_acc`) | 0,8 % | 0,3 % | 0,2 % |
| oráculo, blancos al azar (`nearest_acc`) | 1,1 % | 0,6 % | 0,5 % |
| oráculo sin entrenar | 0,5 % | 0,4 % | 0,5 % |
| lectura sin entrenar | 0,5 % | 0,5 % | 0,4 % |
| oráculo, entrenado y evaluado con orden barajado | 42,2 ± 2,4 % | 42,5 ± 2,6 % | 48,8 ± 1,5 % |
| lectura, entrenada y evaluada con orden barajado | 39,4 ± 2,2 % | 24,1 ± 1,0 % | 25,7 ± 1,6 % |
| oráculo entrenado en orden, evaluado barajado (sonda) | 14,7 ± 0,5 % | 15,3 ± 1,0 % | 14,7 ± 0,3 % |
| lectura entrenada en orden, evaluada barajada (sonda) | 13,8 ± 1,1 % | 7,7 ± 0,4 % | 8,8 ± 1,0 % |

- **Compuerta funcional:** el oráculo pasa (≥ 85 % en cada idioma, 0,7 puntos entre idiomas; `experiments/reader/oraculo/oracle_gate.json`).
- **Control nulo:** con blancos al azar no hay generalización en ningún idioma.
- **Sin entrenar:** azar (0,5 %), como se prerregistró. La lectura de palabras nuevas sale del aprendizaje, no de la arquitectura ni del juez.
- **Orden (síntesis):** ninguna palabra de test comparte sus sonidos con otra (techo por anagramas 100 %), así que en principio el conjunto de sonidos alcanzaría. Aun así, entrenado sin orden el oráculo llega a 42–49 %, la mitad que en orden; y los modelos entrenados en orden caen a ~15 % si se les baraja la serie. TinyReader une los sonidos en orden: la medida exige síntesis, como se prerregistró (corridas del 2026-12-07, `runs/nulls_20261207.log`, `experiments/reader/order_probe/summary.json`).
- **TinyEyes** (`experiments/eyes/rule`): 99,9 / 99,8 / 99,5 % de las letras bien en fuentes nunca vistas.
- El efecto ortográfico y el análisis por palabra están en [05_comparacion.md](05_comparacion.md).

Fuente: `experiments/reader/<condición>/<lang>/s<seed>/` y `runs/final_20261204.log`. El piloto anterior está en `experiments/pilot_steps/`.
