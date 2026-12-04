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
- Pendiente: ≥ 5 semillas; TinyReader con pesos al azar y con letras barajadas; condición contexto (±1 letra).

## Estado (piloto en español, jueces piloto, 40 épocas, 1 semilla)
| Condición | judge_acc test | nearest_acc test |
|---|---|---|
| oráculo | 93,5 % | 95,5 % |
| regla | 93,0 % | 96,5 % |
| lectura | 92,7 % | 96,5 % |
| oráculo, blancos al azar | — | 0,0 % |
| lectura, blancos al azar | — | 0,7 % |
| oráculo, pérdida prototipo | 76,5 % | 85,5 % |
| lectura, pérdida prototipo | 76,8 % | 79,7 % |

El control nulo se supera con amplitud: la generalización a palabras no leídas viene de la estructura fonológica del espacio del juez. En español la lectura casi no pierde frente al oráculo, como se espera en una ortografía transparente. El mejor modelo cae al final del entrenamiento: hacen falta más épocas (150 en las configuraciones). Francés e inglés: en curso.
