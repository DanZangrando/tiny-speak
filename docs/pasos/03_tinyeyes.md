# Paso 2 · TinyEyes: imaginar el sonido de una letra

## Qué representa
La decodificación de un lector novato: ver una letra suelta e imaginar el sonido que tiene **por regla**, sin mirar el resto de la palabra. Es lo que enseña la instrucción fonética («la a suena /a/»). Con este blanco TinyEyes no tiene ambigüedad; la opacidad aparece después, como diferencia entre la serie que produce y la palabra real.

## Datos y generación
`scripts/render_letters.py` → `data/visual/letters/` (+ `experiments/letters/manifest.json`):
- 44 letras en minúscula (la unión de los tres idiomas; cada idioma usa sólo las suyas: es 33, fr 38, en 26), una por imagen, sin dígrafos;
- 12 diseños de fuente del sistema; los clones métricos (Liberation/Nimbus/FreeSans) son un solo grupo;
- partición por diseño, con semilla: **test** noto_sans + noto_serif, **val** dejavu_serif + roboto, **train** los otros 8;
- 24 imágenes por letra y grupo de train, 12 en val y test (8448 / 1056 / 1056).

Blanco: la regla de la letra (`data/lexicon/<lang>/letter_rules.json`, [00_lexico.md](00_lexico.md)), representada por los centroides del juez de fonemas. Una letra muda tiene como blanco `sil`; una regla de dos fonemas, dos imágenes seguidas.

## Variabilidad
Por imagen: archivo de la familia (regular, itálica, negrita), tamaño 28–40 px, rotación ±8°, desplazamiento ±4 px, ruido gaussiano leve. Revisado a ojo en una grilla.

## Balance
Uniforme por letra: la misma cantidad de imágenes de cada letra en cada grupo, y cada época las recorre todas (decisión del 2026-12-04). Varias letras pueden compartir blanco (p. ej. las mudas comparten `sil`).

## Modelo y entrenamiento
`models/tiny_eyes.TinyEyesImaginer`: 4 bloques convolucionales (1 → 32 → 64 → 128 → 256 canales) → promedio → cabeza que produce 2 imágenes auditivas en el espacio del juez + cabeza de cantidad (1 o 2).
`training/step2_eyes.py`, `scripts/run_step.py eyes rule` (`configs/eyes/rule.json`): pérdida = MSE al centroide + entropía cruzada del clasificador **congelado** del juez sobre cada imagen + entropía cruzada de la cantidad; AdamW, lr 1e-3, 30 épocas, el checkpoint con mejor exactitud en val.

Al terminar exporta `imagined.pt`: lo que imagina para cada imagen de letra, por partición. Es la entrada de TinyReader en la condición de lectura.

## Evaluación
Una letra está bien si el juez etiqueta cada imagen producida como el fonema de su regla y la cantidad es correcta. Se informa en val y una vez en test (fuentes nunca vistas), por letra y balanceada.

## Controles
- Fuente nunca vista en test.
- Se espera ~100 % en los tres idiomas: si un idioma quedara por debajo, el orden entre idiomas se contaminaría desde este paso.

## Estado (piloto con los jueces piloto, 15 épocas, 1 semilla)
| | es | fr | en |
|---|---|---|---|
| Letras bien en fuentes nunca vistas | 99,9 % | 100 % | 99,8 % |

## Condición contexto (`training/step2_eyes_context.py`, `configs/eyes_context/context.json`)
Entrada: la letra y sus vecinas (anterior y siguiente; en blanco en los bordes) como tres canales. Ejemplos: cada letra de cada palabra de la partición, con las fuentes de esa partición. Blanco: la regla con contexto (`context_rules` de `letter_rules.json`), o la de la letra si el contexto no apareció en train. Exporta lo imaginado por palabra (10 series en train, 5 en val y test).

| | es | fr | en |
|---|---|---|---|
| Letras bien en fuentes nunca vistas (contexto) | 92,5 % | 81,7 % | 69,9 % |

Más bajo que sin contexto porque el blanco depende de si el contexto apareció en train, algo que la red no puede ver (`experiments/eyes_context/context/`).
