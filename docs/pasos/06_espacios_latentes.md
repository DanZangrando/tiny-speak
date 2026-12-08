# Complementario · Espacios latentes

## Qué representa
Cómo organizan los jueces congelados los fonemas y las palabras, y a qué palabras van los errores de TinyReader. Es exploratorio: no entra en la medida principal ([05_comparacion.md](05_comparacion.md)). Paper §7.6.

## Datos
- Centroides del juez de fonemas `phonemes_eq3` s0 (sin `sil`) y del juez de palabras `words_eq3` s0 (s1 para la robustez).
- Rasgos fonéticos de cada fonema: `utils/phon_features.py` (tabla escrita a mano con el cuadro de la AFI; simplificaciones declaradas en el archivo).
- Predicciones de los TinyReader definitivos (oráculo y lectura, 5 semillas) sobre las 200 palabras de test.

## Distancia
Euclídea: es la geometría con la que se entrenan TinyEyes y TinyReader (MSE al centroide) y con la que mide el clasificador lineal del juez. La distancia coseno se informa como sensibilidad y da resultados parecidos.

## Medidas
`scripts/analyze_latent.py` → `experiments/latent/`:
- **RSA** (Spearman entre matrices de distancia, p por permutación, test de Mantel): fonemas contra distancia en rasgos; palabras contra distancia de edición fonémica normalizada; entre idiomas, sobre los fonemas compartidos.
- **Silueta por rasgo** (clase, modo, lugar, sonoridad, altura, anterioridad, redondeo, nasalidad), frente a etiquetas permutadas.
- **Vecinos**: de los 5 vecinos más cercanos de cada palabra, cuántos comparten primer fonema, último fonema o largo, frente al azar.
- **Errores de TinyReader**: distancia de edición entre la palabra elegida y la correcta (frente a una palabra al azar) y, en la lectura, si la elegida se parece más a la lectura por regla que la correcta.
- Proyecciones 2D para mirar: PCA (fonemas y palabras) y t-SNE (palabras).

## Estado (2026-12-08)
| | es | fr | en |
|---|---|---|---|
| Fonemas: distancia ~ rasgos (ρ) | 0,72 | 0,67 | 0,63 |
| Fonemas: silueta vocal/consonante · sonoridad · modo · lugar | 0,24 · 0,26 · 0,07 · −0,01 | 0,26 · 0,17 · 0,13 · −0,08 | 0,15 · 0,11 · 0,10 · −0,06 |
| Palabras: distancia ~ edición (ρ; juez s1) | 0,33 (0,32) | 0,22 (0,23) | 0,23 (0,22) |
| Palabras: vecinos con el mismo primer / último fonema (azar) | 27 / 53 % (7 / 17) | 27 / 37 % (6 / 8) | 28 / 41 % (5 / 9) |
| Errores de la lectura: edición a la correcta (al azar) | 0,49 (0,84) | 0,72 (0,91) | 0,72 (0,91) |

- El juez de fonemas ordena por rasgos: separa vocales de consonantes, sonoridad y modo; el lugar casi no. Vecinos: /m/–/n/, /p/–/t/, /e/–/i/, /o/–/u/, /ɾ/–/r/.
- Entre idiomas, la geometría de los fonemas compartidos se parece (ρ 0,85 es–fr, 0,73 es–en, 0,70 fr–en): los jueces, entrenados por separado, aprenden una geometría fonética común.
- El espacio de palabras se organiza por sonido, sobre todo por los bordes (primer y último fonema); parte del final puede ser morfología.
- Los errores de TinyReader van a palabras que suenan más parecido que una al azar, pero casi nunca a una que se parezca más a la lectura por regla (0 / 0 / 3,6 %): no son regularizaciones.

Todas las correlaciones y siluetas citadas tienen p por permutación ≤ 0,002. En la app: Resultados → Espacios latentes.
