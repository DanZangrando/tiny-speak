# La opacidad ortográfica en la síntesis fonémica: un modelo computacional del paso de los fonemas a la palabra en español, francés e inglés

*Borrador preliminar de la pasantía de grado (2026-12-04). Sin resultados del modelo de lectura: las secciones 6 y 7 describen lo que se va a medir y cómo se va a interpretar, no lo que se encontró. Las cifras que aparecen son de los instrumentos (vocabulario, opacidad y jueces) y salen de `PREREGISTRO.md` y `experiments/judges_pilot/README.md`. Las referencias marcadas con † se citan de memoria y falta cotejarlas con la publicación; las demás están revisadas en `referencias.md`.*

---

## Resumen

Antes de aprender a leer, el niño ya reconoce las palabras de oído. Leer por mediación fonológica consiste en pasar cada letra a un sonido y unir esa serie de sonidos en una palabra conocida. La forma en que se combinan estas dos operaciones depende de la ortografía. En una ortografía transparente, la serie que sale de leer letra por letra se parece mucho a la palabra hablada. En una opaca puede estar lejos. Este trabajo propone un modelo computacional para medir cuánto cuesta aprender el segundo paso, de la serie de fonemas imaginados a la imagen auditiva de la palabra, según la opacidad de la ortografía.

El modelo tiene cuatro redes. Dos jueces auditivos, uno de fonemas y otro de palabras, se entrenan con habla sintética y real y después se congelan. Hacen de lenguaje oral previo, y sus representaciones son el blanco y la medida de las otras dos redes. *TinyEyes* aprende a producir, a partir de la imagen de una letra, la imagen auditiva de su fonema: aprende a "imaginar el sonido". *TinySpeller* recibe la serie de sonidos imaginados de una palabra escrita y aprende a producir la imagen auditiva de la palabra entera, de modo que el juez de palabras la reconozca. Este último paso es el análogo computacional de la síntesis fonémica, y es donde se ubica la hipótesis.

Se comparan español, francés e inglés con un vocabulario de 1200 palabras por idioma, equiparado en número de fonemas y frecuencia. La opacidad grafema → fonema se midió y se registró antes de entrenar: H(P|G) = 0,30, 1,12 y 1,47 bits. Se predice que TinySpeller aprende más lento y llega a menos exactitud cuanto más opaca es la ortografía. Para separar ese efecto de las diferencias fonológicas entre idiomas, la misma red se entrena también con los fonemas correctos de cada palabra (condición oráculo).

**Palabras clave:** conciencia fonológica, síntesis fonémica, profundidad ortográfica, modelos conexionistas, adquisición de la lectura.

---

## 1. Introducción

Aprender a leer en una lengua alfabética requiere descubrir que las letras representan fonemas y usar esa correspondencia para llegar a palabras que ya se conocen de oído. La conciencia fonológica, es decir, la capacidad de reconocer y manipular los sonidos de la palabra, es uno de los mejores predictores del aprendizaje de la lectura en todas las ortografías estudiadas (Ziegler et al. 2010). Según la hipótesis del autoaprendizaje (Share 1995†), cada vez que el niño decodifica una palabra nueva y la reconoce como una palabra que ya conoce de oído, guarda su forma escrita. La decodificación es así el mecanismo con el que el lector aprende solo.

La velocidad de ese aprendizaje cambia mucho entre ortografías. Al final del primer año de escolaridad, los niños que aprenden ortografías transparentes, como el finlandés, el griego o el español, leen palabras y pseudopalabras casi sin errores. Los que aprenden inglés tardan bastante más en llegar a ese nivel (Seymour, Aro & Erskine 2003; Seymour 2005). La hipótesis de la profundidad ortográfica (Katz & Frost 1992) y la teoría del tamaño de grano (Ziegler & Goswami 2005) atribuyen esa diferencia a la consistencia de la correspondencia entre letras y sonidos. Cuando una misma letra puede sonar de varias maneras, leer letra por letra deja de alcanzar, y el lector tiene que apoyarse en unidades más grandes.

Este trabajo se concentra en un punto concreto de ese proceso. Si el lector pasa cada letra al sonido que le corresponde con más frecuencia, la serie que obtiene en inglés o francés se aleja a menudo de la pronunciación real. Para llegar a la palabra, tiene que *reparar* esa serie: reconocer en una pronunciación aproximada la palabra que conoce. En español esa reparación casi no hace falta. La pregunta es si ese paso, de la serie de fonemas a la palabra, es más difícil de aprender cuanto más opaca es la ortografía.

Hacerse esa pregunta con niños es difícil, porque la ortografía no se puede separar de la lengua, de la escuela ni del método de enseñanza. Un modelo computacional permite fijar al aprendiz, los datos auditivos y el tamaño del vocabulario, y cambiar sólo la lengua. También permite aislar el paso que interesa, dándole a la misma red una vez la serie que sale de leer letra por letra y otra vez la serie correcta. Este enfoque sigue a trabajos que usan redes para medir cuánto le cuesta a un aprendiz cada sistema de escritura (Hutzler et al. 2004; Smith, Monaghan & Huettig 2021; Marjou 2021).

**Pregunta.** ¿La dificultad de aprender a pasar de una serie de fonemas imaginados a partir de letras a la imagen auditiva de la palabra crece con la opacidad grafema → fonema de la ortografía?

**Aporte.** Se usa el mismo aprendiz para tres ortografías reales. Los datos auditivos están igualados entre idiomas y el vocabulario está equiparado en fonemas y frecuencia. La opacidad se midió y se prerregistró antes de entrenar. Los jueces auditivos se validan con hablantes que no escucharon.

---

## 2. Marco teórico

### 2.1 Dos explicaciones de la lectura

El **modelo de doble ruta en cascada** (DRC; Coltheart et al. 2001†) tiene una ruta léxica, que reconoce la palabra entera, y una ruta no léxica que aplica reglas explícitas de correspondencia grafema → fonema de izquierda a derecha. Las reglas son de todo o nada, y los errores esperados en palabras irregulares son regularizaciones.

En el **modelo conexionista o triángulo** (Seidenberg & McClelland 1989†; Plaut et al. 1996; Harm & Seidenberg 2004†), una sola red aprende de ejemplos el mapeo de ortografía a fonología. La regularidad es gradual y depende de la consistencia: cuántas palabras parecidas se leen igual. Las pseudopalabras se leen por analogía con palabras vecinas.

El modelo de este trabajo se aprende entero de ejemplos, así que es conexionista en su implementación. Pero su arquitectura impone la descomposición de la ruta fonológica: letra → fonema → palabra. Por eso permite preguntar si una red que aprende esa ruta se comporta como un sistema de reglas o como uno de consistencia gradual (sección 6, predicciones secundarias).

### 2.2 Síntesis fonémica y reparación de la serie

Dentro de la conciencia fonológica, la **síntesis fonémica** (*blending*) es la operación de unir fonemas aislados en una palabra. En una ortografía opaca no alcanza con unir: la serie que da la decodificación letra por letra hay que ajustarla a una palabra conocida. Esta habilidad se estudió en niños como la capacidad de corregir pronunciaciones aproximadas (*set for variability*; Venezky 1999†; Tunmer & Chapman 2012†; Elbro, de Jong, Houter & Nielsen 2012†). El modelo propuesto ubica ahí la hipótesis: TinySpeller tiene que aprender esa reparación, y la cantidad de reparación necesaria depende de la ortografía.

### 2.3 Cómo medir la opacidad

La opacidad no es una sola cosa. Schmalz, Rueckl & Siegelman (2026) distinguen la *impredictibilidad* de la correspondencia de su *complejidad*, y recomiendan medir las dos. En este trabajo se usa como medida principal la entropía condicional H(fonema | grafema) sobre alineaciones letra → fonemas (van den Bosch et al. 1994; Borgwaldt et al. 2005), con intervalo de confianza. También se informa la entropía en sentido inverso, H(grafema | fonema), la entropía con contexto y el techo de exactitud de un conversor letra por letra (techo de Bayes).

---

## 3. El modelo

### 3.1 Visión general

El modelo tiene cuatro redes que se entrenan en orden. Cada una se congela antes de entrenar la siguiente.

| Red | Entrada | Salida | Se entrena con | Equivalente en el niño |
|---|---|---|---|---|
| **Juez de fonemas** (TinyEars-F) | Audio de un fonema | Clase de fonema y su *imagen auditiva* (vector) | Fonemas cortados de habla sintética y real | Representaciones fonológicas previas a la lectura |
| **Juez de palabras** (TinyEars-P) | Audio de una palabra | Clase de palabra y su imagen auditiva | Palabras habladas | Vocabulario de oído |
| **TinyEyes** | Imagen de una letra | Imagen auditiva del fonema (*sonido imaginado*) | Blanco: la imagen auditiva del fonema según el juez de fonemas | Conversión grafema → fonema sin contexto |
| **TinySpeller** | Serie de sonidos imaginados | Imagen auditiva de la palabra | Blanco: la imagen auditiva de la palabra según el juez de palabras | Síntesis fonémica y reparación de la serie |

La imagen auditiva de una clase es el centroide, en el espacio interno del juez, de los ejemplos de entrenamiento de esa clase. TinyEyes y TinySpeller se entrenan con una pérdida que combina el error cuadrático contra ese centroide y la entropía cruzada del clasificador congelado del juez. Así, una salida es correcta si el juez la reconoce como el fonema o la palabra buscada.

> *Nota sobre los nombres en el código.* En el repositorio, la función de TinyEyes la cumplen hoy dos módulos: `models/tiny_eyes.py`, una CNN visual, y un proyector puntual `models/tiny_speller.py` (S0). La función de TinySpeller la cumple `TinyReaderP2W` en `models/tiny_reader.py`. Falta unificar los nombres.

### 3.2 Jueces auditivos

Los jueces son redes convolucionales sobre espectrogramas (`models/tiny_ears.py`). Se entrena uno de fonemas y uno de palabras por idioma, con hablantes de entrenamiento disjuntos de los de prueba. Como son el instrumento de medida de todo lo demás, se les exige una compuerta de calidad en hablantes que nunca escucharon: κ ≥ 0,8 para el juez de fonemas y 90 % de exactitud para el de palabras. Si un juez es peor en un idioma, ese idioma parecerá más difícil por un defecto del instrumento y no por su ortografía. Por eso los jueces se igualan entre idiomas en cantidad de hablantes y de ejemplos (sección 4.3).

### 3.3 TinyEyes: imaginar el sonido de la letra

TinyEyes recibe la imagen de una letra **sin el contexto de la palabra** y produce un vector en el espacio del juez de fonemas. El blanco de cada letra es el fonema que le corresponde en la palabra según la alineación (sección 4.2). Como TinyEyes no ve la palabra, una letra con varias pronunciaciones recibe blancos distintos para la misma entrada. La red aprende entonces el sonido más probable o una mezcla de los posibles. Su exactitud máxima posible es el techo de Bayes, Σ_g p(g) · max_p p(p | g), que ya está medido: 0,92 en español, 0,68 en francés y 0,63 en inglés (`PREREGISTRO.md`). La diferencia entre idiomas en esta etapa está fijada por construcción. No es el resultado de interés: es lo que produce la serie imperfecta que TinySpeller tiene que reparar.

### 3.4 TinySpeller: de la serie de fonemas a la palabra

TinySpeller es una red recurrente bidireccional que lee la serie de vectores producida por TinyEyes, letra por letra, y devuelve un solo vector en el espacio del juez de palabras. Para acertar tiene que unir los sonidos (síntesis) y, en francés e inglés, corregir los que TinyEyes imaginó mal. Algunos ejemplos son las letras mudas, los dígrafos y las vocales que cambian según el contexto.

### 3.5 Condiciones

| Condición | Qué recibe TinySpeller | Qué mide |
|---|---|---|
| **Lectura** (principal) | La serie de TinyEyes, letra por letra | Síntesis más reparación: la hipótesis |
| **Oráculo** (control) | Las imágenes auditivas de los fonemas correctos de la palabra | Dificultad fonológica y léxica sin ortografía: largo, estructura silábica, vecinos |
| **Contexto** (secundaria) | La serie de una variante de TinyEyes que ve la letra con ±1 vecina | Cuánto de la reparación se resuelve con unidades más grandes (tamaño de grano) |

En la condición oráculo la ortografía desaparece. Las diferencias entre idiomas que queden ahí son fonológicas y sirven de línea de base. **El efecto ortográfico se define como la diferencia entre idiomas en la condición de lectura, menos la diferencia en la condición oráculo**, con su dispersión entre semillas.

---

## 4. Materiales

### 4.1 Vocabulario

Se transcribió a IPA con espeak-ng y se normalizó a nivel fonémico un conjunto de hasta 10 000 palabras frecuentes por idioma (wordfreq). Se eliminaron nombres propios, siglas, homógrafos heterófonos, préstamos y homófonos. Del conjunto resultante se tomaron 1200 palabras por idioma, equiparadas en número de fonemas y en frecuencia Zipf (|SMD| ≤ 0,10), y se partieron en 800 de entrenamiento, 200 de validación y 200 de prueba. No hay formas compartidas entre particiones. El número de letras no se igualó, porque igualarlo eliminaría parte de la opacidad: el francés tiene 7,9 letras por palabra, el inglés 7,2 y el español 6,4. Entra como covariable. La transcripción tiene un error por fonema contra WikiPron del 0,8 % en español, 3,1 % en francés y 3,5 % en inglés. Se generaron además 50 pseudopalabras por idioma, recombinando ataques y rimas de las palabras de entrenamiento.

### 4.2 Alineación y opacidad

Las letras se alinearon con 0, 1 o 2 fonemas por máxima verosimilitud (EM, 5 reinicios). La medida principal es H(P|G) por tipo, con corrección de Miller–Madow e IC 95 % por *bootstrap* sobre palabras. Se calculó y se registró antes de entrenar ningún modelo (`PREREGISTRO.md`).

| Idioma | H(P\|G) por tipo [IC 95 %] | H(G\|P) | H(P\|G, ±1 letra) | Techo de Bayes letra por letra | Letras mudas | Palabras con igual nº de letras y fonemas |
|---|---|---|---|---|---|---|
| Español | 0,30 [0,28; 0,32] | 0,33 | 0,004 | 0,92 | 2,3 % | 85 % |
| Francés | 1,12 [1,10; 1,15] | 0,92 | 0,17 | 0,68 | 23,4 % | 12 % |
| Inglés | 1,47 [1,44; 1,49] | 0,91 | 0,33 | 0,63 | 15,8 % | 30 % |

Los intervalos no se superponen y el orden es español < francés < inglés, tanto por tipo como por token. El orden coincide con el de la literatura (Marjou 2021; Shavit 2026, preprint).

### 4.3 Audio

**Habla sintética.** Cada palabra se sintetizó con Piper desde su transcripción IPA normalizada, con 4 voces por idioma (2 femeninas y 2 masculinas) filtradas por calidad: dos de entrenamiento y dos de prueba, no escuchadas. Se hicieron 5 variaciones de velocidad y entonación por palabra. Los fonemas se cortaron de las palabras con los límites de la síntesis, validados contra un alineador wav2vec2. El error mediano fue de 16 a 21 ms, por debajo del piso del propio alineador (27 ms).

**Habla real.** Con dos voces de entrenamiento, los jueces aprendían las voces y no los sonidos. En el piloto en español, el juez de palabras acertaba 97 % en validación y 21 % en voces nuevas. Por eso se agregó el *Multilingual Spoken Words Corpus* (MSWC; Mazumder et al. 2021†, CC BY 4.0): clips de una palabra dichos por miles de hablantes, con hablantes de entrenamiento, validación y prueba disjuntos. Los fonemas de MSWC se obtuvieron por alineación forzada con wav2vec2-xlsr-53-espeak (Xu, Baevski & Auli 2022†). Se descartaron los clips en los que el reconocimiento libre se alejaba de la transcripción (PER > 0,5).

**Igualación entre idiomas.** MSWC tiene muchos más hablantes de inglés que de español. Para que los jueces no difieran por cantidad de datos, en cada idioma se submuestrearon los hablantes de entrenamiento al mínimo común (6412), y los clips por palabra a un perfil común por rango: 78 214 clips por idioma.

---

## 5. Procedimiento

1. **Jueces.** Juez de fonemas y juez de palabras por idioma, con Piper y MSWC igualado, normalización por hablante y selección por validación. Se evalúan en prueba con hablantes nuevos, de Piper y de MSWC. Si no pasan la compuerta, no se sigue.
2. **Imágenes auditivas.** Centroides por clase en el espacio de cada juez congelado.
3. **TinyEyes.** Entrenamiento con las imágenes de letras renderizadas y los blancos de la alineación. La prueba se hace con letras de las palabras de prueba y con una fuente tipográfica no vista.
4. **TinySpeller**, en las tres condiciones de la sección 3.5. Se entrena con las 800 palabras de entrenamiento y se evalúa con las 200 de prueba, que el juez de palabras sí conoce de oído pero TinySpeller nunca leyó. Este es el análogo del autoaprendizaje: reconocer por decodificación una palabra conocida de oído y nunca vista escrita.
5. **Réplicas.** Al menos 5 semillas por idioma y condición. Se informa la media y la dispersión entre semillas, no un valor p sobre una sola corrida.

---

## 6. Medidas y predicciones

### 6.1 Medidas

- **Exactitud de lectura:** fracción de palabras de prueba cuya salida de TinySpeller el juez de palabras clasifica como la palabra correcta.
- **Curva de aprendizaje:** épocas hasta un criterio fijo y área bajo la curva de validación.
- **Distancia de reparación por palabra:** distancia de edición fonémica entre la pronunciación letra por letra (regla más frecuente) y la real. Es el predictor por palabra de la hipótesis.
- **Techo de recuperabilidad:** fracción de palabras cuya serie letra por letra es idéntica a la de otra palabra del vocabulario. Ninguna red puede distinguirlas, así que acota lo alcanzable.

### 6.2 Predicción principal (H2, a prerregistrar)

> Cuando la decodificación usa correspondencias grafema → fonema sin contexto, aprender a llegar a la forma hablada de la palabra cuesta más cuanto más se aleja la pronunciación letra por letra de la real. Esa distancia crece con la opacidad H(P|G) de la ortografía.

Esto implica que, en la condición de lectura menos la condición oráculo, TinySpeller necesitará más épocas y llegará a menos exactitud en inglés que en francés, y en francés que en español. A nivel de palabra, el error crecerá con la distancia de reparación. La diferencia entre español y francés puede ser chica (Marjou 2021: 85 % frente a 80 % de palabras bien leídas).

### 6.3 Predicciones secundarias

- **Gradualidad.** Si el error por palabra crece de forma continua con la inconsistencia, el patrón es conexionista. Si se concentra en las palabras que violan alguna regla, se parece a una ruta de reglas.
- **Tamaño de grano.** La ganancia de la condición contexto sobre la de lectura debería ser mayor en francés e inglés, como anticipa la caída de H(P|G) con una letra de contexto: de 0,30 a 0,004 bits en español, de 1,12 a 0,17 en francés y de 1,47 a 0,33 en inglés (Ziegler & Goswami 2005).
- **Pseudopalabras.** Como no tienen entrada en el juez de palabras, se evalúan por su forma fonológica: cercanía de la salida a la lectura por regla o a palabras vecinas.

### 6.4 Interpretación permitida

Si se cumple H2, se puede afirmar que la estadística del mapeo ortográfico alcanza para producir, en este aprendiz, diferencias en el aprendizaje de la síntesis fonémica que van en la misma dirección que las observadas en niños. No se puede afirmar que el modelo demuestra un mecanismo de la conciencia fonológica humana. Tampoco que la diferencia entre idiomas es sólo ortográfica, salvo que la condición oráculo no muestre diferencias.

---

## 7. Estado y resultados preliminares de los instrumentos

*Esta sección informa la validación de los instrumentos, no la hipótesis.*

**Opacidad.** Está medida y prerregistrada (sección 4.2).

**Juez de palabras.** Exactitud en prueba con hablantes no escuchados, después de igualar MSWC entre idiomas:

| | Español | Francés | Inglés |
|---|---|---|---|
| Hablantes nuevos de MSWC | 82,9 % | 86,4 % | 82,5 % |
| Total (MSWC + voces Piper de prueba) | 69,9 % | 81,7 % | 80,6 % |

En hablantes reales los tres idiomas quedan parejos, y ninguno pasa todavía la compuerta del 90 %. La diferencia que queda está en las voces sintéticas de prueba. En inglés, por ejemplo, el juez acierta 51 % con una voz y 85 % con la otra. Falta decidir sobre qué conjunto se exige la compuerta.

**Juez de fonemas.** Se agregaron fonemas de MSWC cortados por alineación forzada. En español, el acuerdo en prueba sube de κ = 0,53 a κ = 0,62. En francés e inglés no ayuda: en las voces sintéticas de prueba la exactitud baja entre 1 y 8 puntos. Las clases que más caen son el silencio, que MSWC no aporta, y algunas vocales nasales y abiertas del francés. Ningún juez de fonemas pasa todavía la compuerta de κ ≥ 0,8. Hoy es el instrumento más débil del modelo.

**TinyEyes y TinySpeller.** Están implementados con el formato de datos anterior y sin resultados válidos. Su adaptación a los jueces nuevos es el paso siguiente.

---

## 8. Limitaciones

- **Sin semántica ni ruta directa.** El modelo modela sólo la ruta fonológica, así que no puede mostrar cómo se reparte el trabajo entre rutas.
- **La unidad de entrada está dada.** Los dígrafos que se renderizan como un solo glifo ("ch", "eau") entregan una segmentación en grafemas que el niño tiene que aprender. Queda por decidir si la entrada es la letra o el grafema, y la decisión cambia cuánta opacidad recibe el modelo.
- **Transcripción por reglas.** Los fonemas son los de espeak-ng: palabras aisladas, una variedad por idioma, sin *liaison* ni reducción de habla corrida.
- **Instrumentos imperfectos.** Los jueces todavía no pasan su compuerta, y su calidad no es idéntica entre idiomas.
- **Un modelo no es un niño.** Los resultados dicen cuánto cuesta computacionalmente cada correspondencia a un aprendiz estadístico. Son un argumento de plausibilidad, no una medición del desarrollo.

---

## 9. Trabajo pendiente

1. Cerrar los jueces: resultados de francés e inglés, cortes de silencio de MSWC y decisión sobre la compuerta.
2. Prerregistrar H2 como hipótesis principal, con el umbral de criterio y el número de semillas.
3. Adaptar TinyEyes y TinySpeller a los jueces nuevos y unificar los nombres en el código.
4. Calcular el techo de recuperabilidad y la distancia de reparación por palabra.
5. Correr las tres condiciones con 5 semillas y analizar.

---

## Referencias

Borgwaldt, S. R., Hellwig, F. M., & De Groot, A. M. B. (2005). Onset entropy matters. *Reading and Writing*, 18. https://doi.org/10.1007/s11145-005-3001-9

Coltheart, M., Rastle, K., Perry, C., Langdon, R., & Ziegler, J. (2001)†. DRC: A dual route cascaded model of visual word recognition and reading aloud. *Psychological Review*, 108(1), 204–256.

Elbro, C., de Jong, P. F., Houter, D., & Nielsen, A.-M. (2012)†. From spelling pronunciation to lexical access: A second step in word decoding? *Scientific Studies of Reading*, 16(4), 341–359.

Harm, M. W., & Seidenberg, M. S. (2004)†. Computing the meanings of words in reading. *Psychological Review*, 111(3), 662–720.

Hutzler, F., Ziegler, J. C., Perry, C., Wimmer, H., & Zorzi, M. (2004). Do current connectionist learning models account for reading development in different languages? *Cognition*, 91(3), 273–296.

Katz, L., & Frost, R. (1992). The reading process is different for different orthographies: The orthographic depth hypothesis. *Advances in Psychology*, 94, 67–84.

Marjou, X. (2021). OTEANN: Estimating the transparency of orthographies with an artificial neural network. *SIGTYP 2021*, 1–9. https://aclanthology.org/2021.sigtyp-1.1

Mazumder, M., et al. (2021)†. Multilingual Spoken Words Corpus. *NeurIPS Datasets and Benchmarks*.

Plaut, D. C., McClelland, J. L., Seidenberg, M. S., & Patterson, K. (1996). Understanding normal and impaired word reading. *Psychological Review*, 103, 56–115.

Schmalz, X., Rueckl, J. G., & Siegelman, N. (2026). How we should measure orthographic depth: Or should we? *Psychonomic Bulletin & Review*, 33, 45. https://doi.org/10.3758/s13423-025-02831-1

Seidenberg, M. S., & McClelland, J. L. (1989)†. A distributed, developmental model of word recognition and naming. *Psychological Review*, 96(4), 523–568.

Seymour, P. H. K. (2005). Early reading development in European orthographies. En M. J. Snowling & C. Hulme (Eds.), *The Science of Reading: A Handbook*. Blackwell.

Seymour, P. H. K., Aro, M., & Erskine, J. M. (2003). Foundation literacy acquisition in European orthographies. *British Journal of Psychology*, 94, 143–174. https://doi.org/10.1348/000712603321661859

Share, D. L. (1995)†. Phonological recoding and self-teaching: Sine qua non of reading acquisition. *Cognition*, 55(2), 151–218.

Shavit, A. Y. (2026). Orthographic depth at two scales. arXiv:2611.13400 (preprint).

Smith, A. C., Monaghan, P., & Huettig, F. (2021). The effect of orthographic systems on the developing reading system. *Psychological Review*, 128(1), 125–159. https://doi.org/10.1037/rev0000257

Tunmer, W. E., & Chapman, J. W. (2012)†. Does set for variability mediate the influence of vocabulary knowledge on the development of word recognition skills? *Scientific Studies of Reading*, 16(2), 122–140.

van den Bosch, A., Content, A., Daelemans, W., & de Gelder, B. (1994). Measuring the complexity of writing systems. *Journal of Quantitative Linguistics*, 1(3), 178–188. https://doi.org/10.1080/09296179408590015

Venezky, R. L. (1999)†. *The American Way of Spelling*. Guilford.

Xu, Q., Baevski, A., & Auli, M. (2022)†. Simple and effective zero-shot cross-lingual phoneme recognition. *Interspeech 2022*.

Ziegler, J. C., Bertrand, D., Tóth, D., Csépe, V., Reis, A., Faísca, L., Saine, N., Lyytinen, H., Vaessen, A., & Blomert, L. (2010). Orthographic depth and its impact on universal predictors of reading. *Psychological Science*, 21(4), 551–559.

Ziegler, J. C., & Goswami, U. (2005). Reading acquisition, developmental dyslexia, and skilled reading across languages: A psycholinguistic grain size theory. *Psychological Bulletin*, 131(1), 3–29. https://doi.org/10.1037/0033-2909.131.1.3
