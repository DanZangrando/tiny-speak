# Marco de tesis: doble ruta y conexionismo en TinySpeak

> **Registro histórico (2026-12-04).** El diseño vigente está en [`paper/paper.html`](paper/paper.html) y en [`docs/pasos/`](docs/pasos/README.md); este documento se conserva por las decisiones fechadas que registra.

Borrador del planteo teórico de la pasantía, escrito el 2026-11-26 a partir de lo que ya está medido (F1, F2) y del diseño de los modelos (`PLAN_IPA.md` §0 y §0b). Ninguna predicción de este documento está probada todavía: los modelos de lectura (F3–F7) no se entrenaron. Los datos bibliográficos de las fuentes marcadas con † se escribieron de memoria y falta cotejarlos con la publicación; las demás ya están en `referencias.md`.

<!-- section:pregunta -->
## 1. La pregunta

Al aprender a leer, el niño ya habla: tiene las palabras como imágenes auditivas. Leer en voz alta o para sí empieza por pasar de letras a fonemas y de la serie de fonemas a una palabra que ya conoce de oído. La hipótesis del proyecto es que **ese paso de la serie de fonemas a la imagen auditiva de la palabra es más directo cuanto más transparente es la ortografía**: en español una letra casi siempre suena igual; en inglés una misma letra tiene muchos sonidos posibles y la serie que sale de leer letra por letra se parece menos a la palabra.

Dicho como pregunta de tesis: **¿la dificultad de aprender a leer por mediación fonológica crece con la opacidad grafema → fonema de la ortografía, y en qué paso aparece: al decodificar cada letra o al reconocer la palabra a partir de la serie de fonemas?**

La pregunta se contesta con un modelo computacional, no con niños. Lo que se puede afirmar es qué dificultad le impone a un aprendiz que aprende de los datos cada ortografía, medida en el mismo modelo, con los mismos datos auditivos y un vocabulario equiparado.

<!-- section:teorias -->
## 2. Dos teorías de la lectura

### El modelo de doble ruta

El modelo de doble ruta en cascada (DRC; Coltheart et al. 1993†, 2001†) propone dos caminos de lo escrito a lo hablado:

- **Ruta léxica:** la palabra escrita activa su entrada en un léxico ortográfico, que activa la entrada del léxico fonológico. Es la única que lee bien las palabras irregulares (*yacht*, *colonel*, *femme*).
- **Ruta no léxica:** aplica **reglas explícitas de correspondencia grafema → fonema**, de izquierda a derecha, una letra o grupo de letras por vez. Es la única que lee pseudopalabras.

Predicciones clásicas: la regularidad es de todo o nada (una palabra cumple las reglas o no); los errores en palabras irregulares son regularizaciones (*pint* leída como *mint*); las pseudopalabras se leen por regla. El DRC no aprende: sus reglas y sus léxicos están escritos a mano. El CDP+ (Perry, Ziegler & Zorzi 2007†) conserva las dos rutas pero aprende la ruta no léxica con una red de dos capas.

### El modelo conexionista (triángulo)

En el modelo triángulo (Seidenberg & McClelland 1989†; Plaut et al. 1996; Harm & Seidenberg 1999†, 2004†) no hay reglas ni léxicos separados: **una sola red aprende** a pasar de ortografía a fonología (y a semántica) ajustando pesos con muchos ejemplos. Predicciones:

- La regularidad es **gradual**: lo que importa es la **consistencia**, cuántas palabras parecidas se leen igual. *Mint*, *hint* y *pint* comparten la terminación y se contaminan entre sí.
- Interacción **frecuencia × consistencia**: las palabras inconsistentes cuestan más sólo si son poco frecuentes (Seidenberg et al. 1984†).
- Las pseudopalabras las lee la misma red, por **analogía** con palabras vecinas (Glushko 1979†), no por regla.
- Si hay más de un camino (fonológico y semántico), se reparten el trabajo según la ortografía (*división del trabajo*, Harm & Seidenberg 2004†).

### Lo que dice el desarrollo

- **Autoaprendizaje** (Share 1995†): decodificar es el mecanismo con el que el niño aprende solo. Pasa las letras a sonidos, reconoce una palabra que ya conoce de oído y con eso guarda su forma escrita. Es el proceso que TinySpeak modela.
- **Profundidad ortográfica** (Katz & Frost 1992): en ortografías profundas la lectura depende menos de la conversión letra a sonido.
- **Tamaño de grano** (Ziegler & Goswami 2005): en ortografías opacas el lector usa unidades más grandes que la letra (rimas, sílabas, palabras), porque a nivel de letra la correspondencia es inconsistente.
- **Evidencia translingüística** (Seymour, Aro & Erskine 2003): al final de primer grado los niños de ortografías transparentes leen casi sin errores; los de habla inglesa tardan bastante más en llegar a ese nivel.
- **Modelos conexionistas entre idiomas** (Hutzler et al. 2004): los modelos reproducen la ventaja de la ortografía transparente sobre la opaca sólo cuando el entrenamiento empieza por las correspondencias grafema → fonema, como en la enseñanza fonética.

<!-- section:mapeo -->
## 3. Qué es TinySpeak en esos términos

TinySpeak modela sólo el camino fonológico (la ruta indirecta): de cada letra sale un fonema imaginado y de la serie de fonemas sale la palabra. No tiene semántica ni un camino directo de letras a palabra. Todo se aprende de ejemplos, así que la implementación es conexionista. Pero la arquitectura impone la descomposición de la ruta no léxica del DRC: letra → fonema → palabra.

| Pieza de TinySpeak | Qué hace | Equivalente teórico |
|---|---|---|
| TinyEars, jueces 1 y 2 | Reconocen fonemas y palabras habladas; se entrenan antes y se congelan | El lenguaje oral previo del niño: sus representaciones fonológicas y su vocabulario de oído |
| TinyEyes | Reconoce letras como imágenes | El reconocimiento visual de letras, común a ambas teorías |
| Tabla de reglas | Cada letra → su fonema más frecuente; con contexto ±1 letra, las reglas dependientes de contexto (`utils/vocab_builder.context_rules`) | La ruta no léxica del DRC, literal: reglas explícitas |
| TinySpeller S0 (puntual) | Red que ve una letra y produce un fonema en el espacio del juez 1 | Una ruta no léxica aprendida, de grano letra |
| TinySpeller S1 (ventana) | Ve la letra con su contexto | Reglas sensibles al contexto o grano mayor (Ziegler & Goswami) |
| TinyReader (P2W) | De la serie de fonemas a la palabra, en el espacio del juez 2 | El acceso al léxico fonológico desde la decodificación: el paso de autoaprendizaje de Share |
| Variante oráculo | El lector recibe los fonemas correctos | Decodificación perfecta: aísla el paso fonemas → palabra |

La pregunta de la tesis se vuelve: **cuando una red aprende la ruta fonológica, ¿su conducta se parece a la aplicación de reglas (DRC) o a la consistencia gradual (conexionismo)? ¿Y cómo cambia eso entre español, francés e inglés?**

<!-- section:predicciones -->
## 4. Predicciones que separan las teorías

1. **Gradualidad (P1).** Conexionismo: el error de una palabra crece de forma continua con su inconsistencia (suma de la entropía de sus letras, cantidad de letras que no siguen la regla más frecuente). DRC: los errores se concentran en las palabras que violan alguna regla, y son regularizaciones. Se mide con el error por palabra de S0, S1 y el lector frente a la distancia a la regla (`utils/opacity.rule_distance`).
2. **Frecuencia × consistencia (P2).** Conexionismo: la inconsistencia cuesta más en palabras poco frecuentes. Requiere muestrear el entrenamiento según la frecuencia (Zipf): **decisión de diseño pendiente**, porque hoy cada palabra se ve lo mismo.
3. **Pseudopalabras (P3).** DRC: se leen por regla (`rule_consistent` en `pseudowords.tsv`). Conexionismo: por analogía con las vecinas, sobre todo en inglés. Se compara la lectura del modelo con la de la tabla de reglas.
4. **Tamaño de grano (P4).** La ganancia de S1 sobre S0 debería ser mayor en francés e inglés que en español. La opacidad medida ya lo anticipa: con una letra de contexto, H(fonema|letra) baja de 0,30 a 0,004 bits en español, de 1,12 a 0,17 en francés y de 1,47 a 0,33 en inglés.
5. **Dónde está la dificultad (P5: H1 frente a H2).** Se compara el lector con fonemas perfectos (oráculo) y con los fonemas de S0 y S1. Si los idiomas difieren sólo cuando los fonemas vienen del speller, la dificultad está en decodificar (H1). Si el lector de inglés también tarda más en reparar la serie ruidosa que deja el speller, la dificultad está en el paso serie de fonemas → palabra (H2, la hipótesis del proyecto). Con el oráculo la ortografía desaparece: las diferencias que queden ahí son fonológicas (largo de palabra, vecinos), y sirven de control.
6. **Curva de aprendizaje (P6).** Épocas hasta el criterio y área bajo la curva: inglés > francés > español, en la misma dirección que Seymour et al. (2003). Hutzler et al. (2004) indican que conviene comparar dos regímenes de entrenamiento: con y sin un preentrenamiento en correspondencias letra → fonema.

<!-- section:medidas -->
## 5. Cómo se mide cada predicción

| Predicción | Medida | Datos que ya están | Fase |
|---|---|---|---|
| P1 gradualidad | Error por palabra frente a inconsistencia; forma de la curva (lineal o escalón) | Alineaciones y opacidad por letra (F1) | F5–F6 |
| P2 frecuencia × consistencia | Interacción en un modelo mixto, con la semilla como réplica | Zipf por palabra (F1) | F5–F6, con muestreo por frecuencia |
| P3 pseudopalabras | Acuerdo con la lectura por regla; vecinos que explican las desviaciones | 50 pseudopalabras por idioma con audio (F1–F2) | F6 |
| P4 tamaño de grano | Exactitud de S1 − S0 por idioma; techo de Bayes como referencia | H con contexto y techo de Bayes (F1) | F5 |
| P5 H1 frente a H2 | Lector(S0) − lector(oráculo) por idioma | Vocabulario y audio (F1–F2) | F6 |
| P6 curva | Épocas hasta el criterio; área bajo la curva | — | F5–F6 |

<!-- section:limites -->
## 6. Límites

- **Sin semántica ni ruta directa:** el modelo no puede mostrar la división del trabajo. Una extensión posible es una variante D, de letras directo a palabra, para ver cuánto la usa cada idioma.
- **Habla sintética y transcripción de espeak:** los fonemas son los de las reglas de espeak-ng, con un error contra WikiPron del 1 al 4 %. Las voces son de Piper, una variedad por idioma, y las palabras van aisladas: sin liaison en francés ni reducción en habla corrida.
- **Pocas voces:** 4 por idioma, 2 de ellas de test. La generalización de los jueces a voces nuevas es el primer riesgo.
- **Vocabulario equiparado:** se iguala en número de fonemas y frecuencia, no en número de letras (`FONEMAS.md` §4). Así el vocabulario conserva la opacidad de cada ortografía, pero las palabras francesas e inglesas tienen más letras: el número de letras entra como covariable en las comparaciones de lectura. Quedan unas pocas clases de fonema raras con menos de 20 ejemplos de entrenamiento.
- **Un modelo no es un niño:** los resultados dicen cuánto cuesta computacionalmente cada correspondencia. Son un argumento de plausibilidad, no una medición de niños.

<!-- section:planteo -->
## 7. Planteo de tesis (borrador)

- **Título tentativo:** La opacidad ortográfica en la ruta fonológica de la lectura: un modelo computacional de español, francés e inglés.
- **Objetivo general:** medir, en un mismo modelo que aprende a leer por mediación fonológica, cuánto y dónde cuesta la opacidad grafema → fonema, y contrastar el patrón con lo que predicen la doble ruta y el conexionismo.
- **Objetivos específicos:**
  1. Medir la opacidad de cada ortografía con un vocabulario equiparado (hecho: `PREREGISTRO.md`).
  2. Construir los jueces auditivos de fonemas y de palabras y validarlos con voces no escuchadas.
  3. Entrenar el speller (S0, S1) y el lector, y comparar los idiomas en exactitud y en curva de aprendizaje.
  4. Contrastar las predicciones P1 a P6.
- **Hipótesis principal:** pendiente de elegir entre H1 y H2 antes de F3 (`PLAN_IPA.md` §0).
- **Aporte:** el mismo aprendiz, los mismos datos auditivos y un vocabulario equiparado para tres ortografías, con la opacidad medida y prerregistrada antes de entrenar.

<!-- section:referencias -->
## Referencias

- Coltheart, M., Curtis, B., Atkins, P., & Haller, M. (1993). Models of reading aloud: Dual-route and parallel-distributed-processing approaches. *Psychological Review*, 100(4), 589–608. †
- Coltheart, M., Rastle, K., Perry, C., Langdon, R., & Ziegler, J. (2001). DRC: A dual route cascaded model of visual word recognition and reading aloud. *Psychological Review*, 108(1), 204–256. †
- Glushko, R. J. (1979). The organization and activation of orthographic knowledge in reading aloud. *Journal of Experimental Psychology: Human Perception and Performance*, 5(4), 674–691. †
- Harm, M. W., & Seidenberg, M. S. (1999). Phonology, reading acquisition, and dyslexia: Insights from connectionist models. *Psychological Review*, 106(3), 491–528. †
- Harm, M. W., & Seidenberg, M. S. (2004). Computing the meanings of words in reading: Cooperative division of labor between visual and phonological processes. *Psychological Review*, 111(3), 662–720. †
- Hutzler, F., Ziegler, J. C., Perry, C., Wimmer, H., & Zorzi, M. (2004). Do current connectionist learning models account for reading development in different languages? *Cognition*, 91(3), 273–296.
- Katz, L., & Frost, R. (1992). The orthographic depth hypothesis. *Advances in Psychology*, 94, 67–84.
- Perry, C., Ziegler, J. C., & Zorzi, M. (2007). Nested incremental modeling in the development of computational theories: The CDP+ model of reading aloud. *Psychological Review*, 114(2), 273–315. †
- Plaut, D. C., McClelland, J. L., Seidenberg, M. S., & Patterson, K. (1996). Understanding normal and impaired word reading. *Psychological Review*, 103(1), 56–115.
- Seidenberg, M. S., & McClelland, J. L. (1989). A distributed, developmental model of word recognition and naming. *Psychological Review*, 96(4), 523–568. †
- Seidenberg, M. S., Waters, G. S., Barnes, M. A., & Tanenhaus, M. K. (1984). When does irregular spelling or pronunciation influence word recognition? *Journal of Verbal Learning and Verbal Behavior*, 23(3), 383–404. †
- Seymour, P. H. K., Aro, M., & Erskine, J. M. (2003). Foundation literacy acquisition in European orthographies. *British Journal of Psychology*, 94, 143–174.
- Share, D. L. (1995). Phonological recoding and self-teaching: Sine qua non of reading acquisition. *Cognition*, 55(2), 151–218. †
- Ziegler, J. C., & Goswami, U. (2005). Reading acquisition, developmental dyslexia, and skilled reading across languages: A psycholinguistic grain size theory. *Psychological Bulletin*, 131(1), 3–29.
