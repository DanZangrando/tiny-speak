---
name: tinyspeak-ui
description: "Identidad visual de TinySpeak (pasantía de grado sobre conciencia fonológica): logo grafema + onda, colores, tipografía y componentes para su app Next.js. Reemplaza al estilo de la cátedra de Histología en este proyecto."
---

# Identidad de TinySpeak

Proyecto de pasantía de grado: un modelo computacional de cómo se aprende a leer a través de la conciencia fonológica. No usa el logo ni los colores de la cátedra de Histología.

## Logo
- `assets/logo.svg`: una "a" minúscula (grafema, vía visual) cuyo trazo se continúa en una onda sonora (fonema, vía auditiva). Es la idea del proyecto: mapear la letra a su sonido.
- `assets/favicon.svg`: la misma figura; copiala a `web/app/icon.svg`.
- En la barra: logo a 28-32 px + "TinySpeak" en Montserrat negrita, `tracking-tight`.
- No le agregues emojis ni íconos de cerebro al lado: el logo ya dice lo que es.

## Tokens
| Token | Claro | Oscuro | Uso |
|---|---|---|---|
| `--ink` (primario) | `#2b3a8c` | `#8f9cf0` | Vía visual, barra, botones principales |
| `--sound` (secundario) | `#e8743b` | `#f29a6b` | Vía auditiva, acentos, progreso |
| `--lexicon` | `#1f8a70` | `#4cc3a1` | Acceso léxico, aciertos |
| `--bg` | `#fbfaf7` | `#12131a` | Fondo (papel cálido / noche) |
| `--surface` | `#ffffff` | `#1b1d27` | Tarjetas |
| `--fg` | `#1a1c24` | `#e7e8ee` | Texto |
| `--muted` | `#5b6070` | `#9aa0b2` | Texto secundario |

Colores por idioma, para comparar transparencia (siempre los mismos en todas las figuras, de la app y del paper): español `#1f8a70`, francés `#7a5cc2`, inglés `#d9622b` (validados para daltonismo; el inglés era `#c2477a`, que con deuteranopia se confundía con el español). Condiciones de TinyReader: oráculo `#d9622b`, regla `#4a5bc4`, lectura `#1f8a70`; nunca en la misma figura que los idiomas coloreados. Las figuras del paper salen de `utils/figstyle.py`. Viven en una tabla en Python y la API los entrega; el front end no los repite.

Los colores de cada vía guían la navegación: lo auditivo en `--sound`, lo visual en `--ink`, la lectura (integración) en `--lexicon`.

## Tipografía
- Títulos y marca: Montserrat (`next/font/google`), negrita.
- Texto: Inter.
- Fonemas y grafemas en IPA: una fuente con cobertura IPA (Noto Sans, o `Charis SIL` si se sirve local); comprobá que `ʃ ʒ ɲ ʁ θ ð` se vean.

## Tono
- Sobrio y académico, en español. El proceso se explica antes que el resultado: de lo sensorial a lo léxico.
- Pie de página: "TinySpeak · Pasantía de grado" y el nombre del autor. Sin logos institucionales salvo que el usuario los pida.
