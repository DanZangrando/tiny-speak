# Piloto de los pasos 2 y 3 (2026-12-04)

Corridas de desarrollo, **no confirmatorias**: jueces piloto que no pasan la compuerta (los de las rondas 5–7 de `experiments/judges_pilot`, en inglés el de voces hfc), una semilla, TinyEyes 15 épocas, TinyReader 80 épocas (español también 40). Se corrieron con `dev_eyes.py` y `dev_reader.py` (copiados acá) sobre el código del commit d8ad07e y siguientes, desde un directorio temporal: los checkpoints no se conservan. Las corridas definitivas se hacen con `scripts/run_step.py`.

- `dev_eyes_<lang>/test_report.json`: TinyEyes, exactitud por letra en val y en fuentes de test.
- `dev_reader_<lang>_<condición>/test_report.json`: TinyReader, `judge_acc` y `nearest_acc` en val y test, y resultado por palabra. En español, `oraculo`, `regla`, `lectura` y `lectura_azar` son de 80 épocas; las variantes `_proto` y `oraculo_azar`, de 40.
- `banks/*/centroids.json`: controles de calidad de los centroides de cada juez piloto.

Resumen en `docs/pasos/04_tinyreader.md` y en el paper (tabla 5).
