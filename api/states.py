"""Tabla única de estados, idiomas y vías: nombres y colores.

La API la entrega en `/api/meta` y el front end no repite ningún color de estado
ni de idioma.
"""
from __future__ import annotations

# Estado de control de un paso (pipeline.yaml → control.status)
CONTROL_STATES: dict[str, dict] = {
    "sin control": {"label": "Sin control", "color": "#c0392b", "help": "Ningún control comprueba todavía la salida de este paso."},
    "parcial": {"label": "Control parcial", "color": "#c98a12", "help": "Hay alguna comprobación, pero faltan controles del pipeline."},
    "validado": {"label": "Validado", "color": "#1f8a70", "help": "Los controles del paso corrieron y pasaron."},
    "planificado": {"label": "Planificado", "color": "#7b8090", "help": "El paso está en el plan pero no en el código."},
}

# Estado de una corrida (runs/<id>/status.json → status)
RUN_STATES: dict[str, dict] = {
    "queued": {"label": "En cola", "color": "#7b8090"},
    "running": {"label": "Corriendo", "color": "#e8743b"},
    "done": {"label": "Terminada", "color": "#1f8a70"},
    "failed": {"label": "Falló", "color": "#c0392b"},
    "cancelled": {"label": "Cancelada", "color": "#5b6070"},
}

# Corrida del experimento (corridas/<ID>/manifest.json → status) y sus etapas (stages[].status),
# tal como las escribe scripts/run_experiment.py. «interrumpida»: en_curso sin proceso vivo.
EXPERIMENT_STATES: dict[str, dict] = {
    "en_curso": {"label": "En curso", "color": "#e8743b", "help": "El lanzador está corriendo sus etapas."},
    "completa": {"label": "Completa", "color": "#1f8a70", "help": "Todas las etapas terminaron bien."},
    "fallida": {"label": "Fallida", "color": "#c0392b", "help": "Una etapa falló: la corrida no se retoma; hay que correr otra."},
    "interrumpida": {"label": "Interrumpida", "color": "#c0392b", "help": "Quedó «en curso» sin proceso vivo: no se retoma."},
    "parcial (prueba)": {"label": "Parcial (prueba)", "color": "#c98a12", "help": "Prueba cortada con --hasta: no corrió todas las etapas."},
    "pendiente": {"label": "Pendiente", "color": "#7b8090", "help": "Todavía no empezó."},
    "hecha": {"label": "Hecha", "color": "#1f8a70", "help": "La etapa terminó con código 0."},
    "omitida (--hasta)": {"label": "Omitida (--hasta)", "color": "#7b8090", "help": "Prueba cortada antes de esta etapa."},
    "esta publicación": {"label": "Esta publicación", "color": "#2b3a8c", "help": "La etapa que publicó este paquete."},
}

# Tipo de corrida del experimento: citable o de prueba
EXPERIMENT_KINDS: dict[str, dict] = {
    "experimento": {"label": "Citable", "color": "#1f8a70", "help": "Experimento completo (EXP-NNN): sus cifras se pueden citar."},
    "prueba": {"label": "Prueba, no citable", "color": "#c98a12", "help": "PRUEBA-NNN: pocas épocas, sólo para comprobar que corre de punta a punta."},
}

# Compuerta de un juez (judge_gate.json de la corrida de TinyEars)
JUDGE_STATES: dict[str, dict] = {
    "validado": {"label": "Juez validado", "color": "#1f8a70", "help": "judge_gate.json dice passed: true."},
    "no paso": {"label": "Juez no pasó", "color": "#c0392b", "help": "judge_gate.json dice passed: false: no sirve como juez."},
    "sin validar": {"label": "Juez sin validar", "color": "#c0392b", "help": "La corrida no tiene judge_gate.json."},
    "forzado": {"label": "Usado sin validar", "color": "#b7791f",
                "help": "Se promovió o se usó como entrada con allow_unvalidated_judge: queda en la procedencia."},
}


# Estado de los datos en disco
DATA_STATES: dict[str, dict] = {
    "missing": {"label": "Falta generar", "color": "#c0392b"},
    "partial": {"label": "Incompleto", "color": "#c98a12"},
    "ok": {"label": "En disco", "color": "#1f8a70"},
    "empty": {"label": "Sin listar", "color": "#7b8090"},
}

# Idiomas: los mismos colores en todas las figuras (tinyspeak-ui)
# Validados para daltonismo (todos los pares; utils/figstyle.py usa los mismos). Antes inglés era
# #c2477a, que con deuteranopia no se distinguía del español (ΔE 2).
LANGUAGE_COLORS: dict[str, str] = {"es": "#1f8a70", "fr": "#7a5cc2", "en": "#d9622b"}
LANGUAGE_ORDER = ["es", "fr", "en"]

# Vías del proceso → token de color del front end
PATHWAYS: dict[str, dict] = {
    "datos": {"label": "Datos", "token": "muted"},
    "via-auditiva": {"label": "Paso 1 · vía auditiva (jueces)", "token": "sound"},
    "via-visual": {"label": "Paso 2 · vía visual (TinyEyes)", "token": "ink"},
    "lectura": {"label": "Paso 3 · lectura (TinyReader)", "token": "lexicon"},
    "resultados": {"label": "Resultados", "token": "fg"},
}

# Origen de un informe (api/reports.py)
REPORT_ORIGINS: dict[str, dict] = {
    "runs": {"label": "runs/", "color": "#2b3a8c", "help": "Corrida del lanzador, con checkpoint (no versionada)."},
    "experiments": {"label": "experiments/", "color": "#1f8a70", "help": "Copia citable y versionada de la corrida (sin checkpoint)."},
    "piloto": {"label": "Piloto (sólo lectura)", "color": "#7b8090",
               "help": "experiments/judges_pilot: informes de rondas piloto, anteriores a los lanzadores versionados. No se repiten desde la app."},
}


# Estado de una parte del proyecto (fases, decisiones): una sola tabla para el
# front end. "decision" = espera una decisión del usuario.
PHASE_STATES: dict[str, dict] = {
    "hecho": {"label": "Hecho", "color": "#1f8a70", "help": "Terminado: salidas en disco y, en una fase, controles validados; en una decisión, ya decidida."},
    "parcial": {"label": "Parcial", "color": "#c98a12",
                "help": "Hecho con controles pendientes: las salidas están en disco, pero faltan controles (pipeline.yaml) o decisiones que la afectan."},
    "en curso": {"label": "En curso", "color": "#e8743b", "help": "Hay salidas en disco, pero no todas."},
    "planificado": {"label": "Planificado", "color": "#7b8090", "help": "Está en el plan; todavía no hay salidas."},
    "decision": {"label": "Decisión pendiente", "color": "#b7791f", "help": "Espera una decisión del usuario."},
    "sin control": {"label": "Sin control", "color": "#c0392b", "help": "Ningún control comprueba todavía esta salida."},
}


def phase_state(key: str) -> dict:
    return {"key": key, **PHASE_STATES.get(key, PHASE_STATES["planificado"])}


def control_state(status: str | None) -> dict:
    key = (status or "sin control").strip().lower()
    return {"key": key, **CONTROL_STATES.get(key, CONTROL_STATES["sin control"])}
