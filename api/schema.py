"""Esquema declarativo de pasos y parámetros: única fuente de verdad.

La interfaz se dibuja desde `GET /api/steps`; los rangos y textos no se repiten
en el front end. Cada paso apunta a un nodo de `pipeline.yaml` (`node_id`) y a
los nodos que cubre (`nodes`); un test falla si alguno no existe en el grafo.

Los pasos que entrenan no tienen hiperparámetros sueltos: eligen una
configuración versionada (`configs/<paso>/<nombre>.json`) y la pasan por nombre
al lanzador del repo (`scripts/run_judge.py`, `scripts/build_centroids.py`,
`scripts/run_step.py`). Los valores de cada configuración se leen de su archivo.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

# ---------------------------------------------------------------------------
# Tipos
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Param:
    key: str
    label: str
    type: str  # int | float | range | choice | multichoice | derived
    default: Any = None
    min: float | None = None
    max: float | None = None
    step: float | None = None
    choices: list[str] | str | None = None  # lista fija o nombre de proveedor dinámico
    help: str = ""
    source: str = ""
    config_path: str | list[str] | None = None  # clave en runs/app_params.json (valor vigente de la app)
    section: str = "entrenamiento"  # entrenamiento | arquitectura | aumentación | experimento
    scale: str = "linear"  # linear | log
    unit: str = ""


@dataclass(frozen=True)
class Step:
    id: str
    node_id: str
    label: str
    group: str
    route: str
    kind: str  # view (se mira, no se corre desde la app) | train (tarea larga en la cola)
    long: bool = False
    queue: str | None = None  # gpu | cpu
    depends_on: list[str] = field(default_factory=list)
    nodes: list[str] = field(default_factory=list)  # otros nodos de pipeline.yaml que cubre
    params: list[Param] = field(default_factory=list)
    model_type: str | None = None  # qué produce la corrida (clave de /api/reports y de la cola)
    primary_metric: str | None = None  # métrica de test que se resume (test_report.json)
    metric_scale: float = 1.0  # 1: la métrica se guarda como fracción
    description: str = ""
    implemented: bool = True
    constraints: list[dict] = field(default_factory=list)
    runner: str | None = None  # judge | centroids | eyes | reader (api/jobs.command_for)
    command: str = ""  # cómo se corre a mano, para mostrarlo (sin rutas de esta PC)
    outputs: str = ""  # dónde quedan las salidas


def _config_param(key: str, label: str, default: Any, provider: str, help: str, multi: bool = False) -> Param:
    return Param(key, label, "multichoice" if multi else "choice", default, choices=provider, help=help,
                 source=f"{provider.split(':')[0]}/{provider.split(':')[1]}/*.json (versionadas)",
                 config_path=key, section="experimento")


# ---------------------------------------------------------------------------
# Pasos, en el orden del método (paper/paper.html §3): datos, jueces, TinyEyes, TinyReader
# ---------------------------------------------------------------------------

STEPS: list[Step] = [
    Step(
        id="rules", node_id="t_rules", label="Reglas por letra", group="datos", route="/datos/reglas", kind="view",
        nodes=["d_rules", "t_opacity", "d_opacity"],
        description="El sonido que cada letra tiene por regla (el trozo más frecuente en las 800 palabras de train) y, por palabra, "
                    "la lectura por regla contra la pronunciación real: la distancia de reparación que TinyReader tiene que resolver.",
        command="scripts/build_letter_rules.py", outputs="data/lexicon/<lang>/letter_rules.json",
    ),
    Step(
        id="audio", node_id="p_mswc_fetch", label="Audio: Piper y MSWC", group="datos", route="/datos/audio", kind="view",
        nodes=["in_mswc", "d_mswc_w", "p_mswc_align", "d_mswc_ph", "p_equate", "d_equate",
               "t_voices", "d_voices", "p_piper_words", "d_audio_piper_w", "p_piper_phon", "d_audio_piper_ph"],
        description="Palabras y fonemas hablados con que se entrenan los jueces: Piper (4 voces por idioma, 2 de test) y clips de MSWC "
                    "(miles de hablantes, con rol train/val/test por hablante). Los fonemas de MSWC son cortes por alineación forzada.",
        command="scripts/generate_audio_piper.py · scripts/fetch_mswc.py · scripts/align_mswc_phonemes.py",
        outputs="data/audios/<lang>/<tipo>/index.tsv",
    ),
    Step(
        id="letters", node_id="p_render", label="Letras sueltas", group="datos", route="/datos/letras", kind="view",
        nodes=["in_fonts", "d_img"],
        description="Imágenes de letras sueltas en minúscula, con 12 diseños de fuente: 8 de train, 2 de val y 2 de test, nunca vistos.",
        command="scripts/render_letters.py", outputs="data/visual/letters/index.tsv + manifest.json",
    ),
    Step(
        id="train_ears_phonemes", node_id="t_ears_ph", label="TinyEars-Fonemas · juez de fonemas", group="via-auditiva",
        route="/entrenamiento/juez-fonemas", kind="train", long=True, queue="gpu", model_type="judge_phonemes",
        primary_metric="kappa", nodes=["d_ears_ph"], runner="judge",
        description="Espectrograma mel de un fonema → fonema. Juez congelado del paso 1: representa lo que el niño ya sabe de oído. "
                    "Se evalúa una vez en test, con voces de Piper y hablantes de MSWC que nunca escuchó.",
        params=[_config_param("config", "Configuración", "phonemes_eq3", "configs:judges:phonemes",
                              "configs/judges/*.json con judge = phonemes. El lanzador no pisa una corrida existente.")],
        command="scripts/run_judge.py <config> --langs <lang> --seeds <semilla>",
        outputs="runs/judges/<config>/<lang>/s<semilla>/ (copia en experiments/judges/…)",
    ),
    Step(
        id="train_ears_words", node_id="t_ears_w", label="TinyEars-Palabras · juez de palabras", group="via-auditiva",
        route="/entrenamiento/juez-palabras", kind="train", long=True, queue="gpu", model_type="judge_words",
        primary_metric="accuracy", nodes=["d_ears_w"], runner="judge",
        description="Espectrograma mel de una palabra hablada → una de las 1200 palabras del vocabulario. Juez congelado del paso 1: "
                    "conoce de oído también las 200 palabras de test que TinyReader nunca leyó.",
        params=[_config_param("config", "Configuración", "words_eq3", "configs:judges:words",
                              "configs/judges/*.json con judge = words. El lanzador no pisa una corrida existente.")],
        command="scripts/run_judge.py <config> --langs <lang> --seeds <semilla>",
        outputs="runs/judges/<config>/<lang>/s<semilla>/ (copia en experiments/judges/…)",
    ),
    Step(
        id="gate", node_id="t_gate", label="Compuerta de los jueces", group="via-auditiva", route="/entrenamiento/compuerta",
        kind="view", depends_on=["train_ears_phonemes", "train_ears_words"],
        description="Ningún paso siguiente debería usar un juez que no pasó su compuerta (judge_gate.json). La app no decide umbrales: "
                    "lee el veredicto que escribe training/judge_gate.py y, si se usa un juez sin pasarla, lo deja en la procedencia.",
        outputs="judge_gate.json junto a cada juez",
    ),
    Step(
        id="centroids", node_id="t_centroids", label="Imágenes auditivas de referencia (centroides)", group="via-auditiva",
        route="/entrenamiento/centroides", kind="train", long=True, queue="gpu", model_type="centroids",
        primary_metric="nearest_centroid_test_accuracy", nodes=["d_banks"], runner="centroids",
        depends_on=["train_ears_phonemes", "train_ears_words"],
        description="La imagen auditiva de cada clase: el centroide de sus ejemplos de train en la última capa del juez. "
                    "Son el blanco de TinyEyes (fonemas) y de TinyReader (palabras).",
        params=[_config_param("config", "Juez", "phonemes_eq3", "configs:judges",
                              "Configuración del juez cuya carpeta runs/judges/<config>/<lang>/s<semilla> ya tiene best_model.ckpt.")],
        command="scripts/build_centroids.py runs/judges/<config>/<lang>/s<semilla>",
        outputs="centroids.pt y centroids.json junto al juez",
    ),
    Step(
        id="train_eyes", node_id="t_eyes", label="TinyEyes · imagen de una letra → sonido imaginado por regla", group="via-visual",
        route="/entrenamiento/ojo", kind="train", long=True, queue="gpu", model_type="eyes", primary_metric="letter_accuracy",
        nodes=["d_eyes", "d_img", "d_rules"], runner="eyes", depends_on=["centroids"],
        description="Recibe la imagen de una letra suelta y produce, en el espacio del juez de fonemas, el sonido que la letra tiene por regla "
                    "(una letra muda por regla da silencio; «x» da dos sonidos). Acierta si el juez congelado reconoce cada fonema y la cantidad.",
        params=[_config_param("config", "Configuración", "rule", "configs:eyes",
                              "configs/eyes/*.json. phoneme_judge dice qué juez (y qué centroides) usa.")],
        command="scripts/run_step.py eyes <config> --langs <lang> --seeds <semilla>",
        outputs="runs/eyes/<config>/<lang>/s<semilla>/ (checkpoint, imagined.pt, test_report.json)",
    ),
    Step(
        id="train_reader", node_id="t_reader", label="TinyReader · serie de sonidos imaginados → palabra", group="lectura",
        route="/entrenamiento/lector", kind="train", long=True, queue="gpu", model_type="reader", primary_metric="judge_acc",
        nodes=["d_reader"], runner="reader", depends_on=["train_eyes", "centroids"],
        description="Lee la serie de sonidos imaginados de las letras de una palabra escrita y devuelve una sola imagen auditiva, la de la palabra, "
                    "en el espacio del juez de palabras. La medida central es la lectura de las 200 palabras de test, que nunca leyó.",
        params=[_config_param("configs", "Condiciones", ["lectura"], "configs:reader",
                              "Una corrida por condición × idioma × semilla. input = lectura | regla | oraculo; target = juez | azar.", multi=True)],
        command="scripts/run_step.py reader <config…> --langs <lang> --seeds <semilla>",
        outputs="runs/reader/<config>/<lang>/s<semilla>/test_report.json (por palabra)",
    ),
    Step(
        id="transparency", node_id="t_transp", label="Comparación entre idiomas", group="resultados", route="/resultados",
        kind="view", implemented=False, nodes=["d_transp", "t_opacity", "d_opacity"],
        description="Media y dispersión entre semillas por idioma y condición, al lado de la opacidad medida. Sin p-valores. "
                    "El efecto ortográfico (lectura − oráculo entre idiomas) está planificado.",
    ),
]

STEPS_BY_ID = {s.id: s for s in STEPS}
MODEL_TYPES = {s.model_type: s for s in STEPS if s.model_type}
# Pasos cuyas corridas dependen de jueces: la compuerta se comprueba al crear la corrida.
JUDGE_MODEL_TYPES: tuple[str, ...] = ("judge_phonemes", "judge_words")


# ---------------------------------------------------------------------------
# Opciones dinámicas (se leen de los paquetes, no se copian)
# ---------------------------------------------------------------------------


def resolve_choices(name: str) -> list[str]:
    """`configs:<paso>[:<juez>]` → nombres de configs/<paso>/*.json."""
    parts = name.split(":")
    if parts[0] == "configs" and len(parts) >= 2:
        from api import configs

        return configs.names(parts[1], parts[2] if len(parts) > 2 else None)
    return []


def param_dict(p: Param) -> dict:
    d = asdict(p)
    if isinstance(p.choices, str):
        try:
            d["choices"] = resolve_choices(p.choices)
        except Exception:  # paquete no importable: la interfaz igual se dibuja
            d["choices"] = []
    return d


def step_dict(s: Step) -> dict:
    d = asdict(s)
    d["params"] = [param_dict(p) for p in s.params]
    return d


# ---------------------------------------------------------------------------
# Validación
# ---------------------------------------------------------------------------


def defaults(step_id: str) -> dict[str, Any]:
    return {p.key: p.default for p in STEPS_BY_ID[step_id].params if p.type != "derived"}


def validate(step_id: str, values: dict[str, Any], partial: bool = False) -> tuple[dict[str, Any], list[dict]]:
    """Devuelve (valores limpios, errores). Con `partial`, completa con defaults."""
    step = STEPS_BY_ID[step_id]
    errors: list[dict] = []
    clean: dict[str, Any] = {}
    known = {p.key for p in step.params}
    for k in values:
        if k not in known:
            errors.append({"key": k, "message": f"Parámetro desconocido para {step.label}."})
    for p in step.params:
        if p.type == "derived":
            continue
        if p.key not in values:
            if partial:
                clean[p.key] = p.default
                continue
            errors.append({"key": p.key, "message": "Falta el valor."})
            continue
        v = values[p.key]
        msg = _check(p, v)
        if msg:
            errors.append({"key": p.key, "message": msg})
        else:
            clean[p.key] = _coerce(p, v)
    for c in step.constraints:
        if c["type"] == "sum" and all(k in clean for k in c["keys"]):
            total = sum(float(clean[k]) for k in c["keys"])
            if abs(total - c["value"]) > 1e-6:
                errors.append({"key": ",".join(c["keys"]), "message": f"{c['message']} Ahora suma {total:.2f}."})
    return clean, errors


def _in_range(p: Param, x: float) -> str | None:
    if p.min is not None and x < p.min:
        return f"{x} es menor que el mínimo {p.min}."
    if p.max is not None and x > p.max:
        return f"{x} es mayor que el máximo {p.max}."
    return None


def _check(p: Param, v: Any) -> str | None:
    if p.type in ("int", "float"):
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            return "Tiene que ser un número."
        if p.type == "int" and float(v) != int(v):
            return "Tiene que ser un entero."
        return _in_range(p, float(v))
    if p.type == "range":
        if not isinstance(v, (list, tuple)) or len(v) != 2 or not all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in v):
            return "Tiene que ser un par [mínimo, máximo]."
        if v[0] > v[1]:
            return "El mínimo del rango es mayor que el máximo."
        return _in_range(p, float(v[0])) or _in_range(p, float(v[1]))
    if p.type in ("choice", "multichoice"):
        opts = resolve_choices(p.choices) if isinstance(p.choices, str) else (p.choices or [])
        vals = v if p.type == "multichoice" else [v]
        if p.type == "multichoice" and (not isinstance(v, list) or not v):
            return "Elegí al menos una opción."
        bad = [x for x in vals if x not in opts]
        if bad:
            return f"Opción no válida: {', '.join(map(str, bad))}."
    return None


def _coerce(p: Param, v: Any) -> Any:
    if p.type == "int":
        return int(v)
    if p.type == "float":
        return float(v)
    if p.type == "range":
        return [int(x) for x in v] if p.step == 1 else [float(x) for x in v]
    return v
