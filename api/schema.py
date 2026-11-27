"""Esquema declarativo de pasos y parámetros: única fuente de verdad.

La interfaz se dibuja desde `GET /api/steps`; los rangos y textos no se repiten
en el front end. Rangos tomados de las páginas Streamlit (`pages/00`–`07`) y
de `pipeline.yaml`; el valor por defecto es el que usa Streamlit cuando la
configuración está vacía. El valor vigente vive en
`data/master_dataset_config.json` (`config_path`), el mismo archivo que usa
Streamlit, y se lee con `GET /api/params`.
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
    config_path: str | list[str] | None = None  # ruta con puntos; lista para rangos guardados en 2 claves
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
    kind: str  # config | generate | train | eval
    long: bool = False
    queue: str | None = None  # gpu | cpu
    depends_on: list[str] = field(default_factory=list)
    nodes: list[str] = field(default_factory=list)  # otros nodos de pipeline.yaml que cubre
    params: list[Param] = field(default_factory=list)
    model_type: str | None = None  # carpeta de data/checkpoints y clave de modelos
    primary_metric: str | None = None  # métrica de validación que se resume
    metric_scale: float = 1.0  # 100 si la métrica se registra en %, 1 si en fracción
    description: str = ""
    implemented: bool = True
    constraints: list[dict] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Bloques comunes
# ---------------------------------------------------------------------------


def _training_params(model_key: str, page: str, epochs: int, batch: int, lr: float) -> list[Param]:
    src = f"{page} (rango y valor por defecto)"
    tp = f"training_params.{model_key}"
    return [
        Param("epochs", "Épocas", "int", epochs, 1, 1000, 1, source=src, config_path=f"{tp}.epochs",
              help="Se entrenan todas: no hay early stopping. El checkpoint que queda es el de menor val_loss."),
        Param("batch_size", "Tamaño de lote", "int", batch, 1, 128, 1, source=src, config_path=f"{tp}.batch_size"),
        Param("lr", "Tasa de aprendizaje", "float", lr, 1e-5, 1e-1, None, source=src, config_path=f"{tp}.lr", scale="log"),
    ]


def _ears_arch(model_key: str, page: str) -> list[Param]:
    src = f"{page}, pestaña Arquitectura"
    ap = f"architectures.{model_key}"
    return [
        Param("hidden_dim", "Dimensión oculta", "int", 256, 32, 1024, 32, source=src, config_path=f"{ap}.hidden_dim", section="arquitectura",
              help="Dimensión del embedding auditivo. TinySpeller necesita que coincida con su output_dim."),
        Param("num_conv_layers", "Capas convolucionales", "int", 3, 1, 10, 1, source=src, config_path=f"{ap}.num_conv_layers", section="arquitectura"),
        Param("num_transformer_layers", "Capas Transformer", "int", 2, 1, 10, 1, source=src, config_path=f"{ap}.num_transformer_layers", section="arquitectura"),
        Param("nhead", "Cabezas de atención", "int", 4, 1, 16, 1, source=src, config_path=f"{ap}.nhead", section="arquitectura"),
    ]


def _reader_params(model_key: str, page: str, epochs: int) -> list[Param]:
    src = f"{page} (rango y valor por defecto)"
    tp = f"training_params.{model_key}"
    ap = f"architectures.{model_key}"
    arch_src = f"{page}, pestaña Arquitectura"
    return _training_params(model_key, page, epochs, 16, 1e-3) + [
        Param("w_mse", "Peso estructural (MSE)", "float", 1.0, 0.0, 2.0, 0.1, source=src, config_path=f"{tp}.w_mse",
              help="Peso de la MSE contra el centroide del juez (del fonema para el speller, de la palabra para el lector)."),
        Param("w_perceptual", "Peso categórico (entropía cruzada)", "float", 0.5, 0.0, 2.0, 0.1, source=src, config_path=f"{tp}.w_perceptual",
              help="Peso de la entropía cruzada del clasificador del juez aplicado a lo imaginado."),
        Param("hidden_dim", "Dimensión oculta", "int", 256, 64, 2048, 64, source=arch_src, config_path=f"{ap}.hidden_dim", section="arquitectura"),
        Param("output_dim", "Dimensión de salida", "derived", None, source="training/reader_module.py", section="arquitectura",
              help="No se elige: TinyReaderLightning la toma del hidden_dim de TinyEars. El campo de Streamlit no llegaba al modelo."),
        Param("num_layers", "Capas", "int", 2, 1, 10, 1, source=arch_src, config_path=f"{ap}.num_layers", section="arquitectura"),
    ]


# ---------------------------------------------------------------------------
# Pasos, en el orden del proceso: de lo sensorial a lo léxico
# ---------------------------------------------------------------------------

STEPS: list[Step] = [
    Step(
        id="experiment", node_id="p_split", label="Diccionario y partición (código actual)", group="experimento", route="/entrenamiento/particion",
        kind="config", nodes=["in_dic", "in_inv"],
        description="Lo que usa hoy el código: un diccionario traducido entre idiomas y una partición train/val/test dentro de cada clase. "
                    "El plan lo reemplaza por un vocabulario equiparado por idioma y partición por palabras (PLAN_IPA.md, F1d).",
        params=[
            Param("base_dictionary", "Diccionario base", "choice", "animales", choices="dictionaries",
                  source="pages/00 (selector de diccionario)", config_path="experiment_config.base_dictionary", section="experimento",
                  help="Mismo diccionario en es, fr y en. La app avisa si no tiene igual cantidad de palabras."),
            Param("split_train", "Entrenamiento", "float", 0.70, 0.10, 0.90, 0.05, source="pages/00 (10–90 %)",
                  config_path="experiment_config.split_ratios.train", section="experimento", unit="fracción"),
            Param("split_val", "Validación", "float", 0.15, 0.05, 0.45, 0.05, source="pages/00 (5–45 %)",
                  config_path="experiment_config.split_ratios.val", section="experimento", unit="fracción"),
            Param("split_test", "Test", "float", 0.15, 0.05, 0.45, 0.05, source="pages/00 (5–45 %)",
                  config_path="experiment_config.split_ratios.test", section="experimento", unit="fracción"),
        ],
        constraints=[{"type": "sum", "keys": ["split_train", "split_val", "split_test"], "value": 1.0,
                      "message": "La partición tiene que sumar 1."}],
    ),
    Step(
        id="generate_audio", node_id="p_tts_words", label="Audio del código actual: gTTS (a reemplazar por Piper)", group="datos", route="/datos/audio",
        kind="generate", long=True, queue="cpu", nodes=["p_tts_phon", "d_audio_w", "d_audio_ph"],
        description="Lo que hace hoy el código: gTTS (una voz por idioma, por la red) lee las palabras del diccionario y las unidades del inventario, "
                    "que son grafemas y no fonemas IPA (probablemente dice el nombre de la letra). Decidido reemplazarlo por Piper multivoz "
                    "(PLAN_IPA.md §1, decisión 5). Borra data/audios/ antes de generar.",
        params=[
            Param("num_variaciones", "Variaciones por palabra", "int", 5, 1, 15, 1, source="pages/00, Aumentación de audio",
                  config_path="configuracion_audio.num_variaciones", section="aumentación"),
            Param("pitch", "Tono", "range", [0.8, 1.3], 0.5, 2.0, 0.01, source="pages/00, Aumentación de audio",
                  config_path="configuracion_audio.rangos.pitch", section="aumentación", unit="factor"),
            Param("speed", "Velocidad", "range", [0.7, 1.4], 0.5, 2.0, 0.01, source="pages/00, Aumentación de audio",
                  config_path="configuracion_audio.rangos.speed", section="aumentación", unit="factor"),
            Param("volume", "Volumen", "range", [0.8, 1.2], 0.5, 1.5, 0.01, source="pages/00, Aumentación de audio",
                  config_path="configuracion_audio.rangos.volume", section="aumentación", unit="factor"),
        ],
    ),
    Step(
        id="render_graphemes", node_id="p_render", label="Letras del código actual: fuentes del sistema", group="datos", route="/datos/letras",
        kind="generate", long=True, queue="cpu", nodes=["d_img", "in_fonts"],
        description="Lo que hace hoy el código: renderiza cada grafema del inventario (letras y dígrafos) con fuentes del sistema, rotación y ruido. "
                    "El plan pasa a letras de Google Fonts partidas por familia, con manuscrito sólo en test (PLAN_DATOS.md §1). Borra data/visual/ antes de generar.",
        params=[
            Param("fonts", "Fuentes tipográficas", "multichoice", ["DejaVu Sans"], choices="fonts", source="pages/00 · utils/visual.SYSTEM_FONTS",
                  config_path="visual_dataset.image_params.fonts", section="aumentación"),
            Param("variations_per_letter", "Variaciones por grafema", "int", 10, 1, 50, 1, source="pages/00, Aumentación visual",
                  config_path="visual_dataset.image_params.variations_per_letter", section="aumentación"),
            Param("font_size", "Tamaño de fuente", "range", [24, 40], 10, 60, 1, source="pages/00, Aumentación visual",
                  config_path=["visual_dataset.image_params.font_size_min", "visual_dataset.image_params.font_size_max"], section="aumentación", unit="px"),
            Param("rotation_range", "Rotación máxima", "int", 15, 0, 90, 1, source="pages/00, Aumentación visual",
                  config_path="visual_dataset.image_params.rotation_range", section="aumentación", unit="°"),
            Param("noise_level", "Ruido máximo", "float", 0.1, 0.0, 1.0, 0.01, source="pages/00, Aumentación visual",
                  config_path="visual_dataset.image_params.noise_level", section="aumentación"),
        ],
    ),
    Step(
        id="train_eyes", node_id="t_eyes", label="TinyEyes · el ojo", group="via-visual", route="/entrenamiento/ojo",
        kind="train", long=True, queue="gpu", model_type="tiny_eyes", primary_metric="val_top1", metric_scale=100.0,
        nodes=["d_eyes"],
        description="Imagen de una letra → identidad de la letra. Experto visual: se entrena primero y se congela. Hoy sus clases son los grafemas del inventario (incluye dígrafos).",
        params=_training_params("tiny_eyes", "pages/05", 50, 32, 1e-3) + [
            Param("hidden_dim", "Dimensión oculta", "int", 512, 64, 2048, 64, source="pages/05, pestaña Arquitectura",
                  config_path="architectures.tiny_eyes.hidden_dim", section="arquitectura"),
        ],
    ),
    Step(
        id="train_ears_phonemes", node_id="t_ears_ph", label="TinyEars-fonemas · juez 1", group="via-auditiva", route="/entrenamiento/juez-fonemas",
        kind="train", long=True, queue="gpu", model_type="tiny_ears_phonemes", primary_metric="val_top1", metric_scale=100.0,
        nodes=["d_ears_ph", "t_bank_ph"],
        description="Espectrograma mel de un fonema → fonema. Se entrena con los cortes de Piper (fonemas IPA de palabras de train, más el pool "
                    "para las clases chicas) y se congela: juzga los fonemas que imagina TinySpeller, y su espacio oculto es donde viven esos fonemas "
                    "imaginados. Se evalúa una vez en test, con 2 voces que nunca escuchó: pasa si κ ≥ 0,8 (judge_gate.json).",
        params=_training_params("tiny_ears_phonemes", "pages/03", 50, 16, 1e-3) + _ears_arch("tiny_ears_phonemes", "pages/03"),
    ),
    Step(
        id="train_ears_words", node_id="t_ears_w", label="TinyEars-palabras · juez 2", group="via-auditiva", route="/entrenamiento/juez-palabras",
        kind="train", long=True, queue="gpu", model_type="tiny_ears_words", primary_metric="val_top1", metric_scale=100.0,
        nodes=["d_ears_w", "t_bank_w"],
        description="Espectrograma mel de una palabra hablada → palabra. Se entrena con el audio de Piper y se congela: juzga la imagen auditiva "
                    "de la palabra que arma TinyReader. Conoce las 1200 palabras, porque el niño ya conoce la palabra hablada. Se evalúa una vez en test, "
                    "con 2 voces que nunca escuchó: pasa con exactitud ≥ 90 % (judge_gate.json).",
        params=_training_params("tiny_ears_words", "pages/04", 50, 16, 1e-3) + _ears_arch("tiny_ears_words", "pages/04"),
    ),
    Step(
        id="train_speller", node_id="t_speller", label="TinySpeller · G2P", group="lectura", route="/entrenamiento/speller",
        kind="train", long=True, queue="gpu", model_type="tiny_speller", primary_metric="val_phoneme_acc", metric_scale=1.0,
        depends_on=["train_eyes", "train_ears_phonemes"], nodes=["d_speller"],
        description="Cada letra pasa por TinyEyes congelado y el speller la proyecta al espacio oculto del juez 1: un fonema imaginado por letra. "
                    "Se aprende a que el juez 1 reconozca el fonema correcto. Hoy el blanco es un fonema fijo por grafema; el plan lo cambia por el fonema que la letra tiene en esa palabra.",
        params=_reader_params("tiny_speller", "pages/06", 50),
    ),
    Step(
        id="train_reader", node_id="t_reader", label="TinyReader · P2W", group="lectura", route="/entrenamiento/lector",
        kind="train", long=True, queue="gpu", model_type="tiny_reader", primary_metric="val_word_acc", metric_scale=1.0,
        depends_on=["train_speller", "train_eyes", "train_ears_words"], nodes=["t_concat", "d_seq", "d_reader", "t_lex", "d_lex"],
        description="Recibe la serie de fonemas imaginados (speller congelado) y la integra con una BiLSTM en una imagen auditiva de la palabra, "
                    "en el espacio oculto del juez 2. La lectura acierta si el juez 2 reconoce la palabra.",
        params=_reader_params("tiny_reader", "pages/07", 100),
    ),
    Step(
        id="read", node_id="t_concat", label="Recorrido de una palabra", group="lectura", route="/entrenamiento/recorrido",
        kind="eval", nodes=["t_preview"],
        description="Una palabra escrita, paso a paso, con el código actual: segmentación en grafemas, una imagen por grafema, TinyEyes, fonemas imaginados (TinySpeller) "
                    "e imagen auditiva de la palabra juzgada por el juez 2.",
    ),
    Step(
        id="transparency", node_id="t_transp", label="Comparación entre idiomas", group="resultados", route="/resultados",
        kind="eval", implemented=False, nodes=["t_opacity", "d_opacity", "d_transp"],
        description="Media y dispersión entre semillas por idioma y etapa, al lado de la opacidad medida. Sin p-valores.",
    ),
]

STEPS_BY_ID = {s.id: s for s in STEPS}
MODEL_TYPES = {s.model_type: s for s in STEPS if s.model_type}

# Qué corrida de entrada usa cada entrenamiento, y con qué argumento del runner
STEP_INPUTS: dict[str, dict[str, str]] = {
    "train_speller": {"tiny_eyes": "recognizer", "tiny_ears_phonemes": "listener"},
    "train_reader": {"tiny_speller": "speller", "tiny_eyes": "recognizer", "tiny_ears_words": "listener"},
}

# Los jueces (TinyEars-fonemas y TinyEars-palabras): sólo se promueven o se usan
# como entrada si su corrida pasó la compuerta (judge_gate.json, la escribe training/).
JUDGE_MODEL_TYPES: tuple[str, ...] = ("tiny_ears_phonemes", "tiny_ears_words")


# ---------------------------------------------------------------------------
# Opciones dinámicas (se leen de los paquetes, no se copian)
# ---------------------------------------------------------------------------


def resolve_choices(name: str) -> list[str]:
    if name == "dictionaries":
        from utils.vocabulary import get_nombres_diccionarios

        return list(get_nombres_diccionarios())
    if name == "fonts":
        from utils.visual import SYSTEM_FONTS

        return list(SYSTEM_FONTS.keys())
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
    d["inputs"] = [{"model_type": mt, "step": MODEL_TYPES[mt].id, "label": MODEL_TYPES[mt].label}
                   for mt in STEP_INPUTS.get(s.id, {})]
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
