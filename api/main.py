"""FastAPI de TinySpeak. Rutas finas sobre api/* y los paquetes científicos.

Las rutas que calculan (espectrogramas, recortes de audio, índices grandes) son `def`,
no `async def`: FastAPI las corre en un hilo y no bloquean el servidor.
"""
from __future__ import annotations

from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from api import (audio_index, config_store, configs, data, docs, experiments, lexicon, paper, pipeline_info, project, reports,
                 results, runs, schema)
from api.paths import WEB_OUT
from api.states import (CONTROL_STATES, DATA_STATES, EXPERIMENT_KINDS, EXPERIMENT_STATES, JUDGE_STATES, LANGUAGE_COLORS,
                        LANGUAGE_ORDER, PATHWAYS, PHASE_STATES, REPORT_ORIGINS, RUN_STATES)

app = FastAPI(title="TinySpeak API", version="0.1.0",
              description="Modelo computacional de la conciencia fonológica: pasos, corridas y resultados.")


# ---------------------------------------------------------------------------
# Modelos de respuesta (de acá salen los tipos TypeScript del front end)
# ---------------------------------------------------------------------------


class ParamOut(BaseModel):
    key: str
    label: str
    type: str
    default: Any = None
    min: float | None = None
    max: float | None = None
    step: float | None = None
    choices: list[str] | None = None
    help: str = ""
    source: str = ""
    config_path: str | list[str] | None = None
    section: str
    scale: str
    unit: str


class ControlOut(BaseModel):
    key: str
    label: str
    color: str
    help: str
    status_raw: str | None = None
    detail: str = ""


class StepOut(BaseModel):
    id: str
    node_id: str
    label: str
    group: str
    route: str
    kind: str
    long: bool
    queue: str | None
    depends_on: list[str]
    nodes: list[str]
    params: list[ParamOut]
    model_type: str | None
    primary_metric: str | None
    metric_scale: float
    description: str
    implemented: bool
    constraints: list[dict]
    runner: str | None = None
    command: str = ""
    outputs: str = ""
    node_label: str | None = None
    receives: list[dict] = []
    delivers: list[dict] = []
    control: ControlOut | None = None
    related_controls: list[dict] = []


class ParamsOut(BaseModel):
    step: str
    values: dict[str, Any]
    origin: dict[str, str]
    warnings: list[dict]


class RunCreate(BaseModel):
    step: str
    params: dict[str, Any] = Field(default_factory=dict)
    languages: list[str] | None = None
    seeds: list[int] | None = None
    allow_unvalidated_judge: bool = Field(
        False, description="Usar como entrada un juez (TinyEars) que no pasó la compuerta: queda en la procedencia.")
    allow_dirty: bool = Field(
        False, description="Correr el lanzador con cambios sin commitear (--allow-dirty): guarda git_diff.patch y queda en la procedencia.")


class RunCreated(BaseModel):
    batch_id: str
    run_ids: list[str]


class RunOut(BaseModel):
    id: str
    batch_id: str
    step: str
    step_label: str
    kind: str
    queue: str | None
    model_type: str | None
    language: str | None
    seed: int | None
    params: dict[str, Any]
    inputs: dict[str, Any]
    status: Literal["queued", "running", "done", "failed", "cancelled"]
    progress: float
    message: str | None = None
    error: str | None = None
    created: str
    started: str | None = None
    finished: str | None = None
    outputs: dict[str, Any] = {}
    provenance: dict[str, Any] | None = None
    cancel_requested: bool = False
    config: str | None = None
    output_dir: str | None = None
    allow_dirty: bool = False
    judge_gate: dict[str, Any] | None = None
    unvalidated_judges: dict[str, Any] | None = None


def _422(errors: list[dict]) -> HTTPException:
    return HTTPException(status_code=422, detail=errors)


def _not_found(what: str) -> HTTPException:
    return HTTPException(status_code=404, detail=what)


# ---------------------------------------------------------------------------
# Meta, estado, pipeline
# ---------------------------------------------------------------------------


@app.get("/api/meta")
def meta() -> dict:
    """Tablas de estados, idiomas y vías (colores y nombres: una sola fuente)."""
    p = pipeline_info.load_pipeline()
    conds = {c["name"]: c for c in p.get("conditions", [])}
    langs = [{"code": c, "label": conds.get(c, {}).get("label", c), "orthography": conds.get(c, {}).get("orthography"),
              "color": LANGUAGE_COLORS[c]} for c in LANGUAGE_ORDER]
    return {"control_states": CONTROL_STATES, "run_states": RUN_STATES, "data_states": DATA_STATES, "phase_states": PHASE_STATES,
            "judge_states": JUDGE_STATES, "experiment_states": EXPERIMENT_STATES, "experiment_kinds": EXPERIMENT_KINDS,
            "report_origins": REPORT_ORIGINS, "judge_model_types": list(schema.JUDGE_MODEL_TYPES),
            "audio_kinds": [{"kind": k, "label": audio_index.KIND_LABELS[k], "sliced": k in audio_index.SLICED} for k in audio_index.KINDS],
            "languages": langs, "pathways": PATHWAYS, "title": p.get("title"), "question": p.get("question")}


@app.get("/api/status")
def status() -> dict:
    from api.worker import worker_alive

    gpu_busy = [r["id"] for r in runs.list_runs(status="running") if r.get("queue") == "gpu"]
    queued = runs.list_runs(status="queued")
    gpu = {"available": None, "name": None}
    try:
        import torch

        gpu = {"available": bool(torch.cuda.is_available()),
               "name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}
    except Exception:
        pass
    return {**data.status(), "gpu": {**gpu, "busy": bool(gpu_busy), "running": gpu_busy},
            "queue": {"queued": len(queued)}, "worker_alive": worker_alive()}


@app.get("/api/pipeline")
def pipeline() -> dict:
    return pipeline_info.pipeline_json()


@app.get("/api/steps", response_model=list[StepOut])
def steps(group: str | None = None) -> list[dict]:
    p = pipeline_info.load_pipeline()
    nodes = pipeline_info.nodes_by_id(p)
    edges = p.get("graph", {}).get("edges", [])
    out = []
    for s in schema.STEPS:
        if group and s.group != group:
            continue
        d = schema.step_dict(s)
        node = nodes.get(s.node_id)
        d["node_label"] = node.get("label") if node else None
        # qué recibe y qué entrega el nodo, según las aristas de pipeline.yaml
        d["receives"] = [{"id": e["from"], "label": nodes.get(e["from"], {}).get("label", e["from"])} for e in edges if e["to"] == s.node_id]
        d["delivers"] = [{"id": e["to"], "label": nodes.get(e["to"], {}).get("label", e["to"])} for e in edges if e["from"] == s.node_id]
        d["control"] = pipeline_info.node_control(node)
        d["related_controls"] = [{"node_id": n, "label": nodes[n].get("label"), **pipeline_info.node_control(nodes[n])}
                                 for n in s.nodes if n in nodes and pipeline_info.node_control(nodes[n])]
        out.append(d)
    return out


# ---------------------------------------------------------------------------
# Parámetros y diccionarios
# ---------------------------------------------------------------------------


@app.get("/api/params", response_model=list[ParamsOut])
def params_all() -> list[dict]:
    return [config_store.current_values(s.id) for s in schema.STEPS if s.params]


@app.get("/api/params/{step}", response_model=ParamsOut)
def params_get(step: str) -> dict:
    if step not in schema.STEPS_BY_ID:
        raise _not_found(f"Paso desconocido: {step}")
    return config_store.current_values(step)


@app.put("/api/params/{step}", response_model=ParamsOut)
def params_put(step: str, values: dict[str, Any]) -> dict:
    if step not in schema.STEPS_BY_ID:
        raise _not_found(f"Paso desconocido: {step}")
    try:
        return config_store.put_values(step, values)
    except ValueError as exc:
        raise _422(exc.args[0]) from exc


@app.get("/api/configs/{step}")
def configs_list(step: Literal["judges", "eyes", "reader"]) -> dict:
    """Configuraciones versionadas de un lanzador (configs/<paso>/*.json), con su texto y sus entradas."""
    return {"step": step, "path": f"configs/{step}/", "configs": configs.listing(step)}


# ---------------------------------------------------------------------------
# Corridas
# ---------------------------------------------------------------------------


@app.post("/api/runs", status_code=202, response_model=RunCreated)
def runs_create(body: RunCreate) -> dict:
    try:
        return runs.create(body.step, body.params, body.languages, body.seeds, body.allow_unvalidated_judge, body.allow_dirty)
    except runs.JudgeGateRunError as exc:
        raise HTTPException(status_code=409, detail=exc.errors) from exc
    except runs.RunError as exc:
        raise _422(exc.errors) from exc


@app.get("/api/runs", response_model=list[RunOut])
def runs_list(step: str | None = None, status: str | None = None, language: str | None = None) -> list[dict]:
    return runs.list_runs(step=step, status=status, language=language)


@app.get("/api/runs/{run_id}", response_model=RunOut)
def runs_get(run_id: str) -> dict:
    try:
        st = runs.get(run_id)
    except KeyError:
        st = None
    if not st:
        raise _not_found(f"No existe la corrida {run_id}")
    return st


@app.get("/api/runs/{run_id}/history")
def runs_history(run_id: str) -> dict:
    try:
        return results.history(run_id)
    except KeyError:
        raise _not_found(f"No existe la corrida {run_id}") from None


@app.get("/api/runs/{run_id}/log")
def runs_log(run_id: str, lines: int = 80) -> dict:
    if not runs.get(run_id):
        raise _not_found(f"No existe la corrida {run_id}")
    return {"log": runs.log_tail(run_id, lines)}


@app.post("/api/runs/{run_id}/cancel", response_model=RunOut)
def runs_cancel(run_id: str) -> dict:
    try:
        runs.cancel(run_id)
    except KeyError:
        raise _not_found(f"No existe la corrida {run_id}") from None
    return runs.get(run_id)


# ---------------------------------------------------------------------------
# Experimento de punta a punta (scripts/run_experiment.py → corridas/<EXP-NNN>/)
# ---------------------------------------------------------------------------


class ExperimentCreate(BaseModel):
    prueba: bool = Field(False, description="Corrida de prueba: pocas épocas, PRUEBA-NNN, no citable.")
    config: str = Field("completo", description="configs/experiment/<config>.json")
    hasta: str | None = Field(None, description="(sólo prueba) detenerse después de esta etapa")
    nota: str = Field("", max_length=300, description="Una línea que queda en el manifiesto.")


@app.get("/api/experiments")
def experiments_list() -> dict:
    """Corridas del experimento (corridas/*/manifest.json): estado, etapas, duración y paquete publicado."""
    return experiments.listing()


@app.post("/api/experiments", status_code=202, response_model=RunCreated)
def experiments_create(body: ExperimentCreate) -> dict:
    """Lanza scripts/run_experiment.py como tarea de la cola gpu. 409 si hay otra en curso o el árbol tiene cambios."""
    try:
        return experiments.launch(body.prueba, body.config, body.hasta, body.nota)
    except experiments.ExperimentConflict as exc:
        raise HTTPException(status_code=409, detail=exc.errors) from exc
    except runs.RunError as exc:
        raise _422(exc.errors) from exc


@app.get("/api/experiments/{exp_id}")
def experiments_get(exp_id: str) -> dict:
    """El manifiesto completo de una corrida."""
    try:
        return experiments.manifest(exp_id)
    except KeyError:
        raise _not_found(f"No existe la corrida {exp_id}") from None


@app.get("/api/experiments/{exp_id}/log")
def experiments_log(exp_id: str, stage: str, lines: int = Query(200, ge=1, le=5000)) -> dict:
    try:
        return experiments.log_tail(exp_id, stage, lines)
    except KeyError:
        raise _not_found(f"No existe {exp_id} / etapa {stage}") from None


# ---------------------------------------------------------------------------
# Datos: letras sueltas
# ---------------------------------------------------------------------------


@app.get("/api/letters")
def letters(lang: str = "es") -> dict:
    """Letras del idioma, imágenes por partición y el manifiesto de scripts/render_letters.py."""
    try:
        return data.letters(lang)
    except KeyError:
        raise _not_found(f"Idioma desconocido: {lang}") from None


@app.get("/api/letters/samples")
def letters_samples(lang: str, letter: str, split: Literal["train", "val", "test"] | None = None,
                    limit: int = Query(48, ge=1, le=300)) -> dict:
    try:
        return data.letter_samples(lang, letter, split, limit)
    except KeyError:
        raise _not_found(f"Idioma desconocido: {lang}") from None


@app.get("/api/letters/image")
def letters_image(file: str) -> FileResponse:
    try:
        return FileResponse(data.letter_image(file), media_type="image/png")
    except KeyError:
        raise _not_found("Imagen inexistente") from None


@app.get("/api/rules/{lang}")
def letter_rules(lang: str, split: Literal["train", "val", "test"] | None = None, q: str | None = None,
                 only_repair: bool = False, limit: int = Query(100, ge=1, le=1200), offset: int = Query(0, ge=0)) -> dict:
    """Reglas por letra y lectura por regla de cada palabra (data/lexicon/<lang>/letter_rules.json)."""
    try:
        return lexicon.rules(lang, split, q, only_repair, limit, offset)
    except KeyError:
        raise _not_found(f"Idioma desconocido: {lang}") from None


# ---------------------------------------------------------------------------
# Informes de los pasos 1–3 (test_report.json de los lanzadores)
# ---------------------------------------------------------------------------

ReportStep = Literal["judges", "eyes", "reader"]


@app.get("/api/reports/{step}")
def reports_list(step: ReportStep, lang: str | None = None, judge: Literal["phonemes", "words"] | None = None) -> dict:
    """Corridas de un paso con sus cifras de test, de runs/, experiments/ y (jueces) experiments/judges_pilot."""
    return reports.listing(step, lang, judge)


@app.get("/api/reports/{step}/detail")
def reports_detail(step: ReportStep, id: str) -> dict:  # noqa: A002 - nombre del contrato
    try:
        return reports.detail(step, id)
    except KeyError:
        raise _not_found(f"No hay informe {id}") from None


@app.get("/api/results/history")
def results_history(run: str) -> dict:
    try:
        return results.history(run)
    except KeyError:
        raise _not_found(f"No existe la corrida {run}") from None


@app.get("/api/results/transparency")
def results_transparency() -> dict:
    out = results.transparency()
    # La definición del efecto, del paper (§3.4), no del plan original
    from api import paper

    sec = paper.section("3.4")
    out["effect"] = next((b["text"] for b in paper.doc_blocks(sec) if b.get("type") == "paragraph"), None) if sec else None
    out["effect_source"] = paper.source("3.4")
    return out


@app.get("/api/results/latent")
def results_latent() -> dict:
    from api import latent

    return latent.summary()


@app.get("/api/results/latent/{lang}")
def results_latent_lang(lang: str) -> dict:
    from api import latent

    try:
        return latent.language(lang)
    except KeyError:
        raise _not_found(f"Idioma desconocido: {lang}") from None
    except FileNotFoundError:
        raise _not_found(f"Falta experiments/latent/{lang}.json: correr scripts/analyze_latent.py") from None


# ---------------------------------------------------------------------------
# El proyecto: hipótesis, método, plan y datos nuevos (de los documentos)
# ---------------------------------------------------------------------------


@app.get("/api/project/hypothesis")
def project_hypothesis() -> dict:
    """PLAN_IPA.md §0: la pregunta, H1/H2, las variantes y el efecto ortográfico."""
    return project.hypothesis()


@app.get("/api/project/process")
def project_process() -> dict:
    """El proceso de lectura con los jueces (estructura del diagrama + PLAN_IPA.md §0b)."""
    return project.process()


@app.get("/api/project/method")
def project_method() -> dict:
    return project.method()


@app.get("/api/project/plan")
def project_plan() -> dict:
    """Fases F0–F7 con su estado según lo que hay en disco, decisiones pendientes y riesgos."""
    return project.plan()


@app.get("/api/project/decisions")
def project_decisions() -> dict:
    return project.decisions()


@app.get("/api/paper")
def paper_outline() -> dict:
    """paper/paper.html en secciones (el método del proyecto)."""
    return paper.outline()


@app.get("/api/paper/html")
def paper_html() -> FileResponse:
    if not paper.PAPER.exists():
        raise _not_found("No está paper/paper.html")
    return FileResponse(paper.PAPER, media_type="text/html")


@app.get("/api/docs/{doc}")
def docs_full(doc: str) -> dict:
    """Documento entero (TESIS.md, FONEMAS.md…) en bloques, para leerlo en la app."""
    d = docs.full(doc) if doc in docs.DOCS else None
    if not d:
        raise _not_found(f"Documento desconocido: {doc}")
    return d


@app.get("/api/docs/{doc}/{key}")
def docs_section(doc: str, key: str) -> dict:
    if doc not in docs.DOCS:
        raise _not_found(f"Documento desconocido: {doc}")
    s = docs.section(doc, key)
    if not s:
        raise _not_found(f"No está la sección {key} en {doc}")
    return s


@app.get("/api/data/plan")
def data_plan() -> dict:
    """PLAN_DATOS.md: resumen, letras, audio y decisiones de datos."""
    return project.data_plan()


@app.get("/api/data/pilot")
def data_pilot() -> dict:
    """Piloto y validación de Piper (experiments/pilot_piper/)."""
    return project.pilot()


@app.get("/api/data/pilot/file")
def data_pilot_file(name: str) -> FileResponse:
    try:
        path = project.pilot_file(name)
    except KeyError:
        raise _not_found(f"No está el archivo del piloto: {name}") from None
    media = {"wav": "audio/wav", "png": "image/png", "csv": "text/csv"}[path.suffix[1:]]
    return FileResponse(path, media_type=media)


@app.get("/api/data/lexicon")
def data_lexicon() -> dict:
    """Vocabulario equiparado por idioma (data/lexicon/<lang>/vocab.tsv), o pendiente."""
    return project.lexicon()


@app.get("/api/data/lexicon/vocab")
def data_vocab(lang: str, split: str | None = None, limit: int = Query(500, ge=1, le=5000)) -> dict:
    try:
        return project.vocab(lang, split, limit)
    except KeyError:
        raise _not_found(f"No hay vocabulario para {lang} todavía") from None


@app.get("/api/data/opacity")
def data_opacity() -> dict:
    """Opacidad medida (experiments/opacity/opacity.json), o pendiente."""
    return project.opacity()


@app.get("/api/data/opacity/letters")
def data_opacity_letters(lang: str) -> dict:
    try:
        return project.opacity_letters(lang)
    except KeyError:
        raise _not_found(f"No hay opacidad por letra para {lang} todavía") from None


@app.get("/api/data/voices")
def data_voices() -> dict:
    """Audio Piper por idioma (index.tsv) y calidad de voces, o pendiente."""
    return project.voices()


# ---------------------------------------------------------------------------
# Diccionario y audio de Piper (F1 + F2)
# ---------------------------------------------------------------------------

LexKind = Literal["words", "pseudowords", "pool"]
AudioKind = Literal["words", "pseudowords", "phonemes", "pool_words", "phonemes_pool", "mswc_words", "mswc_phonemes"]
Lang = Literal["es", "fr", "en"]


@app.get("/api/lexicon/{lang}")
def lexicon_dictionary(lang: str, kind: LexKind = "words", q: str | None = None, split: str | None = None,
                       phoneme: str | None = None, limit: int = Query(60, ge=1, le=500), offset: int = Query(0, ge=0)) -> dict:
    """Diccionario: grafía, IPA, alineación letra → fonemas, partición y cantidad de audios."""
    try:
        return lexicon.dictionary(lang, kind, q, split, phoneme, limit, offset)
    except KeyError:
        raise _not_found(f"Idioma desconocido: {lang}") from None


@app.get("/api/lexicon/{lang}/entry/{unit_id}")
def lexicon_entry(lang: str, unit_id: str, kind: LexKind = "words") -> dict:
    """Una entrada con todas sus muestras por voz y variación, y sus cortes de fonema."""
    try:
        return lexicon.entry(lang, kind, unit_id)
    except KeyError:
        raise _not_found(f"No existe {unit_id} en {lang}") from None


@app.get("/api/phonemes/{lang}")
def phoneme_inventory(lang: str) -> dict:
    """Inventario de fonemas: conteos, clase, cómo se escribe cada uno, ejemplos y cortes."""
    try:
        return lexicon.inventory(lang)
    except KeyError:
        raise _not_found(f"Idioma desconocido: {lang}") from None


@app.get("/api/phonemes/{lang}/samples")
def phoneme_samples(lang: str, label: str, voice_id: str | None = None, per_voice: int = Query(4, ge=1, le=20)) -> dict:
    try:
        return lexicon.phoneme_samples(lang, label, voice_id, per_voice)
    except KeyError:
        raise _not_found(f"Idioma desconocido: {lang}") from None


def _piper_file(lang: str, kind: str, file: str):
    try:
        return lexicon.audio_path(lang, kind, file)
    except KeyError:
        raise _not_found("Audio inexistente") from None


@app.get("/api/audio/piper")
def piper_audio(lang: str, kind: AudioKind, file: str) -> FileResponse:
    return FileResponse(_piper_file(lang, kind, file), media_type="audio/wav")


@app.get("/api/audio/piper/preview")
def piper_audio_preview(lang: str, kind: AudioKind, file: str, view: Literal["waveform", "mel"] = "mel",
                        marks: bool = False) -> Response:
    """Espectrograma o forma de onda; con `marks`, los cortes de fonema de la palabra encima."""
    path = _piper_file(lang, kind, file)
    return Response(data.audio_preview_png(path, view, lexicon.word_marks(lang, kind, file) if marks else None),
                    media_type="image/png")


# ---------------------------------------------------------------------------
# Audio por idioma, tipo y voz/rol (Piper y MSWC), incluidos los cortes de MSWC
# ---------------------------------------------------------------------------


@app.get("/api/audio/summary")
def audio_summary(lang: Lang, kind: AudioKind) -> dict:
    """Filas por rol, voces de Piper o cantidad de hablantes de MSWC, y unidades de un índice."""
    return audio_index.public_summary(lang, kind)


@app.get("/api/audio/browse")
def audio_browse(lang: Lang, kind: AudioKind, role: Literal["train", "val", "test"] | None = None, voice: str | None = None,
                 unit: str | None = None, per_unit: int = Query(2, ge=1, le=50), limit: int = Query(40, ge=1, le=200)) -> dict:
    return audio_index.browse(lang, kind, role, voice, unit, per_unit, limit)


def _sample_wav(lang: str, kind: str, sample_id: str):
    try:
        return audio_index.wav_bytes(lang, kind, sample_id)
    except KeyError:
        raise _not_found("Audio inexistente") from None


@app.get("/api/audio/sample")
def audio_sample(lang: Lang, kind: AudioKind, sample_id: str) -> Response:
    """Una muestra por sample_id; los cortes de MSWC se recortan con start_ms/end_ms (±20 ms, mínimo 60 ms)."""
    wav, _, _ = _sample_wav(lang, kind, sample_id)
    return Response(wav, media_type="audio/wav")


@app.get("/api/audio/sample/preview")
def audio_sample_preview(lang: Lang, kind: AudioKind, sample_id: str, view: Literal["waveform", "mel"] = "mel") -> Response:
    wav, _, marks = _sample_wav(lang, kind, sample_id)
    return Response(data.audio_preview_png(wav, view, marks), media_type="image/png")


# ---------------------------------------------------------------------------
# Front end estático (next build con output: "export")
# ---------------------------------------------------------------------------

if WEB_OUT.exists():
    app.mount("/", StaticFiles(directory=WEB_OUT, html=True), name="web")
