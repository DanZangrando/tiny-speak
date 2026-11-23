"""Resultados de una corrida: tablas leídas de runs/<id>/ con su procedencia.

Los cálculos de vista (matriz de confusión, reporte por clase, PCA) se hacen
acá en Python, nunca en el navegador. Sin p-valores.
"""
from __future__ import annotations

import pickle
from statistics import mean, stdev

from api import data, runs, schema
from api.paths import REPO

EVAL_SPLIT_NOTE = ("Evaluado en validación, el mismo conjunto que elige el checkpoint "
                   "(problema 3 de MIGRACION.md): el test no se usa todavía.")


class NotReady(Exception):
    pass


def models(model_type: str | None = None, lang: str | None = None) -> dict:
    off = runs.official()
    out = []
    for st in runs.list_runs(model_type=model_type, language=lang):
        if st.get("kind") != "train":
            continue
        step = schema.STEPS_BY_ID[st["step"]]
        out.append({
            "run_id": st["id"], "model_type": st["model_type"], "label": step.label, "language": st["language"],
            "seed": st["seed"], "status": st["status"], "created": st["created"], "finished": st.get("finished"),
            "official": off.get(st["model_type"], {}).get(st["language"]) == st["id"],
            "summary": summary(st),
            # Sólo los jueces: estado de la compuerta y si se promovió sin pasarla
            "judge_gate": st.get("judge_gate"), "judge_override": st.get("judge_override"),
        })
    return {"runs": out, "official": off,
            "legacy": [{k: v for k, v in x.items() if k != "history"} for x in data.legacy_checkpoints(model_type, lang)]}


_N_CLASSES_CACHE: dict[tuple[str, float], int | None] = {}


def n_classes(st: dict) -> int | None:
    """Cantidad de clases que evaluó la corrida (de eval_results.pkl), para el azar = 1/clases."""
    rel = (st.get("outputs") or {}).get("eval_results")
    if not rel:
        return None
    path = REPO / rel
    try:
        key = (str(path), path.stat().st_mtime)
    except OSError:
        return None
    if key not in _N_CLASSES_CACHE:
        try:
            with path.open("rb") as fh:  # archivo propio, escrito por runner.evaluate_and_save
                ev = pickle.load(fh)
            names = (ev.get("confusion") or {}).get("class_names") or []
            _N_CLASSES_CACHE[key] = len(names) or None
        except Exception:  # noqa: BLE001 - sin clases legibles, sin azar
            _N_CLASSES_CACHE[key] = None
    return _N_CLASSES_CACHE[key]


def summary(st: dict) -> dict:
    step = schema.STEPS_BY_ID[st["step"]]
    hist = runs.history(st["id"])
    metric = step.primary_metric
    val = None
    if hist and metric:
        vals = [h.get(metric) for h in hist if h.get(metric) is not None]
        val = vals[-1] if vals else None
    k = n_classes(st)
    return {"metric": metric, "value": val, "scale": step.metric_scale, "epochs_logged": len(hist),
            "n_classes": k, "chance": (1.0 / k) if k else None}


def _load_eval(run_id: str) -> tuple[dict, dict]:
    st = runs.get(run_id)
    if not st:
        raise KeyError(run_id)
    if st.get("status") != "done":
        raise NotReady(f"La corrida {run_id} todavía no terminó ({st.get('status')}).")
    rel = (st.get("outputs") or {}).get("eval_results")
    if not rel or not (REPO / rel).exists():
        raise NotReady("La corrida no dejó eval_results.pkl (la evaluación automática falló o no corrió).")
    with (REPO / rel).open("rb") as fh:  # archivo propio, escrito por runner.evaluate_and_save
        ev = pickle.load(fh)
    return st, ev


def _provenance(st: dict) -> dict:
    return {"run_id": st["id"], "step": st["step"], "language": st.get("language"), "seed": st.get("seed"),
            "provenance": st.get("provenance"), "split": "val", "split_note": EVAL_SPLIT_NOTE}


def history(run_id: str) -> dict:
    st = runs.get(run_id)
    if not st:
        raise KeyError(run_id)
    step = schema.STEPS_BY_ID[st["step"]]
    return {"rows": runs.history(run_id), "primary_metric": step.primary_metric, "metric_scale": step.metric_scale,
            "run_id": run_id, "language": st.get("language"), "seed": st.get("seed")}


def confusion(run_id: str) -> dict:
    import numpy as np

    st, ev = _load_eval(run_id)
    c = ev.get("confusion") or {}
    names = list(c.get("class_names") or [])
    yt, yp = list(map(int, c.get("y_true") or [])), list(map(int, c.get("y_pred") or []))
    if not names or not yt:
        raise NotReady("eval_results.pkl no tiene matriz de confusión (en TinyReader el código queda después de un "
                       "continue: problema 2 de MIGRACION.md).")
    m = np.zeros((len(names), len(names)), dtype=int)
    for t, p in zip(yt, yp):
        if 0 <= t < len(names) and 0 <= p < len(names):
            m[t, p] += 1
    acc = float(np.trace(m) / m.sum()) if m.sum() else None
    return {"class_names": names, "matrix": m.tolist(), "n": int(m.sum()), "accuracy": acc,
            "chance": 1.0 / len(names), **_provenance(st)}


def report(run_id: str) -> dict:
    from sklearn.metrics import precision_recall_fscore_support

    conf = confusion(run_id)
    names = conf["class_names"]
    yt, yp = [], []
    for i, row in enumerate(conf["matrix"]):
        for j, n in enumerate(row):
            yt += [i] * n
            yp += [j] * n
    p, r, f, s = precision_recall_fscore_support(yt, yp, labels=list(range(len(names))), zero_division=0)
    rows = [{"class": names[i], "precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]), "support": int(s[i])}
            for i in range(len(names))]
    return {"rows": rows, "accuracy": conf["accuracy"], "chance": conf["chance"],
            **{k: conf[k] for k in ("run_id", "language", "seed", "provenance", "split", "split_note")}}


def latent(run_id: str) -> dict:
    import numpy as np
    from sklearn.decomposition import PCA

    st, ev = _load_eval(run_id)
    emb = np.asarray(ev.get("embeddings") or [])
    labels = list(map(int, ev.get("labels") or []))
    if emb.ndim != 2 or len(emb) < 3:
        raise NotReady("No hay embeddings suficientes en eval_results.pkl.")
    pca = PCA(n_components=2).fit(emb)
    xy = pca.transform(emb)
    names = list((ev.get("confusion") or {}).get("class_names") or [])
    pts = [{"x": float(a), "y": float(b), "label": names[l] if l < len(names) else str(l)} for (a, b), l in zip(xy, labels)]
    return {"points": pts, "explained_variance": [float(x) for x in pca.explained_variance_ratio_], **_provenance(st)}


def samples(run_id: str) -> dict:
    st, ev = _load_eval(run_id)
    return {"rows": ev.get("samples") or [], **_provenance(st)}


def transparency() -> dict:
    """Media y desvío entre semillas por paso e idioma, con el azar al lado. Sin p-valores.

    La opacidad medida (t_opacity) se lee de experiments/opacity/opacity.json si
    existe: H(P|G) por tipo, la misma que muestra /datos/vocabulario.
    """
    from api import project
    from api.pipeline_info import is_planned, node_control, nodes_by_id

    nodes = nodes_by_id()
    rows = []
    for step in schema.STEPS:
        if step.kind != "train":
            continue
        for lang in ("es", "fr", "en"):
            vals = []
            chances = set()
            for st in runs.list_runs(step=step.id, status="done", language=lang):
                s = summary(st)
                if s["value"] is not None:
                    vals.append(s["value"] / step.metric_scale)
                    if s["chance"] is not None:
                        chances.add(round(s["chance"], 6))
            rows.append({"step": step.id, "label": step.label, "language": lang, "metric": step.primary_metric,
                         "n_seeds": len(vals), "mean": mean(vals) if vals else None,
                         "sd": stdev(vals) if len(vals) > 1 else None,
                         # azar = 1/clases de eval_results.pkl; si las semillas difieren, el rango
                         "chance": min(chances) if len(chances) == 1 else None,
                         "chance_range": [min(chances), max(chances)] if len(chances) > 1 else None})
    opacity = nodes.get("t_opacity")
    transp = nodes.get("t_transp")
    return {
        "rows": rows, "split": "val", "split_note": EVAL_SPLIT_NOTE,
        "chance_note": "Azar = 1/clases evaluadas (eval_results.pkl de cada corrida); «s/d» si la corrida no dejó evaluación.",
        "opacity": {"node": opacity, "planned": bool(opacity and is_planned(opacity)),
                    "control": node_control(opacity), "values": project.opacity_values(),
                    "path": project._rel(project.OPACITY_JSON)},
        "comparison": {"node": transp, "planned": bool(transp and is_planned(transp)), "control": node_control(transp)},
    }


# ---------------------------------------------------------------------------
# Arquitectura e inferencia
# ---------------------------------------------------------------------------


def architecture(model_type: str, params: dict | None = None) -> dict:
    """Instancia el modelo con los parámetros vigentes (sin pesos) y cuenta parámetros."""
    from api import config_store

    step = schema.MODEL_TYPES.get(model_type)
    if not step:
        raise KeyError(model_type)
    vals = {**config_store.current_values(step.id)["values"], **(params or {})}
    if model_type in ("tiny_ears_phonemes", "tiny_ears_words"):
        from models import TinyEars

        m = TinyEars(num_classes=10, hidden_dim=vals["hidden_dim"], num_conv_layers=vals["num_conv_layers"],
                     num_transformer_layers=vals["num_transformer_layers"], nhead=vals["nhead"])
        note = "Con 10 clases de ejemplo: la capa final depende del inventario del idioma."
    elif model_type == "tiny_eyes":
        from models import TinyEyes

        m = TinyEyes(num_classes=10, hidden_dim=vals["hidden_dim"])
        note = "Con 10 clases de ejemplo: la capa final depende del alfabeto del idioma."
    elif model_type == "tiny_speller":
        from models import TinySpeller

        m = TinySpeller(input_dim=512, hidden_dim=vals["hidden_dim"], output_dim=256, num_layers=vals["num_layers"])
    else:
        from models import TinyReaderP2W

        m = TinyReaderP2W(input_dim=256, hidden_dim=vals["hidden_dim"], output_dim=256, num_layers=vals["num_layers"])
    if model_type in ("tiny_speller", "tiny_reader"):
        note = "Dimensiones de entrada y salida de ejemplo (256/512): en el entrenamiento las fijan TinyEyes y TinyEars."
    n = sum(p.numel() for p in m.parameters())
    nt = sum(p.numel() for p in m.parameters() if p.requires_grad)
    return {"model_type": model_type, "params": vals, "summary": str(m), "n_params": int(n), "n_trainable": int(nt),
            "note": note, "source": f"models/ ({type(m).__name__})"}


def infer(run_id: str, sample_id: str) -> dict:
    """Una muestra por un TinyEars o TinyEyes entrenado. Top-5 con sus probabilidades."""
    import torch

    st = runs.get(run_id)
    if not st or st.get("status") != "done":
        raise NotReady("Elegí una corrida terminada.")
    ck = (st.get("outputs") or {}).get("checkpoint")
    if not ck or not (REPO / ck).exists():
        raise NotReady("La corrida no tiene checkpoint en disco.")
    path = data.resolve_sample(sample_id)
    if not path.exists():
        raise NotReady("El archivo de la muestra no está en disco: falta generar los datos.")
    device = "cpu"  # la GPU puede estar ocupada por la cola
    if st["model_type"] in ("tiny_ears_phonemes", "tiny_ears_words"):
        from training.audio_module import TinyEarsLightning
        from utils.audio import load_waveform

        model = TinyEarsLightning.load_from_checkpoint(str(REPO / ck), map_location=device).eval()
        wav = load_waveform(str(path))
        with torch.no_grad():
            logits, _ = model.model(wav.unsqueeze(0))
    elif st["model_type"] == "tiny_eyes":
        from PIL import Image
        from torchvision import transforms

        from training.visual_module import TinyEyesLightning

        model = TinyEyesLightning.load_from_checkpoint(str(REPO / ck), map_location=device).eval()
        tf = transforms.Compose([transforms.Resize((64, 64)), transforms.ToTensor()])
        img = tf(Image.open(path).convert("RGB")).unsqueeze(0)
        with torch.no_grad():
            logits, _ = model.model(img)
    else:
        raise NotReady("La inferencia de una muestra está disponible para TinyEars y TinyEyes.")
    probs = torch.softmax(logits[0], dim=0)
    top = torch.topk(probs, k=min(5, len(probs)))
    names = model.class_names
    return {"run_id": run_id, "sample_id": sample_id, "chance": 1.0 / len(names),
            "top": [{"class": names[i], "p": float(p)} for p, i in zip(top.values.tolist(), top.indices.tolist())]}


def read_word(word: str, lang: str) -> dict:
    """Recorrido de lectura: la segmentación es la que usa TinyReaderLightning._get_word_images."""
    from api import config_store
    from utils.graphemes import get_language_letters, tokenize_graphemes

    cfg = config_store.load()
    visual = cfg.get("visual_dataset", {}).get("generated_images", {}) or {}
    allowed = set(get_language_letters(lang))
    available = [g for g in visual.keys() if g.lower() in allowed]
    tokens = tokenize_graphemes(word.lower(), available)
    steps = []
    for t in tokens:
        entries = visual.get(t) or visual.get(t.lower()) or []
        on_disk = [i for i, e in enumerate(entries) if (REPO / e.get("file_path", "")).is_file()]
        steps.append({"grapheme": t, "images_listed": len(entries), "images_on_disk": len(on_disk),
                      "sample_id": f"img|{t}|{on_disk[0]}" if on_disk else None, "in_inventory": t in allowed})
    off = runs.official()
    return {
        "word": word, "language": lang, "graphemes": steps,
        "segmentation_source": "utils/graphemes.tokenize_graphemes (greedy, el más largo primero) sobre los grafemas con imágenes del idioma",
        "models": {mt: off.get(mt, {}).get(lang) for mt in ("tiny_eyes", "tiny_speller", "tiny_reader", "tiny_ears_words")},
        "model_stage": "pendiente: requiere corridas oficiales de TinyEyes, TinySpeller, TinyReader y TinyEars-palabras; "
                       "la inferencia de punta a punta no está implementada en esta entrega.",
    }
