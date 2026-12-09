"""Informes de los pasos 1–3 tal como los escriben los lanzadores del repo, como tablas.

- Jueces: runs/judges/<cfg>/<lang>/s<seed>/ y su copia citable experiments/judges/…, con
  test_report.json, judge_gate.json, centroids.json, history.jsonl y run.json. Los informes
  piloto de experiments/judges_pilot/<dir>/ se leen como historia, sólo lectura.
- TinyEyes y TinyReader: runs/<eyes|reader>/<cfg>/<lang>/s<seed>/test_report.json (+ experiments/…).

Todas las cifras de estos informes son de test (voces, hablantes, fuentes o palabras nunca
vistas); el checkpoint se eligió en validación. Acá no se calcula nada que no esté en el
informe, salvo media y desvío entre semillas para la comparación. Sin p-valores.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from statistics import mean, stdev

from api.paths import REPO
from api.states import LANGUAGE_ORDER

# Raíz desde la que se leen runs/ y experiments/: el repo, o corridas/<EXP-NNN>/ si TINYSPEAK_WORKSPACE
# la elige (workspace.py). Los tests la cambian.
from workspace import base as _workspace_base  # noqa: E402

BASE = _workspace_base()

STEPS = ("judges", "eyes", "reader")
PILOT_DIR = "judges_pilot"
SPLIT_NOTE = ("Evaluado en test: voces y hablantes, fuentes o palabras que el modelo nunca vio. "
              "El checkpoint se eligió en validación; el test se usa una sola vez, al final.")
_ID = re.compile(r"^(runs|experiments)/(judges|eyes|reader)/[A-Za-z0-9_.-]+/[a-z]{2}/s\d+$"
                 r"|^experiments/judges_pilot/[A-Za-z0-9_.-]+$")


def _read(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _history(d: Path) -> list[dict]:
    p = d / "history.jsonl"
    if not p.exists():
        return []
    rows = []
    for line in p.read_text(encoding="utf-8").splitlines():
        try:
            rows.append(json.loads(line))
        except ValueError:
            continue
    return rows


def _rel(p: Path) -> str:
    try:
        return str(p.relative_to(BASE))
    except ValueError:
        return p.name


# ---------------------------------------------------------------------------
# Descubrimiento
# ---------------------------------------------------------------------------


def _found(step: str) -> list[dict]:
    """[{id, cfg, lang, seed, dirs: [Path], origin}] de un paso, sin duplicar runs/ y experiments/."""
    by_key: dict[tuple, dict] = {}
    for origin in ("runs", "experiments"):
        root = BASE / origin / step
        if not root.exists():
            continue
        for rep in sorted(root.glob("*/*/s*/test_report.json")):
            d = rep.parent
            cfg, lang, seed = d.parent.parent.name, d.parent.name, d.name[1:]
            if not seed.isdigit():
                continue
            key = (cfg, lang, int(seed))
            e = by_key.setdefault(key, {"cfg": cfg, "lang": lang, "seed": int(seed), "dirs": [], "origin": origin})
            e["dirs"].append(d)
    out = []
    for e in by_key.values():
        e["id"] = _rel(e["dirs"][0])
        out.append(e)
    if step == "judges":
        root = BASE / "experiments" / PILOT_DIR
        for rep in sorted(root.glob("*/test_report.json")) if root.exists() else []:
            d = rep.parent
            out.append({"cfg": d.name, "lang": None, "seed": None, "dirs": [d], "origin": "piloto", "id": _rel(d)})
    order = {c: i for i, c in enumerate(LANGUAGE_ORDER)}
    out.sort(key=lambda e: (e["origin"] == "piloto", e["cfg"], order.get(e["lang"] or "", 9), e["seed"] or 0, e["id"]))
    return out


def _dir_of(report_id: str) -> Path:
    if not _ID.match(report_id or "") or ".." in report_id:
        raise KeyError(report_id)
    d = BASE / report_id
    if not (d / "test_report.json").is_file():
        raise KeyError(report_id)
    return d


def _sibling(e: dict, name: str) -> Path | None:
    """Un archivo de la corrida en cualquiera de sus copias (runs/ primero)."""
    for d in e["dirs"]:
        if (d / name).exists():
            return d / name
    return None


def _prov(rep: dict) -> dict:
    p = rep.get("provenance") if isinstance(rep.get("provenance"), dict) else {}
    return {"commit": p.get("commit", rep.get("commit")), "dirty": p.get("dirty", rep.get("dirty")),
            "started": p.get("started"), "created": rep.get("created"), "gpu": p.get("gpu"), "host": None,
            "diff_file": p.get("diff_file")}


# ---------------------------------------------------------------------------
# Compuerta
# ---------------------------------------------------------------------------


def gate_from(raw: dict | None, where: str | None) -> dict:
    """Estado de la compuerta a partir de judge_gate.json (o del bloque gate del informe)."""
    if not isinstance(raw, dict) or "passed" not in raw:
        return {"found": False, "path": where, "passed": False, "state": "sin validar",
                "reason": f"No hay judge_gate.json{f' en {where}' if where else ''}: el juez no se validó en voces no vistas."}
    passed = raw.get("passed") is True
    g = {k: raw.get(k) for k in ("metric", "value", "threshold", "split", "threshold_source")}
    reasons = raw.get("reasons") if isinstance(raw.get("reasons"), list) else []
    reason = None if passed else (
        f"No pasó la compuerta: {g['metric']} = {g['value']:.4f} con umbral {g['threshold']} en {g['split']}"
        if isinstance(g["value"], (int, float)) else "No pasó la compuerta") + (f" ({'; '.join(reasons)})" if reasons else "") + "."
    return {"found": True, "path": where, "passed": passed, "state": "validado" if passed else "no paso", **g,
            "reasons": reasons, "reason": reason}


def gate_at(rel_dir: str) -> dict:
    """Compuerta del juez de una carpeta (relativa al repo), p. ej. la que nombra una configuración."""
    d = BASE / rel_dir
    p = d / "judge_gate.json"
    if p.exists():
        return gate_from(_read(p), _rel(p))
    rep = _read(d / "test_report.json")
    if isinstance(rep, dict) and isinstance(rep.get("gate"), dict):
        return gate_from(rep["gate"], _rel(d / "test_report.json"))
    return gate_from(None, rel_dir)


# ---------------------------------------------------------------------------
# Resúmenes por paso
# ---------------------------------------------------------------------------

CENTROID_KEYS = ("centroid_self_accuracy", "separation_ratio", "nearest_centroid_test_accuracy",
                 "classifier_test_accuracy", "min_examples_per_class", "n_train_examples")


def _judge_row(e: dict, rep: dict) -> dict:
    gate_file = _sibling(e, "judge_gate.json")
    gate = gate_from(_read(gate_file), _rel(gate_file)) if gate_file else gate_from(rep.get("gate"), "test_report.json → gate")
    cj = _sibling(e, "centroids.json")
    cent = _read(cj) if cj else None
    data = rep.get("data") if isinstance(rep.get("data"), dict) else {}
    lang = e["lang"] or rep.get("language")
    return {
        "id": e["id"], "origin": e["origin"], "read_only": e["origin"] == "piloto", "cfg": e["cfg"],
        "judge": rep.get("judge"), "language": lang, "seed": e["seed"] if e["seed"] is not None else rep.get("seed"),
        "split": rep.get("split", "test"), "n": rep.get("n"), "n_classes": data.get("n_classes"),
        "kappa": rep.get("kappa"), "accuracy": rep.get("accuracy"), "balanced_accuracy": rep.get("balanced_accuracy"),
        "chance": rep.get("chance"), "per_source": rep.get("per_source"),
        "test_voices": (data.get("voices") or {}).get("test"),
        "gate": gate,
        "centroids": {k: cent.get(k) for k in CENTROID_KEYS} | {"path": _rel(cj)} if isinstance(cent, dict) else None,
        "has_checkpoint": any((d / "best_model.ckpt").exists() for d in e["dirs"]),
        "has_centroids_pt": any((d / "centroids.pt").exists() for d in e["dirs"]),
        "locations": [_rel(d) for d in e["dirs"]],
        "provenance": _prov(rep),
    }


def _eyes_row(e: dict, rep: dict) -> dict:
    t, v = rep.get("test") or {}, rep.get("val") or {}
    cfg = rep.get("config") or {}
    return {
        "id": e["id"], "origin": e["origin"], "cfg": e["cfg"], "language": e["lang"], "seed": e["seed"], "split": "test",
        "letter_accuracy": t.get("letter_accuracy"), "balanced_letter_accuracy": t.get("balanced_letter_accuracy"),
        "n_images": t.get("n_images"), "worst_letters": t.get("worst_letters"), "mse": t.get("mse"),
        "val_letter_accuracy": v.get("letter_accuracy"),
        "phoneme_judge": cfg.get("phoneme_judge"), "has_imagined": any((d / "imagined.pt").exists() for d in e["dirs"]),
        "locations": [_rel(d) for d in e["dirs"]], "provenance": _prov(rep),
    }


def _reader_row(e: dict, rep: dict) -> dict:
    t, v = rep.get("test") or {}, rep.get("val") or {}
    cfg = rep.get("config") or {}
    metric = "judge_acc" if t.get("judge_acc") is not None else "nearest_acc"
    return {
        "id": e["id"], "origin": e["origin"], "cfg": e["cfg"], "language": e["lang"], "seed": e["seed"], "split": "test",
        "input": rep.get("input"), "target": rep.get("target"), "ce": rep.get("ce"), "best_epoch": rep.get("best_epoch"),
        "select": rep.get("select"), "metric": metric,
        "test": {k: t.get(k) for k in ("judge_acc", "nearest_acc", "chance", "mse")},
        "val": {k: v.get(k) for k in ("judge_acc", "nearest_acc", "chance", "mse")},
        "n_words_test": len(t.get("per_word") or []),
        "phoneme_judge": cfg.get("phoneme_judge"), "word_judge": cfg.get("word_judge"), "eyes": cfg.get("eyes"),
        "locations": [_rel(d) for d in e["dirs"]], "provenance": _prov(rep),
    }


ROW = {"judges": _judge_row, "eyes": _eyes_row, "reader": _reader_row}


def listing(step: str, lang: str | None = None, judge: str | None = None) -> dict:
    if step not in STEPS:
        raise KeyError(step)
    rows = []
    for e in _found(step):
        rep = _read(e["dirs"][0] / "test_report.json")
        if not isinstance(rep, dict):
            continue
        r = ROW[step](e, rep)
        if lang and r.get("language") != lang:
            continue
        if judge and r.get("judge") != judge:
            continue
        rows.append(r)
    return {"step": step, "rows": rows, "split": "test", "split_note": SPLIT_NOTE,
            "roots": [f"runs/{step}", f"experiments/{step}"] + ([f"experiments/{PILOT_DIR} (piloto, sólo lectura)"] if step == "judges" else [])}


def detail(step: str, report_id: str) -> dict:
    """Informe completo de una corrida, con sus archivos hermanos y su historial por época."""
    if step not in STEPS:
        raise KeyError(step)
    d = _dir_of(report_id)
    if not (report_id.split("/")[1] == step or (step == "judges" and report_id.split("/")[1] == PILOT_DIR)):
        raise KeyError(report_id)
    e = next((x for x in _found(step) if x["id"] == report_id or d in x["dirs"]), None)
    if e is None:
        raise KeyError(report_id)
    rep = _read(d / "test_report.json") or {}
    out = {"summary": ROW[step](e, rep), "report": rep, "history": _history(d) or _history(e["dirs"][-1]),
           "run": _read(_sibling(e, "run.json")) if _sibling(e, "run.json") else None,
           "split": "test", "split_note": SPLIT_NOTE, "path": _rel(d / "test_report.json")}
    if step == "judges":
        cj = _sibling(e, "centroids.json")
        out["centroids"] = _read(cj) if cj else None
        gj = _sibling(e, "judge_gate.json")
        out["gate_raw"] = _read(gj) if gj else rep.get("gate")
    return out


# ---------------------------------------------------------------------------
# Comparación entre idiomas: media y desvío entre semillas, al lado del azar
# ---------------------------------------------------------------------------


def _agg(vals: list[float]) -> dict:
    vals = [v for v in vals if isinstance(v, (int, float))]
    return {"n_seeds": len(vals), "mean": mean(vals) if vals else None, "sd": stdev(vals) if len(vals) > 1 else None,
            "values": vals}


def experiment_configs() -> dict[str, set[str]]:
    """Las configuraciones que corre el experimento (configs/experiment/completo.json): las de
    exploración que no entran (p. ej. el aumento de datos de los jueces) no van a la comparación."""
    cfg = json.loads((REPO / "configs" / "experiment" / "completo.json").read_text(encoding="utf8"))
    used: dict[str, set[str]] = {"judges": set(), "eyes": set(), "reader": set()}
    for st in cfg.get("stages", []):
        cmd = [c for c in st.get("cmd", []) if not c.startswith("{")]
        args = [c for c in cmd[1:] if not c.startswith("-")]
        if cmd and cmd[0].endswith("run_judge.py") and args:
            used["judges"].add(args[0])
        elif cmd and cmd[0].endswith("run_step.py") and len(args) > 1 and args[0] in used:
            used[args[0]].update(a for a in args[1:] if not a.isdigit() and a not in ("es", "fr", "en"))
    return used


def comparison() -> dict:
    """Por paso, configuración e idioma: media ± sd entre semillas de la métrica de test. Sin p-valores."""
    out = []
    used = experiment_configs()
    judges = [r for r in listing("judges")["rows"] if r["origin"] != "piloto" and r["cfg"] in used["judges"]]
    # La semilla 1 del juez de palabras es el juez independiente (otro modelo, no una réplica): va aparte
    groups = {}
    for r in judges:
        key = (r["cfg"], "independiente" if r["judge"] == "words" and r.get("seed") == 1 else "")
        groups.setdefault(key, []).append(r)
    for (cfg, role) in sorted(groups):
        rs = groups[(cfg, role)]
        metric = "kappa" if rs[0]["judge"] == "phonemes" else "accuracy"
        label = f"Juez · {cfg} · juez independiente (semilla 1)" if role else f"Juez · {cfg}"
        out.append({"step": "judges", "cfg": cfg + (" · independiente" if role else ""), "label": label, "metric": metric,
                    "langs": {l: {**_agg([r[metric] for r in rs if r["language"] == l]),
                                  "chance": next((r["chance"] for r in rs if r["language"] == l), None)} for l in LANGUAGE_ORDER}})
    eyes = [r for r in listing("eyes")["rows"] if r["cfg"] in used["eyes"]]
    for cfg in sorted({r["cfg"] for r in eyes}):
        rs = [r for r in eyes if r["cfg"] == cfg]
        out.append({"step": "eyes", "cfg": cfg, "label": f"TinyEyes · {cfg}", "metric": "letter_accuracy",
                    "langs": {l: {**_agg([r["letter_accuracy"] for r in rs if r["language"] == l]), "chance": None}
                              for l in LANGUAGE_ORDER}})
    reader = [r for r in listing("reader")["rows"] if r["cfg"] in used["reader"]]
    for cfg in sorted({r["cfg"] for r in reader}):
        rs = [r for r in reader if r["cfg"] == cfg]
        metric = rs[0]["metric"]
        out.append({"step": "reader", "cfg": cfg, "label": f"TinyReader · {cfg}", "metric": metric,
                    "input": rs[0]["input"], "target": rs[0]["target"],
                    "langs": {l: {**_agg([r["test"][metric] for r in rs if r["language"] == l]),
                                  "chance": next((r["test"]["chance"] for r in rs if r["language"] == l), None)}
                              for l in LANGUAGE_ORDER}})
    return {"rows": out, "split": "test", "split_note": SPLIT_NOTE,
            "replicate": "Media ± desvío entre semillas de entrenamiento (la unidad de réplica), no entre ejemplos. Sin p-valores.",
            "chance_note": "Azar = 1/clases del juez (jueces) o 1/200 palabras candidatas de test (TinyReader), leído del informe."}
