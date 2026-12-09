"""Resultados para la app: historial de una corrida de la app y la comparación entre idiomas.

Las tablas de cada paso salen de los informes de test que escriben los lanzadores
(api/reports.py). Acá sólo se juntan con la opacidad medida y con el estado de los
nodos de pipeline.yaml. Sin p-valores.
"""
from __future__ import annotations

from api import reports, runs, schema
from api.paths import REPO


def history(run_id: str) -> dict:
    """Historial por época de una corrida de la app: el history.jsonl del lanzador (o el del doble)."""
    st = runs.get(run_id)
    if not st:
        raise KeyError(run_id)
    step = schema.STEPS_BY_ID.get(st["step"])
    rows = runs.history(run_id)
    source = f"runs/{run_id}/history.jsonl"
    out_dir = (st.get("outputs") or {}).get("dir") or st.get("output_dir")
    if not rows and out_dir and (REPO / out_dir / "history.jsonl").exists():
        rows = reports._history(REPO / out_dir)
        source = f"{out_dir}/history.jsonl"
    return {"rows": rows, "primary_metric": step.primary_metric if step else None, "metric_scale": 1.0,
            "run_id": run_id, "language": st.get("language"), "seed": st.get("seed"), "source": source,
            "split_note": "Historial de entrenamiento y validación por época; las cifras finales son de test (test_report.json)."}


def transparency() -> dict:
    """Media y desvío entre semillas por paso, configuración e idioma, con el azar al lado.

    La opacidad medida (t_opacity) se lee de experiments/opacity/opacity.json si existe.
    El efecto ortográfico (t_transp) no se calcula acá: se lee el summary.json que escribe
    scripts/analyze_transparency.py en la carpeta activa (la corrida, o el repo en exploración).
    """
    from api import project
    from api.pipeline_info import is_planned, node_control, nodes_by_id

    nodes = nodes_by_id()
    opacity = nodes.get("t_opacity")
    transp = nodes.get("t_transp")
    return {
        **reports.comparison(),
        "opacity": {"node": opacity, "planned": bool(opacity and is_planned(opacity)),
                    "control": node_control(opacity), "values": project.opacity_values(),
                    "path": project._rel(project.OPACITY_JSON)},
        "comparison": {"node": transp, "planned": bool(transp and is_planned(transp)), "control": node_control(transp)},
        "effect_summary": effect_summary(),
    }


def effect_summary() -> dict | None:
    """Efecto ortográfico (lectura − oráculo, IC 95 % bootstrap) y épocas hasta el criterio, tal como
    los escribió scripts/analyze_transparency.py. None si no está."""
    import json

    import workspace

    path = workspace.records_root() / "transparency" / "summary.json"
    if not path.exists():
        return None
    d = json.loads(path.read_text(encoding="utf8"))
    rel = path.relative_to(REPO) if path.is_relative_to(REPO) else path.name
    return {"effect": d.get("effect"), "accuracy": d.get("accuracy"), "epochs_to_criterion": d.get("epochs_to_criterion"),
            "bootstrap_B": d.get("bootstrap_B"), "commit": d.get("commit"), "created": d.get("created"),
            "experiment": workspace.experiment_id(),
            "source": str(rel)}
