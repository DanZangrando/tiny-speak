"""pipeline.yaml y MIGRACION.md como datos para la app."""
from __future__ import annotations

import re
from collections import defaultdict

import yaml

from api.paths import MIGRACION_MD, PIPELINE_YAML
from api.states import control_state


def load_pipeline() -> dict:
    with PIPELINE_YAML.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def nodes_by_id(p: dict | None = None) -> dict[str, dict]:
    p = load_pipeline() if p is None else p
    return {n["id"]: n for n in p.get("graph", {}).get("nodes", [])}


def is_planned(node: dict) -> bool:
    return str(node.get("label", "")).upper().startswith("PLANIFICADO")


def node_control(node: dict | None) -> dict | None:
    if not node:
        return None
    ctl = node.get("control")
    if not ctl:
        return None
    status = "planificado" if is_planned(node) else ctl.get("status")
    return {**control_state(status), "status_raw": ctl.get("status"), "detail": ctl.get("detail", "")}


def _layers(nodes: list[dict], edges: list[dict]) -> dict[str, int]:
    """Capa = camino más largo desde una entrada (para dibujar el grafo en orden)."""
    preds = defaultdict(list)
    for e in edges:
        preds[e["to"]].append(e["from"])
    memo: dict[str, int] = {}

    def depth(n: str, seen: frozenset = frozenset()) -> int:
        if n in memo:
            return memo[n]
        if n in seen:
            return 0
        d = 0 if not preds[n] else 1 + max(depth(p, seen | {n}) for p in preds[n])
        memo[n] = d
        return d

    return {n["id"]: depth(n["id"]) for n in nodes}


def pipeline_json() -> dict:
    p = load_pipeline()
    graph = p.get("graph", {})
    nodes = graph.get("nodes", [])
    edges = graph.get("edges", [])
    layers = _layers(nodes, edges)
    labels = {n["id"]: n.get("label", n["id"]) for n in nodes}
    out_nodes = []
    for n in nodes:
        out_nodes.append({
            **n,
            "planned": is_planned(n),
            "layer": layers.get(n["id"], 0),
            "receives": [{"id": e["from"], "label": labels.get(e["from"], e["from"])} for e in edges if e["to"] == n["id"]],
            "delivers": [{"id": e["to"], "label": labels.get(e["to"], e["to"])} for e in edges if e["from"] == n["id"]],
            "control_state": node_control(n),
        })
    out_nodes.sort(key=lambda n: (n["layer"], nodes.index(next(x for x in nodes if x["id"] == n["id"]))))
    return {**{k: v for k, v in p.items() if k != "graph"}, "nodes": out_nodes, "edges": edges, "migracion": migracion_sections()}


def migracion_sections() -> dict:
    """Problemas detectados, hipótesis y preguntas abiertas de MIGRACION.md."""
    if not MIGRACION_MD.exists():
        return {}
    text = MIGRACION_MD.read_text(encoding="utf-8")
    sections: dict[str, str] = {}
    current = None
    for line in text.splitlines():
        m = re.match(r"^##\s+(.*)", line)
        if m:
            current = m.group(1).strip()
            sections[current] = ""
        elif current:
            sections[current] += line + "\n"

    def find(prefix: str) -> str:
        for k, v in sections.items():
            if k.lower().startswith(prefix):
                return v
        return ""

    def items(body: str) -> list[dict]:
        out = []
        sub = ""
        for line in body.splitlines():
            if line.strip().endswith(":") and not re.match(r"^\s*(\d+\.|-)", line):
                sub = line.strip().rstrip(":")
            m = re.match(r"^(\d+)\.\s+(.*)", line)
            if m:
                txt = m.group(2).strip()
                resolved = "~~" in txt or "(arreglado" in txt.lower()
                out.append({"n": int(m.group(1)), "text": txt.replace("~~", ""), "group": sub, "resolved": resolved})
        return out

    hyp_key = next((k for k in sections if k.lower().startswith("hipótesis")), None)
    return {
        "issues": items(find("problemas detectados")),
        "questions": items(find("preguntas abiertas")),
        "hypothesis": {"title": hyp_key, "text": sections.get(hyp_key, "").strip()} if hyp_key else None,
    }
