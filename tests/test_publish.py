"""Paquete de resultados (scripts/publish_results.py), su clave y la página Experimento de la API.

Todo sobre un workspace falso en tmp_path: sin cómputo, sin torch, sin tocar corridas/ ni web/ del repo.
La publicación corre en su propio proceso (como la llama scripts/run_experiment.py), porque la API
lee la carpeta de la corrida al importarse.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from api.package_key import package_file, package_key
from tests.test_api import _eyes, _judge, _reader, _write

ROOT = Path(__file__).resolve().parents[1]
VECTORS = json.loads((ROOT / "tests" / "fixtures" / "package_keys.json").read_text(encoding="utf8"))["vectors"]
STAGES = ["reglas", "jueces_palabras", "tinyreader", "espacios", "paquete"]


# ---------------------------------------------------------------------------
# Clave: la misma en Python y en TypeScript
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("v", VECTORS, ids=[v["input"] for v in VECTORS])
def test_clave_python_vectores(v):
    assert package_key(v["input"]) == v["key"]
    assert package_file(v["key"]) == v["file"]


def test_clave_typescript_igual_que_python():
    node = shutil.which("node")
    if not node:
        pytest.skip("sin Node: la paridad con TypeScript se prueba con `npm run test:keys`")
    r = subprocess.run([node, "scripts/check-package-keys.mts"], cwd=ROOT / "web", capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stdout + r.stderr
    assert f"{len(VECTORS)}/{len(VECTORS)}" in r.stdout


def test_clave_rechaza_rutas_fuera_de_la_api():
    with pytest.raises(ValueError):
        package_key("/paquete/index.json")


def test_archivo_de_clave_sirve_en_windows():
    for v in VECTORS:
        assert not set(v["file"]) & set('<>:"/\\|?*'), v["file"]


# ---------------------------------------------------------------------------
# Workspace falso
# ---------------------------------------------------------------------------


def _manifest(exp_id, status="completa", kind="experimento", stage_status=None, pid=None):
    stage_status = stage_status or {}
    stages = []
    for i, s in enumerate(STAGES):
        st = stage_status.get(s, "hecha" if status == "completa" else "pendiente")
        rec = {"id": s, "label": f"Etapa {s}", "status": st, "log": f"logs/{s}.log"}
        if st == "hecha":
            rec.update(started=f"2026-12-08T10:0{i}:00", finished=f"2026-12-08T10:0{i}:30", seconds=30, returncode=0)
        stages.append(rec)
    return {"id": exp_id, "kind": kind, "citable": kind == "experimento", "status": status, "pid": pid, "note": "falsa",
            "config": {"name": "completo", "file": "configs/experiment/completo.json", "sha256": "0" * 64, "content": {}},
            "git": {"commit": "abc1234def", "branch": "x", "dirty": False, "status": []},
            "started": "2026-12-08T10:00:00", "finished": "2026-12-08T10:09:00" if status == "completa" else None,
            "host": {"node": "pc", "python": "3.14", "gpu": None}, "inputs": {}, "step_configs": {}, "stages": stages}


def make_ws(corridas: Path, exp_id="EXP-001", **kw) -> Path:
    ws = corridas / exp_id
    (ws / "logs").mkdir(parents=True)
    _write(ws / "manifest.json", _manifest(exp_id, **kw))
    for s in STAGES:
        (ws / "logs" / f"{s}.log").write_text(f"$ python scripts/{s}.py {ws}/runs\nlisto\n", encoding="utf8")
    _judge(ws, "words_eq3", "es", passed=True, origin="experiments")
    _eyes(ws, "rule", "es", origin="experiments")
    _reader(ws, "lectura", "es", origin="experiments")
    (ws / "runs" / "judges" / "words_eq3" / "es" / "s0").mkdir(parents=True)
    (ws / "runs" / "judges" / "words_eq3" / "es" / "s0" / "best_model.ckpt").write_bytes(b"pesos")
    # una figura y el resumen de espacios latentes (sin los .json por idioma: quedan «sin datos»)
    fig = ws / "experiments" / "latent" / "latent_fonemas.png"
    fig.parent.mkdir(parents=True, exist_ok=True)
    fig.write_bytes(b"\x89PNG\r\n\x1a\nfalsa")
    # el resumen real del repo (la página lo dibuja entero), con una ruta de esta carpeta que se tiene que limpiar
    real = ROOT / "experiments" / "latent" / "summary.json"
    summary = json.loads(real.read_text(encoding="utf8")) if real.is_file() else {"langs": ["es"]}
    _write(ws / "experiments" / "latent" / "summary.json", {**summary, "ruta": f"{ws}/experiments/latent"})
    return ws


def publish(ws: Path, tmp_path: Path, *extra, in_run: bool = True) -> subprocess.CompletedProcess:
    """Por defecto como la etapa «paquete» de la corrida (run_experiment.py pone TINYSPEAK_EXPERIMENT_ID);
    con in_run=False, una republicación posterior."""
    visor = tmp_path / "visor"
    visor.mkdir(exist_ok=True)
    if not (visor / "index.html").exists():  # un visor mínimo, salvo que el test traiga el de verdad
        (visor / "index.html").write_text("<html></html>", encoding="utf8")
    env = {k: v for k, v in os.environ.items() if not k.startswith("TINYSPEAK_")}
    env["TINYSPEAK_WORKSPACE"] = str(ws)
    if in_run:
        env["TINYSPEAK_EXPERIMENT_ID"] = ws.name
    return subprocess.run([sys.executable, "scripts/publish_results.py", "--web", str(tmp_path / "web"), "--visor", str(visor), *extra],
                          cwd=ROOT, env=env, capture_output=True, text=True, timeout=120)


@pytest.fixture()
def corridas(tmp_path):
    d = tmp_path / "corridas"
    d.mkdir()
    return d


# ---------------------------------------------------------------------------
# Publicación
# ---------------------------------------------------------------------------


def test_publica_un_experimento_completo(corridas, tmp_path):
    ws = make_ws(corridas)
    r = publish(ws, tmp_path)
    assert r.returncode == 0, r.stderr
    pkg = ws / "paquete"
    man = json.loads((pkg / "manifest.json").read_text(encoding="utf8"))
    assert man["id"] == "EXP-001" and man["citable"] and man["status_publicado"] == "completa"
    assert "imágenes son para mirar" in man["aviso"] and "cifras salen de las tablas" in man["aviso"]
    assert man["published"] and man["experiment"]["git"]["commit"] == "abc1234def"
    assert "pid" not in man["experiment"]
    assert man["publicacion"]["torch_importado"] is False
    assert man["pesos"] == {"runs/judges/words_eq3/es/s0/best_model.ckpt": hashlib.sha256(b"pesos").hexdigest()}
    # cada archivo publicado con su huella
    for rel, info in man["files"].items():
        assert hashlib.sha256((pkg / rel).read_bytes()).hexdigest() == info["sha256"], rel
    assert "manifest.json" not in man["files"]
    # las consultas de las páginas, con la clave compartida
    q = man["consultas"]
    for path in ("/api/meta", "/api/steps", "/api/results/transparency", "/api/results/latent", "/api/reports/reader",
                 "/api/reports/judges?judge=words", "/api/paper", "/api/docs/tesis", "/api/pipeline", "/api/project/plan"):
        key = package_key(path)
        assert q[key]["status"] == 200, path
        assert (pkg / q[key]["file"]).name == package_file(key)
    reader = json.loads((pkg / "api" / package_file(package_key("/api/reports/reader"))).read_text(encoding="utf8"))
    rid = reader["rows"][0]["id"]
    detail = package_key(f"/api/reports/reader/detail?id={rid}")
    assert q[detail]["status"] == 200
    # logs de cada etapa, con la misma consulta que la página Experimento
    log_key = package_key("/api/experiments/EXP-001/log?stage=tinyreader&lines=200")
    assert q[log_key]["status"] == 200
    # lo que falta queda dicho
    assert any(m["key"] == "results/latent/es" for m in man["faltan"])
    # figuras y paper
    assert man["figuras"] == ["experiments/latent/latent_fonemas.png"]
    assert (pkg / "experiments" / "latent" / "latent_fonemas.png").is_file()
    assert (pkg / "paper" / "paper.html").is_file()
    # sin rutas de esta PC
    for p in pkg.rglob("*.json"):
        assert str(tmp_path) not in p.read_text(encoding="utf8"), p.name
    assert man["publicacion"]["rutas_absolutas"] == {}
    # copias: web y visor, con su índice
    for dest in (tmp_path / "web", tmp_path / "visor" / "paquete"):
        idx = json.loads((dest / "index.json").read_text(encoding="utf8"))
        assert idx["default"] == "EXP-001" and idx["runs"][0]["commit"] == "abc1234def"
        assert (dest / "EXP-001" / "manifest.json").is_file()
        assert not (dest / "index-pruebas.json").exists()


def test_el_indice_elige_la_ultima_citable(corridas, tmp_path):
    for i in (1, 2):
        assert publish(make_ws(corridas, f"EXP-00{i}"), tmp_path).returncode == 0
    assert publish(make_ws(corridas, "PRUEBA-001", kind="prueba", status="parcial (prueba)"), tmp_path).returncode == 0
    idx = json.loads((tmp_path / "web" / "index.json").read_text(encoding="utf8"))
    assert [r["id"] for r in idx["runs"]] == ["EXP-002", "EXP-001"] and idx["default"] == "EXP-002"
    pruebas = json.loads((tmp_path / "web" / "index-pruebas.json").read_text(encoding="utf8"))
    assert [r["id"] for r in pruebas["runs"]] == ["PRUEBA-001"] and pruebas["runs"][0]["citable"] is False
    # volver a publicar reemplaza la entrada, no la duplica
    assert publish(corridas / "EXP-001", tmp_path).returncode == 0
    idx = json.loads((tmp_path / "web" / "index.json").read_text(encoding="utf8"))
    assert [r["id"] for r in idx["runs"]] == ["EXP-002", "EXP-001"]


def test_no_publica_un_experimento_fallido(corridas, tmp_path):
    ws = make_ws(corridas, status="fallida", stage_status={"reglas": "hecha", "jueces_palabras": "fallida"})
    r = publish(ws, tmp_path)
    assert r.returncode != 0 and "No se publica" in r.stderr
    assert not (ws / "paquete").exists() and not (tmp_path / "web").exists()


def test_publica_desde_su_ultima_etapa(corridas, tmp_path):
    """run_experiment.py llama a publish_results.py como última etapa: la corrida todavía dice en_curso."""
    stage_status = {s: "hecha" for s in STAGES[:-1]} | {"paquete": "en_curso"}
    ws = make_ws(corridas, status="en_curso", stage_status=stage_status, pid=os.getpid())
    r = publish(ws, tmp_path)
    assert r.returncode == 0, r.stderr
    man = json.loads((ws / "paquete" / "manifest.json").read_text(encoding="utf8"))
    assert man["status_publicado"] == "completa" and man["finished"] == "2026-12-08T10:03:30"
    assert man["experiment"]["stages"][-1]["status"] == "esta publicación"
    # un experimento a mitad de camino no se publica
    ws2 = make_ws(corridas, "EXP-002", status="en_curso", stage_status={"reglas": "hecha", "jueces_palabras": "en_curso"})
    assert publish(ws2, tmp_path).returncode != 0


def test_prueba_se_publica_marcada(corridas, tmp_path):
    ws = make_ws(corridas, "PRUEBA-003", kind="prueba", status="parcial (prueba)")
    assert publish(ws, tmp_path).returncode == 0
    man = json.loads((ws / "paquete" / "manifest.json").read_text(encoding="utf8"))
    assert man["kind"] == "prueba" and man["citable"] is False


# ---------------------------------------------------------------------------
# API: corridas del experimento
# ---------------------------------------------------------------------------


@pytest.fixture()
def exp_client(tmp_path, monkeypatch, corridas):
    monkeypatch.setenv("TINYSPEAK_RUNS_DIR", str(tmp_path / "app_runs"))
    monkeypatch.setenv("TINYSPEAK_FAKE_COMPUTE", "1")
    monkeypatch.setenv("TINYSPEAK_CORRIDAS_DIR", str(corridas))
    from api import experiments
    from api.main import app

    monkeypatch.setattr(experiments, "git_dirty", lambda: [])
    return TestClient(app)


def test_lista_de_corridas(exp_client, corridas):
    make_ws(corridas, "EXP-001")
    make_ws(corridas, "PRUEBA-001", kind="prueba", status="en_curso", stage_status={"reglas": "en_curso"}, pid=2 ** 22 + 12345)
    (corridas / "otra-cosa").mkdir()
    d = exp_client.get("/api/experiments").json()
    rows = {r["id"]: r for r in d["rows"]}
    assert set(rows) == {"EXP-001", "PRUEBA-001"}
    assert rows["EXP-001"]["status"] == "completa" and rows["EXP-001"]["n_done"] == len(STAGES)
    assert rows["EXP-001"]["stages"][0]["seconds"] == 30
    # en_curso sin proceso vivo = interrumpida
    assert rows["PRUEBA-001"]["status"] == "interrumpida" and rows["PRUEBA-001"]["status_raw"] == "en_curso"
    assert d["configs"][0]["name"] == "completo"
    assert {"en_curso", "completa", "fallida", "interrumpida", "hecha"} <= set(exp_client.get("/api/meta").json()["experiment_states"])


def test_log_de_una_etapa(exp_client, corridas):
    make_ws(corridas, "EXP-001")
    r = exp_client.get("/api/experiments/EXP-001/log", params={"stage": "tinyreader", "lines": 1})
    assert r.status_code == 200 and r.json()["log"] == "listo" and r.json()["path"] == "corridas/EXP-001/logs/tinyreader.log"
    assert exp_client.get("/api/experiments/EXP-001/log", params={"stage": "no-existe"}).status_code == 404
    assert exp_client.get("/api/experiments/..%2F..%2Fetc/log", params={"stage": "x"}).status_code == 404
    assert exp_client.get("/api/experiments/EXP-001").json()["id"] == "EXP-001"


def test_lanzar_experimento_en_la_cola(exp_client):
    r = exp_client.post("/api/experiments", json={"prueba": True, "hasta": "espacios", "nota": "desde la app"})
    assert r.status_code == 202, r.text
    rid = r.json()["run_ids"][0]
    st = exp_client.get(f"/api/runs/{rid}").json()
    assert st["step"] == "experiment" and st["queue"] == "gpu" and st["status"] == "queued"
    from api import jobs

    argv, _ = jobs.command_for(st)
    assert argv == ["scripts/run_experiment.py", "completo", "--prueba", "--hasta", "espacios", "--nota", "desde la app"]
    # nunca dos a la vez
    r2 = exp_client.post("/api/experiments", json={"prueba": True})
    assert r2.status_code == 409 and "Ya hay una corrida del experimento" in r2.text
    # el doble del cómputo la termina sin correr nada
    from api.execute import execute

    assert execute(rid)["status"] == "done"
    assert exp_client.get(f"/api/runs/{rid}").json()["provenance"]["command"][0] == "scripts/run_experiment.py"


def test_lanzar_exige_arbol_limpio_y_parametros_validos(exp_client, monkeypatch, corridas):
    from api import experiments

    assert exp_client.post("/api/experiments", json={"prueba": False, "hasta": "espacios"}).status_code == 422
    assert exp_client.post("/api/experiments", json={"config": "no-existe"}).status_code == 422
    monkeypatch.setattr(experiments, "git_dirty", lambda: [" M api/main.py"])
    r = exp_client.post("/api/experiments", json={"prueba": True})
    assert r.status_code == 409 and "commitear" in r.text
    monkeypatch.setattr(experiments, "git_dirty", lambda: [])
    make_ws(corridas, "EXP-001", status="en_curso", stage_status={"reglas": "en_curso"}, pid=os.getpid())
    r = exp_client.post("/api/experiments", json={"prueba": True})
    assert r.status_code == 409 and "EXP-001 está corriendo" in r.text


def test_arbol_sucio_no_cuenta_informes_nuevos():
    from api import experiments

    assert all(not l.startswith(("?? experiments/", "?? corridas/")) for l in experiments.git_dirty())


def test_republicar_exige_motivo_y_queda_registrado(corridas, tmp_path):
    ws = make_ws(corridas)
    assert publish(ws, tmp_path).returncode == 0
    r = publish(ws, tmp_path, in_run=False)
    assert r.returncode != 0 and "--motivo" in r.stderr
    r = publish(ws, tmp_path, "--motivo", "paper corregido", in_run=False)
    assert r.returncode == 0, r.stderr
    man = json.loads((ws / "paquete" / "manifest.json").read_text(encoding="utf8"))
    assert [x["motivo"] for x in man["republicaciones"]] == ["paper corregido"]
    assert "Republicado" in man["status_note"]
    r = publish(ws, tmp_path, "--motivo", "otra vez", in_run=False)
    man = json.loads((ws / "paquete" / "manifest.json").read_text(encoding="utf8"))
    assert [x["motivo"] for x in man["republicaciones"]] == ["paper corregido", "otra vez"]
    assert len((ws / "republicaciones.jsonl").read_text(encoding="utf8").splitlines()) == 2
