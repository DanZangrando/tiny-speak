"""Tests de la API con TestClient. El cálculo se reemplaza por un doble
(TINYSPEAK_FAKE_COMPUTE=1): no se toca data/, la red ni la GPU."""
from __future__ import annotations

import json
import shutil
import time

import pytest
from fastapi.testclient import TestClient

from api.paths import DATA


@pytest.fixture()
def client(tmp_path, monkeypatch):
    cfg = tmp_path / "master_dataset_config.json"
    shutil.copy(DATA / "master_dataset_config.json", cfg)
    monkeypatch.setenv("TINYSPEAK_RUNS_DIR", str(tmp_path / "runs"))
    monkeypatch.setenv("TINYSPEAK_MASTER_CONFIG", str(cfg))
    monkeypatch.setenv("TINYSPEAK_FAKE_COMPUTE", "1")
    from api.main import app

    return TestClient(app)


def _run_inline(run_ids):
    from api.execute import execute

    return [execute(r) for r in run_ids]


def _gate(run_id, passed=True, where="run"):
    """judge_gate.json de juguete (lo escribe training/ en la corrida real)."""
    from api import runs

    gate = {"passed": passed, "metric": "kappa_test", "value": 0.85 if passed else 0.42, "threshold": 0.8,
            "split": "test", "voices": ["es_v1", "es_v2"]}
    runs.write_json(runs.run_dir(run_id) / "judge_gate.json", gate)
    return gate


# ---------------------------------------------------------------------------
# Esquema
# ---------------------------------------------------------------------------


def test_steps_contrato(client):
    steps = client.get("/api/steps").json()
    ids = [s["id"] for s in steps]
    assert ids[:3] == ["experiment", "generate_audio", "render_graphemes"]
    for s in steps:
        assert {"id", "node_id", "label", "group", "route", "kind", "long", "queue", "depends_on", "params"} <= set(s)
        for p in s["params"]:
            assert {"key", "label", "type", "default", "min", "max", "step", "choices", "help", "source"} <= set(p)
            if p["type"] in ("int", "float", "range"):
                assert p["min"] is not None and p["max"] is not None
    sp = next(s for s in steps if s["id"] == "train_speller")
    assert sp["queue"] == "gpu" and sp["depends_on"] == ["train_eyes", "train_ears_phonemes"]
    # El control de cada paso sale de pipeline.yaml
    assert sp["control"]["key"] in ("parcial", "sin control", "validado", "planificado")
    assert sp["control"]["detail"]


def test_steps_por_grupo_y_fuentes(client):
    g = client.get("/api/steps", params={"group": "experimento"}).json()
    assert [s["id"] for s in g] == ["experiment"]
    assert g[0]["route"] == "/entrenamiento/particion"
    fonts = next(p for p in client.get("/api/steps").json()[2]["params"] if p["key"] == "fonts")
    assert "DejaVu Sans" in fonts["choices"]


def test_pipeline_desde_yaml(client):
    p = client.get("/api/pipeline").json()
    ids = {n["id"] for n in p["nodes"]}
    assert {"t_ears_ph", "t_reader", "t_transp"} <= ids
    planned = [n for n in p["nodes"] if n["planned"]]
    assert planned and all(n["control_state"] is None or n["control_state"]["key"] == "planificado" for n in planned)
    assert p["migracion"]["issues"], "los problemas de MIGRACION.md se muestran"


def test_meta_colores_de_idioma(client):
    m = client.get("/api/meta").json()
    assert [l["code"] for l in m["languages"]] == ["es", "fr", "en"]
    assert m["languages"][0]["color"] == "#1f8a70"


# ---------------------------------------------------------------------------
# Parámetros
# ---------------------------------------------------------------------------


def test_params_valor_fuera_de_rango_se_avisa(client):
    r = client.get("/api/params/generate_audio").json()
    assert any(w["key"] == "volume" for w in r["warnings"])  # 1.7 > 1.5, problema 5


def test_put_params_split_tiene_que_sumar_1(client):
    vals = client.get("/api/params/experiment").json()["values"]
    bad = {**vals, "split_train": 0.5, "split_val": 0.2, "split_test": 0.2}
    r = client.put("/api/params/experiment", json=bad)
    assert r.status_code == 422
    assert "sumar 1" in json.dumps(r.json(), ensure_ascii=False)
    ok = {**vals, "split_train": 0.7, "split_val": 0.15, "split_test": 0.15}
    r = client.put("/api/params/experiment", json=ok)
    assert r.status_code == 200 and r.json()["values"]["split_train"] == 0.7


def test_put_params_rango_y_tipo(client):
    vals = client.get("/api/params/train_eyes").json()["values"]
    assert client.put("/api/params/train_eyes", json={**vals, "epochs": 0}).status_code == 422
    assert client.put("/api/params/train_eyes", json={**vals, "epochs": "diez"}).status_code == 422
    assert client.put("/api/params/train_eyes", json={**vals, "nada": 1}).status_code == 422
    assert client.put("/api/params/no_existe", json={}).status_code == 404


# ---------------------------------------------------------------------------
# Corridas
# ---------------------------------------------------------------------------


def test_corrida_por_idioma_y_semilla(client):
    r = client.post("/api/runs", json={"step": "train_eyes", "params": {"epochs": 3}, "languages": ["es", "fr"], "seeds": [1, 2]})
    assert r.status_code == 202
    ids = r.json()["run_ids"]
    assert len(ids) == 4
    st = client.get(f"/api/runs/{ids[0]}").json()
    assert st["status"] == "queued" and st["queue"] == "gpu"
    final = _run_inline(ids)
    assert all(f["status"] == "done" for f in final)
    h = client.get(f"/api/runs/{ids[0]}/history").json()
    assert [row["epoch"] for row in h["rows"]] == [0, 1, 2]
    st = client.get(f"/api/runs/{ids[0]}").json()
    prov = st["provenance"]
    assert prov["seed"] == 1 and prov["dataset_hash"] and "commit" in prov and prov["versions"]["python"]
    assert prov["finished"]


def test_parametros_invalidos_no_crean_corrida(client):
    r = client.post("/api/runs", json={"step": "train_eyes", "params": {"epochs": 5000}, "languages": ["es"]})
    assert r.status_code == 422
    assert client.get("/api/runs").json() == []


def test_dependencias_por_run_id(client):
    r = client.post("/api/runs", json={"step": "train_speller", "languages": ["es"]})
    assert r.status_code == 422  # sin TinyEyes ni TinyEars-fonemas
    eyes = client.post("/api/runs", json={"step": "train_eyes", "params": {"epochs": 1}, "languages": ["es"]}).json()["run_ids"][0]
    ears = client.post("/api/runs", json={"step": "train_ears_phonemes", "params": {"epochs": 1}, "languages": ["es"]}).json()["run_ids"][0]
    # Una entrada sin terminar no sirve
    r = client.post("/api/runs", json={"step": "train_speller", "languages": ["es"], "inputs": {"tiny_eyes": eyes, "tiny_ears_phonemes": ears}})
    assert r.status_code == 422
    _run_inline([eyes, ears])
    _gate(ears)
    r = client.post("/api/runs", json={"step": "train_speller", "languages": ["es"], "inputs": {"tiny_eyes": eyes, "tiny_ears_phonemes": ears}})
    assert r.status_code == 202
    sp = client.get(f"/api/runs/{r.json()['run_ids'][0]}").json()
    assert sp["inputs"] == {"tiny_eyes": eyes, "tiny_ears_phonemes": ears}
    # Idioma equivocado
    r = client.post("/api/runs", json={"step": "train_speller", "languages": ["fr"], "inputs": {"tiny_eyes": eyes, "tiny_ears_phonemes": ears}})
    assert r.status_code == 422


def test_promover_y_usar_oficial(client):
    eyes = client.post("/api/runs", json={"step": "train_eyes", "params": {"epochs": 1}, "languages": ["en"]}).json()["run_ids"][0]
    ears = client.post("/api/runs", json={"step": "train_ears_phonemes", "params": {"epochs": 1}, "languages": ["en"]}).json()["run_ids"][0]
    assert client.post("/api/models/promote", json={"ckpt_id": eyes}).status_code == 409  # no terminó
    _run_inline([eyes, ears])
    _gate(ears)
    for rid in (eyes, ears):
        assert client.post("/api/models/promote", json={"ckpt_id": rid}).status_code == 200
    assert client.get("/api/status").json()["official"]["tiny_eyes"]["en"] == eyes
    r = client.post("/api/runs", json={"step": "train_speller", "languages": ["en"]})
    assert r.status_code == 202
    models = client.get("/api/models", params={"type": "tiny_eyes"}).json()
    assert any(m["official"] for m in models["runs"])


def test_juez_sin_compuerta_no_se_promueve_ni_entra(client):
    """Un TinyEars sólo es juez si su corrida tiene judge_gate.json con passed: true."""
    eyes = client.post("/api/runs", json={"step": "train_eyes", "params": {"epochs": 1}, "languages": ["es"]}).json()["run_ids"][0]
    ears = client.post("/api/runs", json={"step": "train_ears_phonemes", "params": {"epochs": 1}, "languages": ["es"]}).json()["run_ids"][0]
    _run_inline([eyes, ears])
    st = client.get(f"/api/runs/{ears}").json()
    assert st["judge_gate"]["passed"] is False and st["judge_gate"]["state"] == "sin validar"
    assert client.get(f"/api/runs/{eyes}").json()["judge_gate"] is None  # TinyEyes no es juez

    # sin judge_gate.json: 409 con el motivo, ni para promover ni como entrada
    r = client.post("/api/models/promote", json={"ckpt_id": ears})
    assert r.status_code == 409 and "judge_gate.json" in r.json()["detail"]
    assert client.get("/api/status").json()["official"] == {}
    body = {"step": "train_speller", "languages": ["es"], "inputs": {"tiny_eyes": eyes, "tiny_ears_phonemes": ears}}
    r = client.post("/api/runs", json=body)
    assert r.status_code == 409 and r.json()["detail"][0]["key"] == "inputs.tiny_ears_phonemes"
    assert client.get("/api/runs", params={"step": "train_speller"}).json() == []

    # con passed: false, el motivo dice métrica, valor y umbral
    _gate(ears, passed=False)
    r = client.post("/api/models/promote", json={"ckpt_id": ears})
    assert r.status_code == 409 and "kappa_test = 0.42" in r.json()["detail"] and "0.8" in r.json()["detail"]
    assert client.get(f"/api/runs/{ears}").json()["judge_gate"]["state"] == "no paso"

    # permitido sólo explícito: queda en la corrida y en la procedencia
    r = client.post("/api/runs", json={**body, "allow_unvalidated_judge": True})
    assert r.status_code == 202
    sp = r.json()["run_ids"][0]
    st = client.get(f"/api/runs/{sp}").json()
    assert st["unvalidated_judges"]["tiny_ears_phonemes"]["run_id"] == ears
    assert st["unvalidated_judges"]["tiny_ears_phonemes"]["gate"]["passed"] is False
    _run_inline([sp])
    prov = client.get(f"/api/runs/{sp}").json()["provenance"]
    assert prov["unvalidated_judges"]["tiny_ears_phonemes"]["allow_unvalidated_judge"] is True
    r = client.post("/api/models/promote", json={"ckpt_id": ears, "allow_unvalidated_judge": True})
    assert r.status_code == 200 and r.json()["official"]["tiny_ears_phonemes"]["es"] == ears
    st = client.get(f"/api/runs/{ears}").json()
    assert st["judge_override"]["action"] == "promote" and st["provenance"]["judge_overrides"][0]["gate"]["passed"] is False
    m = next(x for x in client.get("/api/models", params={"type": "tiny_ears_phonemes"}).json()["runs"] if x["run_id"] == ears)
    assert m["official"] and m["judge_override"] and m["judge_gate"]["state"] == "no paso"

    # el oficial sin validar tampoco entra solo: hay que volver a pedirlo
    r = client.post("/api/runs", json={"step": "train_speller", "languages": ["es"], "inputs": {"tiny_eyes": eyes}})
    assert r.status_code == 409

    # validado (junto al checkpoint, vía outputs): entra y se promueve sin advertencia
    from api import runs

    (runs.run_dir(ears) / "judge_gate.json").unlink()
    gate_path = runs.run_dir(ears) / "ckpt" / "judge_gate.json"
    runs.write_json(gate_path, {"passed": True, "metric": "kappa_test", "value": 0.9, "threshold": 0.8, "split": "test", "voices": []})
    runs.update(ears, outputs={"checkpoint": str(runs.run_dir(ears) / "ckpt" / "last.ckpt")})
    assert client.get(f"/api/runs/{ears}").json()["judge_gate"]["passed"] is True
    assert client.post("/api/runs", json=body).status_code == 202
    assert client.post("/api/models/promote", json={"ckpt_id": ears}).status_code == 200
    assert client.get(f"/api/runs/{ears}").json()["judge_override"] is None


def test_juez_errores_mezclados_siguen_siendo_422(client):
    """Si además falta otra entrada, es un pedido inválido (422), no sólo un juez sin validar."""
    ears = client.post("/api/runs", json={"step": "train_ears_phonemes", "params": {"epochs": 1}, "languages": ["es"]}).json()["run_ids"][0]
    _run_inline([ears])
    r = client.post("/api/runs", json={"step": "train_speller", "languages": ["es"], "inputs": {"tiny_ears_phonemes": ears}})
    assert r.status_code == 422
    keys = {e["key"] for e in r.json()["detail"]}
    assert keys == {"inputs.tiny_eyes", "inputs.tiny_ears_phonemes"}


def test_cancelar_en_cola(client):
    rid = client.post("/api/runs", json={"step": "render_graphemes"}).json()["run_ids"][0]
    r = client.post(f"/api/runs/{rid}/cancel")
    assert r.json()["status"] == "cancelled"
    assert client.get("/api/runs/no-existe").status_code == 404


def test_generacion_es_una_sola_corrida_cpu(client):
    # Con el volumen guardado (1.7 > 1.5, problema 5) no arranca: hay que decidirlo
    r = client.post("/api/runs", json={"step": "generate_audio"})
    assert r.status_code == 422 and r.json()["detail"][0]["key"] == "volume"
    r = client.post("/api/runs", json={"step": "generate_audio", "params": {"volume": [0.5, 1.5]},
                                       "languages": ["es"], "seeds": [1, 2]})
    ids = r.json()["run_ids"]
    assert len(ids) == 1
    assert client.get(f"/api/runs/{ids[0]}").json()["queue"] == "cpu"


def test_la_generacion_espera_a_los_entrenamientos(client):
    from api import runs
    from api.worker import Worker

    train = client.post("/api/runs", json={"step": "train_eyes", "params": {"epochs": 1}, "languages": ["es"]}).json()["run_ids"][0]
    gen = client.post("/api/runs", json={"step": "generate_audio", "params": {"volume": [0.5, 1.5]}}).json()["run_ids"][0]
    w = Worker()

    class _Alive:
        pid = 0

        def poll(self):
            return None

    runs.update(train, status="running")
    w.procs["gpu"] = (train, _Alive())
    assert w._next("cpu") is None
    assert "entrenamiento" in client.get(f"/api/runs/{gen}").json()["message"]


def test_worker_en_proceso_aparte(client):
    """El worker lanza `python -m api.execute` en otro proceso y el estado queda en disco."""
    from api.worker import Worker

    rid = client.post("/api/runs", json={"step": "train_ears_words", "params": {"epochs": 2}, "languages": ["fr"]}).json()["run_ids"][0]
    w = Worker()
    deadline = time.time() + 60
    while time.time() < deadline:
        w.tick()
        st = client.get(f"/api/runs/{rid}").json()
        if st["status"] in ("done", "failed"):
            break
        time.sleep(0.2)
    w.tick()
    assert st["status"] == "done", client.get(f"/api/runs/{rid}/log").json()
    assert st["progress"] == 1.0
    assert w.procs["gpu"] is None


def test_worker_recupera_corridas_huerfanas(client):
    from api import runs
    from api.worker import Worker

    rid = client.post("/api/runs", json={"step": "train_eyes", "params": {"epochs": 1}, "languages": ["es"]}).json()["run_ids"][0]
    runs.update(rid, status="running")
    Worker().recover()
    st = client.get(f"/api/runs/{rid}").json()
    assert st["status"] == "failed" and "reinició" in st["error"]


# ---------------------------------------------------------------------------
# Datos y resultados sin archivos en disco
# ---------------------------------------------------------------------------


def test_status_dice_que_falta_generar(client):
    s = client.get("/api/status").json()
    assert {m["step"] for m in s["missing"]} == {"generate_audio", "render_graphemes"}
    es = next(l for l in s["languages"] if l["language"] == "es")
    assert es["words"]["files_listed"] > 0 and es["words"]["files_on_disk"] == 0
    assert es["words"]["state"] == "missing"


def test_media_sin_archivo_responde_404_claro(client):
    units = client.get("/api/datasets/audio", params={"lang": "es", "kind": "words"}).json()["units"]
    unit = units[0]["unit"]
    sample = client.get("/api/datasets/audio/samples", params={"lang": "es", "unit": unit}).json()["samples"][0]
    assert sample["exists"] is False
    r = client.get("/api/media/audio", params={"sample_id": sample["sample_id"]})
    assert r.status_code == 404 and "falta generar" in r.json()["detail"]
    assert client.get("/api/media/audio", params={"sample_id": "audio|xx|words|nada|0"}).status_code == 404
    assert client.get("/api/media/image", params={"sample_id": "../../etc/passwd"}).status_code == 404


def test_resultados_de_corrida_sin_eval(client):
    rid = client.post("/api/runs", json={"step": "train_eyes", "params": {"epochs": 1}, "languages": ["es"]}).json()["run_ids"][0]
    assert client.get("/api/results/confusion", params={"run": rid}).status_code == 409
    _run_inline([rid])
    r = client.get("/api/results/confusion", params={"run": rid})
    assert r.status_code == 409 and "eval_results" in r.json()["detail"]


def test_resultados_desde_eval_results(client, tmp_path):
    """Con un eval_results.pkl de juguete: confusión, reporte, latente y azar."""
    import pickle

    from api import runs
    from api.paths import REPO

    rid = client.post("/api/runs", json={"step": "train_eyes", "params": {"epochs": 1}, "languages": ["es"]}).json()["run_ids"][0]
    _run_inline([rid])
    d = runs.run_dir(rid)
    ev = {"samples": [{"prediction": "a", "target": "a", "confidence": 0.9}], "labels": [0, 1, 2, 0],
          "embeddings": [[0, 0, 1], [1, 0, 0], [0, 1, 0], [0, 0, 0.9]],
          "confusion": {"y_true": [0, 1, 2, 0], "y_pred": [0, 1, 1, 0], "class_names": ["a", "b", "c"]}}
    with (d / "eval_results.pkl").open("wb") as fh:
        pickle.dump(ev, fh)
    runs.update(rid, outputs={"eval_results": str((d / "eval_results.pkl").relative_to(REPO)) if d.is_relative_to(REPO) else str(d / "eval_results.pkl")})
    c = client.get("/api/results/confusion", params={"run": rid}).json()
    assert c["matrix"] == [[2, 0, 0], [0, 1, 0], [0, 1, 0]]
    assert c["accuracy"] == 0.75 and abs(c["chance"] - 1 / 3) < 1e-9 and c["split"] == "val"
    rep = client.get("/api/results/report", params={"run": rid}).json()
    assert rep["rows"][2]["recall"] == 0.0
    lat = client.get("/api/results/latent", params={"run": rid}).json()
    assert len(lat["points"]) == 4 and len(lat["explained_variance"]) == 2


def test_transparencia_reserva_la_opacidad(client, tmp_path, monkeypatch):
    from api import project, results

    # sin depender de lo que haya en experiments/opacity/
    monkeypatch.setattr(project, "OPACITY_JSON", tmp_path / "no_existe.json")
    t = client.get("/api/results/transparency").json()
    assert t["opacity"]["values"] is None
    assert all(r["mean"] is None for r in t["rows"])
    assert "p_value" not in json.dumps(t)
    # la función misma (no sólo el endpoint) lee la opacidad medida
    (tmp_path / "op.json").write_text(json.dumps({"langs": {"fr": {"H_PG": {"type": {"value": 1.0, "ci": [0.9, 1.1]}}}}}), encoding="utf-8")
    monkeypatch.setattr(project, "OPACITY_JSON", tmp_path / "op.json")
    assert results.transparency()["opacity"]["values"]["fr"]["value"] == 1.0
    assert client.get("/api/data/opacity").json()["summary"][0]["H_PG_type"] == results.transparency()["opacity"]["values"]["fr"]


def test_transparencia_muestra_el_azar(client, tmp_path):
    """El azar (1/clases de eval_results.pkl) va al lado de cada exactitud."""
    import pickle

    from api import runs

    rid = client.post("/api/runs", json={"step": "train_eyes", "params": {"epochs": 2}, "languages": ["fr"]}).json()["run_ids"][0]
    _run_inline([rid])
    step = next(s for s in client.get("/api/steps").json() if s["id"] == "train_eyes")
    with runs.run_dir(rid).joinpath("history.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"epoch": 9, step["primary_metric"]: 0.5 * step["metric_scale"]}) + "\n")
    ev = runs.run_dir(rid) / "eval_results.pkl"
    with ev.open("wb") as fh:
        pickle.dump({"confusion": {"class_names": list("abcd"), "y_true": [0], "y_pred": [0]}}, fh)
    runs.update(rid, outputs={"eval_results": str(ev)})
    row = next(r for r in client.get("/api/results/transparency").json()["rows"] if r["step"] == "train_eyes" and r["language"] == "fr")
    assert row["mean"] == 0.5 and row["chance"] == 0.25
    m = client.get("/api/models", params={"type": "tiny_eyes"}).json()["runs"][0]
    assert m["summary"]["chance"] == 0.25 and m["summary"]["n_classes"] == 4


def test_recorrido_de_lectura_segmenta(client):
    r = client.post("/api/infer/read", json={"word": "chancho", "language": "es"}).json()
    assert [g["grapheme"] for g in r["graphemes"]] == ["ch", "a", "n", "ch", "o"]
    assert client.post("/api/infer/read", json={"word": "", "language": "es"}).status_code == 422


def test_arquitectura_sin_pesos(client):
    a = client.get("/api/architecture", params={"model": "tiny_eyes"}).json()
    assert a["n_params"] > 0 and "TinyEyes" in a["summary"]
    assert client.get("/api/architecture", params={"model": "nada"}).status_code == 404


# ---------------------------------------------------------------------------
# El proyecto desde los documentos (PLAN_IPA.md, PLAN_DATOS.md)
# ---------------------------------------------------------------------------


def test_hipotesis_sale_de_plan_ipa(client):
    h = client.get("/api/project/hypothesis").json()
    assert h["available"] and "fonemas" in h["question"]
    assert h["h1"]["label"].startswith("H1") and h["h2"]["label"].startswith("H2")
    assert h["variants"]["header"] and len(h["variants"]["rows"]) == 3  # S0, S1, oráculo
    assert "oráculo" in h["effect"]
    # cuál es la principal es una decisión pendiente del usuario
    assert h["decision"]["state"] == "decision"
    assert h["source"]["file"] == "PLAN_IPA.md"


def test_proceso_letra_fonema_palabra_con_jueces(client):
    p = client.get("/api/project/process").json()
    edges = {(e["from"], e["to"]): e["kind"] for e in p["edges"]}
    # el sentido es letra → fonema imaginado → palabra, no al revés
    assert edges[("speller", "phon")] == "flow" and edges[("phon", "reader")] == "flow" and edges[("reader", "word")] == "flow"
    assert edges[("judge1", "phon")] == "judge" and edges[("judge2", "word")] == "judge"
    judges = [n for n in p["nodes"] if n["role"] == "juez"]
    assert len(judges) == 2 and all(n["frozen"] for n in judges)
    assert len(p["steps"]) == 5 and len(p["losses"]) == 2
    assert all("entropía cruzada" in l["text"] for l in p["losses"])


def test_plan_fases_y_decisiones(client):
    pl = client.get("/api/project/plan").json()
    ids = [f["id"] for f in pl["phases"]["phases"]]
    assert ids == [f"F{i}" for i in range(8)]
    keys = set(client.get("/api/meta").json()["phase_states"])
    assert all(f["state"]["key"] in keys for f in pl["phases"]["phases"])
    dec = pl["decisions"]
    assert dec["pending"] >= 1
    # la fuente de audio (Piper) está decidida
    piper = next(d for d in dec["items"] if d["id"] == "ipa-5")
    assert piper["state"] == "hecho"


def test_fase_parcial_con_controles_pendientes(client, tmp_path, monkeypatch):
    """Una fase con todas sus salidas en disco no es "hecho" si sus pasos no están validados."""
    from api import pipeline_info, project

    monkeypatch.setattr(project, "REPO", tmp_path)
    for path in project.PHASE_EVIDENCE["F1"]:
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / path).write_text("x", encoding="utf-8")
    nodes = [
        {"id": "t_ipa", "label": "IPA", "control": {"status": "parcial", "detail": "Error 0,4 %. Falta la escucha de 20 palabras por idioma."}},
        {"id": "t_align", "label": "Alineación", "control": {"status": "parcial", "detail": "sd < 0,02. Falta el patrón oro: 30 palabras por idioma."}},
        {"id": "p_vocab", "label": "Vocabulario", "control": {"status": "parcial",
                                                             "detail": "SMD 0,09. No cumple ≥ 20 tokens de train por clase fonémica: es 16/24."}},
        {"id": "t_opacity", "label": "Opacidad", "control": {"status": "validado", "detail": "Registrada antes de entrenar."}},
    ]
    monkeypatch.setattr(pipeline_info, "load_pipeline", lambda: {"graph": {"nodes": nodes, "edges": []}})
    monkeypatch.setattr(project, "decisions", lambda: {"items": [], "pending": 0, "sources": []})
    f1 = next(p for p in client.get("/api/project/plan").json()["phases"]["phases"] if p["id"] == "F1")
    assert f1["state"]["key"] == "parcial"
    assert [m["short"] for m in f1["missing"]] == ["escucha de 20 palabras por idioma", "patrón oro",
                                                  "≥ 20 tokens de train por clase fonémica"]
    assert "patrón oro" in f1["note"] and all(e["exists"] for e in f1["evidence"])
    assert {c["node"]: c["control"]["key"] for c in f1["controls"]}["t_opacity"] == "validado"

    # todo validado y sin decisiones: hecho
    for n in nodes:
        n["control"] = {"status": "validado", "detail": "ok."}
    f1 = next(p for p in client.get("/api/project/plan").json()["phases"]["phases"] if p["id"] == "F1")
    assert f1["state"]["key"] == "hecho" and f1["missing"] == []

    # una decisión pendiente que la afecta también la deja parcial
    pend = {"id": "ipa-3", "n": 3, "file": "PLAN_IPA.md", "text": "¿Voz es-419 o es?", "state": "decision"}
    monkeypatch.setattr(project, "decisions", lambda: {"items": [pend], "pending": 1, "sources": []})
    monkeypatch.setattr(project, "_decision_phases", lambda: {"ipa-3": ["F1"]})
    f1 = next(p for p in client.get("/api/project/plan").json()["phases"]["phases"] if p["id"] == "F1")
    assert f1["state"]["key"] == "parcial" and f1["decisions"][0]["id"] == "ipa-3"

    # sin salidas: decisión pendiente; con parte: en curso
    (tmp_path / project.PHASE_EVIDENCE["F1"][0]).unlink()
    assert next(p for p in client.get("/api/project/plan").json()["phases"]["phases"] if p["id"] == "F1")["state"]["key"] == "en curso"
    for path in project.PHASE_EVIDENCE["F1"][1:]:
        (tmp_path / path).unlink()
    assert next(p for p in client.get("/api/project/plan").json()["phases"]["phases"] if p["id"] == "F1")["state"]["key"] == "decision"


def test_decisiones_afectan_a_su_fase():
    """La fase de cada decisión sale del documento: el título de la sección o la fase que nombra el ítem."""
    from api import project

    dp = project._decision_phases()
    named = [k for k, v in dp.items() if v and v != [project.DECISION_DEFAULT_PHASE.get("plan_ipa" if k.startswith("ipa") else "plan_datos")]]
    for k in named:  # un ítem que nombra fases afecta a esas
        d = next(x for x in project.decisions()["items"] if x["id"] == k)
        assert all(f in d["text"] for f in dp[k])


def test_metodo_controles_y_variantes(client):
    m = client.get("/api/project/method").json()
    assert m["controls"]["header"][0] == "Control"
    rows = {r[0] for r in m["controls"]["rows"]}
    assert {"TinyEars-fonemas", "TinyEars-palabras", "Oráculo"} <= rows
    assert any((c["label"] or "").startswith("Juez independiente") for c in m["changes"])


def test_seccion_de_documento(client):
    assert client.get("/api/docs/plan_datos/piloto").json()["children"]
    assert client.get("/api/docs/plan_datos/no_existe").status_code == 404
    assert client.get("/api/docs/otro/x").status_code == 404


def test_piloto_piper_y_archivos(client):
    p = client.get("/api/data/pilot").json()
    if not p["exists"]:
        pytest.skip("sin experiments/pilot_piper")
    assert p["boundaries"]["rows"] and p["checks"]["rows"]
    w = p["words"][0]
    r = client.get("/api/data/pilot/file", params={"name": w["files"][0]["name"]})
    assert r.status_code == 200 and r.headers["content-type"] == "audio/wav"
    assert client.get("/api/data/pilot/file", params={"name": "../checks.csv"}).status_code == 404
    assert client.get("/api/data/pilot/file", params={"name": "raw_ipa.json"}).status_code == 404


def test_datos_nuevos_pendientes_y_presentes(client, tmp_path, monkeypatch):
    from api import project

    monkeypatch.setattr(project, "LEXICON", tmp_path / "lexicon")
    monkeypatch.setattr(project, "OPACITY_JSON", tmp_path / "opacity.json")
    monkeypatch.setattr(project, "AUDIOS", tmp_path / "audios")
    monkeypatch.setattr(project, "VOICES_JSON", tmp_path / "quality.json")
    monkeypatch.setattr(project, "VOICE_REGISTRY", tmp_path / "registry.json")
    monkeypatch.setattr(project, "PREREGISTRO", tmp_path / "PREREGISTRO.md")
    monkeypatch.setattr(project, "REPO", tmp_path)
    # sin archivos: pendiente, sin error
    assert client.get("/api/data/opacity").json()["exists"] is False
    lx = client.get("/api/data/lexicon").json()
    assert all(not v["exists"] for v in lx["langs"].values())
    assert client.get("/api/data/lexicon/vocab", params={"lang": "es"}).status_code == 404
    vo = client.get("/api/data/voices").json()
    assert vo["quality_exists"] is False and vo["registry_exists"] is False
    assert client.get("/api/results/transparency").json()["opacity"]["values"] is None
    # con archivos
    for lang, z in (("es", "4.1"), ("fr", "4.3")):
        d = tmp_path / "lexicon" / lang
        d.mkdir(parents=True)
        (d / "vocab.tsv").write_text(
            "word_id\tword\tphonemes\tn_letters\tn_phonemes\tzipf\tsplit\n"
            f"01\tperro\tp e r o\t5\t4\t{z}\ttrain\n02\tgato\tg a t o\t4\t4\t4.0\ttest\n", encoding="utf-8")
    lx = client.get("/api/data/lexicon").json()
    assert lx["langs"]["es"]["n"] == 2 and lx["langs"]["es"]["splits"] == {"train": 1, "test": 1}
    assert lx["max_smd"]["zipf"]["pair"] == ["es", "fr"]
    v = client.get("/api/data/lexicon/vocab", params={"lang": "es", "split": "train"}).json()
    assert v["rows"][0]["word_id"] == "01"  # los ids quedan como texto
    (tmp_path / "opacity.json").write_text(json.dumps({"langs": {
        "es": {"H_PG": {"type": {"value": 0.3, "ci": [0.25, 0.35]}, "token": {"value": 0.2, "ci": [0.1, 0.3]}},
               "H_GP": {"type": {"value": 0.4, "ci": [0.3, 0.5]}}, "bayes_ceiling": 0.92,
               "per_letter": [{"letter": "c", "H": 0.9, "p": 0.04}]},
        "en": {"H_PG": {"type": {"value": 0.9, "ci": [0.8, 1.0]}}}}}), encoding="utf-8")
    o = client.get("/api/data/opacity").json()
    es = next(s for s in o["summary"] if s["lang"] == "es")
    assert es["H_PG_type"] == {"value": 0.3, "ci": [0.25, 0.35]} and es["bayes_ceiling"]["value"] == 0.92
    assert es["H_GP"]["value"] == 0.4
    letters = client.get("/api/data/opacity/letters", params={"lang": "es"}).json()
    assert letters["rows"][0]["letter"] == "c" and "H" in letters["columns"]
    assert client.get("/api/data/opacity/letters", params={"lang": "fr"}).status_code == 404
    t = client.get("/api/results/transparency").json()
    assert t["opacity"]["values"]["en"]["value"] == 0.9


def test_voces_registro_y_calidad(client, tmp_path, monkeypatch):
    from api import project

    monkeypatch.setattr(project, "VOICES_JSON", tmp_path / "quality.json")
    monkeypatch.setattr(project, "VOICE_REGISTRY", tmp_path / "registry.json")
    (tmp_path / "quality.json").write_text(json.dumps({"fecha": "x", "umbrales": {"snr_db_min": 25}, "voces": [
        {"voice_id": "fr_FR-mls-medium#3", "lang": "fr", "speaker_name": None, "gender_f0": "M", "pass": False,
         "reasons": ["fonemas largos"], "metrics": {"snr_db": 30}}]}), encoding="utf-8")
    (tmp_path / "registry.json").write_text(json.dumps({"estado": {"fr": "2 de 9"}, "voices": [
        {"voice_id": "fr_FR-upmc-medium#0", "lang": "fr", "gender": "F", "role": "train", "enabled": True}]}), encoding="utf-8")
    v = client.get("/api/data/voices").json()
    assert v["quality"]["voices"][0]["pass"] is False and v["quality"]["voices"][0]["reasons"] == ["fonemas largos"]
    assert v["registry"]["estado"]["fr"] == "2 de 9" and v["registry"]["voices"][0]["role"] == "train"
