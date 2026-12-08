"""Tests de la API con TestClient. El cálculo se reemplaza por un doble
(TINYSPEAK_FAKE_COMPUTE=1): no se corren los lanzadores, no se toca data/, la red ni la GPU.
Los informes de los lanzadores se arman de juguete en tmp_path (api.reports.BASE)."""
from __future__ import annotations

import json
import time

import pytest
from fastapi.testclient import TestClient


@pytest.fixture()
def base(tmp_path, monkeypatch):
    """Raíz de juguete para runs/ y experiments/ de los lanzadores."""
    from api import reports

    b = tmp_path / "repo"
    b.mkdir()
    monkeypatch.setattr(reports, "BASE", b)
    return b


@pytest.fixture()
def client(tmp_path, monkeypatch, base):
    monkeypatch.setenv("TINYSPEAK_RUNS_DIR", str(tmp_path / "app_runs"))
    monkeypatch.setenv("TINYSPEAK_FAKE_COMPUTE", "1")
    from api.main import app

    return TestClient(app)


def _run_inline(run_ids):
    from api.execute import execute

    return [execute(r) for r in run_ids]


def _write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data) if not isinstance(data, str) else data, encoding="utf-8")


def _judge(base, cfg, lang, seed=0, judge="phonemes", passed=False, origin="runs", ckpt=True, centroids=True, value=None):
    """Una corrida de juez como la deja scripts/run_judge.py (+ build_centroids.py)."""
    d = base / origin / "judges" / cfg / lang / f"s{seed}"
    metric = "kappa" if judge == "phonemes" else "accuracy"
    v = value if value is not None else (0.85 if passed else 0.6)
    gate = {"passed": passed, "kind": judge, "metric": metric, "value": v, "threshold": 0.8 if judge == "phonemes" else 0.9,
            "split": "test", "reasons": [] if passed else [f"{metric} = {v:.4f} < umbral"]}
    _write(d / "test_report.json", {
        "judge": judge, "language": lang, "seed": seed, "split": "test", "gate": gate, "n": 100, "kappa": v, "accuracy": v + 0.02,
        "balanced_accuracy": v - 0.05, "chance": 0.04,
        "per_source": {"mswc": {"n": 40, "kappa": v, "accuracy": v, "balanced_accuracy": v}, "piper": {"n": 60, "kappa": v, "accuracy": v, "balanced_accuracy": v}},
        "per_class": {"a": {"accuracy": 0.9, "n": 50}}, "per_voice": {"mswc": {"accuracy": v, "n": 40}},
        "top_confusions": [{"true": "o", "pred": "a", "n": 3}], "data": {"n_classes": 25, "voices": {"test": ["v1", "mswc test (10 hablantes)"]}},
        "provenance": {"commit": "abc123", "dirty": False}, "created": "2026-12-04T10:00:00"})
    _write(d / "judge_gate.json", gate)
    _write(d / "history.jsonl", '{"epoch": 0, "val_loss": 1.0}\n{"epoch": 1, "val_loss": 0.8}\n')
    if ckpt and origin == "runs":
        (d / "best_model.ckpt").write_bytes(b"")
    if centroids and origin == "runs":
        (d / "centroids.pt").write_bytes(b"")
        _write(d / "centroids.json", {"centroid_self_accuracy": 0.88, "separation_ratio": 1.4, "nearest_centroid_test_accuracy": 0.64,
                                      "classifier_test_accuracy": 0.66, "min_examples_per_class": 20})
    return d


def _eyes(base, cfg, lang, seed=0, acc=0.99, imagined=True, origin="runs"):
    d = base / origin / "eyes" / cfg / lang / f"s{seed}"
    per = {"a": acc, "h": 1.0}
    _write(d / "test_report.json", {"language": lang, "seed": seed, "config": {"phoneme_judge": "runs/judges/x/{lang}/s0"},
                                    "val": {"letter_accuracy": acc, "per_letter": per, "n_images": 10},
                                    "test": {"letter_accuracy": acc, "balanced_letter_accuracy": acc, "per_letter": per,
                                             "worst_letters": ["a"], "mse": 0.1, "n_images": 10},
                                    "provenance": {"commit": "abc123", "dirty": True}})
    if imagined:
        (d / "imagined.pt").write_bytes(b"")
    return d


def _reader(base, cfg, lang, seed=0, acc=0.9, input="lectura", target="juez", origin="runs"):
    d = base / origin / "reader" / cfg / lang / f"s{seed}"
    test = {"nearest_acc": acc - 0.1, "mse": 0.2, "chance": 1 / 200,
            "per_word": [{"word_id": "w_0002", "word": "no", "n_letters": 2, "repair_distance": 1, "nearest_acc": 1.0}]}
    if target == "juez":
        test["judge_acc"] = acc
        test["per_word"][0]["judge_acc"] = 1.0
    _write(d / "test_report.json", {"language": lang, "seed": seed, "config": {}, "input": input, "target": target, "ce": "juez",
                                    "best_epoch": 30, "val": dict(test), "test": test, "provenance": {"commit": "abc", "dirty": False}})
    return d


# ---------------------------------------------------------------------------
# Esquema: los pasos coinciden con pipeline.yaml
# ---------------------------------------------------------------------------


def test_pasos_existen_en_pipeline_yaml():
    """Falla si un node_id o un nodes[] de api/schema.py no es un nodo de pipeline.yaml."""
    from api import schema
    from api.pipeline_info import nodes_by_id

    nodes = nodes_by_id()
    missing = [(s.id, n) for s in schema.STEPS for n in [s.node_id, *s.nodes] if n not in nodes]
    assert not missing, f"nodos que no están en pipeline.yaml: {missing}"
    # los parámetros que repiten un parámetro del nodo tienen su mismo valor por defecto
    for s in schema.STEPS:
        declared = {p["key"]: p.get("default") for p in nodes[s.node_id].get("params") or []}
        for p in s.params:
            if p.key in declared:
                assert p.default == declared[p.key], (s.id, p.key)
    # y depends_on apunta a pasos existentes
    assert all(d in schema.STEPS_BY_ID for s in schema.STEPS for d in s.depends_on)


def test_steps_contrato(client):
    steps = client.get("/api/steps").json()
    ids = [s["id"] for s in steps]
    assert ids == ["rules", "audio", "letters", "train_ears_phonemes", "train_ears_words", "gate", "centroids",
                   "train_eyes", "train_reader", "transparency"]
    retired = {"experiment", "generate_audio", "render_graphemes", "train_speller", "read"}
    assert not retired & set(ids)
    assert "speller" not in json.dumps(steps).lower() and "gtts" not in json.dumps(steps).lower()
    for s in steps:
        assert {"id", "node_id", "label", "group", "route", "kind", "long", "queue", "depends_on", "params", "command"} <= set(s)
        assert s["control"] is None or s["control"]["key"] in ("parcial", "sin control", "validado", "planificado")
        for p in s["params"]:
            assert {"key", "label", "type", "default", "choices", "help", "source"} <= set(p)
    ph = next(s for s in steps if s["id"] == "train_ears_phonemes")
    assert ph["queue"] == "gpu" and ph["node_id"] == "t_ears_ph" and ph["control"]["detail"]
    assert "phonemes_eq3" in ph["params"][0]["choices"] and not any(c.startswith("words") for c in ph["params"][0]["choices"])
    rd = next(s for s in steps if s["id"] == "train_reader")
    assert rd["params"][0]["type"] == "multichoice" and "oraculo" in rd["params"][0]["choices"]
    assert next(s for s in steps if s["id"] == "train_eyes")["label"].startswith("TinyEyes · imagen de una letra → sonido imaginado por regla")


def test_rutas_retiradas(client):
    for path in ("/api/results/legacy", "/api/dictionaries", "/api/models", "/api/datasets/audio", "/api/architecture?model=tiny_eyes"):
        assert client.get(path).status_code in (404, 405), path


def test_pipeline_desde_yaml(client):
    p = client.get("/api/pipeline").json()
    ids = {n["id"] for n in p["nodes"]}
    assert {"t_ears_ph", "t_gate", "t_centroids", "t_eyes", "t_reader", "t_transp"} <= ids
    planned = [n for n in p["nodes"] if n["planned"]]
    # los nodos PLANIFICADO (si quedan) muestran ese estado, no el de su control
    assert all(n["control_state"] is None or n["control_state"]["key"] == "planificado" for n in planned)


def test_meta_colores_de_idioma(client):
    m = client.get("/api/meta").json()
    assert [l["code"] for l in m["languages"]] == ["es", "fr", "en"]
    assert m["languages"][0]["color"] == "#1f8a70"
    assert {k["kind"] for k in m["audio_kinds"]} >= {"mswc_words", "mswc_phonemes"}
    assert set(m["report_origins"]) == {"runs", "experiments", "piloto"}


def test_configs_versionadas(client):
    c = client.get("/api/configs/reader").json()
    lect = next(x for x in c["configs"] if x["name"] == "lectura")
    assert lect["values"]["input"] == "lectura" and lect["path"] == "configs/reader/lectura.json"
    assert set(lect["inputs"]) <= {"phoneme_judge", "word_judge", "eyes"}
    assert client.get("/api/configs/otro").status_code == 422


# ---------------------------------------------------------------------------
# Parámetros: la configuración vigente vive en runs/app_params.json, no en data/
# ---------------------------------------------------------------------------


def test_params_vigentes_y_validacion(client, tmp_path):
    r = client.get("/api/params/train_ears_words").json()
    assert r["values"] == {"config": "words_eq3"} and r["origin"] == {"config": "default"}
    assert client.put("/api/params/train_ears_words", json={"config": "phonemes_eq3"}).status_code == 422
    assert client.put("/api/params/train_ears_words", json={"config": "words_eq3", "nada": 1}).status_code == 422
    assert client.put("/api/params/no_existe", json={}).status_code == 404
    r = client.put("/api/params/train_ears_words", json={"config": "words_mswc_eq"}).json()
    assert r["values"]["config"] == "words_mswc_eq" and r["origin"]["config"] == "app"
    assert json.loads((tmp_path / "app_runs" / "app_params.json").read_text())["train_ears_words"] == {"config": "words_mswc_eq"}


# ---------------------------------------------------------------------------
# Corridas: llaman a los lanzadores del repo
# ---------------------------------------------------------------------------


def test_linea_de_comando_de_cada_paso():
    from api.jobs import command_for

    st = {"step": "train_ears_phonemes", "config": "phonemes_eq3", "language": "fr", "seed": 3}
    assert command_for(st) == (["scripts/run_judge.py", "phonemes_eq3", "--langs", "fr", "--seeds", "3"], "runs/judges/phonemes_eq3/fr/s3")
    assert command_for({**st, "allow_dirty": True})[0][-1] == "--allow-dirty"
    assert command_for({**st, "step": "centroids"}) == (["scripts/build_centroids.py", "runs/judges/phonemes_eq3/fr/s3"], "runs/judges/phonemes_eq3/fr/s3")
    assert command_for({"step": "train_eyes", "config": "rule", "language": "es", "seed": 0}) == (
        ["scripts/run_step.py", "eyes", "rule", "--langs", "es", "--seeds", "0"], "runs/eyes/rule/es/s0")
    assert command_for({"step": "train_reader", "config": "oraculo", "language": "en", "seed": 4})[0][:3] == ["scripts/run_step.py", "reader", "oraculo"]


def test_juez_por_idioma_y_semilla(client):
    r = client.post("/api/runs", json={"step": "train_ears_phonemes", "languages": ["es", "fr"], "seeds": [1, 2]})
    assert r.status_code == 202
    ids = r.json()["run_ids"]
    assert len(ids) == 4
    st = client.get(f"/api/runs/{ids[0]}").json()
    assert st["status"] == "queued" and st["queue"] == "gpu" and st["output_dir"] == "runs/judges/phonemes_eq3/es/s1"
    assert st["judge_gate"]["state"] == "sin validar"
    final = _run_inline(ids)
    assert all(f["status"] == "done" for f in final)
    h = client.get(f"/api/runs/{ids[0]}/history").json()
    assert [row["epoch"] for row in h["rows"]] == [0, 1, 2]
    prov = client.get(f"/api/runs/{ids[0]}").json()["provenance"]
    assert prov["seed"] == 1 and prov["config_file"] == "configs/judges/phonemes_eq3.json" and prov["config_sha256_16"]
    assert prov["command"][0] == "scripts/run_judge.py" and "commit" in prov and prov["versions"]["python"] and prov["finished"]
    assert prov["allow_dirty"] is False


def test_no_pisa_una_corrida_existente(client, base):
    _judge(base, "words_eq3", "es", judge="words")
    r = client.post("/api/runs", json={"step": "train_ears_words", "languages": ["es"], "seeds": [0]})
    assert r.status_code == 422 and "Ya existe runs/judges/words_eq3/es/s0" in json.dumps(r.json(), ensure_ascii=False)
    assert client.post("/api/runs", json={"step": "train_ears_words", "languages": ["es"], "seeds": [1]}).status_code == 202
    # la misma carpeta no se encola dos veces
    r = client.post("/api/runs", json={"step": "train_ears_words", "languages": ["es"], "seeds": [1]})
    assert r.status_code == 422 and "ya está en la cola" in json.dumps(r.json(), ensure_ascii=False)


def test_parametros_invalidos_no_crean_corrida(client):
    assert client.post("/api/runs", json={"step": "train_ears_words", "params": {"config": "no_existe"}}).status_code == 422
    assert client.post("/api/runs", json={"step": "train_ears_words", "languages": ["de"]}).status_code == 422
    assert client.post("/api/runs", json={"step": "train_ears_words", "seeds": [-1]}).status_code == 422
    assert client.post("/api/runs", json={"step": "rules"}).status_code == 422  # se mira, no se corre
    assert client.get("/api/runs").json() == []


def test_centroides_necesitan_el_juez(client, base):
    r = client.post("/api/runs", json={"step": "centroids", "params": {"config": "phonemes_eq3"}, "languages": ["es"], "seeds": [0]})
    assert r.status_code == 422 and "best_model.ckpt" in json.dumps(r.json())
    _judge(base, "phonemes_eq3", "es", centroids=False)
    r = client.post("/api/runs", json={"step": "centroids", "params": {"config": "phonemes_eq3"}, "languages": ["es"], "seeds": [0]})
    assert r.status_code == 202


def test_tinyeyes_exige_centroides_y_compuerta(client, base):
    from api import configs

    pj = configs.input_dirs("eyes", "rule", "es")["phoneme_judge"]  # sale de configs/eyes/rule.json
    body = {"step": "train_eyes", "params": {"config": "rule"}, "languages": ["es"], "seeds": [0]}
    r = client.post("/api/runs", json=body)
    assert r.status_code == 422 and "centroids.pt" in json.dumps(r.json())
    parts = pj.split("/")  # runs/judges/<cfg>/<lang>/s<seed>
    _judge(base, parts[2], "es", int(parts[4][1:]), passed=False)
    r = client.post("/api/runs", json=body)
    assert r.status_code == 409 and r.json()["detail"][0]["key"] == "inputs.phoneme_judge"
    assert "No pasó la compuerta" in r.json()["detail"][0]["message"]
    # permitido sólo explícito: queda en la corrida y en su procedencia
    r = client.post("/api/runs", json={**body, "allow_unvalidated_judge": True, "allow_dirty": True})
    assert r.status_code == 202
    rid = r.json()["run_ids"][0]
    st = client.get(f"/api/runs/{rid}").json()
    assert st["unvalidated_judges"]["phoneme_judge"]["gate"]["passed"] is False and st["allow_dirty"] is True
    _run_inline([rid])
    prov = client.get(f"/api/runs/{rid}").json()["provenance"]
    assert prov["unvalidated_judges"]["phoneme_judge"]["allow_unvalidated_judge"] is True and prov["allow_dirty"] is True
    assert prov["command"][-1] == "--allow-dirty" and prov["input_dirs"]["phoneme_judge"] == pj
    # con la compuerta aprobada entra sin pedir nada
    _judge(base, parts[2], "es", int(parts[4][1:]), passed=True)
    r = client.post("/api/runs", json={**body, "seeds": [1]})
    assert r.status_code == 202 and client.get(f"/api/runs/{r.json()['run_ids'][0]}").json()["unvalidated_judges"] is None


def test_tinyreader_por_condicion(client, base):
    from api import configs

    for cfg in ("lectura", "oraculo"):
        for key, d in configs.input_dirs("reader", cfg, "fr").items():
            parts = d.split("/")
            if key == "eyes":
                _eyes(base, parts[2], "fr", int(parts[4][1:]))
            else:
                _judge(base, parts[2], "fr", int(parts[4][1:]), judge="phonemes" if key == "phoneme_judge" else "words", passed=True)
    r = client.post("/api/runs", json={"step": "train_reader", "params": {"configs": ["lectura", "oraculo"]}, "languages": ["fr"], "seeds": [0, 1]})
    assert r.status_code == 202, r.json()
    sts = [client.get(f"/api/runs/{i}").json() for i in r.json()["run_ids"]]
    assert sorted((s["config"], s["seed"]) for s in sts) == [("lectura", 0), ("lectura", 1), ("oraculo", 0), ("oraculo", 1)]
    assert {s["output_dir"] for s in sts} == {f"runs/reader/{c}/fr/s{k}" for c in ("lectura", "oraculo") for k in (0, 1)}
    # lectura necesita lo que imaginó TinyEyes
    eyes_dir = configs.input_dirs("reader", "lectura", "fr")["eyes"]
    (base / eyes_dir / "imagined.pt").unlink()
    r = client.post("/api/runs", json={"step": "train_reader", "params": {"configs": ["lectura"]}, "languages": ["fr"], "seeds": [2]})
    assert r.status_code == 422 and "imagined.pt" in json.dumps(r.json())


def test_cancelar_en_cola(client):
    rid = client.post("/api/runs", json={"step": "train_ears_words", "languages": ["es"], "seeds": [5]}).json()["run_ids"][0]
    assert client.post(f"/api/runs/{rid}/cancel").json()["status"] == "cancelled"
    assert client.get("/api/runs/no-existe").status_code == 404


def test_worker_en_proceso_aparte(client):
    """El worker lanza `python -m api.execute` en otro proceso y el estado queda en disco."""
    from api.worker import Worker

    rid = client.post("/api/runs", json={"step": "train_ears_words", "languages": ["fr"], "seeds": [7]}).json()["run_ids"][0]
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
    assert st["progress"] == 1.0 and st["outputs"]["dir"] == "runs/judges/words_eq3/fr/s7"
    assert w.procs["gpu"] is None


def test_worker_recupera_corridas_huerfanas(client):
    from api import runs
    from api.worker import Worker

    rid = client.post("/api/runs", json={"step": "train_ears_words", "languages": ["es"], "seeds": [3]}).json()["run_ids"][0]
    runs.update(rid, status="running")
    Worker().recover()
    st = client.get(f"/api/runs/{rid}").json()
    assert st["status"] == "failed" and "reinició" in st["error"]


# ---------------------------------------------------------------------------
# Informes de test de los lanzadores
# ---------------------------------------------------------------------------


def test_informes_de_jueces_runs_experiments_y_piloto(client, base):
    _judge(base, "phonemes_eq3", "es", passed=False)
    _judge(base, "phonemes_eq3", "es", passed=False, origin="experiments")  # la copia citable no duplica
    _judge(base, "words_eq3", "fr", judge="words", passed=True, value=0.93, origin="experiments")
    pilot = base / "experiments" / "judges_pilot" / "es_words_mswc"
    _write(pilot / "test_report.json", {"judge": "words", "language": "es", "seed": 0, "split": "test", "kappa": 0.7, "accuracy": 0.7,
                                        "chance": 1 / 1200, "gate": {"passed": False, "metric": "accuracy", "value": 0.7, "threshold": 0.9, "split": "test"}})
    r = client.get("/api/reports/judges").json()
    assert r["split"] == "test" and r["split_note"].startswith("Evaluado en test")
    rows = {x["id"]: x for x in r["rows"]}
    assert set(rows) == {"runs/judges/phonemes_eq3/es/s0", "experiments/judges/words_eq3/fr/s0", "experiments/judges_pilot/es_words_mswc"}
    ph = rows["runs/judges/phonemes_eq3/es/s0"]
    assert ph["locations"] == ["runs/judges/phonemes_eq3/es/s0", "experiments/judges/phonemes_eq3/es/s0"]
    assert ph["gate"]["state"] == "no paso" and ph["centroids"]["separation_ratio"] == 1.4 and ph["has_checkpoint"]
    assert ph["per_source"]["mswc"]["n"] == 40 and ph["balanced_accuracy"] is not None
    assert rows["experiments/judges/words_eq3/fr/s0"]["gate"]["state"] == "validado"
    assert rows["experiments/judges_pilot/es_words_mswc"]["read_only"] and rows["experiments/judges_pilot/es_words_mswc"]["origin"] == "piloto"
    assert [x["id"] for x in client.get("/api/reports/judges", params={"judge": "words", "lang": "fr"}).json()["rows"]] == ["experiments/judges/words_eq3/fr/s0"]
    d = client.get("/api/reports/judges/detail", params={"id": "runs/judges/phonemes_eq3/es/s0"}).json()
    assert d["report"]["per_class"]["a"]["n"] == 50 and len(d["history"]) == 2 and d["centroids"]["min_examples_per_class"] == 20
    assert client.get("/api/reports/judges/detail", params={"id": "experiments/judges_pilot/es_words_mswc"}).status_code == 200
    for bad in ("runs/judges/../../etc/s0", "runs/judges/x/es/s9", "data/lexicon/es", "runs/eyes/rule/es/s0"):
        assert client.get("/api/reports/judges/detail", params={"id": bad}).status_code == 404, bad


def test_informes_de_tinyeyes_y_tinyreader(client, base):
    _eyes(base, "rule", "es", 0, acc=0.999)
    _reader(base, "lectura", "es", 0, acc=0.93)
    _reader(base, "lectura_azar", "es", 0, acc=0.005, target="azar")
    e = client.get("/api/reports/eyes").json()["rows"][0]
    assert e["letter_accuracy"] == 0.999 and e["split"] == "test" and e["has_imagined"]
    rr = {x["cfg"]: x for x in client.get("/api/reports/reader").json()["rows"]}
    assert rr["lectura"]["metric"] == "judge_acc" and rr["lectura"]["test"]["chance"] == 1 / 200
    assert rr["lectura_azar"]["metric"] == "nearest_acc"  # con blancos al azar no hay clasificador del juez
    d = client.get("/api/reports/reader/detail", params={"id": "runs/reader/lectura/es/s0"}).json()
    assert d["report"]["test"]["per_word"][0]["word"] == "no"


def test_transparencia_entre_semillas_sin_p_valores(client, base, tmp_path, monkeypatch):
    from api import project, results

    monkeypatch.setattr(project, "OPACITY_JSON", tmp_path / "no_existe.json")
    t = client.get("/api/results/transparency").json()
    assert t["rows"] == [] and t["opacity"]["values"] is None and t["split"] == "test"
    for seed, acc in ((0, 0.90), (1, 0.94)):
        _reader(base, "lectura", "fr", seed, acc=acc)
    _reader(base, "oraculo", "fr", 0, acc=0.95, input="oraculo")
    t = client.get("/api/results/transparency").json()
    lect = next(r for r in t["rows"] if r["cfg"] == "lectura")["langs"]["fr"]
    assert lect["n_seeds"] == 2 and abs(lect["mean"] - 0.92) < 1e-9 and lect["sd"] is not None and lect["chance"] == 1 / 200
    assert next(r for r in t["rows"] if r["cfg"] == "oraculo")["langs"]["fr"]["sd"] is None
    assert "p_value" not in json.dumps(t) and "semilla" in t["replicate"]
    # t_transp está implementado desde 2026-12-04 (scripts/analyze_transparency.py)
    assert t["comparison"]["planned"] is False and t["comparison"]["control"]["status_raw"] == "parcial"
    (tmp_path / "op.json").write_text(json.dumps({"langs": {"fr": {"H_PG": {"type": {"value": 1.0, "ci": [0.9, 1.1]}}}}}), encoding="utf-8")
    monkeypatch.setattr(project, "OPACITY_JSON", tmp_path / "op.json")
    assert results.transparency()["opacity"]["values"]["fr"]["value"] == 1.0


# ---------------------------------------------------------------------------
# Datos en disco y vistas
# ---------------------------------------------------------------------------


def test_status_dice_que_falta(client, tmp_path, monkeypatch):
    from api import data, lexicon

    monkeypatch.setattr(lexicon, "AUDIOS", tmp_path / "audios")
    monkeypatch.setattr(data, "LETTERS", tmp_path / "letters")
    monkeypatch.setattr(data, "LEXICON", tmp_path / "lexicon")
    s = client.get("/api/status").json()
    whats = " ".join(m["what"] for m in s["missing"])
    assert "Fonemas · cortes de MSWC (es)" in whats and "Imágenes de letras" in whats and "Reglas por letra (en)" in whats
    assert "gtts" not in json.dumps(s).lower() and "official" not in s


def test_letras_por_idioma(client, tmp_path, monkeypatch):
    from api import data

    monkeypatch.setattr(data, "LETTERS", tmp_path / "letters")
    monkeypatch.setattr(data, "LEXICON", tmp_path / "lexicon")
    _write(tmp_path / "lexicon" / "es" / "units.json", {"letters": [{"id": "l_00", "letter": "a"}, {"id": "l_01", "letter": "ñ"}]})
    (tmp_path / "letters" / "test" / "noto").mkdir(parents=True)
    (tmp_path / "letters" / "test" / "noto" / "00f1_00.png").write_bytes(b"\x89PNG\r\n")
    _write(tmp_path / "letters" / "index.tsv", "file\tletter\tcodepoint\tsplit\tgroup\tgroup_kind\tfont\tsize\trotation\tdx\tdy\tnoise\tseed\n"
           "test/noto/00f1_00.png\tñ\t00f1\ttest\tnoto\tsans\tN.ttf\t30\t0\t0\t0\t0\t0\n"
           "train/x/00e9_00.png\té\t00e9\ttrain\tx\tsans\tX.ttf\t30\t0\t0\t0\t0\t0\n")
    _write(tmp_path / "letters" / "manifest.json", {"created": "x", "script": "scripts/render_letters.py", "split": {"test": ["noto"]}, "groups": {"noto": {"kind": "sans"}}})
    l = client.get("/api/letters", params={"lang": "es"}).json()
    assert [x["letter"] for x in l["letters"]] == ["a", "ñ"] and l["n_images"] == 1 and l["manifest"]["split"] == {"test": ["noto"]}
    s = client.get("/api/letters/samples", params={"lang": "es", "letter": "ñ", "split": "test"}).json()
    assert s["samples"][0]["file"] == "test/noto/00f1_00.png"
    assert client.get("/api/letters/image", params={"file": "test/noto/00f1_00.png"}).status_code == 200
    assert client.get("/api/letters/image", params={"file": "../index.tsv"}).status_code == 404


def test_paper_en_secciones(client):
    p = client.get("/api/paper").json()
    if not p["exists"]:
        pytest.skip("sin paper/paper.html")
    titles = [s["title"] for s in p["sections"]]
    assert any(t.startswith("3.2") and "TinyEyes" in t for t in titles)
    assert client.get("/api/paper/html").headers["content-type"].startswith("text/html")


def test_proceso_letra_sonido_palabra_con_jueces(client):
    p = client.get("/api/project/process").json()
    edges = {(e["from"], e["to"]): e["kind"] for e in p["edges"]}
    # letra suelta → sonido imaginado por regla → serie → palabra; sin TinySpeller
    assert [k for k in edges if edges[k] == "flow"] == [("letter", "eyes"), ("eyes", "phon"), ("phon", "reader"), ("reader", "word")]
    assert edges[("judge1", "phon")] == "judge" and edges[("judge2", "word")] == "judge"
    judges = [n for n in p["nodes"] if n["role"] == "juez"]
    assert len(judges) == 2 and all(n["frozen"] for n in judges)
    assert not any("speller" in n["id"] or "Speller" in n["title"] for n in p["nodes"])
    from api import schema

    assert all(n["step"] in schema.STEPS_BY_ID for n in p["nodes"] if n.get("step"))
    if p["steps"]:  # del paper (§3.1–3.4)
        assert [s["key"] for s in p["steps"]] == ["3.1", "3.2", "3.3", "3.4"] and p["source"]["file"] == "paper/paper.html"
        assert len(p["losses"]) >= 1


def test_metodo_desde_el_paper(client):
    m = client.get("/api/project/method").json()
    if not m["paper"]:
        pytest.skip("sin paper/paper.html")
    assert m["conditions"]["header"][0] == "Condición"
    assert any(s["title"].startswith("5.") for s in m["sections"])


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


def test_espacios_latentes(client, tmp_path, monkeypatch):
    from api import latent

    monkeypatch.setattr(latent, "LATENT_DIR", tmp_path / "latent")
    assert client.get("/api/results/latent").json()["available"] is False
    assert client.get("/api/results/latent/es").status_code == 404
    assert client.get("/api/results/latent/xx").status_code == 404
    (tmp_path / "latent").mkdir()
    (tmp_path / "latent" / "summary.json").write_text(json.dumps({"phonemes": {}, "provenance": {"commit": "x"}}))
    (tmp_path / "latent" / "es.json").write_text(json.dumps(
        {"language": "es", "phonemes": {"classes": ["a"], "linkage": [[0, 1]]}, "words": {}, "reader_errors": {}}))
    s = client.get("/api/results/latent").json()
    assert s["available"] and "provenance" not in s
    d = client.get("/api/results/latent/es").json()
    assert d["phonemes"]["classes"] == ["a"] and "linkage" not in d["phonemes"]
