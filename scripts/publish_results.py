"""Publica el paquete de resultados de una corrida del experimento: se mira sin GPU, sin torch y sin la API.

Con TINYSPEAK_WORKSPACE apuntando a la corrida, levanta la app FastAPI con TestClient (sin worker
ni cómputo) y guarda las respuestas GET que usan las páginas de resultados, una por consulta:

  corridas/<ID>/paquete/
    api/<clave>.json        respuesta de /api/<clave> (api/package_key.py; la misma clave en TypeScript)
    experiments/**.png|svg  figuras de la corrida (misma ruta que en la corrida: el paper las encuentra)
    paper/paper.html        el paper (sus figuras apuntan a ../experiments/…)
    paper/paper.pdf
    manifest.json           manifiesto del experimento + fecha de publicación + sha256 de cada archivo

Después copia el paquete a web/public/paquete/<ID>/ (lo lee la web en modo «resultados») y, si existe
el visor estático (visor/index.html), a visor/paquete/<ID>/; y actualiza los índices:
  index.json          corridas EXP publicadas (versionado; la última citable es la de por defecto)
  index-pruebas.json  corridas PRUEBA (no se versionan: .gitignore)

Qué se publica:
- una corrida EXP sólo si está completa, o si este script es su última etapa («paquete») y todas las
  anteriores están hechas (así la llama scripts/run_experiment.py);
- una corrida PRUEBA en cualquier estado, marcada como prueba (no citable).

Uso:
  .venv/bin/python scripts/publish_results.py                     # la de TINYSPEAK_WORKSPACE, o el último EXP completo
  .venv/bin/python scripts/publish_results.py --experiment EXP-001
  .venv/bin/python scripts/publish_results.py --experiment PRUEBA-002

No importa torch ni corre ningún modelo: sólo lee lo que dejaron las etapas.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
from datetime import datetime
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import workspace  # noqa: E402  (no carga torch)

AVISO = ("Las imágenes son para mirar; las cifras salen de las tablas: los JSON de api/, que son las respuestas de la "
         "API sobre los informes de test de esta corrida.")
PAPER_STAGE = "paquete"
_ID = re.compile(r"^(EXP|PRUEBA)-\d{3,}$")
WEIGHTS = ("*.ckpt", "*.pt")
LOG_LINES = 200  # últimas líneas del log de cada etapa que van al paquete


# ---------------------------------------------------------------------------
# Qué corrida y si se puede publicar
# ---------------------------------------------------------------------------


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_manifest(ws: Path) -> dict:
    p = ws / "manifest.json"
    if not p.is_file():
        raise SystemExit(f"{ws}: no tiene manifest.json (no es una corrida de scripts/run_experiment.py)")
    return json.loads(p.read_text(encoding="utf8"))


def choose(experiment: str | None, corridas: Path) -> Path:
    env = os.environ.get("TINYSPEAK_WORKSPACE")
    if env:
        ws = workspace.base()
        if experiment and experiment != ws.name:
            raise SystemExit(f"TINYSPEAK_WORKSPACE apunta a {ws.name} y se pidió {experiment}")
        return ws
    if experiment:
        if not _ID.match(experiment):
            raise SystemExit(f"{experiment}: el nombre tiene que ser EXP-NNN o PRUEBA-NNN")
        return corridas / experiment
    done = []
    for m in sorted(corridas.glob("EXP-*/manifest.json")):
        d = json.loads(m.read_text(encoding="utf8"))
        if d.get("status") == "completa":
            done.append(m.parent)
    if not done:
        raise SystemExit("No hay ninguna corrida EXP completa en corridas/. Indicá una con --experiment.")
    return done[-1]


def publishable(m: dict) -> tuple[bool, str, str]:
    """(se publica, estado que se muestra, nota). Ver el docstring del módulo."""
    status = m.get("status")
    stages = m.get("stages", [])
    if status == "completa":
        return True, "completa", ""
    before = [s for s in stages if s.get("id") != PAPER_STAGE]
    last = stages[-1] if stages else {}
    in_last_stage = (status == "en_curso" and last.get("id") == PAPER_STAGE and last.get("status") == "en_curso"
                     and all(s.get("status") == "hecha" for s in before))
    if in_last_stage:
        return True, "completa", f"publicado durante la última etapa («{PAPER_STAGE}»), con todas las anteriores hechas"
    if m.get("kind") == "prueba":
        return True, str(status), "corrida de prueba: pocas épocas, no citable"
    return False, str(status), (f"la corrida {m.get('id')} está «{status}»: sólo se publica un experimento completo "
                                "(una corrida fallida o interrumpida no se retoma: hay que correr otra)")


# ---------------------------------------------------------------------------
# Git, sin contar el paquete
# ---------------------------------------------------------------------------


def git_publication(exp_id: str) -> dict:
    """Estado del repo al publicar. «Limpio» se mide sin contar el paquete (siempre está modificado)."""
    def git(*a: str) -> str:
        try:
            return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True, timeout=10).stdout
        except (OSError, subprocess.SubprocessError):
            return ""

    ignore = ("web/public/paquete/", "visor/", f"corridas/{exp_id}/", "experiments/")
    status = [l for l in git("status", "--porcelain").splitlines() if l.strip()]

    def path_of(line: str) -> str:
        p = line[3:]
        return p.split(" -> ")[-1].strip('"')

    others = [l for l in status if not path_of(l).startswith(ignore)]
    return {"commit": git("rev-parse", "HEAD").strip() or None, "branch": git("rev-parse", "--abbrev-ref", "HEAD").strip() or None,
            "dirty": bool(others), "changes": others[:50],
            "dirty_scope": "sin contar el paquete (web/public/paquete/, visor/), la corrida misma ni informes nuevos de experiments/"}


# ---------------------------------------------------------------------------
# Las consultas que usan las páginas (web/app/**): mismas rutas y parámetros que el front end
# ---------------------------------------------------------------------------

STATIC = [
    "/api/meta", "/api/steps", "/api/pipeline",
    "/api/project/hypothesis", "/api/project/process", "/api/project/method", "/api/project/plan", "/api/project/decisions",
    "/api/paper",
    "/api/results/transparency", "/api/results/latent",
    "/api/reports/judges", "/api/reports/judges?judge=words", "/api/reports/judges?judge=phonemes",
    "/api/reports/eyes", "/api/reports/reader",
    "/api/data/plan", "/api/data/pilot", "/api/data/lexicon", "/api/data/opacity", "/api/data/voices",
]


def per_language(lang: str, lexicon: dict | None) -> list[str]:
    out = [
        f"/api/results/latent/{lang}",                                  # resultados/espacios
        f"/api/letters?lang={lang}", f"/api/rules/{lang}?limit=1",      # datos/letras
        f"/api/phonemes/{lang}", f"/api/lexicon/{lang}?limit=1",        # datos/fonemas
        f"/api/lexicon/{lang}?kind=words&limit=50&offset=0",            # datos/diccionario (primera página)
        f"/api/data/opacity/letters?lang={lang}",                       # datos/vocabulario
        f"/api/data/lexicon/vocab?lang={lang}&limit=400",
    ]
    for split in ("train", "val", "test", ""):                         # datos/reglas (primera página)
        out.append(f"/api/rules/{lang}?split={split}&limit=50&offset=0")
    splits = ((lexicon or {}).get("langs", {}).get(lang) or {}).get("splits") or {}
    out += [f"/api/data/lexicon/vocab?lang={lang}&split={s}&limit=400" for s in splits]
    return out


# ---------------------------------------------------------------------------
# Publicación
# ---------------------------------------------------------------------------


def sanitize(text: str, ws: Path, exp_id: str) -> str:
    """Sin datos de esta PC: la carpeta de la corrida y la raíz del repo pasan a relativas y el nombre
    del equipo (host.node del manifiesto, que suele llevar el del usuario) se omite."""
    text = text.replace(str(ws) + "/", f"corridas/{exp_id}/").replace(str(ws), f"corridas/{exp_id}")
    text = text.replace(str(ROOT) + "/", "").replace(str(ROOT), ".")
    text = _NODE.sub(r'\1"(omitido)"', text)
    node = platform.node()
    return text.replace(node, "(equipo)") if len(node) >= 6 else text


_NODE = re.compile(r'("node":\s*)"[^"]*"')


_ABS = re.compile(r'"(/(?:home|Users|tmp|mnt|media)/[^"]*|[A-Za-z]:\\\\[^"]*)"')


def absolute_paths(folder: Path) -> dict:
    """Rutas absolutas que quedaron en los JSON (de informes escritos en otra carpeta): {archivo: n}."""
    out = {}
    for p in sorted(folder.rglob("*.json")):
        n = len(_ABS.findall(p.read_text(encoding="utf8")))
        if n:
            out[str(p.relative_to(folder))] = n
    return out


def dump(obj, ws: Path, exp_id: str) -> str:
    return sanitize(json.dumps(obj, ensure_ascii=False, indent=1), ws, exp_id) + "\n"


def collect(out: Path, ws: Path, exp_id: str) -> tuple[dict, list[dict]]:
    """Corre las consultas contra la app con TestClient y escribe out/api/<archivo>."""
    from fastapi.testclient import TestClient

    from api.main import app
    from api.docs import DOCS
    from api.package_key import package_file, package_key

    client = TestClient(app)
    api_dir = out / "api"
    api_dir.mkdir(parents=True)
    done: dict[str, dict] = {}
    missing: list[dict] = []

    def get(path: str):
        key = package_key(path)
        if key in done:
            return None
        r = client.get("/api/" + key)
        if r.status_code != 200 or "json" not in r.headers.get("content-type", ""):
            try:
                detail = r.json().get("detail")
            except ValueError:
                detail = r.text[:200]
            missing.append({"key": key, "status": r.status_code, "detail": sanitize(str(detail), ws, exp_id)})
            done[key] = {"status": r.status_code}
            return None
        data = r.json()
        name = package_file(key)
        (api_dir / name).write_text(dump(data, ws, exp_id), encoding="utf8")
        done[key] = {"status": 200, "file": f"api/{name}"}
        return data

    meta = get("/api/meta") or {}
    for p in STATIC[1:]:
        get(p)
    for doc in DOCS:
        get(f"/api/docs/{doc}")
    f = done.get(package_key("/api/data/lexicon"), {}).get("file")
    lexicon = json.loads((out / f).read_text(encoding="utf8")) if f else None
    for lang in [l["code"] for l in meta.get("languages", [])]:
        for p in per_language(lang, lexicon):
            get(p)
    # Informes de test: la lista de cada paso y el detalle de cada fila
    for step in ("judges", "eyes", "reader"):
        f = done.get(package_key(f"/api/reports/{step}"), {}).get("file")
        rows = json.loads((out / f).read_text(encoding="utf8")).get("rows", []) if f else []
        for row in rows:
            if row.get("id"):
                get(f"/api/reports/{step}/detail?id={row['id']}")
    # Las últimas líneas del log de cada etapa (página Experimento)
    for s in (get(f"/api/experiments/{exp_id}") or {}).get("stages", []):
        if s.get("log"):
            get(f"/api/experiments/{exp_id}/log?stage={s['id']}&lines={LOG_LINES}")
    # El paper entero (HTML, no JSON)
    r = client.get("/api/paper/html")
    if r.status_code == 200:
        (out / "paper").mkdir(exist_ok=True)
        # El paper del repo toma las figuras de ../corridas/<ID>/experiments/; en el paquete están en ../experiments/
        html = sanitize(r.text, ws, exp_id).replace(f"../corridas/{exp_id}/experiments/", "../experiments/")
        (out / "paper" / "paper.html").write_text(html, encoding="utf8")
    else:
        missing.append({"key": "paper/html", "status": r.status_code, "detail": "falta paper/paper.html"})
    return done, missing


def copy_figures(out: Path, ws: Path) -> list[str]:
    figs = []
    rec = ws / "experiments"
    # PNG y SVG: las figuras del paper (experiments/figuras/) son SVG
    for png in sorted([*rec.rglob("*.png"), *rec.rglob("*.svg")]) if rec.exists() else []:
        rel = png.relative_to(ws)
        (out / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(png, out / rel)
        figs.append(str(rel))
    return figs


def weights(ws: Path) -> dict:
    """Huella de los pesos de la corrida (runs/ no se versiona; la huella sí)."""
    out = {}
    runs = ws / "runs"
    for pat in WEIGHTS:
        for p in sorted(runs.rglob(pat)) if runs.exists() else []:
            out[str(p.relative_to(ws))] = sha256(p)
    return dict(sorted(out.items()))


def versions() -> dict:
    v = {"python": platform.python_version()}
    for pkg in ("fastapi", "starlette", "pydantic", "torch", "numpy"):
        try:
            v[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            v[pkg] = None
    return v


def index_entry(pub: dict) -> dict:
    e = pub["experiment"]
    return {"id": pub["id"], "kind": pub["kind"], "citable": pub["citable"], "status": pub["status_publicado"],
            "started": e.get("started"), "finished": pub["finished"], "published": pub["published"],
            "commit": (e.get("git") or {}).get("commit"), "dirty": (e.get("git") or {}).get("dirty"),
            "note": e.get("note") or "", "config": (e.get("config") or {}).get("name")}


def update_index(dest: Path, entry: dict) -> Path:
    """index.json (EXP, versionado) o index-pruebas.json (PRUEBA, no versionado) en dest."""
    name = "index.json" if entry["kind"] == "experimento" else "index-pruebas.json"
    p = dest / name
    try:
        idx = json.loads(p.read_text(encoding="utf8"))
    except (OSError, ValueError):
        idx = {}
    runs = [r for r in idx.get("runs", []) if r.get("id") != entry["id"] and (dest / r.get("id", "")).is_dir()]
    runs.append(entry)
    runs.sort(key=lambda r: r["id"], reverse=True)
    citable = [r for r in runs if r.get("citable")]
    idx = {"_doc": "Corridas publicadas (scripts/publish_results.py). La web en modo «resultados» las lista; "
                   "por defecto, la última citable." if name == "index.json" else
                   "Corridas de prueba publicadas: no citables, no se versionan.",
           "default": (citable or runs)[0]["id"], "runs": runs}
    dest.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(idx, ensure_ascii=False, indent=1) + "\n", encoding="utf8")
    return p


def install(src: Path, dest_root: Path, entry: dict) -> Path:
    target = dest_root / entry["id"]
    tmp = dest_root / f".{entry['id']}.tmp"
    dest_root.mkdir(parents=True, exist_ok=True)
    shutil.rmtree(tmp, ignore_errors=True)
    shutil.copytree(src, tmp)
    shutil.rmtree(target, ignore_errors=True)
    tmp.replace(target)
    update_index(dest_root, entry)
    return target


def republication(m: dict, exp_id: str, motivo: str | None) -> dict | None:
    """Si se publica fuera de la etapa «paquete» de la propia corrida (que ya terminó), es una
    republicación: exige un motivo y deja fecha, motivo y la huella y el commit del paper que lleva."""
    inside_run = os.environ.get("TINYSPEAK_EXPERIMENT_ID") == exp_id
    done = any(s.get("id") == PAPER_STAGE and s.get("status") == "hecha" for s in m.get("stages", []))
    if inside_run or not done:
        return None
    if not motivo:
        raise SystemExit(f"{exp_id} ya publicó su paquete: republicar exige --motivo (queda en el manifiesto del paquete)")

    def git(*a: str) -> str:
        return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True, timeout=10).stdout.strip()

    pdf, html = ROOT / "paper" / "paper.pdf", ROOT / "paper" / "paper.html"
    return {"fecha": datetime.now().isoformat(timespec="seconds"), "motivo": motivo,
            "paper_html_sha256": sha256(html) if html.is_file() else None,
            "paper_pdf_sha256": sha256(pdf) if pdf.is_file() else None,
            # El commit que ya tiene los dos archivos tal como se publican: el último que tocó alguno
            "paper_commit": git("log", "-1", "--format=%H", "--", "paper/paper.html", "paper/paper.pdf") or None,
            "paper_sin_commitear": bool(git("status", "--porcelain", "--", "paper/"))}


def publish(ws: Path, web_dest: Path | None, visor_dest: Path | None, motivo: str | None = None) -> dict:
    ws = ws.resolve()
    m = read_manifest(ws)
    exp_id = m.get("id") or ws.name
    ok, shown, note = publishable(m)
    if not ok:
        raise SystemExit(f"No se publica: {note}")
    repub = republication(m, exp_id, motivo)
    os.environ["TINYSPEAK_WORKSPACE"] = str(ws)  # antes de importar la API: lee runs/ y experiments/ de la corrida
    os.environ["TINYSPEAK_CORRIDAS_DIR"] = str(ws.parent)  # /api/experiments/<ID> (manifiesto y logs)
    if "api.reports" in sys.modules and Path(sys.modules["api.reports"].BASE).resolve() != ws:
        raise SystemExit("la API ya se importó con otra carpeta: correr publish_results.py en su propio proceso")

    out = ws / "paquete"
    tmp = ws / ".paquete.tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir()
    queries, missing = collect(tmp, ws, exp_id)
    figures = copy_figures(tmp, ws)
    pdf = ROOT / "paper" / "paper.pdf"
    if pdf.is_file():
        (tmp / "paper").mkdir(exist_ok=True)
        shutil.copy2(pdf, tmp / "paper" / "paper.pdf")

    experiment = json.loads(sanitize(json.dumps(m, ensure_ascii=False), ws, exp_id))
    experiment.pop("pid", None)
    for s in experiment.get("stages", []):
        if s.get("id") == PAPER_STAGE and s.get("status") == "en_curso":
            s["status"] = "esta publicación"
    files = {}
    for p in sorted(tmp.rglob("*")):
        if p.is_file():
            files[str(p.relative_to(tmp))] = {"sha256": sha256(p), "bytes": p.stat().st_size}
    pub = {
        "paquete_version": 1,
        "id": exp_id, "kind": m.get("kind"), "citable": bool(m.get("citable")) and m.get("kind") == "experimento",
        "status_publicado": shown, "status_note": note,
        # Fin de la corrida: el del manifiesto o, si se publica en su última etapa, el de la etapa anterior
        "finished": m.get("finished") or (max((st.get("finished") or "" for st in m.get("stages", [])), default="") or None
                                          if shown == "completa" else None),
        "published": datetime.now().isoformat(timespec="seconds"),
        "aviso": AVISO,
        "experiment": experiment,
        "publicacion": {"script": "scripts/publish_results.py", "git": git_publication(exp_id), "versions": versions(),
                        "torch_importado": "torch" in sys.modules},
        "pesos": weights(ws),
        "resumen": {"consultas": sum(1 for q in queries.values() if q.get("status") == 200), "faltan": len(missing),
                    "figuras": len(figures)},
        "figuras": figures,
        "consultas": queries,
        "faltan": missing,
        "files": files,
    }
    leftovers = absolute_paths(tmp)
    pub["publicacion"]["rutas_absolutas"] = leftovers
    if repub:
        # Historial: las republicaciones anteriores (corridas/<ID>/republicaciones.jsonl) más ésta
        hist = ws / "republicaciones.jsonl"
        previous = [json.loads(l) for l in hist.read_text(encoding="utf8").splitlines() if l.strip()] if hist.is_file() else []
        pub["republicaciones"] = previous + [repub]
        pub["status_note"] = ((pub.get("status_note") or "") + f" Republicado el {repub['fecha']}: {repub['motivo']}").strip()
        with hist.open("a", encoding="utf8") as fh:
            fh.write(json.dumps(repub, ensure_ascii=False) + "\n")
    (tmp / "manifest.json").write_text(json.dumps(pub, ensure_ascii=False, indent=1) + "\n", encoding="utf8")
    shutil.rmtree(out, ignore_errors=True)
    tmp.replace(out)

    entry = index_entry(pub)
    targets = []
    for dest in (web_dest, visor_dest):
        if dest is not None:
            targets.append(str(install(out, dest, entry)))
    print(f"{exp_id}: {len([q for q in queries.values() if q.get('status') == 200])} consultas, "
          f"{len(missing)} sin datos, {len(figures)} figuras → {out}")
    for t in targets:
        print(f"  copiado a {t}")
    if leftovers:
        print(f"AVISO: quedan rutas absolutas en {len(leftovers)} archivos (informes escritos fuera de esta carpeta): "
              "ver publicacion.rutas_absolutas en el manifiesto", file=sys.stderr)
    if pub["publicacion"]["torch_importado"]:
        print("AVISO: se importó torch durante la publicación (no debería)", file=sys.stderr)
    return pub


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--experiment", help="EXP-NNN o PRUEBA-NNN (por defecto: TINYSPEAK_WORKSPACE o el último EXP completo)")
    ap.add_argument("--web", type=Path, default=ROOT / "web" / "public" / "paquete",
                    help="dónde copiar el paquete para la web (por defecto web/public/paquete)")
    ap.add_argument("--visor", type=Path, default=ROOT / "visor",
                    help="visor estático (por defecto visor/): se copia a <visor>/paquete si existe <visor>/index.html")
    ap.add_argument("--sin-copia", action="store_true", help="sólo corridas/<ID>/paquete, sin copiar a la web ni al visor")
    ap.add_argument("--motivo", help="obligatorio al republicar una corrida que ya publicó: queda en el manifiesto del paquete")
    args = ap.parse_args(argv)
    ws = choose(args.experiment, workspace.CORRIDAS)
    web = None if args.sin_copia else args.web
    visor = None if args.sin_copia or not (args.visor / "index.html").is_file() else args.visor / "paquete"
    publish(ws, web, visor, args.motivo)


if __name__ == "__main__":
    main()
