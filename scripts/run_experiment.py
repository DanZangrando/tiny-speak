"""Corre el experimento completo de punta a punta, con un número de corrida (EXP-NNN).

Es la única forma de producir resultados citables. Cada corrida:
- exige el árbol de git limpio (el commit queda en el manifiesto);
- toma el número siguiente y crea corridas/EXP-NNN/ (nunca pisa una corrida existente);
- corre todas las etapas de configs/experiment/<nombre>.json en orden, cada una en su proceso, con
  TINYSPEAK_WORKSPACE apuntando a esa carpeta: ningún paso lee resultados de otra corrida ni de la
  exploración (workspace.py). Sólo se leen las entradas fijas, cuya huella queda en el manifiesto;
- si una etapa falla, la corrida queda «fallida» y no se retoma: hay que empezar una nueva;
- termina publicando el paquete de resultados (JSON, figuras, paper) que se mira sin GPU.

Para explorar con otros parámetros siguen los lanzadores de cada paso (run_judge.py, run_step.py)
y la app: escriben en runs/ y experiments/, fuera de las corridas del experimento.

Uso:
  .venv/bin/python scripts/run_experiment.py                 # configs/experiment/completo.json
  .venv/bin/python scripts/run_experiment.py --prueba        # pocas épocas, PRUEBA-NNN, no citable
  .venv/bin/python scripts/run_experiment.py --prueba --hasta espacios   # prueba hasta una etapa
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
import platform
import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from workspace import CORRIDAS  # noqa: E402

INPUTS = ("vocab.tsv", "align.tsv", "units.json")


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fixed_inputs(langs: list) -> dict:
    """Huellas de las entradas fijas que no cambia ninguna etapa: el léxico, los índices de audio
    (cada uno lista sus clips: si cambia un clip o la partición, cambia la huella) y las fuentes."""
    sys.path.insert(0, str(ROOT / "scripts"))
    from render_letters import FONT_GROUPS  # noqa: PLC0415

    audio = {lang: {p.parent.name: sha256(p) for p in sorted((ROOT / "data" / "audios" / lang).glob("*/index.tsv"))}
             for lang in langs}
    fonts = {f: (sha256(Path(f)) if Path(f).is_file() else None)
             for _, files in FONT_GROUPS.values() for f in files}
    return {"lexicon": {lang: {f: sha256(ROOT / "data" / "lexicon" / lang / f) for f in INPUTS} for lang in langs},
            "audio_index": audio, "fonts": fonts}


def git_state() -> dict:
    from utils.provenance import git_info  # noqa: PLC0415  (sólo git; utils.provenance no carga torch)

    g = git_info(ROOT)
    return {"commit": g["commit"], "branch": g["branch"], "dirty": g["dirty"], "status": g["status"]}


def next_id(prefix: str) -> str:
    CORRIDAS.mkdir(exist_ok=True)
    nums = [int(m.group(1)) for d in CORRIDAS.iterdir() if (m := re.fullmatch(rf"{prefix}-(\d+)", d.name))]
    return f"{prefix}-{max(nums, default=0) + 1:03d}"


def expand(stage: dict, langs: list, ws: Path) -> list[list[str]]:
    """Las líneas de comando de una etapa: {langs} → varios argumentos; for_each → una por combinación."""
    def subst(tokens, env):
        out = []
        for t in tokens:
            if t == "{langs}":
                out += langs
            else:
                out.append(t.format(ws=ws, **env))
        return out

    fe = stage.get("for_each")
    if not fe:
        return [subst(stage["cmd"], {})]
    keys, values = [], []
    for k, v in fe.items():
        keys.append(k)
        values.append(langs if v == "{langs}" else v)
    cmds = []
    for combo in itertools.product(*values):
        env = {}
        for k, v in zip(keys, combo):
            if k == "judge_seed":
                env["judge"], env["seed"] = v
            else:
                env[k] = v
        cmds.append(subst(stage["cmd"], env))
    return cmds


def gpu() -> str | None:
    try:
        return subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                              capture_output=True, text=True, timeout=10).stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def alive(pid) -> bool:
    try:
        os.kill(int(pid), 0)
        return True
    except (OSError, TypeError, ValueError):
        return False


def check_others() -> None:
    """Nunca dos corridas a la vez; una que quedó «en_curso» sin proceso vivo se marca interrumpida."""
    for m in sorted(CORRIDAS.glob("*/manifest.json")):
        d = json.loads(m.read_text(encoding="utf8"))
        if d.get("status") != "en_curso":
            continue
        if alive(d.get("pid")):
            raise SystemExit(f"{d['id']} está corriendo (pid {d.get('pid')}): esperar a que termine")
        d.update(status="interrumpida", interrupted_detected=datetime.now().isoformat(timespec="seconds"))
        m.write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf8")
        print(f"{d['id']}: quedó sin terminar; se marca interrumpida (no se retoma)", flush=True)


def write(manifest: dict, ws: Path) -> None:
    tmp = ws / "manifest.json.tmp"
    tmp.write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf8")
    tmp.replace(ws / "manifest.json")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", nargs="?", default="completo", help="configs/experiment/<nombre>.json")
    ap.add_argument("--prueba", action="store_true", help="pocas épocas; corrida PRUEBA-NNN, no citable")
    ap.add_argument("--hasta", help="(sólo prueba) detenerse después de esta etapa")
    ap.add_argument("--nota", default="", help="una línea que queda en el manifiesto")
    args = ap.parse_args(argv)
    if args.hasta and not args.prueba:
        raise SystemExit("--hasta sólo vale con --prueba: el experimento corre completo")

    cfg_path = ROOT / "configs" / "experiment" / f"{args.config}.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf8"))
    g = git_state()
    if g["dirty"]:
        raise SystemExit("el árbol de git tiene cambios: commitear antes de correr el experimento")
    if os.environ.get("TINYSPEAK_WORKSPACE"):
        raise SystemExit("TINYSPEAK_WORKSPACE ya está definida: el experimento crea su propia carpeta")
    stage_ids = [s["id"] for s in cfg["stages"]]
    if args.hasta and args.hasta not in stage_ids:
        raise SystemExit(f"--hasta {args.hasta}: no es una etapa ({', '.join(stage_ids)})")

    check_others()
    exp_id = next_id("PRUEBA" if args.prueba else "EXP")
    ws = CORRIDAS / exp_id
    ws.mkdir(parents=True)  # falla si existe: nunca se pisa una corrida
    (ws / "logs").mkdir()
    langs = cfg["langs"]
    manifest = {
        "id": exp_id, "kind": "prueba" if args.prueba else "experimento", "citable": not args.prueba,
        "status": "en_curso", "pid": os.getpid(), "note": args.nota,
        "config": {"name": args.config, "file": str(cfg_path.relative_to(ROOT)), "sha256": sha256(cfg_path), "content": cfg},
        "git": g, "started": datetime.now().isoformat(timespec="seconds"), "finished": None,
        "host": {"node": platform.node(), "python": platform.python_version(), "gpu": gpu()},
        "inputs": fixed_inputs(langs),
        "step_configs": {str(p.relative_to(ROOT)): sha256(p) for p in sorted((ROOT / "configs").rglob("*.json"))},
        "argv": sys.argv[1:],
        "stages": [{"id": s["id"], "label": s.get("label", s["id"]), "status": "pendiente"} for s in cfg["stages"]],
    }
    write(manifest, ws)
    env = {**os.environ, "TINYSPEAK_WORKSPACE": str(ws), "TINYSPEAK_EXPERIMENT_ID": exp_id,
           "TINYSPEAK_EXPERIMENT_COMMIT": g["commit"],
           "TINYSPEAK_SMOKE": "1" if args.prueba else "", "PYTHONUNBUFFERED": "1"}
    print(f"{exp_id}: {ws.relative_to(ROOT)} · commit {g['commit'][:7]}", flush=True)

    t_all = time.time()
    for stage, rec in zip(cfg["stages"], manifest["stages"]):
        cmds = expand(stage, langs, ws)
        rec.update(status="en_curso", started=datetime.now().isoformat(timespec="seconds"),
                   commands=[" ".join(c) for c in cmds], log=f"logs/{stage['id']}.log")
        write(manifest, ws)
        print(f"[{exp_id}] {stage['id']}: {rec['label']}", flush=True)
        t0 = time.time()
        rc = 0
        with (ws / rec["log"]).open("w", encoding="utf8") as log:
            for c in cmds:
                log.write(f"$ {' '.join(c)}\n")
                log.flush()
                rc = subprocess.run([sys.executable, *c], cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
                if rc != 0:
                    break
        rec.update(seconds=round(time.time() - t0), returncode=rc,
                   finished=datetime.now().isoformat(timespec="seconds"), status="hecha" if rc == 0 else "fallida")
        if rc != 0:
            manifest.update(status="fallida", failed_stage=stage["id"], finished=rec["finished"],
                            seconds=round(time.time() - t_all))
            write(manifest, ws)
            tail = (ws / rec["log"]).read_text(encoding="utf8").splitlines()[-15:]
            raise SystemExit(f"[{exp_id}] falló la etapa {stage['id']} (código {rc}). Últimas líneas:\n" + "\n".join(tail))
        write(manifest, ws)
        if args.hasta == stage["id"]:
            for r in manifest["stages"]:
                if r["status"] == "pendiente":
                    r["status"] = "omitida (--hasta)"
            break
    if not args.prueba and git_state()["commit"] != g["commit"]:
        manifest["warning"] = "el commit cambió durante la corrida; vale el del inicio"
    manifest.update(status="completa" if not args.hasta else "parcial (prueba)",
                    finished=datetime.now().isoformat(timespec="seconds"), seconds=round(time.time() - t_all))
    write(manifest, ws)
    print(f"[{exp_id}] {manifest['status']} en {manifest['seconds'] // 60} min", flush=True)


if __name__ == "__main__":
    main()
