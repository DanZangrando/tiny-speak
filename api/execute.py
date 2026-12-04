"""Corre una tarea: `python -m api.execute <run_id>`.

Lo lanza el worker en un proceso aparte (uno por tarea), con la salida
redirigida a runs/<id>/log.txt. Escribe progreso, procedencia y resultado en disco.
"""
from __future__ import annotations

import sys
import time
import traceback

from api import jobs, runs, schema


def execute(run_id: str) -> dict:
    d = runs.run_dir(run_id)
    st = runs.get(run_id)
    if st is None:
        raise KeyError(run_id)
    started = runs.now()
    runs.update(run_id, status="running", started=started, progress=0.0, message="Empezando", pid=None)
    step = schema.STEPS_BY_ID.get(st["step"])
    cfg_folder = {"judge": "judges", "centroids": "judges", "eyes": "eyes", "reader": "reader"}.get(step.runner if step else "", "")
    try:
        command = jobs.command_for(st)[0]
    except KeyError:
        command = None
    prov = {
        **runs.git_info(),
        "params": st["params"], "language": st.get("language"), "seed": st.get("seed"),
        "config": st.get("config"), "config_file": f"configs/{cfg_folder}/{st.get('config')}.json" if cfg_folder else None,
        "config_sha256_16": runs.config_hash(cfg_folder, st.get("config") or "") if cfg_folder else None,
        "command": command, "output_dir": st.get("output_dir"),
        "input_dirs": st.get("inputs") or {},
        # Jueces usados sin pasar la compuerta (allow_unvalidated_judge explícito al crear la corrida)
        "unvalidated_judges": st.get("unvalidated_judges") or {},
        # Árbol de git con cambios permitido explícitamente: el lanzador guarda git_diff.patch
        "allow_dirty": bool(st.get("allow_dirty")),
        "versions": runs.versions(), "started": started, "finished": None,
    }
    runs.write_json(d / "provenance.json", prov)

    last = [0.0]

    def progress(frac: float, msg: str) -> None:
        t = time.monotonic()
        if frac < 1.0 and t - last[0] < 0.5:
            return
        last[0] = t
        runs.update(run_id, progress=max(0.0, min(1.0, float(frac))), message=msg)

    ctx = jobs.Ctx(run_id=run_id, run_dir=d, status=st, progress=progress)
    try:
        outputs = jobs.executor_for(st["step"])(ctx)
    except InterruptedError:
        fin = runs.now()
        runs.write_json(d / "provenance.json", {**prov, "finished": fin})
        return runs.update(run_id, status="cancelled", finished=fin, message="Cancelada")
    except BaseException as exc:  # noqa: BLE001 - se informa en la interfaz
        traceback.print_exc()
        fin = runs.now()
        runs.write_json(d / "provenance.json", {**prov, "finished": fin})
        return runs.update(run_id, status="failed", finished=fin, error=f"{type(exc).__name__}: {exc}",
                           message="Falló")
    fin = runs.now()
    runs.write_json(d / "provenance.json", {**prov, "finished": fin})
    return runs.update(run_id, status="done", finished=fin, progress=1.0, message="Terminada", outputs=outputs or {})


if __name__ == "__main__":
    final = execute(sys.argv[1])
    sys.exit(0 if final.get("status") in ("done", "cancelled") else 1)
