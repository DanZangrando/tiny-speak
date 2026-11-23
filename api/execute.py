"""Corre una tarea: `python -m api.execute <run_id>`.

Lo lanza el worker en un proceso aparte (uno por tarea), con la salida
redirigida a runs/<id>/log.txt. Escribe progreso, procedencia y resultado en disco.
"""
from __future__ import annotations

import sys
import time
import traceback

from api import jobs, runs


def execute(run_id: str) -> dict:
    d = runs.run_dir(run_id)
    st = runs.get(run_id)
    if st is None:
        raise KeyError(run_id)
    started = runs.now()
    runs.update(run_id, status="running", started=started, progress=0.0, message="Empezando", pid=None)
    prov = {
        **runs.git_info(),
        "params": st["params"], "language": st.get("language"), "seed": st.get("seed"),
        "split_ratios": st.get("split_ratios"), "split_seed": 42 if st.get("kind") == "train" else None,
        "dataset_hash": runs.dataset_hash(),
        "input_runs": st.get("inputs") or {},
        # Jueces usados sin pasar la compuerta (allow_unvalidated_judge explícito al crear la corrida)
        "unvalidated_judges": st.get("unvalidated_judges") or {},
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
