"use client";
import Link from "next/link";
import { useSearchParams } from "next/navigation";
import { Suspense, useCallback, useEffect, useState } from "react";
import { Loading, useAppData } from "@/components/AppData";
import { ApiError, apiGet, apiSend, type Json, type Run } from "@/components/api";
import { JudgeBadge, LangPill, Notice, RunStateBadge } from "@/components/Badges";
import { HistoryCharts, ProgressBar } from "@/components/charts";
import { RunsTable, useRuns } from "@/components/StepRunner";

function Detail({ id }: { id: string }) {
  const { meta } = useAppData();
  const [run, setRun] = useState<Run | null>(null);
  const [hist, setHist] = useState<Json[]>([]);
  const [log, setLog] = useState("");
  const [err, setErr] = useState<string | null>(null);
  const [blocked, setBlocked] = useState<string | null>(null);
  const load = useCallback(() => {
    apiGet<Run>(`/api/runs/${encodeURIComponent(id)}`)
      .then(setRun)
      .catch((e) => setErr(e instanceof ApiError ? e.message : String(e)));
    apiGet(`/api/runs/${encodeURIComponent(id)}/history`).then((h) => setHist(h.rows)).catch(() => undefined);
    apiGet(`/api/runs/${encodeURIComponent(id)}/log`).then((l) => setLog(l.log)).catch(() => undefined);
  }, [id]);
  useEffect(load, [load]);
  const active = run && (run.status === "running" || run.status === "queued");
  useEffect(() => {
    if (!active) return;
    const t = setInterval(load, 2000);
    return () => clearInterval(t);
  }, [active, load]);
  if (err) return <Notice tone="error">{err}</Notice>;
  if (!run) return <Loading />;
  async function act(path: string, body: Json = {}) {
    try {
      await apiSend("POST", path, body);
      setBlocked(null);
      load();
    } catch (e) {
      const text = e instanceof ApiError ? e.message : String(e);
      // Juez sin validar: 409; se ofrece promoverlo igual, de forma explícita
      if (e instanceof ApiError && e.status === 409 && run?.judge_gate) setBlocked(text);
      else setErr(text);
    }
  }
  return (
    <div className="space-y-4">
      <Link href="/entrenamiento/corridas/" className="text-sm underline">
        ← todas las corridas
      </Link>
      <header className="space-y-2">
        <h1 className="font-mono text-lg font-bold break-all">{run.id}</h1>
        <div className="flex flex-wrap items-center gap-2 text-sm">
          <span className="font-semibold">{run.step_label}</span>
          <LangPill code={run.language} />
          {run.seed != null ? <span>semilla {run.seed}</span> : null}
          <RunStateBadge status={run.status} />
          <span className="text-muted">cola {run.queue}</span>
          <JudgeBadge gate={run.judge_gate} forced={!!run.judge_override} />
        </div>
        {run.judge_override ? (
          <Notice tone="warn">
            Promovido a oficial sin pasar la compuerta del juez ({run.judge_override.at}): {(run.judge_override as Json).gate?.reason}
          </Notice>
        ) : null}
        {run.unvalidated_judges && Object.keys(run.unvalidated_judges).length ? (
          <Notice tone="warn">
            Usó como entrada jueces sin validar (allow_unvalidated_judge):{" "}
            {Object.entries(run.unvalidated_judges)
              .map(([mt, j]: [string, Json]) => `${mt} ${j.run_id}`)
              .join(", ")}
            . Sus resultados no se pueden leer como juzgados por un juez válido.
          </Notice>
        ) : null}
        <ProgressBar value={run.progress} color={meta?.run_states?.[run.status]?.color} />
        <p className="text-sm text-muted">{run.message}</p>
        {run.error ? <Notice tone="error">{run.error}</Notice> : null}
        <div className="flex flex-wrap gap-2">
          {active ? (
            <button type="button" onClick={() => act(`/api/runs/${encodeURIComponent(run.id)}/cancel`)} className="rounded border px-3 py-1 text-sm" style={{ borderColor: "#c0392b", color: "#c0392b" }}>
              Cancelar
            </button>
          ) : null}
          {run.status === "done" && run.model_type ? (
            <button type="button" onClick={() => act("/api/models/promote", { ckpt_id: run.id })} className="rounded border px-3 py-1 text-sm" style={{ borderColor: "var(--line)" }}>
              Promover a oficial
            </button>
          ) : null}
        </div>
        {blocked ? (
          <Notice tone="warn">
            <p>{blocked}</p>
            <div className="mt-2 flex flex-wrap gap-2">
              <button
                type="button"
                onClick={() => act("/api/models/promote", { ckpt_id: run.id, allow_unvalidated_judge: true })}
                className="rounded border px-3 py-1 text-sm"
                style={{ borderColor: "#c0392b", color: "#c0392b" }}
              >
                Promover igual, sin validar
              </button>
              <button type="button" onClick={() => setBlocked(null)} className="rounded border px-3 py-1 text-sm" style={{ borderColor: "var(--line)" }}>
                Cancelar
              </button>
            </div>
          </Notice>
        ) : null}
      </header>
      <section className="card p-4">
        <h2 className="mb-2 font-semibold">Historial</h2>
        <HistoryCharts rows={hist} />
      </section>
      <section className="grid gap-4 lg:grid-cols-2">
        <div className="card min-w-0 p-4">
          <h2 className="mb-2 font-semibold">Procedencia</h2>
          <pre className="max-h-96 overflow-auto text-xs">{JSON.stringify(run.provenance ?? { aviso: "Se escribe al empezar." }, null, 1)}</pre>
        </div>
        <div className="card min-w-0 p-4">
          <h2 className="mb-2 font-semibold">Parámetros, entradas y salidas</h2>
          <pre className="max-h-96 overflow-auto text-xs">{JSON.stringify({ params: run.params, inputs: run.inputs, split_ratios: run.split_ratios, outputs: run.outputs }, null, 1)}</pre>
        </div>
      </section>
      <section className="card min-w-0 p-4">
        <h2 className="mb-2 font-semibold">Log (últimas líneas)</h2>
        <pre className="max-h-80 overflow-auto text-xs whitespace-pre-wrap">{log || "—"}</pre>
      </section>
    </div>
  );
}

function List() {
  const { runs } = useRuns();
  const { status } = useAppData();
  return (
    <div className="space-y-4">
      <header>
        <h1 className="text-2xl font-bold">Corridas</h1>
        <p className="mt-1 text-muted">
          Cola en disco (runs/&lt;id&gt;/), con dos colas de a una tarea: GPU para entrenamientos y CPU para generar datos. Sobrevive a recargar la página.
        </p>
      </header>
      {status && !status.worker_alive ? (
        <Notice tone="warn">
          El worker no está corriendo: las corridas quedan en cola. Levantalo con <code>.venv/bin/python -m api.worker</code> (o usá <code>python -m api</code>,
          que lo arranca solo).
        </Notice>
      ) : null}
      <section className="card p-4">{runs ? <RunsTable runs={runs} showStep /> : <Loading />}</section>
    </div>
  );
}

function Router() {
  const id = useSearchParams().get("id");
  return id ? <Detail id={id} /> : <List />;
}

export default function CorridasPage() {
  return (
    <Suspense fallback={<Loading />}>
      <Router />
    </Suspense>
  );
}
