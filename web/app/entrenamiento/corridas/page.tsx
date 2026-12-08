"use client";
import Link from "next/link";
import { useSearchParams } from "next/navigation";
import { Suspense, useCallback, useEffect, useState } from "react";
import { Loading, useAppData } from "@/components/AppData";
import { ApiError, apiGet, apiSend, type Json, type Run } from "@/components/api";
import { JudgeBadge, LangPill, Notice, RunStateBadge } from "@/components/Badges";
import { HistoryCharts, ProgressBar } from "@/components/charts";
import { RESULTS_MODE } from "@/components/mode";
import { OnlyProcessing } from "@/components/ResultsMode";
import { RunsTable, useRuns } from "@/components/StepRunner";

function Detail({ id }: { id: string }) {
  const { meta, stepById } = useAppData();
  const [run, setRun] = useState<Run | null>(null);
  const [hist, setHist] = useState<Json[]>([]);
  const [log, setLog] = useState("");
  const [err, setErr] = useState<string | null>(null);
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
      load();
    } catch (e) {
      setErr(e instanceof ApiError ? e.message : String(e));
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
          {run.config ? <code className="text-xs">{run.config}</code> : null}
          <LangPill code={run.language} />
          {run.seed != null ? <span>semilla {run.seed}</span> : null}
          <RunStateBadge status={run.status} />
          <span className="text-muted">cola {run.queue}</span>
          <JudgeBadge gate={run.judge_gate} />
        </div>
        <p className="text-xs text-muted">
          Salidas del lanzador: <code>{run.output_dir ?? "—"}</code>
          {run.allow_dirty ? <span style={{ color: "#c98a12" }}> · lanzada con --allow-dirty (guarda git_diff.patch)</span> : null}
        </p>
        {run.unvalidated_judges && Object.keys(run.unvalidated_judges).length ? (
          <Notice tone="warn">
            Usó como entrada jueces sin validar (allow_unvalidated_judge):{" "}
            {Object.entries(run.unvalidated_judges)
              .map(([k, j]: [string, Json]) => `${k} ${j.dir}`)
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
          {run.status === "done" && stepById(run.step)?.route ? (
            <Link href={`${stepById(run.step)?.route}/`} className="rounded border px-3 py-1 text-sm" style={{ borderColor: "var(--line)" }}>
              Ver su informe de test
            </Link>
          ) : null}
        </div>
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
          <pre className="max-h-96 overflow-auto text-xs">{JSON.stringify({ params: run.params, inputs: run.inputs, output_dir: run.output_dir, outputs: run.outputs }, null, 1)}</pre>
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
          Tareas lanzadas desde la app, en disco (runs/&lt;id&gt;/status.json): cada una corre un lanzador del repo en un proceso aparte, de a una por cola. Sobrevive a
          recargar la página. Las salidas del lanzador quedan en runs/&lt;paso&gt;/&lt;config&gt;/&lt;idioma&gt;/s&lt;semilla&gt;/.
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
  if (RESULTS_MODE) {
    return (
      <div className="space-y-4">
        <h1 className="text-2xl font-bold">Corridas</h1>
        <OnlyProcessing what="Las corridas lanzadas desde la app (y lanzar, cancelar o ver su log)">{null}</OnlyProcessing>
        <p className="text-sm">
          Lo publicado de la corrida del experimento (etapas, duración, logs y figuras) está en{" "}
          <Link className="underline" href="/resultados/experimento/">
            Experimento
          </Link>
          .
        </p>
      </div>
    );
  }
  return (
    <Suspense fallback={<Loading />}>
      <Router />
    </Suspense>
  );
}
