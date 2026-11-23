"use client";
// Página de un paso de entrenamiento (03–07 de Streamlit): entrenar, corridas,
// resultados, laboratorio y arquitectura, como secciones de una misma ruta.
import { useEffect, useState } from "react";
import { useAppData, Loading } from "./AppData";
import { ApiError, apiGet, apiSend, qs, type Json, type Run, type Step } from "./api";
import { ControlBadge, ControlBox, LangPill, Notice } from "./Badges";
import { Heatmap, HistoryCharts, Scatter } from "./charts";
import { groupColor } from "./routes";
import { RunsTable, StepRunner, useRuns } from "./StepRunner";

const TABS = [
  { key: "entrenar", label: "Entrenar" },
  { key: "resultados", label: "Resultados" },
  { key: "laboratorio", label: "Laboratorio" },
  { key: "arquitectura", label: "Arquitectura" },
] as const;

export function StepHeader({ step, accent, sub = false }: { step: Step; accent: string; sub?: boolean }) {
  const { meta } = useAppData();
  const H = sub ? "h3" : "h1";
  return (
    <header className={`${sub ? "" : "mb-6"} space-y-3`}>
      <div>
        <p className="text-xs font-semibold tracking-wider uppercase" style={{ color: accent }}>
          {meta?.pathways?.[step.group]?.label ?? step.group} · nodo <code>{step.node_id}</code>
        </p>
        <H className={`mt-1 font-bold tracking-tight ${sub ? "text-lg" : "text-2xl sm:text-3xl"}`}>{step.label}</H>
        <p className="mt-1 max-w-3xl leading-relaxed text-muted">{step.description}</p>
        {step.node_label ? <p className="mt-1 text-xs text-muted">En pipeline.yaml: {step.node_label}</p> : null}
      </div>
      <ControlBox control={step.control} />
      {step.related_controls.length ? (
        <details className="text-sm">
          <summary className="cursor-pointer text-muted">Controles de los pasos que cubre esta página ({step.related_controls.length})</summary>
          <ul className="mt-2 space-y-2">
            {step.related_controls.map((c: Json) => (
              <li key={c.node_id} className="card p-2.5">
                <div className="flex flex-wrap items-center gap-2">
                  <code className="text-xs">{c.node_id}</code>
                  <ControlBadge control={c} />
                  <span className="text-xs text-muted">{c.label}</span>
                </div>
                {c.detail ? <p className="mt-1 text-xs text-muted">{c.detail}</p> : null}
              </li>
            ))}
          </ul>
        </details>
      ) : null}
    </header>
  );
}

function Section({ title, children }: { title: string; children: React.ReactNode }) {
  return (
    <section className="card p-4 sm:p-5">
      <h2 className="mb-3 text-lg font-semibold">{title}</h2>
      {children}
    </section>
  );
}

function useFetch<T = Json>(url: string | null) {
  const [data, setData] = useState<T | null>(null);
  const [err, setErr] = useState<string | null>(null);
  useEffect(() => {
    if (!url) return;
    const ac = new AbortController();
    setData(null);
    setErr(null);
    apiGet<T>(url, ac.signal)
      .then(setData)
      .catch((e) => {
        if (e?.name !== "AbortError") setErr(e instanceof ApiError ? e.message : String(e));
      });
    return () => ac.abort();
  }, [url]);
  return { data, err };
}

function RunResults({ step, runs }: { step: Step; runs: Run[] }) {
  const done = runs.filter((r) => r.status === "done");
  const [sel, setSel] = useState<string>("");
  const runId = sel || done[0]?.id || null;
  const hist = useFetch(runId ? `/api/results/history${qs({ run: runId })}` : null);
  const conf = useFetch(runId ? `/api/results/confusion${qs({ run: runId })}` : null);
  const rep = useFetch(runId ? `/api/results/report${qs({ run: runId })}` : null);
  const lat = useFetch(runId ? `/api/results/latent${qs({ run: runId })}` : null);
  const smp = useFetch(runId ? `/api/results/samples${qs({ run: runId })}` : null);
  if (!done.length) return <p className="text-sm text-muted">No hay corridas terminadas de este paso. Entrená uno en la sección Entrenar.</p>;
  const chance = conf.data?.chance;
  const chancePct = chance != null ? chance * (step.metric_scale ?? 1) : null;
  return (
    <div className="space-y-5">
      <label className="flex flex-wrap items-center gap-2 text-sm">
        Corrida:
        <select value={runId ?? ""} onChange={(e) => setSel(e.target.value)} className="max-w-full">
          {done.map((r) => (
            <option key={r.id} value={r.id}>
              {r.language} · semilla {r.seed} · {r.id}
            </option>
          ))}
        </select>
      </label>
      {conf.data?.split_note || conf.err ? (
        <Notice tone="warn">{conf.data?.split_note ?? "Evaluado en validación (problema 3 de MIGRACION.md)."}</Notice>
      ) : null}
      <div>
        <h3 className="mb-2 font-semibold">Historial por época</h3>
        {hist.data ? <HistoryCharts rows={hist.data.rows} chancePct={chancePct} /> : <p className="text-sm text-muted">{hist.err ?? "Cargando…"}</p>}
        <p className="mt-1 text-xs text-muted">Fuente: runs/{runId}/history.jsonl</p>
      </div>
      <div className="grid gap-6 xl:grid-cols-2">
        <div className="min-w-0">
          <h3 className="mb-2 font-semibold">Matriz de confusión</h3>
          {conf.data ? (
            <>
              <p className="mb-2 text-sm">
                Exactitud {(conf.data.accuracy * 100).toFixed(1)} % sobre {conf.data.n} ejemplos · azar {(conf.data.chance * 100).toFixed(1)} % (1/{conf.data.class_names.length})
              </p>
              <Heatmap names={conf.data.class_names} matrix={conf.data.matrix} />
            </>
          ) : (
            <p className="text-sm text-muted">{conf.err ?? "Cargando…"}</p>
          )}
        </div>
        <div className="min-w-0">
          <h3 className="mb-2 font-semibold">Espacio latente (PCA)</h3>
          {lat.data ? (
            <>
              <Scatter points={lat.data.points} />
              <p className="text-xs text-muted">Varianza explicada: {lat.data.explained_variance.map((v: number) => `${(v * 100).toFixed(0)} %`).join(" + ")}. PCA calculado en Python.</p>
            </>
          ) : (
            <p className="text-sm text-muted">{lat.err ?? "Cargando…"}</p>
          )}
        </div>
      </div>
      {rep.data ? (
        <details>
          <summary className="cursor-pointer font-semibold">Reporte por clase</summary>
          <div className="mt-2 overflow-x-auto">
            <table className="ipa w-full min-w-[420px] text-sm">
              <thead className="text-left text-xs text-muted">
                <tr>
                  <th className="pr-3">Clase</th>
                  <th className="pr-3">Precisión</th>
                  <th className="pr-3">Sensibilidad</th>
                  <th className="pr-3">F1</th>
                  <th>n</th>
                </tr>
              </thead>
              <tbody>
                {rep.data.rows.map((r: Json) => (
                  <tr key={r.class} className="border-t" style={{ borderColor: "var(--line)" }}>
                    <td className="pr-3">{r.class}</td>
                    <td className="pr-3">{r.precision.toFixed(2)}</td>
                    <td className="pr-3">{r.recall.toFixed(2)}</td>
                    <td className="pr-3">{r.f1.toFixed(2)}</td>
                    <td>{r.support}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </details>
      ) : null}
      {smp.data?.rows?.length ? (
        <details>
          <summary className="cursor-pointer font-semibold">Ejemplos de predicción ({smp.data.rows.length})</summary>
          <pre className="mt-2 max-h-72 overflow-auto rounded p-2 text-xs" style={{ background: "var(--bg)" }}>
            {JSON.stringify(smp.data.rows.slice(0, 30), null, 1)}
          </pre>
        </details>
      ) : null}
    </div>
  );
}

function LegacyResults({ step }: { step: Step }) {
  const { data } = useFetch(step.model_type ? `/api/results/legacy${qs({ type: step.model_type })}` : null);
  if (!data) return null;
  const latest: Record<string, Json> = {};
  for (const m of data.legacy) if (!latest[m.language]) latest[m.language] = m;
  const langs = Object.keys(latest);
  if (!langs.length) return null;
  return (
    <details className="mt-4">
      <summary className="cursor-pointer text-sm font-semibold">Metadatos legados de Streamlit ({data.legacy.length} archivos .meta.json, sin checkpoint en disco)</summary>
      <div className="mt-2">
        <Notice tone="warn">
          Son los <code>.ckpt.meta.json</code> que quedaron en <code>data/checkpoints/{step.model_type}/</code>. Los checkpoints no están en disco y no hay
          procedencia (semilla, datos, commit): sirven de referencia, no son corridas de esta app. Algunas métricas salen de otra versión del código.
        </Notice>
        <div className="mt-2 overflow-x-auto">
          <table className="w-full min-w-[520px] text-sm">
            <thead className="text-left text-xs text-muted">
              <tr>
                <th className="pr-3">Idioma</th>
                <th className="pr-3">Fecha</th>
                <th className="pr-3">Épocas</th>
                <th className="pr-3">Clases</th>
                <th>Métricas finales</th>
              </tr>
            </thead>
            <tbody>
              {langs.map((l) => (
                <tr key={l} className="border-t align-top" style={{ borderColor: "var(--line)" }}>
                  <td className="py-1 pr-3">
                    <LangPill code={l} />
                  </td>
                  <td className="pr-3">{latest[l].date}</td>
                  <td className="pr-3">{latest[l].config?.epochs ?? "—"}</td>
                  <td className="pr-3">{latest[l].n_classes || "—"}</td>
                  <td className="font-mono text-xs">
                    {Object.entries(latest[l].metrics)
                      .filter(([k]) => /val/.test(k))
                      .map(([k, v]) => `${k}=${typeof v === "number" ? (v as number).toFixed(3) : v}`)
                      .join(" · ")}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </details>
  );
}

function Lab({ step, runs }: { step: Step; runs: Run[] }) {
  const done = runs.filter((r) => r.status === "done");
  const [runId, setRunId] = useState("");
  const [sampleId, setSampleId] = useState("");
  const [out, setOut] = useState<Json | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const supported = ["tiny_ears_phonemes", "tiny_ears_words", "tiny_eyes"].includes(step.model_type ?? "");
  if (!supported)
    return (
      <Notice tone="warn">
        El laboratorio de Streamlit para este paso reproducía como audio un embedding (problema 7 de MIGRACION.md): no se migró. Para ver una palabra paso a
        paso usá <a className="underline" href="/entrenamiento/recorrido/">Recorrido de una palabra</a>.
      </Notice>
    );
  async function run() {
    setErr(null);
    setOut(null);
    try {
      setOut(await apiSend("POST", "/api/infer", { run_id: runId || done[0]?.id, sample_id: sampleId }));
    } catch (e) {
      setErr(e instanceof ApiError ? e.message : String(e));
    }
  }
  return (
    <div className="space-y-3 text-sm">
      <p className="text-muted">
        Pasá una muestra por un modelo entrenado (en CPU, para no competir con la cola GPU). El identificador de muestra se copia de la página de Datos
        (por ejemplo <code>audio|es|words|hola|0</code> o <code>img|a|0</code>).
      </p>
      {!done.length ? <p className="text-muted">No hay corridas terminadas para probar.</p> : null}
      <div className="flex flex-wrap items-end gap-2">
        <label className="flex flex-col gap-1">
          Corrida
          <select value={runId} onChange={(e) => setRunId(e.target.value)} disabled={!done.length}>
            {done.map((r) => (
              <option key={r.id} value={r.id}>
                {r.language} · s{r.seed} · {r.id}
              </option>
            ))}
          </select>
        </label>
        <label className="flex min-w-0 flex-1 flex-col gap-1">
          Muestra
          <input value={sampleId} onChange={(e) => setSampleId(e.target.value)} placeholder="audio|es|words|hola|0" />
        </label>
        <button type="button" className="rounded-md border px-3 py-1.5" style={{ borderColor: "var(--line)" }} disabled={!done.length || !sampleId} onClick={run}>
          Inferir
        </button>
      </div>
      {err ? <Notice tone="error">{err}</Notice> : null}
      {out ? (
        <ul className="ipa">
          {out.top.map((t: Json) => (
            <li key={t.class}>
              {t.class}: {(t.p * 100).toFixed(1)} %
            </li>
          ))}
          <li className="text-xs text-muted">azar: {(out.chance * 100).toFixed(1)} %</li>
        </ul>
      ) : null}
    </div>
  );
}

function Architecture({ step }: { step: Step }) {
  const { data, err } = useFetch(step.model_type ? `/api/architecture${qs({ model: step.model_type })}` : null);
  if (err) return <Notice tone="error">{err}</Notice>;
  if (!data) return <p className="text-sm text-muted">Instanciando el modelo…</p>;
  return (
    <div className="space-y-2 text-sm">
      <p>
        {data.n_params.toLocaleString("es-AR")} parámetros ({data.n_trainable.toLocaleString("es-AR")} entrenables) con los valores vigentes. Fuente: {data.source}.
      </p>
      <p className="text-xs text-muted">{data.note}</p>
      <pre className="max-h-96 overflow-auto rounded p-3 text-xs" style={{ background: "var(--bg)" }}>
        {data.summary}
      </pre>
    </div>
  );
}

export function StepPage({ stepId }: { stepId: string }) {
  const { stepById } = useAppData();
  const step = stepById(stepId);
  const { runs, reload } = useRuns(stepId);
  const [tab, setTab] = useState<(typeof TABS)[number]["key"]>("entrenar");
  if (!step) return <Loading />;
  const accent = groupColor(step.group);
  return (
    <div>
      <StepHeader step={step} accent={accent} />
      <div role="tablist" className="mb-4 flex gap-1 overflow-x-auto border-b" style={{ borderColor: "var(--line)" }}>
        {TABS.map((t) => (
          <button
            key={t.key}
            role="tab"
            aria-selected={tab === t.key}
            onClick={() => setTab(t.key)}
            className={`-mb-px border-b-2 px-3 py-2 text-sm whitespace-nowrap ${tab === t.key ? "font-semibold" : "text-muted"}`}
            style={{ borderColor: tab === t.key ? accent : "transparent" }}
          >
            {t.label}
          </button>
        ))}
      </div>
      <div className="space-y-5">
        {tab === "entrenar" ? (
          <>
            <Section title="Parámetros y lanzamiento">
              <StepRunner step={step} accent={accent} onLaunched={reload} />
            </Section>
            <Section title="Corridas de este paso">{runs ? <RunsTable runs={runs} /> : <Loading />}</Section>
          </>
        ) : null}
        {tab === "resultados" ? (
          <Section title="Resultados">
            {runs ? <RunResults step={step} runs={runs} /> : <Loading />}
            <LegacyResults step={step} />
          </Section>
        ) : null}
        {tab === "laboratorio" ? <Section title="Laboratorio">{runs ? <Lab step={step} runs={runs} /> : <Loading />}</Section> : null}
        {tab === "arquitectura" ? (
          <Section title="Arquitectura">
            <Architecture step={step} />
          </Section>
        ) : null}
      </div>
    </div>
  );
}
