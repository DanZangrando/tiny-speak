"use client";
// El experimento de punta a punta (scripts/run_experiment.py → corridas/<ID>/manifest.json).
// Procesamiento: la lista de corridas con su estado por etapa, duración y log, y el botón para
// lanzar otra (POST /api/experiments, cola gpu). Resultados: el manifiesto del paquete publicado
// (etapas, logs, figuras, paper, huellas). La app no calcula nada: muestra el manifiesto.
import Link from "next/link";
import { useCallback, useEffect, useState } from "react";
import { Loading, useAppData } from "@/components/AppData";
import { ApiError, apiSend, type Json, type RunCreated } from "@/components/api";
import { Notice, Pill } from "@/components/Badges";
import { RESULTS_MODE } from "@/components/mode";
import { packageFileUrl, when } from "@/components/ResultsMode";
import { Card, PageHeader, SectionTitle, useApi } from "@/components/ui";

/** Duración de una etapa (segundos del manifiesto), legible. */
function dur(s: number | null | undefined): string {
  if (s == null) return "—";
  if (s < 60) return `${s} s`;
  const m = Math.floor(s / 60);
  return m < 60 ? `${m} min ${s % 60} s` : `${Math.floor(m / 60)} h ${m % 60} min`;
}

function StateBadge({ status }: { status: string | null | undefined }) {
  const { meta } = useAppData();
  const s = meta?.experiment_states?.[status ?? ""];
  return (
    <Pill color={s?.color ?? "var(--muted)"} title={s?.help}>
      {s?.label ?? status ?? "—"}
    </Pill>
  );
}

function KindBadge({ kind }: { kind: string | null | undefined }) {
  const { meta } = useAppData();
  const k = meta?.experiment_kinds?.[kind ?? ""];
  return k ? (
    <Pill color={k.color} title={k.help}>
      {k.label}
    </Pill>
  ) : null;
}

/** Últimas líneas del log de una etapa: la misma consulta con la API o en el paquete. */
function StageLog({ expId, stage }: { expId: string; stage: string }) {
  const { data, err } = useApi(`/api/experiments/${encodeURIComponent(expId)}/log?stage=${encodeURIComponent(stage)}&lines=200`);
  if (err) return <p className="text-xs text-muted">{err}</p>;
  if (!data) return <p className="text-xs text-muted">Leyendo el log…</p>;
  return (
    <div>
      <p className="mb-1 text-xs text-muted">
        {data.path ?? "sin log"} · últimas 200 líneas
      </p>
      <pre className="max-h-80 overflow-auto rounded border p-2 text-xs whitespace-pre-wrap" style={{ borderColor: "var(--line)" }}>
        {data.log || "—"}
      </pre>
    </div>
  );
}

function StagesTable({ expId, stages }: { expId: string; stages: Json[] }) {
  const [open, setOpen] = useState<string | null>(null);
  return (
    <div className="space-y-2">
      <div className="overflow-x-auto">
        <table className="w-full text-sm">
          <thead>
            <tr className="text-left text-xs text-muted">
              <th className="py-1 pr-3 font-medium">#</th>
              <th className="py-1 pr-3 font-medium">Etapa</th>
              <th className="py-1 pr-3 font-medium">Estado</th>
              <th className="py-1 pr-3 font-medium">Duración</th>
              <th className="py-1 pr-3 font-medium">Código</th>
              <th className="py-1 font-medium">Log</th>
            </tr>
          </thead>
          <tbody>
            {stages.map((s, i) => (
              <tr key={s.id} className="border-t align-top" style={{ borderColor: "var(--line)" }}>
                <td className="py-1.5 pr-3 text-muted tabular-nums">{i + 1}</td>
                <td className="py-1.5 pr-3">
                  <span className="font-medium">{s.label}</span> <code className="text-xs text-muted">{s.id}</code>
                </td>
                <td className="py-1.5 pr-3">
                  <StateBadge status={s.status} />
                </td>
                <td className="py-1.5 pr-3 whitespace-nowrap tabular-nums">{dur(s.seconds)}</td>
                <td className="py-1.5 pr-3 tabular-nums">{s.returncode ?? "—"}</td>
                <td className="py-1.5">
                  {s.log ? (
                    <button type="button" className="text-xs underline" onClick={() => setOpen(open === s.id ? null : s.id)} aria-expanded={open === s.id}>
                      {open === s.id ? "ocultar" : "ver"}
                    </button>
                  ) : (
                    <span className="text-xs text-muted">—</span>
                  )}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {open ? <StageLog expId={expId} stage={open} /> : null}
    </div>
  );
}

function RunHeader({ r }: { r: Json }) {
  return (
    <div className="space-y-1.5">
      <div className="flex flex-wrap items-center gap-2">
        <h3 className="font-mono text-lg font-bold">{r.id}</h3>
        <KindBadge kind={r.kind} />
        <StateBadge status={r.status} />
        {r.published ? <Pill color="var(--ink)">paquete publicado {when(r.published)}</Pill> : null}
      </div>
      <p className="text-xs text-muted">
        {when(r.started)} → {r.finished ? when(r.finished) : "sin terminar"}
        {r.seconds != null ? <> · {dur(r.seconds)}</> : null} · configuración <code>{r.config ?? "—"}</code> · commit{" "}
        <code title={r.git?.commit}>{r.git?.commit?.slice(0, 7) ?? "—"}</code>
        {r.git?.dirty ? <span style={{ color: "#c0392b" }}> con cambios</span> : null}
        {r.host?.gpu ? <> · {r.host.gpu}</> : null}
      </p>
      {r.note ? <p className="text-sm">{r.note}</p> : null}
      {r.failed_stage ? <Notice tone="error">Falló la etapa {r.failed_stage}: la corrida no se retoma; hay que lanzar otra.</Notice> : null}
      {r.warning ? <Notice tone="warn">{r.warning}</Notice> : null}
    </div>
  );
}

// ---------------------------------------------------------------------------
// Procesamiento: lista y lanzamiento
// ---------------------------------------------------------------------------

function Launch({ configs, onLaunched }: { configs: Json[]; onLaunched: () => void }) {
  const [prueba, setPrueba] = useState(true);
  const [config, setConfig] = useState(configs[0]?.name ?? "completo");
  const [hasta, setHasta] = useState("");
  const [nota, setNota] = useState("");
  const [busy, setBusy] = useState(false);
  const [msg, setMsg] = useState<{ tone: "info" | "error"; text: React.ReactNode } | null>(null);
  const stages: Json[] = configs.find((c) => c.name === config)?.stages ?? [];
  async function go() {
    setBusy(true);
    setMsg(null);
    try {
      const r = await apiSend<RunCreated>("POST", "/api/experiments", { prueba, config, hasta: prueba && hasta ? hasta : null, nota });
      setMsg({
        tone: "info",
        text: (
          <>
            En cola (gpu):{" "}
            <Link className="underline" href={`/entrenamiento/corridas/?id=${encodeURIComponent(r.run_ids[0])}`}>
              {r.run_ids[0]}
            </Link>
            . El número de corrida aparece en la lista cuando el lanzador arranca.
          </>
        ),
      });
      onLaunched();
    } catch (e) {
      setMsg({ tone: "error", text: e instanceof ApiError ? e.message : String(e) });
    } finally {
      setBusy(false);
    }
  }
  return (
    <div className="space-y-3 text-sm">
      <div className="flex flex-wrap items-end gap-4">
        <label className="flex max-w-full min-w-0 flex-col gap-1">
          <span className="text-xs text-muted">Configuración</span>
          <select value={config} onChange={(e) => setConfig(e.target.value)} className="max-w-full rounded border px-2 py-1">
            {configs.map((c) => (
              <option key={c.name} value={c.name}>
                configs/experiment/{c.name}.json
              </option>
            ))}
          </select>
        </label>
        <label className="flex items-center gap-2">
          <input type="checkbox" checked={prueba} onChange={(e) => setPrueba(e.target.checked)} />
          <span>Prueba (pocas épocas, PRUEBA-NNN, no citable)</span>
        </label>
        {prueba ? (
          <label className="flex max-w-full min-w-0 flex-col gap-1">
            <span className="text-xs text-muted">Hasta la etapa</span>
            <select value={hasta} onChange={(e) => setHasta(e.target.value)} className="max-w-full rounded border px-2 py-1">
              <option value="">todas</option>
              {stages.map((s) => (
                <option key={s.id} value={s.id}>
                  {s.label}
                </option>
              ))}
            </select>
          </label>
        ) : null}
        <label className="flex min-w-0 flex-1 flex-col gap-1">
          <span className="text-xs text-muted">Nota (queda en el manifiesto)</span>
          <input value={nota} maxLength={300} onChange={(e) => setNota(e.target.value)} className="w-full rounded border px-2 py-1" />
        </label>
        <button type="button" disabled={busy} onClick={go} className="rounded px-4 py-1.5 font-semibold text-white disabled:opacity-50" style={{ background: "var(--ink)" }}>
          {prueba ? "Lanzar prueba" : "Lanzar experimento"}
        </button>
      </div>
      <p className="text-xs text-muted">
        Corre <code>scripts/run_experiment.py</code> como tarea de la cola gpu. Exige el árbol de git limpio y nunca corre dos a la vez. Al terminar publica el paquete
        de resultados (se mira sin GPU).
      </p>
      {msg ? <Notice tone={msg.tone}>{msg.text}</Notice> : null}
    </div>
  );
}

function ProcessingView() {
  const [tick, setTick] = useState(0);
  const reload = useCallback(() => setTick((t) => t + 1), []);
  const { data, err } = useApi(`/api/experiments${tick ? `?_=${tick}` : ""}`);
  const active = (data?.rows ?? []).some((r: Json) => r.status === "en_curso") || (data?.app_runs ?? []).length > 0;
  useEffect(() => {
    if (!active) return;
    const t = setInterval(reload, 5000);
    return () => clearInterval(t);
  }, [active, reload]);
  if (err) return <Notice tone="error">{err}</Notice>;
  if (!data) return <Loading />;
  return (
    <div className="space-y-10">
      <section>
        <SectionTitle n={1} title="Lanzar una corrida" />
        <Card>
          <Launch configs={data.configs} onLaunched={reload} />
          {data.app_runs.length ? (
            <ul className="mt-3 space-y-1 text-sm">
              {data.app_runs.map((r: Json) => (
                <li key={r.id}>
                  <Link className="underline" href={`/entrenamiento/corridas/?id=${encodeURIComponent(r.id)}`}>
                    {r.id}
                  </Link>{" "}
                  · {r.status} · {r.message}
                </li>
              ))}
            </ul>
          ) : null}
        </Card>
      </section>
      <section>
        <SectionTitle n={2} title="Corridas en corridas/" />
        {data.rows.length ? (
          <div className="space-y-4">
            {data.rows.map((r: Json) => (
              <Card key={r.id}>
                <RunHeader r={r} />
                <details className="mt-3" open={r.status === "en_curso"}>
                  <summary className="cursor-pointer text-sm text-muted">
                    Etapas: {r.n_done}/{r.n_stages} hechas
                  </summary>
                  <div className="mt-2">
                    <StagesTable expId={r.id} stages={r.stages} />
                  </div>
                </details>
                <p className="mt-2 text-xs text-muted">Fuente: {r.manifest}</p>
              </Card>
            ))}
          </div>
        ) : (
          <p className="text-sm text-muted">Todavía no hay corridas en corridas/.</p>
        )}
        <p className="mt-3 text-xs text-muted">{data.note}</p>
      </section>
    </div>
  );
}

// ---------------------------------------------------------------------------
// Resultados: el manifiesto del paquete publicado
// ---------------------------------------------------------------------------

function ResultsView() {
  const { pkg, selectRun } = useAppData();
  if (!pkg) return <Loading />;
  const m = pkg.manifest;
  if (!m) return <Notice tone="error">Falta manifest.json en el paquete de {pkg.current.id}.</Notice>;
  const e = m.experiment ?? {};
  const files: Record<string, Json> = m.files ?? {};
  const pub = m.publicacion ?? {};
  // Mismos campos que una fila de /api/experiments (RunHeader): la configuración es su nombre
  const header = { ...e, config: e.config?.name, status: m.status_publicado, finished: m.finished, published: m.published, git: e.git };
  return (
    <div className="space-y-10">
      <Notice tone="warn">{m.aviso}</Notice>
      <section>
        <SectionTitle n={1} title="La corrida" />
        <Card>
          <RunHeader r={header} />
          {m.status_note ? <p className="mt-2 text-xs text-muted">{m.status_note}</p> : null}
          <div className="mt-3">
            <StagesTable expId={m.id} stages={e.stages ?? []} />
          </div>
          <p className="mt-2 text-xs text-muted">Fuente: paquete/manifest.json (copia del manifiesto de corridas/{m.id}/)</p>
        </Card>
      </section>

      {m.figuras?.length ? (
        <section>
          <SectionTitle n={2} title="Figuras de la corrida" />
          <p className="mb-3 text-sm text-muted">Para mirar: las cifras están en las tablas de cada página y en los informes de test.</p>
          <div className="grid gap-4 md:grid-cols-2">
            {m.figuras.map((f: string) => (
              <figure key={f} className="card p-3">
                <a href={packageFileUrl(f)} target="_blank" rel="noreferrer">
                  {/* eslint-disable-next-line @next/next/no-img-element */}
                  <img src={packageFileUrl(f)} alt={`Figura ${f}`} className="w-full rounded" loading="lazy" />
                </a>
                <figcaption className="mt-1 text-xs break-all text-muted">{f}</figcaption>
              </figure>
            ))}
          </div>
        </section>
      ) : null}

      <section>
        <SectionTitle n={3} title="Paper" />
        <Card>
          <ul className="space-y-1 text-sm">
            {files["paper/paper.html"] ? (
              <li>
                <a className="underline" href={packageFileUrl("paper/paper.html")} target="_blank" rel="noreferrer">
                  paper.html
                </a>{" "}
                <span className="text-xs text-muted">(con las figuras de esta corrida)</span>
              </li>
            ) : null}
            {files["paper/paper.pdf"] ? (
              <li>
                <a className="underline" href={packageFileUrl("paper/paper.pdf")} target="_blank" rel="noreferrer">
                  paper.pdf
                </a>
              </li>
            ) : null}
            {!files["paper/paper.html"] && !files["paper/paper.pdf"] ? <li className="text-muted">El paquete no tiene el paper.</li> : null}
          </ul>
          <p className="mt-2 text-xs text-muted">El texto del paper es el del commit de la publicación; sus cifras se comprueban contra las tablas de esta corrida.</p>
        </Card>
      </section>

      <section>
        <SectionTitle n={4} title="Procedencia y huellas" />
        <div className="grid gap-4 lg:grid-cols-2">
          <Card>
            <p className="font-semibold">Publicación</p>
            <ul className="mt-1 space-y-0.5 text-sm">
              <li>Publicada: {when(m.published)}</li>
              <li>
                Commit al publicar <code>{pub.git?.commit?.slice(0, 7) ?? "—"}</code>{" "}
                {pub.git?.dirty ? <span style={{ color: "#c0392b" }}>con cambios ({pub.git?.dirty_scope})</span> : <span className="text-muted">limpio ({pub.git?.dirty_scope})</span>}
              </li>
              <li className="text-xs text-muted">
                {Object.entries(pub.versions ?? {})
                  .map(([k, v]) => `${k} ${v ?? "—"}`)
                  .join(" · ")}
              </li>
              <li>
                Consultas publicadas: {m.resumen?.consultas ?? "—"} · sin datos: {m.resumen?.faltan ?? "—"} · figuras: {m.resumen?.figuras ?? "—"}
              </li>
            </ul>
            {m.faltan?.length ? (
              <details className="mt-2 text-sm">
                <summary className="cursor-pointer text-muted">Sin datos al publicar ({m.faltan.length})</summary>
                <ul className="mt-1 space-y-0.5 text-xs">
                  {m.faltan.map((f: Json) => (
                    <li key={f.key}>
                      <code className="break-all">{f.key}</code> · {f.status} · {f.detail}
                    </li>
                  ))}
                </ul>
              </details>
            ) : null}
          </Card>
          <Card>
            <p className="font-semibold">Entradas, configuraciones y pesos</p>
            <details className="mt-1 text-sm">
              <summary className="cursor-pointer text-muted">Entradas fijas (sha256)</summary>
              <pre className="mt-1 max-h-60 overflow-auto text-xs">{JSON.stringify(e.inputs ?? {}, null, 1)}</pre>
            </details>
            <details className="mt-1 text-sm">
              <summary className="cursor-pointer text-muted">Configuraciones de los pasos (sha256)</summary>
              <pre className="mt-1 max-h-60 overflow-auto text-xs">{JSON.stringify(e.step_configs ?? {}, null, 1)}</pre>
            </details>
            <details className="mt-1 text-sm">
              <summary className="cursor-pointer text-muted">Pesos de la corrida ({Object.keys(m.pesos ?? {}).length}, sha256)</summary>
              <pre className="mt-1 max-h-60 overflow-auto text-xs">{JSON.stringify(m.pesos ?? {}, null, 1)}</pre>
            </details>
            <details className="mt-1 text-sm">
              <summary className="cursor-pointer text-muted">Archivos del paquete ({Object.keys(files).length}, sha256)</summary>
              <pre className="mt-1 max-h-60 overflow-auto text-xs">{JSON.stringify(files, null, 1)}</pre>
            </details>
          </Card>
        </div>
      </section>

      <section>
        <SectionTitle n={5} title="Corridas publicadas" />
        <Card>
          <ul className="space-y-2 text-sm">
            {pkg.runs.map((r) => (
              <li key={r.id} className="flex flex-wrap items-center gap-2">
                <code className="font-semibold">{r.id}</code>
                <KindBadge kind={r.kind} />
                <StateBadge status={r.status} />
                <span className="text-xs text-muted">publicada {when(r.published)}</span>
                {r.id === pkg.current.id ? (
                  <span className="text-xs font-semibold">(la que se está mirando)</span>
                ) : (
                  <button type="button" className="text-xs underline" onClick={() => selectRun(r.id)}>
                    mirar esta
                  </button>
                )}
              </li>
            ))}
          </ul>
        </Card>
      </section>
    </div>
  );
}

export default function ExperimentoPage() {
  return (
    <div>
      <PageHeader
        eyebrow="Resultados"
        title="Experimento de punta a punta"
        lead={
          RESULTS_MODE
            ? "El manifiesto de la corrida publicada: etapas, logs, figuras, paper y huellas. Todo lo que muestran las otras páginas sale de esta corrida."
            : "Cada corrida corre todas las etapas en corridas/<ID>/ con un número propio, sin leer nada de la exploración ni de otra corrida, y publica su paquete de resultados."
        }
      />
      {RESULTS_MODE ? <ResultsView /> : <ProcessingView />}
    </div>
  );
}
