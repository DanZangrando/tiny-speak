"use client";
import Link from "next/link";
import { useCallback, useEffect, useState } from "react";
import { useAppData } from "./AppData";
import { RESULTS_MODE } from "./mode";
import { ApiError, apiGet, apiSend, qs, type Json, type ParamsOut, type Run, type RunCreated, type Step } from "./api";
import { LangPill, Notice, RunStateBadge } from "./Badges";
import { ProgressBar } from "./charts";
import { ParamForm } from "./ParamForm";

export function useParams(stepId: string) {
  const [data, setData] = useState<ParamsOut | null>(null);
  const [values, setValues] = useState<Record<string, Json>>({});
  const load = useCallback(() => {
    apiGet<ParamsOut>(`/api/params/${stepId}`)
      .then((d) => {
        setData(d);
        setValues(d.values);
      })
      .catch(() => undefined);
  }, [stepId]);
  useEffect(load, [load]);
  return { data, values, setValues, reload: load };
}

/** Lista de corridas de un paso, con progreso. Se refresca mientras haya algo activo. */
export function useRuns(step?: string) {
  const [runs, setRuns] = useState<Run[] | null>(null);
  const load = useCallback(() => {
    if (RESULTS_MODE) return; // sin API no hay corridas de la app
    apiGet<Run[]>(`/api/runs${qs({ step })}`).then(setRuns).catch(() => undefined);
  }, [step]);
  useEffect(load, [load]);
  const active = (runs ?? []).some((r) => r.status === "queued" || r.status === "running");
  useEffect(() => {
    if (!active) return;
    const t = setInterval(load, 2000);
    return () => clearInterval(t);
  }, [active, load]);
  return { runs, reload: load };
}

export function RunsTable({ runs, showStep = false }: { runs: Run[]; showStep?: boolean }) {
  const { meta } = useAppData();
  if (!runs.length) return <p className="text-sm text-muted">Todavía no hay corridas.</p>;
  return (
    <div className="overflow-x-auto">
      <table className="w-full min-w-[560px] text-sm">
        <thead className="text-left text-xs text-muted">
          <tr>
            <th className="py-1 pr-3 font-medium">Corrida</th>
            {showStep ? <th className="py-1 pr-3 font-medium">Paso</th> : null}
            <th className="py-1 pr-3 font-medium">Config.</th>
            <th className="py-1 pr-3 font-medium">Idioma</th>
            <th className="py-1 pr-3 font-medium">Semilla</th>
            <th className="py-1 pr-3 font-medium">Estado</th>
            <th className="w-40 py-1 font-medium">Progreso</th>
          </tr>
        </thead>
        <tbody>
          {runs.map((r) => (
            <tr key={r.id} className="border-t align-top" style={{ borderColor: "var(--line)" }}>
              <td className="py-1.5 pr-3">
                <Link href={`/entrenamiento/corridas/?id=${encodeURIComponent(r.id)}`} className="font-mono text-xs underline decoration-dotted">
                  {r.id}
                </Link>
              </td>
              {showStep ? <td className="py-1.5 pr-3">{r.step_label}</td> : null}
              <td className="py-1.5 pr-3">
                <code className="text-xs">{r.config ?? "—"}</code>
              </td>
              <td className="py-1.5 pr-3">
                <LangPill code={r.language} />
              </td>
              <td className="py-1.5 pr-3">{r.seed ?? "—"}</td>
              <td className="py-1.5 pr-3">
                <RunStateBadge status={r.status} />
                {r.error ? <p className="mt-1 max-w-xs text-xs" style={{ color: "#c0392b" }}>{r.error}</p> : null}
              </td>
              <td className="py-1.5">
                <ProgressBar value={r.progress} color={meta?.run_states?.[r.status]?.color} />
                <p className="mt-0.5 text-xs text-muted">{r.message}</p>
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

/** Configuración elegida: su texto (_doc), sus valores y las corridas que usa como entrada. */
function ConfigPreview({ folder, names }: { folder: string; names: string[] }) {
  const [all, setAll] = useState<Json[] | null>(null);
  useEffect(() => {
    apiGet(`/api/configs/${folder}`).then((d) => setAll(d.configs)).catch(() => undefined);
  }, [folder]);
  if (!all) return null;
  const shown = all.filter((c) => names.includes(c.name));
  return (
    <div className="space-y-2">
      {shown.map((c) => (
        <details key={c.name} className="rounded-md border p-3 text-sm" style={{ borderColor: "var(--line)" }} open={shown.length === 1}>
          <summary className="cursor-pointer">
            <code>{c.path}</code> <span className="text-muted">— {c.doc}</span>
          </summary>
          {Object.keys(c.inputs).length ? (
            <p className="mt-2 text-xs">
              Usa:{" "}
              {Object.entries(c.inputs).map(([k, v]) => (
                <span key={k} className="mr-3">
                  {k} <code>{String(v)}</code>
                </span>
              ))}
            </p>
          ) : null}
          <pre className="mt-2 max-h-56 overflow-auto text-xs">{JSON.stringify(c.values, null, 1)}</pre>
        </details>
      ))}
    </div>
  );
}

const CONFIG_FOLDER: Record<string, string> = { judge: "judges", centroids: "judges", eyes: "eyes", reader: "reader" };

/** Lanzar un paso: configuración versionada desde el esquema, idiomas × semillas. */
export function StepRunner({ step, accent, onLaunched }: { step: Step; accent: string; onLaunched?: () => void }) {
  const { meta, refreshStatus } = useAppData();
  const { data, values, setValues, reload } = useParams(step.id);
  const [langs, setLangs] = useState<string[]>(["es", "fr", "en"]);
  const [seedText, setSeedText] = useState("0");
  const [msg, setMsg] = useState<{ tone: "info" | "error"; text: React.ReactNode } | null>(null);
  const [busy, setBusy] = useState(false);
  // Jueces sin validar y árbol con cambios: sólo con permiso explícito, que queda en la procedencia
  const [allowJudge, setAllowJudge] = useState(false);
  const [allowDirty, setAllowDirty] = useState(false);
  const usesJudges = step.runner === "eyes" || step.runner === "reader";
  const checksTree = step.runner !== "centroids";

  const seeds = seedText
    .split(/[\s,;]+/)
    .filter(Boolean)
    .map(Number);
  const seedsOk = seeds.length > 0 && seeds.every((s) => Number.isInteger(s) && s >= 0);
  const cfgNames: string[] = Array.isArray(values.configs) ? values.configs : values.config ? [values.config] : [];

  async function save() {
    setBusy(true);
    try {
      await apiSend("PUT", `/api/params/${step.id}`, values);
      setMsg({ tone: "info", text: "Guardado como valor vigente de la app (runs/app_params.json). Las configuraciones de configs/ no cambian." });
      reload();
    } catch (e) {
      setMsg({ tone: "error", text: e instanceof ApiError ? e.message : String(e) });
    } finally {
      setBusy(false);
    }
  }

  async function launch() {
    setBusy(true);
    setMsg(null);
    try {
      const body = { step: step.id, params: values, languages: langs, seeds, allow_unvalidated_judge: usesJudges ? allowJudge : false, allow_dirty: checksTree ? allowDirty : false };
      const r = await apiSend<RunCreated>("POST", "/api/runs", body);
      setMsg({
        tone: "info",
        text: (
          <>
            En cola: {r.run_ids.length} corrida{r.run_ids.length > 1 ? "s" : ""} (lote <code>{r.batch_id}</code>). El progreso queda en disco: podés recargar la página.
            {body.allow_unvalidated_judge ? " Si algún juez no estaba validado, queda anotado en la procedencia de cada corrida." : ""}
          </>
        ),
      });
      onLaunched?.();
      refreshStatus();
    } catch (e) {
      const text = e instanceof ApiError ? e.message : String(e);
      setMsg({
        tone: "error",
        text:
          e instanceof ApiError && e.status === 409 ? (
            <>
              {text}
              <span className="mt-1 block">Un juez sin validar no entra como entrada. Si igual querés usarlo, marcá «Usar jueces sin validar» y volvé a lanzar.</span>
            </>
          ) : (
            text
          ),
      });
    } finally {
      setBusy(false);
    }
  }

  if (!data) return <p className="text-sm text-muted">Cargando parámetros…</p>;
  return (
    <div className="space-y-4">
      {data.warnings.length ? (
        <Notice tone="warn">
          <p className="font-semibold">El valor vigente no pasa el esquema:</p>
          <ul className="mt-1 list-disc pl-5">
            {data.warnings.map((w: Json, i: number) => (
              <li key={i}>
                <code>{w.key}</code>: {w.message}
              </li>
            ))}
          </ul>
        </Notice>
      ) : null}
      <ParamForm params={step.params} values={values} onChange={setValues} warnings={data.warnings} origin={data.origin} accent={accent} />
      {step.runner && cfgNames.length ? <ConfigPreview folder={CONFIG_FOLDER[step.runner]} names={cfgNames} /> : null}

      <div className="grid gap-4 md:grid-cols-2">
        <fieldset>
          <legend className="mb-1 text-xs font-semibold tracking-wide text-muted uppercase">Idiomas</legend>
          <div className="flex flex-wrap gap-3">
            {(meta?.languages ?? []).map((l: Json) => (
              <label key={l.code} className="flex items-center gap-1.5 text-sm" style={{ ["--accent" as string]: l.color }}>
                <input type="checkbox" checked={langs.includes(l.code)} onChange={(e) => setLangs(e.target.checked ? [...langs, l.code] : langs.filter((x) => x !== l.code))} />
                <span style={{ color: l.color }}>{l.label}</span>
              </label>
            ))}
          </div>
        </fieldset>
        <div>
          <label htmlFor={`seeds-${step.id}`} className="mb-1 block text-xs font-semibold tracking-wide text-muted uppercase">
            Semillas de entrenamiento
          </label>
          <input id={`seeds-${step.id}`} value={seedText} onChange={(e) => setSeedText(e.target.value)} className="w-full max-w-xs" />
          <p className="mt-1 text-xs text-muted">
            Una corrida por {step.params.some((p) => p.type === "multichoice") ? "condición × " : ""}idioma × semilla. La semilla es la unidad de réplica.
            {step.runner === "centroids" ? " Acá la semilla elige la carpeta del juez (s<semilla>)." : ""}
          </p>
        </div>
      </div>

      {usesJudges || checksTree ? (
        <fieldset className="space-y-2">
          <legend className="mb-1 text-xs font-semibold tracking-wide text-muted uppercase">Permisos explícitos (quedan en la procedencia)</legend>
          {usesJudges ? (
            <label className="flex items-start gap-2 text-sm">
              <input type="checkbox" className="mt-1" checked={allowJudge} onChange={(e) => setAllowJudge(e.target.checked)} />
              <span>
                Usar jueces sin validar.{" "}
                <span className="text-muted">Los jueces que nombra la configuración sólo entran si su judge_gate.json dice passed: true.</span>
              </span>
            </label>
          ) : null}
          {checksTree ? (
            <label className="flex items-start gap-2 text-sm">
              <input type="checkbox" className="mt-1" checked={allowDirty} onChange={(e) => setAllowDirty(e.target.checked)} />
              <span>
                Correr con cambios sin commitear (<code>--allow-dirty</code>).{" "}
                <span className="text-muted">El lanzador se niega si el árbol de git tiene cambios; con esto, corre y guarda git_diff.patch.</span>
              </span>
            </label>
          ) : null}
        </fieldset>
      ) : null}

      <div className="rounded-md border p-3 text-xs" style={{ borderColor: "var(--line)" }}>
        <p>
          Corre: <code>{step.command}</code>
        </p>
        <p className="mt-1 text-muted">
          Salidas: <code>{step.outputs}</code>. El lanzador no pisa una corrida terminada: la app rechaza una semilla que ya existe.
        </p>
      </div>

      <div className="flex flex-wrap items-center gap-3">
        <button
          type="button"
          onClick={launch}
          disabled={busy || !langs.length || !seedsOk || !cfgNames.length}
          className="rounded-md px-4 py-2 text-sm font-semibold text-white"
          style={{ background: accent }}
        >
          Lanzar ({step.queue === "gpu" ? "cola GPU" : "cola CPU"})
        </button>
        <button type="button" onClick={save} disabled={busy} className="rounded-md border px-4 py-2 text-sm" style={{ borderColor: "var(--line)" }}>
          Guardar como vigente
        </button>
        {!seedsOk ? <span className="text-xs" style={{ color: "#c0392b" }}>Semillas: enteros ≥ 0 separados por coma.</span> : null}
      </div>
      {msg ? <Notice tone={msg.tone === "error" ? "error" : "info"}>{msg.text}</Notice> : null}
    </div>
  );
}
