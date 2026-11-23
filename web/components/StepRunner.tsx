"use client";
import Link from "next/link";
import { useCallback, useEffect, useState } from "react";
import { useAppData } from "./AppData";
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

/** Lanzar un paso: parámetros desde el esquema, idiomas × semillas, entradas por run_id. */
export function StepRunner({ step, accent, onLaunched }: { step: Step; accent: string; onLaunched?: () => void }) {
  const { meta, status, refreshStatus } = useAppData();
  const { data, values, setValues, reload } = useParams(step.id);
  const [langs, setLangs] = useState<string[]>(["es", "fr", "en"]);
  const [seedText, setSeedText] = useState("42");
  const [inputs, setInputs] = useState<Record<string, string>>({});
  const [doneRuns, setDoneRuns] = useState<Run[]>([]);
  const [msg, setMsg] = useState<{ tone: "info" | "error"; text: React.ReactNode } | null>(null);
  const [busy, setBusy] = useState(false);
  // Jueces sin validar: sólo con permiso explícito, que queda en la procedencia
  const [allowJudge, setAllowJudge] = useState(false);
  const isTrain = step.kind === "train";
  const judgeInputs = step.inputs.filter((i) => meta?.judge_model_types?.includes(i.model_type));

  useEffect(() => {
    if (!step.inputs.length) return;
    apiGet<Run[]>(`/api/runs${qs({ status: "done" })}`).then(setDoneRuns).catch(() => undefined);
  }, [step.inputs.length]);

  const seeds = seedText
    .split(/[\s,;]+/)
    .filter(Boolean)
    .map(Number);
  const seedsOk = seeds.length > 0 && seeds.every((s) => Number.isInteger(s) && s >= 0);

  async function save() {
    setBusy(true);
    try {
      await apiSend("PUT", `/api/params/${step.id}`, values);
      setMsg({ tone: "info", text: "Guardado como valor vigente en data/master_dataset_config.json." });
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
      const body = {
        step: step.id,
        params: values,
        languages: isTrain ? langs : null,
        seeds: isTrain ? seeds : null,
        inputs: Object.fromEntries(Object.entries(inputs).filter(([, v]) => v)),
        allow_unvalidated_judge: judgeInputs.length ? allowJudge : false,
      };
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
  const official = status?.official ?? {};
  return (
    <div className="space-y-4">
      {data.warnings.length ? (
        <Notice tone="warn">
          <p className="font-semibold">Hay valores guardados que no pasan el esquema:</p>
          <ul className="mt-1 list-disc pl-5">
            {data.warnings.map((w: Json, i: number) => (
              <li key={i}>
                <code>{w.key}</code>: {w.message}
              </li>
            ))}
          </ul>
          <p className="mt-1 text-muted">La app no los corrige: elegí un valor válido para poder correr el paso.</p>
        </Notice>
      ) : null}
      <ParamForm params={step.params} values={values} onChange={setValues} warnings={data.warnings} origin={data.origin} accent={accent} />

      {isTrain ? (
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
              Una corrida por idioma × semilla (pl.seed_everything). La semilla es la unidad de réplica. La partición sigue con semilla fija 42.
            </p>
          </div>
        </div>
      ) : null}

      {step.inputs.length ? (
        <fieldset>
          <legend className="mb-1 text-xs font-semibold tracking-wide text-muted uppercase">Modelos de entrada (por run_id)</legend>
          <div className="grid gap-3 md:grid-cols-3">
            {step.inputs.map((inp) => {
              const opts = doneRuns.filter((r) => r.model_type === inp.model_type);
              return (
                <div key={inp.model_type}>
                  <label className="text-sm font-medium" htmlFor={`in-${inp.model_type}`}>
                    {inp.label}
                  </label>
                  <select id={`in-${inp.model_type}`} className="mt-1 w-full" value={inputs[inp.model_type] ?? ""} onChange={(e) => setInputs({ ...inputs, [inp.model_type]: e.target.value })}>
                    <option value="">El oficial de cada idioma</option>
                    {opts.map((r) => (
                      <option key={r.id} value={r.id}>
                        {r.language} · s{r.seed} · {r.id}
                        {r.judge_gate ? ` · ${meta?.judge_states?.[(r.judge_gate as Json).state]?.label ?? (r.judge_gate as Json).state}` : ""}
                      </option>
                    ))}
                  </select>
                  <p className="mt-1 text-xs text-muted">
                    Oficiales: {["es", "fr", "en"].map((l) => `${l} ${official[inp.model_type]?.[l] ? "✓" : "—"}`).join(" · ")}
                  </p>
                </div>
              );
            })}
          </div>
          {judgeInputs.length ? (
            <label className="mt-3 flex items-start gap-2 text-sm">
              <input type="checkbox" className="mt-1" checked={allowJudge} onChange={(e) => setAllowJudge(e.target.checked)} />
              <span>
                Usar jueces sin validar ({judgeInputs.map((i) => i.label).join(", ")}).{" "}
                <span className="text-muted">
                  Un juez sólo entra si su corrida tiene judge_gate.json con passed: true. Marcarlo lo permite igual y queda en la procedencia de la corrida y con
                  una advertencia en su página.
                </span>
              </span>
            </label>
          ) : null}
        </fieldset>
      ) : null}

      <div className="flex flex-wrap items-center gap-3">
        <button
          type="button"
          onClick={launch}
          disabled={busy || (isTrain && (!langs.length || !seedsOk))}
          className="rounded-md px-4 py-2 text-sm font-semibold text-white"
          style={{ background: accent }}
        >
          {step.kind === "generate" ? "Generar" : "Entrenar"} ({step.queue === "gpu" ? "cola GPU" : "cola CPU"})
        </button>
        <button type="button" onClick={save} disabled={busy} className="rounded-md border px-4 py-2 text-sm" style={{ borderColor: "var(--line)" }}>
          Guardar como vigente
        </button>
        {isTrain && !seedsOk ? <span className="text-xs" style={{ color: "#c0392b" }}>Semillas: enteros ≥ 0 separados por coma.</span> : null}
      </div>
      {msg ? <Notice tone={msg.tone === "error" ? "error" : "info"}>{msg.text}</Notice> : null}
    </div>
  );
}
