"use client";
import Link from "next/link";
import { useEffect, useState } from "react";
import { Loading, useAppData } from "@/components/AppData";
import { ApiError, apiGet, apiSend, type Json } from "@/components/api";
import { JudgeBadge, LangPill, Notice, Pill, RunStateBadge } from "@/components/Badges";

export default function ModelosPage() {
  const { steps, meta, refreshStatus } = useAppData();
  const [data, setData] = useState<Json | null>(null);
  const [msg, setMsg] = useState<string | null>(null);
  // Un juez sin validar devuelve 409: se ofrece promoverlo igual, de forma explícita
  const [blocked, setBlocked] = useState<{ id: string; reason: string } | null>(null);
  const load = () => apiGet("/api/models").then(setData).catch(() => undefined);
  useEffect(() => {
    load();
  }, []);
  async function promote(id: string, allow = false) {
    try {
      await apiSend("POST", "/api/models/promote", { ckpt_id: id, allow_unvalidated_judge: allow });
      setMsg(allow ? `Corrida ${id} promovida a oficial SIN validar el juez: queda en su procedencia.` : `Corrida ${id} promovida a oficial.`);
      setBlocked(null);
      load();
      refreshStatus();
    } catch (e) {
      const text = e instanceof ApiError ? e.message : String(e);
      if (e instanceof ApiError && e.status === 409 && data?.runs?.find((r: Json) => r.run_id === id)?.judge_gate) {
        setBlocked({ id, reason: text });
        setMsg(null);
      } else setMsg(text);
    }
  }
  if (!data) return <Loading />;
  const trainSteps = steps.filter((s) => s.kind === "train");
  return (
    <div className="space-y-6">
      <header>
        <h1 className="text-2xl font-bold">Modelos</h1>
        <p className="mt-1 max-w-3xl text-muted">
          Cada entrenamiento es una corrida con procedencia (semilla, parámetros, datos, commit). Una corrida nueva nunca reemplaza a la oficial: se promueve a
          mano. Las métricas son de validación, el conjunto que elige el checkpoint.
        </p>
      </header>
      {msg ? <Notice>{msg}</Notice> : null}
      {blocked ? (
        <Notice tone="warn">
          <p>{blocked.reason}</p>
          <div className="mt-2 flex flex-wrap gap-2">
            <button type="button" className="rounded border px-3 py-1 text-sm" style={{ borderColor: "#c0392b", color: "#c0392b" }} onClick={() => promote(blocked.id, true)}>
              Promover igual, sin validar
            </button>
            <button type="button" className="rounded border px-3 py-1 text-sm" style={{ borderColor: "var(--line)" }} onClick={() => setBlocked(null)}>
              Cancelar
            </button>
          </div>
        </Notice>
      ) : null}
      {trainSteps.map((s) => {
        const rs = data.runs.filter((r: Json) => r.model_type === s.model_type);
        return (
          <section key={s.id} className="card p-4">
            <div className="flex flex-wrap items-baseline justify-between gap-2">
              <h2 className="text-lg font-semibold">{s.label}</h2>
              <Link className="text-sm underline" href={`${s.route}/`}>
                ir al paso
              </Link>
            </div>
            {!rs.length ? (
              <p className="mt-2 text-sm text-muted">Sin corridas.</p>
            ) : (
              <div className="mt-2 overflow-x-auto">
                <table className="w-full min-w-[560px] text-sm">
                  <thead className="text-left text-xs text-muted">
                    <tr>
                      <th className="pr-3">Idioma</th>
                      <th className="pr-3">Semilla</th>
                      <th className="pr-3">Estado</th>
                      <th className="pr-3">{s.primary_metric} (última época)</th>
                      <th className="pr-3">Azar</th>
                      {s.model_type && meta?.judge_model_types?.includes(s.model_type) ? <th className="pr-3">Juez</th> : null}
                      <th className="pr-3">Corrida</th>
                      <th />
                    </tr>
                  </thead>
                  <tbody>
                    {rs.map((r: Json) => (
                      <tr key={r.run_id} className="border-t" style={{ borderColor: "var(--line)" }}>
                        <td className="py-1 pr-3">
                          <LangPill code={r.language} />
                        </td>
                        <td className="pr-3">{r.seed}</td>
                        <td className="pr-3">
                          <RunStateBadge status={r.status} />
                        </td>
                        <td className="pr-3">{r.summary.value != null ? Number(r.summary.value).toFixed(3) : "—"}</td>
                        <td className="pr-3 text-muted">{r.summary.chance != null ? (r.summary.chance * (r.summary.scale ?? 1)).toFixed(3) : "s/d"}</td>
                        {s.model_type && meta?.judge_model_types?.includes(s.model_type) ? (
                          <td className="pr-3">
                            <JudgeBadge gate={r.judge_gate} forced={!!r.judge_override} />
                          </td>
                        ) : null}
                        <td className="pr-3">
                          <Link className="font-mono text-xs underline decoration-dotted" href={`/entrenamiento/corridas/?id=${encodeURIComponent(r.run_id)}`}>
                            {r.run_id}
                          </Link>
                        </td>
                        <td>
                          {r.official ? (
                            <Pill color="var(--lexicon)">oficial</Pill>
                          ) : r.status === "done" ? (
                            <button type="button" className="rounded border px-2 py-0.5 text-xs" style={{ borderColor: "var(--line)" }} onClick={() => promote(r.run_id)}>
                              Promover a oficial
                            </button>
                          ) : null}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </section>
        );
      })}
      <section className="card p-4">
        <h2 className="text-lg font-semibold">Metadatos legados de Streamlit</h2>
        <p className="mt-1 text-sm text-muted">
          {data.legacy.length} archivos <code>.ckpt.meta.json</code> en data/checkpoints/, {data.legacy.filter((x: Json) => x.ckpt_exists).length} con su
          checkpoint. No tienen procedencia ni semilla; varios salen de otra versión del código. Se ven en la sección Resultados de cada paso.
        </p>
      </section>
    </div>
  );
}
