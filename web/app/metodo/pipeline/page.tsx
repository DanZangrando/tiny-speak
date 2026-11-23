"use client";
// Generada desde pipeline.yaml (GET /api/pipeline): nada de esta página está
// escrito a mano salvo la forma de mostrarlo.
import { useEffect, useMemo, useState } from "react";
import { Loading, useAppData } from "@/components/AppData";
import { apiGet, type Json } from "@/components/api";
import { ControlBadge, LangPill, Notice, Pill } from "@/components/Badges";

const TYPE_LABEL: Record<string, string> = {
  imagen: "entrada",
  canal: "vía",
  preproceso: "preproceso",
  herramienta: "paso",
  dato: "dato",
};

function fmtDefault(v: Json): string {
  if (v == null) return "—";
  if (typeof v === "object") return Array.isArray(v) ? `[${v.join(", ")}]` : Object.entries(v).map(([k, x]) => `${k}: ${x}`).join(", ");
  return String(v);
}

function NodeCard({ n, onJump }: { n: Json; onJump: (id: string) => void }) {
  const compact = n.type === "dato" || n.type === "imagen" || n.type === "canal";
  const plannedColor = "#7b8090";
  return (
    <article
      id={`n-${n.id}`}
      className={`card p-3 text-sm ${n.planned ? "border-dashed" : ""}`}
      style={n.planned ? { borderColor: plannedColor, opacity: 0.9 } : undefined}
    >
      <div className="flex flex-wrap items-center gap-2">
        <code className="text-xs text-muted">{n.id}</code>
        <Pill color="var(--muted)">{TYPE_LABEL[n.type] ?? n.type}</Pill>
        {n.planned ? <Pill color={plannedColor}>Planificado: no está en el código</Pill> : null}
        {n.control_state ? <ControlBadge control={n.control_state} /> : null}
      </div>
      <h3 className={`mt-1.5 font-semibold ${compact ? "text-sm" : ""}`}>{n.label}</h3>
      {!compact ? (
        <>
          {n.agent ? (
            <p className="mt-1 text-xs text-muted">
              Agente: {n.agent}
              {n.skills?.length ? ` · skills: ${n.skills.join(", ")}` : ""}
              {n.track ? ` · ${n.track}` : ""}
            </p>
          ) : null}
          <div className="mt-2 grid gap-2 sm:grid-cols-2">
            <div>
              <p className="text-xs font-semibold text-muted">Recibe</p>
              <ul className="mt-0.5 space-y-0.5">
                {n.receives.length ? (
                  n.receives.map((r: Json) => (
                    <li key={r.id}>
                      <button type="button" className="text-left text-xs underline decoration-dotted" onClick={() => onJump(r.id)}>
                        {r.label}
                      </button>
                    </li>
                  ))
                ) : (
                  <li className="text-xs text-muted">—</li>
                )}
              </ul>
            </div>
            <div>
              <p className="text-xs font-semibold text-muted">Entrega</p>
              <ul className="mt-0.5 space-y-0.5">
                {n.delivers.map((r: Json) => (
                  <li key={r.id}>
                    <button type="button" className="text-left text-xs underline decoration-dotted" onClick={() => onJump(r.id)}>
                      {r.label}
                    </button>
                  </li>
                ))}
              </ul>
            </div>
          </div>
          {n.params?.length ? (
            <details className="mt-2">
              <summary className="cursor-pointer text-xs font-semibold">Parámetros ({n.params.length})</summary>
              <div className="overflow-x-auto">
                <table className="mt-1 w-full min-w-[360px] text-xs">
                  <tbody>
                    {n.params.map((p: Json) => (
                      <tr key={p.key} className="border-t align-top" style={{ borderColor: "var(--line)" }}>
                        <td className="py-1 pr-2 font-mono">{p.key}</td>
                        <td className="py-1 pr-2">{fmtDefault(p.default)}</td>
                        <td className="py-1 pr-2 text-muted">{p.min != null ? `${p.min}–${p.max}` : ""}</td>
                        <td className="py-1 text-muted">{p.help}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </details>
          ) : null}
          {n.control_state?.detail ? (
            <p className="mt-2 border-l-2 pl-2 text-xs leading-relaxed text-muted" style={{ borderColor: n.control_state.color }}>
              <span className="font-semibold">Control:</span> {n.control_state.detail}
            </p>
          ) : null}
        </>
      ) : null}
    </article>
  );
}

export default function PipelinePage() {
  const { error } = useAppData();
  const [p, setP] = useState<Json | null>(null);
  const [flash, setFlash] = useState<string | null>(null);
  useEffect(() => {
    apiGet("/api/pipeline").then(setP).catch(() => undefined);
  }, []);
  const layers = useMemo(() => {
    const m = new Map<number, Json[]>();
    for (const n of p?.nodes ?? []) m.set(n.layer, [...(m.get(n.layer) ?? []), n]);
    return Array.from(m.entries()).sort((a, b) => a[0] - b[0]);
  }, [p]);
  function jump(id: string) {
    document.getElementById(`n-${id}`)?.scrollIntoView({ behavior: "smooth", block: "center" });
    setFlash(id);
    setTimeout(() => setFlash(null), 1500);
  }
  if (!p) return error ? null : <Loading />;
  return (
    <div className="space-y-10">
      <style>{flash ? `#n-${flash}{outline:2px solid var(--sound)}` : ""}</style>
      <header className="space-y-2">
        <p className="text-xs font-semibold tracking-wider uppercase" style={{ color: "var(--lexicon)" }}>Método · pipeline.yaml</p>
        <h1 className="text-2xl font-bold tracking-tight sm:text-3xl">Grafo del pipeline</h1>
        <details className="max-w-4xl text-sm">
          <summary className="cursor-pointer text-muted">Pregunta según pipeline.yaml</summary>
          <p className="mt-2 leading-relaxed">{p.question}</p>
        </details>
      </header>

      <section className="grid gap-3 md:grid-cols-2">
        <div className="card p-3 text-sm">
          <h2 className="font-semibold">Muestra (lo implementado hoy)</h2>
          <p className="mt-1 text-muted">{p.sample}</p>
        </div>
        <div className="card p-3 text-sm">
          <h2 className="font-semibold">Réplicas</h2>
          <p className="mt-1 text-muted">{p.replicates}</p>
        </div>
        <div className="card p-3 text-sm md:col-span-2">
          <h2 className="font-semibold">Condiciones</h2>
          <ul className="mt-2 space-y-1.5">
            {p.conditions?.map((c: Json) => (
              <li key={c.name} className="flex flex-wrap items-center gap-2">
                <LangPill code={c.name} />
                <span>{c.orthography}</span>
                <span className="text-xs text-muted">opacidad medida en Datos → Vocabulario y opacidad</span>
              </li>
            ))}
          </ul>
        </div>
      </section>

      <section className="space-y-4">
        <h2 className="text-xl font-bold">Pasos, en orden</h2>
        <p className="text-sm text-muted">
          Cada etapa agrupa los nodos que dependen sólo de etapas anteriores. Los nodos planificados tienen borde punteado. Tocá lo que recibe o entrega un
          paso para ir a ese nodo.
        </p>
        {layers.map(([layer, nodes]) => (
          <div key={layer}>
            <h3 className="mb-2 text-sm font-semibold text-muted">Etapa {layer + 1}</h3>
            <div className="grid gap-3 lg:grid-cols-2">
              {nodes.map((n: Json) => (
                <NodeCard key={n.id} n={n} onJump={jump} />
              ))}
            </div>
          </div>
        ))}
      </section>

      <section className="space-y-2">
        <h2 className="text-xl font-bold">Medidas</h2>
        <ul className="space-y-2">
          {p.measures?.map((m: Json) => (
            <li key={m.name} className={`card p-3 text-sm ${m.description?.startsWith("PLANIFICADO") ? "border-dashed" : ""}`}>
              <span className="font-semibold">{m.name}</span> <span className="text-xs text-muted">({m.from.join(", ")})</span>
              <p className="mt-0.5 text-muted">{m.description}</p>
            </li>
          ))}
        </ul>
      </section>

      <section className="space-y-2">
        <h2 className="text-xl font-bold">Controles que faltan</h2>
        <Notice tone="warn">
          <ul className="list-disc pl-5">
            {p.missing_controls?.map((m: string) => (
              <li key={m}>{m}</li>
            ))}
          </ul>
        </Notice>
      </section>

      <section className="space-y-2">
        <h2 className="text-xl font-bold">Supervisión</h2>
        <ul className="space-y-1.5 text-sm">
          {p.oversight?.map((o: Json) => (
            <li key={o.agent} className="card p-2.5">
              <span className="font-semibold">{o.agent}</span> <span className="text-muted">· {o.when}</span>
              <p className="text-muted">{o.checks}</p>
            </li>
          ))}
        </ul>
      </section>
    </div>
  );
}
