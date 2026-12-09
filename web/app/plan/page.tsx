"use client";
// Plan: fases F0–F7 con su estado (archivos en disco, control.status de sus
// pasos en pipeline.yaml y decisiones pendientes que las afectan), decisiones que
// esperan al usuario, controles que faltan y riesgos. Contenido de PLAN_IPA.md,
// PLAN_DATOS.md, MIGRACION.md y pipeline.yaml vía /api/project/plan.
import { Loading } from "@/components/AppData";
import type { Json } from "@/components/api";
import { DocBlocks, Inline, Source } from "@/components/Doc";
import { Card, PageHeader, SectionTitle, StateBadge, useApi } from "@/components/ui";
import { ControlBadge, Notice } from "@/components/Badges";
import Link from "next/link";

function Phase({ p }: { p: Json }) {
  return (
    <li className="card p-4 sm:p-5" style={{ borderLeft: `4px solid ${p.state.color}` }}>
      <div className="flex flex-wrap items-center gap-2">
        <span className="font-mono text-sm font-bold">{p.id}</span>
        <h3 className="font-bold">{p.title}</h3>
        <StateBadge state={p.state} />
        <span className="min-w-0 text-xs text-muted">{p.note}</span>
      </div>
      {p.lead ? (
        <p className="mt-2 text-sm leading-relaxed">
          <Inline text={p.lead} />
        </p>
      ) : null}
      {p.blocks?.length ? (
        <details className="mt-2">
          <summary className="cursor-pointer text-sm text-muted">Detalle</summary>
          <div className="mt-2">
            <DocBlocks blocks={p.blocks} compact />
          </div>
        </details>
      ) : null}
      {p.controls?.length || p.decisions?.length ? (
        <div className="mt-3 grid gap-3 md:grid-cols-2">
          {p.controls?.length ? (
            <div className="min-w-0">
              <p className="mb-1 text-xs font-semibold tracking-wide text-muted uppercase">Controles de sus pasos (pipeline.yaml)</p>
              <ul className="space-y-2 text-sm">
                {p.controls.map((c: Json) => (
                  <li key={c.node} className="min-w-0">
                    <div className="flex flex-wrap items-center gap-2">
                      <ControlBadge control={c.control} />
                      <code className="text-xs text-muted">{c.node}</code>
                    </div>
                    <p className="mt-0.5 text-xs leading-relaxed">{c.label}</p>
                    {c.missing.length ? (
                      <ul className="mt-1 list-disc pl-5 text-xs leading-relaxed" style={{ color: "#a0640c" }}>
                        {c.missing.map((m: Json) => (
                          <li key={m.text}>{m.text}</li>
                        ))}
                      </ul>
                    ) : null}
                    {c.control?.detail ? (
                      <details className="mt-1">
                        <summary className="cursor-pointer text-xs text-muted">Evidencia</summary>
                        <p className="mt-1 text-xs leading-relaxed text-muted">{c.control.detail}</p>
                      </details>
                    ) : null}
                  </li>
                ))}
              </ul>
            </div>
          ) : null}
          {p.decisions?.length ? (
            <div className="min-w-0">
              <p className="mb-1 text-xs font-semibold tracking-wide text-muted uppercase">Decisiones pendientes que la afectan</p>
              <ul className="space-y-1.5 text-xs leading-relaxed">
                {p.decisions.map((d: Json) => (
                  <li key={d.id} className="flex gap-2">
                    <span className="shrink-0 font-mono text-muted">{d.id}</span>
                    <span className="min-w-0">
                      <Inline text={d.text} />
                    </span>
                  </li>
                ))}
              </ul>
            </div>
          ) : null}
        </div>
      ) : null}
      {p.evidence?.length ? (
        <ul className="mt-3 flex flex-wrap gap-x-4 gap-y-1 text-xs">
          {p.evidence.map((e: Json) => (
            <li key={e.path} className={e.exists ? "" : "text-muted"}>
              <span aria-hidden className="mr-1" style={{ color: e.exists ? "var(--lexicon)" : "var(--muted)" }}>
                {e.exists ? "●" : "○"}
              </span>
              <code>{e.path}</code>
              <span className="sr-only">{e.exists ? " en disco" : " falta"}</span>
            </li>
          ))}
        </ul>
      ) : null}
    </li>
  );
}

function Decisions({ dec }: { dec: Json }) {
  const files: string[] = Array.from(new Set(dec.items.map((d: Json) => d.file)));
  return (
    <div className="grid gap-4 lg:grid-cols-2">
      {files.map((f) => (
        <Card key={f}>
          <p className="mb-3 text-sm font-semibold">{f}</p>
          <ol className="space-y-3">
            {dec.items
              .filter((d: Json) => d.file === f)
              .map((d: Json) => (
                <li key={d.id} className="flex gap-3 text-sm">
                  <span className="w-5 shrink-0 text-right font-mono text-xs text-muted">{d.n}</span>
                  <div className="min-w-0 space-y-1">
                    <StateBadge keyName={d.state} />
                    <p className="leading-relaxed">
                      <Inline text={d.text} />
                    </p>
                  </div>
                </li>
              ))}
          </ol>
        </Card>
      ))}
    </div>
  );
}

export default function PlanPage() {
  const { data } = useApi("/api/project/plan");
  if (!data) return <Loading />;
  const ph = data.phases;
  const mig = data.migracion ?? {};
  return (
    <div className="space-y-12">
      <PageHeader eyebrow="Plan · registro histórico" title="El plan original (hasta el 2026-12-04)" lead={<DocBlocks blocks={data.intro} />}>
        <Notice tone="warn">
          Esta página muestra el plan con el que empezó la migración (PLAN_IPA.md, PLAN_DATOS.md, MIGRACION.md): fases, decisiones y riesgos de entonces, incluido TinySpeller (S0, S1), que el diseño final reemplazó. Las decisiones «pendientes» de acá ya se resolvieron o se descartaron.{" "}
          El estado actual es la corrida citable (<Link className="underline" href="/resultados/experimento/">Resultados › Experimento</Link>) y el método vigente está en <Link className="underline" href="/tesis/">el paper</Link>.
        </Notice>
      </PageHeader>

      <section>
        <SectionTitle n={1} title="Fases" />
        <ol className="space-y-3">
          {ph.phases.map((p: Json) => (
            <Phase key={p.id} p={p} />
          ))}
        </ol>
        {ph.diagram ? (
          <details className="mt-3">
            <summary className="cursor-pointer text-sm text-muted">Orden y paralelismo de las fases</summary>
            <pre className="mt-2 overflow-x-auto rounded-md border p-3 text-xs leading-relaxed" style={{ borderColor: "var(--line)", background: "var(--surface)" }}>
              {ph.diagram}
            </pre>
          </details>
        ) : null}
        <Source src={ph.source} />
      </section>

      <section>
        <SectionTitle n={2} title="Decisiones del usuario" id="decisiones">
          <span className="text-sm text-muted">
            {data.decisions.pending} pendientes de {data.decisions.items.length}
          </span>
        </SectionTitle>
        <Decisions dec={data.decisions} />
      </section>

      <section>
        <SectionTitle n={3} title="Pre-registro de la opacidad" />
        <Card>
          {data.preregistro.exists ? (
            <div className="space-y-2 text-sm">
              <StateBadge keyName="hecho" />
              <p className="font-semibold">{data.preregistro.title}</p>
              <ul className="list-disc pl-5 text-muted">
                {data.preregistro.sections.map((s: Json) => (
                  <li key={s.title}>{s.title}</li>
                ))}
              </ul>
              <p className="text-xs text-muted">{data.preregistro.path}</p>
            </div>
          ) : (
            <p className="flex flex-wrap items-center gap-2 text-sm">
              <StateBadge keyName="planificado" /> Todavía no existe <code>{data.preregistro.path}</code>: la opacidad se registra antes de entrenar.
            </p>
          )}
        </Card>
      </section>

      <section>
        <SectionTitle n={4} title="Controles que faltan">
          <StateBadge keyName="sin control" />
        </SectionTitle>
        <Card>
          <ul className="list-disc space-y-1.5 pl-5 text-sm leading-relaxed">
            {data.missing_controls.map((m: string) => (
              <li key={m}>{m}</li>
            ))}
          </ul>
        </Card>
        <p className="mt-1 text-xs text-muted">Fuente: pipeline.yaml (missing_controls)</p>
      </section>

      <section className="space-y-3">
        <SectionTitle n={5} title="Más detalle" />
        {data.risks.filter(Boolean).map((r: Json) => (
          <details key={r.source.file} className="card p-4">
            <summary className="cursor-pointer font-semibold">
              Riesgos · {r.source.file} § {r.source.section}
            </summary>
            <div className="mt-3">
              <DocBlocks blocks={r.blocks} compact />
            </div>
          </details>
        ))}
        {data.checked ? (
          <details className="card p-4">
            <summary className="cursor-pointer font-semibold">
              {data.checked.source.section} · {data.checked.source.file}
            </summary>
            <div className="mt-3">
              <DocBlocks blocks={data.checked.blocks} compact />
            </div>
          </details>
        ) : null}
        {mig.issues?.length ? (
          <details className="card p-4">
            <summary className="cursor-pointer font-semibold">Problemas detectados en el código · MIGRACION.md</summary>
            <ol className="mt-3 space-y-1.5 text-sm">
              {mig.issues.map((i: Json) => (
                <li key={`${i.group}-${i.n}`} className="flex gap-2">
                  <span className="w-5 shrink-0 text-right font-mono text-xs text-muted">{i.n}</span>
                  <span className={`min-w-0 leading-relaxed ${i.resolved ? "text-muted line-through" : ""}`}>
                    <Inline text={i.text} />
                    {i.group ? <span className="ml-2 text-xs text-muted no-underline">({i.group})</span> : null}
                  </span>
                </li>
              ))}
            </ol>
          </details>
        ) : null}
        {mig.questions?.length ? (
          <details className="card p-4">
            <summary className="cursor-pointer font-semibold">Preguntas abiertas de la migración · MIGRACION.md</summary>
            <ol className="mt-3 space-y-1.5 text-sm">
              {mig.questions.map((q: Json) => (
                <li key={q.n} className="flex gap-2">
                  <span className="w-5 shrink-0 text-right font-mono text-xs text-muted">{q.n}</span>
                  <span className={`min-w-0 leading-relaxed ${q.resolved ? "text-muted" : ""}`}>
                    <Inline text={q.text} />
                  </span>
                </li>
              ))}
            </ol>
          </details>
        ) : null}
      </section>
    </div>
  );
}
