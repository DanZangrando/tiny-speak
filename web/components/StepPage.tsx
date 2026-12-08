"use client";
// Página de un paso que se entrena (jueces, centroides, TinyEyes, TinyReader): primero
// qué recibe, qué hace y con qué parámetros (pipeline.yaml + api/schema.py); después
// lanzar con el lanzador del repo y ver los informes de test que dejó.
import { useState } from "react";
import { Loading, useAppData } from "./AppData";
import type { Json, Step } from "./api";
import { ControlBadge, ControlBox } from "./Badges";
import { ReportsBrowser } from "./Reports";
import { groupColor } from "./routes";
import { RESULTS_MODE } from "./mode";
import { RunsTable, StepRunner, useRuns } from "./StepRunner";

const TABS = [
  { key: "resultados", label: "Resultados de test" },
  { key: "correr", label: "Correr" },
] as const;

function Flow({ step }: { step: Step }) {
  if (!step.receives.length && !step.delivers.length) return null;
  const chip = (n: Json) => (
    <li key={n.id} className="rounded border px-2 py-1 text-xs" style={{ borderColor: "var(--line)" }} title={n.id}>
      {n.label}
    </li>
  );
  return (
    <div className="grid gap-3 text-sm md:grid-cols-[1fr_auto_1fr]">
      <div>
        <p className="mb-1 text-xs font-semibold tracking-wide text-muted uppercase">Recibe</p>
        <ul className="flex flex-wrap gap-1.5">{step.receives.map(chip)}</ul>
      </div>
      <p className="hidden self-center text-muted md:block" aria-hidden>
        →
      </p>
      <div>
        <p className="mb-1 text-xs font-semibold tracking-wide text-muted uppercase">Entrega</p>
        <ul className="flex flex-wrap gap-1.5">{step.delivers.map(chip)}</ul>
      </div>
    </div>
  );
}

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
      <Flow step={step} />
      {step.command ? (
        <p className="text-xs text-muted">
          Se corre con <code>{step.command}</code>
          {step.outputs ? (
            <>
              {" "}
              → <code>{step.outputs}</code>
            </>
          ) : null}
        </p>
      ) : null}
      <ControlBox control={step.control} />
      {step.related_controls.length ? (
        <details className="text-sm">
          <summary className="cursor-pointer text-muted">Controles de los otros nodos que cubre esta página ({step.related_controls.length})</summary>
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

function Results({ step }: { step: Step }) {
  if (step.runner === "judge")
    return <ReportsBrowser step="judges" judge={step.model_type === "judge_phonemes" ? "phonemes" : "words"} centroids />;
  if (step.runner === "centroids") return <ReportsBrowser step="judges" centroids />;
  if (step.runner === "eyes") return <ReportsBrowser step="eyes" />;
  if (step.runner === "reader") return <ReportsBrowser step="reader" />;
  return null;
}

export function StepPage({ stepId }: { stepId: string }) {
  const { stepById } = useAppData();
  const step = stepById(stepId);
  const { runs, reload } = useRuns(stepId);
  const [tab, setTab] = useState<(typeof TABS)[number]["key"]>("resultados");
  if (!step) return <Loading />;
  const accent = groupColor(step.group);
  return (
    <div>
      <StepHeader step={step} accent={accent} />
      <div role="tablist" className="mb-4 flex gap-1 overflow-x-auto border-b" style={{ borderColor: "var(--line)" }}>
        {TABS.filter((t) => !RESULTS_MODE || t.key !== "correr").map((t) => (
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
        {tab === "resultados" ? (
          <Section title="Informes de test">
            <Results step={step} />
          </Section>
        ) : null}
        {tab === "correr" && !RESULTS_MODE ? (
          <>
            <Section title="Configuración y lanzamiento">
              <StepRunner step={step} accent={accent} onLaunched={reload} />
            </Section>
            <Section title="Corridas de este paso lanzadas desde la app">{runs ? <RunsTable runs={runs} /> : <Loading />}</Section>
          </>
        ) : null}
      </div>
    </div>
  );
}
