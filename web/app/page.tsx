"use client";
// Portada: la pregunta, el proceso de lectura con sus jueces, la hipótesis y el
// estado del proyecto. Todo el contenido sale de la API (PLAN_IPA.md,
// pipeline.yaml y lo que hay en disco); acá sólo hay rótulos.
import Link from "next/link";
import { Loading, useAppData } from "@/components/AppData";
import type { Json } from "@/components/api";
import { Inline, Source } from "@/components/Doc";
import { OpacityStrip } from "@/components/Opacity";
import { ProcessDiagram } from "@/components/ProcessDiagram";
import { Card, SectionTitle, StateBadge, useApi } from "@/components/ui";

function HypothesisCard({ item, decision }: { item: Json; decision: Json }) {
  if (!item) return null;
  return (
    <Card accent="var(--lexicon)" className="h-full">
      <div className="mb-2 flex flex-wrap items-center gap-2">
        <h3 className="text-lg font-bold">{item.label}</h3>
        {decision ? <StateBadge keyName="decision" /> : null}
      </div>
      <p className="leading-relaxed">
        <Inline text={item.body} />
      </p>
    </Card>
  );
}

function Status() {
  const { data } = useApi("/api/project/plan");
  if (!data) return <Loading />;
  const phases: Json[] = data.phases?.phases ?? [];
  const dec = data.decisions;
  return (
    <div className="grid gap-4 lg:grid-cols-[2fr_1fr]">
      <Card>
        <p className="mb-3 text-sm font-semibold">Fases</p>
        <ol className="grid gap-2 sm:grid-cols-2">
          {phases.map((p) => (
            <li key={p.id} className="flex items-start gap-2 text-sm">
              <span className="w-7 shrink-0 font-mono text-xs font-semibold text-muted">{p.id}</span>
              <span className="min-w-0 flex-1">
                <span className="block leading-snug">{p.title}</span>
                <span className="mt-0.5 flex flex-wrap items-center gap-1.5">
                  <StateBadge state={p.state} />
                  <span className="text-xs text-muted">{p.note}</span>
                </span>
              </span>
            </li>
          ))}
        </ol>
        <p className="mt-3 text-xs text-muted">El estado sale de las salidas en disco, del control de sus pasos en pipeline.yaml y de las decisiones pendientes que la afectan. Fuente de las fases: PLAN_IPA.md § {data.phases?.source?.section}</p>
      </Card>
      <Card accent="#b7791f">
        <p className="text-sm font-semibold">Esperan al usuario</p>
        <p className="mt-1 text-4xl font-bold tabular-nums" style={{ color: "#b7791f" }}>
          {dec?.pending ?? "—"}
        </p>
        <p className="text-sm text-muted">decisiones de {dec?.items?.length ?? "—"} en PLAN_IPA.md y PLAN_DATOS.md</p>
        <Link href="/plan/#decisiones" className="mt-3 inline-block text-sm font-semibold underline">
          Ver decisiones
        </Link>
      </Card>
    </div>
  );
}

export default function Home() {
  const { meta } = useAppData();
  const hyp = useApi("/api/project/hypothesis");
  const proc = useApi("/api/project/process");
  const h = hyp.data;
  return (
    <div className="space-y-12">
      <header className="space-y-3">
        <p className="text-xs font-semibold tracking-wider text-muted uppercase">Pasantía de grado · español, francés e inglés</p>
        <h1 className="max-w-4xl text-3xl leading-tight font-bold tracking-tight sm:text-4xl">{meta?.title ?? "TinySpeak"}</h1>
        {h?.question ? (
          <p className="max-w-3xl text-lg leading-relaxed">
            <Inline text={h.question} />
          </p>
        ) : (
          <Loading />
        )}
        <Source src={h?.source} />
      </header>

      <section>
        <SectionTitle n={1} title="Cómo lee el modelo">
          <Link href="/metodo/" className="text-sm underline">
            Paso a paso en Método
          </Link>
        </SectionTitle>
        <Card>{proc.data ? <ProcessDiagram data={proc.data} /> : <Loading />}</Card>
        {proc.data?.steps?.length ? (
          <ol className="mt-4 grid gap-3 md:grid-cols-5">
            {proc.data.steps.map((s: Json) => (
              <li key={s.n} className="text-sm">
                <p className="font-semibold">
                  <span className="mr-1 text-muted tabular-nums">{s.n}</span>
                  {s.label}
                </p>
              </li>
            ))}
          </ol>
        ) : null}
      </section>

      <section>
        <SectionTitle n={2} title="La hipótesis" />
        {!h ? (
          <Loading />
        ) : (
          <div className="space-y-4">
            {h.context ? (
              <p className="max-w-3xl leading-relaxed text-muted">
                <Inline text={h.context} />
              </p>
            ) : null}
            <div className="grid gap-4 md:grid-cols-2">
              <HypothesisCard item={h.h2} decision={h.decision} />
              <HypothesisCard item={h.h1} decision={h.decision} />
            </div>
            {h.decision ? (
              <Card accent="#b7791f">
                <div className="flex flex-wrap items-center gap-2">
                  <StateBadge keyName="decision" />
                  <span className="text-xs text-muted">
                    {h.decision.file}, decisión {h.decision.n}
                  </span>
                </div>
                <p className="mt-2 leading-relaxed">
                  <Inline text={h.decision.text} />
                </p>
              </Card>
            ) : null}
            <div className="grid gap-4 md:grid-cols-2">
              <Card>
                <p className="mb-1 text-sm font-semibold">Opacidad medida</p>
                <OpacityStrip />
              </Card>
              <Card>
                <p className="mb-1 text-sm font-semibold">{h.prediction?.label}</p>
                <p className="text-sm leading-relaxed">
                  <Inline text={h.prediction?.body} />
                </p>
                <p className="mt-3 text-sm leading-relaxed">
                  <Inline text={h.effect} />
                </p>
              </Card>
            </div>
            {h.conclusion ? (
              <details className="card p-4 text-sm">
                <summary className="cursor-pointer font-semibold">{h.conclusion.label}</summary>
                <p className="mt-2 leading-relaxed">
                  <Inline text={h.conclusion.body} />
                </p>
              </details>
            ) : null}
            <Source src={h.source} />
          </div>
        )}
      </section>

      <section>
        <SectionTitle n={3} title="Dónde está el proyecto">
          <Link href="/plan/" className="text-sm underline">
            Plan completo
          </Link>
        </SectionTitle>
        <Status />
      </section>
    </div>
  );
}
