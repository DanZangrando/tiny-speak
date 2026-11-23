"use client";
// Método: el proceso paso a paso con los jueces, las pérdidas, las variantes
// S0/S1/oráculo y los controles. Texto de PLAN_IPA.md §0, §0b, §4 y §5.
import Link from "next/link";
import { Loading } from "@/components/AppData";
import type { Json } from "@/components/api";
import { DocBlocks, DocList, DocTable, Inline, Source } from "@/components/Doc";
import { ProcessDiagram } from "@/components/ProcessDiagram";
import { Card, PageHeader, SectionTitle, StateBadge, useApi } from "@/components/ui";

function StepCard({ it }: { it: Json }) {
  return (
    <li className="card flex gap-4 p-4 sm:p-5">
      <span className="flex h-8 w-8 shrink-0 items-center justify-center rounded-full text-sm font-bold text-white" style={{ background: "var(--lexicon)" }}>
        {it.n}
      </span>
      <div className="min-w-0 space-y-2">
        <h3 className="font-bold">{it.label ?? <Inline text={it.text} />}</h3>
        {it.body ? (
          <p className="leading-relaxed">
            <Inline text={it.body} />
          </p>
        ) : null}
        {it.children?.length ? <DocBlocks blocks={it.children} compact /> : null}
      </div>
    </li>
  );
}

export default function MetodoPage() {
  const { data: m } = useApi("/api/project/method");
  if (!m) return <Loading />;
  const proc = m.process;
  return (
    <div className="space-y-12">
      <PageHeader eyebrow="Método" color="var(--lexicon)" title={proc?.source?.section ?? "Método"} lead={<Inline text={m.intro} />}>
        <Source src={proc?.source} />
      </PageHeader>

      <section>
        <Card>
          <ProcessDiagram data={proc} />
        </Card>
      </section>

      <section>
        <SectionTitle n={1} title="El proceso, paso a paso" />
        <ol className="space-y-3">
          {proc.steps.map((it: Json) => (
            <StepCard key={it.n} it={it} />
          ))}
        </ol>
      </section>

      {proc.losses?.length ? (
        <section>
          <SectionTitle n={2} title="Pérdidas" />
          <div className="grid gap-4 md:grid-cols-2">
            {proc.losses.map((l: Json) => (
              <Card key={l.module} accent="var(--lexicon)">
                <p className="font-semibold">{l.module}</p>
                <p className="mt-1 leading-relaxed">
                  <Inline text={l.text} />
                </p>
              </Card>
            ))}
          </div>
        </section>
      ) : null}

      {m.variants ? (
        <section>
          <SectionTitle n={3} title="Variantes: dónde vive el efecto" />
          <Card>
            <DocTable table={m.variants} />
            {m.effect ? (
              <p className="mt-4 leading-relaxed">
                <Inline text={m.effect} />
              </p>
            ) : null}
          </Card>
          <Source src={m.sources?.[1]} />
        </section>
      ) : null}

      {m.changes?.length ? (
        <section>
          <SectionTitle n={4} title={m.changes_title?.replace(/:$/, "") ?? "Cambios del plan"}>
            <StateBadge keyName="planificado" />
          </SectionTitle>
          <div className="grid gap-4 md:grid-cols-2">
            {m.changes.map((c: Json) => (
              <Card key={c.label ?? c.text}>
                <p className="font-semibold">{c.label}</p>
                <p className="mt-1 text-sm leading-relaxed">
                  <Inline text={c.body} />
                </p>
                {c.children?.length ? (
                  <div className="mt-2">
                    <DocBlocks blocks={c.children} compact />
                  </div>
                ) : null}
              </Card>
            ))}
          </div>
        </section>
      ) : null}

      {m.opacity ? (
        <section>
          <SectionTitle n={5} title="Cómo se mide la opacidad">
            <Link href="/datos/vocabulario/" className="text-sm underline">
              Valores medidos
            </Link>
          </SectionTitle>
          <Card>
            <DocList list={{ ordered: false, items: m.opacity.items }} />
          </Card>
          <Source src={m.opacity.source} />
        </section>
      ) : null}

      {m.controls ? (
        <section>
          <SectionTitle n={6} title="Controles y criterios de aceptación">
            <StateBadge keyName="planificado" />
          </SectionTitle>
          <Card>
            <DocTable table={m.controls} />
          </Card>
          <Source src={m.sources?.[2]} />
        </section>
      ) : null}

      <section>
        <Link href="/metodo/pipeline/" className="card block p-4 hover:shadow-md">
          <p className="font-semibold">Grafo del pipeline →</p>
          <p className="mt-1 text-sm text-muted">Cada nodo de pipeline.yaml con lo que recibe, entrega, sus parámetros y su estado de control.</p>
        </Link>
      </section>
    </div>
  );
}
