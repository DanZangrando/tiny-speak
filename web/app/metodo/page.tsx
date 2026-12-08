"use client";
// Método: el modelo paso a paso (paper/paper.html §3), sus condiciones, materiales,
// procedimiento y medidas (§4–§6), y los controles de PLAN_IPA.md §5. El texto se lee
// de los documentos; acá sólo hay rótulos.
import Link from "next/link";
import { Loading } from "@/components/AppData";
import type { Json } from "@/components/api";
import { DocBlocks, DocList, DocTable, Inline, Source } from "@/components/Doc";
import { paperHtmlUrl } from "@/components/mode";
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
        <SectionTitle n={1} title="El modelo, paso a paso" />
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

      {m.conditions ? (
        <section>
          <SectionTitle n={3} title="Condiciones de TinyReader" />
          <Card>
            <DocTable table={m.conditions} />
          </Card>
          <Source src={m.sources?.[1]} />
        </section>
      ) : null}

      {m.sections?.length ? (
        <section>
          <SectionTitle n={4} title="Materiales, procedimiento y medidas">
            <a href={paperHtmlUrl()} target="_blank" rel="noreferrer" className="text-sm underline">
              Leer el paper entero
            </a>
          </SectionTitle>
          <div className="space-y-3">
            {m.sections.map((sec: Json) => (
              <details key={sec.title} className="card p-4">
                <summary className="cursor-pointer font-semibold">{sec.title}</summary>
                <div className="mt-3">
                  <DocBlocks blocks={sec.blocks} compact />
                </div>
                <Source src={sec.source} />
              </details>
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
