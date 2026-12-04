"use client";
// Entrenamiento: los pasos del modelo en el orden del paper (jueces, compuerta,
// centroides, TinyEyes, TinyReader), con su estado de control (pipeline.yaml) y cuántos
// informes de test hay de cada uno. Las descripciones salen de api/schema.py.
import Link from "next/link";
import { Loading, useAppData } from "@/components/AppData";
import type { Json, Step } from "@/components/api";
import { ControlBadge } from "@/components/Badges";
import { Inline } from "@/components/Doc";
import { groupColor } from "@/components/routes";
import { Card, LinkCard, PageHeader, SectionTitle, useApi } from "@/components/ui";

const ORDER = ["train_ears_phonemes", "train_ears_words", "gate", "centroids", "train_eyes", "train_reader"];

function count(step: Step, rep: Record<string, Json | null>): string | null {
  const rows = (k: string) => (rep[k]?.rows ?? []).filter((r: Json) => r.origin !== "piloto");
  if (step.runner === "judge") return `${rows("judges").filter((r: Json) => (step.model_type === "judge_phonemes") === (r.judge === "phonemes")).length} informes`;
  if (step.runner === "centroids") return `${rows("judges").filter((r: Json) => r.centroids).length} con centroides`;
  if (step.runner === "eyes") return `${rows("eyes").length} informes`;
  if (step.runner === "reader") return `${rows("reader").length} informes`;
  if (step.id === "gate") return `${rows("judges").filter((r: Json) => r.gate?.passed).length} de ${rows("judges").length} jueces la pasan`;
  return null;
}

export default function EntrenamientoPage() {
  const { steps } = useAppData();
  const proc = useApi("/api/project/process");
  const judges = useApi("/api/reports/judges");
  const eyes = useApi("/api/reports/eyes");
  const reader = useApi("/api/reports/reader");
  if (!steps.length) return <Loading />;
  const list = ORDER.map((id) => steps.find((s) => s.id === id)).filter(Boolean) as Step[];
  const rep = { judges: judges.data, eyes: eyes.data, reader: reader.data };
  return (
    <div className="space-y-12">
      <PageHeader eyebrow="Entrenamiento" color="var(--ink)" title="Los pasos, en orden" lead={proc.data?.intro ? <Inline text={proc.data.intro} /> : null} />

      <section>
        <ol className="space-y-3">
          {list.map((s, i) => {
            const c = groupColor(s.group);
            const n = count(s, rep);
            return (
              <li key={s.id}>
                <Link href={`${s.route}/`} className="card group flex gap-4 p-4 transition-shadow hover:shadow-md sm:p-5" style={{ borderLeft: `4px solid ${c}` }}>
                  <span className="flex h-9 w-9 shrink-0 items-center justify-center rounded-full text-sm font-bold text-white" style={{ background: c }}>
                    {i + 1}
                  </span>
                  <div className="min-w-0 flex-1 space-y-2">
                    <div className="flex flex-wrap items-center gap-2">
                      <h2 className="text-lg font-bold group-hover:underline">{s.label}</h2>
                      <ControlBadge control={s.control} />
                      {n ? <span className="text-xs text-muted">{n}</span> : null}
                    </div>
                    <p className="text-sm leading-relaxed text-muted">{s.description}</p>
                    {s.command ? (
                      <p className="text-xs text-muted">
                        <code>{s.command}</code>
                      </p>
                    ) : null}
                  </div>
                </Link>
              </li>
            );
          })}
        </ol>
        <p className="mt-2 text-xs text-muted">Estado de control: pipeline.yaml · método: {proc.data?.source?.file} § {proc.data?.source?.section}</p>
      </section>

      <section>
        <SectionTitle title="Herramientas" />
        <div className="grid gap-4 md:grid-cols-2">
          <LinkCard href="/entrenamiento/corridas/" title="Corridas" color="var(--muted)">
            Cola, progreso, log y procedencia de cada tarea lanzada desde la app.
          </LinkCard>
          <LinkCard href="/resultados/modelos/" title="Informes de test" color="var(--muted)">
            Todas las corridas de los lanzadores, con sus cifras de test.
          </LinkCard>
        </div>
      </section>
      <Card dashed>
        <p className="text-sm text-muted">
          Todas las cifras de los informes son de test (voces, hablantes, fuentes o palabras nunca vistas). El checkpoint se elige en validación y el test se
          evalúa una sola vez, al final de cada corrida.
        </p>
      </Card>
    </div>
  );
}
