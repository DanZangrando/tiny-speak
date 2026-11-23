"use client";
// Entrenamiento: las etapas en el orden en que se entrenan (ojo, juez 1,
// juez 2, speller, lector), con su estado de control (pipeline.yaml) y el
// modelo oficial por idioma. Las descripciones salen de api/schema.py.
import Link from "next/link";
import { Loading, useAppData } from "@/components/AppData";
import type { Json, Step } from "@/components/api";
import { ControlBadge, LangPill } from "@/components/Badges";
import { groupColor } from "@/components/routes";
import { Card, LinkCard, PageHeader, SectionTitle, useApi } from "@/components/ui";

export default function EntrenamientoPage() {
  const { steps, status, meta } = useAppData();
  const proc = useApi("/api/project/process");
  if (!steps.length) return <Loading />;
  const train = steps.filter((s) => s.kind === "train");
  const nodeFor = (s: Step): Json | undefined => proc.data?.nodes?.find((n: Json) => n.step === s.id);
  const langs: Json[] = meta?.languages ?? [];
  return (
    <div className="space-y-12">
      <PageHeader eyebrow="Entrenamiento" color="var(--ink)" title="Las etapas, en orden">
        {proc.data?.steps?.[0] ? (
          <p className="max-w-3xl leading-relaxed text-muted">
            {proc.data.steps[0].label}. {proc.data.steps.slice(2, 4).map((s: Json) => s.label).join(" y ")} se entrenan después, sobre los expertos congelados.
          </p>
        ) : null}
      </PageHeader>

      <section>
        <ol className="space-y-3">
          {train.map((s, i) => {
            const n = nodeFor(s);
            const c = groupColor(s.group);
            return (
              <li key={s.id}>
                <Link href={`${s.route}/`} className="card group flex gap-4 p-4 transition-shadow hover:shadow-md sm:p-5" style={{ borderLeft: `4px solid ${c}` }}>
                  <span className="flex h-9 w-9 shrink-0 items-center justify-center rounded-full text-sm font-bold text-white" style={{ background: c }}>
                    {i + 1}
                  </span>
                  <div className="min-w-0 flex-1 space-y-2">
                    <div className="flex flex-wrap items-center gap-2">
                      <h2 className="text-lg font-bold group-hover:underline">{s.label}</h2>
                      {n?.frozen ? (
                        <span className="rounded-full border px-2 py-0.5 text-xs" style={{ borderColor: c, color: c }}>
                          {n.role === "juez" ? "juez · se congela" : "se congela"}
                        </span>
                      ) : (
                        <span className="rounded-full border px-2 py-0.5 text-xs" style={{ borderColor: c, color: c }}>
                          se entrena contra los jueces
                        </span>
                      )}
                      <ControlBadge control={s.control} />
                    </div>
                    <p className="text-sm leading-relaxed text-muted">{s.description}</p>
                    <div className="flex flex-wrap items-center gap-2 text-xs">
                      <span className="text-muted">Modelo oficial:</span>
                      {langs.map((l) => {
                        const off = s.model_type ? status?.official?.[s.model_type]?.[l.code] : null;
                        return (
                          <span key={l.code} className="flex items-center gap-1">
                            <LangPill code={l.code} />
                            <span className={off ? "font-mono" : "text-muted"}>{off ? off.slice(0, 10) : "—"}</span>
                          </span>
                        );
                      })}
                    </div>
                  </div>
                </Link>
              </li>
            );
          })}
        </ol>
        <p className="mt-2 text-xs text-muted">Estado de control: pipeline.yaml · roles: PLAN_IPA.md § {proc.data?.source?.section}</p>
      </section>

      <section>
        <SectionTitle title="Herramientas" />
        <div className="grid gap-4 md:grid-cols-3">
          <LinkCard href="/entrenamiento/recorrido/" title="Recorrido de una palabra" color="var(--lexicon)">
            Una palabra escrita, paso a paso por el modelo.
          </LinkCard>
          <LinkCard href="/entrenamiento/corridas/" title="Corridas" color="var(--muted)">
            Cola, progreso y procedencia de cada entrenamiento.
          </LinkCard>
          <LinkCard href="/entrenamiento/particion/" title="Diccionario y partición" color="var(--muted)">
            Configuración del código actual.
          </LinkCard>
        </div>
      </section>
      <Card dashed>
        <p className="text-sm text-muted">
          Las métricas de cada etapa son de validación, el conjunto que elige el checkpoint: el test todavía no se usa (MIGRACION.md, problema 3).
        </p>
      </Card>
    </div>
  );
}
