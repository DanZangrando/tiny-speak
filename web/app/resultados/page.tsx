"use client";
// Resultados entre idiomas: opacidad medida, cada etapa por idioma (media y sd
// entre semillas, sin p-valores) y el efecto ortográfico tal como lo define
// PLAN_IPA.md. Todo viene de /api/results/transparency.
import { Loading, useAppData } from "@/components/AppData";
import { apiGet, type Json } from "@/components/api";
import { ControlBadge, LangPill, Notice } from "@/components/Badges";
import { DocTable, Inline } from "@/components/Doc";
import { CiChart } from "@/components/Opacity";
import { Card, fmt, PageHeader, SectionTitle, StateBadge } from "@/components/ui";
import { useEffect, useState } from "react";

export default function ResultadosPage() {
  const { steps, langLabel } = useAppData();
  const [t, setT] = useState<Json | null>(null);
  useEffect(() => {
    apiGet("/api/results/transparency").then(setT).catch(() => undefined);
  }, []);
  if (!t) return <Loading />;
  const trainSteps = steps.filter((s) => s.kind === "train");
  const langs = ["es", "fr", "en"];
  const cell = (step: string, lang: string) => t.rows.find((r: Json) => r.step === step && r.language === lang);
  const op = t.opacity.values;
  return (
    <div className="space-y-12">
      <PageHeader eyebrow="Resultados" title="Comparación entre idiomas" lead={<Inline text={t.effect} />}>
        <div className="flex flex-wrap items-center gap-2 text-sm">
          <span className="text-muted">Comparación (t_transp):</span>
          <ControlBadge control={t.comparison.control} />
          <span className="text-muted">Opacidad (t_opacity):</span>
          {op ? <ControlBadge control={t.opacity.control} /> : <StateBadge keyName="planificado" />}
        </div>
      </PageHeader>

      <section>
        <SectionTitle n={1} title="Opacidad medida, H(fonema | letra)" />
        <Card>
          {op ? (
            <CiChart rows={langs.filter((l) => op[l]).map((l) => ({ lang: l, v: op[l] }))} />
          ) : (
            <p className="text-sm text-muted">
              Pendiente: <code>{t.opacity.path}</code>. La opacidad se mide antes de entrenar, no se escribe a mano.
            </p>
          )}
        </Card>
      </section>

      {t.variants ? (
        <section>
          <SectionTitle n={2} title="Variantes que se comparan">
            <StateBadge keyName="planificado" />
          </SectionTitle>
          <Card>
            <DocTable table={t.variants} />
          </Card>
          <p className="mt-1 text-xs text-muted">Fuente: PLAN_IPA.md. Ninguna variante está implementada todavía: la tabla de abajo es del código actual.</p>
        </section>
      ) : null}

      <section>
        <SectionTitle n={3} title="Cada etapa por idioma (código actual)" />
        <Notice tone="warn">{t.split_note}</Notice>
        <Card className="mt-3">
          <div className="overflow-x-auto">
            <table className="w-full min-w-[560px] text-sm">
              <thead className="text-left text-xs text-muted">
                <tr>
                  <th className="pr-3 pb-2">Etapa</th>
                  {langs.map((l) => (
                    <th key={l} className="pr-3 pb-2">
                      <LangPill code={l} />
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                <tr className="border-t" style={{ borderColor: "var(--line)" }}>
                  <td className="py-2 pr-3">
                    <span className="font-medium">Opacidad H(P|G)</span>
                    <p className="text-xs text-muted">bits, por tipo</p>
                  </td>
                  {langs.map((l) => (
                    <td key={l} className="pr-3 tabular-nums">
                      {op?.[l]?.value != null ? fmt(op[l].value, 3) : <span className="text-xs text-muted">pendiente</span>}
                    </td>
                  ))}
                </tr>
                {trainSteps.map((s) => (
                  <tr key={s.id} className="border-t" style={{ borderColor: "var(--line)" }}>
                    <td className="py-2 pr-3">
                      <span className="font-medium">{s.label}</span>
                      <p className="text-xs text-muted">{s.primary_metric} (fracción)</p>
                    </td>
                    {langs.map((l) => {
                      const c = cell(s.id, l);
                      return (
                        <td key={l} className="pr-3 tabular-nums">
                          {c?.mean != null ? (
                            <>
                              {fmt(c.mean, 3)}
                              {c.sd != null ? ` ± ${fmt(c.sd, 3)}` : ""} <span className="text-xs text-muted">n={c.n_seeds}</span>
                              <span className="block text-xs text-muted">
                                azar{" "}
                                {c.chance != null
                                  ? fmt(c.chance, 3)
                                  : c.chance_range
                                    ? `${fmt(c.chance_range[0], 3)}–${fmt(c.chance_range[1], 3)}`
                                    : "s/d"}
                              </span>
                            </>
                          ) : (
                            <span className="text-xs text-muted">sin corridas</span>
                          )}
                        </td>
                      );
                    })}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="mt-2 text-xs text-muted">
            Media ± desvío entre semillas de entrenamiento (la unidad de réplica). Sin p-valores. {t.chance_note} Idiomas: {langs.map(langLabel).join(", ")}.
          </p>
        </Card>
      </section>
    </div>
  );
}
