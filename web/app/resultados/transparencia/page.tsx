"use client";
import { useEffect, useState } from "react";
import { Loading, useAppData } from "@/components/AppData";
import { apiGet, type Json } from "@/components/api";
import { ControlBox, LangPill, Notice, Pill } from "@/components/Badges";

export default function TransparenciaPage() {
  const { steps } = useAppData();
  const [t, setT] = useState<Json | null>(null);
  useEffect(() => {
    apiGet("/api/results/transparency").then(setT).catch(() => undefined);
  }, []);
  if (!t) return <Loading />;
  const trainSteps = steps.filter((s) => s.kind === "train");
  const langs = ["es", "fr", "en"];
  const cell = (step: string, lang: string) => t.rows.find((r: Json) => r.step === step && r.language === lang);
  return (
    <div className="space-y-5">
      <header>
        <p className="text-xs font-semibold tracking-wide text-muted uppercase">nodo t_transp</p>
        <h1 className="text-2xl font-bold">Comparación entre idiomas</h1>
        <p className="mt-1 max-w-3xl text-muted">
          Media y desvío estándar entre semillas de entrenamiento (la unidad de réplica), por idioma y etapa. Sin p-valores. La predicción es que la dificultad
          del paso secuencia fonémica → imagen auditiva de la palabra crezca con la opacidad medida, y que el orden no aparezca ya en las vías aisladas.
        </p>
      </header>
      <ControlBox control={t.comparison.control} title="Comparación (t_transp)" />
      <ControlBox control={t.opacity.control} title="Opacidad medida (t_opacity)" />
      <Notice tone="warn">{t.split_note}</Notice>

      <section className="card overflow-x-auto p-4">
        <table className="w-full min-w-[620px] text-sm">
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
                <span className="font-medium">Opacidad H(fonema | grafema)</span>
                <p className="text-xs text-muted">bits; desde el vocabulario en IPA</p>
              </td>
              {langs.map((l) => (
                <td key={l} className="pr-3">
                  {t.opacity.values?.[l] != null ? Number(t.opacity.values[l]).toFixed(2) : <Pill color="#7b8090">planificado</Pill>}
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
                    <td key={l} className="pr-3">
                      {c?.mean != null ? (
                        <>
                          {c.mean.toFixed(3)}
                          {c.sd != null ? ` ± ${c.sd.toFixed(3)}` : ""} <span className="text-xs text-muted">n={c.n_seeds}</span>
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
        <p className="mt-2 text-xs text-muted">
          Con una sola semilla no hay desvío. Los índices de opacidad escritos a mano del código viejo (sin fuente) no se muestran: la opacidad se va a medir
          (nodo t_opacity, planificado).
        </p>
      </section>
    </div>
  );
}
