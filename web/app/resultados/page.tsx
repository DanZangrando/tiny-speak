"use client";
// Resultados entre idiomas: opacidad medida, cada paso por idioma y configuración
// (media y sd entre semillas, sin p-valores, cifras de test) y el efecto ortográfico con su
// IC bootstrap. Todo viene de /api/results/transparency (summary.json de analyze_transparency.py).
import { Loading, useAppData } from "@/components/AppData";
import { apiGet, type Json } from "@/components/api";
import { ControlBadge, LangPill, Notice } from "@/components/Badges";
import { DocTable, Inline, Source } from "@/components/Doc";
import { CiChart } from "@/components/Opacity";
import { Card, fmt, PageHeader, SectionTitle, StateBadge, useApi } from "@/components/ui";
import { useEffect, useState } from "react";

const METRIC_LABEL: Record<string, string> = {
  kappa: "κ de Cohen",
  accuracy: "exactitud",
  letter_accuracy: "letras bien",
  judge_acc: "el juez elige la palabra",
  nearest_acc: "centroide más cercano",
};

const pct = (v: number | null | undefined, signed = true) => (v == null ? "—" : `${signed && v > 0 ? "+" : ""}${fmt(v * 100, 1)}`);
const ci = (c: number[] | undefined) => (c ? `[${pct(c[0])}, ${pct(c[1])}]` : "—");

/** Tabla 7 del paper: exactitud de lectura − oráculo por idioma y entre idiomas (puntos, IC 95 %). */
function EffectTable({ s, langLabel }: { s: Json; langLabel: (l: string) => string }) {
  if (!s?.effect) return <Card dashed><p className="text-sm text-muted">Falta experiments/transparency/summary.json (scripts/analyze_transparency.py).</p></Card>;
  const e = s.effect;
  const acc = s.accuracy ?? {};
  const langs = ["es", "fr", "en"].filter((l) => e[l]);
  const pairs = [["fr_menos_es", "fr − es"], ["en_menos_es", "en − es"], ["en_menos_fr", "en − fr"]].filter(([k]) => e[k]);
  return (
    <Card>
      <div className="-mx-1 overflow-x-auto px-1">
        <table className="w-full min-w-[520px] text-sm tabular-nums">
          <thead>
            <tr className="text-left text-xs text-muted">
              <th className="py-2 pr-3">Idioma</th>
              <th className="py-2 pr-3">Oráculo</th>
              <th className="py-2 pr-3">Regla</th>
              <th className="py-2 pr-3">Lectura</th>
              <th className="py-2 pr-3">Lectura − oráculo (puntos)</th>
              <th className="py-2 pr-3">IC 95 %</th>
            </tr>
          </thead>
          <tbody>
            {langs.map((l) => (
              <tr key={l} className="border-t" style={{ borderColor: "var(--line)" }}>
                <td className="py-2 pr-3"><LangPill code={l} /></td>
                {["oraculo", "regla", "lectura"].map((c) => (
                  <td key={c} className="py-2 pr-3">{pct(acc[c]?.[l]?.mean, false)} %</td>
                ))}
                <td className="py-2 pr-3 font-semibold">{pct(e[l].lectura_menos_oraculo)}</td>
                <td className="py-2 pr-3 text-muted">{ci(e[l].ci95)}</td>
              </tr>
            ))}
            {pairs.map(([k, label]) => (
              <tr key={k} className="border-t" style={{ borderColor: "var(--line)" }}>
                <td className="py-2 pr-3" colSpan={4}>Diferencia entre idiomas: {label}</td>
                <td className="py-2 pr-3 font-semibold">{pct(e[k].value)}</td>
                <td className="py-2 pr-3 text-muted">{ci(e[k].ci95)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="mt-3 text-xs text-muted">
        Exactitud de test del juez de palabras sobre la salida de TinyReader, media de 5 semillas. IC 95 % por bootstrap ({s.bootstrap_B} remuestras). Fuente: <code>{s.source}</code>
        {s.experiment ? ` (corrida ${s.experiment})` : " (exploración, no citable)"}.
      </p>
    </Card>
  );
}

export default function ResultadosPage() {
  const { langLabel } = useAppData();
  const [t, setT] = useState<Json | null>(null);
  const method = useApi("/api/project/method");
  useEffect(() => {
    apiGet("/api/results/transparency").then(setT).catch(() => undefined);
  }, []);
  if (!t) return <Loading />;
  const langs = ["es", "fr", "en"];
  const op = t.opacity.values;
  const groups = [
    { step: "judges", title: "Paso 1 · Jueces" },
    { step: "eyes", title: "Paso 2 · TinyEyes" },
    { step: "reader", title: "Paso 3 · TinyReader (medida central)" },
  ];
  const value = (c: Json, metric: string) => (c?.mean == null ? null : metric === "kappa" ? fmt(c.mean, 3) : `${fmt(c.mean * 100, 1)} %`);
  const sd = (c: Json, metric: string) => (c?.sd == null ? "" : metric === "kappa" ? ` ± ${fmt(c.sd, 3)}` : ` ± ${fmt(c.sd * 100, 1)}`);
  return (
    <div className="space-y-12">
      <PageHeader eyebrow="Resultados" title="Comparación entre idiomas" lead={<><Inline text={t.effect} /> <Source src={t.effect_source} /></>}>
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

      {method.data?.conditions ? (
        <section>
          <SectionTitle n={2} title="Condiciones de TinyReader" />
          <Card>
            <DocTable table={method.data.conditions} />
          </Card>
          <Source src={method.data.sources?.[1]} />
        </section>
      ) : null}

      <section>
        <SectionTitle n={3} title="Cada paso por idioma" />
        <Notice>{t.split_note}</Notice>
        <Card className="mt-3">
          {!t.rows.length ? (
            <p className="text-sm text-muted">Todavía no hay informes de los lanzadores (runs/ o experiments/). Los jueces piloto se ven en Informes de test.</p>
          ) : (
            <div className="overflow-x-auto">
              <table className="w-full min-w-[600px] text-sm">
                <thead className="text-left text-xs text-muted">
                  <tr>
                    <th className="pr-3 pb-2">Paso y configuración</th>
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
                  {groups.flatMap((g) =>
                    t.rows
                      .filter((r: Json) => r.step === g.step)
                      .map((r: Json) => (
                        <tr key={`${r.step}-${r.cfg}`} className="border-t" style={{ borderColor: "var(--line)" }}>
                          <td className="py-2 pr-3">
                            <span className="font-medium">{g.title}</span>
                            <p className="text-xs text-muted">
                              <code>{r.cfg}</code> · {METRIC_LABEL[r.metric] ?? r.metric}
                              {r.input ? ` · input ${r.input}, blanco ${r.target}` : ""}
                            </p>
                          </td>
                          {langs.map((l) => {
                            const c = r.langs[l];
                            return (
                              <td key={l} className="pr-3 tabular-nums">
                                {c?.mean != null ? (
                                  <>
                                    {value(c, r.metric)}
                                    {sd(c, r.metric)} <span className="text-xs text-muted">n={c.n_seeds}</span>
                                    {c.chance != null ? <span className="block text-xs text-muted">azar {fmt(c.chance * 100, 2)} %</span> : null}
                                  </>
                                ) : (
                                  <span className="text-xs text-muted">sin corridas</span>
                                )}
                              </td>
                            );
                          })}
                        </tr>
                      )),
                  )}
                </tbody>
              </table>
            </div>
          )}
          <p className="mt-2 text-xs text-muted">
            {t.replicate} {t.chance_note} Idiomas: {langs.map(langLabel).join(", ")}.
          </p>
        </Card>
      </section>

      <section>
        <SectionTitle n={4} title="Efecto ortográfico: lectura − oráculo" />
        <EffectTable s={t.effect_summary} langLabel={langLabel} />
      </section>
    </div>
  );
}
