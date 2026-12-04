"use client";
// Compuerta de los jueces (t_gate): el veredicto de judge_gate.json de cada juez, leído
// tal cual. La app no decide umbrales; sólo exige permiso explícito para usar un juez que
// no la pasó, y lo deja en la procedencia.
import { Loading, useAppData } from "@/components/AppData";
import type { Json } from "@/components/api";
import { JudgeBadge, LangPill, Notice } from "@/components/Badges";
import { num, OriginPill, pct } from "@/components/Reports";
import { StepHeader } from "@/components/StepPage";
import { Card, SectionTitle, useApi } from "@/components/ui";

function GateTable({ rows }: { rows: Json[] }) {
  if (!rows.length) return <p className="text-sm text-muted">Sin jueces.</p>;
  return (
    <div className="overflow-x-auto">
      <table className="w-full min-w-[720px] text-sm">
        <thead className="text-left text-xs text-muted">
          <tr>
            <th className="py-1 pr-3 font-medium">Juez</th>
            <th className="py-1 pr-3 font-medium">Idioma</th>
            <th className="py-1 pr-3 font-medium">Origen</th>
            <th className="py-1 pr-3 font-medium">Métrica (test)</th>
            <th className="py-1 pr-3 font-medium">Umbral</th>
            <th className="py-1 pr-3 font-medium">Veredicto</th>
            <th className="py-1 pr-3 font-medium">Archivo</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((r) => (
            <tr key={r.id} className="border-t align-top" style={{ borderColor: "var(--line)" }}>
              <td className="py-1.5 pr-3">
                <code className="text-xs">{r.cfg}</code>
                <span className="block text-xs text-muted">
                  {r.judge === "phonemes" ? "fonemas" : "palabras"} · s{r.seed ?? "—"}
                </span>
              </td>
              <td className="pr-3">
                <LangPill code={r.language} />
              </td>
              <td className="pr-3">
                <OriginPill origin={r.origin} />
              </td>
              <td className="pr-3 tabular-nums">
                {r.gate.metric ?? "—"} = {r.gate.metric === "kappa" ? num(r.gate.value) : pct(r.gate.value)}
              </td>
              <td className="pr-3 tabular-nums">{r.gate.metric === "kappa" ? num(r.gate.threshold, 2) : pct(r.gate.threshold, 0)}</td>
              <td className="pr-3">
                <JudgeBadge gate={r.gate} />
                {r.gate.reasons?.length ? <p className="mt-1 max-w-xs text-xs text-muted">{r.gate.reasons.join("; ")}</p> : null}
              </td>
              <td className="pr-3 text-xs break-all">
                <code>{r.gate.path ?? "—"}</code>
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export default function CompuertaPage() {
  const { stepById } = useAppData();
  const step = stepById("gate");
  const { data } = useApi("/api/reports/judges");
  if (!step) return <Loading />;
  const rows: Json[] = data?.rows ?? [];
  const current = rows.filter((r) => r.origin !== "piloto");
  const pilot = rows.filter((r) => r.origin === "piloto");
  return (
    <div className="space-y-10">
      <StepHeader step={step} accent="var(--sound)" />
      <section>
        <SectionTitle n={1} title="Jueces de los lanzadores (runs/ y experiments/judges)" />
        <Card>{data ? <GateTable rows={current} /> : <Loading />}</Card>
        {data && !current.length ? (
          <Notice tone="warn">
            Todavía no hay jueces entrenados con <code>scripts/run_judge.py</code>. Entrenalos en <a className="underline" href="/entrenamiento/juez-fonemas/">Juez de fonemas</a> y{" "}
            <a className="underline" href="/entrenamiento/juez-palabras/">Juez de palabras</a>.
          </Notice>
        ) : null}
      </section>
      <section>
        <SectionTitle n={2} title="Jueces piloto (experiments/judges_pilot, sólo lectura)" />
        <Card>{data ? <GateTable rows={pilot} /> : <Loading />}</Card>
        <p className="mt-1 text-xs text-muted">Rondas anteriores a los lanzadores versionados: se muestran como historia, no se usan como entrada.</p>
      </section>
    </div>
  );
}
