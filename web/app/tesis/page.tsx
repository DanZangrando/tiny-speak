"use client";
// La tesis: el paper vigente (paper/paper.html, cifras de la corrida citable) entero, y debajo el
// planteo original de TESIS.md como registro histórico. La app no escribe contenido.
import Link from "next/link";
import { useAppData } from "@/components/AppData";
import { FullDoc } from "@/components/FullDoc";
import { paperHtmlUrl, RESULTS_MODE } from "@/components/mode";
import { Card, PageHeader } from "@/components/ui";

export default function TesisPage() {
  const { pkg } = useAppData();
  const run = RESULTS_MODE ? pkg?.current?.id : null;
  return (
    <div className="space-y-8">
      <PageHeader
        eyebrow="Tesis"
        color="var(--ink)"
        title="El paper"
        lead={
          <p>
            El planteo, el método, los resultados y lo que falta verificar, con las cifras de la corrida citable
            {run ? ` (${run})` : ""}. Para escuchar lo que el modelo recibe: el{" "}
            <Link className="underline" href="/datos/diccionario/">diccionario con sus voces</Link> y los{" "}
            <Link className="underline" href="/datos/fonemas/">fonemas de cada idioma</Link>.
          </p>
        }
      >
        <a href={paperHtmlUrl()} target="_blank" rel="noreferrer" className="text-sm font-semibold underline">
          Abrir el paper en otra pestaña ↗
        </a>
      </PageHeader>
      <Card className="p-0">
        <iframe src={paperHtmlUrl()} title="Paper de TinySpeak" className="h-[85vh] w-full rounded-lg bg-white" />
      </Card>
      <details className="card p-4">
        <summary className="cursor-pointer font-semibold">Marco original de la tesis (TESIS.md, registro histórico del 2026-11-26)</summary>
        <p className="mt-2 text-sm text-muted">
          El primer planteo, antes de entrenar los modelos: habla de TinySpeller (S0, S1) y de hipótesis H1/H2 que el diseño final reemplazó. Se conserva por las decisiones fechadas.
        </p>
        <div className="mt-4">
          <FullDoc doc="tesis" />
        </div>
      </details>
    </div>
  );
}
