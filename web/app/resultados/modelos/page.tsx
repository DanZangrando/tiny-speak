"use client";
// Informes de test de todos los pasos: lo que dejaron los lanzadores en runs/ y
// experiments/, más los jueces piloto (sólo lectura). Cada fila lleva a su informe.
import { useState } from "react";
import { ReportsBrowser } from "@/components/Reports";
import { Card, PageHeader } from "@/components/ui";

const STEPS = [
  { key: "judges", label: "Paso 1 · Jueces" },
  { key: "eyes", label: "Paso 2 · TinyEyes" },
  { key: "reader", label: "Paso 3 · TinyReader" },
] as const;

export default function InformesPage() {
  const [step, setStep] = useState<(typeof STEPS)[number]["key"]>("judges");
  return (
    <div className="space-y-6">
      <PageHeader
        eyebrow="Resultados"
        title="Informes de test"
        lead="Cada corrida de los lanzadores deja un test_report.json evaluado en test (voces, hablantes, fuentes o palabras nunca vistas). Acá se listan todas, con su procedencia."
      />
      <div role="tablist" className="flex gap-1 overflow-x-auto border-b" style={{ borderColor: "var(--line)" }}>
        {STEPS.map((s) => (
          <button
            key={s.key}
            role="tab"
            aria-selected={step === s.key}
            onClick={() => setStep(s.key)}
            className={`-mb-px border-b-2 px-3 py-2 text-sm whitespace-nowrap ${step === s.key ? "font-semibold" : "text-muted"}`}
            style={{ borderColor: step === s.key ? "var(--fg)" : "transparent" }}
          >
            {s.label}
          </button>
        ))}
      </div>
      <Card>
        <ReportsBrowser key={step} step={step} centroids={step === "judges"} />
      </Card>
    </div>
  );
}
