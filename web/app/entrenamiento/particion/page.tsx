"use client";
import { useEffect, useState } from "react";
import { Loading, useAppData } from "@/components/AppData";
import { ApiError, apiGet, apiSend, type Json } from "@/components/api";
import { LangPill, Notice, Pill } from "@/components/Badges";
import { ParamForm } from "@/components/ParamForm";
import { StepHeader } from "@/components/StepPage";
import { useParams } from "@/components/StepRunner";

export default function ExperimentoPage() {
  const { stepById, refreshStatus } = useAppData();
  const step = stepById("experiment");
  const { data, values, setValues, reload } = useParams("experiment");
  const [dicts, setDicts] = useState<Json[] | null>(null);
  const [words, setWords] = useState<Record<string, string[]>>({});
  const [msg, setMsg] = useState<{ tone: "info" | "error"; text: string } | null>(null);

  useEffect(() => {
    apiGet("/api/dictionaries").then((d) => setDicts(d.dictionaries)).catch(() => undefined);
  }, []);
  const current = values.base_dictionary as string | undefined;
  useEffect(() => {
    if (!current) return;
    Promise.all(["es", "fr", "en"].map((l) => apiGet(`/api/dictionaries?key=${encodeURIComponent(current)}&lang=${l}`).then((d) => [l, d.words ?? []] as const)))
      .then((pairs) => setWords(Object.fromEntries(pairs)))
      .catch(() => undefined);
  }, [current]);

  if (!step || !data) return <Loading />;
  const sum = ["split_train", "split_val", "split_test"].reduce((a, k) => a + (Number(values[k]) || 0), 0);

  async function save() {
    try {
      await apiSend("PUT", "/api/params/experiment", values);
      setMsg({ tone: "info", text: "Guardado en data/master_dataset_config.json. Rige para las próximas generaciones y entrenamientos." });
      reload();
      refreshStatus();
    } catch (e) {
      setMsg({ tone: "error", text: e instanceof ApiError ? e.message : String(e) });
    }
  }

  return (
    <div className="space-y-5">
      <StepHeader step={step} accent="var(--muted)" />
      <section className="card space-y-4 p-4">
        <h2 className="text-lg font-semibold">Parámetros del experimento</h2>
        <ParamForm params={step.params} values={values} onChange={setValues} warnings={data.warnings} origin={data.origin} />
        <p className="text-sm">
          La partición suma <strong style={{ color: Math.abs(sum - 1) > 1e-6 ? "#c0392b" : "var(--lexicon)" }}>{sum.toFixed(2)}</strong> (tiene que sumar 1). La
          semilla de la partición está fija en 42 en el código.
        </p>
        <button type="button" onClick={save} className="rounded-md px-4 py-2 text-sm font-semibold text-white" style={{ background: "var(--ink)" }}>
          Guardar
        </button>
        {msg ? <Notice tone={msg.tone === "error" ? "error" : "info"}>{msg.text}</Notice> : null}
      </section>

      <section className="card space-y-3 p-4">
        <h2 className="text-lg font-semibold">Diccionarios</h2>
        <p className="text-sm text-muted">Cantidad de palabras por idioma (data/diccionarios). Son traducciones: el plan las reemplaza por un vocabulario equiparado por idioma (Datos → Vocabulario y opacidad).</p>
        {!dicts ? (
          <Loading />
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full min-w-[480px] text-sm">
              <thead className="text-left text-xs text-muted">
                <tr>
                  <th className="pr-3">Diccionario</th>
                  <th className="pr-3">es</th>
                  <th className="pr-3">fr</th>
                  <th className="pr-3">en</th>
                  <th>Balance</th>
                </tr>
              </thead>
              <tbody>
                {dicts.map((d) => (
                  <tr key={d.key} className="border-t" style={{ borderColor: "var(--line)", fontWeight: d.key === current ? 600 : undefined }}>
                    <td className="py-1 pr-3">
                      {d.name} <code className="text-xs text-muted">{d.key}</code>
                      {d.key === current ? <span className="ml-1 text-xs text-muted">(elegido)</span> : null}
                    </td>
                    <td className="pr-3">{d.counts.es}</td>
                    <td className="pr-3">{d.counts.fr}</td>
                    <td className="pr-3">{d.counts.en}</td>
                    <td>{d.balanced ? <Pill color="var(--lexicon)">igual cantidad</Pill> : <Pill color="#c98a12">desparejo</Pill>}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
        <p className="text-xs text-muted">Igual cantidad no es vocabulario equiparado (largo, frecuencia, letras): ver controles que faltan en Plan.</p>
        {current ? (
          <details>
            <summary className="cursor-pointer text-sm font-semibold">Palabras de {current}</summary>
            <div className="mt-2 grid gap-3 sm:grid-cols-3">
              {["es", "fr", "en"].map((l) => (
                <div key={l}>
                  <LangPill code={l} />
                  <p className="ipa mt-1 text-sm leading-relaxed">{(words[l] ?? []).join(", ") || "—"}</p>
                </div>
              ))}
            </div>
          </details>
        ) : null}
      </section>
    </div>
  );
}
