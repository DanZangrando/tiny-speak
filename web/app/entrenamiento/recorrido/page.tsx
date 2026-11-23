"use client";
import { useState } from "react";
import { Loading, useAppData } from "@/components/AppData";
import { ApiError, apiSend, qs, type Json } from "@/components/api";
import { Notice } from "@/components/Badges";
import { StepHeader } from "@/components/StepPage";

const STAGES = [
  { key: "seg", label: "Segmentación en grafemas", color: "var(--muted)" },
  { key: "img", label: "Imagen de cada grafema", color: "var(--ink)" },
  { key: "eyes", label: "TinyEyes: identidad visual", color: "var(--ink)" },
  { key: "speller", label: "TinySpeller: un fonema imaginado por grafema", color: "var(--lexicon)" },
  { key: "reader", label: "TinyReader: de la serie de fonemas, la imagen auditiva de la palabra", color: "var(--lexicon)" },
  { key: "lex", label: "Juez 2 (TinyEars-palabras): ¿reconoce la palabra?", color: "var(--sound)" },
];

export default function RecorridoPage() {
  const { stepById, meta } = useAppData();
  const step = stepById("read");
  const [word, setWord] = useState("chancho");
  const [lang, setLang] = useState("es");
  const [out, setOut] = useState<Json | null>(null);
  const [err, setErr] = useState<string | null>(null);
  if (!step) return <Loading />;
  async function go(e: React.FormEvent) {
    e.preventDefault();
    setErr(null);
    try {
      setOut(await apiSend("POST", "/api/infer/read", { word, language: lang }));
    } catch (x) {
      setErr(x instanceof ApiError ? x.message : String(x));
    }
  }
  return (
    <div className="space-y-5">
      <StepHeader step={step} accent="var(--lexicon)" />
      <form onSubmit={go} className="card flex flex-wrap items-end gap-3 p-4 text-sm sm:p-5">
        <label className="flex flex-col gap-1">
          Palabra escrita
          <input value={word} onChange={(e) => setWord(e.target.value)} className="ipa w-48" maxLength={40} />
        </label>
        <label className="flex flex-col gap-1">
          Idioma
          <select value={lang} onChange={(e) => setLang(e.target.value)}>
            {(meta?.languages ?? []).map((l: Json) => (
              <option key={l.code} value={l.code}>
                {l.label}
              </option>
            ))}
          </select>
        </label>
        <button type="submit" className="rounded-md px-4 py-2 font-semibold text-white" style={{ background: "var(--lexicon)" }}>
          Leer
        </button>
      </form>
      {err ? <Notice tone="error">{err}</Notice> : null}
      {out ? (
        <ol className="space-y-3">
          {STAGES.map((s, i) => (
            <li key={s.key} className="card border-l-4 p-3" style={{ borderLeftColor: s.color }}>
              <p className="text-sm font-semibold">
                {i + 1}. {s.label}
              </p>
              {s.key === "seg" ? (
                <>
                  <div className="ipa mt-2 flex flex-wrap gap-1">
                    {out.graphemes.map((g: Json, j: number) => (
                      <span key={j} className="rounded border px-2 py-1 text-lg" style={{ borderColor: g.in_inventory ? "var(--line)" : "#c0392b" }}>
                        {g.grapheme}
                      </span>
                    ))}
                  </div>
                  <p className="mt-1 text-xs text-muted">{out.segmentation_source}. Falta comprobar que coincida con la segmentación fonológica de cada idioma.</p>
                </>
              ) : s.key === "img" ? (
                <div className="mt-2 flex flex-wrap gap-2">
                  {out.graphemes.map((g: Json, j: number) =>
                    g.sample_id ? (
                      // eslint-disable-next-line @next/next/no-img-element
                      <img key={j} alt={g.grapheme} src={`/api/media/image${qs({ sample_id: g.sample_id })}`} className="h-14 w-14 rounded border" style={{ borderColor: "var(--line)" }} />
                    ) : (
                      <span key={j} className="flex h-14 w-14 items-center justify-center rounded border text-xs" style={{ borderColor: "#c0392b", color: "#c0392b" }} title={`${g.images_listed} listadas, 0 en disco`}>
                        falta
                      </span>
                    ),
                  )}
                </div>
              ) : (
                <p className="mt-1 text-sm text-muted">{out.model_stage}</p>
              )}
            </li>
          ))}
        </ol>
      ) : null}
    </div>
  );
}
