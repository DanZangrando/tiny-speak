"use client";
// Letras sueltas (p_render): las imágenes que recibe TinyEyes, por idioma, letra y
// partición de fuentes, con el sonido que cada letra tiene por regla al lado. Todo sale
// de data/visual/letters (index.tsv, manifest.json) y de letter_rules.json.
import { useEffect, useRef, useState } from "react";
import { Loading, useAppData } from "@/components/AppData";
import { apiGet, qs, type Json } from "@/components/api";
import { Notice } from "@/components/Badges";
import { StepHeader } from "@/components/StepPage";
import { Card, Pending, SectionTitle, useApi } from "@/components/ui";
import { LIMITS, mediaUrl } from "@/components/samples";

const SPLITS = ["train", "val", "test"] as const;

function LangPicker({ lang, setLang }: { lang: string; setLang: (l: string) => void }) {
  const { meta } = useAppData();
  return (
    <div role="radiogroup" aria-label="Idioma" className="flex flex-wrap gap-1 text-sm">
      {(meta?.languages ?? []).map((l: Json) => (
        <button
          key={l.code}
          role="radio"
          aria-checked={lang === l.code}
          onClick={() => setLang(l.code)}
          className="rounded-full border px-3 py-1"
          style={{ borderColor: l.color, background: lang === l.code ? l.color : "transparent", color: lang === l.code ? "white" : l.color }}
        >
          {l.label}
        </button>
      ))}
    </div>
  );
}

function ruleText(r: Json | undefined): string {
  if (!r) return "sin regla";
  return r.phonemes?.length ? `/${r.phonemes.join(" ")}/` : "silencio";
}

export default function LetrasPage() {
  const { stepById } = useAppData();
  const step = stepById("letters");
  const [lang, setLang] = useState("es");
  const [letter, setLetter] = useState("");
  const [split, setSplit] = useState<(typeof SPLITS)[number]>("test");
  const [samples, setSamples] = useState<Json | null>(null);
  const info = useApi(`/api/letters${qs({ lang })}`);
  const rules = useApi(`/api/rules/${lang}${qs({ limit: 1 })}`);
  const ctl = useRef<AbortController | null>(null);

  useEffect(() => {
    setLetter("");
  }, [lang]);
  const current = letter || info.data?.letters?.[0]?.letter || "";

  useEffect(() => {
    if (!current) return;
    ctl.current?.abort(); // una petición vieja no pisa el panel
    const ac = new AbortController();
    ctl.current = ac;
    setSamples(null);
    apiGet(`/api/letters/samples${qs({ lang, letter: current, split, limit: LIMITS.lettersPerSplit })}`, ac.signal)
      .then(setSamples)
      .catch(() => undefined);
  }, [lang, current, split]);

  if (!step) return <Loading />;
  const ruleOf = (l: string) => rules.data?.letters?.find((r: Json) => r.letter === l);
  const man = info.data?.manifest;
  return (
    <div className="space-y-10">
      <StepHeader step={step} accent="var(--ink)" />
      <LangPicker lang={lang} setLang={setLang} />
      {!info.data ? (
        <Loading />
      ) : !info.data.exists ? (
        <Pending what="Las imágenes de letras" path={info.data.index_path} />
      ) : (
        <>
          <section>
            <SectionTitle n={1} title="Fuentes por partición" />
            <Card>
              <dl className="grid gap-3 text-sm sm:grid-cols-3">
                {SPLITS.map((s) => (
                  <div key={s}>
                    <dt className="font-semibold">{s}</dt>
                    <dd className="text-muted">
                      {(man?.split?.[s] ?? []).map((g: string) => (
                        <span key={g} className="mr-2 inline-block">
                          {g} <span className="text-xs">({info.data.groups?.[g] ?? "—"})</span>
                        </span>
                      ))}
                    </dd>
                  </div>
                ))}
              </dl>
              <p className="mt-3 text-xs text-muted">
                {info.data.n_images.toLocaleString("es-AR")} imágenes de las {info.data.letters.length} letras del idioma · {man?.script}, commit{" "}
                <code>{man?.commit ? String(man.commit).slice(0, 10) : "—"}</code>
                {man?.dirty ? " (con cambios)" : ""}, {man?.created} · Fuente: {info.data.manifest_path}
              </p>
            </Card>
          </section>

          <section>
            <SectionTitle n={2} title="Letras y su sonido por regla" />
            <ul className="grid grid-cols-4 gap-2 sm:grid-cols-8 lg:grid-cols-11">
              {info.data.letters.map((l: Json) => {
                const r = ruleOf(l.letter);
                return (
                  <li key={l.letter}>
                    <button
                      type="button"
                      onClick={() => setLetter(l.letter)}
                      className="card w-full p-2 text-center"
                      style={current === l.letter ? { borderColor: "var(--ink)", boxShadow: "0 0 0 1px var(--ink)" } : undefined}
                    >
                      <span className="block text-2xl font-semibold">{l.letter}</span>
                      <span className="ipa block text-xs text-muted">{ruleText(r)}</span>
                    </button>
                  </li>
                );
              })}
            </ul>
            <p className="mt-2 text-xs text-muted">Regla: data/lexicon/{lang}/letter_rules.json (el trozo más frecuente en las 800 palabras de train). Detalle en Reglas por letra.</p>
          </section>

          <section>
            <SectionTitle n={3} title={`«${current}» en ${split}`}>
              <div role="radiogroup" aria-label="Partición" className="flex gap-1 text-sm">
                {SPLITS.map((s) => (
                  <button
                    key={s}
                    role="radio"
                    aria-checked={split === s}
                    onClick={() => setSplit(s)}
                    className="rounded border px-2.5 py-0.5"
                    style={{ borderColor: "var(--line)", background: split === s ? "color-mix(in srgb, var(--ink) 14%, transparent)" : undefined, fontWeight: split === s ? 700 : undefined }}
                  >
                    {s}
                  </button>
                ))}
              </div>
            </SectionTitle>
            {split === "test" ? <Notice>Fuentes de test: TinyEyes nunca las vio. Sus cifras de test se miden sobre estas imágenes.</Notice> : null}
            <Card className="mt-3">
              {!samples ? (
                <Loading />
              ) : !samples.samples.length ? (
                <p className="text-sm text-muted">Sin imágenes para esta letra en {split}.</p>
              ) : (
                <ul className="grid grid-cols-3 gap-3 sm:grid-cols-6 lg:grid-cols-8">
                  {samples.samples.map((x: Json) => (
                    <li key={x.file} className="text-center">
                      {/* eslint-disable-next-line @next/next/no-img-element */}
                      <img src={mediaUrl(`/api/letters/image${qs({ file: x.file })}`, ".png")} alt={`«${current}» en ${x.font}`} loading="lazy" className="mx-auto h-16 w-16 rounded border bg-white" style={{ borderColor: "var(--line)", imageRendering: "pixelated" }} />
                      <p className="mt-1 truncate text-[11px] text-muted" title={`${x.font} · ${x.size} px · ${x.rotation}°`}>
                        {x.group}
                      </p>
                    </li>
                  ))}
                </ul>
              )}
              {samples ? <p className="mt-2 text-xs text-muted">{samples.total} imágenes de «{current}» en {split}; se muestran hasta {LIMITS.lettersPerSplit}.</p> : null}
            </Card>
          </section>
        </>
      )}
    </div>
  );
}
