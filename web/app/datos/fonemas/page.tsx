"use client";
// Los fonemas de cada idioma antes de entrenar: inventario con cómo se escribe cada
// uno, cuántos ejemplos de entrenamiento tiene y sus cortes para escuchar por voz.
// La discusión sale de FONEMAS.md.
import Link from "next/link";
import { useState } from "react";
import { Loading, useAppData } from "@/components/AppData";
import { qs, type Json } from "@/components/api";
import { DocBlocks } from "@/components/Doc";
import { DocToc, FullDoc, useDoc } from "@/components/FullDoc";
import { LangTabs, PlayButton, PlayerProvider, usePlayer, VoiceLabel, type Sample, type VoiceInfo } from "@/components/Piper";
import { Card, fmt, PageHeader, SectionTitle, useApi } from "@/components/ui";
import { LIMITS } from "@/components/samples";

/** La palabra con el grafema resaltado (su primera aparición). */
function Highlight({ word, part }: { word: string; part: string }) {
  const i = part ? word.indexOf(part) : -1;
  if (i < 0) return <>{word}</>;
  return (
    <>
      {word.slice(0, i)}
      <span style={{ color: "var(--sound)", fontWeight: 700 }}>{part}</span>
      {word.slice(i + part.length)}
    </>
  );
}

function PhonemeSamples({ lang, label, voices }: { lang: string; label: string; voices: Record<string, VoiceInfo> }) {
  const { data } = useApi(`/api/phonemes/${lang}/samples${qs({ label, per_voice: LIMITS.phonemePerVoice })}`);
  const { playAll } = usePlayer();
  if (!data) return <Loading />;
  if (!data.total) return <p className="text-sm text-muted">Sin cortes: ninguna palabra de entrenamiento tiene este fonema.</p>;
  const groups = [...data.by_voice].sort((a: Json, b: Json) => (voices[a.voice_id]?.role ?? "").localeCompare(voices[b.voice_id]?.role ?? ""));
  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-center gap-2">
        <button type="button" className="rounded-md border px-3 py-1 text-sm" style={{ borderColor: "var(--line)" }} onClick={() => playAll(groups.flatMap((g: Json) => g.samples))}>
          ▶ Todos seguidos
        </button>
        <span className="text-xs text-muted">
          {data.total.toLocaleString("es-AR")} cortes en total{data.total_pool ? `, ${data.total_pool} de palabras del pool (marcadas con *)` : ""}; acá, hasta {LIMITS.phonemePerVoice} por voz, de palabras distintas. Cada botón dice de qué palabra sale.
        </span>
      </div>
      <table className="w-full text-sm">
        <tbody>
          {groups.map((g: Json) => (
            <tr key={g.voice_id} className="border-t" style={{ borderColor: "var(--line)" }}>
              <td className="py-2 pr-3 align-top whitespace-nowrap">
                <VoiceLabel v={voices[g.voice_id] ?? { voice_id: g.voice_id }} compact />
              </td>
              <td className="py-2">
                <div className="flex flex-wrap gap-1">
                  {g.samples.map((s: Sample) => (
                    <PlayButton key={s.sample_id} sample={s} label={`${s.word ?? s.word_id}${(s as Json).pool ? "*" : ""}`} />
                  ))}
                </div>
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function Inventory() {
  const { langColor } = useAppData();
  const [lang, setLang] = useState("es");
  const [sel, setSel] = useState<string | null>(null);
  const { data } = useApi(`/api/phonemes/${lang}`);
  const dict = useApi(`/api/lexicon/${lang}${qs({ limit: 1 })}`);
  const voices: Record<string, VoiceInfo> = Object.fromEntries((dict.data?.voices ?? []).map((v: VoiceInfo) => [v.voice_id, v]));
  const phonemes: Json[] = (data?.phonemes ?? []).filter((p: Json) => p.n_vocab_tokens > 0);
  const current = phonemes.find((p) => p.ipa === sel) ?? null;
  const min = data?.min_train_tokens ?? 20;
  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <LangTabs
          value={lang}
          onChange={(l) => {
            setLang(l);
            setSel(null);
          }}
        />
        {data ? (
          <p className="text-xs text-muted">
            {phonemes.length} fonemas en el vocabulario · transcripción espeak-ng <code>{data.voice}</code> ·{" "}
            <span style={{ color: "var(--sound)" }}>■</span> menos de {min} ejemplos de entrenamiento
          </p>
        ) : null}
      </div>
      {!data ? (
        <Loading />
      ) : (
        <div className="grid gap-5 xl:grid-cols-[minmax(0,1fr)_minmax(0,26rem)]">
          <div className="overflow-x-auto">
            <table className="w-full min-w-[560px] text-sm">
              <thead>
                <tr className="text-left text-xs text-muted">
                  <th className="py-1.5 pr-2 font-medium">Fonema</th>
                  <th className="py-1.5 pr-2 font-medium">Clase</th>
                  <th className="py-1.5 pr-2 text-right font-medium" title="Apariciones en palabras de entrenamiento">Train</th>
                  <th className="py-1.5 pr-2 text-right font-medium" title="Cortes de audio con voces de entrenamiento / de test">Cortes</th>
                  <th className="py-1.5 font-medium">Se escribe (en el vocabulario)</th>
                </tr>
              </thead>
              <tbody>
                {phonemes.map((p) => {
                  const low = p.n_train_tokens < min;
                  const withPool = p.n_train_tokens + (p.n_pool_extra_tokens ?? 0);
                  const on = p.ipa === sel;
                  return (
                    <tr
                      key={p.id}
                      onClick={() => setSel(on ? null : p.ipa)}
                      className="cursor-pointer border-t align-top"
                      style={{ borderColor: "var(--line)", background: on ? `color-mix(in srgb, ${langColor(lang)} 10%, transparent)` : undefined }}
                    >
                      <td className="py-1.5 pr-2">
                        <button type="button" aria-expanded={on} className="ipa text-lg font-semibold" style={{ color: langColor(lang) }}>
                          {p.ipa}
                        </button>
                      </td>
                      <td className="py-1.5 pr-2 text-muted">{p.class ?? "—"}</td>
                      <td className="py-1.5 pr-2 text-right tabular-nums" style={low ? { color: "var(--sound)", fontWeight: 600 } : undefined}>
                        {p.n_train_tokens}
                        {p.n_pool_extra_tokens ? (
                          <span className="block text-xs font-normal" style={{ color: withPool < min ? "var(--sound)" : "var(--lexicon)" }} title="Con las palabras del pool que se agregan sólo para el juez de fonemas">
                            +{p.n_pool_extra_tokens} pool = {withPool}
                          </span>
                        ) : null}
                      </td>
                      <td className="py-1.5 pr-2 text-right text-muted tabular-nums">
                        {p.n_cuts_train_voices.toLocaleString("es-AR")} / {p.n_cuts_test_voices.toLocaleString("es-AR")}
                        {p.n_cuts_pool ? <span className="block text-xs">+{p.n_cuts_pool} pool</span> : null}
                      </td>
                      <td className="py-1.5">
                        <span className="flex flex-wrap gap-x-2 gap-y-0.5">
                          {p.spellings.map((s: Json) => (
                            <span key={s.letters}>
                              <strong>{s.letters}</strong> <span className="text-xs text-muted">{fmt(100 * s.p, 0)} %</span>
                            </span>
                          ))}
                        </span>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
            <p className="mt-2 text-xs text-muted">
              «Se escribe»: con qué grafema (las letras mudas van unidas a su vecina: ch, ou, th) aparece el fonema en el vocabulario, según la alineación automática de F1. Un fonema con muchas grafías (ɛ̃, k, s) es lo que hace opaca la escritura; una letra con muchos fonemas, la lectura.
            </p>
            {data.pool_extra ? (
              <p className="mt-1 text-xs text-muted">
                «+ pool»: {data.pool_extra.n_words} palabras del pool, fuera del vocabulario, que se agregan sólo para el juez de fonemas hasta llegar a {min} ejemplos por clase (
                <Link className="underline" href={`/datos/diccionario/${qs({ lang, kind: "pool" })}`}>
                  verlas
                </Link>
                ).{data.pool_extra.no_llegan?.length ? ` No llegan ni con todo el pool: ${data.pool_extra.no_llegan.join(", ")}.` : ""}
              </p>
            ) : null}
          </div>
          <div className="xl:sticky xl:top-24 xl:self-start">
            <Card accent={langColor(lang)}>
              {current ? (
                <div className="space-y-4">
                  <div className="flex flex-wrap items-baseline justify-between gap-2">
                    <h3 className="ipa text-3xl font-bold" style={{ color: langColor(lang) }}>
                      /{current.ipa}/
                    </h3>
                    <Link className="text-sm underline" href={`/datos/diccionario/${qs({ lang, ph: current.ipa })}`}>
                      Palabras con /{current.ipa}/ →
                    </Link>
                  </div>
                  <p className="text-sm text-muted">
                    {current.class ?? "sin clase"} · {current.n_train_tokens} apariciones en palabras de entrenamiento · {current.n_vocab_tokens} en el vocabulario · {current.n_pool_tokens} en el pool
                  </p>
                  {current.examples.length ? (
                    <div>
                      <p className="mb-1 text-xs font-semibold text-muted uppercase">Ejemplos</p>
                      <p className="flex flex-wrap gap-x-3 gap-y-1 text-sm">
                        {current.examples.map((e: Json) => (
                          <Link key={e.id} href={`/datos/diccionario/${qs({ lang, id: e.id })}`} className="hover:underline">
                            <Highlight word={e.spelling} part={e.grapheme} />
                          </Link>
                        ))}
                      </p>
                    </div>
                  ) : null}
                  <PhonemeSamples lang={lang} label={current.ipa} voices={voices} />
                </div>
              ) : (
                <p className="text-sm text-muted">Elegí un fonema de la tabla para ver cómo se escribe y escuchar sus cortes en cada voz.</p>
              )}
            </Card>
          </div>
        </div>
      )}
    </div>
  );
}

export default function FonemasPage() {
  const { data } = useDoc("fonemas");
  return (
    <PlayerProvider>
      <div className="space-y-10">
        <PageHeader eyebrow="Datos · Fonemas" color="var(--sound)" title={data?.title ?? "Los fonemas de los tres idiomas"} lead={data ? <DocBlocks blocks={data.intro} /> : null}>
          {data ? (
            <Card className="mt-4 max-w-xl">
              <DocToc data={data} />
            </Card>
          ) : null}
        </PageHeader>
        <section className="space-y-4">
          <SectionTitle id="inventario" title="Inventario para escuchar" />
          <Card>
            <Inventory />
          </Card>
        </section>
        <FullDoc doc="fonemas" />
      </div>
    </PlayerProvider>
  );
}
