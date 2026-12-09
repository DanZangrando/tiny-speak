"use client";
// Diccionario por idioma con todo su audio: cada palabra con su IPA, su alineación
// letra → fonemas, las 4 voces × 5 variaciones de Piper y, si es de entrenamiento,
// los fonemas cortados de esa misma muestra (la serie que reconoce el juez 1).
import Link from "next/link";
import { useSearchParams } from "next/navigation";
import { Suspense, useEffect, useMemo, useState } from "react";
import { Loading, useAppData } from "@/components/AppData";
import { qs, type Json } from "@/components/api";
import { Alignment, LangTabs, PlayButton, PlayerProvider, previewUrl, usePlayer, VoiceLabel, type Sample, type VoiceInfo } from "@/components/Piper";
import { Card, PageHeader, Pending, useApi } from "@/components/ui";
import { Notice } from "@/components/Badges";
import { RESULTS_MODE } from "@/components/mode";
import { samplesIndex } from "@/components/samples";

const PAGE = 50;
const SPLIT_LABEL: Record<string, string> = { train: "entrenamiento", val: "validación", test: "test", pseudo: "pseudopalabra", pool_extra: "pool · sólo juez 1" };


function SplitTag({ split }: { split: string }) {
  const color = split === "test" ? "var(--ink)" : split === "val" ? "var(--muted)" : split === "pseudo" ? "var(--sound)" : "var(--lexicon)";
  return (
    <span className="rounded px-1.5 py-0.5 text-[11px] font-medium" style={{ color, background: `color-mix(in srgb, ${color} 12%, transparent)` }}>
      {SPLIT_LABEL[split] ?? split}
    </span>
  );
}

function WordPanel({ lang, kind, id }: { lang: string; kind: string; id: string }) {
  const { data, err } = useApi(`/api/lexicon/${lang}/entry/${encodeURIComponent(id)}${qs({ kind })}`);
  const { playAll } = usePlayer();
  const [sel, setSel] = useState<Sample | null>(null);
  const [view, setView] = useState<"mel" | "waveform">("mel");
  useEffect(() => setSel(null), [lang, kind, id]);
  if (err) return <p className="text-sm text-muted">{err}</p>;
  if (!data) return <Loading />;
  const e = data.entry;
  const voices: Record<string, VoiceInfo> = Object.fromEntries(data.voices.map((v: VoiceInfo) => [v.voice_id, v]));
  const groups: { voice_id: string; samples: Sample[] }[] = [...data.samples].sort((a: Json, b: Json) =>
    (voices[a.voice_id]?.role ?? "").localeCompare(voices[b.voice_id]?.role ?? "") || a.voice_id.localeCompare(b.voice_id),
  );
  const all = groups.flatMap((g) => g.samples);
  const current = sel ?? all[0] ?? null;
  const source = current ? current.file.replace(/\.wav$/, "") : null;
  const cuts: Sample[] = source ? (data.cuts[source] ?? []).filter((c: Sample) => c.label !== "sil") : [];
  const firstPerVoice = groups.map((g) => g.samples[0]).filter(Boolean);
  return (
    <div className="space-y-5">
      <div className="space-y-2">
        <div className="flex flex-wrap items-baseline gap-x-3 gap-y-1">
          <h2 className="text-2xl font-bold">{e.spelling}</h2>
          <span className="ipa text-lg">/{e.phonemes.replaceAll(" ", "")}/</span>
          <SplitTag split={e.split} />
          {e.zipf != null ? <span className="text-xs text-muted">Zipf {e.zipf}</span> : null}
        </div>
        {e.alignment?.length ? (
          <div>
            <Alignment alignment={e.alignment} />
            <p className="mt-1 text-xs text-muted">Qué letra da qué fonemas (alineación de F1; ∅ = letra muda).</p>
          </div>
        ) : (
          <p className="ipa text-sm">{e.phonemes}</p>
        )}
        {kind === "pool" ? (
          <p className="text-xs text-muted">
            Palabra del pool, fuera del vocabulario: se agrega sólo para que el juez de fonemas tenga ejemplos de <span className="ipa">{(e.targets ?? []).map((t: string) => `/${t}/`).join(" ")}</span>. Se corta sólo en esos fonemas y el lector nunca la ve.
          </p>
        ) : null}
        {kind === "pseudowords" ? (
          <p className="text-xs text-muted">
            {e.rule_consistent ? "Se lee igual con la regla más frecuente de cada letra." : "No coincide con la lectura por la regla más frecuente."} Grafía: {e.spelling_source}. Acento: {e.stress_source}.
          </p>
        ) : null}
      </div>

      {all.length ? (
        <>
          <div className="flex flex-wrap items-center gap-2">
            <button type="button" className="rounded-md border px-3 py-1 text-sm" style={{ borderColor: "var(--line)" }} onClick={() => playAll(firstPerVoice)}>
              ▶ Una variación de cada voz
            </button>
            <button type="button" className="rounded-md border px-3 py-1 text-sm" style={{ borderColor: "var(--line)" }} onClick={() => playAll(all)}>
              ▶ Las {all.length} muestras
            </button>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-sm">
              <thead>
                <tr className="text-left text-xs text-muted">
                  <th className="py-1 pr-3 font-medium">Voz</th>
                  <th className="py-1 font-medium">Variaciones (pasá el mouse para ver los parámetros)</th>
                </tr>
              </thead>
              <tbody>
                {groups.map((g) => (
                  <tr key={g.voice_id} className="border-t" style={{ borderColor: "var(--line)" }}>
                    <td className="py-2 pr-3 align-top whitespace-nowrap">
                      <VoiceLabel v={voices[g.voice_id] ?? { voice_id: g.voice_id }} compact />
                    </td>
                    <td className="py-2">
                      <div className="flex flex-wrap gap-1">
                        {g.samples.map((s, i) => (
                          <PlayButton key={s.sample_id} sample={s} label={`v${i + 1}`} selected={current?.sample_id === s.sample_id} onSelect={() => setSel(s)} />
                        ))}
                      </div>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      ) : (
        <Pending what="El audio de esta entrada" path={`data/audios/${lang}/${kind}/`} />
      )}

      {current ? (
        <div className="space-y-2">
          <div className="flex flex-wrap items-baseline justify-between gap-2">
            <p className="text-sm">
              <span className="font-semibold">{voices[current.voice_id]?.speaker_name ?? current.voice_id}</span>
              <span className="text-muted"> · {Math.round(current.dur_ms)} ms · velocidad {current.params?.length_scale} · noise {current.params?.noise_scale} · noise_w {current.params?.noise_w_scale}</span>
            </p>
            <div role="radiogroup" aria-label="Vista" className="flex gap-1 text-xs">
              {(RESULTS_MODE ? (["mel"] as const) : (["mel", "waveform"] as const)).map((v) => (
                <button key={v} role="radio" aria-checked={view === v} onClick={() => setView(v)} className="rounded border px-2 py-0.5" style={{ borderColor: view === v ? "var(--fg)" : "var(--line)" }}>
                  {v === "mel" ? "Espectrograma mel" : "Forma de onda"}
                </button>
              ))}
            </div>
          </div>
          <Preview key={previewUrl(current, cuts.length > 0, view)} src={previewUrl(current, cuts.length > 0, view)} alt={`Espectrograma de ${e.spelling} (${current.voice_id})`} />
        </div>
      ) : null}

      {kind !== "pseudowords" ? (
        <div className="space-y-2">
          <h3 className="font-semibold">{kind === "pool" ? "Los fonemas reforzados de esta muestra" : "La serie de fonemas de esta muestra"}</h3>
          {cuts.length ? (
            <>
              <p className="text-sm text-muted">
                {kind === "pool" ? "Sólo se cortan los fonemas con pocos ejemplos. " : ""}Los cortes que escucha el juez de fonemas, en orden. Escuchá la palabra y después la serie: es el paso de la conciencia fonológica que el modelo tiene que hacer al revés.
              </p>
              <div className="flex flex-wrap items-center gap-1">
                <button type="button" className="mr-2 rounded-md border px-3 py-1 text-sm" style={{ borderColor: "var(--line)" }} onClick={() => playAll(cuts)}>
                  ▶ En orden
                </button>
                {cuts.map((c) => (
                  <PlayButton key={c.sample_id} sample={c} label={<span className="ipa text-sm">{c.label}</span>} />
                ))}
              </div>
            </>
          ) : (
            <p className="text-sm text-muted">
              {e.split === "train" ? "Esta muestra no tiene cortes." : "Sólo las palabras de entrenamiento se cortan en fonemas (las de validación y test quedan enteras para no filtrar información al juez)."}
            </p>
          )}
        </div>
      ) : null}
    </div>
  );
}

/** Espectrograma; en el visor sólo está el de la primera muestra de cada entrada. */
function Preview({ src, alt }: { src: string; alt: string }) {
  const [failed, setFailed] = useState(false);
  if (failed) return <p className="text-sm text-muted">En el visor está sólo el espectrograma de la primera muestra; los demás los dibuja la API.</p>;
  // eslint-disable-next-line @next/next/no-img-element
  return <img src={src} alt={alt} onError={() => setFailed(true)} className="w-full max-w-2xl rounded border" style={{ borderColor: "var(--line)" }} />;
}

function Dictionary() {
  const { langColor } = useAppData();
  const params = useSearchParams();
  // eslint-disable-next-line react-hooks/exhaustive-deps
  const init = useMemo(() => ({ lang: params.get("lang") ?? undefined, id: params.get("id") ?? undefined, kind: params.get("kind") ?? undefined, ph: params.get("ph") ?? undefined }), []);
  const [lang, setLang] = useState(init.lang ?? "es");
  const [kind, setKind] = useState(init.kind === "pseudowords" || init.kind === "pool" ? init.kind : "words");
  const [q, setQ] = useState("");
  const [query, setQuery] = useState("");
  const [split, setSplit] = useState("");
  const [ph, setPh] = useState(init.ph ?? "");
  const [offset, setOffset] = useState(0);
  const [id, setId] = useState<string | null>(init.id ?? null);

  useEffect(() => {
    const t = setTimeout(() => setQuery(q), 250);
    return () => clearTimeout(t);
  }, [q]);
  useEffect(() => setOffset(0), [lang, kind, query, split, ph]);

  const list = useApi(`/api/lexicon/${lang}${qs({ kind, q: query, split, phoneme: ph, limit: PAGE, offset })}`);
  // Mientras llega la lista nueva, la vieja (de otro idioma o tipo) no cuenta: si no, se elegía su primera fila
  const fresh = list.data?.lang === lang && list.data?.kind === kind;
  const [avail, setAvail] = useState<Record<string, Record<string, string[]>> | null>(null);
  useEffect(() => {
    samplesIndex().then((i) => setAvail(i?.diccionario ?? null));
  }, []);
  // En el visor sólo las entradas con audio en las muestras de datos (scripts/publish_samples.py)
  const rows: Json[] = !fresh ? [] : avail ? (list.data.rows as Json[]).filter((r) => avail[lang]?.[kind]?.includes(r.id)) : list.data.rows;
  useEffect(() => {
    if (!id && rows.length) setId(rows[0].id);
  }, [rows, id]);
  useEffect(() => {
    const p = qs({ lang, kind: kind === "words" ? undefined : kind, id: id ?? undefined, ph: ph || undefined });
    window.history.replaceState(null, "", `${window.location.pathname}${p}`);
  }, [lang, kind, id, ph]);

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center gap-3">
        <LangTabs
          value={lang}
          onChange={(l) => {
            setLang(l);
            setId(null);
            setPh("");
          }}
        />
        <div role="radiogroup" aria-label="Tipo" className="flex gap-1 text-sm">
          {[
            ["words", "Palabras"],
            ["pseudowords", "Pseudopalabras"],
            ["pool", "Pool (juez 1)"],
          ].map(([k, label]) => (
            <button
              key={k}
              role="radio"
              aria-checked={kind === k}
              onClick={() => {
                setKind(k);
                setId(null);
              }}
              className="rounded-md border px-3 py-1"
              style={{ borderColor: kind === k ? "var(--fg)" : "var(--line)", fontWeight: kind === k ? 600 : 400 }}
            >
              {label}
            </button>
          ))}
        </div>
      </div>
      {RESULTS_MODE ? (
        <Notice>
          En el visor (sin la PC del experimento) se escuchan las primeras entradas de cada lista, con 2 de las 5 variaciones de cada voz. Buscar, filtrar y escuchar todo el diccionario necesita la API.
        </Notice>
      ) : (
      <div className="flex flex-wrap items-center gap-2">
        <input
          type="search"
          value={q}
          onChange={(e) => setQ(e.target.value)}
          placeholder="Buscar por grafía o IPA"
          aria-label="Buscar"
          className="w-56 rounded-md border px-3 py-1.5 text-sm"
          style={{ borderColor: "var(--line)", background: "var(--surface)" }}
        />
        {kind === "words" ? (
          <select value={split} onChange={(e) => setSplit(e.target.value)} aria-label="Partición" className="rounded-md border px-2 py-1.5 text-sm" style={{ borderColor: "var(--line)", background: "var(--surface)" }}>
            <option value="">todas las particiones</option>
            {Object.entries(list.data?.splits ?? {}).map(([s, n]) => (
              <option key={s} value={s}>
                {SPLIT_LABEL[s] ?? s} ({String(n)})
              </option>
            ))}
          </select>
        ) : null}
        {ph ? (
          <button type="button" onClick={() => setPh("")} className="rounded-full border px-3 py-1 text-sm" style={{ borderColor: langColor(lang) }}>
            con <span className="ipa">/{ph}/</span> ✕
          </button>
        ) : null}
      </div>
      )}

      <div className="grid gap-5 lg:grid-cols-[minmax(0,20rem)_minmax(0,1fr)]">
        <div className="card overflow-hidden p-0">
          {list.data ? (
            <>
              <ul className="max-h-[32rem] overflow-y-auto">
                {rows.map((r) => (
                  <li key={r.id}>
                    <button
                      type="button"
                      onClick={() => setId(r.id)}
                      aria-current={id === r.id}
                      className="flex w-full items-baseline justify-between gap-2 border-b px-3 py-1.5 text-left text-sm"
                      style={{ borderColor: "var(--line)", background: id === r.id ? "color-mix(in srgb, var(--sound) 12%, transparent)" : undefined }}
                    >
                      <span className="truncate font-medium">{r.spelling}</span>
                      <span className="ipa truncate text-xs text-muted">{r.phonemes.replaceAll(" ", "")}</span>
                    </button>
                  </li>
                ))}
                {!rows.length ? <li className="p-3 text-sm text-muted">Nada con ese filtro.</li> : null}
              </ul>
              {RESULTS_MODE ? null : (
              <div className="flex items-center justify-between px-3 py-2 text-xs text-muted">
                <span>
                  {list.data.total ? `${offset + 1}–${Math.min(offset + PAGE, list.data.total)} de ${list.data.total}` : "0"}
                </span>
                <span className="flex gap-1">
                  <button type="button" disabled={offset === 0} onClick={() => setOffset(Math.max(0, offset - PAGE))} className="rounded border px-2 disabled:opacity-40" style={{ borderColor: "var(--line)" }}>
                    ←
                  </button>
                  <button type="button" disabled={offset + PAGE >= list.data.total} onClick={() => setOffset(offset + PAGE)} className="rounded border px-2 disabled:opacity-40" style={{ borderColor: "var(--line)" }}>
                    →
                  </button>
                </span>
              </div>
              )}
            </>
          ) : (
            <div className="p-3">{list.err ? <p className="text-sm text-muted">{list.err}</p> : <Loading />}</div>
          )}
        </div>
        <Card>{id ? <WordPanel lang={lang} kind={kind} id={id} /> : <p className="text-sm text-muted">Elegí una palabra.</p>}</Card>
      </div>
    </div>
  );
}

export default function DiccionarioPage() {
  return (
    <PlayerProvider>
      <div className="space-y-8">
        <PageHeader
          eyebrow="Datos · Diccionario"
          color="var(--sound)"
          title="Diccionario y voces"
          lead={
            <>
              Las palabras y pseudopalabras de cada idioma con su transcripción, qué letra da cada fonema y todo su audio: cada voz con sus variaciones. Las voces de test no las escucha nunca el juez al entrenar. La discusión de los fonemas está en{" "}
              <Link className="underline" href="/datos/fonemas/">
                Fonemas
              </Link>
              .
            </>
          }
        />
        <Suspense fallback={<Loading />}>
          <Dictionary />
        </Suspense>
      </div>
    </PlayerProvider>
  );
}
