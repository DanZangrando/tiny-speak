"use client";
// Segmentación en fonemas (paper §4.4): para una muestra de palabras de entrenamiento, el audio
// de 4 voces de Piper y 2 hablantes de MSWC con los límites de cada fonema, sobre el espectrograma
// de mel que ve el juez. Cada fonema se escucha como el corte de entrenamiento (núcleo ± 20 ms).
// Los datos son estáticos y están en el repositorio (web/public/muestras/segmentacion/, los arma
// scripts/publish_segmentation_samples.py): la página funciona igual con la API o sin ella.
import Link from "next/link";
import { useEffect, useMemo, useState } from "react";
import { Loading, useAppData } from "@/components/AppData";
import { Notice } from "@/components/Badges";
import { LangTabs } from "@/components/Piper";
import { cutRange, playRange } from "@/components/melspec";
import { BASE, ComoSeSegmento, fmt, loadAudio, MODOS, SampleView, type Modo, type Muestra } from "@/components/SegmentSample";
import { Card, PageHeader, SectionTitle } from "@/components/ui";

type Letra = { letra: string; fonemas: string[]; regla: string[] };
type Palabra = {
  word_id: string; palabra: string; fonemas: string[]; alineacion: Letra[]; lectura_por_regla: string[];
  distancia_reparacion: number; muestras: Muestra[];
};
type Indice = { criterio: string; idiomas: Record<string, { voces_piper: string[]; palabras: Palabra[] }> };

let indexPromise: Promise<Indice> | null = null;

/** Letras → fonemas de la palabra, con la regla de cada letra (✓ si coincide). */
function AlignmentRow({ w }: { w: Palabra }) {
  return (
    <div className="overflow-x-auto">
      <table className="text-center font-[family-name:var(--font-ipa)]">
        <tbody>
          <tr>
            <th className="pr-3 text-left text-xs font-normal text-muted">letras</th>
            {w.alineacion.map((a, i) => (
              <td key={i} className="px-1.5 text-lg font-semibold">{a.letra}</td>
            ))}
          </tr>
          <tr>
            <th className="pr-3 text-left text-xs font-normal text-muted">fonemas</th>
            {w.alineacion.map((a, i) => (
              <td key={i} className="px-1.5" style={{ color: a.fonemas.length ? "var(--lexicon)" : "var(--muted)" }}>{a.fonemas.join(" ") || "∅"}</td>
            ))}
          </tr>
          <tr>
            <th className="pr-3 text-left text-xs font-normal text-muted">regla</th>
            {w.alineacion.map((a, i) => {
              const ok = a.regla.join(" ") === a.fonemas.join(" ");
              return (
                <td key={i} className="px-1.5 text-sm">
                  <span className="rounded px-1" style={{ background: ok ? "#e3f4ec" : "#fbe4e3", color: "#1a1c24" }}>{a.regla.join(" ") || "∅"}</span>
                  <span className="ml-0.5 text-[10px]" style={{ color: ok ? "#1f8a70" : "#c0392b" }}>{ok ? "✓" : "✗"}</span>
                </td>
              );
            })}
          </tr>
        </tbody>
      </table>
    </div>
  );
}

/** Todos los cortes de un fonema en las palabras de la muestra, para escuchar su variabilidad. */
function ByPhoneme({ words }: { words: Palabra[] }) {
  const inventory = useMemo(() => {
    const m = new Map<string, { w: Palabra; s: Muestra; i: number }[]>();
    for (const w of words) for (const s of w.muestras) s.segmentos.forEach((seg, i) => {
      if (!m.has(seg.fonema)) m.set(seg.fonema, []);
      m.get(seg.fonema)!.push({ w, s, i });
    });
    return [...m.entries()].sort((a, b) => b[1].length - a[1].length);
  }, [words]);
  const [ph, setPh] = useState<string | null>(null);
  const list = inventory.find(([p]) => p === ph)?.[1] ?? [];
  const play = async (s: Muestra, i: number) => {
    const a = await loadAudio(s.archivo);
    const seg = s.segmentos[i];
    const [x, y] = cutRange(seg.inicio_ms, seg.fin_ms, s.duracion_ms);
    await playRange(a.samples, a.sr, x, y);
  };
  const playAll = async (src: "Piper" | "MSWC") => {
    for (const r of list.filter((r) => r.s.fuente === src).slice(0, 24)) await play(r.s, r.i);
  };
  return (
    <div className="space-y-3">
      <div className="flex flex-wrap gap-1">
        {inventory.map(([p, rows]) => (
          <button key={p} type="button" onClick={() => setPh(p)} className="rounded-full border px-2.5 py-0.5 font-[family-name:var(--font-ipa)] text-sm"
            style={{ borderColor: ph === p ? "var(--lexicon)" : "var(--line)", background: ph === p ? "var(--lexicon)" : "transparent", color: ph === p ? "white" : undefined }}>
            {p} <span className="text-[10px] opacity-70">{rows.length}</span>
          </button>
        ))}
      </div>
      {ph ? (
        <div className="grid gap-3 md:grid-cols-2">
          {(["Piper", "MSWC"] as const).map((src) => {
            const rows = list.filter((r) => r.s.fuente === src);
            return (
              <Card key={src}>
                <div className="mb-2 flex items-baseline justify-between gap-2">
                  <p className="text-sm font-semibold">/{ph}/ · {src === "Piper" ? "voces de Piper" : "hablantes de MSWC"} ({rows.length})</p>
                  <button type="button" className="rounded-md border px-2 py-0.5 text-xs" style={{ borderColor: "var(--line)" }} onClick={() => playAll(src)}>▶ Seguidos</button>
                </div>
                <div className="flex flex-wrap gap-1">
                  {rows.map((r, k) => (
                    <button key={k} type="button" onClick={() => play(r.s, r.i)} className="rounded border px-1.5 py-0.5 text-xs" style={{ borderColor: "var(--line)" }}
                      title={`${r.w.palabra} · ${r.s.voz}`}>
                      {r.w.palabra}
                    </button>
                  ))}
                </div>
              </Card>
            );
          })}
        </div>
      ) : (
        <p className="text-sm text-muted">Elegí un fonema: aparecen todos sus cortes en las palabras de la muestra, de voces sintéticas y de hablantes reales.</p>
      )}
    </div>
  );
}

export default function SegmentacionPage() {
  const { langLabel } = useAppData();
  const [idx, setIdx] = useState<Indice | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [lang, setLang] = useState("es");
  const [wid, setWid] = useState<string | null>(null);
  const [view, setView] = useState<"palabra" | "fonema">("palabra");
  const [modo, setModo] = useState<Modo>("tramo");
  useEffect(() => {
    indexPromise ??= fetch(`${BASE}/indice.json`, { cache: "no-store" }).then((r) => {
      if (!r.ok) throw new Error(`${r.status}`);
      return r.json();
    });
    indexPromise.then(setIdx, (e) => setErr(String(e)));
  }, []);
  const words = idx?.idiomas[lang]?.palabras ?? [];
  const w = words.find((x) => x.word_id === wid) ?? words[0];
  return (
    <div className="space-y-8">
      <PageHeader
        eyebrow="Datos"
        color="var(--sound)"
        title="Segmentación en fonemas"
        lead={
          <p>
            Cómo se cortó cada palabra en sus fonemas para entrenar al juez de fonemas (paper §4.4), con los audios para comprobarlo. Para cada palabra hay cuatro voces de Piper y dos hablantes reales de MSWC. Cada audio muestra el espectrograma de mel que ve el juez (80 bandas, ventanas de 25 ms cada 10 ms), los límites de cada fonema y una franja con un bloque por fonema: tocá un bloque para escucharlo.
          </p>
        }
      />
      <ComoSeSegmento />
      {err ? <Notice tone="error">No se encontraron las muestras ({err}). Se generan con <code>scripts/publish_segmentation_samples.py</code>.</Notice> : null}
      {!idx ? (
        !err ? <Loading /> : null
      ) : (
        <>
          <div className="flex flex-wrap items-center justify-between gap-3">
            <LangTabs value={lang} onChange={(l) => { setLang(l); setWid(null); }} />
            <div role="radiogroup" aria-label="Vista" className="flex gap-1 text-sm">
              {(["palabra", "fonema"] as const).map((v) => (
                <button key={v} role="radio" aria-checked={view === v} type="button" onClick={() => setView(v)} className="rounded-full border px-3 py-1"
                  style={{ borderColor: "var(--line)", background: view === v ? "var(--fg)" : "transparent", color: view === v ? "var(--bg)" : undefined }}>
                  {v === "palabra" ? "Por palabra" : "Por fonema"}
                </button>
              ))}
            </div>
          </div>
          {view === "palabra" ? (
            <div className="flex flex-wrap items-center gap-2 text-sm">
              <span className="text-muted">Al tocar un fonema se escucha:</span>
              <div role="radiogroup" aria-label="Qué se escucha" className="flex flex-wrap gap-1">
                {MODOS.map((x) => (
                  <button key={x.id} role="radio" aria-checked={modo === x.id} type="button" onClick={() => setModo(x.id)} aria-label={x.label} title={x.help} className="rounded-full border px-3 py-1"
                    style={{ borderColor: modo === x.id ? "var(--lexicon)" : "var(--line)", background: modo === x.id ? "var(--lexicon)" : "transparent", color: modo === x.id ? "white" : undefined }}>
                    {x.label}
                  </button>
                ))}
              </div>
              <span className="text-xs text-muted">— {MODOS.find((x) => x.id === modo)!.help}.</span>
            </div>
          ) : null}
          <p className="text-xs text-muted">{idx.criterio}. Los audios están en el repositorio: no hace falta <code>data/</code>.</p>
          {view === "fonema" ? (
            <section>
              <SectionTitle title={`Cortes por fonema · ${langLabel(lang)}`} />
              <ByPhoneme words={words} />
            </section>
          ) : (
            <div className="grid gap-6 lg:grid-cols-[13rem_1fr]">
              <nav aria-label="Palabras" className="flex flex-wrap content-start gap-1 lg:max-h-[75vh] lg:flex-col lg:flex-nowrap lg:overflow-y-auto">
                {words.map((x) => (
                  <button key={x.word_id} type="button" onClick={() => setWid(x.word_id)} className="flex items-baseline justify-between gap-2 rounded-md px-2 py-1 text-left text-sm"
                    style={{ background: x.word_id === w?.word_id ? "var(--surface)" : "transparent", boxShadow: x.word_id === w?.word_id ? "0 0 0 1px var(--line)" : undefined }}>
                    <span className="font-medium">{x.palabra}</span>
                    <span className="text-[11px] text-muted tabular-nums" title="fonemas · distancia de reparación">{x.fonemas.length} · d {x.distancia_reparacion}</span>
                  </button>
                ))}
              </nav>
              {w ? (
                <div className="space-y-4">
                  <Card>
                    <div className="flex flex-wrap items-baseline gap-x-4 gap-y-1">
                      <p className="text-2xl font-bold">{w.palabra}</p>
                      <p className="font-[family-name:var(--font-ipa)] text-lg">/{w.fonemas.join(" ")}/</p>
                      <p className="text-sm text-muted">
                        por regla: <span className="font-[family-name:var(--font-ipa)]">/{w.lectura_por_regla.join(" ")}/</span> · distancia de reparación {w.distancia_reparacion}
                      </p>
                    </div>
                    <div className="mt-3">
                      <AlignmentRow w={w} />
                    </div>
                    <p className="mt-2 text-xs text-muted">
                      Alineación letra → fonemas por EM (paper §4.2). TinyEyes produce la fila «regla»; TinyReader tiene que llegar a la fila «fonemas». Ver también{" "}
                      <Link className="underline" href="/datos/reglas/">Reglas por letra</Link>.
                    </p>
                  </Card>
                  <div className="grid gap-3 xl:grid-cols-2">
                    {w.muestras.map((m) => (
                      <SampleView key={m.archivo} m={m} modo={modo} />
                    ))}
                  </div>
                </div>
              ) : null}
            </div>
          )}
        </>
      )}
    </div>
  );
}
