"use client";
// Segmentación en fonemas (paper §4.4): para una muestra de palabras de entrenamiento, el audio
// de 4 voces de Piper y 2 hablantes de MSWC con los límites de cada fonema, sobre el espectrograma
// de mel que ve el juez. Cada fonema se escucha como el corte de entrenamiento (núcleo ± 20 ms).
// Los datos son estáticos y están en el repositorio (web/public/muestras/segmentacion/, los arma
// scripts/publish_segmentation_samples.py): la página funciona igual con la API o sin ella.
import Link from "next/link";
import { useEffect, useMemo, useRef, useState } from "react";
import { Loading, useAppData } from "@/components/AppData";
import { Notice } from "@/components/Badges";
import { LangTabs } from "@/components/Piper";
import { cutRange, drawMel, logMel, parseWav, playRange } from "@/components/melspec";
import { Card, PageHeader, SectionTitle } from "@/components/ui";

const BASE = "/muestras/segmentacion";

type Seg = { fonema: string; inicio_ms: number; fin_ms: number };
type Muestra = {
  archivo: string; fuente: "Piper" | "MSWC"; voz: string; rol: string; limites: string; duracion_ms: number;
  segmentos: Seg[]; eleccion?: string; per?: number; score?: number; variacion?: Record<string, number>;
};
type Letra = { letra: string; fonemas: string[]; regla: string[] };
type Palabra = {
  word_id: string; palabra: string; fonemas: string[]; alineacion: Letra[]; lectura_por_regla: string[];
  distancia_reparacion: number; muestras: Muestra[];
};
type Indice = { criterio: string; idiomas: Record<string, { voces_piper: string[]; palabras: Palabra[] }> };

let indexPromise: Promise<Indice> | null = null;
const audioCache = new Map<string, Promise<{ samples: Float32Array; sr: number }>>();

function loadAudio(file: string) {
  if (!audioCache.has(file))
    audioCache.set(file, fetch(`${BASE}/${file}`).then(async (r) => {
      if (!r.ok) throw new Error(`${r.status} ${file}`);
      return parseWav(await r.arrayBuffer());
    }));
  return audioCache.get(file)!;
}

const fmt = (n: number, d = 0) => n.toLocaleString("es-AR", { minimumFractionDigits: d, maximumFractionDigits: d });

/** Una muestra: espectrograma con los límites, y cada fonema como botón que lo reproduce. */
function SampleView({ m, onPlayed }: { m: Muestra; onPlayed?: () => void }) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const [audio, setAudio] = useState<{ samples: Float32Array; sr: number } | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [active, setActive] = useState<number | null>(null);
  useEffect(() => {
    let live = true;
    loadAudio(m.archivo).then((a) => {
      if (!live) return;
      setAudio(a);
      if (canvas.current) drawMel(canvas.current, logMel(a.samples, a.sr));
    }, (e) => live && setErr(String(e)));
    return () => {
      live = false;
    };
  }, [m.archivo]);
  const total = m.duracion_ms;
  const pct = (ms: number) => `${(100 * ms) / total}%`;
  const playSeg = async (i: number) => {
    if (!audio) return;
    const s = m.segmentos[i];
    const [a, b] = cutRange(s.inicio_ms, s.fin_ms, total);
    setActive(i);
    await playRange(audio.samples, audio.sr, a, b);
    setActive((x) => (x === i ? null : x));
    onPlayed?.();
  };
  const playInOrder = async () => {
    for (let i = 0; i < m.segmentos.length; i++) await playSeg(i);
  };
  const title = m.fuente === "Piper" ? m.voz : `MSWC · ${m.eleccion}`;
  const sub = m.fuente === "Piper"
    ? `voz de ${m.rol === "train" ? "entrenamiento" : "prueba"} · límites de la síntesis`
    : `hablante real · alineación forzada · PER ${fmt(m.per ?? 0, 2)}`;
  return (
    <div className="card space-y-2 p-3">
      <div className="flex flex-wrap items-baseline justify-between gap-x-3">
        <p className="text-sm font-semibold">{title}</p>
        <p className="text-xs text-muted">{sub}</p>
      </div>
      {err ? <p className="text-sm" style={{ color: "#c0392b" }}>No se pudo cargar el audio: {err}</p> : null}
      <div className="relative">
        <canvas ref={canvas} className="h-36 w-full rounded-md" style={{ imageRendering: "auto", background: "#14112b" }} aria-label={`Espectrograma de mel de «${title}»`} />
        {m.segmentos.map((s, i) => (
          <div key={i} className="pointer-events-none absolute top-0 bottom-0 border-l border-white/80" style={{ left: pct(s.inicio_ms) }} />
        ))}
        {m.segmentos.length ? (
          <div className="pointer-events-none absolute top-0 bottom-0 border-l border-white/80" style={{ left: pct(m.segmentos[m.segmentos.length - 1].fin_ms) }} />
        ) : null}
        {m.segmentos.map((s, i) => (
          <button
            key={`b${i}`}
            type="button"
            onClick={() => playSeg(i)}
            title={`Escuchar /${s.fonema}/: ${fmt(s.inicio_ms)}–${fmt(s.fin_ms)} ms (con 20 ms de margen, como el corte de entrenamiento)`}
            className="absolute top-1.5 -translate-x-1/2 rounded-full px-2 py-0.5 font-[family-name:var(--font-ipa)] text-sm shadow"
            style={{ left: pct((s.inicio_ms + s.fin_ms) / 2), background: active === i ? "var(--lexicon)" : "white", color: active === i ? "white" : "#1a1c24" }}
          >
            {s.fonema}
          </button>
        ))}
      </div>
      <div className="flex flex-wrap items-center gap-2 text-sm">
        <button type="button" className="rounded-md border px-2.5 py-1" style={{ borderColor: "var(--line)" }} disabled={!audio} onClick={() => audio && playRange(audio.samples, audio.sr)}>
          ▶ Palabra
        </button>
        <button type="button" className="rounded-md border px-2.5 py-1" style={{ borderColor: "var(--line)" }} disabled={!audio} onClick={playInOrder}>
          ▶ Fonema por fonema
        </button>
        <span className="text-xs text-muted tabular-nums">{fmt(total)} ms</span>
      </div>
    </div>
  );
}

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
                  <span className="rounded px-1" style={{ background: ok ? "#e3f4ec" : "#fbe4e3" }}>{a.regla.join(" ") || "∅"}</span>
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
            Cómo se cortó cada palabra en sus fonemas para entrenar al juez de fonemas (paper §4.4). Para cada palabra hay cuatro voces de Piper, con los límites que da la propia síntesis, y dos hablantes reales de MSWC, con los límites de la alineación forzada. El espectrograma es el que ve el juez (80 bandas de mel, ventanas de 25 ms cada 10 ms). Tocá un fonema para escucharlo como lo recibe el juez: su tramo con 20 ms de margen a cada lado.
          </p>
        }
      />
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
                      <SampleView key={m.archivo} m={m} />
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
