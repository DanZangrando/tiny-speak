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
import { currentGeneration, cutRange, drawMel, logMel, parseWav, playRange, sleep } from "@/components/melspec";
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

/** Qué se escucha al tocar un fonema. */
type Modo = "tramo" | "corte" | "hasta";
const MODOS: { id: Modo; label: string; help: string }[] = [
  { id: "tramo", label: "Tramo exacto", help: "sólo lo que hay entre sus dos límites: sirve para comprobar que el límite cae donde termina un sonido y empieza el siguiente" },
  { id: "corte", label: "Corte del juez", help: "el tramo con 20 ms de margen a cada lado, que es lo que recibe el juez de fonemas al entrenar" },
  { id: "hasta", label: "Desde el inicio", help: "la palabra desde el principio hasta el final de ese fonema: se oye la palabra crecer fonema a fonema" },
];

function rangeFor(m: Muestra, i: number, modo: Modo): [number, number] {
  const s = m.segmentos[i];
  if (modo === "tramo") return [s.inicio_ms, s.fin_ms];
  if (modo === "corte") return cutRange(s.inicio_ms, s.fin_ms, m.duracion_ms);
  return [0, s.fin_ms];
}

/** Marcas de la escala de tiempo: cada 100 ms (cada 200 si el audio es largo). */
function ticks(total: number) {
  const step = total > 1200 ? 200 : 100;
  return Array.from({ length: Math.floor(total / step) + 1 }, (_, i) => i * step).filter((t) => t < total - step * 0.6);
}

/** Una muestra: espectrograma con los límites, una franja con un bloque por fonema (cada uno se
 *  escucha al tocarlo) y la tabla de límites. */
function SampleView({ m, modo }: { m: Muestra; modo: Modo }) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const [audio, setAudio] = useState<{ samples: Float32Array; sr: number } | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [active, setActive] = useState<{ i: number | null; a: number; b: number } | null>(null);
  const [cursor, setCursor] = useState<number | null>(null);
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
  const pct = (ms: number) => `${(100 * Math.max(0, Math.min(total, ms))) / total}%`;
  const segs = m.segmentos;
  const play = async (i: number | null, a: number, b: number) => {
    if (!audio) return -1;
    setActive({ i, a, b });
    const g = await playRange(audio.samples, audio.sr, a, b, setCursor);
    if (g === currentGeneration()) setActive(null);
    return g;
  };
  const playSeg = (i: number) => {
    const [a, b] = rangeFor(m, i, modo);
    return play(i, a, b);
  };
  const playInOrder = async () => {
    for (let i = 0; i < segs.length; i++) {
      const g = await playSeg(i);
      if (g !== currentGeneration()) return; // se tocó otra cosa: se corta la secuencia
      await sleep(modo === "hasta" ? 350 : 250);
      if (g !== currentGeneration()) return;
    }
  };
  const title = m.fuente === "Piper" ? m.voz : `MSWC · ${m.eleccion}`;
  const sub = m.fuente === "Piper"
    ? `voz de ${m.rol === "train" ? "entrenamiento" : "prueba"} · límites de la síntesis`
    : `hablante real · alineación forzada · PER ${fmt(m.per ?? 0, 2)}`;
  const variacion = m.variacion
    ? `velocidad ×${fmt(1 / m.variacion.length_scale, 2)} · ruido ${fmt(m.variacion.noise_scale, 2)} · ruido de duración ${fmt(m.variacion.noise_w_scale, 2)}`
    : null;
  const first = segs[0]?.inicio_ms ?? 0;
  const last = segs[segs.length - 1]?.fin_ms ?? total;
  return (
    <div className="card space-y-2 p-3">
      <div className="flex flex-wrap items-baseline justify-between gap-x-3">
        <p className="text-sm font-semibold">{title}</p>
        <p className="text-xs text-muted">{sub}</p>
      </div>
      {variacion ? <p className="-mt-1 text-[11px] text-muted">Variación de esta síntesis: {variacion}</p> : null}
      {err ? <p className="text-sm" style={{ color: "#c0392b" }}>No se pudo cargar el audio: {err}</p> : null}
      <div>
        <div className="relative">
          <canvas ref={canvas} className="block h-32 w-full rounded-t-md" style={{ imageRendering: "auto", background: "#14112b" }} aria-label={`Espectrograma de mel de «${title}»`} />
          {/* fuera de la palabra: silencio, no entra en ningún fonema */}
          <div className="pointer-events-none absolute top-0 bottom-0 left-0 bg-black/45" style={{ width: pct(first) }} />
          <div className="pointer-events-none absolute top-0 bottom-0 right-0 bg-black/45" style={{ left: pct(last) }} />
          {active ? (
            <div className="pointer-events-none absolute top-0 bottom-0 border-x-2 border-white bg-white/20" style={{ left: pct(active.a), width: `calc(${pct(active.b)} - ${pct(active.a)})` }} />
          ) : null}
          {[...segs.map((s) => s.inicio_ms), last].map((ms, i) => (
            <div key={i} className="pointer-events-none absolute top-0 bottom-0 border-l border-dashed border-white/70" style={{ left: pct(ms) }} />
          ))}
          {cursor !== null ? <div className="pointer-events-none absolute top-0 bottom-0 w-0.5" style={{ left: pct(cursor), background: "var(--sound)" }} /> : null}
        </div>
        {/* franja de fonemas: un bloque por tramo, del ancho de su duración */}
        <div className="relative h-8 overflow-hidden rounded-b-md" style={{ background: "var(--line)" }}>
          {segs.map((s, i) => {
            const on = active?.i === i;
            return (
              <button
                key={i}
                type="button"
                disabled={!audio}
                onClick={() => playSeg(i)}
                title={`/${s.fonema}/ · ${fmt(s.inicio_ms)}–${fmt(s.fin_ms)} ms (${fmt(s.fin_ms - s.inicio_ms)} ms)`}
                aria-label={`Escuchar /${s.fonema}/`}
                className="absolute top-0 bottom-0 overflow-hidden border-r-2 font-[family-name:var(--font-ipa)] text-sm font-semibold"
                style={{
                  left: pct(s.inicio_ms),
                  width: `calc(${pct(s.fin_ms)} - ${pct(s.inicio_ms)})`,
                  borderColor: "var(--surface)",
                  background: on ? "var(--lexicon)" : i % 2 ? "#dfe3f6" : "#eef0fa",
                  color: on ? "white" : "#1a1c24",
                }}
              >
                {s.fonema}
              </button>
            );
          })}
        </div>
        <div className="relative h-4 text-[10px] text-muted tabular-nums">
          {ticks(total).map((t) => (
            <span key={t} className="absolute -translate-x-1/2" style={{ left: pct(t) }}>{t}</span>
          ))}
          <span className="absolute right-0">ms</span>
        </div>
      </div>
      <div className="flex flex-wrap items-center gap-2 text-sm">
        <button type="button" className="rounded-md border px-2.5 py-1" style={{ borderColor: "var(--line)" }} disabled={!audio} onClick={() => play(null, 0, total)}>
          ▶ Palabra
        </button>
        <button type="button" className="rounded-md border px-2.5 py-1" style={{ borderColor: "var(--line)" }} disabled={!audio} onClick={playInOrder}>
          ▶ Fonema por fonema
        </button>
        <span className="text-xs text-muted tabular-nums">{fmt(total)} ms</span>
      </div>
      <details className="text-xs">
        <summary className="cursor-pointer text-muted">Límites de cada fonema</summary>
        <table className="mt-1 w-full tabular-nums">
          <thead className="text-muted">
            <tr>
              <th className="text-left font-normal">fonema</th>
              <th className="text-right font-normal">inicio</th>
              <th className="text-right font-normal">fin</th>
              <th className="text-right font-normal">dura</th>
              <th />
            </tr>
          </thead>
          <tbody>
            {segs.map((s, i) => (
              <tr key={i} style={{ background: active?.i === i ? "color-mix(in srgb, var(--lexicon) 18%, transparent)" : undefined }}>
                <td className="font-[family-name:var(--font-ipa)] text-sm">/{s.fonema}/</td>
                <td className="text-right">{fmt(s.inicio_ms)}</td>
                <td className="text-right">{fmt(s.fin_ms)}</td>
                <td className="text-right">{fmt(s.fin_ms - s.inicio_ms)} ms</td>
                <td className="text-right">
                  <button type="button" className="px-1" disabled={!audio} onClick={() => playSeg(i)} aria-label={`Escuchar /${s.fonema}/`}>▶</button>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </details>
    </div>
  );
}

/** Cómo se obtuvieron los límites (paper §4.4), al lado de los audios que hay que revisar. */
function ComoSeSegmento() {
  return (
    <section className="space-y-3">
      <SectionTitle title="Cómo se segmentó" />
      <div className="grid gap-3 lg:grid-cols-3">
        <Card accent="#4a5bc4">
          <p className="font-semibold">Voces de Piper: límites de la síntesis</p>
          <ol className="mt-2 list-decimal space-y-1 pl-5 text-sm">
            <li>espeak-ng transcribe la palabra a IPA (por ejemplo «chico» → /tʃ i k o/) y Piper la sintetiza con 4 voces, cada vez con otra velocidad y otro ruido.</li>
            <li>El modelo de duraciones de Piper decide cuántas muestras de audio ocupa cada símbolo, y la síntesis devuelve esa lista junto con el audio.</li>
            <li>Los símbolos se agrupan en los fonemas del vocabulario (/tʃ/ son dos símbolos; el acento suma su duración al fonema siguiente). Eso da los límites, sin estimarlos.</li>
          </ol>
          <p className="mt-2 text-xs text-muted">Comprobación: un alineador independiente (wav2vec2) ubica esos límites a 16–26 ms en la mediana, lo mismo que se equivoca con audio de límites exactos.</p>
        </Card>
        <Card accent="#2f2e2b">
          <p className="font-semibold">Hablantes de MSWC: alineación forzada</p>
          <ol className="mt-2 list-decimal space-y-1 pl-5 text-sm">
            <li>Un reconocedor de fonemas (wav2vec2-xlsr-53, fonemas de espeak) da cada 20 ms la probabilidad de cada fonema.</li>
            <li>Como se sabe qué palabra es, se busca el recorrido más probable que pasa por sus fonemas en orden (alineación forzada CTC). Cada fonema va de su primer cuadro al del siguiente; el último se extiende 80 ms.</li>
            <li>El mismo reconocedor transcribe el clip libremente; si difiere de lo esperado en más de la mitad de los fonemas (PER &gt; 0,5) el clip se descarta.</li>
          </ol>
          <p className="mt-2 text-xs text-muted">Por eso los límites de MSWC caen en múltiplos de 20 ms. Se muestran dos clips por palabra: el mejor reconocido y uno al azar.</p>
        </Card>
        <Card accent="var(--lexicon)">
          <p className="font-semibold">Qué recibe el juez</p>
          <p className="mt-2 text-sm">Los límites marcan el núcleo de cada fonema. El corte de entrenamiento le agrega 20 ms a cada lado, para incluir la transición con los vecinos; si queda por debajo de 60 ms se completa con silencio. Lo oscurecido antes y después de la palabra es silencio, que el juez aprende como una clase más.</p>
          <p className="mt-2 text-sm">Para revisar un audio: escuchá la palabra, después cada <strong>tramo exacto</strong> (un fonema y sólo ese) y por último <strong>desde el inicio</strong>, que la arma fonema a fonema.</p>
        </Card>
      </div>
    </section>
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
