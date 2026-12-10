"use client";
// Una muestra de audio segmentada en fonemas: espectrograma de mel (el que ve el juez), límites,
// franja con un bloque por fonema y tabla de límites; cada fonema se escucha al tocarlo. Lo usan
// Datos › Segmentación en fonemas y el Recorrido. Los audios están en web/public/muestras/segmentacion/
// (scripts/publish_segmentation_samples.py).
import { useEffect, useRef, useState } from "react";
import { currentGeneration, cutRange, drawMel, logMel, parseWav, playRange, sleep } from "@/components/melspec";
import { Card, SectionTitle } from "@/components/ui";

export const BASE = "/muestras/segmentacion";

export type Seg = { fonema: string; inicio_ms: number; fin_ms: number };
export type Muestra = {
  archivo: string; fuente: "Piper" | "MSWC"; voz: string; rol: string; limites: string; duracion_ms: number;
  segmentos: Seg[]; eleccion?: string; per?: number; score?: number; variacion?: Record<string, number>;
};
const audioCache = new Map<string, Promise<{ samples: Float32Array; sr: number }>>();

export function loadAudio(file: string) {
  if (!audioCache.has(file))
    audioCache.set(file, fetch(`${BASE}/${file}`).then(async (r) => {
      if (!r.ok) throw new Error(`${r.status} ${file}`);
      return parseWav(await r.arrayBuffer());
    }));
  return audioCache.get(file)!;
}

export const fmt = (n: number, d = 0) => n.toLocaleString("es-AR", { minimumFractionDigits: d, maximumFractionDigits: d });

/** Qué se escucha al tocar un fonema. */
export type Modo = "tramo" | "corte" | "hasta";
export const MODOS: { id: Modo; label: string; help: string }[] = [
  { id: "tramo", label: "Tramo exacto", help: "sólo lo que hay entre sus dos límites: sirve para comprobar que el límite cae donde termina un sonido y empieza el siguiente" },
  { id: "corte", label: "Corte del juez", help: "el tramo con 20 ms de margen a cada lado, que es lo que recibe el juez de fonemas al entrenar" },
  { id: "hasta", label: "Desde el inicio", help: "la palabra desde el principio hasta el final de ese fonema: se oye la palabra crecer fonema a fonema" },
];

export function rangeFor(m: Muestra, i: number, modo: Modo): [number, number] {
  const s = m.segmentos[i];
  if (modo === "tramo") return [s.inicio_ms, s.fin_ms];
  if (modo === "corte") return cutRange(s.inicio_ms, s.fin_ms, m.duracion_ms);
  return [0, s.fin_ms];
}

/** Marcas de la escala de tiempo: cada 100 ms (cada 200 si el audio es largo). */
export function ticks(total: number) {
  const step = total > 1200 ? 200 : 100;
  return Array.from({ length: Math.floor(total / step) + 1 }, (_, i) => i * step).filter((t) => t < total - step * 0.6);
}

/** Una muestra: espectrograma con los límites, una franja con un bloque por fonema (cada uno se
 *  escucha al tocarlo) y la tabla de límites. */
export function SampleView({ m, modo }: { m: Muestra; modo: Modo }) {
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
export function ComoSeSegmento() {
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

