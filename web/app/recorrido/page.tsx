"use client";
// Recorrido: el trabajo resumido de principio a fin para presentarlo (por ejemplo, al tutor), en el
// orden en que se entiende: la pregunta, el modelo, las palabras, las letras, las reglas, el audio,
// los entrenamientos y el resultado central. Funciona sin API y sin data/: todo lo que muestra está
// en el repositorio, en web/public/recorrido/ (scripts/publish_recorrido.py, desde la corrida
// citable EXP-002), en web/public/muestras/segmentacion/ y en las figuras del paquete de la corrida.
import Link from "next/link";
import { useEffect, useState } from "react";
import { Loading, useAppData } from "@/components/AppData";
import type { Json } from "@/components/api";
import { LangTabs } from "@/components/Piper";
import { MODOS, SampleView, type Modo, type Muestra } from "@/components/SegmentSample";

const BASE = "/recorrido";
const FIG = "/paquete/EXP-002/experiments/figuras";
const COND = { oraculo: "#d9622b", regla: "#4a5bc4", lectura: "#1f8a70" } as const;
const COND_NAME = { oraculo: "Oráculo", regla: "Regla", lectura: "Lectura" } as const;
const FONT_NAME: Record<string, string> = {
  helvetica: "Helvetica", times: "Times", avantgarde: "Avant Garde", palatino: "Palatino", noto_sans: "Noto Sans", noto_serif: "Noto Serif",
};

type Regla = { letra: string; cp: string; regla: string[]; p: number; n: number; sonidos: { fonemas: string; n: number; p: number }[] };
type Ejemplo = { palabra: string; fonemas: string[]; por_regla: string[]; distancia: number; alineacion: { letra: string; fonemas: string[] }[]; oraculo: number; lectura: number };
type Idioma = {
  opacidad: { hpg: number; ic: [number, number]; hgp: number; techo: number; letras_mudas_pct: number; igual_largo_pct: number };
  reglas: Regla[];
  lectura_por_regla: { palabras_exactas_pct: number; distancia_media: number };
  juez_palabras: { kappa: number; mswc: number; piper: number; clases: number; n_train: number };
  juez_fonemas: { kappa: number; balanceada: number; n_train: number };
  tinyeyes: { letras_bien: number; imagenes: number; mse: number };
  tinyreader: { exactitud: Record<string, { media: number; de: number }>; efecto: { valor: number; ic95: [number, number] }; curvas_validacion: Record<string, number[]> };
  ejemplos: { exactas: Ejemplo[]; reparadas: Ejemplo[]; perdidas: Ejemplo[] };
  audio: { palabra: string; fonemas: string[]; muestras: Muestra[] }[];
};
type Datos = {
  corrida: string; fuentes: { particion: string; fuente: string }[]; idiomas: Record<string, Idioma>;
  contrastes: Record<string, { valor: number; ic95: [number, number] }>; glmm_lrt?: { chi2: number; df: number; p: number };
};

const LANGS = ["es", "fr", "en"];
const num = (x: number, d = 1) => x.toLocaleString("es-AR", { minimumFractionDigits: d, maximumFractionDigits: d });
const pts = (x: number, d = 1) => `${x > 0 ? "+" : x < 0 ? "−" : ""}${num(Math.abs(100 * x), d)}`;
const pc = (x: number, d = 1) => `${num(100 * x, d)} %`;
const SUP: Record<string, string> = { "-": "⁻", 0: "⁰", 1: "¹", 2: "²", 3: "³", 4: "⁴", 5: "⁵", 6: "⁶", 7: "⁷", 8: "⁸", 9: "⁹" };
/** 1,0 · 10⁻⁸ */
const sci = (x: number) => {
  const [m, e] = x.toExponential(1).split("e");
  return `${m.replace(".", ",")} · 10${String(Number(e)).split("").map((c) => SUP[c] ?? c).join("")}`;
};

let dataPromise: Promise<Datos> | null = null;

function useLangColor() {
  const { meta } = useAppData();
  return (l: string) => (meta?.languages ?? []).find((x: Json) => x.code === l)?.color ?? "var(--fg)";
}

/** Un paso del recorrido: número, título y una línea que dice qué se ve. */
function Step({ n, id, title, lead, children }: { n: number; id: string; title: string; lead?: React.ReactNode; children: React.ReactNode }) {
  return (
    <section id={id} className="scroll-mt-28 space-y-4 border-t pt-8" style={{ borderColor: "var(--line)" }}>
      <div className="flex items-baseline gap-3">
        <span className="font-[family-name:var(--font-montserrat)] text-3xl font-bold tabular-nums" style={{ color: "var(--sound)" }}>{n}</span>
        <div>
          <h2 className="font-[family-name:var(--font-montserrat)] text-2xl font-bold tracking-tight">{title}</h2>
          {lead ? <div className="mt-1 max-w-3xl text-[15px] text-muted">{lead}</div> : null}
        </div>
      </div>
      {children}
    </section>
  );
}

function Box({ children, accent, className = "" }: { children: React.ReactNode; accent?: string; className?: string }) {
  return (
    <div className={`card p-4 ${accent ? "border-l-4" : ""} ${className}`} style={accent ? { borderLeftColor: accent } : undefined}>
      {children}
    </div>
  );
}

/** Figura del paper (fondo blanco también en modo oscuro: está dibujada para papel). */
function Figure({ src, alt, caption }: { src: string; alt: string; caption?: React.ReactNode }) {
  return (
    <figure className="space-y-2">
      <div className="overflow-hidden rounded-lg bg-white p-2 ring-1 ring-black/5">
        {/* eslint-disable-next-line @next/next/no-img-element */}
        <img src={src} alt={alt} className="mx-auto block h-auto w-full max-w-4xl" />
      </div>
      {caption ? <figcaption className="max-w-4xl text-xs text-muted">{caption}</figcaption> : null}
    </figure>
  );
}

function Letter({ font, cp, size = 48, label }: { font: string; cp: string; size?: number; label?: string }) {
  return (
    // eslint-disable-next-line @next/next/no-img-element
    <img src={`${BASE}/letras/${font}/${cp}.png`} alt={label ?? ""} width={size} height={size} className="rounded bg-white ring-1 ring-black/10" style={{ imageRendering: "auto" }} />
  );
}

const ipa = "font-[family-name:var(--font-ipa)]";

/** Letras → fonemas reales y → lectura por regla, como columnas. */
function WordAlign({ e, reglas }: { e: Ejemplo; reglas: Map<string, Regla> }) {
  return (
    <table className={`${ipa} text-center`}>
      <tbody>
        <tr>
          <th className="pr-2 text-left text-[11px] font-normal text-muted">letra</th>
          {e.alineacion.map((a, i) => <td key={i} className="px-1 text-lg font-semibold">{a.letra}</td>)}
        </tr>
        <tr>
          <th className="pr-2 text-left text-[11px] font-normal text-muted">suena</th>
          {e.alineacion.map((a, i) => <td key={i} className="px-1" style={{ color: "var(--lexicon)" }}>{a.fonemas.join(" ")}</td>)}
        </tr>
        <tr>
          <th className="pr-2 text-left text-[11px] font-normal text-muted">regla</th>
          {e.alineacion.map((a, i) => {
            const r = reglas.get(a.letra)?.regla.join(" ") ?? "?";
            const ok = r === a.fonemas.join(" ");
            return (
              <td key={i} className="px-1">
                <span className="rounded px-1" style={{ background: ok ? "#e3f4ec" : "#fbe4e3", color: "#1a1c24" }}>{r}</span>
              </td>
            );
          })}
        </tr>
      </tbody>
    </table>
  );
}

/** Índice fijo de los pasos. */
const STEPS = [
  ["pregunta", "La pregunta"],
  ["modelo", "El modelo"],
  ["palabras", "Las palabras"],
  ["grafemas", "Los grafemas"],
  ["reglas", "Reglas por letra"],
  ["audio", "El audio"],
  ["segmentacion", "Fonema por fonema"],
  ["entrenamiento", "Entrenamiento"],
  ["resultado", "Resultado central"],
  ["ejemplos", "Palabras leídas"],
  ["conclusion", "Qué se sostiene"],
] as const;

export default function RecorridoPage() {
  const color = useLangColor();
  const [d, setD] = useState<Datos | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [lang, setLang] = useState("es");
  const [letter, setLetter] = useState<string>("a");
  const [wi, setWi] = useState(0);
  const [modo, setModo] = useState<Modo>("tramo");
  useEffect(() => {
    dataPromise ??= fetch(`${BASE}/datos.json`).then((r) => {
      if (!r.ok) throw new Error(`${r.status}`);
      return r.json();
    });
    dataPromise.then(setD, (e) => setErr(String(e)));
  }, []);
  if (err) return <p className="text-sm">No se encontraron los datos del recorrido ({err}). Se generan con <code>scripts/publish_recorrido.py</code>.</p>;
  if (!d) return <Loading />;
  const L = d.idiomas[lang];
  const reglas = new Map(L.reglas.map((r) => [r.letra, r]));
  const cur = reglas.get(letter) ?? L.reglas[0];
  const word = L.audio[Math.min(wi, L.audio.length - 1)];
  const langName = (l: string) => ({ es: "Español", fr: "Francés", en: "Inglés" })[l] ?? l;
  const pick = (l: string) => {
    setLang(l);
    setWi(0);
    if (!d.idiomas[l].reglas.some((r) => r.letra === letter)) setLetter("a");
  };
  const langBar = (
    <div className="flex flex-wrap items-center gap-3">
      <LangTabs value={lang} onChange={pick} />
      <span className="text-xs text-muted">El idioma elegido vale para todo el recorrido.</span>
    </div>
  );

  return (
    <div className="grid gap-10 lg:grid-cols-[11rem_1fr]">
      <nav aria-label="Pasos del recorrido" className="hidden lg:block">
        <ol className="sticky top-28 space-y-1 text-sm">
          {STEPS.map(([id, label], i) => (
            <li key={id}>
              <a href={`#${id}`} className="flex gap-2 rounded px-1 py-0.5 hover:bg-[var(--surface)]">
                <span className="w-4 text-right tabular-nums text-muted">{i + 1}</span>
                <span>{label}</span>
              </a>
            </li>
          ))}
        </ol>
      </nav>

      <div className="min-w-0 space-y-10">
        <header className="space-y-3">
          <p className="text-xs font-semibold uppercase tracking-wider" style={{ color: "var(--sound)" }}>Recorrido · corrida {d.corrida}</p>
          <h1 className="font-[family-name:var(--font-montserrat)] text-3xl font-bold tracking-tight sm:text-4xl">
            Cómo cambia aprender a leer según la ortografía
          </h1>
          <p className="max-w-3xl text-[15px]">
            Un modelo computacional de la lectura por mediación fonológica: pasar cada letra a un sonido y unir esos sonidos en una palabra que ya se conoce de oído. Se compara español, francés e inglés, del más transparente al más opaco.
          </p>
          <p className="text-sm text-muted">
            Daniel Zangrando Lariccia · Tutor: Juan Carlos Valle Lisboa (Facultad de Ciencias) · Con la colaboración de Martín Dutra
          </p>
        </header>

        {/* 1 */}
        <Step n={1} id="pregunta" title="La pregunta y la respuesta corta"
          lead="Si leer es pasar letras a sonidos y unirlos, una ortografía opaca debería costar más: la serie de sonidos que sale de leer letra por letra queda más lejos de la palabra real y hay que repararla. ¿Cuánto más?">
          <div className="grid gap-3 sm:grid-cols-3">
            {LANGS.map((l) => {
              const e = d.idiomas[l].tinyreader.efecto;
              return (
                <Box key={l} accent={color(l)}>
                  <p className="text-sm font-semibold" style={{ color: color(l) }}>{langName(l)}</p>
                  <p className="mt-1 font-[family-name:var(--font-montserrat)] text-4xl font-bold tabular-nums">{pts(e.valor)} <span className="text-base font-semibold text-muted">puntos</span></p>
                  <p className="text-xs text-muted tabular-nums">IC 95 % [{pts(e.ic95[0])}; {pts(e.ic95[1])}]</p>
                  <p className="mt-2 text-sm">opacidad H(P|G) = <strong>{num(d.idiomas[l].opacidad.hpg, 3)}</strong> bits</p>
                </Box>
              );
            })}
          </div>
          <p className="max-w-3xl text-sm">
            Cuánto pierde el modelo al leer las 200 palabras de prueba por su ortografía, comparado con recibir los sonidos correctos (lectura − oráculo). El español no pierde nada; el francés y el inglés pierden {pts(-d.idiomas.fr.tinyreader.efecto.valor, 0).replace("+", "")} y {pts(-d.idiomas.en.tinyreader.efecto.valor, 0).replace("+", "")} puntos, en el orden de su opacidad
            {d.glmm_lrt ? <> (interacción idioma × condición en el modelo mixto: χ²({d.glmm_lrt.df}) = {num(d.glmm_lrt.chi2, 1)}, p = {sci(d.glmm_lrt.p)})</> : null}.
          </p>
        </Step>

        {/* 2 */}
        <Step n={2} id="modelo" title="El modelo: cuatro redes en tres pasos"
          lead="Primero se aprende el lenguaje oral; después, qué sonido tiene cada letra; por último, a unir los sonidos de una palabra escrita hasta reconocerla. Naranja: vía auditiva. Azul: vía visual. Verde: lectura.">
          <Figure src={`${BASE}/modelo.svg`} alt="Esquema de los tres pasos del modelo" />
          <div className="grid gap-3 md:grid-cols-2">
            <Box accent="var(--sound)">
              <p className="font-semibold">Paso 1 · Los jueces (TinyEars): el oído</p>
              <p className="mt-1 text-sm">Dos redes que escuchan: una reconoce fonemas sueltos y otra palabras enteras (1200 por idioma). Reciben el espectrograma de mel (80 bandas, como la membrana basilar separa frecuencias), pasan por 3 convoluciones y un Transformer de 2 capas. Se entrenan con habla y se congelan: son el lenguaje oral que el niño ya tiene antes de leer. Su espacio interno, la «imagen auditiva», es el blanco de los pasos siguientes.</p>
              <p className="mt-2 text-xs text-muted">1,9 M y 2,2 M parámetros · entropía cruzada · AdamW</p>
            </Box>
            <Box accent="var(--ink)">
              <p className="font-semibold">Paso 2 · TinyEyes: de la letra al sonido</p>
              <p className="mt-1 text-sm">Una red convolucional que mira la imagen de una letra (64 × 64) e imagina el sonido que esa letra tiene por regla: produce la imagen auditiva de ese fonema, la misma que usaría el juez de fonemas.</p>
              <p className="mt-2 text-xs text-muted">4 bloques convolucionales · 0,8 M parámetros · error al centroide del fonema + juez de fonemas</p>
            </Box>
            <Box accent="var(--lexicon)">
              <p className="font-semibold">Paso 3 · TinyReader: unir los sonidos</p>
              <p className="mt-1 text-sm">Recibe, en orden, los sonidos imaginados para cada letra de una palabra escrita y aprende a imaginar la palabra entera, de modo que el juez de palabras la reconozca. Es el análogo de la síntesis fonémica, y donde la ortografía pesa: si la regla no da el sonido real, tiene que reparar.</p>
              <p className="mt-2 text-xs text-muted">LSTM bidireccional de 2 capas · 2,8 M parámetros · 150 épocas · 5 semillas por idioma y condición</p>
            </Box>
            <Box>
              <p className="font-semibold">Por qué mel y convoluciones</p>
              <p className="mt-1 text-sm">La cóclea separa el sonido por frecuencia a lo largo de la membrana basilar (tonotopía), con más resolución en las bajas: la escala de mel imita esa distribución. Una convolución aplica el mismo detector en todo el espectrograma, como las células ciliadas vecinas responden a bandas vecinas.</p>
              <div className="mt-2 rounded bg-white p-1"><img src={`${BASE}/via_auditiva.svg`} alt="Analogía entre TinyEars y la vía auditiva" className="w-full" /></div>
            </Box>
          </div>
        </Step>

        {/* 3 */}
        <Step n={3} id="palabras" title="Las palabras y la opacidad de cada idioma"
          lead="1200 palabras por idioma, igualadas en número de fonemas y en frecuencia: 800 para entrenar, 200 para validar y 200 de prueba que el lector nunca vio escritas. La opacidad se midió y se prerregistró antes de entrenar.">
          <Figure src={`${FIG}/opacidad.svg`} alt="Opacidad de los tres idiomas" caption="H(P|G): cuánta incertidumbre queda sobre el sonido una vez vista la letra (0 = cada letra suena siempre igual)." />
          <div className="overflow-x-auto">
            <table className="w-full max-w-3xl text-sm tabular-nums">
              <thead className="text-left text-xs text-muted">
                <tr><th className="py-1 font-normal">Idioma</th><th className="font-normal">H(P|G) [IC 95 %]</th><th className="font-normal">Letras mudas</th><th className="font-normal">Palabras con tantas letras como fonemas</th><th className="font-normal">Palabras exactas leyendo por regla</th></tr>
              </thead>
              <tbody>
                {LANGS.map((l) => {
                  const o = d.idiomas[l].opacidad;
                  return (
                    <tr key={l} className="border-t" style={{ borderColor: "var(--line)" }}>
                      <td className="py-1.5 font-semibold" style={{ color: color(l) }}>{langName(l)}</td>
                      <td>{num(o.hpg, 3)} [{num(o.ic[0], 3)}; {num(o.ic[1], 3)}]</td>
                      <td>{num(o.letras_mudas_pct)} %</td>
                      <td>{num(o.igual_largo_pct)} %</td>
                      <td>{num(d.idiomas[l].lectura_por_regla.palabras_exactas_pct)} %</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </Step>

        {/* 4 */}
        <Step n={4} id="grafemas" title="Los grafemas: lo que ve TinyEyes"
          lead="Cada letra se dibuja como imagen de 64 × 64 en muchas fuentes, tamaños, giros y ruido. TinyEyes se entrena con 8 diseños de fuente y se prueba con 2 que nunca vio, para que aprenda la letra y no el dibujo.">
          {langBar}
          <Box>
            <p className="mb-2 text-sm text-muted">Tocá una letra del alfabeto:</p>
            <div className="flex flex-wrap gap-1.5">
              {L.reglas.map((r) => (
                <button key={r.letra} type="button" onClick={() => setLetter(r.letra)} aria-label={`Letra ${r.letra}`} aria-pressed={r.letra === cur.letra}
                  className="rounded-md p-0.5" style={{ outline: r.letra === cur.letra ? `2px solid ${color(lang)}` : "none" }}>
                  <Letter font="helvetica" cp={r.cp} size={40} label={r.letra} />
                </button>
              ))}
            </div>
            <div className="mt-5 flex flex-wrap items-end gap-4">
              {d.fuentes.map((f) => (
                <div key={f.fuente} className="text-center">
                  <Letter font={f.fuente} cp={cur.cp} size={84} label={`${cur.letra} en ${FONT_NAME[f.fuente]}`} />
                  <p className="mt-1 text-xs">{FONT_NAME[f.fuente]}</p>
                  <p className="text-[10px]" style={{ color: f.particion === "test" ? "var(--sound)" : "var(--muted)" }}>{f.particion === "test" ? "prueba: nunca vista" : "entrenamiento"}</p>
                </div>
              ))}
              <div className="ml-2 self-center">
                <p className="text-sm">«<strong>{cur.letra}</strong>» → TinyEyes imagina <span className={`${ipa} text-lg font-semibold`} style={{ color: "var(--lexicon)" }}>/{cur.regla.join(" ")}/</span></p>
                <p className="text-xs text-muted">su sonido por regla en {langName(lang).toLowerCase()} (paso 5)</p>
              </div>
            </div>
          </Box>
          <p className="text-sm">En las fuentes nunca vistas, TinyEyes imagina el sonido correcto en el {pc(L.tinyeyes.letras_bien)} de las {L.tinyeyes.imagenes} imágenes de prueba en {langName(lang).toLowerCase()}. El paso visual funciona casi perfecto en los tres idiomas: la diferencia entre idiomas no viene de ahí.</p>
        </Step>

        {/* 5 */}
        <Step n={5} id="reglas" title="Reglas por letra: el sonido que se lee letra por letra"
          lead={<>Un lector que todavía no conoce la palabra sólo puede leerla letra por letra. La <strong>regla</strong> de una letra es el sonido que esa letra tiene más veces en las palabras de entrenamiento. Es lo que TinyEyes aprende a imaginar, y lo que TinyReader recibe.</>}>
          <div className="grid gap-3 md:grid-cols-3">
            <Box>
              <p className="text-sm font-semibold">1 · Alinear letras y sonidos</p>
              <p className="mt-1 text-sm">Cada palabra se transcribe a fonemas (espeak-ng) y un algoritmo EM decide qué letra produce qué sonido: cada letra da 0 («∅», muda), 1 o 2 fonemas. Por ejemplo, «chico» → c:tʃ · h:∅ · i:i · c:k · o:o.</p>
            </Box>
            <Box>
              <p className="text-sm font-semibold">2 · Contar</p>
              <p className="mt-1 text-sm">Sobre las 800 palabras de entrenamiento se cuenta cuántas veces suena cada letra de cada manera. La más frecuente es su regla, y su porcentaje dice qué tan confiable es: 100 % es una letra que suena siempre igual.</p>
            </Box>
            <Box>
              <p className="text-sm font-semibold">3 · Leer por regla</p>
              <p className="mt-1 text-sm">Leer una palabra por regla es reemplazar cada letra por su regla. En español sale la palabra exacta el {num(d.idiomas.es.lectura_por_regla.palabras_exactas_pct, 0)} % de las veces; en francés el {num(d.idiomas.fr.lectura_por_regla.palabras_exactas_pct, 0)} % y en inglés el {num(d.idiomas.en.lectura_por_regla.palabras_exactas_pct, 0)} %. El resto hay que repararlo.</p>
            </Box>
          </div>
          {langBar}
          <div className="overflow-x-auto">
            <table className="w-full min-w-[36rem] text-sm">
              <thead className="text-left text-xs text-muted">
                <tr>
                  <th className="py-1 font-normal">Letra</th>
                  <th className="font-normal">Regla</th>
                  <th className="w-40 font-normal">Qué tan seguido suena así</th>
                  <th className="font-normal">Cómo suena en las palabras de entrenamiento</th>
                </tr>
              </thead>
              <tbody>
                {L.reglas.map((r) => (
                  <tr key={r.letra} className="border-t align-middle" style={{ borderColor: "var(--line)" }}>
                    <td className="py-1"><Letter font="helvetica" cp={r.cp} size={32} label={r.letra} /></td>
                    <td className={`${ipa} text-base font-semibold`} style={{ color: "var(--lexicon)" }}>/{r.regla.join(" ")}/</td>
                    <td>
                      <div className="flex items-center gap-2">
                        <div className="h-2 w-24 overflow-hidden rounded-full" style={{ background: "var(--line)" }}>
                          <div className="h-full rounded-full" style={{ width: `${100 * r.p}%`, background: r.p >= 0.9 ? "var(--lexicon)" : r.p >= 0.6 ? "#4a5bc4" : "var(--sound)" }} />
                        </div>
                        <span className="tabular-nums">{num(100 * r.p, 0)} %</span>
                      </div>
                    </td>
                    <td className={`${ipa}`}>
                      {r.sonidos.map((s, i) => (
                        <span key={i} className="mr-2 whitespace-nowrap">
                          /{s.fonemas}/ <span className="font-sans text-xs text-muted tabular-nums">{num(100 * s.p, 0)} %</span>
                        </span>
                      ))}
                      <span className="font-sans text-xs text-muted">({r.n} veces)</span>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <Box>
            <p className="text-sm font-semibold">Ejemplos: la palabra real (fila «suena») contra la lectura por regla (verde si coincide, rojo si hay que reparar)</p>
            <div className="mt-3 flex flex-wrap gap-x-8 gap-y-4">
              {[...L.ejemplos.exactas.slice(0, 1), ...L.ejemplos.reparadas.slice(0, 3)].map((e) => (
                <div key={e.palabra}>
                  <p className="mb-1 text-sm"><strong>{e.palabra}</strong> <span className="text-xs text-muted">· distancia de reparación {e.distancia}</span></p>
                  <WordAlign e={e} reglas={reglas} />
                </div>
              ))}
            </div>
          </Box>
          <p className="text-xs text-muted">Detalle completo, con todas las palabras: <Link className="underline" href="/datos/reglas/">Datos › Reglas por letra</Link>.</p>
        </Step>

        {/* 6 */}
        <Step n={6} id="audio" title="El audio: voces sintéticas y hablantes reales"
          lead="Los jueces aprenden a escuchar con dos fuentes de habla. Las dos son necesarias: la sintética da los límites exactos de cada fonema; la real, la variabilidad del habla de verdad.">
          <div className="grid gap-3 md:grid-cols-2">
            <Box accent="#4a5bc4">
              <p className="font-semibold">¿Qué es Piper?</p>
              <p className="mt-1 text-sm">
                Piper es un sintetizador de voz (texto a habla) libre, que corre en la propia computadora. Usa redes neuronales (el modelo VITS) entrenadas con la voz de una persona real, y hay voces para cada idioma. Acá no recibe texto sino directamente los fonemas de la palabra (transcritos con espeak-ng), así pronuncia exactamente la transcripción del vocabulario.
              </p>
              <p className="mt-2 text-sm">
                Además del audio, Piper devuelve cuánto dura cada fonema: por eso se saben los límites sin estimarlos. Por idioma se usan 4 voces: 2 para entrenar y 2 nuevas para probar. Cada palabra se sintetiza varias veces cambiando la velocidad y el ruido, para que no sean idénticas.
              </p>
            </Box>
            <Box accent="#2f2e2b">
              <p className="font-semibold">MSWC: hablantes reales</p>
              <p className="mt-1 text-sm">
                El Multilingual Spoken Words Corpus son clips de 1 segundo de palabras sueltas recortadas de Common Voice, grabadas por miles de voluntarios con sus propios micrófonos. Se usan unos 6400 hablantes por idioma para entrenar y otros, distintos, para probar.
              </p>
              <p className="mt-2 text-sm">
                De un clip sólo se sabe qué palabra dice; los límites de sus fonemas se estiman con un reconocedor de fonemas (wav2vec2) por alineación forzada, y se descartan los clips mal reconocidos.
              </p>
            </Box>
          </div>
          <p className="text-sm">
            Cada juez de palabras entrena con {L.juez_palabras.n_train.toLocaleString("es-AR")} clips por idioma (Piper y MSWC). El de fonemas, con unos {Math.round(L.juez_fonemas.n_train / 1000)} mil cortes de fonema.
          </p>
        </Step>

        {/* 7 */}
        <Step n={7} id="segmentacion" title="Fonema por fonema: cómo se cortó cada palabra"
          lead="El juez de fonemas aprende de fonemas sueltos, así que cada palabra se corta en sus fonemas. Acá se puede escuchar cada corte para comprobar que quedó bien: tocá un bloque de la franja de abajo del espectrograma.">
          {langBar}
          <div className="flex flex-wrap gap-1.5">
            {L.audio.map((w, i) => (
              <button key={w.palabra} type="button" onClick={() => setWi(i)} className="rounded-full border px-3 py-1 text-sm"
                style={{ borderColor: i === wi ? color(lang) : "var(--line)", background: i === wi ? color(lang) : "transparent", color: i === wi ? "white" : undefined }}>
                {w.palabra} <span className={`${ipa} text-xs opacity-80`}>/{w.fonemas.join(" ")}/</span>
              </button>
            ))}
          </div>
          <div className="flex flex-wrap items-center gap-2 text-sm">
            <span className="text-muted">Al tocar un fonema se escucha:</span>
            {MODOS.map((x) => (
              <button key={x.id} type="button" aria-pressed={modo === x.id} onClick={() => setModo(x.id)} title={x.help} className="rounded-full border px-3 py-1"
                style={{ borderColor: modo === x.id ? "var(--lexicon)" : "var(--line)", background: modo === x.id ? "var(--lexicon)" : "transparent", color: modo === x.id ? "white" : undefined }}>
                {x.label}
              </button>
            ))}
          </div>
          <p className="text-xs text-muted">{MODOS.find((x) => x.id === modo)!.help}.</p>
          <div className="grid gap-3 xl:grid-cols-2">
            {word.muestras.map((m) => <SampleView key={m.archivo} m={m} modo={modo} />)}
          </div>
          <p className="text-xs text-muted">Arriba, cuatro voces de Piper (dos de entrenamiento y dos de prueba); abajo, dos hablantes de MSWC. 40 palabras por idioma en <Link className="underline" href="/datos/segmentacion/">Datos › Segmentación en fonemas</Link>.</p>
        </Step>

        {/* 8 */}
        <Step n={8} id="entrenamiento" title="Cómo fue el entrenamiento"
          lead="Cada paso se entrena por separado, con datos de prueba que nunca vio: voces y hablantes nuevos para los jueces, fuentes nuevas para TinyEyes y palabras nuevas para TinyReader.">
          <div className="overflow-x-auto">
            <table className="w-full max-w-4xl text-sm tabular-nums">
              <thead className="text-left text-xs text-muted">
                <tr><th className="py-1 font-normal">En la prueba</th>{LANGS.map((l) => <th key={l} className="pr-4 text-right font-semibold" style={{ color: color(l) }}>{langName(l)}</th>)}</tr>
              </thead>
              <tbody>
                {[
                  ["Juez de palabras: hablantes nuevos de MSWC (entre 1200 palabras)", (x: Idioma) => pc(x.juez_palabras.mswc)],
                  ["Juez de palabras: voces de Piper nuevas", (x: Idioma) => pc(x.juez_palabras.piper)],
                  ["Juez de fonemas: acuerdo κ (más allá del azar)", (x: Idioma) => num(x.juez_fonemas.kappa, 2)],
                  ["TinyEyes: letras de fuentes nunca vistas", (x: Idioma) => pc(x.tinyeyes.letras_bien)],
                  ["TinyReader con los sonidos correctos (oráculo)", (x: Idioma) => pc(x.tinyreader.exactitud.oraculo.media)],
                  ["TinyReader leyendo (TinyEyes, letra por letra)", (x: Idioma) => pc(x.tinyreader.exactitud.lectura.media)],
                ].map(([label, f]) => (
                  <tr key={label as string} className="border-t" style={{ borderColor: "var(--line)" }}>
                    <td className="py-1.5 pr-3">{label as string}</td>
                    {LANGS.map((l) => <td key={l} className="pr-4 text-right">{(f as (x: Idioma) => string)(d.idiomas[l])}</td>)}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="max-w-3xl text-sm">
            Los jueces reconocen bien a hablantes reales que nunca oyeron (80–86 % entre 1200 palabras; el azar es 0,08 %). TinyEyes no se equivoca casi nunca. Con los sonidos correctos, TinyReader lee el 95 % de las palabras nuevas en los tres idiomas: la fonología de los tres es igual de aprendible. Lo que cambia es leer.
          </p>
          <Figure src={`${FIG}/curvas.svg`} alt="Curvas de aprendizaje de TinyReader en los tres idiomas"
            caption="Las tres condiciones llegan a su meseta hacia la época 20 en los tres idiomas: la opacidad no hace el aprendizaje más lento, sino que baja la altura a la que llega." />
        </Step>

        {/* 9 */}
        <Step n={9} id="resultado" title="El resultado central"
          lead="TinyReader se entrena en tres condiciones que sólo cambian lo que recibe por cada letra. La diferencia entre leer y el oráculo es el costo de la ortografía, separado de la dificultad propia de cada idioma.">
          <div className="grid gap-3 md:grid-cols-3">
            {(["oraculo", "regla", "lectura"] as const).map((c) => (
              <Box key={c} accent={COND[c]}>
                <p className="font-semibold" style={{ color: COND[c] }}>{COND_NAME[c]}</p>
                <p className="mt-1 text-sm">
                  {c === "oraculo" ? "Recibe los sonidos reales de la palabra: lo que tendría que salir de leer. Mide la dificultad sin ortografía (control)."
                    : c === "regla" ? "Recibe el sonido por regla de cada letra, perfecto. Es leer letra por letra sin errores de visión."
                      : "Recibe lo que TinyEyes imagina al ver cada letra, en una fuente distinta cada vez. Es la lectura del modelo: la hipótesis."}
                </p>
                <div className="mt-2 flex gap-3 text-sm tabular-nums">
                  {LANGS.map((l) => (
                    <span key={l}><span style={{ color: color(l) }}>{l}</span> {pc(d.idiomas[l].tinyreader.exactitud[c].media)}</span>
                  ))}
                </div>
              </Box>
            ))}
          </div>
          <Figure src={`${FIG}/resultado.svg`} alt="Exactitud de TinyReader por idioma y condición"
            caption="Exactitud en las 200 palabras de prueba (5 semillas). Con los sonidos correctos los tres idiomas leen igual; leyendo letra por letra, el francés y el inglés caen y el español no." />
          <div className="overflow-x-auto">
            <table className="w-full max-w-3xl text-sm tabular-nums">
              <thead className="text-left text-xs text-muted"><tr><th className="py-1 font-normal">Contraste (lectura − oráculo)</th><th className="font-normal">Puntos [IC 95 %]</th></tr></thead>
              <tbody>
                {LANGS.map((l) => {
                  const e = d.idiomas[l].tinyreader.efecto;
                  return <tr key={l} className="border-t" style={{ borderColor: "var(--line)" }}><td className="py-1.5" style={{ color: color(l) }}>{langName(l)}</td><td>{pts(e.valor)} [{pts(e.ic95[0])}; {pts(e.ic95[1])}]</td></tr>;
                })}
                {[["fr_menos_es", "Francés − español"], ["en_menos_es", "Inglés − español"], ["en_menos_fr", "Inglés − francés"]].map(([k, label]) => {
                  const c = d.contrastes[k];
                  return c ? <tr key={k} className="border-t" style={{ borderColor: "var(--line)" }}><td className="py-1.5">{label}</td><td>{pts(c.valor)} [{pts(c.ic95[0])}; {pts(c.ic95[1])}]</td></tr> : null;
                })}
              </tbody>
            </table>
          </div>
          <p className="max-w-3xl text-sm">
            Intervalos por bootstrap jerárquico sobre semillas y palabras. Las pérdidas del francés y el inglés son claras (p &lt; 0,001 con corrección de Holm) y se mantienen con un juez independiente que no participó del entrenamiento y con las covariables de cada palabra controladas en un modelo mixto. La diferencia entre francés e inglés va en la dirección esperada pero no resiste la corrección por comparaciones múltiples.
          </p>
        </Step>

        {/* 10 */}
        <Step n={10} id="ejemplos" title="Palabras que el modelo leyó"
          lead={`Palabras de prueba que TinyReader nunca vio escritas, en ${langName(lang).toLowerCase()}. Para cada una: cómo suena, cómo se lee por regla y qué porcentaje de las 5 semillas la leyó bien con los sonidos correctos y leyendo.`}>
          {langBar}
          <div className="grid gap-3 lg:grid-cols-2">
            <Box accent="var(--lexicon)">
              <p className="font-semibold">Bien leídas aunque había que reparar</p>
              <div className="mt-3 space-y-4">
                {L.ejemplos.reparadas.map((e) => <Example key={e.palabra} e={e} reglas={reglas} />)}
              </div>
            </Box>
            <Box accent="var(--sound)">
              <p className="font-semibold">Las que pierde la ortografía</p>
              <p className="text-xs text-muted">Con los sonidos correctos las lee; leyendo letra por letra, no.</p>
              <div className="mt-3 space-y-4">
                {L.ejemplos.perdidas.length ? L.ejemplos.perdidas.map((e) => <Example key={e.palabra} e={e} reglas={reglas} />)
                  : <p className="text-sm">En español no hay ninguna: toda palabra que el modelo lee con los sonidos correctos también la lee letra por letra.</p>}
              </div>
            </Box>
          </div>
        </Step>

        {/* 11 */}
        <Step n={11} id="conclusion" title="Qué se sostiene y qué no">
          <div className="grid gap-3 md:grid-cols-2">
            <Box accent="var(--lexicon)">
              <p className="font-semibold">Se sostiene</p>
              <ul className="mt-2 list-disc space-y-1 pl-5 text-sm">
                <li>Con los mismos sonidos, los tres idiomas se aprenden igual; la ortografía opaca baja la lectura del francés y el inglés y no la del español.</li>
                <li>El costo sigue el orden de la opacidad medida antes de entrenar (es &lt; fr &lt; en).</li>
                <li>TinyReader une los sonidos en orden: si se le desordenan, pierde 80 puntos. Es síntesis fonémica, no reconocimiento de un conjunto de letras.</li>
                <li>Repara la mayoría de las pronunciaciones por regla: en francés e inglés, más del 80 % de las palabras que no salen exactas por regla igual se leen bien.</li>
              </ul>
            </Box>
            <Box accent="var(--sound)">
              <p className="font-semibold">No se cumple, o no es concluyente</p>
              <ul className="mt-2 list-disc space-y-1 pl-5 text-sm">
                <li>La opacidad no hace el aprendizaje más lento: baja el nivel al que llega.</li>
                <li>El error de una palabra no depende de cuánto hay que repararla: la opacidad afecta a todo el sistema de lectura, no sólo a las palabras irregulares.</li>
                <li>La diferencia entre francés e inglés no es concluyente con tres idiomas.</li>
              </ul>
            </Box>
          </div>
          <Box>
            <p className="text-sm font-semibold">Para seguir mirando</p>
            <p className="mt-1 text-sm">
              <Link className="underline" href="/datos/segmentacion/">Segmentación de 40 palabras por idioma</Link> ·{" "}
              <Link className="underline" href="/datos/reglas/">Reglas por letra, todas las palabras</Link> ·{" "}
              <Link className="underline" href="/resultados/">Resultados entre idiomas</Link> ·{" "}
              <Link className="underline" href="/resultados/espacios/">Espacios latentes de los jueces</Link> ·{" "}
              <Link className="underline" href="/tesis/">Paper</Link>
            </p>
          </Box>
        </Step>
      </div>
    </div>
  );
}

function Example({ e, reglas }: { e: Ejemplo; reglas: Map<string, Regla> }) {
  return (
    <div>
      <div className="mb-1 flex flex-wrap items-baseline gap-x-3 text-sm">
        <strong className="text-base">{e.palabra}</strong>
        <span className={`${ipa}`}>suena /{e.fonemas.join(" ")}/</span>
        <span className={`${ipa} text-muted`}>por regla /{e.por_regla.join(" ")}/</span>
      </div>
      <WordAlign e={e} reglas={reglas} />
      <p className="mt-1 text-xs tabular-nums">
        <span style={{ color: COND.oraculo }}>oráculo {num(100 * e.oraculo, 0)} %</span> · <span style={{ color: COND.lectura }}>lectura {num(100 * e.lectura, 0)} %</span>
        <span className="text-muted"> · distancia de reparación {e.distancia}</span>
      </p>
    </div>
  );
}
