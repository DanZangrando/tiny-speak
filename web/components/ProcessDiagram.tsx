"use client";
// Diagrama del proceso de lectura: letra → TinyEyes → TinySpeller → fonema
// imaginado → TinyReader → imagen auditiva de la palabra, con los dos jueces
// (TinyEars, entrenados antes con audio real y congelados) que comprueban lo
// imaginado. Los rótulos y las aristas salen de /api/project/process; acá sólo
// se decide dónde va cada caja. Dos disposiciones: horizontal y vertical (celular).
import { useAppData } from "./AppData";
import type { Json } from "./api";

const COLOR: Record<string, string> = { visual: "var(--ink)", auditivo: "var(--sound)", lexico: "var(--lexicon)" };

type Box = { x: number; y: number; w: number; h: number };
type Layout = { width: number; height: number; boxes: Record<string, Box>; chars: number; titleChars: number; labels: boolean };

const WIDE: Layout = (() => {
  const w = 140;
  const gap = 32;
  const x = (i: number) => i * (w + gap);
  const top = 24;
  const bottom = 250;
  const h = 104;
  return {
    width: 1000,
    height: 364,
    chars: 19,
    titleChars: 14,
    labels: true,
    boxes: {
      letter: { x: x(0), y: top, w, h },
      eyes: { x: x(1), y: top, w, h },
      speller: { x: x(2), y: top, w, h },
      phon: { x: x(3), y: top, w, h },
      reader: { x: x(4), y: top, w, h },
      word: { x: x(5), y: top, w, h },
      audio_ph: { x: x(2), y: bottom, w, h },
      judge1: { x: x(3), y: bottom, w, h },
      audio_w: { x: x(4), y: bottom, w, h },
      judge2: { x: x(5), y: bottom, w, h },
    },
  };
})();

const NARROW: Layout = (() => {
  const h = 82;
  const gap = 22;
  const y = (i: number) => 14 + i * (h + gap);
  const L = { x: 0, w: 196 };
  const R = { x: 222, w: 136 };
  return {
    width: 360,
    height: y(6) - gap + 4,
    chars: 16,
    titleChars: 13,
    labels: false,
    boxes: {
      letter: { ...L, y: y(0), h },
      eyes: { ...L, y: y(1), h },
      speller: { ...L, y: y(2), h },
      phon: { ...L, y: y(3), h },
      reader: { ...L, y: y(4), h },
      word: { ...L, y: y(5), h },
      audio_ph: { ...R, y: y(2), h },
      judge1: { ...R, y: y(3), h },
      audio_w: { ...R, y: y(4), h },
      judge2: { ...R, y: y(5), h },
    },
  };
})();

function wrap(text: string, max: number): string[] {
  const out: string[] = [];
  let line = "";
  for (const w of text.split(" ")) {
    if ((line + " " + w).trim().length > max && line) {
      out.push(line);
      line = w;
    } else line = (line + " " + w).trim();
  }
  if (line) out.push(line);
  return out;
}

function anchor(a: Box, b: Box): [number, number, number, number] {
  const ac = { x: a.x + a.w / 2, y: a.y + a.h / 2 };
  const bc = { x: b.x + b.w / 2, y: b.y + b.h / 2 };
  if (Math.abs(ac.y - bc.y) < 1) {
    // misma fila
    return ac.x < bc.x ? [a.x + a.w, ac.y, b.x, bc.y] : [a.x, ac.y, b.x + b.w, bc.y];
  }
  if (Math.abs(ac.x - bc.x) < 1) {
    // misma columna
    return ac.y < bc.y ? [ac.x, a.y + a.h, bc.x, b.y] : [ac.x, a.y, bc.x, b.y + b.h];
  }
  return ac.x < bc.x ? [a.x + a.w, ac.y, b.x, bc.y] : [a.x, ac.y, b.x + b.w, bc.y];
}

function Node({ n, b, chars, titleChars, href }: { n: Json; b: Box; chars: number; titleChars: number; href?: string }) {
  const c = COLOR[n.pathway] ?? "var(--muted)";
  const fillPct = n.role === "aprende" ? 16 : n.role === "juez" ? 12 : n.role === "representacion" ? 9 : n.role === "experto" ? 8 : 0;
  const fill = fillPct ? `color-mix(in srgb, ${c} ${fillPct}%, var(--surface))` : "var(--surface)";
  const rx = n.role === "representacion" ? 22 : 8;
  const sub = wrap(n.sub ?? "", Math.max(chars, Math.floor(b.w / 7)));
  const title = wrap(n.title ?? "", Math.max(titleChars, Math.floor(b.w / 9.5)));
  const inner = (
    <g>
      {n.role === "representacion" && n.id === "phon" ? (
        // una serie: un fonema imaginado por letra
        <>
          <rect x={b.x + 8} y={b.y - 8} width={b.w - 16} height={b.h} rx={rx} style={{ fill, stroke: c, strokeOpacity: 0.35 }} />
          <rect x={b.x + 4} y={b.y - 4} width={b.w - 8} height={b.h} rx={rx} style={{ fill, stroke: c, strokeOpacity: 0.55 }} />
        </>
      ) : null}
      <rect
        x={b.x}
        y={b.y}
        width={b.w}
        height={b.h}
        rx={rx}
        style={{ fill, stroke: c, strokeWidth: n.role === "aprende" || n.role === "experto" ? 2 : 1.5, strokeDasharray: n.role === "entrada" ? "5 4" : undefined }}
      />
      {n.role === "juez" ? <rect x={b.x + 4} y={b.y + 4} width={b.w - 8} height={b.h - 8} rx={5} style={{ fill: "none", stroke: c, strokeWidth: 1 }} /> : null}
      {title.map((l, i) => (
        <text key={`t${i}`} x={b.x + b.w / 2} y={b.y + 24 + i * 17} textAnchor="middle" style={{ fill: n.role === "entrada" ? "var(--muted)" : c, fontWeight: 700, fontSize: 14, fontFamily: "var(--font-display)" }}>
          {l}
        </text>
      ))}
      {sub.map((l, i) => (
        <text key={i} x={b.x + b.w / 2} y={b.y + 42 + (title.length - 1) * 17 + i * 14} textAnchor="middle" style={{ fill: "var(--muted)", fontSize: 11.5 }}>
          {l}
        </text>
      ))}
      {n.frozen ? (
        <g>
          <rect x={b.x + b.w - 70} y={b.y - 9} width={64} height={17} rx={8.5} style={{ fill: "var(--surface)", stroke: c }} />
          <text x={b.x + b.w - 38} y={b.y + 3} textAnchor="middle" style={{ fill: c, fontSize: 10, fontWeight: 600 }}>
            congelado
          </text>
        </g>
      ) : null}
    </g>
  );
  return href ? (
    <a href={href} aria-label={`${n.title}: ${n.sub}`} className="cursor-pointer [&:hover_rect]:[stroke-width:2.5]">
      {inner}
    </a>
  ) : (
    inner
  );
}

function Diagram({ data, layout, className }: { data: Json; layout: Layout; className: string }) {
  const { stepById } = useAppData();
  const nodes: Json[] = data.nodes ?? [];
  const byId = Object.fromEntries(nodes.map((n) => [n.id, n]));
  const title = "Proceso de lectura: de cada letra un fonema imaginado; de la serie de fonemas, la imagen auditiva de la palabra. Dos jueces auditivos congelados comprueban lo imaginado.";
  return (
    <svg viewBox={`-4 -14 ${layout.width + 8} ${layout.height + 18}`} className={className} role="img" aria-label={title}>
      <title>{title}</title>
      <defs>
        {["flow", "judge", "train"].map((k) => (
          <marker key={k} id={`arr-${k}`} viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
            <path d="M0,0 L10,5 L0,10 z" style={{ fill: k === "judge" ? "var(--sound)" : k === "train" ? "var(--muted)" : "var(--fg)" }} />
          </marker>
        ))}
      </defs>
      {(data.edges ?? []).map((e: Json, i: number) => {
        const a = layout.boxes[e.from];
        const b = layout.boxes[e.to];
        if (!a || !b) return null;
        const [x1, y1, x2, y2] = anchor(a, b);
        const stroke = e.kind === "judge" ? "var(--sound)" : e.kind === "train" ? "var(--muted)" : "var(--fg)";
        const mx = (x1 + x2) / 2;
        const my = (y1 + y2) / 2;
        const showLabel = layout.labels && e.kind === "judge" && e.label;
        return (
          <g key={i}>
            <line x1={x1} y1={y1} x2={x2 - (x2 > x1 ? 2 : x2 < x1 ? -2 : 0)} y2={y2 + (y2 < y1 ? 2 : y2 > y1 ? -2 : 0)} markerEnd={`url(#arr-${e.kind})`} style={{ stroke, strokeWidth: e.kind === "flow" ? 1.8 : 1.5, strokeDasharray: e.kind === "judge" ? "6 4" : undefined }} />
            {showLabel ? (
              <g>
                <rect x={mx - 74} y={my - 11} width={148} height={22} rx={11} style={{ fill: "var(--bg)", stroke: "var(--sound)", strokeWidth: 1 }} />
                <text x={mx} y={my + 4} textAnchor="middle" style={{ fill: "var(--sound)", fontSize: 12, fontWeight: 600 }}>
                  {e.label}
                </text>
              </g>
            ) : null}
          </g>
        );
      })}
      {Object.entries(layout.boxes).map(([id, b]) => {
        const n = byId[id];
        if (!n) return null;
        const route = n.step ? stepById(n.step)?.route : undefined;
        return <Node key={id} n={n} b={b} chars={layout.chars} titleChars={layout.titleChars} href={route ? `${route}/` : undefined} />;
      })}
    </svg>
  );
}

export function ProcessDiagram({ data }: { data: Json }) {
  return (
    <figure className="space-y-3">
      <Diagram data={data} layout={WIDE} className="hidden h-auto w-full md:block" />
      <Diagram data={data} layout={NARROW} className="mx-auto block h-auto w-full max-w-[400px] md:hidden" />
      <figcaption className="flex flex-wrap gap-x-5 gap-y-1.5 text-xs text-muted">
        <span className="flex items-center gap-1.5">
          <span className="inline-block h-3 w-3 rounded-sm border-2" style={{ borderColor: "var(--ink)" }} /> visual
        </span>
        <span className="flex items-center gap-1.5">
          <span className="inline-block h-3 w-3 rounded-sm border-2" style={{ borderColor: "var(--sound)" }} /> auditivo
        </span>
        <span className="flex items-center gap-1.5">
          <span className="inline-block h-3 w-3 rounded-sm border-2" style={{ borderColor: "var(--lexicon)" }} /> lectura (se entrena)
        </span>
        <span className="flex items-center gap-1.5">
          <svg width="26" height="8" aria-hidden>
            <line x1="0" y1="4" x2="26" y2="4" style={{ stroke: "var(--sound)", strokeWidth: 1.5, strokeDasharray: "5 3" }} />
          </svg>
          el juez comprueba
        </span>
        <span className="flex items-center gap-1.5">
          <svg width="26" height="8" aria-hidden>
            <line x1="0" y1="4" x2="26" y2="4" style={{ stroke: "var(--muted)", strokeWidth: 1.5 }} />
          </svg>
          entrenamiento previo del juez
        </span>
      </figcaption>
    </figure>
  );
}
