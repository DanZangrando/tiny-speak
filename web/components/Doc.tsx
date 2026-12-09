// Dibuja texto de los documentos del proyecto tal como lo entrega la API
// (api/docs.py): párrafos, listas, tablas y código, con **negrita**, *cursiva*,
// `código` y ~~tachado~~ en línea. No agrega contenido propio.
import type { Json } from "./api";

export function Inline({ text }: { text: string | null | undefined }) {
  if (!text) return null;
  const parts = text.split(/(\[[^\]]+\]\([^)\s]+\)|\*\*[^*]+\*\*|`[^`]+`|~~[^~]+~~|\*[^*\s][^*]*\*)/g);
  return (
    <>
      {parts.map((p, i) => {
        const link = /^\[([^\]]+)\]\(([^)\s]+)\)$/.exec(p);
        if (link) {
          // Enlaces a archivos del repo (paper/paper.html, docs/…): se muestran como ruta, no se navega
          const external = /^https?:/.test(link[2]);
          return external ? (
            <a key={i} href={link[2]} className="underline" target="_blank" rel="noreferrer">
              <Inline text={link[1]} />
            </a>
          ) : (
            <span key={i} title={link[2]}>
              <Inline text={link[1]} />
            </span>
          );
        }
        if (p.startsWith("**") && p.endsWith("**") && p.length > 4) return <strong key={i}>{p.slice(2, -2)}</strong>;
        if (p.startsWith("`") && p.endsWith("`") && p.length > 2) return <code key={i}>{p.slice(1, -1)}</code>;
        if (p.startsWith("*") && p.endsWith("*") && p.length > 2) return <em key={i}>{p.slice(1, -1)}</em>;
        if (p.startsWith("~~") && p.endsWith("~~") && p.length > 4)
          return (
            <s key={i} className="text-muted">
              {p.slice(2, -2)}
            </s>
          );
        return <span key={i}>{p}</span>;
      })}
    </>
  );
}

export function DocList({ list, compact = false }: { list: Json; compact?: boolean }) {
  const Tag = list.ordered ? "ol" : "ul";
  return (
    <Tag className={`${list.ordered ? "list-decimal" : "list-disc"} space-y-1.5 pl-5 ${compact ? "text-sm" : ""}`}>
      {list.items.map((it: Json, i: number) => (
        <li key={i} className="leading-relaxed">
          <Inline text={it.text} />
          {it.children?.map((c: Json, j: number) => (
            <div key={j} className="mt-1.5">
              <DocBlocks blocks={[c]} compact />
            </div>
          ))}
        </li>
      ))}
    </Tag>
  );
}

export function DocTable({ table, mono = false }: { table: Json; mono?: boolean }) {
  return (
    <div className="-mx-1 overflow-x-auto px-1">
      <table className={`w-full min-w-[520px] border-collapse text-sm ${mono ? "ipa" : ""}`}>
        <thead>
          <tr className="text-left text-xs text-muted">
            {table.header.map((h: string, i: number) => (
              <th key={i} className="border-b py-2 pr-3 align-bottom font-semibold" style={{ borderColor: "var(--line)" }}>
                <Inline text={h} />
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {table.rows.map((r: string[], i: number) => (
            <tr key={i} className="border-b align-top" style={{ borderColor: "var(--line)" }}>
              {r.map((c, j) => (
                <td key={j} className={`py-2 pr-3 leading-snug ${j === 0 ? "font-medium" : ""}`}>
                  <Inline text={c} />
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export function DocBlocks({ blocks, compact = false }: { blocks: Json[] | null | undefined; compact?: boolean }) {
  if (!blocks?.length) return null;
  return (
    <div className={`space-y-3 ${compact ? "text-sm" : ""}`}>
      {blocks.map((b: Json, i: number) => {
        if (b.type === "paragraph" && /^>\s?/.test(b.text ?? ""))
          // Cita de markdown («> …»): en los documentos, el aviso de registro histórico
          return (
            <aside key={i} className="rounded-md border-l-4 px-3 py-2 leading-relaxed" style={{ borderColor: "#b7791f", background: "color-mix(in srgb, #b7791f 10%, transparent)" }}>
              <Inline text={b.text.replace(/^>\s?/, "").replace(/\n>\s?/g, " ")} />
            </aside>
          );
        if (b.type === "paragraph")
          return (
            <p key={i} className="leading-relaxed">
              <Inline text={b.text} />
            </p>
          );
        if (b.type === "list") return <DocList key={i} list={b} compact={compact} />;
        if (b.type === "table") return <DocTable key={i} table={b} />;
        if (b.type === "code")
          return (
            <pre key={i} className="overflow-x-auto rounded-md border p-3 text-xs leading-relaxed" style={{ borderColor: "var(--line)", background: "var(--bg)" }}>
              {b.text}
            </pre>
          );
        return null;
      })}
    </div>
  );
}

/** "Fuente: PLAN_IPA.md · 0b. Cómo se entrena…" */
export function Source({ src }: { src: Json | Json[] | null | undefined }) {
  if (!src) return null;
  const list = (Array.isArray(src) ? src : [src]).filter(Boolean);
  if (!list.length) return null;
  return (
    <p className="text-xs text-muted">
      Fuente:{" "}
      {list.map((s: Json, i: number) => (
        <span key={i}>
          {i ? " · " : ""}
          {s.file ?? s.path}
          {s.section ? ` § ${s.section}` : ""}
        </span>
      ))}
    </p>
  );
}
