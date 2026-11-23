// Markdown mínimo (párrafos, viñetas, **negrita**, `código`, ~~tachado~~)
// para textos que vienen de MIGRACION.md y pipeline.yaml vía la API.
function inline(text: string, key: string): React.ReactNode[] {
  const parts = text.split(/(\*\*[^*]+\*\*|`[^`]+`|~~[^~]+~~)/g);
  return parts.map((p, i) => {
    if (p.startsWith("**") && p.endsWith("**")) return <strong key={`${key}-${i}`}>{p.slice(2, -2)}</strong>;
    if (p.startsWith("`") && p.endsWith("`")) return <code key={`${key}-${i}`}>{p.slice(1, -1)}</code>;
    if (p.startsWith("~~") && p.endsWith("~~")) return <s key={`${key}-${i}`}>{p.slice(2, -2)}</s>;
    return p;
  });
}

export function Md({ text }: { text: string }) {
  const blocks: React.ReactNode[] = [];
  let list: string[] = [];
  const flush = () => {
    if (list.length) {
      const items = list;
      blocks.push(
        <ul key={`ul-${blocks.length}`}>
          {items.map((it, i) => (
            <li key={i}>{inline(it, `li-${blocks.length}-${i}`)}</li>
          ))}
        </ul>,
      );
      list = [];
    }
  };
  for (const raw of text.split("\n")) {
    const line = raw.trim();
    if (!line) {
      flush();
      continue;
    }
    const m = line.match(/^(?:[-*]|\d+\.)\s+(.*)/);
    if (m) {
      list.push(m[1]);
      continue;
    }
    flush();
    blocks.push(<p key={`p-${blocks.length}`}>{inline(line, `p-${blocks.length}`)}</p>);
  }
  flush();
  return <div className="prose-ts">{blocks}</div>;
}
