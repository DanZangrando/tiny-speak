"use client";
import Link from "next/link";
import { usePathname } from "next/navigation";
import { norm, SECTIONS, sectionOf } from "./routes";

/** Barra principal: siete secciones, en el orden en que se entiende el proyecto. */
export function MainNav() {
  const path = norm(usePathname() || "/");
  const current = sectionOf(path);
  return (
    <nav aria-label="Secciones" className="hidden items-center gap-1 lg:flex">
      {SECTIONS.map((s, i) => {
        const active = s.key === current.key;
        return (
          <Link
            key={s.key}
            href={s.href}
            aria-current={active ? "page" : undefined}
            className={`rounded-md px-3 py-1.5 text-sm transition-colors ${active ? "font-semibold" : "text-muted hover:text-fg"}`}
            style={active ? { background: "color-mix(in srgb, var(--fg) 7%, transparent)" } : undefined}
          >
            <span className="mr-1 text-xs text-muted tabular-nums">{i + 1}</span>
            {s.label}
          </Link>
        );
      })}
    </nav>
  );
}

export function MobileNav() {
  const path = norm(usePathname() || "/");
  const current = sectionOf(path);
  return (
    <details className="relative lg:hidden">
      <summary className="cursor-pointer list-none rounded-md border px-3 py-1.5 text-sm" style={{ borderColor: "var(--line)" }}>
        {current.label} ▾
      </summary>
      <div className="card absolute right-0 z-20 mt-2 w-[min(17rem,calc(100vw-2rem))] p-2 shadow-lg">
        <ul>
          {SECTIONS.map((s, i) => (
            <li key={s.key}>
              <Link
                href={s.href}
                onClick={() => document.querySelectorAll("details[open]").forEach((d) => d.removeAttribute("open"))}
                className={`flex items-center gap-2 rounded px-2 py-2 text-sm ${s.key === current.key ? "font-semibold" : ""}`}
              >
                <span className="w-4 text-xs text-muted tabular-nums">{i + 1}</span>
                {s.label}
              </Link>
            </li>
          ))}
        </ul>
      </div>
    </details>
  );
}

/** Pestañas de la sección actual (si tiene subpáginas). */
export function SectionTabs() {
  const path = norm(usePathname() || "/");
  const s = sectionOf(path);
  if (!s.items.length) return null;
  return (
    <div className="border-b" style={{ borderColor: "var(--line)" }}>
      <nav aria-label={s.label} className="mx-auto flex max-w-6xl gap-1 overflow-x-auto px-4">
        {s.items.map((it) => {
          const active = path === it.href;
          return (
            <Link
              key={it.href}
              href={it.href}
              aria-current={active ? "page" : undefined}
              className={`-mb-px shrink-0 border-b-2 px-3 py-2 text-sm whitespace-nowrap ${active ? "font-semibold" : "text-muted hover:text-fg"}`}
              style={{ borderColor: active ? s.color : "transparent" }}
            >
              {it.label}
            </Link>
          );
        })}
      </nav>
    </div>
  );
}
