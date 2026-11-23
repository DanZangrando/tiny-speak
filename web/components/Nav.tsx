"use client";
import Link from "next/link";
import { usePathname } from "next/navigation";
import { NAV, NAV_EXTRA } from "./routes";

function norm(p: string) {
  return p.endsWith("/") ? p : `${p}/`;
}

export function NavLinks({ onNavigate }: { onNavigate?: () => void }) {
  const path = norm(usePathname() || "/");
  return (
    <nav aria-label="Proceso" className="flex flex-col gap-4 text-sm">
      {NAV.map((g, gi) => (
        <div key={g.key}>
          <div className="mb-1 flex items-center gap-2 text-xs font-semibold tracking-wide uppercase" style={{ color: g.color }}>
            <span className="inline-flex h-5 w-5 items-center justify-center rounded-full text-[10px] text-white" style={{ background: g.color === "var(--fg)" ? "var(--muted)" : g.color }}>
              {gi + 1}
            </span>
            {g.label}
          </div>
          <ul className="ml-2.5 border-l pl-3" style={{ borderColor: g.color }}>
            {g.items.map((it) => {
              const active = path === it.href;
              return (
                <li key={it.href}>
                  <Link
                    href={it.href}
                    onClick={onNavigate}
                    aria-current={active ? "page" : undefined}
                    className={`block rounded px-2 py-1 hover:bg-[color-mix(in_srgb,var(--fg)_6%,transparent)] ${active ? "font-semibold" : "text-muted"}`}
                    style={active ? { color: g.color === "var(--fg)" ? "var(--fg)" : g.color } : undefined}
                  >
                    {it.label}
                  </Link>
                </li>
              );
            })}
          </ul>
        </div>
      ))}
      <div className="border-t pt-3" style={{ borderColor: "var(--line)" }}>
        {NAV_EXTRA.map((it) => (
          <Link
            key={it.href}
            href={it.href}
            onClick={onNavigate}
            aria-current={path === it.href ? "page" : undefined}
            className={`block rounded px-2 py-1 ${path === it.href ? "font-semibold" : "text-muted"}`}
          >
            {it.label}
          </Link>
        ))}
      </div>
    </nav>
  );
}

export function MobileNav() {
  return (
    <details className="relative lg:hidden">
      <summary className="cursor-pointer list-none rounded border px-3 py-1.5 text-sm" style={{ borderColor: "var(--line)" }}>
        Menú
      </summary>
      <div className="card absolute right-0 z-20 mt-2 max-h-[75vh] w-[min(18rem,calc(100vw-2rem))] overflow-y-auto p-4 shadow-lg">
        <NavLinks
          onNavigate={() => {
            document.querySelectorAll("details[open]").forEach((d) => d.removeAttribute("open"));
          }}
        />
      </div>
    </details>
  );
}
