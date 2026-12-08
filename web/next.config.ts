import type { NextConfig } from "next";
import { PHASE_DEVELOPMENT_SERVER } from "next/constants";

// Dos modos de la misma app (components/mode.ts):
// - procesamiento (por defecto): en desarrollo, rewrites de /api hacia FastAPI (127.0.0.1:8000);
//   al compilar, export estático (web/out) que sirve la misma FastAPI.
// - resultados (NEXT_PUBLIC_TINYSPEAK_MODE=resultados, `npm run resultados` / `npm run build:resultados`):
//   sin API ni rewrites; lee el paquete de public/paquete/. Compila a web/out-resultados (y de ahí a
//   ../visor/), con su propia carpeta de trabajo para poder correr junto al modo procesamiento.
// `output: "export"` y `rewrites` no conviven: se aplica cada uno según la fase.
const API = process.env.TINYSPEAK_API ?? "http://127.0.0.1:8000";
const RESULTS = process.env.NEXT_PUBLIC_TINYSPEAK_MODE === "resultados";

export default function config(phase: string): NextConfig {
  const base: NextConfig = {
    agentRules: false,
    trailingSlash: true,
    images: { unoptimized: true },
  };
  if (phase === PHASE_DEVELOPMENT_SERVER) {
    if (RESULTS) return { ...base, distDir: ".next-resultados", skipTrailingSlashRedirect: true };
    return {
      ...base,
      skipTrailingSlashRedirect: true,
      async rewrites() {
        return [{ source: "/api/:path*", destination: `${API}/api/:path*` }];
      },
    };
  }
  if (RESULTS) return { ...base, output: "export", distDir: "out-resultados" };
  return { ...base, output: "export" };
}
