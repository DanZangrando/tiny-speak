import type { NextConfig } from "next";
import { PHASE_DEVELOPMENT_SERVER } from "next/constants";

// En desarrollo: rewrites de /api hacia FastAPI (127.0.0.1:8000).
// Al compilar: export estático (web/out) que sirve la misma FastAPI.
// `output: "export"` y `rewrites` no conviven: se aplica cada uno según la fase.
const API = process.env.TINYSPEAK_API ?? "http://127.0.0.1:8000";

export default function config(phase: string): NextConfig {
  const base: NextConfig = {
    agentRules: false,
    trailingSlash: true,
    images: { unoptimized: true },
  };
  if (phase === PHASE_DEVELOPMENT_SERVER) {
    return {
      ...base,
      skipTrailingSlashRedirect: true,
      async rewrites() {
        return [{ source: "/api/:path*", destination: `${API}/api/:path*` }];
      },
    };
  }
  return { ...base, output: "export" };
}
