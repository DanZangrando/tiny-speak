// Corre `next <comando>` en modo «resultados» (sin API, lee public/paquete/), igual en Linux,
// macOS y Windows (sin depender de la sintaxis VAR=valor del shell).
//   node scripts/mode.mjs dev     → next dev -H 127.0.0.1 -p 3001
//   node scripts/mode.mjs build   → next build (export a out-resultados/) y copia a ../visor/
import { spawnSync } from "node:child_process";
import { cpSync, existsSync, rmSync, writeFileSync } from "node:fs";
import { createRequire } from "node:module";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const web = join(dirname(fileURLToPath(import.meta.url)), "..");
const next = createRequire(import.meta.url).resolve("next/dist/bin/next");
const cmd = process.argv[2] ?? "dev";
const args = cmd === "dev" ? ["dev", "-H", "127.0.0.1", "-p", process.env.PORT ?? "3001"] : [cmd];
const env = { ...process.env, NEXT_PUBLIC_TINYSPEAK_MODE: "resultados" };

const out = join(web, "out-resultados");
if (cmd === "build") rmSync(out, { recursive: true, force: true }); // si la compilación falla, no queda la anterior

const r = spawnSync(process.execPath, [next, ...args], { cwd: web, env, stdio: "inherit" });
if (r.status !== 0) process.exit(r.status ?? 1);

if (cmd === "build") {
  if (!existsSync(join(out, "index.html"))) {
    console.error("No se generó out-resultados/index.html: el visor no se actualiza.");
    process.exit(1);
  }
  // El visor versionado (../visor): el export entero, con los paquetes de public/paquete/.
  const visor = join(web, "..", "visor");
  rmSync(visor, { recursive: true, force: true });
  cpSync(out, visor, { recursive: true });
  // Las muestras de datos se versionan una sola vez (public/muestras): ver_resultados.py las sirve de ahí
  rmSync(join(visor, "muestras"), { recursive: true, force: true });
  writeFileSync(
    join(visor, "LEEME.txt"),
    "Visor de resultados de TinySpeak (export estático del modo «resultados», generado con\n" +
      "`cd web && npm run build:resultados`; no editar a mano).\n\n" +
      "Para mirarlo sin Node ni torch, desde la raíz del repo:  python3 ver_resultados.py\n" +
      "Los paquetes de cada corrida están en paquete/<ID>/ (manifest.json, api/*.json, figuras, paper).\n" +
      "Los audios, letras y entradas del diccionario están en web/public/muestras (scripts/publish_samples.py).\n",
  );
  console.log(`Visor estático actualizado en ${visor} (se mira con: python3 ver_resultados.py)`);
}
