// Clave de una consulta GET dentro del paquete de resultados. Es la misma función que
// api/package_key.py (Python): los dos lados se prueban con tests/fixtures/package_keys.json
// (pytest y `npm run test:keys`). Ver las reglas en el docstring de api/package_key.py.
// Sin imports: también la corre Node directamente (scripts/check-package-keys.ts).

/** encodeURIComponent estricto (RFC 3986): codifica también ! ' ( ) * — igual que quote(s, safe="") de Python. */
function enc(s: string): string {
  return encodeURIComponent(s).replace(/[!'()*]/g, (c) => "%" + c.charCodeAt(0).toString(16).toUpperCase());
}

/** Decodifica un parámetro como parse_qsl de Python: «+» es espacio. */
function decParam(s: string): string {
  return decodeURIComponent(s.replace(/\+/g, " "));
}

/** Clave canónica de una consulta GET a la API (sin el prefijo /api/). */
export function packageKey(path: string): string {
  const noHash = path.split("#")[0];
  const qi = noHash.indexOf("?");
  let route = qi >= 0 ? noHash.slice(0, qi) : noHash;
  const query = qi >= 0 ? noHash.slice(qi + 1) : "";
  if (!route.startsWith("/api/")) throw new Error(`no es una ruta de la API: ${path}`);
  route = route.slice("/api/".length).replace(/\/+$/, "");
  const segs = route.split("/").map((s) => enc(decodeURIComponent(s)));
  const pairs: [string, string][] = [];
  for (const part of query.split("&")) {
    if (!part) continue;
    const eq = part.indexOf("=");
    const k = decParam(eq >= 0 ? part.slice(0, eq) : part);
    const v = eq >= 0 ? decParam(part.slice(eq + 1)) : "";
    if (v !== "") pairs.push([k, v]);
  }
  pairs.sort((a, b) => (a[0] < b[0] ? -1 : a[0] > b[0] ? 1 : a[1] < b[1] ? -1 : a[1] > b[1] ? 1 : 0));
  const q = pairs.map(([k, v]) => `${enc(k)}=${enc(v)}`).join("&");
  return segs.join("/") + (q ? `?${q}` : "");
}

/** Nombre del archivo de una clave dentro de paquete/api/. */
export function packageFile(key: string): string {
  return enc(key) + ".json";
}
