// Paridad de la clave del paquete: la función TypeScript contra los vectores compartidos con
// Python (tests/fixtures/package_keys.json). `npm run test:keys`; también la corre pytest.
// Node ≥ 22.18 quita los tipos solo; sin dependencias.
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { packageFile, packageKey } from "../components/packageKey.ts";

const fixture = fileURLToPath(new URL("../../tests/fixtures/package_keys.json", import.meta.url));
const { vectors } = JSON.parse(readFileSync(fixture, "utf8")) as { vectors: { input: string; key: string; file: string }[] };
let bad = 0;
for (const v of vectors) {
  const key = packageKey(v.input);
  const file = packageFile(key);
  if (key !== v.key || file !== v.file) {
    bad++;
    console.error(`DISTINTO ${v.input}\n  esperado ${v.key} | ${v.file}\n  obtenido ${key} | ${file}`);
  }
}
console.log(`${vectors.length - bad}/${vectors.length} vectores iguales a Python`);
process.exit(bad ? 1 : 0);
