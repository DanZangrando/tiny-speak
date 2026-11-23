"""Escribe api/openapi.json para generar los tipos TypeScript (npm run gen:types:file)."""
import json

from api.main import app
from api.paths import REPO

if __name__ == "__main__":
    out = REPO / "api" / "openapi.json"
    out.write_text(json.dumps(app.openapi(), indent=1, ensure_ascii=False), encoding="utf-8")
    print("escrito", out.relative_to(REPO))
