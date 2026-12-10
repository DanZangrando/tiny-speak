"""Análisis complementario: un autoencoder sobre el espacio de los jueces (paper §7.8).

Exploratorio y posterior a la corrida: no entrena ningún modelo del experimento ni cambia cifras.
El §7.6 estudia los espacios de forma analítica, con los centroides y medidas elegidas de antemano
(RSA contra rasgos fonéticos, siluetas, vecinos). Acá la pregunta es la inversa: sin decirle nada
sobre fonemas ni hablantes, ¿qué estructura encuentra un compresor no lineal en las imágenes
auditivas de audio nunca escuchado?, ¿es la misma que la analítica o hay otra?

1. Imágenes auditivas: cada clip de prueba (hablantes y voces que el juez no escuchó; Piper y MSWC)
   pasa por el juez congelado (semilla 0) y se toma su imagen auditiva (256 d, la entrada del
   clasificador). Fonemas: hasta 300 cortes por clase; palabras: todos los clips de prueba.
2. Autoencoder: 256 → 128 → 64 → d → 64 → 128 → 256 (GELU), error cuadrático de reconstrucción,
   AdamW, 10 % de validación para detenerse; d = 8 para medir y d = 2 para la figura. No ve
   etiquetas. Referencia lineal: PCA con la misma d.
3. Medidas:
   - reconstrucción (R² en validación) del autoencoder frente a PCA: cuánto aporta lo no lineal;
   - agrupamiento: k-medias en el espacio latente (k elegido por silueta entre 2 y 12, y k = número
     de clases), comparado por información mutua normalizada (NMI) con etiquetas que el
     autoencoder no vio: la clase, la clase amplia (vocal/consonante...), el modo, la sonoridad, el
     lugar, la fuente (Piper o MSWC) y el hablante; lo mismo en el espacio PCA y en el original;
   - RSA de las medias por clase en el espacio latente contra los rasgos fonéticos (fonemas) o la
     distancia de edición (palabras), como en §7.6.
Caché de las imágenes auditivas en <corrida>/runs/autoencoder/ (no se versiona).
Salida: <corrida>/experiments/autoencoder/{summary.json, autoencoder_fonemas.png, autoencoder_palabras.png}

Uso: TINYSPEAK_WORKSPACE=corridas/EXP-002 .venv/bin/python scripts/analyze_autoencoder.py
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from workspace import experiment_id, records_root, resolve, runs_root  # noqa: E402

LANGS = ("es", "fr", "en")
JUDGES = {"phonemes": "runs/judges/phonemes_eq3/{lang}/s0", "words": "runs/judges/words_eq3/{lang}/s0"}
PER_CLASS_PHON = 300
LATENT = 8
SEED = 0


# ---------- 1. imágenes auditivas ----------
def extract(lang: str, judge: str) -> dict:
    cache = runs_root() / "autoencoder" / f"{lang}_{judge}.npz"
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        return {k: z[k] for k in z.files}
    import torch

    from training.audio_module import TinyEarsLightning
    from training.runner import judge_data

    jd = resolve(JUDGES[judge].format(lang=lang))
    run = json.loads((jd / "run.json").read_text())
    config = {k: v for k, v in run["config"].items() if not k.startswith("_") and k != "judge"}
    classes, loaders, _, _ = judge_data(lang, judge, config, run.get("seed", 0))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = TinyEarsLightning.load_from_checkpoint(str(jd / "best_model.ckpt"), class_names=classes, map_location=dev)
    model.freeze()
    model.eval()
    E, Y, V = [], [], []
    with torch.no_grad():
        for i, b in enumerate(loaders["test"]):
            vids = [m["voice_id"] for m in b["metadata"]]
            E.append(model.embed(b["waveforms"], vids).float().cpu().numpy().astype(np.float32))
            Y.extend(b["label"].tolist())
            V.extend(vids)
            if i % 100 == 0:
                print(f"[{lang} {judge}] lote {i}", flush=True)
    out = {"emb": np.concatenate(E), "label": np.array(Y), "voice": np.array(V),
           "classes": np.array(classes)}
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, **out)
    return out


# ---------- 2. autoencoder ----------
def train_ae(x: np.ndarray, d: int, seed: int = SEED, epochs: int = 300):
    import torch
    import torch.nn as nn

    torch.manual_seed(seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    D = x.shape[1]
    enc = nn.Sequential(nn.Linear(D, 128), nn.GELU(), nn.Linear(128, 64), nn.GELU(), nn.Linear(64, d))
    dec = nn.Sequential(nn.Linear(d, 64), nn.GELU(), nn.Linear(64, 128), nn.GELU(), nn.Linear(128, D))
    net = nn.Sequential(enc, dec).to(dev)
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(x))
    nv = len(x) // 10
    xv, xt = torch.tensor(x[idx[:nv]], device=dev), torch.tensor(x[idx[nv:]], device=dev)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    best, best_state, bad = np.inf, None, 0
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(len(xt), device=dev)
        for k in range(0, len(xt), 512):
            bt = xt[perm[k:k + 512]]
            loss = ((net(bt) - bt) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            v = float(((net(xv) - xv) ** 2).mean())
        if v < best - 1e-5:
            best, bad = v, 0
            best_state = {k: t.clone() for k, t in net.state_dict().items()}
        else:
            bad += 1
            if bad >= 20:
                break
    net.load_state_dict(best_state)
    with torch.no_grad():
        z = enc(torch.tensor(x, device=dev)).cpu().numpy()
        var_v = float(xv.var(0).sum())
        r2 = 1 - best * xv.shape[1] / var_v
    return z, {"r2_val": float(r2), "epochs": ep + 1}, idx[:nv]


def pca_fit(x, d, val_idx):
    from sklearn.decomposition import PCA

    mask = np.ones(len(x), bool)
    mask[val_idx] = False
    p = PCA(n_components=d, random_state=SEED).fit(x[mask])
    xv = x[val_idx]
    rec = p.inverse_transform(p.transform(xv))
    r2 = 1 - ((rec - xv) ** 2).sum() / ((xv - xv.mean(0)) ** 2).sum()
    return p.transform(x), float(r2)


# ---------- 3. medidas ----------
def clusters(z, ks, seed=SEED, n_sil=5000):
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score

    rng = np.random.default_rng(seed)
    sub = rng.choice(len(z), size=min(n_sil, len(z)), replace=False)
    sil = {}
    labs = {}
    for k in ks:
        lab = KMeans(n_clusters=k, n_init=4, random_state=seed).fit_predict(z)
        labs[k] = lab
        sil[k] = float(silhouette_score(z[sub], lab[sub]))
    return labs, sil


def nmi_table(lab, refs: dict) -> dict:
    from sklearn.metrics import normalized_mutual_info_score as nmi

    return {name: float(nmi(v[ok], lab[ok])) for name, (v, ok) in refs.items()}


def class_rsa(z, y, classes, ref_dist, keep):
    from scipy.stats import spearmanr

    mu = np.stack([z[y == c].mean(0) for c in keep])
    d = np.linalg.norm(mu[:, None] - mu[None], axis=-1)
    iu = np.triu_indices(len(keep), 1)
    return float(spearmanr(d[iu], ref_dist[iu]).statistic)


def analyze(lang, judge, data, rng):
    from utils.phon_features import NA, broad_class, feature_distance, features

    x, y, voice, classes = data["emb"], data["label"], data["voice"].astype(str), list(data["classes"])
    # la fuente sale de la voz (el campo "source" de los metadatos es la unidad de donde salió el corte)
    src = np.where(np.char.startswith(voice, "mswc:"), "MSWC", "Piper")
    if judge == "phonemes":  # equilibrar: hasta PER_CLASS_PHON cortes por clase
        sel = np.concatenate([rng.permutation(np.flatnonzero(y == c))[:PER_CLASS_PHON] for c in np.unique(y)])
        x, y, src, voice = x[sel], y[sel], src[sel], voice[sel]
    xs = (x - x.mean(0)) / (x.std(0) + 1e-6)
    z8, ae8, val_idx = train_ae(xs, LATENT)
    z2, ae2, _ = train_ae(xs, 2)
    p8, r2_pca8 = pca_fit(xs, LATENT, val_idx)
    p2, r2_pca2 = pca_fit(xs, 2, val_idx)
    names = np.array(classes)[y]
    allok = np.ones(len(y), bool)
    refs = {"clase": (names, allok), "fuente": (src, allok)}
    refs["voz_piper"] = (voice, src == "Piper")
    if judge == "phonemes":
        feats = {f: np.array([features(c)[f] if c != "sil" else NA for c in names]) for f in ("modo", "lugar", "sonoridad", "altura")}
        refs["clase_amplia"] = (np.array([broad_class(c) if c != "sil" else "sil" for c in names]), allok)
        for f, v in feats.items():
            refs[f] = (v, v != NA)
        keep = [i for i, c in enumerate(classes) if c != "sil" and (y == i).any()]
        ref_dist = np.array([[feature_distance(classes[a], classes[b]) for b in keep] for a in keep], float)
    else:
        import csv

        with (ROOT / "data" / "lexicon" / lang / "vocab.tsv").open(encoding="utf8", newline="") as fh:
            rows = {r["word_id"]: r["phonemes"].split() for r in csv.DictReader(fh, delimiter="\t")}
        seqs = [rows[c] for c in names]
        refs["primer_fonema_amplio"] = (np.array([broad_class(s[0]) for s in seqs]), allok)
        refs["primer_fonema"] = (np.array([s[0] for s in seqs]), allok)
        refs["ultimo_fonema"] = (np.array([s[-1] for s in seqs]), allok)
        refs["largo"] = (np.array([min(len(s), 8) for s in seqs]), allok)
        cnt = Counter(y.tolist())
        keep = sorted(c for c, n in cnt.items() if n >= 5)
        keep = list(rng.permutation(keep)[:400])
        sys.path.insert(0, str(ROOT / "scripts"))
        from analyze_latent import edit_matrix

        ref_dist = edit_matrix([rows[classes[c]] for c in keep]).astype(float)
    n_cls = len(np.unique(y))
    ks = list(range(2, 13))
    spaces = {"autoencoder": z8, "pca": p8, "original": xs}
    out = {"n_clips": int(len(y)), "n_clases": int(n_cls), "fuentes": dict(Counter(src.tolist())),
           "reconstruccion_r2": {"autoencoder_8": ae8["r2_val"], "pca_8": r2_pca8, "autoencoder_2": ae2["r2_val"], "pca_2": r2_pca2},
           "epocas": {"autoencoder_8": ae8["epochs"], "autoencoder_2": ae2["epochs"]}, "espacios": {}}
    for name, z in spaces.items():
        labs, sil = clusters(z, ks)
        kbest = max(sil, key=sil.get)
        from sklearn.cluster import KMeans

        kc = min(n_cls, 60)
        labc = KMeans(n_clusters=kc, n_init=2, random_state=SEED).fit_predict(z)
        out["espacios"][name] = {
            "silueta_por_k": sil, "k_mejor": int(kbest),
            "nmi_k_mejor": nmi_table(labs[kbest], refs),
            f"nmi_k_{kc}": nmi_table(labc, refs),
            "rsa_medias": class_rsa(z, y, classes, ref_dist, keep),
            "composicion_k_mejor": composition(labs[kbest], refs),
        }
    out["_fig"] = {"z2": z2, "refs": refs, "names": names}
    return out


def composition(lab, refs):
    """Para cada grupo: su tamaño y el valor más frecuente de cada etiqueta (y su proporción)."""
    out = {}
    for g in np.unique(lab):
        m = lab == g
        row = {"n": int(m.sum())}
        for name, (v, ok) in refs.items():
            if name in ("clase", "voz_piper", "primer_fonema", "ultimo_fonema"):
                continue
            vv = v[m & ok]
            if len(vv):
                val, c = Counter(vv.tolist()).most_common(1)[0]
                row[name] = [str(val), round(c / len(vv), 3)]
        out[str(int(g))] = row
    return out


def figure(res, judge, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    color_by = ("clase_amplia", "fuente") if judge == "phonemes" else ("primer_fonema_amplio", "fuente")
    fig, axes = plt.subplots(2, 3, figsize=(12, 7.4))
    for j, lang in enumerate(LANGS):
        f = res[lang]["_fig"]
        z = f["z2"]
        for i, key in enumerate(color_by):
            ax = axes[i, j]
            v, ok = f["refs"][key]
            cats = [c for c, _ in Counter(v[ok].tolist()).most_common(8)]
            cmap = plt.get_cmap("tab10")
            for k, c in enumerate(cats):
                m = ok & (v == c)
                ax.scatter(z[m, 0], z[m, 1], s=2, alpha=0.35, color=cmap(k), label=str(c), rasterized=True)
            ax.set_xticks([])
            ax.set_yticks([])
            if i == 0:
                ax.set_title({"es": "Español", "fr": "Francés", "en": "Inglés"}[lang])
            if j == 0:
                ax.set_ylabel({"clase_amplia": "color: clase del fonema", "primer_fonema_amplio": "color: clase del primer fonema",
                               "fuente": "color: fuente (Piper o MSWC)"}[key])
            leg = ax.legend(markerscale=4, fontsize=7, frameon=False, loc="best")
            for lh in leg.legend_handles:
                lh.set_alpha(1)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--langs", nargs="+", default=list(LANGS))
    ap.add_argument("--solo-extraer", action="store_true")
    args = ap.parse_args(argv)
    from utils.provenance import git_info

    rng = np.random.default_rng(SEED)
    od = records_root() / "autoencoder"
    od.mkdir(parents=True, exist_ok=True)
    summary = {"created": datetime.now().isoformat(timespec="seconds"), "script": "scripts/analyze_autoencoder.py",
               "commit": git_info(ROOT)["commit"], "experiment": experiment_id(), "latente": LATENT,
               "nota": "Exploratorio y posterior a la corrida; el autoencoder no ve etiquetas."}
    for judge in ("phonemes", "words"):
        res = {}
        for lang in args.langs:
            data = extract(lang, judge)
            if args.solo_extraer:
                continue
            res[lang] = analyze(lang, judge, data, rng)
            print(judge, lang, json.dumps({k: v for k, v in res[lang].items() if k not in ("_fig", "espacios")}),
                  json.dumps({s: {"k": e["k_mejor"], "nmi": e["nmi_k_mejor"], "rsa": e["rsa_medias"]} for s, e in res[lang]["espacios"].items()}), flush=True)
        if args.solo_extraer:
            continue
        figure(res, judge, od / f"autoencoder_{'fonemas' if judge == 'phonemes' else 'palabras'}.png")
        summary[judge] = {l: {k: v for k, v in r.items() if k != "_fig"} for l, r in res.items()}
    if not args.solo_extraer:
        (od / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))


if __name__ == "__main__":
    main()
