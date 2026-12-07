"""Pasos 2 y 3 con bancos sintéticos: armado de blancos, series por condición, pérdida y medida."""
import numpy as np
import torch

from training.step3_reader import LetterSource, ReaderModule, WordSeries, collate, random_targets, score


def bank(classes, D=4):
    mu = torch.eye(len(classes), D) if len(classes) <= D else torch.randn(len(classes), D)
    return {"classes": classes, "centroids": mu, "index": {c: i for i, c in enumerate(classes)}}


PHON = bank(["a", "o", "l", "k", "s", "sil"], D=6)
RULES = {"h": {"phonemes": []}, "o": {"phonemes": ["o"]}, "l": {"phonemes": ["l"]}, "a": {"phonemes": ["a"]},
         "x": {"phonemes": ["k", "s"]}}
WORD = {"word_id": "w1", "word": "hola", "alignment": [("h", ()), ("o", ("o",)), ("l", ("l",)), ("a", ("a",))]}


def test_series_por_condicion():
    rng = np.random.default_rng(0)
    mu, ix = PHON["centroids"], PHON["index"]
    reg = LetterSource("regla", PHON, RULES, None).series(WORD, "train", rng)
    assert reg.shape == (4, 6) and torch.equal(reg[0], mu[ix["sil"]])  # h muda → silencio
    ora = LetterSource("oraculo", PHON, RULES, None).series(WORD, "train", rng)
    assert torch.equal(ora, reg)  # en «hola» la regla es exacta
    x = LetterSource("regla", PHON, RULES, None).series({"alignment": [("x", ("k", "s"))]}, "train", rng)
    assert x.shape == (2, 6)  # dos fonemas por regla → dos imágenes
    imagined = {"train": {g: [torch.full((1, 6), float(i))] for i, g in enumerate("hola")}}
    lec = LetterSource("lectura", PHON, RULES, imagined).series(WORD, "train", rng)
    assert lec[:, 0].tolist() == [0.0, 1.0, 2.0, 3.0]


def test_entrenamiento_sin_negativos_de_test_y_medida_restringida():
    torch.manual_seed(0)
    targets = torch.randn(6, 8)
    m = ReaderModule(targets, train_idx=[0, 1, 2, 3], eval_idx={"val": [4, 5], "test": [4, 5]},
                     clf_w=targets.clone(), clf_b=torch.zeros(6), ce="juez", in_dim=6, hidden_dim=16, num_layers=1)
    logits = m.class_logits(torch.randn(3, 8), m.train_idx)
    assert logits.shape == (3, 4)  # sólo las palabras de train compiten en la pérdida
    out = score(m, targets[[4, 5]], torch.tensor([4, 5]), torch.tensor([4, 5]))
    assert out["nearest_acc"] == 1.0 and out["judge_acc"] == 1.0


def test_dataset_y_blancos_al_azar():
    src = LetterSource("regla", PHON, RULES, None)
    ds = WordSeries([WORD, {**WORD, "word_id": "w2"}], [0, 1], src, "val", seed=0, draws=2)
    x, lengths, lab, wi = collate([ds[i] for i in range(len(ds))])
    assert len(ds) == 4 and x.shape == (4, 4, 6) and lengths.tolist() == [4, 4, 4, 4] and wi.tolist() == [0, 1, 0, 1]
    mu = torch.randn(50, 8)
    r = random_targets(mu, 0)
    assert r.shape == mu.shape and not torch.allclose(r, mu) and torch.equal(r, random_targets(mu, 0))


def test_orden_barajado_conserva_los_sonidos_y_cambia_el_orden():
    long = {"alignment": [(g, (g,)) for g in "aolkas"]}
    src = LetterSource("oraculo", PHON, RULES, None, shuffle=True)
    a = src.series(long, "train", np.random.default_rng(0))
    b = src.series(long, "train", np.random.default_rng(1))
    plain = LetterSource("oraculo", PHON, RULES, None).series(long, "train", np.random.default_rng(0))
    key = lambda t: sorted(map(tuple, t.tolist()))
    assert key(a) == key(plain) == key(b) and not (torch.equal(a, plain) and torch.equal(b, plain))
    x = LetterSource("regla", PHON, RULES, None, shuffle=True).series(
        {"alignment": [("x", ("k", "s")), ("a", ("a",))]}, "train", np.random.default_rng(3))
    mu, ix = PHON["centroids"], PHON["index"]
    pair = torch.stack([mu[ix["k"]], mu[ix["s"]]])
    assert torch.equal(x[:2], pair) or torch.equal(x[1:], pair)  # los fonemas de una letra quedan juntos


def test_techo_por_anagramas():
    from scripts.eval_order_probe import anagram_ceiling
    words = [{"alignment": [("l", ("l",)), ("a", ("a",))]}, {"alignment": [("a", ("a",)), ("l", ("l",))]},
             {"alignment": [("o", ("o",))]}, {"alignment": [("h", ()), ("a", ("a",))]}]
    out = anagram_ceiling(words, "oraculo", RULES)
    assert out["words_sharing_multiset"] == 0.5 and out["ceiling_without_order"] == 0.75
