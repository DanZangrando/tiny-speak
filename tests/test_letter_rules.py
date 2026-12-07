from utils.letter_rules import base_letter, fit_rules, read_by_rule, summarize, word_table


def al(word, chunks):
    """Alineación de nivel letra: chunks[i] es la tupla de fonemas de la letra i."""
    return list(zip(word, chunks))


TRAIN = [
    al("hola", [(), ("o",), ("l",), ("a",)]),
    al("hay", [(), ("a",), ("i",)]),
    al("taxi", [("t",), ("a",), ("k", "s"), ("i",)]),
    al("ca", [("k",), ("a",)]),
    al("ce", [("s",), ("e",)]),
    al("co", [("k",), ("o",)]),
]


def test_regla_muda_dos_fonemas_y_mas_frecuente():
    r = fit_rules(TRAIN, list("hoalyixtcéñ"))
    assert r["h"]["phonemes"] == [] and r["h"]["p_silence"] == 1.0
    assert r["x"]["phonemes"] == ["k", "s"]
    assert r["c"]["phonemes"] == ["k"] and r["c"]["p"] == round(2 / 3, 4)
    assert r["é"]["source"] == "letra_base:e" and r["é"]["phonemes"] == ["e"]
    assert r["ñ"]["source"] == "sin_regla"


def test_umbral_de_muda_es_estricto():
    data = [al("ab", [("a",), ()]), al("ab", [("a",), ("b",)])]  # b muda en exactamente 50 %
    assert fit_rules(data, ["a", "b"], eps_threshold=0.5)["b"]["phonemes"] == ["b"]
    assert fit_rules(data, ["a", "b"], eps_threshold=0.4)["b"]["phonemes"] == []


def test_respaldo_del_pool():
    r = fit_rules(TRAIN, ["w"], fallback_alignments=[al("wa", [("w",), ("a",)])])
    assert r["w"]["source"] == "pool" and r["w"]["phonemes"] == ["w"]


def test_lectura_distancia_y_colisiones():
    rules = fit_rules(TRAIN, list("hoalyixtce"))
    assert read_by_rule("hola", rules) == [[], ["o"], ["l"], ["a"]]
    rows = word_table([("w1", "ola", ["o", "l", "a"], "test"), ("w2", "hola", ["o", "l", "a"], "train"),
                       ("w3", "ce", ["s", "e"], "test")], rules)
    by = {r["word_id"]: r for r in rows}
    assert by["w1"]["collides_with"] == ["w2"] and by["w1"]["collides_within_split"] == []
    assert by["w3"]["rule_reading"] == ["k", "e"] and by["w3"]["repair_distance"] == 1
    s = summarize(rows)
    assert s["all"]["recoverability_ceiling"] == round(1 / 3, 4)
    assert s["test"]["recoverability_within_split"] == 1.0


def test_letra_base():
    assert base_letter("ú") == "u" and base_letter("ç") == "c" and base_letter("œ") == "œ"


def test_reglas_con_contexto():
    from utils.letter_rules import context_keys, fit_context_rules, read_by_context_rule

    assert context_keys("ca") == ["#|c|a", "c|a|#"]
    ctx = fit_context_rules(TRAIN)
    rules = fit_rules(TRAIN, list("hoalyixtce"))
    assert ctx["#|c|e"]["phonemes"] == ["s"] and ctx["#|c|a"]["phonemes"] == ["k"]  # c ante e suena /s/
    per, fb = read_by_context_rule("ce", ctx, rules)
    assert per == [["s"], ["e"]] and fb == 0
    per, fb = read_by_context_rule("ci", ctx, rules)  # «#|c|i» no está en train: regla de la letra
    assert per[0] == ["k"] and fb == 2
