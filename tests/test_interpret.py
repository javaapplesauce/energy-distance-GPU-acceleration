import dataclasses

import numpy as np
import pandas as pd
import pytest
import torch

stats = pytest.importorskip("scipy.stats")

from edgpu import components as C
from edgpu import interpret as I
from edgpu.encode import QueryCloud


VOCABULARY = """[PAD] [UNK] [CLS] [SEP] [MASK] who directed the 1994 film starring arnold schwarz ##ene ##gger ? . , '
u s state that doesn t border canada has 3 5 million people which university is in lawrence kansas""".split()

FILM = "Who directed the 1994 film starring Arnold Schwarzenegger?"
STATE = "The U.S. state that doesn't border Canada has 3.5 million people."
KANSAS = "Which university is in Lawrence, Kansas?"


@pytest.fixture(scope="module")
def tagged(tmp_path_factory):
    spacy = pytest.importorskip("spacy")
    pytest.importorskip("en_core_web_sm")
    from transformers import BertTokenizerFast

    vocab = tmp_path_factory.mktemp("vocab") / "vocab.txt"
    vocab.write_text("\n".join(VOCABULARY))
    tokenizer = BertTokenizerFast(vocab_file=str(vocab), do_lower_case=True)
    texts = [FILM, STATE, KANSAS]
    nlp = spacy.load("en_core_web_sm")
    counts = np.bincount(np.concatenate(tokenizer(texts)["input_ids"]), minlength=len(VOCABULARY))
    tokens, questions = I.tag(texts, tokenizer, nlp, counts)
    tokens["text"] = [VOCABULARY[p] for p in tokens["piece"]]
    return tokens, questions, [nlp(t) for t in texts], counts


def test_word_piece_tags(tagged):
    tokens, _, docs, _ = tagged
    owners = [
        [None, 0, 1, 2, 3, 4, 5, 6, 7, 7, 7, 8, None],
        [None, 0, 1, 1, 1, 1, 2, 3, 4, 5, 5, 6, 7, 8, 9, 9, 9, 10, 11, 12, None],
        [None, 0, 1, 2, 3, 4, 5, 6, 7, None],
    ]
    for q, (doc, owner) in enumerate(zip(docs, owners)):
        rows = tokens[tokens["question"] == q]
        assert len(rows) == len(owner), rows["text"].tolist()
        assert rows["position"].tolist() == list(range(len(owner)))
        assert rows["pos"].tolist() == ["" if i is None else doc[i].pos_ for i in owner]
        assert rows["entity"].tolist() == ["" if i is None else doc[i].ent_type_ for i in owner]
        assert rows["special"].tolist() == [i is None for i in owner]


def test_split_name_is_one_person(tagged):
    tokens, _, _, _ = tagged
    film = tokens[tokens["question"] == 0].set_index("text")
    name = ["arnold", "schwarz", "##ene", "##gger"]
    assert film.loc[name, "pos"].tolist() == ["PROPN"] * 4 and film.loc[name, "entity"].tolist() == ["PERSON"] * 4
    assert film.loc[name, "capitalised"].all()
    assert film.loc[name, "continuation"].tolist() == [False, False, True, True]
    spans = zip(film.loc[name, "start"], film.loc[name, "end"])
    assert [FILM[s:e] for s, e in spans] == ["Arnold", "Schwarz", "ene", "gger"]
    assert film.loc["1994", ["pos", "entity", "number"]].tolist() == ["NUM", "DATE", True]
    assert film.index[film["question_word"]].tolist() == ["who"] and film.loc["who", "stop"]
    assert film.index[film["capitalised"]].tolist() == ["who", *name]


def test_punctuation_and_numbers(tagged):
    tokens, _, _, _ = tagged
    state = tokens[tokens["question"] == 1]
    text = state["text"].tolist()
    assert [t for t, p in zip(text, state["punctuation"]) if p] == [".", ".", "'", ".", "."]
    assert [t for t, n in zip(text, state["number"]) if n] == ["3", "5", "million"]
    assert [t for t, c in zip(text, state["capitalised"]) if c] == ["the", "u", "s", "canada"]
    assert not (state["stop"] & state["punctuation"]).any()
    assert state["entity"][state["text"].isin(["u", "s", "canada"]).to_numpy()].tolist() == ["GPE"] * 3


def test_question_table_and_rarity(tagged):
    tokens, questions, docs, counts = tagged
    assert questions["n_tokens"].tolist() == [13, 21, 10] and questions["n_words"].tolist() == [8, 11, 6]
    assert questions["question_word"].tolist() == ["who", "none", "which"]
    assert questions["n_entities"].tolist() == [len(d.ents) for d in docs]
    assert questions["n_PERSON"].tolist() == [1, 0, 0] and questions["n_GPE"].tolist()[1:] == [2, 2]
    rarity = dict(zip(tokens["text"], tokens["rarity"]))
    assert rarity["[CLS]"] == pytest.approx(-np.log(3 / counts.sum()), rel=1e-6)
    assert rarity["arnold"] == pytest.approx(-np.log(1 / counts.sum()), rel=1e-6)


def auc(z: np.ndarray, flag: np.ndarray) -> float:
    return stats.mannwhitneyu(z[flag], z[~flag]).statistic / (flag.sum() * (~flag).sum())


def test_ranks_average_ties():
    g = np.random.default_rng(0)
    x = np.column_stack([g.integers(0, 5, 200), g.standard_normal(200), np.zeros(200)])
    assert np.array_equal(I.ranks(x, n_jobs=2), np.column_stack([stats.rankdata(c) for c in x.T]))


def test_probes():
    g = np.random.default_rng(1)
    n = 20_000
    flags = {"planted": g.random(n) < 0.3, "unrelated": g.random(n) < 0.5, "rare": g.random(n) < 0.01}
    position = g.random(n)
    shift = 1.2
    z = np.column_stack([
        g.standard_normal(n) + shift * flags["planted"],
        flags["planted"] + 0.0,
        -(flags["rare"] + 0.0),
        position**3 + 0.0,
        np.zeros(n),
    ])
    got, rho = I.probes(z, I.Rules.from_flags(flags), {"position": position}, n_jobs=2)
    assert got.shape == (3, 5) and rho.shape == (1, 5)
    for r, flag in enumerate(flags.values()):
        for j in range(4):
            assert got[r, j] == pytest.approx(auc(z[:, j], flag), abs=1e-12)
    assert got[0, 0] == pytest.approx(stats.norm.cdf(shift / np.sqrt(2)), abs=0.01)
    assert got[0, 1] == 1.0 and got[2, 2] == 0.0
    assert abs(got[1, 0] - 0.5) < 0.02 and np.all(got[:, 4] == 0.5)
    assert rho[0, 3] == pytest.approx(1.0) and rho[0, 0] == pytest.approx(stats.spearmanr(position, z[:, 0])[0])


def synthetic_tokens(n_questions: int = 600, d: int = 6, seed: int = 0) -> I.Tokens:
    g = np.random.default_rng(seed)
    lengths = g.integers(5, 14, n_questions)
    n = int(lengths.sum())
    question = np.repeat(np.arange(n_questions), lengths)
    position = np.arange(n) - np.repeat(np.cumsum(lengths) - lengths, lengths)
    special = (position == 0) | (position == np.repeat(lengths, lengths) - 1)
    draw = lambda p: (g.random(n) < p) & ~special
    vocabulary = ["[CLS]", "[SEP]", *(f"w{i}" for i in range(40))]
    piece = np.where(position == 0, 0, np.where(special, 1, g.integers(2, len(vocabulary), n)))
    table = pd.DataFrame({
        "question": question, "position": position, "piece": piece, "start": position, "end": position + 1,
        "pos": np.where(special, "", g.choice(["NOUN", "VERB", "DET"], n)),
        "entity": np.where(special, "", g.choice(["PERSON", "ORG", ""], n, p=[0.2, 0.1, 0.7])),
        "capitalised": draw(0.3), "stop": draw(0.3), "punctuation": draw(0.1), "number": draw(0.05),
        "question_word": draw(0.05), "continuation": draw(0.1), "special": special, "rarity": g.random(n),
        "relative_position": position / np.repeat(lengths - 1, lengths),
    })
    questions = pd.DataFrame({
        "n_tokens": lengths, "n_words": lengths - 2, "n_entities": g.integers(0, 4, n_questions),
        **{f"n_{e}": g.integers(0, 2, n_questions) for e in I.QUESTION_ENTITIES},
        "question_word": g.choice(["what", "which", "none"], n_questions),
        "type": g.choice(["bridge", "comparison"], n_questions),
        "level": g.choice(["easy", "medium", "hard"], n_questions),
        "set": np.where(np.arange(n_questions) < n_questions // 3, "test", "dev"), "text": ["x" * 14] * n_questions,
    }, index=[f"q{i}" for i in range(n_questions)])
    flat = torch.from_numpy(g.standard_normal((n, d)) * np.linspace(0.5, 3, d) + np.linspace(-4, 4, d)).float()
    flat[:, 0] += 3 * torch.tensor(table["capitalised"].to_numpy()).float()
    n_test, t_test = n_questions // 3, int(lengths[: n_questions // 3].sum())
    clouds = [QueryCloud(flat[:t_test], torch.from_numpy(lengths[:n_test])),
              QueryCloud(flat[t_test:], torch.from_numpy(lengths[n_test:]))]
    stats_ = C.token_stats(clouds[0])
    return I.Tokens("synthetic", 128, ("test", "dev"), True, clouds, stats_, table, questions, vocabulary)


@pytest.fixture(scope="module")
def tokens():
    return synthetic_tokens()


def test_rule_test_planted(tokens):
    g = np.random.default_rng(2)
    table, n = tokens.table, len(tokens.table)
    rules = I.candidate_rules(table, min_share=0.02)
    capital, person = table["capitalised"].to_numpy(), (table["entity"] == "PERSON").to_numpy()
    z = np.column_stack([
        g.standard_normal(n) + 2.5 * capital,
        g.standard_normal(n) - 0.8 * person,
        g.standard_normal(n),
    ])
    clear, partial, noise = I.rule_test(z, rules, table["question"].to_numpy(), seed=0, min_share=0.02, n_jobs=2)
    assert clear["rule"] == "capitalised" and clear["verdict"] == "clear"
    assert clear["held_out_auc"] == pytest.approx(stats.norm.cdf(2.5 / np.sqrt(2)), abs=0.02)
    share = capital.mean()
    between = 2.5**2 * share * (1 - share)
    assert clear["held_out_variance_explained"] == pytest.approx(between / (1 + between), abs=0.03)
    assert clear["most_variance"]["rule"] == "capitalised"
    assert partial["rule"] == "entity:PERSON" and partial["verdict"] == "partial"
    assert partial["held_out_auc"] == pytest.approx(stats.norm.cdf(-0.8 / np.sqrt(2)), abs=0.02)
    assert noise["verdict"] == "no clear meaning" and abs(noise["held_out_auc"] - 0.5) < 0.1
    assert abs(noise["held_out_variance_explained"]) < 0.01


def test_rule_test_held_out(tokens):
    g = np.random.default_rng(3)
    table = tokens.table
    question, capital = table["question"].to_numpy(), table["capitalised"].to_numpy()
    z = g.standard_normal(len(table)) + 1.5 * capital
    rules = I.Rules.from_flags({"capitalised": capital})
    out = I.rule_test(z[:, None], rules, question, seed=5, min_share=0.02, n_jobs=1)[0]
    n_q = question.max() + 1
    chooses = (np.random.default_rng(5).permutation(n_q) < n_q // 2)[question]
    assert out["tokens_choosing"] == chooses.sum() and out["tokens_held_out"] == (~chooses).sum()
    assert len(set(question[chooses]) & set(question[~chooses])) == 0
    assert out["choosing_auc"] == pytest.approx(auc(z[chooses], capital[chooses]))
    assert out["held_out_auc"] == pytest.approx(auc(z[~chooses], capital[~chooses]))
    fitted = np.where(capital, z[chooses & capital].mean(), z[chooses & ~capital].mean())
    held = z[~chooses]
    want = 1 - ((held - fitted[~chooses]) ** 2).sum() / ((held - held.mean()) ** 2).sum()
    assert out["held_out_variance_explained"] == pytest.approx(want)
    assert out["mean_when_true"] == pytest.approx(z[~chooses & capital].mean())


def test_rare_rules_are_not_candidates(tokens):
    g = np.random.default_rng(4)
    table, n = tokens.table, len(tokens.table)
    rare = np.zeros(n, dtype=bool)
    rare[g.choice(n, 30, replace=False)] = True
    z = (g.standard_normal(n) + 50 * rare)[:, None]
    rules = I.Rules.from_flags({"rare": rare, "capitalised": table["capitalised"].to_numpy()})
    out = I.rule_test(z, rules, table["question"].to_numpy(), min_share=0.01, n_jobs=1)[0]
    assert out["rule"] == "capitalised" and out["candidates"] == 1 and out["verdict"] == "no clear meaning"


def test_candidate_rules(tokens):
    table = tokens.table
    single, _ = I.token_properties(table)
    rules = I.candidate_rules(table, min_share=0.02)
    assert rules.names[: len(single.names)] == single.names and "special token" in single.names
    assert "pos:NOUN & capitalised" in rules.names and "first third of the question" in rules.names
    assert "pos:NOUN & pos:VERB" not in rules.names
    assert "capitalised & number" not in rules.names
    both = (table["pos"] == "NOUN").to_numpy() & table["capitalised"].to_numpy()
    assert np.array_equal(rules.matrix[:, rules.names.index("pos:NOUN & capitalised")].toarray().ravel(), both)


def test_verdict_thresholds():
    assert [I.verdict(a) for a in (0.80, 0.20, 0.97, 0.03)] == ["clear"] * 4
    assert [I.verdict(a) for a in (0.79, 0.65, 0.35, 0.21)] == ["partial"] * 4
    assert [I.verdict(a) for a in (0.64, 0.5, 0.36)] == ["no clear meaning"] * 3


def test_cards_scale_invariant(tokens):
    d = len(tokens.stats[0])
    basis = torch.cat([I.one_hot([0], d), -4 * I.one_hot([0], d)], 1)
    column, direction = I.cards(tokens, basis, ["col0", "minus"], n_jobs=2)
    assert column["direction"]["column"] == 0 and column["direction"]["scale"] == pytest.approx(1.0)
    assert direction["direction"]["scale"] == pytest.approx(4.0)
    assert direction["direction"]["largest_weights"] == [[0, pytest.approx(-1.0)]]
    assert column["description"]["rule"] == "capitalised" and column["description"]["verdict"] == "clear"
    assert direction["description"]["held_out_auc"] == pytest.approx(1 - column["description"]["held_out_auc"])
    assert column["probes"]["auc"]["capitalised"] > 0.9 and abs(column["probes"]["auc"]["number"] - 0.5) < 0.1

    z = tokens.z(I.one_hot([0], d))[:, 0]
    z = z / z[: len(tokens.clouds[0].flat)].std()
    high, low = column["tokens"]["highest"], column["tokens"]["lowest"]
    assert [t["z"] for t in high] == pytest.approx(np.sort(z)[::-1][: I.TOP]) and low[0]["z"] == pytest.approx(z.min())
    assert [t["z"] for t in direction["tokens"]["lowest"]] == pytest.approx([-t["z"] for t in high])
    top = tokens.table.iloc[int(z.argmax())]
    assert high[0]["question_id"] == f"q{top['question']}" and high[0]["position"] == top["position"]
    assert high[0]["question"] == "x" * top["start"] + "[[x]]" + "x" * (13 - top["start"])
    assert all(tokens.table["capitalised"].to_numpy()[np.argsort(z)[-I.TOP :]])

    piece = tokens.table["piece"].to_numpy()
    best = column["word_pieces"]["highest"][0]
    assert best["mean_z"] == pytest.approx(z[piece == tokens.vocabulary.index(best["piece"])].mean())
    assert best["count"] == (piece == tokens.vocabulary.index(best["piece"])).sum()
    assert set(column["questions"]) == {"all", "test", "dev"} and column["questions"]["test"]["questions"] == 200
    summaries = C.summaries(tokens.clouds[1], *tokens.stats)[:, :, 0].numpy()
    dev = tokens.questions[tokens.questions["set"] == "dev"]
    want = [stats.spearmanr(s, dev["n_tokens"])[0] for s in summaries]
    assert column["questions"]["dev"]["spearman"]["n_tokens"] == pytest.approx(want, abs=1e-6)
    want = auc(summaries[0], (dev["type"] == "comparison").to_numpy())
    assert column["questions"]["dev"]["auc"]["type: comparison"][0] == pytest.approx(want, abs=1e-6)
    mix = column["question_mix"]
    assert mix["test"]["questions"] == 200 and sum(mix["dev"]["level"].values()) == 400


def test_probe_all_is_one_row_per_column(tokens):
    out = I.probe_all(tokens, block=4, n_jobs=2)
    got = np.array(out["auc"])
    rules, (single, continuous) = I.candidate_rules(tokens.table), I.token_properties(tokens.table)
    assert out["yes_no"] == rules.names and out["yes_no"][: out["properties"]] == single.names
    assert got.shape == (6, len(rules.names)) and np.array(out["spearman"]).shape == (6, 2)
    assert out["description"][0]["rule"] == "capitalised" and sum(out["verdicts"].values()) == 6
    want, rho = I.probes(tokens.z(torch.eye(6, dtype=torch.float64)), rules, continuous, n_jobs=1)
    assert np.allclose(got, want.T, atol=1e-4) and np.allclose(out["spearman"], rho.T, atol=1e-4)

    card = I.cards(tokens, I.one_hot([0, 3], 6), ["col0", "col3"], n_jobs=2, reference=out)[0]
    assert card["description"]["share_of_columns_as_strong"] == pytest.approx(1 / 6)
    assert card["probes"]["share_of_columns_as_strong"]["capitalised"] == pytest.approx(1 / 6)
    assert card["description"]["verdicts_of_all_columns"] == out["verdicts"]


def test_a_single_direction_is_one_column(tokens):
    d = len(tokens.stats[0])
    basis = torch.randn(d, 2, generator=torch.Generator().manual_seed(0), dtype=torch.float64)
    assert np.array_equal(tokens.z(basis[:, 0]), tokens.z(basis[:, :1]))


def test_load_tokens(monkeypatch):
    want = synthetic_tokens(n_questions=60)
    lengths = torch.cat([q.lengths for q in want.clouds]).numpy()
    by_set = want.questions["set"].to_numpy()[want.table["question"].to_numpy()]
    first = {"test": 0, "dev": int((want.questions["set"] == "test").sum())}
    tables = {s: want.table[by_set == s].drop(columns="relative_position") for s in first}
    tables = {s: t.assign(question=t["question"] - first[s]) for s, t in tables.items()}
    questions = {s: want.questions[want.questions["set"] == s].drop(columns=["set", "text"]) for s in first}
    clouds = dict(zip(want.sets, want.clouds))

    def cloud(encoder: str, name: str):
        if name not in clouds:
            raise FileNotFoundError(name)
        return list(questions[name].index), clouds[name]

    class Vocabulary:
        def __len__(self) -> int:
            return len(want.vocabulary)

        def convert_ids_to_tokens(self, ids: list[int]) -> list[str]:
            return [want.vocabulary[i] for i in ids]

    monkeypatch.setattr(C, "cloud", cloud)
    monkeypatch.setattr(I, "token_table", lambda name, limit: (tables[name].copy(), questions[name].copy()))
    monkeypatch.setattr(I, "load_queries", lambda: dict(zip(want.questions.index, want.questions["text"])))
    monkeypatch.setattr(I, "_tokenizer", Vocabulary)

    got = I.load_tokens(C.BASE)
    assert got.sets == ("test", "dev") and got.vocabulary == want.vocabulary
    pd.testing.assert_frame_equal(got.table, want.table)
    pd.testing.assert_frame_equal(got.questions, want.questions)
    assert torch.equal(got.stats[0], want.stats[0]) and torch.equal(got.stats[1], want.stats[1])

    inner = I.load_tokens(C.BASE, special=False)
    keep = ~want.table["special"].to_numpy()
    assert not inner.table["special"].any() and len(inner.table) == keep.sum() == sum(len(q.flat) for q in inner.clouds)
    assert inner.table["piece"].tolist() == want.table["piece"][keep].tolist()
    assert torch.equal(torch.cat([q.flat for q in inner.clouds]), torch.cat([q.flat for q in want.clouds])[keep])
    position, n = want.table["position"].to_numpy()[keep], np.repeat(lengths, lengths)[keep]
    assert np.allclose(inner.table["relative_position"], (position - 1) / (n - 3))
    mu, sd = C.token_stats(C.without_special(want.clouds[0]))
    assert torch.equal(inner.stats[0], mu) and torch.equal(inner.stats[1], sd)


def test_principal_axes_whiten_the_tokens():
    g = torch.Generator().manual_seed(0)
    n, d, r = 20_000, 8, 3
    sources = torch.empty(n, r, dtype=torch.float64).exponential_(generator=g) - 1
    mixing = torch.randn(r, d, generator=g, dtype=torch.float64)
    x = sources @ mixing + 0.01 * torch.randn(n, d, generator=g, dtype=torch.float64) + 5
    q = QueryCloud(x.float(), torch.full((n // 10,), 10))
    stats_ = C.token_stats(q)
    z = (q.flat.double() - stats_[0]) / stats_[1]

    values, vectors = I.principal_axes(q, stats_, block=3000)
    assert torch.all(values[:-1] >= values[1:]) and values.sum().item() == pytest.approx(d)
    assert values[:r].sum().item() > 0.99 * d
    white = vectors[:, :r] / values[:r].sqrt()
    assert torch.allclose(torch.cov((z @ white).T, correction=0), torch.eye(r, dtype=torch.float64), atol=1e-6)

    features = C.summaries(q, *stats_, basis=white)
    assert features.shape == (5, len(q), r)
