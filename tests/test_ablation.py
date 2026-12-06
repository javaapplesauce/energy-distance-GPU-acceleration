import numpy as np
import pytest
import torch

from edgpu import ablation as A
from edgpu.encode import QueryCloud
from edgpu.energy import reference_scores

DIM, N_DOCS = 16, 60
SIMS = ["ed", "cos"]


@pytest.fixture(scope="module")
def data():
    """Ragged query clouds, passages, and one or two relevant passages per question. Queries
    and passages sit around different centres, as the real ones do."""
    g = torch.Generator().manual_seed(0)
    shared = torch.randn(DIM, generator=g)
    lengths = torch.tensor([3, 9, 4, 14, 6, 21, 5, 12, 7, 3, 16, 8])
    flat = shared + 0.6 * torch.randn(int(lengths.sum()), DIM, generator=g)
    docs = 0.7 * shared + 0.4 * torch.randn(N_DOCS, DIM, generator=g)
    relevant = torch.stack([torch.randperm(N_DOCS, generator=g)[:2] for _ in lengths])
    relevant[3, 1] = relevant[8, 1] = -1  # two questions with a single relevant passage
    return QueryCloud(flat, lengths), docs, relevant


def reference_margins(sim, cloud, docs, relevant):
    """Margin and best wrong passage from the literal float64 formulas, one question at a time."""
    if sim == "ed":
        scores = reference_scores(cloud.clouds(), docs)
    else:
        q = torch.stack([c.double().mean(0) for c in cloud.clouds()])
        scores = torch.nn.functional.cosine_similarity(q[:, None, :], docs.double()[None, :, :], dim=-1)
    margin, best = [], []
    for s, rel in zip(scores, relevant):
        rel = rel[rel >= 0]
        wrong = s.clone()
        wrong[rel] = -torch.inf
        margin.append(s[rel].mean() - wrong.max())
        best.append(wrong.argmax())
    return torch.stack(margin), torch.stack(best)


def test_relevant_rows_pads_with_minus_one():
    qrels = {"q1": {"b": 1, "c": 1}, "q2": {"a": 1, "c": 0}}
    assert A.relevant_rows(qrels, ["q2", "q1"], ["a", "b", "c"]).tolist() == [[0, -1], [1, 2]]


@pytest.mark.parametrize("sim", SIMS)
def test_exact_margins_match_the_literal_formulas(data, sim):
    cloud, docs, relevant = data
    want, want_best = reference_margins(sim, cloud, docs, relevant)
    for budget_gb in (3.0, 1e-5):  # the second forces one question per batch
        margin, best = A.exact_margins(sim, cloud, docs, relevant, budget_gb=budget_gb)
        assert torch.allclose(margin, want, atol=1e-10, rtol=0)
        assert torch.equal(best, want_best)


@pytest.mark.parametrize("sim", SIMS)
def test_top_wrong_is_the_ranking_without_relevant_passages(data, sim):
    cloud, docs, relevant = data
    wrong = A.top_wrong(sim, cloud, docs, relevant, n_wrong=5)
    assert wrong.shape == (len(cloud), 5)
    assert torch.equal(wrong[:, 0], reference_margins(sim, cloud, docs, relevant)[1])
    assert not (wrong[:, :, None] == relevant[:, None, :]).any()
    everything = A.top_wrong(sim, cloud, docs, relevant, n_wrong=N_DOCS)  # more than the corpus holds
    assert (everything >= 0).sum(1).tolist() == (N_DOCS - (relevant >= 0).sum(1)).tolist()
    assert (everything[:, -1] == -1).all()


def test_ablate_sets_one_column_to_its_averages(data):
    cloud, docs, _ = data
    q, d = A.ablate(cloud, docs, 5)
    assert torch.allclose(q.flat[:, 5], cloud.flat[:, 5].mean().expand(len(q.flat)))
    assert torch.allclose(d[:, 5], docs[:, 5].mean().expand(N_DOCS))
    keep = torch.arange(DIM) != 5
    assert torch.equal(q.flat[:, keep], cloud.flat[:, keep]) and torch.equal(d[:, keep], docs[:, keep])
    assert not torch.equal(cloud.flat[:, 5], q.flat[:, 5])  # the originals are untouched


@pytest.mark.parametrize("sim", SIMS)
@pytest.mark.parametrize("budget_gb", [3.0, 1e-5])
def test_ablation_equals_full_rescoring_when_every_passage_is_a_candidate(data, sim, budget_gb):
    cloud, docs, relevant = data
    wrong = A.top_wrong(sim, cloud, docs, relevant, n_wrong=N_DOCS)
    change, margin = A.ablation_changes(sim, cloud, docs, relevant, wrong, budget_gb=budget_gb)
    exact, _ = A.exact_ablation_changes(sim, cloud, docs, relevant, range(DIM))
    assert change.shape == (len(cloud), DIM) and change.dtype == torch.float32
    assert torch.allclose(change.double(), exact, atol=1e-7, rtol=0)  # float32 storage of the result
    assert torch.allclose(margin, A.exact_margins(sim, cloud, docs, relevant)[0], atol=1e-10, rtol=0)
    assert exact.abs().mean() > 1e-3  # the comparison is not between zeros


@pytest.mark.parametrize("sim", SIMS)
def test_ablation_with_few_candidates_errs_only_when_the_best_wrong_passage_escapes(data, sim):
    cloud, docs, relevant = data
    wrong = A.top_wrong(sim, cloud, docs, relevant, n_wrong=2)
    change, _ = A.ablation_changes(sim, cloud, docs, relevant, wrong)
    exact, exact_wrong = A.exact_ablation_changes(sim, cloud, docs, relevant, range(DIM))
    outside = ~(exact_wrong[:, :, None] == wrong[:, None, :]).any(-1)
    off = change.double() - exact
    assert outside.any() and not outside.all()
    assert off[~outside].abs().max() < 1e-7
    assert (off[outside] > 0).all()  # a missed wrong passage can only make the margin look better
    report = A.validation(change, wrong, exact, exact_wrong, range(DIM))
    assert report["share_best_wrong_outside_candidates"] == pytest.approx(outside.double().mean().item())
    assert report["max_abs_discrepancy"] == pytest.approx(off.abs().max().item())
    assert report["max_abs_discrepancy_best_wrong_inside"] < 1e-7


def test_ablation_is_finite_when_a_token_equals_a_passage(data):
    """A one-token question whose token is its relevant passage, and a column that is constant
    everywhere: their distance is 0 before and after ablation, which once divided 0 by 0."""
    cloud, docs, relevant = data
    flat, docs = cloud.flat.clone(), docs.clone()
    flat[:, 2] = docs[:, 2] = 0.25
    cloud = QueryCloud(torch.cat([docs[7:8], flat]), torch.cat([torch.tensor([1]), cloud.lengths]))
    relevant = torch.cat([torch.tensor([[7, -1]]), relevant])
    wrong = A.top_wrong("ed", cloud, docs, relevant, n_wrong=N_DOCS)
    change, _ = A.ablation_changes("ed", cloud, docs, relevant, wrong)
    exact, _ = A.exact_ablation_changes("ed", cloud, docs, relevant, range(DIM))
    assert change.isfinite().all()
    assert torch.allclose(change.double(), exact, atol=1e-7, rtol=1e-6)
    assert (change[:, 2] == 0).all()  # a constant column has nothing to lose


@pytest.mark.parametrize("sim", SIMS)
def test_float32_ablation_agrees_with_float64(data, sim):
    cloud, docs, relevant = data
    wrong = A.top_wrong(sim, cloud, docs, relevant, n_wrong=10)
    single, _ = A.ablation_changes(sim, cloud, docs, relevant, wrong, dtype=torch.float32)
    double, _ = A.ablation_changes(sim, cloud, docs, relevant, wrong)
    assert torch.allclose(single, double, atol=2e-5, rtol=0)


@pytest.mark.parametrize("sim", SIMS)
def test_split_adds_up_to_the_score_margin(data, sim):
    cloud, docs, relevant = data
    margin, wrong = A.exact_margins(sim, cloud, docs, relevant)  # from energy_scores / cosine_scores
    parts = A.split_margin(sim, cloud, docs, relevant, wrong)
    assert parts.shape == (len(cloud), DIM)
    assert torch.allclose(parts.sum(1), margin, atol=1e-12, rtol=0)
    assert torch.allclose(parts.sum(1), reference_margins(sim, cloud, docs, relevant)[0], atol=1e-12, rtol=0)
    assert torch.allclose(A.split_margin(sim, cloud, docs, relevant, wrong, batch_rows=1), parts, atol=1e-13, rtol=0)
    single = A.split_margin(sim, cloud, docs, relevant, wrong, dtype=torch.float32)
    assert torch.allclose(single.sum(1), margin, atol=2e-5, rtol=0)


def test_split_holds_against_any_wrong_passage(data):
    cloud, docs, relevant = data
    wrong = torch.tensor([(int(r.max()) + 1) % N_DOCS for r in relevant])
    wrong[0] = [j for j in range(N_DOCS) if j not in relevant[0].tolist()][0]
    scores = reference_scores(cloud.clouds(), docs)
    for q in range(len(cloud)):
        rel = relevant[q][relevant[q] >= 0]
        if wrong[q] in rel:
            continue
        parts = A.split_margin("ed", cloud, docs, relevant, wrong)[q]
        assert parts.sum().item() == pytest.approx((scores[q, rel].mean() - scores[q, wrong[q]]).item(), abs=1e-12)


def test_column_summary_is_mean_standard_error_and_mean_absolute_value():
    m = np.random.default_rng(0).normal(0.3, 1.0, (50, 4))
    s = A.column_summary(torch.from_numpy(m).float())
    assert np.allclose(s["mean"], m.mean(0), atol=1e-6)
    assert np.allclose(s["se"], m.std(0, ddof=1) / np.sqrt(50), atol=1e-6)
    assert np.allclose(s["mean_abs"], np.abs(m).mean(0), atol=1e-6)


def test_compare_columns_finds_planted_columns_and_not_random_ones():
    rng = np.random.default_rng(0)
    m = rng.normal(0, 1, (400, 200))
    planted = [3, 50, 51, 120, 199]
    m[:, planted] = m[:, planted] * 1.5 - 0.3  # larger effects, and a negative mean
    got = A.compare_columns(m, planted, n_random=500)
    assert got["columns"] == planted and got["n_random"] == 500
    assert got["mean_abs"]["listed"] == pytest.approx(np.abs(m[:, planted]).mean())
    assert got["mean_abs"]["share_random_at_least"] < 0.01
    assert got["mean"]["share_random_at_most"] < 0.01
    assert got == A.compare_columns(m, planted, n_random=500)  # same seed, same answer

    # Random columns of a matrix without planted effects: the one-sided share is a p-value, so
    # it falls below 0.05 about once in twenty.
    null = rng.normal(0, 1, (400, 200)) * rng.uniform(0.5, 2, 200)
    shares = []
    for seed in range(200):
        got = A.compare_columns(null, rng.choice(200, 5, replace=False), n_random=200, seed=seed)
        shares.append(got["mean_abs"]["share_random_at_least"])
    assert 0.01 <= np.mean(np.array(shares) <= 0.05) <= 0.10
    assert 0.4 < np.mean(shares) < 0.6


def test_compare_columns_refuses_input_that_would_give_a_meaningless_share():
    m = np.random.default_rng(3).normal(0, 1, (40, 10))
    for columns in ([], [10], [-1]):  # no column; one past the last; an index that would wrap round to the last
        with pytest.raises(ValueError):
            A.compare_columns(m, columns)
    m[5, 2] = np.nan  # no random set containing column 2 would count as "at least as large"
    with pytest.raises(ValueError):
        A.compare_columns(m, [0, 1])


def test_by_winner_refuses_a_side_with_fewer_than_two_questions():
    m = np.random.default_rng(4).normal(0, 1, (12, 3))
    for w in (np.array([1] * 6 + [0] * 6), np.array([1] * 6 + [-1] + [0] * 5)):  # a 0/1 label; a single cosine winner
        with pytest.raises(ValueError):
            A.by_winner(m, w)


def test_by_winner_splits_the_questions():
    rng = np.random.default_rng(1)
    m, w = rng.normal(0, 1, (30, 3)), np.array([1] * 12 + [-1] * 10 + [0] * 8)
    got = A.by_winner(m, w)
    assert (got["n_ed_winners"], got["n_cos_winners"]) == (12, 10)
    assert np.allclose(got["ed_winners"]["mean"], m[:12].mean(0))
    assert np.allclose(got["cos_winners"]["mean_abs"], np.abs(m[12:22]).mean(0))
    assert np.allclose(got["difference"]["mean"], m[:12].mean(0) - m[12:22].mean(0))
    se = np.sqrt(m[:12].var(0, ddof=1) / 12 + m[12:22].var(0, ddof=1) / 10)
    assert np.allclose(got["difference"]["se"], se)
    assert got["n_columns_beyond_1.96_se"] == (np.abs(m[:12].mean(0) - m[12:22].mean(0)) > 1.96 * se).sum()


def test_decomposition_parts_add_up_to_the_pair_difference():
    rng = np.random.default_rng(2)
    ed_model = {s: rng.uniform(0, 1, 500) for s in A.SCORINGS}
    cos_model = {s: rng.uniform(0, 1, 500) for s in A.SCORINGS}
    got = A.decompose(ed_model, cos_model)
    total = ed_model["ed"] - cos_model["cos"]
    assert got["total"]["mean"] == pytest.approx(total.mean())
    half = 1.96 * total.std(ddof=1) / np.sqrt(500)
    assert got["total"]["ci95"] == pytest.approx([total.mean() - half, total.mean() + half])
    for order in got["orders"].values():
        assert sum(order[part]["mean"] for part in ("tokens", "distance", "weights")) == pytest.approx(total.mean())
        assert order["sum_of_parts"] == pytest.approx(total.mean())
        assert order["max_abs_residual"] < 1e-12
    in_ed, in_cos = got["orders"]["scoring_changed_in_ed_model"], got["orders"]["scoring_changed_in_cos_model"]
    assert in_ed["tokens"] == A.scoring_contrasts(ed_model)["tokens"]
    assert in_cos["distance"] == A.scoring_contrasts(cos_model)["distance"]
    assert in_ed["weights"] == got["weights"]["cos"] and in_cos["weights"] == got["weights"]["ed"]
    assert got["weights"]["centre"]["mean"] == pytest.approx((ed_model["centre"] - cos_model["centre"]).mean())


def test_matched_random_sets_follow_the_listed_columns_spread():
    rng = np.random.default_rng(0)
    spread = np.linspace(0.1, 3.0, 60)
    effect = rng.normal(size=(500, 60)) * spread  # effect grows with spread, nothing else
    top = list(range(30, 60, 2))  # every other column of the high-spread half
    plain, matched = A.compare_columns(effect, top), A.compare_columns(effect, top, matched_on=spread, bins=2)
    assert plain["mean_abs"]["share_random_at_least"] < 0.01  # beats random sets by spread alone
    assert matched["matched"] and 0.05 < matched["mean_abs"]["share_random_at_least"] < 0.95
    planted = effect.copy()
    planted[:, top] *= 1.5
    assert A.compare_columns(planted, top, matched_on=spread, bins=2)["mean_abs"]["share_random_at_least"] < 0.01


def test_by_winner_with_the_margin_fitted_out():
    rng = np.random.default_rng(1)
    margin = rng.normal(size=2000)
    w = np.where(margin + rng.normal(size=2000) > 0, 1, -1)  # the label follows the margin
    matrix = np.outer(margin, rng.uniform(0.5, 1.0, 40)) + rng.normal(size=(2000, 40))
    assert A.by_winner(matrix, w)["n_columns_beyond_1.96_se"] > 30
    assert A.by_winner(matrix, w, margin)["n_columns_beyond_1.96_se"] <= 8
