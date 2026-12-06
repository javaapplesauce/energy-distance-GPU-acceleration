import numpy as np
import pytest
import torch

from edgpu import components as C
from edgpu.encode import QueryCloud

DIM = 12


@pytest.fixture(scope="module")
def cloud():
    """Ragged token clouds whose columns have very different offsets and scales, like the real ones."""
    g = torch.Generator().manual_seed(0)
    lengths = torch.tensor([3, 4, 9, 6, 21, 5, 12, 7, 3, 16])
    scale, offset = torch.logspace(-1, 1, DIM), torch.linspace(-20, 20, DIM)
    return QueryCloud(offset + scale * torch.randn(int(lengths.sum()), DIM, generator=g), lengths)


def z_scored(q, mu, sd):
    return [(x.double() - mu) / sd for x in q.clouds()]


def test_z_scored_columns_have_mean_0_and_sd_1(cloud):
    z = torch.cat(z_scored(cloud, *C.token_stats(cloud)))
    assert torch.allclose(z.mean(0), torch.zeros(DIM, dtype=torch.float64), atol=1e-9)
    assert torch.allclose(z.std(0, unbiased=False), torch.ones(DIM, dtype=torch.float64), atol=1e-9)
    assert torch.allclose(torch.stack(C.token_stats(cloud, block=7)), torch.stack(C.token_stats(cloud)))


def test_per_question_weighting_centres_the_question_means(cloud):
    mu, sd = C.token_stats(cloud, per_question=True)
    z = z_scored(cloud, mu, sd)
    assert torch.allclose(torch.stack([x.mean(0) for x in z]).mean(0), torch.zeros(DIM, dtype=torch.float64), atol=1e-9)
    assert torch.allclose(torch.stack([(x**2).mean(0) for x in z]).mean(0), torch.ones(DIM, dtype=torch.float64), atol=1e-9)


def test_without_special_drops_first_and_last_token(cloud):
    inner = C.without_special(cloud)
    assert inner.lengths.tolist() == (cloud.lengths - 2).tolist()
    for a, b in zip(inner.clouds(), cloud.clouds()):
        assert torch.equal(a, b[1:-1])


@pytest.mark.parametrize("block", [4096, 3])
def test_summaries_equal_a_plain_loop(cloud, block):
    mu, sd = C.token_stats(cloud)
    got = C.summaries(cloud, mu, sd, block=block)
    for i, z in enumerate(z_scored(cloud, mu, sd)):
        want = [z.mean(0), z.std(0, unbiased=False), z.max(0).values, z.min(0).values, (z.abs() > 2).double().mean(0)]
        for k, w in enumerate(want):
            assert torch.allclose(got[k, i].double(), w, atol=1e-5), (C.SUMMARIES[k], i)
    x = C.feature_matrix(got)
    names = C.feature_names(DIM)
    assert x.shape == (len(cloud), 5 * DIM) and len(names) == 5 * DIM
    assert names[2 * DIM + 4] == "max:4" and np.array_equal(x[:, 2 * DIM + 4], got[2, :, 4].numpy())


def test_winners_and_consistent_rule():
    d = np.array([[0.3, -0.2, 0.0, 0.5, 0.1, -0.1],
                  [0.1, -0.2, 0.0, -0.5, 0.2, -0.3],
                  [0.2, -0.1, 0.0, 0.0, 0.0, -0.2],
                  [0.4, 0.3, 0.0, 0.0, 0.3, -0.1]])
    assert C.winners(d).tolist() == [1, -1, 0, 0, 1, -1]  # sign of the mean; exact cancellation is a tie
    assert C.winners(d, consistent=True).tolist() == [1, 0, 0, 0, 1, -1]  # 3 of 4 and never the other
    assert C.winners(d[0]).tolist() == [1, -1, 0, 1, 1, -1]


def test_null_labels_use_the_same_models_and_cancel_the_method():
    for name in ("null-flip-seed", "null-flip-cross"):
        terms = C.LABELS[name].terms
        assert C.LABELS[name].null and sum(s for s, _ in terms) == 0
        assert {p for _, p in terms} == set(C.SCALE100)
    used = lambda pairs: {r for p in pairs for r in C.PAIRS[p]}
    assert used(C.SEEDS100) == used(C.SCALE100)  # pooled seed null: the same eight models
    for name, lab in C.LABELS.items():
        for _, pair in lab.terms:
            a, b = (C.RUNS[r] for r in C.PAIRS[pair])
            same_method = a.sim == b.sim
            assert same_method == pair.endswith(("-seeds", "-gpus"))
            assert not same_method or lab.null, name
            if not same_method:  # matched: ED against cosine, same token limit and seed
                assert (a.sim, b.sim, a.max_seq_len) == ("ed", "cos", b.max_seq_len)
                assert a.model.replace("ed-", "cos-", 1) == b.model


def test_agreement_and_ceiling():
    w1 = np.array([1, 1, -1, -1, 0, 1, -1, 1])
    w2 = np.array([1, -1, -1, 1, 1, 1, -1, 0])
    a = C.agreement(w1, w2)
    assert a["n"] == 6 and a["same"] == pytest.approx(4 / 6) and a["kappa"] == pytest.approx(1 / 3)
    # Two labels that each match the truth with probability p agree with p^2 + (1-p)^2.
    for p in (0.5, 0.6, 0.74, 1.0):
        assert C.ceiling(p * p + (1 - p) ** 2) == pytest.approx(p)


def test_singular_features(cloud):
    mu, sd = C.token_stats(cloud)
    f, names = C.singular_features(cloud, mu, sd, k=4)
    assert f.shape == (len(cloud), 10) and names[0] == "sv1" and names[-1] == "effective_rank"
    z = z_scored(cloud, mu, sd)[0]  # 3 tokens: 3 singular values, the 4th slot stays 0
    s = torch.linalg.svdvals(z)
    assert np.allclose(f[0, :3], s.numpy()) and f[0, 3] == 0
    assert f[0, 8] == pytest.approx(float(z.norm())) and f[0, 4:8].sum() == pytest.approx(1.0)


def test_benjamini_hochberg():
    p = np.array([0.001, 0.008, 0.039, 0.041, 0.042, 0.06, 0.074, 0.205, 0.212, 0.216])
    assert C.benjamini_hochberg(p, 0.05).tolist() == [True, True] + [False] * 8
    assert not C.benjamini_hochberg(np.full(5, 0.5)).any()


def test_summaries_in_a_rotated_basis(cloud):
    mu, sd = C.token_stats(cloud)
    g = torch.Generator().manual_seed(2)
    basis = torch.randn(DIM, 4, generator=g, dtype=torch.float64)
    got = C.summaries(cloud, mu, sd, basis=basis)
    assert got.shape == (5, len(cloud), 4)
    for i, z in enumerate(z_scored(cloud, mu, sd)):
        r = z @ basis
        assert torch.allclose(got[0, i].double(), r.mean(0), atol=1e-5)
        assert torch.allclose(got[2, i].double(), r.max(0).values, atol=1e-5)
