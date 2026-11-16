import pytest
import torch

from edgpu.encode import QueryCloud
from edgpu.energy import cross_term, energy_scores, query_self_term, reference_scores
from edgpu.retrieve import retrieve, retrieve_reference

from prior_impl import energy_distance as prior_energy_distance

# cuda:1 is a 2080 Ti that does not drive the display.
DEVICES = ["cpu"] + ([f"cuda:{min(1, torch.cuda.device_count() - 1)}"] if torch.cuda.is_available() else [])
DIM, N_DOCS = 96, 300


@pytest.fixture(scope="module")
def data():
    """Ragged query clouds and documents with roughly the scale of DistilBERT vectors."""
    g = torch.Generator().manual_seed(0)
    shared = torch.randn(DIM, generator=g)  # real embeddings share a large common component
    lengths = torch.tensor([1, 2, 3, 5, 8, 13, 20, 20, 7, 4, 16, 9])
    flat = shared + 0.6 * torch.randn(int(lengths.sum()), DIM, generator=g)
    docs = shared + 0.3 * torch.randn(N_DOCS, DIM, generator=g)
    return QueryCloud(flat, lengths), docs


def padded_all(cloud):
    return cloud.padded(torch.arange(len(cloud)))


def test_padded_keeps_every_token(data):
    cloud, _ = data
    x, mask = padded_all(cloud)
    assert mask.sum(1).tolist() == cloud.lengths.tolist()
    for q, c in enumerate(cloud.clouds()):
        assert torch.equal(x[q][mask[q]], c)
        assert torch.equal(cloud.cloud(q), c)


@pytest.mark.parametrize("device", DEVICES)
def test_kernel_matches_reference(data, device):
    cloud, docs = data
    x, mask = padded_all(cloud)
    got = energy_scores(x.to(device), mask.to(device), docs.to(device)).double().cpu()
    want = reference_scores(cloud.clouds(), docs)
    assert torch.allclose(got, want, rtol=0, atol=1e-4)
    assert torch.equal(got.argsort(1, descending=True)[:, :10], want.argsort(1, descending=True)[:, :10])


@pytest.mark.parametrize("device", DEVICES)
def test_kernel_matches_prior_implementation(data, device):
    cloud, docs = data
    x, mask = padded_all(cloud)
    ours = energy_scores(x.to(device), mask.to(device), docs.to(device))
    theirs = prior_energy_distance(x.to(device), docs.to(device), mask.long().to(device))
    assert torch.allclose(ours, theirs, rtol=0, atol=1e-4)


def test_padding_is_ignored(data):
    cloud, docs = data
    x, mask = padded_all(cloud)
    garbage = x.clone()
    garbage[~mask] = 1e3
    assert torch.allclose(energy_scores(garbage, mask, docs), energy_scores(x, mask, docs), rtol=0, atol=1e-4)


def test_token_order_does_not_matter(data):
    cloud, docs = data
    shuffled = [c[torch.randperm(len(c), generator=torch.Generator().manual_seed(1))] for c in cloud.clouds()]
    a = reference_scores(cloud.clouds(), docs)
    b = reference_scores(shuffled, docs)
    assert torch.allclose(a, b, rtol=0, atol=1e-10)


def test_distance_is_nonnegative_and_zero_for_identical_point(data):
    cloud, docs = data
    assert (-reference_scores(cloud.clouds(), docs)).min() >= -1e-12
    x = docs[:1].clone()[None]  # one query made of one token that equals document 0
    mask = torch.ones(1, 1, dtype=torch.bool)
    assert abs(float(energy_scores(x, mask, docs)[0, 0])) < 1e-2  # sqrt of float32 round-off near zero


def test_self_term_shifts_scores_but_not_rankings(data):
    cloud, docs = data
    x, mask = padded_all(cloud)
    full = energy_scores(x, mask, docs)
    cross_only = -2 * cross_term(x, mask, docs)
    shift = full - cross_only
    assert torch.allclose(shift, shift[:, :1].expand_as(shift), rtol=0, atol=1e-4)  # constant per query
    assert torch.equal(full.argsort(1), cross_only.argsort(1))
    assert torch.allclose(shift[:, 0].double(), query_self_term(x, mask), rtol=0, atol=1e-4)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("sim", ["ed", "cos"])
def test_retrieve_matches_reference(data, device, sim):
    cloud, docs = data
    want_s, want_i = retrieve_reference(sim, cloud, docs, k=10)
    # Small batches and a tiny memory budget force many query batches and document chunks.
    got_s, got_i = retrieve(sim, cloud, docs, k=10, device=device, batch_queries=5, budget_gb=1e-5)
    assert torch.equal(got_i, want_i)
    assert torch.allclose(got_s.double(), want_s, rtol=0, atol=1e-4)


@pytest.mark.parametrize("sim", ["ed", "cos"])
def test_retrieve_does_not_depend_on_chunking(data, sim):
    cloud, docs = data
    one_s, one_i = retrieve(sim, cloud, docs, k=20, batch_queries=64, budget_gb=1.0)
    many_s, many_i = retrieve(sim, cloud, docs, k=20, batch_queries=3, budget_gb=1e-5)
    assert torch.equal(one_i, many_i)
    assert torch.allclose(one_s, many_s, rtol=0, atol=1e-5)
