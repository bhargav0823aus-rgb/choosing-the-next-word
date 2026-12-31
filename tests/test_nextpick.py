import pytest
import torch

from nextpick.decode import beam, greedy, leftover, sample, shape_scores, speculative
from nextpick.model import GPT, cut


def tiny(seed, vocab=6, size=16):
    torch.manual_seed(seed)
    model = GPT(vocab, size, 2, 2, 64).eval()
    with torch.no_grad():
        model.words.mul_(25)  # stronger opinions than a fresh model has
    return model


START = torch.tensor([[1, 4, 2]])


def test_cache_and_cutting_back():
    model, ids = tiny(0, 50), torch.randint(50, (1, 12))
    caches = model.new_caches()
    model(ids[:, :9], caches)
    cut(caches, 5)
    assert torch.allclose(model(ids)[:, 5:], model(ids[:, 5:], caches), atol=1e-4)


def test_never_looks_ahead():
    model, a = tiny(0, 50), torch.randint(50, (1, 10))
    b = a.clone()
    b[0, 7:] = (a[0, 7:] + 1) % 50
    assert torch.allclose(model(a)[:, :7], model(b)[:, :7], atol=1e-4)


def test_sampling_follows_the_chances():
    model, rng = tiny(1), torch.Generator().manual_seed(0)
    out = sample(model, START.expand(4000, -1), 1, rng, heat=0.7)[:, 3]
    truth = shape_scores(model(START)[0, -1].float(), heat=0.7)
    assert (torch.bincount(out, minlength=6) / 4000 - truth).abs().sum() < 0.06


def test_shaping_by_hand():
    scores = torch.log(torch.tensor([0.5, 0.3, 0.15, 0.05]))
    assert shape_scores(scores, top_k=2).tolist() == pytest.approx([0.625, 0.375, 0, 0])
    assert shape_scores(scores, top_p=0.7).tolist() == pytest.approx([0.625, 0.375, 0, 0])
    assert shape_scores(scores, top_p=0.01).tolist() == pytest.approx([1, 0, 0, 0])
    assert shape_scores(scores, heat=0.5)[0] > 0.5 > shape_scores(scores, heat=2.0)[0]


def chance_of(model, ids):
    p = model(ids).float().log_softmax(-1)
    return p[0, 2:-1].gather(1, ids[0, 3:, None]).sum().item()


def test_beam_with_enough_beams_finds_the_most_likely_text():
    model = tiny(1)
    best = max((torch.cat((START, torch.tensor([[a, b, c]])), 1) for a in range(6) for b in range(6) for c in range(6)), key=lambda t: chance_of(model, t))
    assert torch.equal(beam(model, START, 3, beams=6 ** 2 * 6 // 6), best)
    assert chance_of(model, beam(model, START, 3, 3)) >= chance_of(model, greedy(model, START, 3)) - 1e-5


def test_the_speculative_rule_is_exactly_fair():
    """Add up both ways a piece can be chosen: guessed and kept, or drawn after a refusal. It must equal the big model's chance."""
    rng = torch.Generator().manual_seed(0)
    for _ in range(50):
        small, big = (torch.rand(9, generator=rng).pow(4) + 1e-6 for _ in range(2))
        small, big = small / small.sum(), big / big.sum()
        kept = small * (big / small).clamp(max=1)
        assert torch.allclose(kept + (1 - kept.sum()) * leftover(big, small), big, atol=1e-6)


@pytest.mark.parametrize("shape", [{}, {"heat": 0.8, "top_p": 0.9}])
def test_speculative_text_follows_the_big_model(shape):
    """The same check from start to finish: count two-piece endings and compare them with the big model's true chances."""
    big, small, rng, n = tiny(1), tiny(2, size=8), torch.Generator().manual_seed(0), 1000
    truth, first = torch.zeros(6, 6), shape_scores(big(START)[0, -1].float(), **shape)
    for a in range(6):
        truth[a] = first[a] * shape_scores(big(torch.cat((START, torch.tensor([[a]])), 1))[0, -1].float(), **shape)
    seen, kept = torch.zeros(6, 6), 0.0
    for _ in range(n):
        out, share, _ = speculative(big, small, START, 2, rng, ahead=2, **shape)
        seen[out[0, 3], out[0, 4]] += 1 / n
        kept += share / n
    assert 0 < kept < 0.98  # the small model is different, so some guesses must be turned down
    assert (seen - truth).abs().sum() < 0.2


def test_speculative_with_a_perfect_helper_keeps_everything():
    big = tiny(1)
    out, share, runs = speculative(big, big, START, 20, torch.Generator().manual_seed(0), ahead=4)
    assert share > 0.999 and out.shape == (1, 23) and runs == 4  # five pieces per run
