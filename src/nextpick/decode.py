"""The model gives every word piece a score. How do you choose one? Here are seven answers."""
import torch

from .model import cut, pick_rows


def shape_scores(scores, heat=1.0, top_k=None, top_p=None):
    """Turn scores into chances, after cutting off the unlikely ones.

    heat   below 1 plays it safer, above 1 takes more risks
    top_k  keep only the k best
    top_p  keep the smallest group of pieces whose chances add up to p. A sure model keeps few, an unsure one keeps many
    """
    scores = scores / heat
    if top_k is not None:
        scores = scores.masked_fill(scores < scores.topk(top_k).values[..., -1:], float("-inf"))
    if top_p is not None:
        ordered, where = scores.sort(descending=True)
        share = ordered.softmax(-1)
        drop = share.cumsum(-1) - share >= top_p  # the piece that crosses the line stays in
        scores = scores.masked_fill(drop.scatter(-1, where, drop), float("-inf"))
    return scores.softmax(-1)


@torch.no_grad()
def greedy(model, ids, n):
    """Always take the most likely piece."""
    caches, step = model.new_caches(), ids
    for _ in range(n):
        step = model(step, caches)[:, -1:].argmax(-1)
        ids = torch.cat((ids, step), 1)
    return ids


@torch.no_grad()
def sample(model, ids, n, rng, **shape):
    """Roll a weighted dice. With no options, this uses the model's own chances."""
    caches, step = model.new_caches(), ids
    for _ in range(n):
        step = torch.multinomial(shape_scores(model(step, caches)[:, -1].float(), **shape), 1, generator=rng)
        ids = torch.cat((ids, step), 1)
    return ids


@torch.no_grad()
def beam(model, ids, n, beams=5):
    """Keep the few most likely texts so far, and return the most likely one at the end. ids: one text."""
    caches = model.new_caches()
    first = model(ids, caches)[0, -1].float().log_softmax(-1)
    scores, step = first.topk(min(beams, len(first)))
    texts, caches = torch.cat((ids.expand(len(step), -1), step[:, None]), 1), pick_rows(caches, torch.zeros_like(step))
    for _ in range(n - 1):
        total = scores[:, None] + model(texts[:, -1:], caches)[:, -1].float().log_softmax(-1)
        scores, best = total.flatten().topk(min(beams, total.numel()))
        rows, step = best // total.shape[1], best % total.shape[1]
        texts, caches = torch.cat((texts[rows], step[:, None]), 1), pick_rows(caches, rows)
    return texts[:1]


def leftover(wanted, guessed):
    """What the big model still wants after a guess was turned down: the pieces it likes more than the small model does."""
    rest = (wanted - guessed).clamp(min=0)
    return rest / rest.sum()


@torch.no_grad()
def speculative(big, small, ids, n, rng, ahead=4, **shape):
    """A small, fast model guesses a few pieces ahead. The big one checks them all in a single step.

    The result follows exactly the same chances as sampling from the big model. A guess is kept with chance
    big / small. If it is turned down, a new piece is drawn from what the big model wanted more than the small one.
    Returns the text, the share of guesses kept, and how many times the big model ran. ids: one text.
    """
    big_caches, small_caches, end = big.new_caches(), small.new_caches(), ids.shape[1] + n
    big(ids[:, :-1], big_caches), small(ids[:, :-1], small_caches)  # read everything but the last piece
    kept = offered = runs = 0
    while ids.shape[1] < end:
        have, k = ids.shape[1], min(ahead, end - ids.shape[1])
        guesses, small_chances, step = [], [], ids[:, small_caches[0]["k"].shape[2]:]
        for _ in range(k):
            p = shape_scores(small(step, small_caches)[0, -1].float(), **shape)
            step = torch.multinomial(p, 1, generator=rng)[None]
            guesses.append(step)
            small_chances.append(p)
        guessed = torch.cat(guesses, 1)
        big_chances = shape_scores(big(torch.cat((ids[:, -1:], guessed), 1), big_caches)[0].float(), **shape)
        runs, offered, good = runs + 1, offered + k, 0
        for i in range(k):
            g, p, q = guessed[0, i], small_chances[i], big_chances[i]
            if torch.rand((), generator=rng, device=ids.device) < q[g] / p[g]:
                good += 1
                continue
            extra = torch.multinomial(leftover(q, p), 1, generator=rng)
            break
        else:  # every guess was kept, and the big model has already worked out one more
            extra = torch.multinomial(big_chances[k], 1, generator=rng)
        kept += good
        ids = torch.cat((ids, guessed[:, :good], extra[None]), 1)
        cut(big_caches, have + good), cut(small_caches, min(have + good, small_caches[0]["k"].shape[2]))
    return ids[:, :end], kept / offered, runs
