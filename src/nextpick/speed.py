"""Time every way of writing, one text at a time. Run it on its own: anything else on the machine disturbs the clock."""
import json
import time
from pathlib import Path

import torch

from .decode import greedy, sample, speculative
from .evaluate import LENGTH, START, load
from .train import stories, tokenizer


@torch.no_grad()
def greedy_without_cache(model, ids, n):
    """The same as greedy, but the model reads the whole text again for every new piece."""
    for _ in range(n):
        ids = torch.cat((ids, model(ids)[:, -1:].argmax(-1)), 1)
    return ids


def clock(f, starts, device):
    """Pieces per second. The first text only warms things up and does not count. Also returns what f gave back."""
    wait = torch.cuda.synchronize if device == "cuda" else lambda: None
    f(starts[:1], 0)
    wait()
    begin, extra = time.perf_counter(), [f(starts[i:i + 1], i) for i in range(1, len(starts))]
    wait()
    return round((len(starts) - 1) * LENGTH / (time.perf_counter() - begin), 1), extra


def measure(device, texts=6):
    train, test = stories()
    tok, big, small = tokenizer(train), load("big", device), load("small", device)
    starts = torch.tensor([ids[:START] for ids in (tok.encode(s) for s in test[:60]) if len(ids) >= START][:texts], device=device)
    rng, out = torch.Generator(device), {}
    for name, f in {"greedy, big model without its cache": lambda s, i: greedy_without_cache(big, s, LENGTH), "greedy, big model": lambda s, i: greedy(big, s, LENGTH),
                    "top-p, big model": lambda s, i: sample(big, s, LENGTH, rng.manual_seed(i), top_p=0.9),
                    "top-p, small model": lambda s, i: sample(small, s, LENGTH, rng.manual_seed(i), top_p=0.9)}.items():
        out[name] = {"pieces_per_second": clock(f, starts, device)[0]}
        print(device, name, out[name], flush=True)
    for ahead in (1, 2, 3, 4, 6):
        rate, extra = clock(lambda s, i: speculative(big, small, s, LENGTH, rng.manual_seed(i), ahead, top_p=0.9)[1:], starts, device)
        name = f"speculative, {ahead} ahead"
        out[name] = {"pieces_per_second": rate, "guesses_kept": round(sum(k for k, _ in extra) / len(extra), 3),
                     "big_model_runs_per_100_pieces": round(100 * sum(r for _, r in extra) / len(extra) / LENGTH, 1)}
        print(device, name, out[name], flush=True)
    return out


def main():
    torch.set_num_threads(4)
    report = {d: measure(d) for d in (["cuda"] if torch.cuda.is_available() else []) + ["cpu"]}
    Path("results/speed.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
