"""Continue 200 unseen stories with every method, and measure what comes out."""
import json
import math
from collections import Counter
from pathlib import Path

import torch

from .decode import beam, greedy, sample, shape_scores
from .model import GPT
from .train import stories, tokenizer

START, LENGTH = 24, 160  # pieces given to the model, and pieces it has to write


def load(which, device):
    saved = torch.load(f"artifacts/{which}.pt", map_location=device)
    model = GPT(**saved["settings"]).to(device).eval()
    model.load_state_dict(saved["state"])
    return model


def groups(ids, n=4):
    return [tuple(ids[i:i + n]) for i in range(len(ids) - n + 1)]


def repeated(ids):
    """Share of four-piece groups that the same text has already used."""
    g = groups(ids)
    return 1 - len(set(g)) / len(g)


def variety(texts):
    """Of all four-piece groups across all texts, how many are different? Low means it keeps telling the same story."""
    c = Counter(x for t in texts for x in groups(t))
    return len(c) / sum(c.values())


@torch.no_grad()
def surprise(model, rows):
    """How likely the model finds each written piece. Returns the average perplexity, and the chances one by one."""
    chances = []
    for i in range(0, len(rows), 25):
        x = rows[i:i + 25]
        p = model(x[:, :-1]).float().log_softmax(-1).gather(2, x[:, 1:, None])[:, START - 1:, 0]
        chances.append(p)
    p = torch.cat(chances)
    return round(math.exp(-p.mean().item()), 2), p.exp()


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train, test = stories()
    tok, big = tokenizer(train), load("big", device)
    real = [ids[: START + LENGTH] for ids in (tok.encode(s) for s in test) if len(ids) >= START + LENGTH][:200]
    real = torch.tensor(real, device=device)
    starts, rng = real[:, :START], torch.Generator(device)
    methods = {"greedy": lambda: greedy(big, starts, LENGTH), "beam search (5)": lambda: torch.cat([beam(big, s[None], LENGTH, 5) for s in starts]),
               "plain sampling": lambda: sample(big, starts, LENGTH, rng.manual_seed(0)), "heat 0.7": lambda: sample(big, starts, LENGTH, rng.manual_seed(0), heat=0.7),
               "top-k (40)": lambda: sample(big, starts, LENGTH, rng.manual_seed(0), top_k=40), "top-p (0.9)": lambda: sample(big, starts, LENGTH, rng.manual_seed(0), top_p=0.9)}
    report, lines, examples = {"stories": len(real), "start": START, "length": LENGTH, "methods": {}}, {}, {}
    for name, make in {"real stories": lambda: real, **methods}.items():
        out = make()
        perplexity, chances = surprise(big, out)
        texts = out[:, START:].tolist()
        report["methods"][name] = {"perplexity": perplexity, "repeated": round(sum(map(repeated, texts)) / len(texts), 4), "variety": round(variety(texts), 4)}
        lines[name] = [round(v, 3) for v in chances[3, :80].tolist()]
        examples[name] = tok.decode(out[3].tolist())
        print(name, report["methods"][name], flush=True)
        torch.cuda.empty_cache() if device == "cuda" else None  # beam search leaves a lot of memory behind
    report["chances_piece_by_piece"], report["examples"] = lines, examples

    with torch.no_grad():
        ids = torch.tensor([tok.encode("Once upon a time, there was a little girl named Lily. She loved to play in the")], device=device)
        p = big(ids)[0, -1].float().softmax(-1)
        sure = torch.tensor([tok.encode("Once upon a")], device=device)
        q = big(sure)[0, -1].float().softmax(-1)
    report["unsure"], report["sure"] = ([[tok.decode([i]), round(v.item(), 4)] for v, i in zip(*(t.tolist() if t.dtype == torch.long else t for t in x.topk(12)))] for x in (p, q))
    report["kept_by_top_p"] = [int((shape_scores(x.log(), top_p=0.9) > 0).sum()) for x in (q, p)]  # when sure, and when unsure
    Path("results/methods.json").write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    for k, v in examples.items():
        print(f"--- {k}\n{v[:600]}".encode("ascii", "replace").decode())


if __name__ == "__main__":
    main()
