# Choosing the Next Word

<!-- series -->
*Project 19 of 20 in my NLP from scratch series. Previous: [Fine-Tune With Less](https://github.com/bhargav0823aus-rgb/fine-tune-with-less) · next: [Teach by Preference](https://github.com/bhargav0823aus-rgb/teach-by-preference)*
<!-- /series -->

A language model does not write. It gives a score to every possible next word, and then stops. Something else has to choose, and that choice decides whether the text is dull, sensible or wild.

This project builds seven ways to choose, from scratch, and tests them all on the same model: a small one that I trained on short children's stories.

## What the model gives you

These are real chances from the trained model:

![Sure and unsure](results/sure-or-unsure.png)

After *Once upon a*, the model is 99.99% sure that *time* comes next. After *She loved to play in the*, it gives *park* 51%, *garden* 12%, and dozens of other words share the rest. A good way to choose has to handle both.

## Seven ways to choose

Suppose there are only four possible words, with chances of 50%, 30%, 15% and 5%:

| Method | Idea | 50% | 30% | 15% | 5% |
|---|---|---|---|---|---|
| Greedy | always take the best | 100% | | | |
| Plain sampling | roll a weighted dice | 50% | 30% | 15% | 5% |
| Heat 0.5 | play it safer | 68.5% | 24.7% | 6.2% | 0.7% |
| Heat 2 | take more risks | 37.9% | 29.4% | 20.8% | 12.0% |
| Top-k (2) | only the 2 best | 62.5% | 37.5% | | |
| Top-p (0.7) | the smallest group that reaches 70% | 62.5% | 37.5% | | |

*Heat is usually called temperature.* The other two ways are:

- **Beam search** writes five versions at once, and keeps the five most likely so far.
- **Speculative decoding** gives the same results as sampling, only faster. It has its own section below.

**Why top-p is clever.** Top-k always keeps the same number of words. Top-p adapts. In the two charts above, it keeps 1 of the 4,000 pieces when the model is sure, and 15 when many words fit.

## How the code works

All seven are in [decode.py](src/nextpick/decode.py). Heat, top-k and top-p are a few lines each:

```python
scores = scores / heat
if top_k is not None:
    scores = scores.masked_fill(scores < scores.topk(top_k).values[..., -1:], float("-inf"))
if top_p is not None:
    ordered, where = scores.sort(descending=True)
    share = ordered.softmax(-1)
    drop = share.cumsum(-1) - share >= top_p  # the piece that crosses the line stays in
```

## Which one writes best?

Each method continued 200 stories that the model had never seen. "Real stories" are the endings that were actually written.

![Comparison](results/methods.png)

| Method | How surprising is the text? (perplexity) | Repeats itself | Variety |
|---|---|---|---|
| **Real stories** | **8.2** | **1.8%** | **91.5%** |
| Beam search (5) | 1.6 | 18.4% | 43.1% |
| Greedy | 1.8 | 14.1% | 53.3% |
| Heat 0.7 | 2.8 | 3.5% | 76.9% |
| Top-p (0.9) | 3.9 | 1.7% | 84.4% |
| Top-k (40) | 4.6 | 1.5% | 86.9% |
| Plain sampling | 6.4 | 1.2% | 89.5% |

*Repeats itself: the share of four-piece groups that the same story has already used. Variety: of all such groups in all 200 stories, how many are different.*

**Looking for the most likely text gives the worst stories.** Beam search finds text that the model likes even better than greedy does, and it repeats itself ten times as often as real stories. Here is how some methods continued *"One day, a powerful wizard was in the market. He saw a beautiful jewelry that caught his eye. He..."*:

| Method | What it wrote later on |
|---|---|
| Greedy | The wizard was very happy. He thanked the wizard and said goodbye. He thanked the wizard and went home. The wizard was very happy. He had been able to help the wizard. |
| Beam search | From that day on, the wizard and wizard became good friends. |
| Heat 0.7 | He wished he had listened to his mom and bought the jewelry. He went back to the market and bought the jewelry. |
| Plain sampling | Jolly had an idea. She wanted to give the strawberry to the animals, so she went to look for the strawberries. |

**Real writing keeps surprising you.** The chart on the right follows one story, piece by piece. In the real story, 39% of the pieces came as a surprise to the model (it gave them a chance of less than 10%). In the beam search text, only 1% did.

**The numbers do not tell you everything.** By all three measurements, plain sampling is closest to real stories. But read the example: a strawberry appears from nowhere. The measurements count surprise and variety. They do not check whether a story makes sense. That is why heat or top-p is the usual choice: a little less variety, and fewer strange jumps.

## Writing faster with a helper

A big model is slow, because it runs once for every word piece. **Speculative decoding** adds a small, fast model that guesses a few pieces ahead. The big model then checks all the guesses in a single run.

![Speculative decoding](images/how-it-works.png)

**The clever part: the result is not an approximation.** A small example with only two words:

| | dog | cat |
|---|---|---|
| The small model guesses | 40% | 60% |
| The big model wants | 20% | 80% |

- The small model guesses *dog* too often: 40% of the time, when 20% is right. So a *dog* is kept only half of the time (20 / 40). That leaves 20%. ✓
- It guesses *cat* too rarely, so a *cat* is always kept. That gives 60%.
- When a *dog* is refused (20% of the time), the big model picks from what it wanted more of, which is *cat*. 60% + 20% = 80%. ✓

The final chances are exactly those of the big model. One test checks this sum for 50 random cases, and another counts 1,000 generated texts.

![Speed](results/speed.png)

*Word pieces per second, one text at a time.*

| Method | Graphics card | Processor | Big model runs per 100 pieces |
|---|---|---|---|
| Big model alone (top-p) | 53 | 56 | 100 |
| **With a helper, 1 guess ahead** | 61 | 77 | 60 |
| With a helper, 2 guesses ahead | 58 | 72 | 51 |
| With a helper, 4 guesses ahead | 50 | 62 | 41 |
| With a helper, 6 guesses ahead | 41 | 55 | 38 |
| *The small model alone* | 130 | 265 | 0 |

- **One guess ahead is best here:** 15% faster on the graphics card and 37% faster on the processor.
- **More guesses make it slower.** The helper is kept 67% of the time with one guess, but only 28% with six, because everything after the first wrong guess is thrown away.
- **The papers report 2 to 3 times faster**, with models hundreds to thousands of times larger than mine. There, a helper is almost free by comparison. My big model is only 13 times larger than the small one.

## The cache

A model can remember what it worked out for the earlier words, so that each new word is only one small step. Without this **cache**, it reads the whole text again every time.

| Greedy | Graphics card | Processor |
|---|---|---|
| Without the cache | 57 | 21 |
| With the cache | 58 | 62 |

On the processor, it is 3 times faster. On the graphics card it makes **no difference**, which surprised me. My explanation: for a model this small, starting a step takes longer than the maths in it.

## Code map

![Every file and function](docs/code-map.png)

**[Read the full guide](docs/CODE_MAP.md)** to see why each of these 46 functions, classes and methods is there, and what uses it. Every name in the guide links to its code.

## Run it

```bash
pip install -e .[dev]
python -m pytest                       # needs no data
python download.py                     # 19 MB
python -m nextpick.train small --steps 3000   # 2 minutes on a laptop GPU
python -m nextpick.train big --steps 3000     # 8 minutes
python -m nextpick.evaluate           # 12 minutes, nearly all of it for beam search
python -m nextpick.speed              # 5 minutes. Run it alone
python -m nextpick.plots
```

## Limits

- One small model and one kind of text. Simple children's stories are easy to predict, so other texts may give different results.
- Speeds are for one text at a time on a laptop GPU.
- "Better" here means "closer to real stories" on three measurements. I did not ask people to judge the texts.

## Credits

- Holtzman et al., *The Curious Case of Neural Text Degeneration* (2019), for top-p and the idea of comparing with human text
- Fan, Lewis and Dauphin, *Hierarchical Neural Story Generation* (2018), for top-k
- Leviathan, Kalman and Matias (2022), and Chen et al. (2023), for speculative decoding
- [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories), Eldan and Li (2023), CDLA-Sharing 1.0
- The model itself comes from [building-a-transformer-by-hand](https://github.com/bhargav0823aus-rgb/building-a-transformer-by-hand), where I explain each part

<!-- series -->
## The whole series

<details>
<summary>All 20 projects</summary>

**Text basics**

1. [Cleaning Messy Text](https://github.com/bhargav0823aus-rgb/cleaning-messy-text): tokeniser, sentence splitter, stemmer
2. [Three Ways to Split Words](https://github.com/bhargav0823aus-rgb/three-ways-to-split-words): BPE, WordPiece, Unigram
3. [Build a Search Engine](https://github.com/bhargav0823aus-rgb/build-a-search-engine): inverted index, TF-IDF, BM25
4. [Fix My Spelling](https://github.com/bhargav0823aus-rgb/fix-my-spelling): edit distance, noisy channel
5. [Predict the Next Word](https://github.com/bhargav0823aus-rgb/predict-the-next-word): n-grams, Kneser-Ney

**Classic machine learning**

6. [Is This Spam?](https://github.com/bhargav0823aus-rgb/is-this-spam): Naive Bayes
7. [Good Review, Bad Review](https://github.com/bhargav0823aus-rgb/good-review-bad-review): logistic regression
8. [Name That Word Type](https://github.com/bhargav0823aus-rgb/name-that-word-type): hidden Markov model, Viterbi
9. [Find the Names](https://github.com/bhargav0823aus-rgb/find-the-names): conditional random field
10. [How Sentences Fit Together](https://github.com/bhargav0823aus-rgb/how-sentences-fit-together): dependency parser
11. [What Is This About?](https://github.com/bhargav0823aus-rgb/what-is-this-about): LDA topic model
12. [The Short Version](https://github.com/bhargav0823aus-rgb/the-short-version): TextRank, ROUGE

**Neural networks**

13. [Tiny Autograd](https://github.com/bhargav0823aus-rgb/tiny-autograd): automatic differentiation
14. [Networks With Memory](https://github.com/bhargav0823aus-rgb/networks-with-memory): RNN, GRU, LSTM
15. [Reading With Filters](https://github.com/bhargav0823aus-rgb/reading-with-filters): convolutional network
16. [Translate With Attention](https://github.com/bhargav0823aus-rgb/translate-with-attention): seq2seq with attention, BLEU

**Modern language models**

17. [BERT in Miniature](https://github.com/bhargav0823aus-rgb/bert-in-miniature): masked language model
18. [Fine-Tune With Less](https://github.com/bhargav0823aus-rgb/fine-tune-with-less): LoRA
19. **Choosing the Next Word**: beam search, top-p, speculative decoding (you are here)
20. [Teach by Preference](https://github.com/bhargav0823aus-rgb/teach-by-preference): DPO

</details>
<!-- /series -->
