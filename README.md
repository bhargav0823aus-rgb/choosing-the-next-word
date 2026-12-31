# Text Generation Using Beam Search and Sampling

A language model does not write. It gives a score to every possible next word, and then stops. Something else has to choose, and that choice decides whether the text is dull, sensible or wild.

This project builds seven ways to choose, from scratch, and tests them all on the same model: a small one that I trained on short children's stories.

## Where you meet this

If you have ever used the settings of a language model, you know some of these methods by name. *Temperature* and *top-p* are offered by nearly every service, and most people move the sliders without knowing what they do.

Which setting is right depends on the job:

| Job | What you want | Typical choice |
|---|---|---|
| Writing code, looking up facts | the same safe answer every time | greedy, or a low temperature |
| Chatting, telling stories | variety, without nonsense | top-p, or a temperature a little below 1 |
| Translating, turning speech into text | the one best answer | beam search |

The model is the same in all three cases. Only the way of choosing is different.

**Speculative decoding** is not a setting that you see. Large services use it behind the scenes, because it makes answers appear faster without changing what the model would say.

### The words used on this page

| Term | Meaning |
|---|---|
| Piece (token) | what the model reads and writes: a short word or a part of a longer one |
| Score (logit) | a number for each possible next piece. Higher means more suitable |
| Softmax | turns the scores into chances that add up to 100% |
| Perplexity | how surprising a text is for the model, as a number of equally likely choices |
| Cache | what the model remembers about the earlier pieces, so that it need not read them again |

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

**Where do these numbers come from?** You can check them with a pocket calculator.

- **Heat 0.5** squares every chance: 0.25, 0.09, 0.0225 and 0.0025. Together that is 0.365. Divide each one by it, and you get 68.5%, 24.7%, 6.2% and 0.7%. The strong ones get stronger.
- **Heat 2** takes the square root of every chance: 0.71, 0.55, 0.39 and 0.22. Divided by their sum, that gives 37.9%, 29.4%, 20.8% and 12.0%. The differences shrink.
- **Top-p (0.7)** goes down the list and adds up: 50%, then 80%. That is past 70%, so it stops there. The two words that are left share the 100% between them in the old proportion.

In the code, the heat divides the *scores* and not the chances. The result is the same, because the scores are logarithms.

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

**What about beam search?** Greedy looks one step ahead. It can walk into a dead end, where a good first word leads to a bad sentence. Beam search keeps five texts at the same time. In each round it tries all 4,000 pieces for each of the five, and out of these 20,000 it keeps the five best. This is ideal when there is one correct answer. As the results show, it is a bad idea for stories.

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

**Why does the best text get stuck in a loop?** Once a sentence has appeared, it is a little more likely to appear again. If you always take the most likely piece, you follow this pull every time, and each repetition makes the next one more likely. A bit of chance is enough to break out of the loop.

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

![How much has to be read again without a cache](images/cache.png)

**How much work does it save?** Take a start of 24 pieces and 160 new ones. Without a cache, the model first reads 24 pieces, then 25, then 26, and so on up to 183. That adds up to 16,560. With the cache, it reads the start once and then a single piece each time, which makes 183. That is 90 times less.

**What exactly is remembered?** In attention, each piece offers a *key* (what it can be found by) and a *value* (what it has to say). Neither of them changes when more text is added behind it. So they can be stored, and only the newest piece has to be worked out. Speculative decoding needs one more trick: when guesses are refused, the cache is cut back to the last piece that was accepted. That is what the function `cut` is for.

## Limits

- One small model and one kind of text. Simple children's stories are easy to predict, so other texts may give different results.
- Speeds are for one text at a time on a laptop GPU.
- "Better" here means "closer to real stories" on three measurements. I did not ask people to judge the texts.

## Questions you might ask

**Why does a chatbot give a different answer each time?** Because it rolls a dice for each piece. With the same starting number for the random generator, the same text comes out again. The tests in this project rely on that.

**Is temperature 0 allowed?** Dividing by zero is not possible, so programs treat it as a special case and simply take the best piece. That is greedy.

**Do these settings change what the model knows?** No. They only decide how bold it is with what it already believes. A lower temperature does not make a model more truthful. It makes it repeat its most likely answer more reliably, and that answer can be wrong.

**What would come next?** Asking people which stories they like better. All three measurements here can be fooled, and only readers can say whether a story makes sense.

## Credits

- Holtzman et al., *The Curious Case of Neural Text Degeneration* (2019), for top-p and the idea of comparing with human text
- Fan, Lewis and Dauphin, *Hierarchical Neural Story Generation* (2018), for top-k
- Leviathan, Kalman and Matias (2022), and Chen et al. (2023), for speculative decoding
- [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories), Eldan and Li (2023), CDLA-Sharing 1.0
- The model itself comes from [transformer-from-scratch](https://github.com/bhargav0823aus-rgb/transformer-from-scratch), where I explain each part
