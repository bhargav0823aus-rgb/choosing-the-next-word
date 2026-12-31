# Code map: Text Generation Using Beam Search and Sampling

Every file, class, method and function in this project: what it does, and why it is there.

![Code map](code-map.png)


## Files

| File | What it is for | Uses |
|---|---|---|
| [model.py](../src/nextpick/model.py) | A small GPT that writes one piece at a time. | nothing else here |
| [tokenizer.py](../src/nextpick/tokenizer.py) | Splits text into word pieces with byte-pair encoding. | nothing else here |
| [decode.py](../src/nextpick/decode.py) | Seven ways to choose the next word. | [model.py](#modelpy) |
| [train.py](../src/nextpick/train.py) | Trains the two models on children's stories. | [model.py](#modelpy), [tokenizer.py](#tokenizerpy) |
| [evaluate.py](../src/nextpick/evaluate.py) | Compares what the methods write. | [decode.py](#decodepy), [model.py](#modelpy), [train.py](#trainpy) |
| [speed.py](../src/nextpick/speed.py) | Times every method, on the graphics card and on the processor. | [decode.py](#decodepy), [evaluate.py](#evaluatepy), [train.py](#trainpy) |
| [plots.py](../src/nextpick/plots.py) | Draws the pictures. | nothing else here |
| [download.py](../download.py) | Fetches the public data this project uses. | nothing else here |

## model.py

A small GPT that writes one piece at a time.

The model has only four kinds of parts: a table with numbers for each piece, blocks with attention and a feed-forward part, a normalisation step, and the same table again at the end to turn numbers back into scores.

The cache is a dictionary for each block. If one is passed in, the block adds the new keys and values to it and uses the old ones, so the earlier text does not have to be read again.

| Name | What it does | Why it is there | Used by |
|---|---|---|---|
| [`class Norm`](../src/nextpick/model.py#L12) | Rescales each piece's numbers to a steady size | Keeps a deep network stable | `Block.__init__`, `GPT.__init__` |
| [`.__init__()`](../src/nextpick/model.py#L13) | Creates a learnable scale<br>*Takes* `size` | The model can adjust the effect | runs when you create one |
| [`.forward()`](../src/nextpick/model.py#L17) | Divides each piece's numbers by their typical size, then applies the scale<br>*Takes* `x` | Runs before attention and before the feed-forward part, so neither sees numbers that are too large | runs when you call the object, as in `x(...)` |
| [`turn()`](../src/nextpick/model.py#L21) | Rotates the numbers by an angle that depends on the position<br>*Takes* `x`, `start` | Tells attention how far apart two pieces are | `Block.forward` |
| [`class Block`](../src/nextpick/model.py#L29) | Attention, then a feed-forward part, each with a shortcut | The unit that is stacked to build the model | `GPT.__init__` |
| [`.__init__()`](../src/nextpick/model.py#L30) | Creates the tables for attention and for the feed-forward part<br>*Takes* `size`, `heads`, `drop` | One big table holds queries, keys and values, which is faster than three | runs when you create one |
| [`.forward()`](../src/nextpick/model.py#L36) | Runs both parts, using the cache if there is one<br>*Takes* `x`, `cache=None` | Each piece can only see earlier ones | runs when you call the object, as in `x(...)` |
| [`class GPT`](../src/nextpick/model.py#L52) | The whole model: a word table, a stack of blocks and a score for every piece | Gives a score to every possible next piece | `load` in evaluate.py, `main` in train.py |
| [`.__init__()`](../src/nextpick/model.py#L53) | Stacks the blocks and creates the word table<br>*Takes* `vocab`, `size=384`, `layers=6`, `heads=6`, `longest=256`, `drop=0.0` | The word table is used at both ends | runs when you create one |
| [`.forward()`](../src/nextpick/model.py#L62) | Turns piece numbers into scores<br>*Takes* `ids`, `caches=None` | Used for training and for writing | runs when you call the object, as in `x(...)` |
| [`.new_caches()`](../src/nextpick/model.py#L68) | Makes an empty cache for each block | Lets writing skip work that is already done | `beam` in decode.py, `greedy` in decode.py, `sample` in decode.py, `speculative` in decode.py |
| [`cut()`](../src/nextpick/model.py#L72) | Shortens the caches to a given length<br>*Takes* `caches`, `length` | Needed when guesses are turned down | `speculative` in decode.py |
| [`pick_rows()`](../src/nextpick/model.py#L78) | Copies or reorders texts inside the caches<br>*Takes* `caches`, `rows` | Needed when beam search switches between texts | `beam` in decode.py |

## tokenizer.py

Splits text into word pieces with byte-pair encoding.

It works on bytes and not on letters. Every text consists of the same 256 byte values, so no character can ever be unknown, not even an emoji. The first 256 numbers stand for the bytes, and each merge adds one more.

Spaces belong to the word that follows them. That is why the pieces can be joined again without guessing where the spaces were.

| Name | What it does | Why it is there | Used by |
|---|---|---|---|
| [`class BPETokenizer`](../src/nextpick/tokenizer.py#L10) | Holds the learned merges and the vocabulary | Works on bytes, so any text can be encoded | `tokenizer` in train.py |
| [`.__init__()`](../src/nextpick/tokenizer.py#L11) | Builds the vocabulary from a list of merges<br>*Takes* `merges=()` | The merges are all that needs saving | runs when you create one |
| [`.__len__()`](../src/nextpick/tokenizer.py#L19) | Says how many pieces there are | The model needs to know this | runs for `len(x)` |
| [`.train()`](../src/nextpick/tokenizer.py#L23) | Joins the most common pair again and again<br>*Takes* `text`, `vocab_size` | Learns useful pieces from the training text | `tokenizer` in train.py |
| [`._encode_piece()`](../src/nextpick/tokenizer.py#L52) | Splits one word and remembers the result<br>*Takes* `piece` | Common words are only worked out once | `.encode()` |
| [`.encode()`](../src/nextpick/tokenizer.py#L63) | Turns text into piece numbers<br>*Takes* `text` | The way into the model | `main` in evaluate.py, `measure` in speed.py, `as_ids` in train.py |
| [`.decode()`](../src/nextpick/tokenizer.py#L66) | Turns piece numbers back into readable text<br>*Takes* `ids` | The model answers in numbers, and people need words | `main` in evaluate.py |
| [`.save()`](../src/nextpick/tokenizer.py#L69) | Writes the merges to a file<br>*Takes* `path` | So that training is only needed once | `tokenizer` in train.py |
| [`.load()`](../src/nextpick/tokenizer.py#L74) | Reads the saved merges and rebuilds the tokenizer<br>*Takes* `path` | Gives exactly the same splits every time, with no new training | `tokenizer` in train.py |
| [`_merge()`](../src/nextpick/tokenizer.py#L79) | Joins one pair wherever it appears<br>*Takes* `ids`, `pair`, `new_id` | Used for training and for encoding | `BPETokenizer._encode_piece`, `BPETokenizer.train` |

## decode.py

Seven ways to choose the next word.

All methods follow the same rhythm: ask the model for scores, choose, add the piece to the text, and ask again. `shape_scores` is shared by everything that rolls a dice. It applies heat, top-k and top-p in this order.

`speculative` is the longest function. Each turn has three parts: the small model writes a few guesses, the big model scores all of them in one run, and then the guesses are accepted one after another until the first one is refused.

| Name | What it does | Why it is there | Used by |
|---|---|---|---|
| [`shape_scores()`](../src/nextpick/decode.py#L7) | Turns scores into chances, after cutting off the unlikely ones<br>*Takes* `scores`, `heat=1.0`, `top_k=None`, `top_p=None` | Heat, top-k and top-p all live here | `main` in evaluate.py, `sample`, `speculative` |
| [`greedy()`](../src/nextpick/decode.py#L26) | Always takes the most likely piece<br>*Takes* `model`, `ids`, `n` | The simplest way, and a dull one | `main` in evaluate.py, `measure` in speed.py |
| [`sample()`](../src/nextpick/decode.py#L36) | Rolls a weighted dice: likely pieces come up more often<br>*Takes* `model`, `ids`, `n`, `rng`, `**shape` | Covers plain sampling, heat, top-k and top-p | `main` in evaluate.py, `measure` in speed.py |
| [`beam()`](../src/nextpick/decode.py#L46) | Keeps the few most likely texts and returns the best one<br>*Takes* `model`, `ids`, `n`, `beams=5` | Good for translation, poor for stories | `main` in evaluate.py |
| [`leftover()`](../src/nextpick/decode.py#L60) | Works out what the big model still wants after a refusal<br>*Takes* `wanted`, `guessed` | Makes speculative decoding exactly fair | `speculative` |
| [`speculative()`](../src/nextpick/decode.py#L67) | A small model guesses ahead and the big one checks<br>*Takes* `big`, `small`, `ids`, `n`, `rng`, `ahead=4`, `**shape` | The same results as the big model, with fewer runs | `measure` in speed.py |

## train.py

Trains the two models on children's stories.

Both models are trained by the same code. They differ only in size, and both see each training text many times. The tokenizer is trained once and shared, because the two models have to speak the same language.

| Name | What it does | Why it is there | Used by |
|---|---|---|---|
| [`stories()`](../src/nextpick/train.py#L19) | Reads the stories and keeps 5% aside | The tests need stories that the model has not seen | `main`, `main` in evaluate.py, `measure` in speed.py |
| [`tokenizer()`](../src/nextpick/train.py#L27) | Loads the tokenizer, or trains it the first time<br>*Takes* `texts`, `size=4000`, `path` | Both models must use the same pieces | `main`, `main` in evaluate.py, `measure` in speed.py |
| [`as_ids()`](../src/nextpick/train.py#L34) | Joins all stories into one long row of numbers<br>*Takes* `tok`, `texts` | Training cuts random parts out of it | `main` |
| [`test_loss()`](../src/nextpick/train.py#L40) | Measures the loss on unseen stories<br>*Takes* `model`, `ids`, `device` | Shows how good the model is | `main` |
| [`main()`](../src/nextpick/train.py#L50) | Trains the big or the small model | Run it once for each | you, from the command line |

## evaluate.py

Compares what the methods write.

Every method continues the same 200 stories. The real endings of these stories are measured in the same way, so there is something to compare with.

| Name | What it does | Why it is there | Used by |
|---|---|---|---|
| [`load()`](../src/nextpick/evaluate.py#L16) | Loads one of the two trained models, ready for writing<br>*Takes* `which`, `device` | Speculative decoding needs both the big and the small one | `main`, `measure` in speed.py |
| [`groups()`](../src/nextpick/evaluate.py#L23) | Lists every group of four pieces<br>*Takes* `ids`, `n=4` | The basis of two measurements | `repeated`, `variety` |
| [`repeated()`](../src/nextpick/evaluate.py#L27) | Measures how much a story repeats itself<br>*Takes* `ids` | Greedy and beam search do this a lot | `main` |
| [`variety()`](../src/nextpick/evaluate.py#L33) | Measures how different the stories are from each other<br>*Takes* `texts` | Low means the same story again and again | `main` |
| [`surprise()`](../src/nextpick/evaluate.py#L40) | Measures how predictable a text is to the model<br>*Takes* `model`, `rows` | Real writing is less predictable than you might think | `main` |
| [`main()`](../src/nextpick/evaluate.py#L51) | Lets every method continue 200 stories and measures the results | Produces the comparison in the README | you, from the command line |

## speed.py

Times every method, on the graphics card and on the processor.

This is a separate program because other work on the computer would disturb it. Before the clock starts, each method runs once as a warm-up.

| Name | What it does | Why it is there | Used by |
|---|---|---|---|
| [`greedy_without_cache()`](../src/nextpick/speed.py#L14) | Writes like greedy, but reads the whole text again for every new piece<br>*Takes* `model`, `ids`, `n` | Shows what the cache saves | `measure` |
| [`clock()`](../src/nextpick/speed.py#L21) | Counts how many pieces a method writes per second<br>*Takes* `f`, `starts`, `device` | The first text only warms things up and does not count | `measure` |
| [`measure()`](../src/nextpick/speed.py#L31) | Runs the clock for every method on one device<br>*Takes* `device`, `texts=6` | Speculative decoding is tried with one to six guesses ahead | `main` |
| [`main()`](../src/nextpick/speed.py#L50) | Measures both devices and saves the results | Run it alone, because other programs disturb the clock | you, from the command line |

## plots.py

Draws the pictures.

One of the pictures shows two real situations, one in which the model is sure and one in which it is not. That is where the difference between top-k and top-p becomes visible.

| Name | What it does | Why it is there | Used by |
|---|---|---|---|
| [`main()`](../src/nextpick/plots.py#L15) | Draws top-p at work, the comparison and the speeds | Produces the pictures in the README | you, from the command line |

## download.py

Fetches the public data this project uses.

Each entry in `FILES` holds an address and a size limit in megabytes. A file that is already there is skipped. If a download turns out larger than its limit, the program stops, because then something other than the expected file is arriving.

| Name | What it does | Why it is there | Used by |
|---|---|---|---|
| [`main()`](../download.py#L12) | Downloads each file once, and stops if a file is larger than expected | The data belongs to others, so it is fetched from them and not stored here | you, from the command line |

## Tests

Each test checks one promise that the code makes.

**[test_nextpick.py](../tests/test_nextpick.py)**

- Cache and cutting back
- Never looks ahead
- Sampling follows the chances
- Shaping by hand
- Beam with enough beams finds the most likely text
- The speculative rule is exactly fair
- Speculative text follows the big model
- Speculative with a perfect helper keeps everything
