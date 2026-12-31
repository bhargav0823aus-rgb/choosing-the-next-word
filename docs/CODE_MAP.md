# Code map: Choosing the Next Word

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

| Name | What it does | Why it is there | Used by |
|---|---|---|---|
| [`class Norm`](../src/nextpick/model.py#L12) | Rescales each piece's numbers to a steady size | Keeps a deep network stable | `Block.__init__`, `GPT.__init__` |
| [`.__init__()`](../src/nextpick/model.py#L13) | Creates a learnable scale | The model can adjust the effect | runs when you create one |
| [`.forward()`](../src/nextpick/model.py#L17) | Divides each piece's numbers by their typical size, then applies the scale | Runs before attention and before the feed-forward part, so neither sees numbers that are too large | runs when you call the object, as in `x(...)` |
| [`turn()`](../src/nextpick/model.py#L21) | Rotates the numbers by an angle that depends on the position | Tells attention how far apart two pieces are | `Block.forward` |
| [`class Block`](../src/nextpick/model.py#L29) | Attention, then a feed-forward part, each with a shortcut | The unit that is stacked to build the model | `GPT.__init__` |
| [`.__init__()`](../src/nextpick/model.py#L30) | Creates the tables for attention and for the feed-forward part | One big table holds queries, keys and values, which is faster than three | runs when you create one |
| [`.forward()`](../src/nextpick/model.py#L36) | Runs both parts, using the cache if there is one | Each piece can only see earlier ones | runs when you call the object, as in `x(...)` |
| [`class GPT`](../src/nextpick/model.py#L52) | The whole model: a word table, a stack of blocks and a score for every piece | Gives a score to every possible next piece | `load` in evaluate.py, `main` in train.py |
| [`.__init__()`](../src/nextpick/model.py#L53) | Stacks the blocks and creates the word table | The word table is used at both ends | runs when you create one |
| [`.forward()`](../src/nextpick/model.py#L62) | Turns piece numbers into scores | Used for training and for writing | runs when you call the object, as in `x(...)` |
| [`.new_caches()`](../src/nextpick/model.py#L68) | Makes an empty cache for each block | Lets writing skip work that is already done | `beam` in decode.py, `greedy` in decode.py, `sample` in decode.py, `speculative` in decode.py |
| [`cut()`](../src/nextpick/model.py#L72) | Shortens the caches to a given length | Needed when guesses are turned down | `speculative` in decode.py |
| [`pick_rows()`](../src/nextpick/model.py#L78) | Copies or reorders texts inside the caches | Needed when beam search switches between texts | `beam` in decode.py |

## tokenizer.py

Splits text into word pieces with byte-pair encoding.

| Name | What it does | Why it is there | Used by |
|---|---|---|---|
| [`class BPETokenizer`](../src/nextpick/tokenizer.py#L10) | Holds the learned merges and the vocabulary | Works on bytes, so any text can be encoded | `tokenizer` in train.py |
| [`.__init__()`](../src/nextpick/tokenizer.py#L11) | Builds the vocabulary from a list of merges | The merges are all that needs saving | runs when you create one |
| [`.__len__()`](../src/nextpick/tokenizer.py#L19) | Says how many pieces there are | The model needs to know this | runs for `len(x)` |
| [`.train()`](../src/nextpick/tokenizer.py#L23) | Joins the most common pair again and again | Learns useful pieces from the training text | `tokenizer` in train.py |
| [`._encode_piece()`](../src/nextpick/tokenizer.py#L52) | Splits one word and remembers the result | Common words are only worked out once | `.encode()` |
| [`.encode()`](../src/nextpick/tokenizer.py#L63) | Turns text into piece numbers | The way into the model | `main` in evaluate.py, `measure` in speed.py, `as_ids` in train.py |
| [`.decode()`](../src/nextpick/tokenizer.py#L66) | Turns piece numbers back into readable text | The model answers in numbers, and people need words | `main` in evaluate.py |
| [`.save()`](../src/nextpick/tokenizer.py#L69) | Writes the merges to a file | So that training is only needed once | `tokenizer` in train.py |
| [`.load()`](../src/nextpick/tokenizer.py#L74) | Reads the saved merges and rebuilds the tokenizer | Gives exactly the same splits every time, with no new training | `tokenizer` in train.py |
| [`_merge()`](../src/nextpick/tokenizer.py#L79) | Joins one pair wherever it appears | Used for training and for encoding | `BPETokenizer._encode_piece`, `BPETokenizer.train` |

## decode.py

Seven ways to choose the next word.

| Name | What it does | Why it is there | Used by |
|---|---|---|---|
| [`shape_scores()`](../src/nextpick/decode.py#L7) | Turns scores into chances, after cutting off the unlikely ones | Heat, top-k and top-p all live here | `main` in evaluate.py, `sample`, `speculative` |
| [`greedy()`](../src/nextpick/decode.py#L26) | Always takes the most likely piece | The simplest way, and a dull one | `main` in evaluate.py, `measure` in speed.py |
| [`sample()`](../src/nextpick/decode.py#L36) | Rolls a weighted dice: likely pieces come up more often | Covers plain sampling, heat, top-k and top-p | `main` in evaluate.py, `measure` in speed.py |
| [`beam()`](../src/nextpick/decode.py#L46) | Keeps the few most likely texts and returns the best one | Good for translation, poor for stories | `main` in evaluate.py |
| [`leftover()`](../src/nextpick/decode.py#L60) | Works out what the big model still wants after a refusal | Makes speculative decoding exactly fair | `speculative` |
| [`speculative()`](../src/nextpick/decode.py#L67) | A small model guesses ahead and the big one checks | The same results as the big model, with fewer runs | `measure` in speed.py |

## train.py

Trains the two models on children's stories.

| Name | What it does | Why it is there | Used by |
|---|---|---|---|
| [`stories()`](../src/nextpick/train.py#L19) | Reads the stories and keeps 5% aside | The tests need stories that the model has not seen | `main`, `main` in evaluate.py, `measure` in speed.py |
| [`tokenizer()`](../src/nextpick/train.py#L27) | Loads the tokenizer, or trains it the first time | Both models must use the same pieces | `main`, `main` in evaluate.py, `measure` in speed.py |
| [`as_ids()`](../src/nextpick/train.py#L34) | Joins all stories into one long row of numbers | Training cuts random parts out of it | `main` |
| [`test_loss()`](../src/nextpick/train.py#L40) | Measures the loss on unseen stories | Shows how good the model is | `main` |
| [`main()`](../src/nextpick/train.py#L50) | Trains the big or the small model | Run it once for each | you, from the command line |

## evaluate.py

Compares what the methods write.

| Name | What it does | Why it is there | Used by |
|---|---|---|---|
| [`load()`](../src/nextpick/evaluate.py#L16) | Loads one of the two trained models, ready for writing | Speculative decoding needs both the big and the small one | `main`, `measure` in speed.py |
| [`groups()`](../src/nextpick/evaluate.py#L23) | Lists every group of four pieces | The basis of two measurements | `repeated`, `variety` |
| [`repeated()`](../src/nextpick/evaluate.py#L27) | Measures how much a story repeats itself | Greedy and beam search do this a lot | `main` |
| [`variety()`](../src/nextpick/evaluate.py#L33) | Measures how different the stories are from each other | Low means the same story again and again | `main` |
| [`surprise()`](../src/nextpick/evaluate.py#L40) | Measures how predictable a text is to the model | Real writing is less predictable than you might think | `main` |
| [`main()`](../src/nextpick/evaluate.py#L51) | Lets every method continue 200 stories and measures the results | Produces the comparison in the README | you, from the command line |

## speed.py

Times every method, on the graphics card and on the processor.

| Name | What it does | Why it is there | Used by |
|---|---|---|---|
| [`greedy_without_cache()`](../src/nextpick/speed.py#L14) | Writes like greedy, but reads the whole text again for every new piece | Shows what the cache saves | `measure` |
| [`clock()`](../src/nextpick/speed.py#L21) | Counts how many pieces a method writes per second | The first text only warms things up and does not count | `measure` |
| [`measure()`](../src/nextpick/speed.py#L31) | Runs the clock for every method on one device | Speculative decoding is tried with one to six guesses ahead | `main` |
| [`main()`](../src/nextpick/speed.py#L50) | Measures both devices and saves the results | Run it alone, because other programs disturb the clock | you, from the command line |

## plots.py

Draws the pictures.

| Name | What it does | Why it is there | Used by |
|---|---|---|---|
| [`main()`](../src/nextpick/plots.py#L15) | Draws top-p at work, the comparison and the speeds | Produces the pictures in the README | you, from the command line |

## download.py

Fetches the public data this project uses.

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
