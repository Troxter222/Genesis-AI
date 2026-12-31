# Run 003 · Genesis 50M on corpus v0.2

1 January 2027

Does a five times larger model on a 44 times larger corpus predict unfamiliar text better? Yes. On the pilot's nine validation books, Genesis 50M scores 1.124 bits per byte against 1.583 for Genesis 10M, 29% fewer bits. Sampled text is fluent English. Arithmetic is no better, and greedy decoding still loops.

![Loss on a log-scaled step axis. Training loss falls from 9.09 to 2.94 and validation loss from 4.50 at step 250 to 3.072 at step 15,000.](loss.svg)

[Download the logged metrics](metrics.csv) · [Run 002](../002/README.md) · [Corpus v0.2](../../corpus-v0.2.md)

## Setup

The [configuration](../../../configs/genesis50m.toml) describes a 14-layer decoder with width 512, 8 heads, a SwiGLU width of 1,408 and a context of 1,024 tokens: 49,166,848 parameters with tied embeddings. The architecture code is the same as Genesis 10M. The weights start from random values. The vocabulary has 8,192 byte-level BPE entries trained on the v0.2 training split alone.

The model saw 15,000 updates of 65,536 tokens, 983,040,000 targets sampled with replacement from 305M training tokens, about 3.2 passes. The learning rate warms up to 0.0006 over 150 updates and decays by cosine to 0.00006. AdamW uses betas 0.9 and 0.95, weight decay 0.1 on matrices and gradient clipping at 1.0.

Training ran on one rented H100 SXM 80 GB with PyTorch 2.10, bf16 autocast, `torch.compile` and fused AdamW. Each update holds 64 sequences of 1,024 tokens, in two micro-batches of 32. The median speed was 404,000 tokens per second, and the updates took about 41 minutes. Rental, setup and a speed test cost $3.61. On the local GTX 1650 the same schedule would take about 69 hours.

Before the run I checked bf16 against fp32 on the first updates: training losses agreed to the third decimal. The checkpoint keeps fp32 weights. Its SHA-256 matched the server copy after download.

## Results

Each comparison scores every next-token target in full validation books, as in [run 002](../002/README.md#how-i-compared-the-checkpoints). Bits per byte divide the total loss by the UTF-8 size of the text, so models with different tokenizers can be compared.

| Validation text | Genesis 10M (run 002) | Genesis 50M | Change |
| --- | ---: | ---: | ---: |
| Pilot validation books, 9 books, 3.16 MB | 1.583 | **1.124** | −29% |
| v0.2 validation books, 117 books, 43.7 MB | 1.757 | **1.155** | −34% |

Per domain on the v0.2 validation books, in bits per byte:

| Domain | Genesis 10M | Genesis 50M |
| --- | ---: | ---: |
| Physics, chemistry, earth science | 1.506 | 1.079 |
| Mathematics | 1.532 | 1.099 |
| Logic | 1.545 | 1.132 |
| History | 1.795 | 1.139 |
| Biology | 1.996 | 1.144 |
| General English | 1.729 | 1.166 |

The 50M model's loss on its own tokens is 3.076 nats, perplexity 21.67, over 11,371,498 targets. The training log's fixed validation sample ended at 3.072. That sample fell by only 0.017 over the last 2,500 updates, so more passes over the same corpus would add little.

Biology gained the most, because the pilot had no biology. History and prose improved more than mathematics. Mathematics already had the lowest loss for the 10M model.

## Probes

The [probe](../../../tools/probe.py) is the one from run 002, with the v0.2 tokenizer.

| Check | Genesis 10M | Genesis 50M |
| --- | ---: | ---: |
| Arithmetic pairs with both answers right, of 50 | 3 | 2 |
| Greedy: repeated four-token sequences | 58.2% | 69.8% |
| Sampled: repeated four-token sequences | 0.4% | 3.6% |

Arithmetic did not improve. On `17 + 3 =` against `17 - 3 =` the model picks the right ending for 24 additions and 20 subtractions, close to chance. The corpus contains almost no written arithmetic in this format. An outside review rescored the same pairs in other formats. Without spaces, `17+3=`, the model chose the addition answer for all 50 additions and only 3 subtractions, so it prefers one ending, not the operation. No format got more than 3 pairs right.

Greedy decoding loops on every prompt and produces runs of zeros after numeric prompts. The tokenizers differ, so repetition rates are not strictly comparable between the two models.

Sampled text keeps grammar, dialogue and topic for several sentences. It is not yet correct. Two continuations from [probe.json](probe.json):

> **When I opened the letter,** I was amazed to see how long the writer had been in my power, and how little he knew of the matter. "I have just returned from a voyage up the river," he explained. "But it seems that the boat is still at work. It will take some time before we can start."

> **If the radius of a circle is doubled,** the two forces would be unequal; and if there were any, a line would be drawn. In this case the radius of the circle must be diminished. The radius of the circle is greater than that of the radius of the circle.

On the [Genesis Benchmark](../../benchmark.md), built after this run, Genesis 50M scores at chance in every area, as do both 10M checkpoints.

## What this shows

- Scaling works as expected for this setup. Five times the parameters and 44 times the text cut bits per byte by about a third on held-out books. The model, corpus, tokenizer and compute budget all changed at once, so this run cannot say how much each one contributed.
- The model learned English and the style of each field before it learned to reason in any of them. Its mathematics is vocabulary and form without content.
- Mathematical sources are 6,182,023 of the 305,454,801 training tokens, 2.0%, and ProofWiki supplies 4,013,132 of them. Only four validation books are mathematics. The next corpus needs more of it, and more worked arithmetic and algebra in particular, before a larger model can be expected to derive anything.

## Reproduce

The run directory is not in Git. Paths assume the checkpoint was downloaded to `runs/genesis-50m-v0.2-h100/`.

```sh
python prepare.py --config configs/genesis50m.toml --output tokenized/v0.2
python train.py --config configs/genesis50m.toml --data tokenized/v0.2 --run runs/genesis-50m-v0.2
python evaluate.py runs/genesis-50m-v0.2-h100/latest.pt --data tokenized/v0.2 --device cuda
python evaluate.py runs/genesis-50m-v0.2-h100/latest.pt --data tokenized/v0.2 --texts dataset/approved/val --device cuda
python evaluate.py runs/continuation/latest.pt --data tokenized/pilot --texts dataset/v0.2/val --device cuda
python -m tools.probe runs/genesis-50m-v0.2-h100/latest.pt --tokenizer tokenized/v0.2/tokenizer.json
```

The configuration targets a GPU with bf16. On a 4 GB card, set `batch_size = 2`, `accumulation = 32` and `precision = "fp32"`. The updates stay the same size.

Checkpoint SHA-256: `3fd10e20eb2a304bd920801ad7c4fb1588f872df1f31db6024025910bf40d714`. Result files: [v02-val.json](v02-val.json), [pilot-val.json](pilot-val.json), [10m-on-v02-val.json](10m-on-v02-val.json), [probe.json](probe.json).
