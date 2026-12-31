# Run 001 · Genesis 10M

31 December 2026

I trained the [pilot](../../../configs/pilot.toml) from random weights on a single GTX 1650. Validation loss fell at every check, from 5.5777 at step 100 to 4.1490 at step 1,000. When I asked the model to complete a sentence about odd numbers, it switched to geometry and repeated itself.

![Loss over 1,000 updates. Training loss goes from 8.3430 to 4.0891 and validation loss from 5.5777 to 4.1490.](loss.svg)

[Download the logged metrics](metrics.csv) · [Corpus and exclusions](../../corpus.md) · [Research protocol](../../protocol.md)

## Training

| Setting | Value |
| --- | --- |
| Model | 9,885,440 parameters, 11 layers, 4 heads |
| Vocabulary | 4,096 byte-level BPE tokens |
| Data | 6,927,902 training tokens and 889,916 validation tokens |
| Updates | 1,000 × 8,192 targets = 8,192,000 sampled targets |
| Optimizer | AdamW, 20 warmup steps, cosine decay, FP32 |
| Seed | 42 |
| Wall time | 7 min 20 s |
| Peak PyTorch CUDA allocation | 747 MiB |
| Final validation perplexity | 63.37 |

I sampled 512-token windows with replacement. Each update accumulated four batches of four windows. The CSV preserves the console precision. Each training loss covers one update. The throughput column measures training between log entries and excludes checkpoint writes and validation.

Validation used the same 32 sampled windows at each check (16,384 targets, seed 0). Perplexity comes from the final checkpoint loss of 4.148952007293701. These numbers describe that sample. A separate evaluation would be needed to measure performance on the entire validation split.

## Greedy generation

Prompt: `The sum of two consecutive odd numbers is`

The terminal printed the prompt followed by the continuation.

```text
The sum of two consecutive odd numbers is the same as the sum of the two sides.

The first is the same as the sum of the two sides of the two sides.

The sum of the two sides of the two sides is the same as the sum of the two sides.

The sum of the two sides of the two sides
```

Two consecutive odd numbers sum to a multiple of four. The continuation never states that property. This run establishes a baseline for next-token prediction. It provides no evidence yet of mathematical discovery.

## Repeat the run

From a fresh checkout with the dependencies installed, follow the [corpus instructions](../../corpus.md#reproduce) through tokenization. Then run these commands from the repository root.

```sh
python train.py --device cuda
python generate.py "The sum of two consecutive odd numbers is"
```

The training code was committed in `0c6bf8b`. The corpus snapshot was recorded in `61998a2`. The hashes below identify the original local artifacts. Hardware and library differences can change the results of a new run. The checkpoint and training data remain local.

```text
24481520b9eeead8b2ad1b8c9e98df6a5783613b305c642f6186aba156cf89cc  configs/pilot.toml
3722519b7d140580dc8eae31d6977da621ed8c3f80ff3160df5aca31f415ef65  tools/corpus/approved.json
89d58eb5ab2ddbb1e3e664f409e4280ebbf2471d1a24aa0f9ee312a1e217e3ee  tokenized/pilot/tokenizer.json
d62b585d63042e7ee027cd8a787401b336cf37c479698e26f7401054232e472b  tokenized/pilot/train.bin
24f6c1a3f7b139b29302152e60227cbb2f9b084ed5fd75a12cd71999411b47cd  tokenized/pilot/val.bin
bde9b94cb39ab1991e55c7856087a39aa52e31072d0274242dbd3102fdc48683  runs/pilot/latest.pt
```
