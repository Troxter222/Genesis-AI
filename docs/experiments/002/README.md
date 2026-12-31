# Run 002 · Continuing Genesis 10M

31 December 2026

How much more can the first model learn from the same books? Another 1,000 updates on the same corpus lowered full validation perplexity from 61.61 to 49.29. Arithmetic and greedy repetition did not improve.

![Loss from step 1,000 to 2,000. Training loss goes from 3.8624 to 3.6180 and validation loss from 4.1490 to 3.9216.](loss.svg)

[Download the logged metrics](metrics.csv) · [Run 001](../001/README.md) · [Corpus and exclusions](../../corpus.md)

I kept the [pilot corpus](../../corpus.md), tokenizer, model architecture, AdamW state and sampling sequence from [run 001](../001/README.md). The second schedule starts at step 1,000. It warms up to 0.00025 over ten updates, then decays to 0.000025. Another 1,000 updates add 8,192,000 target tokens sampled with replacement. The two stages together process 16,384,000 targets.

## How I compared the checkpoints

The training log uses the same 32 validation windows as the pilot. For the comparison I also scored each of the nine validation books in full. The model starts each book from its beginning token. Every block of up to 512 predictions uses the previous token as its first input. No context crosses between books. This scores 889,907 targets, including the nine end tokens and excluding the nine beginning tokens. The aggregate weights each prediction equally.

For arithmetic I used operand pairs from 15 through 24 and 1 through 5. Each pair gives two prompts. For example, given `17 + 3 =` and `17 - 3 =`, which of the same two endings, ` 20.` or ` 14.`, does the model prefer? I compared the log probabilities of the entire endings, counting ties as misses. A pair only passes if both choices are right. The [probe](../../../tools/probe.py) checks sensitivity to the operator in this format. It does not test free-form calculation.

For repetition I used the same twelve prompts with both models. Each continuation contains up to 64 generated tokens. I counted overlapping four-token sequences, measured the fraction that had appeared earlier in the same continuation and averaged the fractions across prompts. The sampling run uses temperature 0.75, top-k 40, top-p 0.9, a repetition penalty of 1.1 over the last 64 generated tokens and seed 42 per prompt. The greedy run always takes the highest-scoring token. These are exploratory checks on a small set of prompts.

## Reproduce

Start with the original pilot checkpoint and its tokenized files. Use a fresh output directory for a new run. The original file stays unchanged.

```sh
python evaluate.py runs/pilot/latest.pt --device cuda
python train.py --device cuda --config configs/continue.toml \
  --extend-from runs/pilot/latest.pt --run runs/continuation
python evaluate.py runs/continuation/latest.pt --device cuda
python -m tools.probe runs/pilot/latest.pt
python -m tools.probe runs/continuation/latest.pt
```

After an interruption, resume from the latest saved step of the second schedule.

```sh
python train.py --device cuda --config configs/continue.toml --run runs/continuation --resume
```

Use the new weights for generation. Omit the sampling options to reproduce greedy decoding.

```sh
python generate.py "The sum of two consecutive odd numbers is" \
  --checkpoint runs/continuation/latest.pt --temperature 0.75 \
  --top-k 40 --top-p 0.9 --repetition-penalty 1.1 --seed 42
```

## Results

| Measure | Run 001 (step 1,000) | Run 002 (step 2,000) |
|---|---|---|
| Validation loss, 32 fixed windows | 4.1490 | 3.9216 |
| Loss, all nine validation books | 4.1208 | 3.8976 |
| Perplexity, all nine validation books | 61.61 | 49.29 |
| Arithmetic pairs with both endings right | 1 / 50 | 3 / 50 |
| `+` prompts right / `-` prompts right | 9 / 42 | 9 / 41 |
| Repeated 4-grams, greedy | 56.6% | 58.2% |
| Repeated 4-grams, sampled | 0.27% | 0.41% |
| Throughput | ~19,500 tokens/s | ~19,300 tokens/s |
| Peak CUDA allocation | 747 MiB | 746 MiB |

Full numbers and every continuation are in [baseline.json](baseline.json), [continued.json](continued.json), [baseline-probe.json](baseline-probe.json) and [continued-probe.json](continued-probe.json).

Validation loss on the 32 windows went up once, from 4.1490 to 4.1739 at step 1,100, while the learning rate warmed up again. After that it fell at every evaluation: 4.1167, 4.0842, 4.0423, 4.0134 and 3.9848 at step 1,600, then 3.9629, 3.9435, 3.9276 and 3.9216 at step 2,000.

The run stopped after step 1,650. I resumed it from the step 1,600 checkpoint. The repeated steps 1,610 to 1,650 reproduced the original training losses to four decimals, so resuming restores the model, optimizer and sampling state exactly. [metrics.csv](metrics.csv) takes steps up to 1,600 from the first log and the rest from the resumed one. Both console logs stay local in `runs/`.

## What this shows

- **Language modelling improved.** The same books trained for another 1,000 updates at a lower learning rate cut full validation perplexity by about 20%. The loss on held-out books kept falling, so the model is not yet overfitting, even though it has now seen about 2.4 times as many targets as the corpus holds.
- **Arithmetic did not improve in any meaningful way.** The model prefers the subtraction ending for most pairs regardless of the operator, which is why `-` prompts score high and `+` prompts score low. A model that ignores the operator picks the same ending for both prompts and never passes a pair; a coin flip per prompt would pass about 12 of 50. Three pairs means the operator barely changes the preference, so this is not evidence of calculation. The corpus contains little worked arithmetic in this format.
- **Greedy decoding still loops.** The new weights repeat as much as before under greedy decoding, so the gain in loss does not fix degenerate argmax continuations. Sampling with the settings above keeps repetition below 0.5% for both checkpoints.
- **Sampled text is more on topic.** Prompts about circles now get continuations about radius, circumference and angles, and astronomy prompts stay with the earth, sun and orbits. The sentences are still not mathematically correct.

These are small, exploratory checks: 12 prompts, 50 arithmetic pairs and one seed.

## Next step

More epochs over 6.9M tokens give diminishing returns. The next run should grow the corpus, mainly with mathematics and worked numerical examples, and train Genesis 10M again from scratch with the same evaluation, so that the effect of the data can be compared with this run.
