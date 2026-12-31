# Genesis Benchmark v1

Is Genesis getting better at reasoning, or only at sounding like a textbook? Loss and bits per byte measure the second. This benchmark measures the first with 623 fixed tasks in seven areas. Every model in this project so far scores at chance.

The [task file](../benchmark/genesis-bench-v1.jsonl) is frozen. Its SHA-256 is `2eed1b2cbb1133fcbca4b2e1f8b1635f6c592794b83717cb8aadd3fc38032197`, and the [scorer](../tools/bench/score.py) refuses any other file. A change of task means a new version of the benchmark, not an edit of this one.

## Tasks

| Area | Example | Choice tasks | Chance | Generation tasks |
| --- | --- | ---: | ---: | ---: |
| Arithmetic | `35 times 7 is` → 245 | 77 | 25% | 40 |
| Equations | `If 3x - 10 = 2, then x =` → 4 | 80 | 25% | 40 |
| Sequences | `The next number in the series 16, 23, 32, 43, 56 is` → 71 | 72 | 25% | 40 |
| Simplification | `9(y + 7) =` → 9y + 63 | 73 | 25% | |
| Logic | `If a yeb is loud, it is warm. This yeb is loud. Therefore it is` → warm | 80 | 50% | |
| Formulas | values for n = 1 to 4 → `n^2 + 72` | 41 | 25% | |
| Proof steps | transitivity, divisibility, parity, substitution | 80 | 50% | |

Arithmetic uses four formats for addition, subtraction and multiplication: `17 + 3 =`, `17+3=`, `17 plus 3 is` and a sentence. Logic uses invented nouns such as *wug* and *blicket*, so world knowledge cannot help.

[make.py](../tools/bench/make.py) generates every task from seed 20270101 and reproduces the frozen file byte for byte.

## Scoring

**Choice tasks.** The model scores each ending after the same prompt by its total log probability. The first ending listed in the file is correct. *Accuracy* picks the highest total. *Normalized accuracy* divides each total by the ending's length in UTF-8 bytes first, as in lm-evaluation-harness. This removes most of the preference for short endings and does not depend on the tokenizer.

**Generation tasks.** Each prompt starts with three solved examples in the same format, from a separate draw. The model decodes greedily for up to 12 tokens or one line. A task counts as correct if the first integer it writes equals the answer.

A 95% interval on 80 two-way tasks is about ±11 points around 50%. Differences smaller than that are noise.

## Keeping shortcuts out

A model can pass choice tasks without reasoning if the right ending is the shortest, repeats words from the prompt, or copies a pattern from earlier in the prompt. [baselines.py](../tools/bench/baselines.py) scores four strategies that read no model:

| Strategy | Picks the ending that | Best area | Overall |
| --- | --- | --- | ---: |
| shortest | has the fewest characters | logic, 43% of 50% chance | 12% |
| overlap | shares the most words with the prompt | formulas, 44% of 25% chance | 10% |
| recent | ends with the word seen latest | proof steps, 49% of 50% chance | 12% |
| follow | follows the prompt's last word elsewhere, as in copying `c` from `b > c` after `a >` | logic, 50% of 50% chance | 14% |

Only formulas lets a strategy beat chance: the pronic answers `n(n + c)` contain *n* twice, and so does the prompt. Treat formula results with that in mind.

The design rules behind these numbers:

- Wrong numbers sit within three of the answer, or are off by one or ten, so size and digit count give no hint.
- Half the logic tasks need *not* in the right answer.
- In transitivity, divisibility and substitution tasks the wrong ending also appears in the prompt, after the same sign. The unrelated fact comes first in half the tasks and last in the other half.
- Formula distractors agree with the first value, so only the pattern decides.
- Endings within a task are distinct. A tie between two equal endings is impossible.

I found these rules by scoring draft versions on the existing checkpoints. An early draft let Genesis 50M answer 78% of proof steps; it was copying the number from the prompt that followed the same sign. Each revision removed a shortcut the baselines or the models exposed, then I froze the file. The final results are at chance, so the revisions did not tune the tasks towards these models, but later models are the real test.

## Contamination

[contamination.py](../tools/bench/contamination.py) searches every training text for every task key and solved example, with case and spaces ignored. `17 + 3 = 20` in a book matches the key `17+3=20`. The search found the Fibonacci, triangular and powers-of-three series and two sums in the v0.1 and v0.2 training text. The generator now leaves those out, and the [final check](benchmark/contamination.json) finds no match in 3,963 training files.

Sums of cubes are absent. The protocol reserves them for its own test.

Every future corpus must pass the same check with zero matches before training. This applies especially to any generated exercises: their generator must skip the benchmark's keys, which `tools.bench.contamination.keys()` returns.

## Results

Normalized accuracy, with plain accuracy in brackets. Chance is the expected score of a uniform guess.

| Area | Chance | Genesis 10M, run 001 | Genesis 10M, run 002 | Genesis 50M, run 003 |
| --- | ---: | ---: | ---: | ---: |
| Arithmetic | 25% | 27% (27%) | 25% (25%) | 16% (14%) |
| Equations | 25% | 20% (19%) | 24% (25%) | 24% (21%) |
| Sequences | 25% | 31% (31%) | 32% (32%) | 19% (17%) |
| Simplification | 25% | 12% (23%) | 10% (22%) | 16% (21%) |
| Logic | 50% | 51% (47%) | 53% (49%) | 65% (50%) |
| Formulas | 25% | 7% (12%) | 12% (17%) | 12% (12%) |
| Proof steps | 50% | 59% (59%) | 56% (55%) | 38% (42%) |
| All choice tasks | 33% | 32% (33%) | 32% (33%) | 29% (27%) |
| Generation, 120 tasks | | 0 | 0 | 2 |

No model reasons above chance in any area. The 50M model's normalized logic score of 65% has a one-sided binomial p of 0.005, but its plain accuracy is exactly 50%, earlier drafts of the same task families gave it 53–55%, and the table makes about thirty comparisons. I don't count it as evidence. The two generated answers were both equations.

The 50M model falls below chance in arithmetic, sequences and proof steps. It has systematic preferences, for example the value of *x* over the difference in substitution tasks, that point the wrong way. Below-chance scores show bias, not negative ability.

Result files: [run 001](benchmark/genesis-10m-run001.json), [run 002](benchmark/genesis-10m-run002.json), [run 003](benchmark/genesis-50m-run003.json), [baselines](benchmark/baselines.json).

## Reproduce

```sh
python -m tools.bench.make --output /tmp/check.jsonl   # byte-identical to the frozen file
python -m tools.bench.contamination dataset/approved/train dataset/v0.2/train
python -m tools.bench.baselines
python -m tools.bench.score runs/genesis-50m-v0.2-h100/latest.pt --tokenizer tokenized/v0.2/tokenizer.json
```

The unit tests check that the generator reproduces the pinned file, that numeric answers are right, that endings are distinct, that the excluded keys and sums of cubes stay out, and that logic needs *not* half the time.

## Limits

- Choice tasks only ask which ending the model prefers. They cannot show a derivation.
- The formula area has 41 tasks and a strategy that beats chance.
- Generation requires the answer's exact format after three examples. A model that knows the answer but writes it in words scores zero.
- None of this tests the main question of the protocol, whether the model can invent a learning method. It tests the prerequisites.
