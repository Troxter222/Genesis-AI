# Genesis AI

Could a neural network reinvent the neural network?

I want to train a language model from scratch without exposing it to any information about artificial neural networks, machine learning, or even their existence.

The goal is to give it enough mathematical knowledge and reasoning ability to derive new formulas, solve complex problems, and develop its own theories.

What I'm curious about is whether, given the right problems, it could independently discover the principles behind the very technology it runs on.

The tricky part is deciding what the model gets to read. A calculus book can teach the chain rule. What if the next chapter uses it to adjust a formula until it fits a set of observations? For the first run, I'd keep the calculus and leave that example out. The [draft protocol](docs/protocol.md) explains where I draw the line and how I'll judge the answers.

## First training run

Genesis 10M completed 1,000 updates in 7 minutes 20 seconds on a GTX 1650. Validation loss fell from 5.58 to 4.15 on a fixed sample. The model still got stuck repeating a phrase when asked about odd numbers.

[See the loss curve, metrics and generated text](docs/experiments/001/README.md)

## Second training run

I continued the same model for another 1,000 updates on the same books at a lower learning rate. Perplexity on the full validation books fell from 61.61 to 49.29. Arithmetic did not improve: in 3 of 50 pairs like `17 + 3 =` and `17 - 3 =` the model preferred the right answer for both. With greedy decoding it still repeats itself. Sampled text stays closer to the topic of the prompt but is not yet correct. The next step is a larger corpus with more mathematics, not more passes over the same 6.9M tokens.

[See the comparison, probes and samples](docs/experiments/002/README.md)

## Corpus v0.2

Genesis 50M read 3,969 historical books and the ProofWiki library of definitions and proofs: 215M words and 305M training tokens, about 44 times the pilot. Biology is new, evolution included. The nervous system, behaviour, statistical estimation, numerical optimization and control theory stay out, as the [v0.2 policy](docs/protocol.md#corpus-v02-policy) explains. Mathematics is only 1.5% of the words and 2.0% of the training tokens.

[See the sources, rules and numbers](docs/corpus-v0.2.md)

## Third training run

Genesis 50M trained on corpus v0.2 for 15,000 updates, 983M tokens, in 41 minutes on a rented H100 for $3.61. On the pilot's validation books it scores 1.124 bits per byte, against 1.583 for Genesis 10M. Sampled text is fluent English and stays on topic for a few sentences. Arithmetic is no better than chance, and greedy decoding still loops. The model has learned how each field sounds, not how to reason in it. The next corpus needs more mathematics.

[See the results, probes and samples](docs/experiments/003/README.md)

## Benchmark

Lower loss says the model sounds more like its books. It does not say the model reasons. The frozen Genesis Benchmark has 623 tasks in arithmetic, equations, sequences, algebraic simplification, logic, formulas and proof steps. Simple strategies that read no model, such as picking the shortest answer or copying from the prompt, stay at or below chance, with one noted exception. None of the task texts appear in any training corpus. All three checkpoints so far score at chance in every area. That is the baseline the next corpus has to move.

[See the tasks, rules and results](docs/benchmark.md)

## Try it

The [pilot](configs/pilot.toml) is an 11-layer decoder with 9,885,440 parameters at a vocabulary size of 4,096. The [pilot corpus](docs/corpus.md) contains selected passages from 120 historical books.

Use Python 3.11 or newer in a virtual environment. If you already have PyTorch 2.10 installed for your GPU, keep that build.

```sh
python -m pip install -r requirements.txt
python -m genesis
python -m unittest discover -s tests -v
python train.py --smoke
```

The smoke test trains a byte-level BPE tokenizer on synthetic text, runs two optimizer updates, checks validation loss and writes a temporary checkpoint. It discards the files on exit. It uses CUDA when available. Pass `--device cpu` to run on the CPU.

## Train on reviewed text

On a fresh checkout, [build the corpus](docs/corpus.md#reproduce) first. The preparation script checks the reviewed files before learning the vocabulary. Skip the first command if `tokenized/pilot/` is already prepared.

```sh
python prepare.py
python train.py --stop-after 10
python generate.py "The area of a rectangle is"
python train.py --resume
```

Only training text contributes to the vocabulary. Each digit stays separate, including in years and decimal fractions. A small corpus may yield fewer than 4,096 tokens. The embedding table uses the actual vocabulary size and doubles as the output projection.

Preparation writes `tokenized/pilot/` and refuses to overwrite an existing directory. For a second copy of the same snapshot, use `prepare.py --output PATH` and `train.py --data PATH --run NEW_RUN`. Pass the corresponding `--tokenizer` and `--checkpoint` paths to `generate.py`.

Score a checkpoint on all validation books, run the arithmetic and repetition probe, or sample instead of always taking the most likely token:

```sh
python evaluate.py runs/pilot/latest.pt
python -m tools.probe runs/pilot/latest.pt
python generate.py "The area of a rectangle is" --temperature 0.75 --top-k 40 --top-p 0.9 --repetition-penalty 1.1
```

A fresh `python train.py` runs the whole 1,000-update pilot in FP32. Each update accumulates four batches of four 512-token windows. The trainer checks fixed validation windows and replaces `runs/pilot/latest.pt` every 100 updates and at a planned stop. Resume requires the same configuration and data. After an interruption, work since the last checkpoint is lost.

Ali Sultonov (Troxter222) · [MIT License](LICENSE) · [Citation](CITATION.cff)
