# Genesis AI

Could a neural network reinvent the neural network?

I want to train a language model from scratch without exposing it to any information about artificial neural networks, machine learning, or even their existence.

The goal is to give it enough mathematical knowledge and reasoning ability to derive new formulas, solve complex problems, and develop its own theories.

What I'm curious about is whether, given the right problems, it could independently discover the principles behind the very technology it runs on.

The tricky part is deciding what the model gets to read. A calculus book can teach the chain rule. What if the next chapter uses it to adjust a formula until it fits a set of observations? For the first run, I'd keep the calculus and leave that example out. The [draft protocol](docs/protocol.md) explains where I draw the line and how I'll judge the answers.

## Try it

The [pilot](configs/pilot.toml) is an 11-layer decoder with 9,885,440 parameters at a vocabulary size of 4,096. The research corpus is still in preparation.

Use Python 3.11 or newer in a virtual environment. If you already have PyTorch 2.10 installed for your GPU, keep that build.

```sh
python -m pip install -r requirements.txt
python -m genesis
python -m unittest discover -s tests -v
python train.py --smoke
```

The smoke test trains a byte-level BPE tokenizer on synthetic text, runs two optimizer updates, checks validation loss and writes a temporary checkpoint. It discards the files on exit. It uses CUDA when available. Pass `--device cpu` to run on the CPU.

## Train on reviewed text

Keep the final evaluation prompts separate. Put reviewed UTF-8 `.txt` files directly in `dataset/approved/train/` and `dataset/approved/val/`, with different sources in each. Each split needs at least 513 tokens. Preparation checks for identical files across splits. Review the contents and near-duplicates separately.

```sh
python prepare.py
python train.py --stop-after 10
python generate.py "The area of a rectangle is"
python train.py --resume
```

Only training text contributes to the vocabulary. Each digit stays separate, including in years and decimal fractions. A small corpus may yield fewer than 4,096 tokens. The embedding table uses the actual vocabulary size and doubles as the output projection.

Preparation writes `tokenized/pilot/` and refuses to overwrite an existing directory. For a new dataset, use `prepare.py --output PATH` and `train.py --data PATH --run NEW_RUN`. Pass the corresponding `--tokenizer` and `--checkpoint` paths to `generate.py`.

A fresh `python train.py` runs the whole 1,000-update pilot in FP32. Each update accumulates four batches of four 512-token windows. The trainer checks fixed validation windows and replaces `runs/pilot/latest.pt` every 100 updates and at a planned stop. Resume requires the same configuration and data. After an interruption, work since the last checkpoint is lost.

Ali Sultonov (Troxter222) · [MIT License](LICENSE) · [Citation](CITATION.cff)
