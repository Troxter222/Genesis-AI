# Genesis AI

Could a neural network reinvent the neural network?

I want to train a language model from scratch without exposing it to any information about artificial neural networks, machine learning, or even their existence.

The goal is to give it enough mathematical knowledge and reasoning ability to derive new formulas, solve complex problems, and develop its own theories.

What I'm curious about is whether, given the right problems, it could independently discover the principles behind the very technology it runs on.

The tricky part is deciding what the model gets to read. A calculus book can teach the chain rule. What if the next chapter uses it to adjust a formula until it fits a set of observations? For the first run, I'd keep the calculus and leave that example out. The [draft protocol](docs/protocol.md) explains where I draw the line and how I'll judge the answers.

## What works today

I've sketched out the [pilot model](configs/pilot.toml). The code checks its settings. I haven't assembled the training corpus or trained a model yet.

Run the configuration check and tests with Python 3.11 or newer. No extra packages are needed.

```sh
python3 -m genesis
python3 -m unittest discover -s tests -v
```

Ali Sultonov (Troxter222) · [MIT License](LICENSE) · [Citation](CITATION.cff)
