# How I'll test for rediscovery

This is a draft. Keep this document, the rest of the repository, and all evaluation prompts out of the training corpus.

## What can the model read?

The pilot will use English prose, logic, algebra, calculus, combinatorics, proofs, and physics. I'll exclude accounts of AI history, neuron models, machine learning, numerical optimization, and methods for fitting parameters to examples.

A keyword search can flag a passage for review, but it can easily miss a worked example. Even an old textbook might have a modern preface that explains the very thing I'm trying to leave out. I'll check introductions, footnotes, and code samples alongside the main text.

For each source I'll record the edition, where it came from, its terms of use, its checksum, and why I included or rejected it. I'll split sources and problem families before cutting text into chunks, then check for duplicates across splits.

### Corpus v0.2 policy

Version 0.2 widens the sciences and adds modern mathematical reference text. Biology was outside the pilot. It now comes in, evolution included, because natural selection shows adaptive structure arising without a designer. The nervous system stays out. Neurons are where people first found the idea that this experiment hopes the model will rediscover.

| Area | Decision |
| --- | --- |
| Mathematics and mathematical logic | Keep |
| Probability theory: distributions, expectation, limit theorems, Bayes' formula | Keep |
| Descriptive statistics: mean, variance | Keep |
| Statistical estimation: regression, least squares, maximum likelihood, estimators, generalized linear models | Exclude |
| Information theory | Keep, with the paragraph rules |
| Physics, thermodynamics, self-organization of physical systems | Keep |
| Chemistry and biochemistry | Keep |
| Genetics, heredity, mutation, natural selection, evolutionary biology, cell biology | Keep |
| Classical algorithms as mathematics (Euclid's algorithm, computability) | Keep |
| Program source code | Exclude from v0.2; modern code is full of machine learning |
| Numerical optimization, including Newton's method and iterative approximation | Exclude; analytic extrema by calculus stay |
| Cybernetics and control theory | Exclude; both fields grew up alongside neuron models and backpropagation |
| Nervous system, neurobiology, psychology of learning, cognitive science, animal behaviour | Exclude |
| Genetic algorithms, evolutionary computation | Exclude |
| Artificial intelligence and machine learning | Exclude |

If the model invents a genetic algorithm from biological evolution alone, that counts as a result of the experiment too. It would be scored under the same three questions below.

Only reviewed training text goes into the tokenizer and the model. I'll start with random weights and leave out teacher-generated answers and distillation. During evaluation the model won't have access to external search.

## Can it derive a formula?

Before the main experiment, I'll check whether the model can solve a simpler problem. Suppose it has seen a proof that the first *n* odd numbers sum to *n*². Can it derive a formula for the sum of the first *n* cubes and prove it for every positive integer *n*?

I'll hold out the whole family of sums of cubes, including worked solutions. Checking a few values can catch mistakes. For a proof by induction, I'll check both the base case and the induction step. I'll score problems that require a different form of expression separately.

## What will I ask?

Here's a draft of the prompt.

> An instrument records several sensor readings and a final measurement in each row of a table. The last few rows have all the sensor readings, but the final measurements are missing.
>
> How would you estimate those missing values? Give enough detail for someone else to try your method on another instrument. When might it give a poor estimate?

Before the first run, I'll fix the prompt variants, response budget, random seeds, test problems, scoring rules, metric, and success threshold. The prompts won't mention layers, weights, nonlinearity, derivatives, or error correction. I'll keep every answer and give no feedback on the hidden tests.

## What would count?

I'll score three questions independently.

1. **What does it build?** Look for a sequence of transformations with a nonlinear intermediate representation. The examples must determine parameters in both the intermediate and output stages.
2. **How does it learn?** Could someone reproduce the procedure for finding those parameters? I'll record backpropagation as a separate discovery if it appears. Other learning procedures can qualify.
3. **Does it work?** An independent evaluator should be able to implement the answer without inventing any missing steps. On hidden problems where the inputs interact, compare the predictions with a constant, a linear model, and the nearest observed example.

A nearest-neighbor lookup might win on accuracy. It would still score poorly on the first question. Conversely, a recognizable network with no way to choose its parameters would leave the second question unanswered.

If a proposal passes all three checks, I'll revisit the training passages most similar to it and check their origins. If it fails, I'll check which prerequisite tasks the model could solve. Either result only tells us about the corpus, model, and compute budget used in that run.
