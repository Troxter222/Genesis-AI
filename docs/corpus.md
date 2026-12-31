# Genesis pilot corpus

The pilot asks whether a model can continue a short piece of mathematical English. A good continuation would justify a harder experiment. It would say little on its own about the independent discovery of a learning algorithm.

## Sources

The [source list](../tools/corpus/sources.json) pins 120 English-language editions from [Project Gutenberg](https://www.gutenberg.org/ebooks/offline_catalogs.html). Each entry records the ebook ID, title, credited contributors, digital release date, mirror URL, SHA-256, encoding and inclusive source line ranges. The release date belongs to the transcription. Some scans and editorial work are recent. Each source contributes selected passages only.

I matched all 120 IDs and release dates to the [Project Gutenberg RDF catalog](https://www.gutenberg.org/cache/epub/feeds/rdf-files.tar.bz2). Every record reported “Public domain in the USA.” The archive changes daily. The SHA-256 of the compressed catalog used for this check was `d7c7f28d5fdd8033f1f1c1e0da4b22a2eeac21eadf7a3f28080a8ee40b9c1050`.

I used historical books because an account of a modern method in a contemporary textbook can survive a simple vocabulary filter. The source list excludes modern textbooks, web discussions, encyclopedias, code, model outputs and generated exercises. The full text of the repository stays outside the corpus.

| Domain | Training books | Validation books | Examples |
| --- | ---: | ---: | --- |
| Mathematics | 37 | 3 | [Boyden on algebra](https://www.gutenberg.org/ebooks/13309), [Thompson on calculus](https://www.gutenberg.org/ebooks/33283), Euclid |
| Logic | 12 | 1 | Deduction, induction, symbolic logic and philosophical dialogues |
| Physics and earth science | 34 | 3 | Light, electricity, mechanics, astronomy and geology |
| General English | 28 | 2 | School readers, dialogue and narrative prose |

The text comes from the source books. There are no generated answers, added instructions, domain labels or book titles prepended to passages. Domain names are broad editorial groupings. For example, mathematical history counts toward mathematics.

## Pilot snapshot

The 4,096-entry byte-level BPE vocabulary was trained on the 111 training books. The 9 validation books use that same vocabulary. Counts include document boundaries and whitespace.

| Subject | Training tokens | Validation tokens |
| --- | ---: | ---: |
| Mathematics | 838,560 | 115,365 |
| Logic | 849,943 | 108,790 |
| Physics and earth science | 2,236,891 | 194,287 |
| General English | 3,002,508 | 471,474 |
| Total | 6,927,902 | 889,916 |

The 72,472 training paragraphs and 8,855 validation paragraphs passed the final rules. The build removed 152 repeated paragraphs and 13 validation paragraphs with shared windows. A separate comparison of all 474,071 distinct normalized validation windows found no matches within training paragraphs. Both stored token streams decoded back to the source text of every approved file.

The default 1,000 updates draw 8,192,000 target tokens with replacement. Windows can repeat and some passages may never be sampled. Use this run to test the training pipeline and establish a baseline before planning a longer run.

## Selection decisions

- Keep symbolic differentiation, the chain rule, direct algebraic solutions and mathematical proofs. Exclude numerical optimization, adjusting parameters to observations, learning machinery and accounts of AI. Exclude descriptions of neuron models, including biological terminology that might give hints.
- Leave out [Venn's *Logic of Chance*](https://www.gutenberg.org/ebooks/57359) and [Clerke's history of astronomy](https://www.gutenberg.org/ebooks/28247) because they discuss least squares. Omit chapter XI of *Calculus Made Easy* and later sections of two mathematical histories. The arithmetic of sums of cubes is reserved for evaluation.
- Select line ranges before cleaning. Remove transcription markup, license boilerplate, advertising, references to missing figures, fragmentary text and unbalanced equations. Keep readable inline TeX. Omit selected obsolete scientific claims and historical slurs. The [rules](../tools/corpus/clean.py) apply to the extracted source paragraphs and cleaned text.
- Exclude up to twelve surrounding paragraphs on either side of a method or AI flag and three around a held-out formula flag. Some flags are false positives. An electrical transformer and the geometric angle gPt can both trigger a rule.
- Assign each ebook and primary author to one split. Remove repeated paragraphs using lowercase ASCII words and numbers as the key. Drop validation paragraphs that share a contiguous sequence of twelve words or numbers with a training paragraph, ignoring case, punctuation and numeric values.
- Keep final discovery prompts and formula tests separate from validation. The ordinary validation books measure next-token prediction on unfamiliar prose. Problem families across all books have not been exhaustively labelled.

## Reproduce

Run from the repository root with the project environment. The first command requires curl and an internet connection on a fresh checkout. Skip it if the approved corpus is already present.

```sh
python -m tools.corpus.build --fetch
python -m tools.corpus.verify
python prepare.py
python -m tools.corpus.token_stats
```

The builder reads only the selected sources under `dataset/books/`. It refuses to overwrite an output directory and stops if a source hash changes. A changed mirror file needs a fresh review because its line numbers may have shifted. Use `--output dataset/rebuild` to compare a second build. The sibling flags file can contain excluded material and must never be added to a split.

The [approved snapshot](../tools/corpus/approved.json) records each clean file and its checksum. The preparation command checks that snapshot before training BPE. The tokenizer learns exclusively from `train`. The binary streams contain one BOS/EOS pair per book and the encoded paragraph separators. The local dataset and token files are ignored by Git.

## Limits

The review combined source selection, inspection of passages and automatic checks. It cannot guarantee the absence of every indirect explanation or mathematical equivalent. In particular, the model can learn ordinary mathematical ideas relevant to its own construction. That is the point of the experiment.

Historical texts contain outdated terminology, biases and scientific errors. Some retained paragraphs depend on surrounding material that was removed. A formula in a source is not a verified answer key. The reading level and notation also differ from present-day English.

The [Project Gutenberg reuse policy](https://www.gutenberg.org/policy/permission.html) describes US status and jurisdictional limits. The project's MIT license covers the software. It does not grant rights to third-party books. Check applicable local rights before redistributing any text.
