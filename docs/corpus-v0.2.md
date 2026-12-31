# Genesis corpus v0.2

Version 0.2 is the training corpus for Genesis 50M. It is about 30 times the size of the pilot and adds biology and modern mathematical reference text. The [v0.2 policy](protocol.md#corpus-v02-policy) decides what each field may contribute. The [pilot corpus](corpus.md) is unchanged and still rebuilds byte for byte.

## Sources

The [source list](../tools/corpus/sources-v0.2.json) pins 3,969 Project Gutenberg editions and one ProofWiki dump. Each Gutenberg entry records the ebook ID, title, credited contributors, release date, mirror URL, SHA-256, encoding and line ranges, as in the pilot. The 120 pilot books keep their reviewed ranges and splits.

**Project Gutenberg.** [catalog.py](../tools/corpus/catalog.py) chose candidates from the offline catalog `pg_catalog.csv` (SHA-256 `585d9527…`). It used Library of Congress classes and kept English-language books by authors who died in or before 1945.

| Domain | Classes | Selection |
| --- | --- | --- |
| Mathematics | QA | 34 editions approved by hand; the rest of QA was reviewed and rejected with reasons recorded in `MATH_REJECTED` |
| Physics, chemistry, earth science | QB, QC, QD, QE | All |
| Biology | QH, QK, QL, QR | All, with a separate filter for the nervous system and behaviour |
| Logic | BC | All |
| History | D, E, F, G | Seeded random draws of 500 and 400 |
| General English | PR, PS, PZ | Seeded random draws of 1,400 and 1,000 |

The catalog step drops titles, subjects and bookshelves that name machines, computing, the mind or statistics. It also drops duplicate title and author pairs. Fifty-one mathematics and physics books come from the TeX source of the Gutenberg edition, which keeps formulas that the plain text loses.

**ProofWiki.** The [XML dump](https://proofwiki.org/xmldump/latest.xml.gz) (SHA-256 `4451f82e7db56baa10988356c28d8a8fa294180cbf0237bc5ba4ed8b5484163b`) is licensed [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/). [proofwiki.py](../tools/corpus/proofwiki.py) reads definitions, theorems and proofs from the main namespace, and expands transclusions and equation templates into inline TeX. It skips pages whose titles or categories cover statistics, estimation, interpolation, numerical methods, optimization, control theory, game theory, logistic functions, neurons, automata and computing hardware. It also skips the held-out family of sums of cubes, and biographies, books and symbol pages. A page that uses an unknown template loses the affected paragraph.

## Snapshot

| Domain | Training books | Validation books | Training words | Validation words |
| --- | ---: | ---: | ---: | ---: |
| General English | 2,253 | 72 | 126.4M | 5.3M |
| History | 845 | 22 | 51.2M | 1.2M |
| Biology | 449 | 11 | 16.6M | 0.8M |
| Physics, chemistry, earth science | 229 | 7 | 9.4M | 0.3M |
| Mathematics, including ProofWiki | 59 | 4 | 3.2M | 0.1M |
| Logic | 17 | 1 | 0.9M | 0.1M |
| Total | 3,852 | 117 | 207.6M | 7.7M |

The 8,192-entry byte-level BPE vocabulary was trained on the training split only. The stored streams hold 305,454,801 training tokens and 11,371,615 validation tokens, 3.84 bytes per token. The validation stream decodes back to the exact text of every validation file.

Genesis 50M draws 15,000 updates of 65,536 tokens, 983M tokens with replacement, about 3.2 passes over the training stream.

ProofWiki contributes 1.83M words in 38,389 paragraphs, all in training. The snapshot has 3,442,695 paragraphs and 1,215,376,134 bytes. The [approved snapshot](../tools/corpus/approved-v0.2.json) records each file and its checksum.

Mathematics is 1.5% of the words and 2.0% of the training tokens (6,182,023, of which ProofWiki supplies 4,013,132). Prose and history dominate, so a 50M model will learn English style long before it learns proof. A later version needs more mathematics from sources that pass the same review.

## Selection decisions

Each book passed three stages.

1. **Book review.** [register.py](../tools/corpus/register.py) cleaned every candidate and counted strong signals: thinking machines, automata, neurons, synapses, cybernetics, least squares, the theory of errors, curve fitting, steepest descent, successive approximations, calculating engines, trial and error, the law of effect and conditioned reflexes. A book with more than one strong signal was excluded. Of 4,114 candidates, 3,849 new books were kept. Exclusions: 105 for strong signals, 105 for less than 3,000 clean words, 23 with no plain-text edition, 13 by authors of pilot validation books, 11 without Gutenberg body markers, and 8 biology books where more than 15% of paragraphs concern the mind.
2. **Paragraph rules.** [clean.py](../tools/corpus/clean.py) applies the pilot rules plus an estimation rule for the v0.2 exclusions: maximum likelihood, estimators, linear models, logistic regression, Newton's method, iterative methods, linear programming, dynamic programming, control theory, feedback systems, governors, Kalman filters, Hebb's rule and genetic algorithms. Up to twelve paragraphs on either side of a method, AI, analogy, review or estimation flag are removed, and three on either side of other flags. In biology books, paragraphs about brains, nerves, reflexes, instinct, learning, memory, consciousness, behaviour and imitation are removed with two neighbours on either side.
3. **Build checks.** Repeated paragraphs are removed across the whole corpus. One edition repeated another in full and is listed under `skipped` in the snapshot. Validation paragraphs that share a twelve-word window with training are dropped. Each primary author belongs to one split; new authors went 3% to validation per domain.

Version 0.2 changed four pilot behaviours, in the v0.2 profile only:

- **TeX.** [tex.py](../tools/corpus/tex.py) turns display environments into inline formulas, unwraps emphasis, drops figures and tables, and labels theorem environments. On the pilot's mathematics books this recovers 41% more words.
- **Acronyms.** AI, ML, ANN, BERT and similar acronyms match in upper case only, so the names Ann and Bert and the French *j'ai* no longer remove passages. Initials such as "A. I. Smith" are names.
- **Narrowed spellings.** The insect order Neuroptera, "our nearest neighbour", the Dutch *hebben* and the name Servoz no longer match. "Neural", "Hebbian", "servo motor" and the nearest-neighbour rule still do.
- **Duplicates.** An edition with no new paragraphs is skipped and listed, rather than stopping the build.

The rules still over-match on purpose. Removed paragraphs include "cube" in novels, roads with a "gradient", a "network" of canals and dialogue that someone "interpolated". About 99,000 paragraphs were removed as context around flags. A false positive costs text, and a missed explanation costs the experiment.

## Reproduce

Run from the repository root. The raw books live under `dataset/books/`, which Git ignores.

```sh
python -m tools.corpus.build --sources tools/corpus/sources-v0.2.json --profile v0.2 --output dataset/v0.2
python -m tools.corpus.verify --input dataset/v0.2 --sources tools/corpus/sources-v0.2.json --lock tools/corpus/approved-v0.2.json --profile v0.2
python prepare.py --config configs/genesis50m.toml --output tokenized/v0.2
```

The check reread all 3,442,695 paragraphs against the v0.2 rules and found no rule matches or shared validation windows. The flags file `dataset/v0.2.flags.json` holds excluded text and must never enter a split.

## Limits

Everything in the pilot's [limits](corpus.md#limits) applies. Two further points:

- ProofWiki is modern. Page filtering and the paragraph rules removed the learning methods they name, such as a theorem on optimal paths in dynamic programming. A modern result under a harmless title, phrased in words no rule names, could still remain.
- ProofWiki text is CC BY-SA 3.0. Redistributing the built corpus or its ProofWiki portion requires attribution and the same license. The repository holds only the code and the source list.
