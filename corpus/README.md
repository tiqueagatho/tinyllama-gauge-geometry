# Evaluation corpus

Six plain-text extracts of English Wikipedia articles, tokenised with the
TinyLlama SentencePiece tokenizer (`tokenizer.model` shipped with the
checkpoints). Everything is truncated to the first 1024 tokens used, in 16
sequences of 64 tokens; the model predicts 63 positions per sequence
(1008 predictions per block).

| file | source article | offsets used | reads as |
|---|---|---|---|
| `wiki_Large_language_model.txt` | *Large language model* | 0 and 1024 | 2 blocks |
| `wiki_Linear_algebra.txt` | *Linear algebra* | 0 and 1024 | 2 blocks |
| `wiki_ann.txt` | *Neural network (machine learning)* | 0 | 1 block |
| `wiki_transformer.txt` | *Transformer (deep learning architecture)* | 0 | 1 block |
| `wiki_Cross-entropy.txt` | *Cross-entropy* | 0 | 1 block |
| `wiki_Perplexity.txt` | *Perplexity* | 0 | 1 block |

Eight blocks in total. Nothing is shuffled; the block list order in
`src/exp.py::build_blocks` is the order used everywhere.

## Why these texts

They are the technical background a language model is trained on, so the base
checkpoint is competent on them and the instruct checkpoint is not *better* at
them (chat tuning moves probability mass toward dialogue). This makes the
base↔instruct comparison informative: both endpoints are plausible, neither
is degenerate, and the gap between them is small ($+0.072$ nats).

## Licence and provenance

The text is adapted from Wikipedia and is therefore available under
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Attribution:
Wikipedia contributors. The extracts are verbatim article leads plus follow-on
paragraphs; only the whitespace was normalised.

If you re-fetch the articles from the live API the text will drift slightly; the
numbers in the paper only depend on the eight blocks being fluent English prose
of the same technical register, and we verified that the qualitative results
(no barrier for base↔instruct, +4.5 nats for two gauges) reproduce on other
blocks of the same articles.
