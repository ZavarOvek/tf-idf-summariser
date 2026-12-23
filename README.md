**English** | [Українська](README.uk.md)

[![CI](https://github.com/ZavarOvek/tf-idf-summariser/actions/workflows/ci.yml/badge.svg)](https://github.com/ZavarOvek/tf-idf-summariser/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)

# tfidf-sum — Extractive TF-IDF Summarizer (Ukrainian & English)

A command-line tool and Python library for extractive text summarization:
each sentence is scored by the TF-IDF weights of its terms, and the
top-weighted sentences are returned **in their original order**, so the summary
reads coherently.

It grew out of my applied-linguistics coursework at Taras
Shevchenko National University of Kyiv.

## Features

- Ukrainian and English, with a stopword list for each. The language is
  detected by script: any mostly Cyrillic text is treated as Ukrainian
- No model downloads: sentences are split by a regex that knows common
  abbreviations (`тис.`, `напр.`, `Dr.`, `e.g.`)
- Summary size by ratio (`--ratio 0.3`) or exact sentence count
  (`--sentences 5`)
- Optional length-bias correction (`--normalize`): score by the mean raw
  TF-IDF weight per distinct term instead of the sum, so neither long nor
  short sentences win by length alone
- Reports compression ratio and the highest-weighted terms of the document
- Deterministic, with no training and no API calls

## Install

```bash
pip install .
```

## Usage

```bash
tfidf-sum examples/sample_uk.txt --sentences 3 --top-terms 5
```

```
Він фіксує реальну вживаність мовних одиниць у текстах певного стилю. На
основі частотних даних будуються статистичні моделі лексики. Лематизація
дозволяє звести словоформи до початкової форми і точніше рахувати частоти.

[3 sentences, compression: 32%]

top terms:
  мови        0.677
  частотний   0.663
  стилю       0.654
  текстах     0.654
  полонини    0.500
```

This text about corpus linguistics has two off-topic sentences about the
Carpathians. They are left out here, but TF-IDF has no notion of topic: with
`--normalize` one of them gets in, because it consists of rare words.
`compression` is the share of the text that was kept.

## As a library

```python
from tfidfsum import summarize

result = summarize(open("article.txt", encoding="utf-8").read(), ratio=0.3)
print(result.text)
print(result.compression, result.top_terms[:5])
```

Text with no content words left after stop-word removal (only stop words,
numbers or symbols) raises `tfidfsum.SummarizationError`, a subclass of
`ValueError`; the CLI prints its message and exits with code 1.

## Limitations & roadmap

Extractive summarization reuses source sentences verbatim, so a pronoun at the
start of a sentence can lose its noun, like «Він» ("it") in the example above.
Planned: optional lemmatization for Ukrainian (pymorphy3) to merge inflected
forms before weighting, and a positional prior for news-style texts.

## Testing

```bash
pip install -e '.[dev]'
pytest
ruff check .
```

## License

MIT
