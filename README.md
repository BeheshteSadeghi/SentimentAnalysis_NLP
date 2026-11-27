# IMDb Review Sentiment

Classifies positive and negative reviews with TF-IDF and logistic regression.

[Run the project](#quick-start) · [Verification](#verification) · [Files](#repository-map)

| | |
| --- | --- |
| Stack | Python · TF-IDF · scikit-learn |
| Entry point | [`classify.py`](classify.py) |
| Focus | nlp · sentiment-analysis · tf-idf · scikit-learn |

## How it works

`IMDb corpus → training vocabulary → logistic regression → held-out classification report`

## Quick start

```sh
python -m pip install -r requirements.txt
python classify.py path/to/aclImdb
```

Download and extract the Large Movie Review Dataset. The runner uses the official `train` and `test` directories, each with `pos` and `neg` folders. It also accepts a CSV with `review` and `sentiment` columns and creates a stratified holdout after removing duplicate reviews. The vocabulary is learned from training data only. [Stanford Large Movie Review Dataset](https://ai.stanford.edu/~amaas/data/sentiment/)

The [earlier notebook](SentimentAnalysisOfIMDBReviews.ipynb) explores Naive Bayes, logistic regression, and alternative text encodings. The [project write-up](Sentiment%20Analysis%20of%20IMDB%20Reviews.pdf) describes the original experiment.

## Verification

The CLI smoke test ran on a small local fixture. The full benchmark supports the official IMDb split or a stratified CSV split.

## Repository map

| Path | Purpose |
| --- | --- |
| [`classify.py`](classify.py) | CLI and model |
| [`SentimentAnalysisOfIMDBReviews.ipynb`](SentimentAnalysisOfIMDBReviews.ipynb) | Earlier comparison |
| [`Sentiment Analysis of IMDB Reviews.pdf`](Sentiment%20Analysis%20of%20IMDB%20Reviews.pdf) | Project report |

## Scope

A copy of the IMDb corpus is required for a representative evaluation.
