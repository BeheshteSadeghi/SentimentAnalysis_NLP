# IMDb Movie Review Sentiment Classification

Compare a TF-IDF and logistic regression classifier with a majority-class baseline. The command reports per-class precision, recall, and F1 on a held-out set.

```sh
python -m pip install -r requirements.txt
python classify.py path/to/aclImdb
```

Download and extract the Large Movie Review Dataset. The runner uses the official `train` and `test` directories, each with `pos` and `neg` folders. It also accepts a CSV with `review` and `sentiment` columns and creates a stratified holdout after removing duplicate reviews. The vocabulary is learned from training data only. [Stanford Large Movie Review Dataset](https://ai.stanford.edu/~amaas/data/sentiment/)

The [earlier notebook](SentimentAnalysisOfIMDBReviews.ipynb) explores Naive Bayes, logistic regression, and alternative text encodings. The [project write-up](Sentiment%20Analysis%20of%20IMDB%20Reviews.pdf) describes the original experiment.
