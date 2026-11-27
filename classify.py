import argparse
from pathlib import Path

import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline


def read_corpus(path):
    if path.is_file():
        data = pd.read_csv(path).dropna(subset=['review', 'sentiment']).drop_duplicates(subset=['review'])
        return train_test_split(data['review'], data['sentiment'], test_size=.25,
                                stratify=data['sentiment'], random_state=42)
    texts, labels = [], []
    for split in ('train', 'test'):
        paths = {label: sorted((path / split / folder).glob('*.txt'))
                 for label, folder in [('negative', 'neg'), ('positive', 'pos')]}
        if any(not matches for matches in paths.values()):
            raise ValueError(f'{split} needs both pos and neg review files.')
        texts.append([file.read_text(encoding='utf-8') for matches in paths.values() for file in matches])
        labels.append([label for label, matches in paths.items() for _ in matches])
    return texts[0], texts[1], labels[0], labels[1]


def main():
    parser = argparse.ArgumentParser(description='Evaluate an IMDb sentiment classifier.')
    parser.add_argument('data', type=Path, help='IMDb corpus directory or CSV with review and sentiment columns.')
    args = parser.parse_args()
    try:
        train_x, test_x, train_y, test_y = read_corpus(args.data)
    except (KeyError, OSError, ValueError) as error:
        parser.error(str(error))
    models = {
        'majority class': DummyClassifier(strategy='most_frequent'),
        'TF-IDF and logistic regression': make_pipeline(
            TfidfVectorizer(ngram_range=(1, 2), max_features=50_000, sublinear_tf=True),
            LogisticRegression(max_iter=1000),
        ),
    }
    for name, model in models.items():
        model.fit(train_x, train_y)
        print(f'\n{name}\n{classification_report(test_y, model.predict(test_x), zero_division=0)}')


if __name__ == '__main__':
    main()
