# Naive Bayes Text Classification

A Multinomial Naive Bayes text classifier written from scratch with NumPy, then compared against scikit-learn's `MultinomialNB` on the same features and the same smoothing. Course assignment (NLP).

## Results

From the notebook run:

| Model | Training accuracy | Testing accuracy |
| --- | --- | --- |
| Manual Naive Bayes (NumPy) | 1.0000 | **0.8235** |
| scikit-learn MultinomialNB | 1.0000 | **0.8235** |

The two implementations produce identical predictions on both the training and the test set, which is the check that the manual version is correct.

Per-class report on the 17 test sentences:

| Class | Precision | Recall | F1 | Support |
| --- | --- | --- | --- | --- |
| Entertainment | 1.00 | 0.75 | 0.86 | 4 |
| Politics | 0.80 | 1.00 | 0.89 | 4 |
| Sports | 1.00 | 0.67 | 0.80 | 3 |
| Technology | 0.71 | 0.83 | 0.77 | 6 |
| Macro avg | 0.88 | 0.81 | 0.83 | 17 |

Training accuracy of 1.0 against 0.82 on the test set is the expected Naive Bayes behaviour on a small dataset.

## Data

85 short news-style sentences labelled with one of four classes: Technology (30), Politics (21), Entertainment (19), Sports (15). The dataset is small and synthetic, and its CSV (`synthetic_text_data.csv`) is not in this repository - the notebook reads it from `Downloads/synthetic_text_data.csv`. Any two-column CSV with `text` and `label` columns works.

## Steps

1. Load the data, drop missing values, show the class distribution.
2. Preprocess: lowercase, tokenize, remove punctuation. Stop-word removal and stemming are deliberately skipped, as the assignment did not ask for them.
3. Stratified 80/20 split (`random_state=42`): 68 training sentences, 17 test sentences.
4. Build the vocabulary from the **training set only**: 391 unique tokens.
5. Bag-of-Words counts: `(68, 391)` train matrix, `(17, 391)` test matrix.
6. Visualise word frequencies, class distribution, sentence lengths and a word cloud per class.
7. Manual Naive Bayes: class priors, per-word likelihoods with Laplace smoothing (`alpha=1.0`), log-probabilities to avoid underflow.
8. scikit-learn `MultinomialNB` on the identical matrices and `alpha`.
9. Compare predictions, then evaluate both with accuracy, precision/recall/F1 and a confusion matrix.

## Run it

```
pip install -r requirements.txt
jupyter notebook naive_bayes_text_classification.ipynb
```

## Files

- `naive_bayes_text_classification.ipynb` - preprocessing, the manual implementation, the scikit-learn comparison and the evaluation.
