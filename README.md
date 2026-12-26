# Sentiment Analysis on Amazon Fine Food Reviews (LSTM)

A deep learning model that classifies Amazon food reviews as **positive** or **negative**, with a test set that shares no reviews with the training data.

## Results

Measured on 58,926 test reviews. Like the full dataset, 78% of them are positive.

| Metric | Model | Always answering "positive" |
|---|---|---|
| Accuracy | **87.9%** | 78.0% |
| Balanced accuracy | **86.4%** | 50.0% |
| Macro F1 | **0.837** | 0.438 |

| Class | Precision | Recall | F1 | Test reviews |
|---|---|---|---|---|
| Negative | 0.684 | 0.838 | 0.753 | 12,992 |
| Positive | 0.951 | 0.891 | 0.920 | 45,934 |

Balanced accuracy is the average of the recall on each class. It matters here because most reviews are positive, so a model can score 78% accuracy without learning anything.

The model finds 84% of the negative reviews. About a third of the reviews it marks as negative are really positive.

## Why the accuracy changed from 89.25%

An earlier version of this project reported 89.25% accuracy. That number was not valid, because the test data was not separate from the training data:

- Negative reviews were copied to balance the classes **before** the data was split, so copies of one review landed in both sets.
- The dataset itself also repeats many reviews, often because one review is posted on several versions of a product.

Together, **67% of the old test reviews were also in the training data**, and 95% of the negative ones. The current version fixes this:

1. Remove repeated reviews before the split. This leaves 392,836 unique reviews out of 568,454.
2. Check in code that no review is shared between the training, validation and test sets.
3. Balance the classes with class weights during training, so no review is copied.
4. Keep the real mix of positive and negative reviews in the validation and test sets.

The old test set was split 50/50 between the classes, so the fairest comparison with 89.25% is the new balanced accuracy of 86.4%. The training setup changed too (see below), so the gap does not come from the shared reviews alone.

## Data

[Amazon Fine Food Reviews](https://www.kaggle.com/datasets/snap/amazon-fine-food-reviews) from Kaggle: 568,454 reviews with a score from 1 to 5. Scores of 4 and 5 are labelled positive, and 1 to 3 negative.

| Set | Share | Reviews |
|---|---|---|
| Training | 70% | 274,985 |
| Validation | 15% | 58,925 |
| Test | 15% | 58,926 |

## How it works

1. **Clean the text:** lowercase it, and remove HTML tags, links, digits and punctuation.
2. **Remove repeated reviews:** two reviews count as the same if their first 200 words match, because that is all the model reads. Texts that appear with both labels are dropped.
3. **Split** into training, validation and test sets.
4. **Tokenize** with a 10,000-word vocabulary built from the training set only.
5. **Pad** short reviews at the start, so the LSTM finishes on the review and not on empty padding.
6. **Train** for up to 6 epochs, and keep the epoch with the lowest validation loss.

**Model:** Embedding (128) → SimpleRNN (64) → LSTM (64) → LSTM (32) → Dense (32) → Dense (16) → sigmoid output, with dropout between layers.

## Limitations

- Validation loss was still falling at the sixth and last epoch, so longer training may help.
- Near copies with small wording changes can remain. In a check on a similar split, about 0.7% of longer test reviews started with the same 15 words as a training review.
- Reviews with 3 stars count as negative, although many of them are mixed.
- There is no comparison yet with a simpler model, such as logistic regression on word counts, or with a transformer such as DistilBERT.

## How to run

```bash
pip install -r requirements.txt
```

Open `Sentiment_Analysis_LSTM.ipynb` and run the cells in order. The dataset downloads by itself through `kagglehub`. Training took about 80 minutes on a 4-core CPU.

## Tech stack

Python, TensorFlow, Keras, Pandas, NumPy, Scikit-learn, Matplotlib, Seaborn
