# SMS Spam Classification using Markov Chains and Bayes' Theorem

A first-order Markov classifier estimates the probability of a message under separate spam and ham language models and compares their log-posterior scores.

## Run

Python 3.10+ is required; there are no external dependencies. Place the assignment's dataset `spam.csv` beside `main.py`. The required headers are `label,message`; the common `v1,v2` format is also accepted.

```bash
python main.py
python main.py --interactive
python main.py --message "Win a free prize"
python -m unittest -v
```

A small, manually created synthetic sample is included for a demonstration without the original dataset:

```bash
python main.py --data sample_spam.csv --interactive
```

Its accuracy is only a demonstration; it is not a performance measurement on the assignment's actual dataset.

## Algorithm

1. Clean and lowercase the message and split it into alphanumeric words.
2. Randomly split the labeled data by class, using approximately 80% for training and 20% for testing (rounded per class). The seed is fixed at 42.
3. Use training data only to construct class-specific word sets and counts; use their union plus UNK as the common probability space.
4. Estimate log prior log P(c) = log(N_c / N).
5. Estimate the initial state probability with additive smoothing:
   P(w | c) = (count_c(first=w) + epsilon) / (N_c + epsilon * V).
6. Estimate transition probabilities:
   P(v | w, c) = (count_c(w,v) + epsilon) / (outgoing_count_c(w) + epsilon * V).
7. For a message with tokens w1,...,wn, compute:
   score(c) = log P(c) + log P(w1 | c) + sum(log P(wi | w(i-1), c)).
8. Predict spam if its score is greater than the ham score; otherwise predict ham.
9. Evaluate accuracy and a confusion matrix on the held-out test split.

Here V is the shared training vocabulary size including UNK; epsilon defaults to 1. Smoothing gives unseen words and transitions nonzero probabilities. For individual predictions, the two log scores can be normalized with a stable softmax. Printed probabilities are model estimates, not necessarily calibrated probabilities.

## Files
- `main.py`: loading, splitting, training, classification and evaluation.
- `test_main.py`: probability normalization, predictions, split and CSV tests.
- `sample_spam.csv`: synthetic example for testing the program only.
- `requirements.txt`: Python standard library only.

The original spam.csv was not supplied with the assignment materials and is not bundled.
