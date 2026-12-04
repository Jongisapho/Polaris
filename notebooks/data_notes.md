# Data Notes: TweetEval Sentiment

## Dataset
- Source: `cardiffnlp/tweet_eval`, config `sentiment` (Hugging Face)
- Labels: 0 = negative, 1 = neutral, 2 = positive
- Pre-defined splits, used as provided

| Split      | Rows   |
|------------|--------|
| Train      | 45,615 |
| Validation | 2,000  |
| Test       | 12,284 |

## Class distribution

| Split      | Negative | Neutral | Positive |
|------------|----------|---------|----------|
| Train      | 15.5%    | 45.3%   | 39.1%    |
| Validation | 15.6%    | 43.5%   | 40.9%    |
| Test       | 32.3%    | 48.3%   | 19.3%    |

**Observations**
- Train and validation have similar distributions; the test set does not. Negative roughly doubles and positive roughly halves.
- Validation scores therefore cannot reveal how well a model copes with this shift. Both validation and test results will be reported.
- Neutral is the largest class in every split. An always-neutral predictor scores 48.3% accuracy on test, but only about 0.22 macro-F1. Accuracy alone is misleading here, so macro-F1 and per-class F1 are the primary metrics.

## Text length (whitespace tokens, train)

| Median | 90th pct | 95th pct | 99th pct | Max |
|--------|----------|----------|----------|-----|
| 20     | 25       | 27       | 29       | 35  |

An earlier default of `max_len=40` would have padded every tweet unnecessarily, so `max_len` was set to 30.

## Vocabulary (lowercased whitespace tokens, train only)
- Distinct tokens: 91,632
- Tokens appearing once: about 61,300 (roughly 67% of the vocabulary), a very long noisy tail

| min_freq | Vocabulary size |
|----------|-----------------|
| 1        | 91,632          |
| 2        | 30,305          |
| 3        | 19,568          |
| 5        | 12,331          |

The trained vocabulary has 30,307 entries: the 30,305 words with `min_freq=2`, plus the `<pad>` and `<unk>` tokens.

Most frequent tokens are function words (`the`, `to`, `in`, `a`) and the `@user` placeholder.

## Tokenization observations
- Punctuation stays attached to words ("Hogwarts.", "Thursday,", "night!!!"), so variants of the same word get separate entries.
- Quote characters are attached to the first and last tokens of some tweets.
- Hashtags are mostly unique (e.g. `#HappyBirthdayRemusLupin`) and fall below `min_freq`, becoming `<unk>` even when they carry sentiment.
- `may` and `tomorrow` are unusually frequent (6,408 and 4,497 occurrences), which may point to time-bound or event-driven data collection. Not yet investigated.
- Neutral tweets are often factual reporting (sports lineups, news), unlike opinion-style positive/negative tweets.
- These issues affect the BiLSTM only. VADER works on raw text, including capitalization and punctuation, so it receives unmodified text.

## Decisions

| Decision      | Value                       | Evidence                                              |
|---------------|-----------------------------|-------------------------------------------------------|
| `max_len`     | 30                          | Covers over 99% of tweets (99th pct = 29)             |
| `min_freq`    | 2                           | About 30.3k words (30,307 with special tokens)        |
| Metrics       | Macro-F1 plus per-class F1  | Class imbalance and train/test shift                  |
| Class weights | Inverse frequency (baseline)| Negative is a minority in train (15.5%); unweighted run not yet compared |
| Baseline seed | 2026                        | See `checkpoints/baseline/config.json`                |

## Baseline run
- BiLSTM, embedding 100, hidden 128, no dropout, Adam (lr 1e-3), batch 64
- Early stopping on validation macro-F1 (patience 3); best epoch 5 of 8
- Best validation macro-F1: 0.6076 (reproduced exactly by the loaded checkpoint)
- Training loss kept falling while validation loss rose from epoch 3, so the model overfits early. Validation loss and macro-F1 pick different best epochs, so the BiLSTM's confidence values are likely overconfident.
- Test split not used yet.

## Open questions
- Does unweighted loss, dropout, a regex tokenizer or pretrained embeddings improve the BiLSTM? Not yet tested.
- How large is the validation-to-test drop for each model, and which classes drive it?

## Predictions made before running the test split
Estimated from the validation confusion matrices, assuming each model keeps the
same per-class error rates and only the class mix changes (test: 32.3% negative,
48.3% neutral, 19.3% positive):
- BiLSTM macro-F1 around 0.62, VADER around 0.55. The gap should survive the shift.
- BiLSTM negative precision rises from 0.42 to about 0.63.
- Positive precision falls for both models: BiLSTM about 0.50, VADER about 0.35.
- A result far from these means the test tweets differ in more than class mix.