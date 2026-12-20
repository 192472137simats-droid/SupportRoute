# SupportRoute — Explainable Customer Support Ticket Triage

A small, reproducible NLP classification project that suggests a support queue for a customer message and flags uncertain predictions for human review. The model is trained in Python and runs entirely in the browser; no API key, backend, network request or real customer data is required.

**Interactive demo:** [GitHub Pages](https://192472137simats-droid.github.io/SupportRoute/) (deployment configured; if unavailable, download this repository and open `index.html` directly).

## Features

- Six queues: account access, billing, delivery, product inquiry, returns and technical issues.
- A Multinomial Naive Bayes classifier with Laplace smoothing.
- Confidence, vocabulary coverage and contributing words, plus a human-review threshold.
- Browser-only inference, sample tickets, and a downloadable JSON decision.
- Reproducible holdout evaluation, per-class scores and confusion matrix.

## Reproduce the experiment

Requires only Python 3.10+ for training. Node.js is optional for testing browser/Python numerical parity.

```bash
python train.py --check
node test_demo.js
```

Open the generated `index.html` in any modern browser, or run a local server:

```bash
python -m http.server 8000
```

Then visit http://localhost:8000. To classify a ticket from the command line:

```bash
python train.py --ticket "My account is locked after a password reset"
```

## Evaluation

The 240 manually authored, fictional tickets are deliberately balanced across six categories. **180 training examples** fit the vocabulary and word counts; **60 written holdout examples** (10 per class) are evaluated without training on them.

| Metric | Result |
|---|---:|
| Holdout accuracy | 83.3% (50/60) |
| Macro F1 | 0.832 |
| Majority-class baseline | 16.7% |
| Automatically suggested routes | 35/60 |
| Human-review flags | 25/60 |
| Accuracy among non-flagged holdout tickets | 100% (35/35) |

The review policy flags a ticket when the largest model probability is below 0.65, recognized-token coverage is below 0.35, or no recognized words exist. These thresholds were specified before evaluation; the small accepted subset is not evidence of production-grade reliability.

See [evaluation.json](evaluation.json) for per-class precision, recall, F1 and the full confusion matrix. The browser dashboard displays these same results.

## Architecture

```
Fictional labeled training messages
            |
       Tokenization + stopword removal
            |
  Multinomial Naive Bayes (Python)
            |
         Model counts + priors
            |
  Export into standalone index.html
            |
  JavaScript inference --> route / review + explanation
```

The model computes class log probabilities with add-one smoothing, then normalizes them using softmax. Unknown tokens do not contribute to the class score; vocabulary coverage detects some unfamiliar requests. Evidence tokens are ranked by positive log-likelihood difference between the predicted class and its runner-up.

## Repository layout

| File | Purpose |
|---|---|
| `train.py` | Hand-labeled training/holdout corpus, training, prediction, evaluation and smoke tests |
| `demo_template.html` | Responsive browser interface and inference logic |
| `index.html` | Generated, self-contained interactive demo |
| `evaluation.json` | Reproducible metrics and confusion matrix |
| `test_demo.js` | Python/JavaScript prediction parity across 64 messages |

## Limitations and next steps

- Synthetic, English-language tickets only; performance on real support queues is unknown.
- Small hand-written holdout, not a random sample of a real distribution. Confidence is not calibrated.
- Single-label prediction; multi-intent tickets, spelling mistakes, and out-of-domain text may need review.
- Next: evaluate on a properly licensed, de-identified real dataset, calibrate probabilities on a separate validation set, and compare with TF-IDF logistic regression.

This is an AI-assisted educational portfolio prototype, not an autonomous production support system.
