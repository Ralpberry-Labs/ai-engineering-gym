## Why this matters

- **Logistic regression is a production workhorse**: fraud scoring, ad click prediction, spam filters, and the "linear probe" used to test what a frozen LLM embedding encodes.
- **The logit form of BCE is what frameworks ship.** PyTorch's `BCEWithLogitsLoss` exists because `BCELoss(sigmoid(z))` produces `inf` the moment a model gets confident and wrong. The same idea gives cross-entropy from log-softmax for LLMs.
- **Not penalising the bias** (and usually not norm or embedding parameters either) is standard practice. Weight decay in AdamW configs often excludes biases for the same reason.

## Going further

- The decision threshold is a product decision. Pick it on a validation set for the precision or recall you need (see the classification metrics and ROC exercises).
- Multiclass logistic regression is softmax regression: replace the sigmoid with softmax and BCE with cross-entropy. The gradient is still `p - y`, now with one-hot `y`.
- Probabilities from a model are not always calibrated. Platt scaling fits exactly this model on top of another model's scores.
