## Why this matters

- **AUC is the default metric for scorers**: fraud and risk models, ad click prediction, retrieval relevance, reward models and LLM-as-judge agreement. It measures ranking quality without picking a threshold.
- **Ties are common in production.** Scores get quantised, rounded, bucketed, or come from a judge model that only outputs 1 to 5. A staircase implementation makes AUC depend on row order, so two runs on the same data report different numbers.
- The rank formula is the **Mann-Whitney U statistic**. It also shows AUC is the probability that a random positive outranks a random negative.

## Going further

- **Precision-recall curves and average precision** are better than ROC when positives are very rare, because FPR barely moves when negatives are plentiful.
- Confidence intervals for AUC: bootstrap the rows, or use DeLong's method.
- Pick an operating threshold from the ROC curve to meet a target FPR (for example, at most 1% false alarms).
