## Why this matters

- **Imbalanced problems are the norm**: fraud, abuse, safety classifiers, retrieval relevance. Precision and recall per class tell you what accuracy hides.
- **The trade-off is a product choice.** A content filter wants high recall (catch everything) while an auto-ban wants high precision (never punish the innocent).
- **Macro vs micro.** Macro averaging gives every class equal weight, so rare classes count. Micro averaging pools the counts, so it is dominated by the big classes (and for single-label multiclass equals accuracy).
- **LLM evals** reuse these exact formulas: tool-call accuracy, refusal precision and recall, extraction F1.

## Going further

- Weighted averaging weights each class by its support (number of true rows).
- F-beta ($F_\beta$) weights recall $\beta$ times as much as precision.
- Precision and recall depend on the threshold. The ROC/AUC exercise sweeps every threshold at once.
