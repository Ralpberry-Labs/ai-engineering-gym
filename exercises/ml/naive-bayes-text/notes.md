## Why this matters

- **A cheap, strong baseline.** Before you fine-tune or prompt an LLM to classify tickets, a naive Bayes model trained in milliseconds tells you how hard the task really is. Spam filtering ran on it for years.
- **Log space is mandatory.** A document with 10,000 words is a product of 10,000 probabilities, far below the smallest float. LLMs work the same way: sequence likelihoods are always sums of token log-probabilities.
- **Smoothing is a prior.** Laplace smoothing is a Dirichlet prior on word probabilities. Language models used the same idea (add-k, Kneser-Ney) before neural nets.

## Going further

- Use TF-IDF or log(1 + count) features; they often help even though they break the multinomial story.
- Complement naive Bayes estimates each class from all the *other* classes' documents and handles imbalanced data better.
- Naive Bayes scores are poorly calibrated (the independence assumption makes them overconfident). Calibrate them before using them as probabilities.
