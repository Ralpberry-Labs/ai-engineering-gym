# Multinomial naive Bayes for text

Naive Bayes is the classic text classifier: fast to train, hard to beat on small data, and still used for
spam, routing and language ID. Each document is a row of word counts (a "bag of words"). The model assumes
words are drawn independently given the class:

$$\log P(c \mid x) = \log P(c) + \sum_j x_j \log \theta_{cj} + \text{const}$$

where $\theta_{cj}$ is the probability of word $j$ in class $c$. With **Laplace smoothing** $\alpha$:

$$\theta_{cj} = \frac{N_{cj} + \alpha}{N_c + \alpha V}$$

$N_{cj}$ is how many times word $j$ appears in class-$c$ training documents, $N_c = \sum_j N_{cj}$, and
$V$ is the vocabulary size. Without smoothing, one unseen word gives probability 0 and wipes out the whole
document. Everything stays in **log space**: a product of thousands of small probabilities underflows to 0.

## Task

Write a class `MultinomialNB` in `solution.py`:

- `__init__(self, alpha=1.0)`.
- `fit(X, y)`: `X` is a count matrix `(n, V)` (non-negative ints), `y` is `(n,)` labels (ints or strings).
  Store `classes_` (sorted unique labels, shape `(C,)`), `class_log_prior_` (`log` of each class's
  fraction of documents, shape `(C,)`) and `feature_log_prob_` ($\log\theta$, shape `(C, V)`). Return `self`.
- `joint_log_likelihood(X)`: `(m, C)` array of $\log P(c) + \sum_j x_j \log\theta_{cj}$.
- `predict_log_proba(X)`: `(m, C)` log posteriors; each row's probabilities sum to 1. Normalize with
  log-sum-exp so it stays finite for very long documents.
- `predict(X)`: `(m,)` labels from `classes_`, the class with the highest joint log likelihood.

Do not modify the inputs.

## Example

```python
>>> X = np.array([[2, 1, 0], [0, 1, 3]])   # vocab: "free", "hi", "meeting"
>>> nb = MultinomialNB(alpha=1.0).fit(X, np.array(["spam", "ham"]))
>>> nb.classes_
array(['ham', 'spam'], dtype='<U4')
>>> np.exp(nb.feature_log_prob_)            # ham: (0+1, 1+1, 3+1) / (4+3)
array([[0.14285714, 0.28571429, 0.57142857],
       [0.5       , 0.33333333, 0.16666667]])
>>> nb.predict(np.array([[3, 0, 0], [0, 0, 1]]))
array(['spam', 'ham'], dtype='<U4')
```

## Constraints

- NumPy only. Vectorize: `joint_log_likelihood` is one matrix multiply.
- All outputs must be finite for any non-negative counts.
