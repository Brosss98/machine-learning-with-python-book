# %% [markdown]
# # Appendix C — Solutions to the Exercises
#
# This appendix collects the solutions of the exercises, chapter by chapter. It grows as the book grows: each new chapter adds its own section.
#
# **How to use it.** Try the exercise first, then read the hint in the chapter, and only then look here. For the manual exercises the solution is written out in full. For the computational exercises the solution is a complete, executable piece of code, followed by a short discussion of what the output shows; there are many correct ways to write such code, and yours may differ.
#
# **A note on the code.** Each solution lives in a function (`solution_1_6()`, and so on), so that the cells do not overwrite each other's variables. The function names match the exercise numbers.

# %%
import platform
from importlib.metadata import version

print("Python", platform.python_version())
for pkg in ["numpy", "scipy", "pandas", "matplotlib", "scikit-learn", "torch"]:
    print(f"{pkg:<14}{version(pkg)}")

# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

SEED = 42

# Same plotting style and color-blind-safe palette as in the chapters
BLUE, ORANGE, GREEN = "#0072B2", "#E69F00", "#009E73"
VERMILION, SKY, PURPLE = "#D55E00", "#56B4E9", "#CC79A7"
plt.rcParams.update({
    "figure.dpi": 110,
    "figure.figsize": (6.4, 4.0),
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "font.size": 11,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
})

# %% [markdown]
# ## C.1 Chapter 1
#
# ### Manual exercises
#
# **Solution 1.1 — Name the problem.**
#
# | Task | Paradigm | Type |
# |---|---|---|
# | (a) tomorrow's electricity consumption | supervised | regression (the target is a real number) |
# | (b) grouping customers without predefined groups | unsupervised | clustering (Chapter 12) |
# | (c) spam or not spam | supervised | classification (two classes) |
# | (d) learning a game by self-play, from wins and losses | reinforcement learning | the wins and losses are the reward signal (Chapter 22) |
# | (e) reducing 1000 measurements to 10 numbers | unsupervised | dimensionality reduction (Chapter 13) |
#
# **Solution 1.2 — Shapes.**
# (a) $\mathbf{X} \in \mathbb{R}^{200 \times 5}$ and $\mathbf{y} \in \mathbb{R}^{200}$.
# (b) The intercept column adds one column: $200 \times 6$.
# (c) $\mathbf{X}^\top\mathbf{X}$ is $d \times d$, that is $5 \times 5$ (and $6 \times 6$ for the design matrix with the intercept). Its size depends on the number of features, not on the number of samples.
# (d) Each entry of $\mathbf{X}\mathbf{w}$ is the dot product of a row of $\mathbf{X}$ with $\mathbf{w}$:
#
# $$
# \mathbf{X}\mathbf{w} = \begin{pmatrix} 1\cdot 1 + 2\cdot(-1) \\ 3\cdot 1 + 4\cdot(-1) \\ 5\cdot 1 + 6\cdot(-1) \end{pmatrix} = \begin{pmatrix} -1 \\ -1 \\ -1 \end{pmatrix}.
# $$
#
# The $i$-th entry is the prediction of the linear model $f(\mathbf{x}) = \mathbf{w}^\top\mathbf{x}$ for the $i$-th sample; here, the first feature minus the second.
#
# **Solution 1.3 — Least squares by hand.** The points are $(0,2)$, $(1,2)$, $(2,5)$.
#
# (a) $\mathbf{X} = \begin{pmatrix} 1 & 0 \\ 1 & 1 \\ 1 & 2 \end{pmatrix}$, $\mathbf{y} = \begin{pmatrix} 2 \\ 2 \\ 5 \end{pmatrix}$. Then $\mathbf{X}^\top\mathbf{X} = \begin{pmatrix} 3 & 3 \\ 3 & 5 \end{pmatrix}$ and $\mathbf{X}^\top\mathbf{y} = \begin{pmatrix} 9 \\ 12 \end{pmatrix}$. With $\det = 6$,
#
# $$
# \hat{\mathbf{w}} = \frac{1}{6}\begin{pmatrix} 5 & -3 \\ -3 & 3 \end{pmatrix}\begin{pmatrix} 9 \\ 12 \end{pmatrix}
# = \frac{1}{6}\begin{pmatrix} 9 \\ 9 \end{pmatrix} = \begin{pmatrix} 3/2 \\ 3/2 \end{pmatrix},
# $$
#
# so the line is $\hat{y} = \tfrac32 + \tfrac32 x$.
#
# (b) $\hat{\mathbf{y}} = (1.5,\ 3,\ 4.5)^\top$, hence $\mathbf{r} = \mathbf{y} - \hat{\mathbf{y}} = (0.5,\ -1,\ 0.5)^\top$. Then $\sum_i r_i = 0$ and $\mathbf{r}\cdot(0,1,2) = 0 - 1 + 1 = 0$: $\mathbf{X}^\top\mathbf{r} = \mathbf{0}$.
#
# (c) $\text{MSE} = \frac{0.25 + 1 + 0.25}{3} = 0.5$. The mean of $\mathbf{y}$ is $3$ and $\sum_i (y_i - \bar y)^2 = 1 + 1 + 4 = 6$, so $R^2 = 1 - \frac{1.5}{6} = 0.75$.
#
# **Solution 1.4 — Derive it yourself.**
# (a) $L(w) = \sum_i (y_i - w x_i)^2$, so $L'(w) = -2\sum_i x_i (y_i - w x_i)$. Setting $L'(w) = 0$ gives $\sum_i x_i y_i = w \sum_i x_i^2$, that is
#
# $$
# \hat{w} = \frac{\sum_i x_i y_i}{\sum_i x_i^2}.
# $$
#
# (b) With a single column $\mathbf{x} = (x_1, \dots, x_n)^\top$ as the data matrix, $\mathbf{X}^\top\mathbf{X} = \mathbf{x}^\top\mathbf{x} = \sum_i x_i^2$ (a $1\times 1$ matrix) and $\mathbf{X}^\top\mathbf{y} = \sum_i x_i y_i$, so $(\mathbf{X}^\top\mathbf{X})^{-1}\mathbf{X}^\top\mathbf{y}$ is the same ratio.
#
# (c) $L''(w) = 2\sum_i x_i^2$, which is strictly positive unless every $x_i$ is zero. Hence $L$ is strictly convex and $\hat{w}$ is its unique minimizer.
#
# **Solution 1.5 — Which loss, which constant?**
# (a) $f(c) = \sum_i (y_i - c)^2$ has $f'(c) = -2\sum_i (y_i - c)$, which vanishes at $c = \frac1n\sum_i y_i$; and $f'' = 2n > 0$. The minimizer is the mean.
#
# (b) Let $g(c) = \sum_i \lvert y_i - c\rvert$, with $n = 2m - 1$ and $m = (n+1)/2$. The function $g$ is piecewise linear. At a point $c$ that is not a data point, $g'(c) = \#\{y_i < c\} - \#\{y_i > c\}$ (each term with $y_i < c$ contributes $+1$, each term with $y_i > c$ contributes $-1$).
# - For $c$ between $y_{(m-1)}$ and $y_{(m)}$: $m - 1$ points lie below and $m$ above, so $g' = -1 < 0$.
# - For $c$ between $y_{(m)}$ and $y_{(m+1)}$: $m$ points lie below and $m - 1$ above, so $g' = +1 > 0$.
#
# More generally the slope is $2k - n$ when $k$ points lie below $c$, which is negative for $k < m$ and positive for $k \ge m$. So $g$ decreases up to $y_{(m)}$ and increases afterwards: the minimizer is $y_{(m)}$, the median.
#
# (c) Replace $y_n$ by $10^6$. The order of the points is unchanged (it was already the largest, and it only grows), so the **median is unchanged**. The **mean** instead moves by $(10^6 - y_n)/n$, which can be enormous: one outlier drags the optimal constant of the squared loss arbitrarily far. The squared loss is therefore sensitive to outliers (it squares large errors), while the absolute loss is robust. When the data may contain outliers, the choice of loss matters as much as the choice of model.

# %% [markdown]
# ### Python exercises
#
# **Solution 1.6 — Meet a new data set.**

# %%
def solution_1_6():
    from sklearn.datasets import load_wine

    wine = load_wine(as_frame=True)
    X, y = wine.data, wine.target
    print("shape of X:", X.shape)
    print("classes:", dict(zip(wine.target_names.tolist(), np.bincount(y).tolist())))
    print("first five features:", X.columns[:5].tolist())

    stats = X.describe().loc[["mean", "std"]].T
    print("\nmean and standard deviation of each feature:")
    print(stats.round(3).to_string())
    print("\nfeature with the largest standard deviation:", stats["std"].idxmax())

solution_1_6()

# %% [markdown]
# The Wine data set has 178 samples, 13 features, and 3 classes. The feature `proline` lives on a scale of hundreds (its mean is in the 700s and its standard deviation above 300), while most other features are of order 1 to 100 and some are below 1. In a distance-based method such as k-NN, `proline` would dominate the Euclidean distance and the other features would barely matter: **standardize the features** first (Section 1.8).
#
# **Solution 1.7 — A line on Iris.**

# %%
def solution_1_7():
    from sklearn.datasets import load_iris
    from sklearn.linear_model import LinearRegression

    iris = load_iris(as_frame=True)
    x = iris.data["petal length (cm)"].to_numpy()
    t = iris.data["petal width (cm)"].to_numpy()
    A = np.column_stack([np.ones_like(x), x])

    # (a) three ways to the same answer
    w_normal = np.linalg.solve(A.T @ A, A.T @ t)
    w_lstsq = np.linalg.lstsq(A, t, rcond=None)[0]
    lr = LinearRegression().fit(x.reshape(-1, 1), t)
    w_sk = np.array([lr.intercept_, lr.coef_[0]])
    print("normal equations:", w_normal.round(5))
    print("lstsq           :", w_lstsq.round(5))
    print("scikit-learn    :", w_sk.round(5))
    print("all agree:", np.allclose(w_normal, w_lstsq) and np.allclose(w_normal, w_sk))

    # (b) error, baseline, R^2
    t_hat = A @ w_normal
    mse = np.mean((t - t_hat) ** 2)
    mse_base = np.mean((t - t.mean()) ** 2)
    r2 = 1 - np.sum((t - t_hat) ** 2) / np.sum((t - t.mean()) ** 2)
    print(f"\nMSE = {mse:.4f} | baseline MSE = {mse_base:.4f} | R^2 = {r2:.4f}")

    # (c) plot
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    species = iris.target.to_numpy()
    for k, (name, color, marker) in enumerate(zip(iris.target_names, [BLUE, ORANGE, GREEN], ["o", "s", "^"])):
        ax.scatter(x[species == k], t[species == k], s=26, color=color, marker=marker,
                   edgecolor="white", linewidth=0.4, label=name)
    xs = np.linspace(x.min(), x.max(), 100)
    ax.plot(xs, w_normal[0] + w_normal[1] * xs, color="black", linewidth=2, label="least-squares line")
    ax.set_xlabel("petal length (cm)")
    ax.set_ylabel("petal width (cm)")
    ax.set_title("Iris: petal width as a linear function of petal length")
    ax.legend(fontsize=9)
    fig.tight_layout()
    plt.show()

solution_1_7()

# %% [markdown]
# The three methods agree to numerical precision. The line explains more than 90% of the variance of the petal width (compare the MSE with the baseline MSE, and read the $R^2$): on this data set the two petal measurements are strongly linearly related. Note that the cloud is not homogeneous across species, and the line is a compromise between the three groups.
#
# **Solution 1.8 — Does scaling matter?**

# %%
def solution_1_8():
    from sklearn.datasets import load_breast_cancer
    from sklearn.model_selection import train_test_split
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    X, y = load_breast_cancer(return_X_y=True, as_frame=True)
    ks = np.arange(1, 16)

    def test_accuracies(seed):
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, stratify=y, random_state=seed)
        raw = [KNeighborsClassifier(k).fit(X_tr, y_tr).score(X_te, y_te) for k in ks]
        scaled = [make_pipeline(StandardScaler(), KNeighborsClassifier(k)).fit(X_tr, y_tr).score(X_te, y_te)
                  for k in ks]
        return raw, scaled

    # the split of Section 1.8 (random_state = SEED)
    raw_1, scaled_1 = test_accuracies(SEED)
    # ten different splits
    seeds = range(10)
    all_raw, all_scaled = map(np.array, zip(*(test_accuracies(s) for s in seeds)))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    axes[0].plot(ks, raw_1, "o--", color=VERMILION, label="raw features")
    axes[0].plot(ks, scaled_1, "s-", color=BLUE, label="standardized")
    axes[0].set_title(f"One split (random_state={SEED})")
    axes[1].plot(ks, all_raw.mean(axis=0), "o--", color=VERMILION, label="raw features")
    axes[1].plot(ks, all_scaled.mean(axis=0), "s-", color=BLUE, label="standardized")
    axes[1].fill_between(ks, all_scaled.mean(0) - all_scaled.std(0), all_scaled.mean(0) + all_scaled.std(0),
                         color=BLUE, alpha=0.15)
    axes[1].fill_between(ks, all_raw.mean(0) - all_raw.std(0), all_raw.mean(0) + all_raw.std(0),
                         color=VERMILION, alpha=0.15)
    axes[1].set_title("Mean over 10 splits (band: ± 1 std across splits)")
    for ax in axes:
        ax.set_xlabel("number of neighbors k")
        ax.legend()
    axes[0].set_ylabel("test accuracy")
    fig.tight_layout()
    plt.show()

    diff = all_scaled - all_raw                      # shape (10 splits, 15 values of k)
    print(f"mean accuracy gain from scaling: {diff.mean():.3f}")
    print(f"fraction of (split, k) pairs where scaling is at least as good: {(diff >= 0).mean():.3f}")
    print(f"fraction where scaling is strictly better: {(diff > 0).mean():.3f}")

solution_1_8()

# %% [markdown]
# The conclusion is stable. Averaged over the ten splits, standardized features give a higher test accuracy for essentially every $k$ (the gain is about three percentage points in our run), and the printed fractions show that scaling was never worse and almost always strictly better across all the (split, $k$) pairs. A single split would have been enough to see the effect here, but *only* repeating the experiment lets us say that the conclusion does not depend on the lucky choice of one split. This habit, repeating the evaluation on several splits, is formalized as cross-validation in Chapter 5.
#
# **Solution 1.9 — Your own overfitting experiment.**

# %%
def solution_1_9():
    from numpy.polynomial import polynomial as P
    from sklearn.datasets import load_diabetes
    from sklearn.model_selection import train_test_split

    d = load_diabetes(as_frame=True, scaled=False)
    target = d.target.to_numpy()
    MAX_DEG, N_SPLITS = 8, 100

    def median_test_errors(z, n_train):
        errs = np.zeros((N_SPLITS, MAX_DEG + 1))
        for s in range(N_SPLITS):
            z_tr, z_te, y_tr, y_te = train_test_split(z, target, train_size=n_train, random_state=s)
            for degree in range(MAX_DEG + 1):
                coef = P.polyfit(z_tr, y_tr, degree)
                errs[s, degree] = np.mean((y_te - P.polyval(z_te, coef)) ** 2)
        return np.median(errs, axis=0)

    rows = []
    for feature in ["bp", "s5"]:
        f = d.data[feature].to_numpy()
        z = (f - f.mean()) / f.std()
        for n_train in [30, 100, 300]:
            med = median_test_errors(z, n_train)
            rows.append({"feature": feature, "training size": n_train,
                         "best degree": int(med.argmin()),
                         "test MSE at best degree": round(float(med.min()), 0),
                         "test MSE at degree 1 (a line)": round(float(med[1]), 0),
                         "test MSE at degree 0 (baseline)": round(float(med[0]), 0)})
    print(pd.DataFrame(rows).to_string(index=False))

solution_1_9()

# %% [markdown]
# In the table, the **best degree does not decrease as the training set grows**, and it tends to increase: with 30 patients a straight line is the best choice for both features, while with 300 patients a slightly more flexible curve is preferred. The reason is that the variance of a flexible model comes from having too few samples to pin down its many coefficients; as $n$ grows this variance shrinks, and the best compromise moves towards more flexibility. Note also that the gain of the best degree over a straight line is small (a few percent at most, and nil for `bp` with 100 or fewer patients): the relationship between a single feature and the target is weak and almost linear, so there is little to gain from flexibility, and the errors for neighboring degrees are close. Every model, however, is clearly better than the baseline (degree 0). The idea that **the right complexity depends on the amount of data** returns in Chapters 3 and 4.
#
# **Solution 1.10 — When $\mathbf{X}^\top\mathbf{X}$ is singular.**

# %%
def solution_1_10():
    from sklearn.datasets import load_diabetes

    d = load_diabetes(as_frame=True, scaled=False)
    bmi, target = d.data["bmi"].to_numpy(), d.target.to_numpy()
    A1 = np.column_stack([np.ones_like(bmi), bmi])            # intercept + bmi
    A2 = np.column_stack([np.ones_like(bmi), bmi, bmi])       # intercept + bmi + a duplicate of bmi

    # (a) rank and conditioning
    print("rank of A1:", np.linalg.matrix_rank(A1), "| rank of A2:", np.linalg.matrix_rank(A2),
          "(A2 has 3 columns but only 2 independent ones)")
    print(f"condition number of A1^T A1: {np.linalg.cond(A1.T @ A1):.3g}")
    print(f"condition number of A2^T A2: {np.linalg.cond(A2.T @ A2):.3g}")

    # (b) the normal equations
    try:
        w_solve = np.linalg.solve(A2.T @ A2, A2.T @ target)
        print("np.linalg.solve returned (numerically meaningless):", w_solve)
    except np.linalg.LinAlgError as err:
        print("np.linalg.solve raised LinAlgError:", err)

    # (c) lstsq
    w2 = np.linalg.lstsq(A2, target, rcond=None)[0]
    w1 = np.linalg.lstsq(A1, target, rcond=None)[0]
    print("\nlstsq on A2:", w2.round(4), "| norm:", round(float(np.linalg.norm(w2)), 4))
    print("lstsq on A1:", w1.round(4))
    print("same predictions with and without the duplicate column:", np.allclose(A2 @ w2, A1 @ w1))

    # (d) other solutions with the same predictions
    candidates = {"(w1, 0)": np.array([w1[0], w1[1], 0.0]),
                  "(w1/2, w1/2)  [what lstsq picks]": np.array([w1[0], w1[1] / 2, w1[1] / 2]),
                  "(3 w1/4, w1/4)": np.array([w1[0], 0.75 * w1[1], 0.25 * w1[1]])}
    print("\nweights giving exactly the same predictions, and their norms:")
    for name, w in candidates.items():
        print(f"  {name:<36} predictions equal: {np.allclose(A2 @ w, A1 @ w1)} | norm = {np.linalg.norm(w):.4f}")

solution_1_10()

# %% [markdown]
# (a) The matrix $\mathbf{A}_2$ has three columns but rank 2, because the third column equals the second. Consequently $\mathbf{A}_2^\top\mathbf{A}_2$ is singular, and its condition number is astronomically large (of the order of the inverse of machine precision, or beyond), while that of $\mathbf{A}_1^\top\mathbf{A}_1$ is moderate.
#
# (b) The normal equations no longer have a unique solution. Depending on rounding errors, `np.linalg.solve` either raises a `LinAlgError` ("Singular matrix") or returns meaningless numbers; you must not rely on either behavior.
#
# (c) `np.linalg.lstsq` works through the SVD and returns the solution of **minimum norm** among all least-squares solutions: it splits the coefficient of `bmi` equally between the two identical columns. The predictions are exactly those of the model that uses `bmi` once.
#
# (d) In terms of the column space: adding a column that is already a linear combination of the others does not enlarge the column space, so the projection $\hat{\mathbf{y}}$ is the same. What changes is the *parametrization*: infinitely many weight vectors $(w_0, a, b)$ with $a + b = w_1$ produce the same $\hat{\mathbf{y}}$, and the normal equations are underdetermined. Ranking them by their norm, as `lstsq` does, picks one; **regularization** (Chapter 6) will do something similar in a principled way and will also make the problem well-conditioned.

# %% [markdown]
# ## C.2 Chapter 2
#
# ### Manual exercises
#
# **Solution 2.1 — Shapes and broadcasting.**
#
# (a)
#
# | Expression | Shapes | Result |
# |---|---|---|
# | `A + v` | $(5,3) + (3,)$ | valid, shape $(5,3)$: `v` is added to every row |
# | `A + c` | $(5,3) + (5,1)$ | valid, shape $(5,3)$: `c` is added to every column |
# | `v + c` | $(3,) + (5,1)$ | valid, shape $(5,3)$: a table of all sums $v_j + c_i$ |
# | `A @ v` | $(5,3)\,@\,(3,)$ | valid, shape $(5,)$ |
# | `A @ c` | $(5,3)\,@\,(5,1)$ | **error**: the inner dimensions are 3 and 5 |
# | `c @ r` | $(5,1)\,@\,(1,3)$ | valid, shape $(5,3)$: the outer product |
# | `r @ A` | $(1,3)\,@\,(5,3)$ | **error**: the inner dimensions are 3 and 5 |
#
# (b) `np.mean((y - X @ w) ** 2)`. The shapes are: `X @ w` is $(n, d)\,@\,(d,) \to (n,)$; `y - X @ w` is $(n,)$; the square is $(n,)$; and the mean is a scalar, shape $()$.
#
# (c) `y - y_hat` has shape $(n, n)$: the vector `y` is treated as a row $(1, n)$ and `y_hat` as a column, so the entry $(i, j)$ is $y_j - \hat y_i$. The mean of the squares is the average of $(y_j - \hat y_i)^2$ over **all pairs**. Expanding the square and averaging over $i$ and $j$ gives
# $$
# \frac{1}{n^2}\sum_{i,j}(y_j - \hat y_i)^2 = \overline{y^2} - 2\,\bar y\,\bar{\hat y} + \overline{\hat y^2} = \operatorname{Var}(y) + \operatorname{Var}(\hat y) + (\bar y - \bar{\hat y})^2,
# $$
# with the variances computed with the divisor $n$. It measures how different the *distributions* of the targets and of the predictions are, not how good each individual prediction is. On the data of the Pitfall, $\bar y = 2.5$, $\bar{\hat y} = 2.75$, $\operatorname{Var}(y) = 1.25$ and $\operatorname{Var}(\hat y) = 1.1875$, so the result is $1.25 + 1.1875 + 0.0625 = 2.5$, which is the "wrong MSE" printed in Section 2.3.6, while the correct MSE is 0.25.
#
# **Solution 2.2 — Counting heads.**
#
# (a) $\mathbb{P}(X = k) = \binom{3}{k}/8$, that is $\tfrac18, \tfrac38, \tfrac38, \tfrac18$ for $k = 0, 1, 2, 3$.
#
# (b) $\mathbb{E}[X] = 0\cdot\tfrac18 + 1\cdot\tfrac38 + 2\cdot\tfrac38 + 3\cdot\tfrac18 = \tfrac{12}{8} = 1.5 = np$. Moreover $\mathbb{E}[X^2] = 0 + \tfrac38 + \tfrac{12}{8} + \tfrac98 = 3$, so $\operatorname{Var}(X) = 3 - 1.5^2 = 0.75 = np(1-p) = 3 \cdot \tfrac14$.
#
# (c) $\mathbb{E}[Z] = 2 \cdot 1.5 - 3 = 0$ and $\operatorname{Var}(Z) = 2^2 \cdot 0.75 = 3$. Since $3 - X$ is the number of tails, $Z = X - (3 - X)$ is **heads minus tails**: the position, after three steps, of a walker that moves $\pm 1$ with equal probability. It is symmetric around 0.
#
# **Solution 2.3 — A spam filter by Bayes.**
#
# (a) With $S$ = spam, $\mathbb{P}(S) = 0.4$, $\mathbb{P}(\text{free}\mid S) = 0.6$, $\mathbb{P}(\text{free}\mid \bar S) = 0.05$:
# $$
# \mathbb{P}(S \mid \text{free}) = \frac{0.6 \cdot 0.4}{0.6 \cdot 0.4 + 0.05 \cdot 0.6} = \frac{0.24}{0.27} = \frac{8}{9} \approx 0.889.
# $$
#
# (b) Assuming that the two words are independent *within each class*,
# $$
# \mathbb{P}(S \mid \text{free}, \text{winner}) = \frac{0.4 \cdot 0.6 \cdot 0.3}{0.4 \cdot 0.6 \cdot 0.3 + 0.6 \cdot 0.05 \cdot 0.02} = \frac{0.072}{0.0726} \approx 0.992.
# $$
#
# (c) The assumption is **conditional independence given the class**: $\mathbb{P}(\text{free}, \text{winner}\mid S) = \mathbb{P}(\text{free}\mid S)\,\mathbb{P}(\text{winner}\mid S)$, and the same for ham. If the words are correlated inside a class (and in spam they probably are), the second word carries less new information than the product suggests, so the evidence is counted twice and the posterior tends to be *overconfident*. This is the "naive" assumption of the naive Bayes classifier: it is often wrong, yet the resulting classifier can still work well, because only the ranking of the classes matters.
#
# **Solution 2.4 — Maximum likelihood for the exponential distribution.**
#
# (a) $\ell(\lambda) = \sum_{i=1}^n \log(\lambda e^{-\lambda x_i}) = n\log\lambda - \lambda\sum_i x_i$. Then $\ell'(\lambda) = n/\lambda - \sum_i x_i = 0$ gives
# $$
# \hat\lambda = \frac{n}{\sum_i x_i} = \frac{1}{\bar x}.
# $$
#
# (b) $\ell''(\lambda) = -n/\lambda^2 < 0$ for every $\lambda > 0$: the log-likelihood is concave, so $\hat\lambda$ is the maximum.
#
# (c) $\sum_i x_i = 5$ and $n = 4$, so $\bar x = 1.25$ and $\hat\lambda = 0.8$. The mean of the fitted distribution is $1/\hat\lambda = 1.25$, which is exactly the sample mean: for the exponential family, maximum likelihood matches the model's mean with the data's mean.
#
# **Solution 2.5 — Covariance matrices and whitening.**
#
# (a) $\det(\boldsymbol\Sigma - \lambda\mathbf{I}) = (5 - \lambda)(2 - \lambda) - 4 = \lambda^2 - 7\lambda + 6 = (\lambda - 6)(\lambda - 1)$, so $\lambda_1 = 6$ and $\lambda_2 = 1$. For $\lambda_1 = 6$: $(5 - 6)v_1 + 2v_2 = 0$, so $v_2 = v_1/2$ and $\mathbf{q}_1 = \tfrac{1}{\sqrt5}(2, 1)^\top$. For $\lambda_2 = 1$: $4v_1 + 2v_2 = 0$, so $\mathbf{q}_2 = \tfrac{1}{\sqrt5}(1, -2)^\top$ (eigenvectors are defined up to a sign). The variance of $\mathbf{x}$ is 6 along $\mathbf{q}_1$ (standard deviation $\sqrt6 \approx 2.45$) and 1 along $\mathbf{q}_2$.
#
# (b) Using $\mathbb{E}[\mathbf{x}] = \mathbf{0}$ and the linearity of expectation, $\operatorname{Cov}(\mathbf{A}\mathbf{x}) = \mathbb{E}[\mathbf{A}\mathbf{x}\mathbf{x}^\top\mathbf{A}^\top] = \mathbf{A}\,\mathbb{E}[\mathbf{x}\mathbf{x}^\top]\,\mathbf{A}^\top = \mathbf{A}\boldsymbol\Sigma\mathbf{A}^\top$. (With a nonzero mean, apply the same steps to $\mathbf{x} - \boldsymbol\mu$.) For a vector $\mathbf{v}$, take $\mathbf{A} = \mathbf{v}^\top$: $\mathbf{v}^\top\boldsymbol\Sigma\mathbf{v} = \operatorname{Var}(\mathbf{v}^\top\mathbf{x}) \ge 0$, because a variance is an expectation of a square. Hence $\boldsymbol\Sigma$ is positive semidefinite.
#
# (c) With $\mathbf{Q} = (\mathbf{q}_1\ \mathbf{q}_2)$ and $\boldsymbol\Lambda = \operatorname{diag}(6, 1)$, let $\mathbf{A} = \boldsymbol\Lambda^{-1/2}\mathbf{Q}^\top$. By (b),
# $$
# \mathbf{A}\boldsymbol\Sigma\mathbf{A}^\top = \boldsymbol\Lambda^{-1/2}\mathbf{Q}^\top(\mathbf{Q}\boldsymbol\Lambda\mathbf{Q}^\top)\mathbf{Q}\boldsymbol\Lambda^{-1/2} = \boldsymbol\Lambda^{-1/2}\boldsymbol\Lambda\boldsymbol\Lambda^{-1/2} = \mathbf{I}.
# $$
# Explicitly, $\mathbf{A} = \begin{pmatrix} 2/\sqrt{30} & 1/\sqrt{30} \\ 1/\sqrt5 & -2/\sqrt5 \end{pmatrix} \approx \begin{pmatrix} 0.365 & 0.183 \\ 0.447 & -0.894 \end{pmatrix}$. The transformation rotates the axes onto the eigenvectors and divides each coordinate by its standard deviation: the elliptical cloud becomes a round one.
#
# (d) Let $\mathbf{z} = \mathbf{A}\mathbf{x}$; then $\mathbf{z} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ and $\mathbf{x}^\top\boldsymbol\Sigma^{-1}\mathbf{x} = \mathbf{z}^\top\mathbf{z}$ (the squared Mahalanobis distance is the ordinary squared distance after whitening). For two standard Gaussian coordinates, $\mathbb{P}(\mathbf{z}^\top\mathbf{z} \le c^2) = 1 - e^{-c^2/2}$, so with $c^2 = 4$ the probability is $1 - e^{-2} \approx 0.865$.
#
# The cell below checks (a), (c) and (d) numerically.

# %%
Sigma = np.array([[5.0, 2.0], [2.0, 2.0]])
lam, Q = np.linalg.eigh(Sigma)                     # eigenvalues in increasing order
lam, Q = lam[::-1], Q[:, ::-1]                     # decreasing order, as in the solution above
Q = Q * np.sign(Q[0, :])                           # sign convention: first component positive
print("eigenvalues:", lam, "| eigenvectors (columns):\n", Q.round(4))

A_white = np.diag(lam ** -0.5) @ Q.T
print("\nwhitening matrix A:\n", A_white.round(4))
print("A Sigma A^T = I:", np.allclose(A_white @ Sigma @ A_white.T, np.eye(2)))

x = np.random.default_rng(SEED).multivariate_normal([0, 0], Sigma, size=200_000)
d2 = np.einsum("ij,jk,ik->i", x, np.linalg.inv(Sigma), x)
print(f"\nfraction with x^T Sigma^-1 x <= 4: {(d2 <= 4).mean():.4f}   theory 1 - exp(-2) = {1 - np.exp(-2):.4f}")
print("covariance of the whitened sample:\n", np.cov(x @ A_white.T, rowvar=False).round(3))

# %% [markdown]
# ### Python exercises

# %%
def solution_2_6():
    from sklearn.datasets import load_iris

    iris = load_iris(as_frame=True)
    frame, labels = iris.data, iris.target
    X, y = frame.to_numpy(), labels.to_numpy()

    # (a) class means: Boolean masks and a loop, then pandas
    means_mask = np.array([X[y == k].mean(axis=0) for k in range(3)])
    means_pandas = frame.groupby(labels).mean().to_numpy()
    print(pd.DataFrame(means_mask, index=iris.target_names, columns=frame.columns).round(3).to_string())
    print("agrees with pandas groupby:", np.allclose(means_mask, means_pandas))

    # (b) standardization with broadcasting
    Z = (X - X.mean(axis=0)) / X.std(axis=0)          # (150, 4) - (4,), then / (4,)
    print("\ncolumn means:", Z.mean(axis=0).round(10), "| column stds:", Z.std(axis=0).round(10))

    # (c) covariance of the standardized data = correlation matrix of the raw data
    cov_Z = np.cov(Z, rowvar=False, ddof=0)
    corr_X = np.corrcoef(X, rowvar=False)
    print("cov(standardized) equals corr(raw):", np.allclose(cov_Z, corr_X))
    print(pd.DataFrame(corr_X, index=frame.columns, columns=frame.columns).round(2).to_string())

solution_2_6()

# %% [markdown]
# (a) The loop over the species with a Boolean mask gives the same table as `groupby`. (b) Subtracting the vector of means and dividing by the vector of standard deviations broadcasts over the 150 rows; the standardized columns have mean 0 (up to rounding) and standard deviation 1 (`np.std` divides by $n$, the convention of `StandardScaler`). (c) The covariance of two standardized variables is $\operatorname{Cov}(x_i, x_j)/(\sigma_i\sigma_j)$, which is by definition their correlation $\rho_{ij}$: standardizing turns the covariance matrix into the correlation matrix. (Both must use the same divisor, which is why we pass `ddof=0`; with `ddof=1` the covariance matrix would be larger by the factor $n/(n-1)$.) The strong positive correlation between petal length and petal width, about 0.96, and the negative correlation between sepal width and the petal measurements are visible in the table.

# %%
def solution_2_7():
    from sklearn.datasets import load_wine
    from sklearn.model_selection import train_test_split
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.preprocessing import StandardScaler

    def knn_predict(X_train, y_train, X_test, k=5):
        # squared distances between all test and training points, shape (n_test, n_train)
        sq_train, sq_test = (X_train ** 2).sum(axis=1), (X_test ** 2).sum(axis=1)
        D2 = sq_test[:, None] + sq_train[None, :] - 2 * X_test @ X_train.T
        nearest = np.argpartition(D2, k - 1, axis=1)[:, :k]          # indices of the k smallest distances in each row
        votes = y_train[nearest]                                      # labels of the neighbors, shape (n_test, k)
        return np.array([np.bincount(row).argmax() for row in votes])  # majority vote (ties go to the smallest label)

    X, y = load_wine(return_X_y=True)
    agreement, acc_mine, acc_sklearn = [], [], []
    for seed in range(30):
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, stratify=y, random_state=seed)
        scaler = StandardScaler().fit(X_tr)
        Z_tr, Z_te = scaler.transform(X_tr), scaler.transform(X_te)
        mine = knn_predict(Z_tr, y_tr, Z_te, k=5)
        reference = KNeighborsClassifier(n_neighbors=5).fit(Z_tr, y_tr).predict(Z_te)
        agreement.append((mine == reference).mean())
        acc_mine.append((mine == y_te).mean())
        acc_sklearn.append((reference == y_te).mean())

    print(f"agreement with scikit-learn over 30 splits: mean {np.mean(agreement):.4f}, minimum {np.min(agreement):.4f}")
    print(f"mean test accuracy: ours {np.mean(acc_mine):.3f} | scikit-learn {np.mean(acc_sklearn):.3f}")

solution_2_7()

# %% [markdown]
# The two classifiers make the same predictions on every test point of every split. The only loop is the one that counts the votes of each test point; the expensive part, the distances between all pairs, is a single matrix product (the Gram identity of Worked example 2.1). The accuracy of about 0.96 is the same as in Section 2.7.1, as it should be. With ties between distances or between votes the two implementations could in principle differ, but with continuous features they are rare.

# %%
def solution_2_8():
    import matplotlib.pyplot as plt
    from sklearn.datasets import load_breast_cancer

    bc = load_breast_cancer(as_frame=True)
    df = bc.frame
    X, t = df.drop(columns="target"), df["target"]

    # (a) classes
    print("target names (index = code):", dict(enumerate(bc.target_names.tolist())))
    print("samples per class:", t.value_counts().sort_index().to_dict())

    # (b) standardized difference between the class means (pooled standard deviation)
    n0, n1 = (t == 0).sum(), (t == 1).sum()
    m0, m1 = X[t == 0].mean(), X[t == 1].mean()
    pooled = np.sqrt(((n0 - 1) * X[t == 0].var() + (n1 - 1) * X[t == 1].var()) / (n0 + n1 - 2))
    d = ((m0 - m1).abs() / pooled).sort_values(ascending=False)
    print("\nfive best separating features:")
    print(d.head(5).round(2).to_string())
    print("\nthree worst:")
    print(d.tail(3).round(2).to_string())

    # (c) scatter plot of the two best features
    f1, f2 = d.index[:2]
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    for code, color, marker in [(0, VERMILION, "o"), (1, BLUE, "s")]:
        sel = t == code
        ax.scatter(X.loc[sel, f1], X.loc[sel, f2], s=18, color=color, marker=marker, alpha=0.7, label=bc.target_names[code])
    ax.set(xlabel=f1, ylabel=f2, title="The two best separating features")
    ax.legend(frameon=False)
    fig.tight_layout()
    plt.show()

    # (d) redundancy between two features
    print(f"\ncorrelation of 'mean radius' and 'mean perimeter': {df['mean radius'].corr(df['mean perimeter']):.4f}")

solution_2_8()

# %% [markdown]
# (a) The data set has 212 malignant tumors (code 0) and 357 benign ones (code 1). (b) The features describing the "worst" (largest) values of the concave points, the perimeter, and the radius, together with the mean concave points, separate the classes best: the class means differ by 2.5 to 2.7 pooled standard deviations, and the mean perimeter is fifth with 2.3. The worst features, the symmetry error, the texture error, and the mean fractal dimension, have a difference of at most 0.03 pooled standard deviations: the two classes look the same in these variables, taken one at a time. (c) In the scatter plot the two classes form two clouds with only a small overlap. (d) The correlation between `mean radius` and `mean perimeter` is 0.998: the perimeter of a nearly round tumor is just $2\pi$ times its radius, so the two columns carry the same information. A linear model with both features has almost linearly dependent columns (Exercise 1.10): the weights become unstable and hard to interpret, which is one of the reasons for the regularization of Chapter 6 and the feature selection of Chapter 10.

# %%
def solution_2_9():
    import matplotlib.pyplot as plt
    from scipy import stats

    rng = np.random.default_rng(SEED)
    reps, ns = 200_000, [1, 2, 3, 5, 10]
    uniform = rng.random((reps, max(ns)))                 # mean 1/2, standard deviation sqrt(1/12)
    exponential = rng.exponential(1.0, size=(reps, max(ns)))   # mean 1, standard deviation 1

    def ks_distance(samples, mu, sigma, n):
        z = (samples[:, :n].mean(axis=1) - mu) * np.sqrt(n) / sigma
        return stats.kstest(z, "norm").statistic

    ks_uniform = np.array([ks_distance(uniform, 0.5, np.sqrt(1 / 12), n) for n in ns])
    ks_expon = np.array([ks_distance(exponential, 1.0, 1.0, n) for n in ns])

    print(f"{'n':>3} {'uniform':>9} {'exponential':>12}")
    for n, a, b in zip(ns, ks_uniform, ks_expon):
        print(f"{n:>3} {a:>9.4f} {b:>12.4f}")
    slope_u = np.polyfit(np.log(ns), np.log(ks_uniform), 1)[0]
    slope_e = np.polyfit(np.log(ns), np.log(ks_expon), 1)[0]
    print(f"\nslope of log(KS) against log(n): uniform {slope_u:.2f}, exponential {slope_e:.2f}")

    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.loglog(ns, ks_uniform, "s-", color=BLUE, label="uniform (skewness 0)")
    ax.loglog(ns, ks_expon, "o--", color=ORANGE, label="exponential (skewness 2)")
    grid = np.array(ns, dtype=float)
    ax.loglog(grid, 0.16 / np.sqrt(grid), ":", color="gray", label=r"$\propto 1/\sqrt{n}$")
    ax.loglog(grid, 0.06 / grid, "-.", color="gray", label=r"$\propto 1/n$")
    ax.set(xlabel="n", ylabel="Kolmogorov-Smirnov distance to N(0, 1)", title="How fast is the central limit theorem?")
    ax.legend(frameon=False)
    fig.tight_layout()
    plt.show()

solution_2_9()

# %% [markdown]
# The distance to the Gaussian shrinks for both distributions, but at different speeds: the slope on the log-log plot is about $-0.54$ for the exponential distribution (close to the $-1/2$ of an error proportional to $1/\sqrt{n}$) and about $-1.2$ for the uniform one, whose error shrinks like $1/n$ (the fitted slopes are estimates, and for the uniform at $n = 10$ the distance, about 0.003, is already close to the noise level of the experiment, of the order of $1/\sqrt{200{,}000}$). The explanation is the **skewness**. The leading error term in the central limit theorem is proportional to the skewness of the original distribution divided by $\sqrt{n}$. The exponential distribution is strongly skewed (skewness 2), so this term is present; the uniform distribution is symmetric (skewness 0), the term vanishes, and the next one, of order $1/n$, dominates. In practice: for symmetric, light-tailed data the Gaussian approximation of an average is excellent already with a handful of samples; for skewed or heavy-tailed data it needs many more.

# %%
def solution_2_10():
    from sklearn.datasets import load_wine
    from sklearn.feature_selection import SelectKBest, f_classif
    from sklearn.model_selection import train_test_split
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler

    X, y = load_wine(return_X_y=True)
    seeds = range(30)

    # (a) scalers and k
    def mean_accuracy(make_model, k):
        scores = []
        for seed in seeds:
            X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, stratify=y, random_state=seed)
            scores.append(make_model(k).fit(X_tr, y_tr).score(X_te, y_te))
        return np.mean(scores)

    makers = {
        "no scaling":      lambda k: KNeighborsClassifier(n_neighbors=k),
        "standardization": lambda k: make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=k)),
        "min-max":         lambda k: make_pipeline(MinMaxScaler(), KNeighborsClassifier(n_neighbors=k)),
        "robust":          lambda k: make_pipeline(RobustScaler(), KNeighborsClassifier(n_neighbors=k)),
    }
    table = pd.DataFrame({name: {f"k = {k}": mean_accuracy(maker, k) for k in (1, 5, 15)} for name, maker in makers.items()})
    print("(a) mean test accuracy over 30 splits:")
    print(table.round(3).to_string())

    # (b) leakage through the scaler
    print("\n(b) scaling the whole data set before splitting (leak) against the pipeline:")
    X_scaled_all = StandardScaler().fit_transform(X)                  # the mistake: statistics of the test samples are used
    for k in (1, 5, 15):
        diffs, leak_scores, ok_scores = [], [], []
        for seed in seeds:
            X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, stratify=y, random_state=seed)
            Z_tr, Z_te, _, _ = train_test_split(X_scaled_all, y, test_size=0.3, stratify=y, random_state=seed)
            leak = KNeighborsClassifier(n_neighbors=k).fit(Z_tr, y_tr).score(Z_te, y_te)
            ok = makers["standardization"](k).fit(X_tr, y_tr).score(X_te, y_te)
            leak_scores.append(leak); ok_scores.append(ok); diffs.append(leak - ok)
        print(f"  k = {k:>2}: leak {np.mean(leak_scores):.4f} | pipeline {np.mean(ok_scores):.4f} | "
              f"difference {np.mean(diffs):+.4f} (std over splits {np.std(diffs):.4f})")

    # (c) leakage through label-based feature selection, on pure noise
    rng = np.random.default_rng(SEED)
    leak_scores, ok_scores = [], []
    for rep in range(30):
        X_noise = rng.normal(size=(60, 2000))
        y_noise = rng.integers(0, 2, size=60)                          # random labels: nothing can be learned
        X_sel = SelectKBest(f_classif, k=10).fit_transform(X_noise, y_noise)     # the mistake: selection sees all labels
        X_tr, X_te, y_tr, y_te = train_test_split(X_sel, y_noise, test_size=0.3, random_state=rep)
        leak_scores.append(KNeighborsClassifier(n_neighbors=5).fit(X_tr, y_tr).score(X_te, y_te))
        X_tr, X_te, y_tr, y_te = train_test_split(X_noise, y_noise, test_size=0.3, random_state=rep)
        pipe = make_pipeline(SelectKBest(f_classif, k=10), KNeighborsClassifier(n_neighbors=5))
        ok_scores.append(pipe.fit(X_tr, y_tr).score(X_te, y_te))
    print("\n(c) pure noise, selection of 10 features out of 2000, 5-NN, 30 repetitions:")
    print(f"  selection before the split (leak): accuracy {np.mean(leak_scores):.3f} +/- {np.std(leak_scores):.3f}")
    print(f"  selection inside the pipeline    : accuracy {np.mean(ok_scores):.3f} +/- {np.std(ok_scores):.3f}")

solution_2_10()

# %% [markdown]
# (a) Without scaling the accuracy is about 0.70 to 0.73; with any of the three scalers it is about 0.95 to 0.97. Standardization and min-max scaling are practically equivalent on this data set (min-max is slightly better for $k = 15$), and the robust scaler is a bit behind. The best $k$ depends on the scaler, which is a first hint that $k$ must be tuned (Chapter 5).
#
# (b) Scaling the whole data set before the split gives results that differ from the correct pipeline by about $0.001$ or less on average, with a standard deviation over the splits of about 0.01 (for $k = 1$ the accuracies are even identical on every split): the difference is not systematic, it is lost in the noise. The reason is that the mean and standard deviation of 178 samples hardly change when 30% of the samples are left out: a scaler learns very little from the data. This is why leakage through scalers often goes unnoticed. It would be a mistake to conclude that the rule is unimportant.
#
# (c) On random labels no method can be better than chance, so the correct accuracy is 0.5, and the pipeline indeed gives about 0.52. The "leaky" procedure reaches about 0.82: among 2000 random features, some happen to correlate with the random labels *of the whole data set, test samples included*, and keeping the ten best of them builds the test labels into the features. The model seems to have found real structure and has found none. The more the preprocessing step *learns*, in particular when it uses the labels, the larger the leak: **every step that is fitted must be inside the pipeline.**

# %% [markdown]
# ## C.3 Chapter 3
#
# ### Manual exercises
#
# **Solution 3.1 — The Bayes classifier with unequal priors.**
#
# (a) With $\pi_0 = 0.8$, $\pi_1 = 0.2$, the Bayes classifier predicts class 1 when $\pi_1 p_1(x) > \pi_0 p_0(x)$:
# $$
# 0.2\,e^{-(x-2)^2/2} > 0.8\,e^{-x^2/2}
# \iff -\tfrac{(x-2)^2}{2} + \tfrac{x^2}{2} > \ln 4
# \iff 2x - 2 > \ln 4
# \iff x > 1 + \tfrac{\ln 4}{2} \approx 1.693.
# $$
# The threshold is **not** the midpoint $x = 1$: the rarer class must be more convincing, so the boundary moves toward its mean by $\sigma^2\ln(\pi_0/\pi_1)/(\mu_1 - \mu_0) = 0.693$.
#
# (b) With $t = 1 + \tfrac{\ln 4}{2}$, the two error probabilities are $\mathbb{P}(x > t \mid y = 0) = 1 - \Phi(t) = 0.0452$ and $\mathbb{P}(x \le t \mid y = 1) = \Phi(t - 2) = \Phi(-0.307) = 0.3795$, so
# $$
# R^\ast = 0.8 \cdot 0.0452 + 0.2 \cdot 0.3795 = 0.1121.
# $$
#
# (c) "Always predict 0" is wrong exactly on class 1: $R = 0.2$. The midpoint rule has $R = 0.8\,(1 - \Phi(1)) + 0.2\,\Phi(-1) = \Phi(-1) = 0.1587$ (the two error probabilities are equal, so the priors do not matter). The Bayes classifier, with $0.1121$, is better than both: ignoring the priors costs $0.1587 - 0.1121 = 0.0466$, and ignoring the input entirely costs $0.2 - 0.1121 = 0.0879$.
#
# **Solution 3.2 — Which prediction does each loss prefer?**
#
# (a) Add and subtract $\eta(\mathbf{x})$ inside the square:
# $$
# (y - f)^2 = (y - \eta)^2 + 2\,(y - \eta)(\eta - f) + (\eta - f)^2 .
# $$
# Condition on $\mathbf{x}$: $\eta(\mathbf{x})$ and $f(\mathbf{x})$ are constants, and $\mathbb{E}[y - \eta(\mathbf{x}) \mid \mathbf{x}] = 0$, so the expectation of the cross term is $\mathbb{E}\big[2\,(\eta - f)\,\mathbb{E}[y - \eta \mid \mathbf{x}]\big] = 0$. Taking the expectation of the other two terms gives the result. Its first term is $R^\ast$ and does not depend on $f$; the second is non-negative and zero only for $f = \eta$.
#
# (b) For $y$ uniform on $\{0, 1, 10\}$ the mean is $11/3 = 3.667$ and the variance is $101/3 - (11/3)^2 = 20.22$. The squared loss $\mathbb{E}[(y - a)^2] = 20.22 + (a - 3.667)^2$ is minimized by the **mean** $a = 3.667$. The expected absolute loss is piecewise linear in $a$ with kinks at the data values; its slope is $\tfrac13(\#\{y_i < a\} - \#\{y_i > a\})$, negative for $a < 1$ and positive for $a > 1$, so the minimum is at the **median** $a = 1$.
#
# | Constant | $\mathbb{E}[(y - a)^2]$ | $\mathbb{E}\lvert y - a\rvert$ |
# |---|---|---|
# | mean, $a = 3.667$ | **20.22** | 4.22 |
# | median, $a = 1$ | 27.33 | **3.33** |
#
# Each constant wins on its own loss. The outlier (the value 10) drags the mean away from the bulk of the data and contributes with its *square* to the squared loss; the median is not moved by how far the outlier is. This is the reason why the absolute loss is called *robust*, and why the choice of the loss is part of the specification of the problem.
#
# **Solution 3.3 — Sizing a test set.** Here $\varepsilon = 0.03$ and $\delta = 0.05$.
#
# (a) Hoeffding: $n \ge \ln(2/\delta)/(2\varepsilon^2) = \ln 40/0.0018 = 2049.4$, so **2050** examples.
#
# (b) Chebyshev, with $\sigma^2 \le \tfrac14$: $n \ge \sigma^2/(\varepsilon^2\delta) = 0.25/(0.0009 \cdot 0.05) = 5555.6$, so **5556** examples: 2.7 times more than Hoeffding.
#
# (c) With $p = 0.05$, $\sigma^2 = p(1 - p) = 0.0475$ and $n \ge 0.0475/(0.0009 \cdot 0.05) = 1055.6$, so **1056** examples, about half of the Hoeffding value. Hoeffding uses only the range $[0, 1]$ of the variable, and must hold for the *worst* variable of that range ($p = \tfrac12$, variance $\tfrac14$); Chebyshev uses the actual variance, which for a rare event is 5 times smaller. The ratio of the two sample sizes is $2\sigma^2/(\delta\ln(2/\delta))$, which is $0.51$ here. Chebyshev's dependence on $\delta$ is much worse ($1/\delta$ instead of $\ln(1/\delta)$), so for a smaller $\delta$ Hoeffding wins again: with $\delta = 10^{-4}$ it needs 5,502 examples against 527,778 for Chebyshev with the same variance $0.0475$. (Bernstein's inequality, not covered here, uses the variance *and* has the logarithmic dependence on $\delta$.)
#
# (d) For $m = 1000$: $\sqrt{\ln(40)/2000} = 0.043$, that is $\pm 4.3$ percentage points.
#
# **Solution 3.4 — The realizable case.**
#
# (a) Call a function $f$ **bad** if $R(f) > \varepsilon$. A bad function is consistent with one random example with probability $1 - R(f) < 1 - \varepsilon$, and with all $n$ independent examples with probability at most $(1 - \varepsilon)^n \le e^{-\varepsilon n}$ (because $1 - u \le e^{-u}$). The ERM output has zero training error, so if $R(\hat f) > \varepsilon$ some bad function is consistent with the whole sample. By the union bound over at most $\lvert\mathcal{H}\rvert$ bad functions, $\mathbb{P}(R(\hat f) > \varepsilon) \le \lvert\mathcal{H}\rvert\,e^{-\varepsilon n}$.
#
# (b) Setting $\lvert\mathcal{H}\rvert\,e^{-\varepsilon n} \le \delta$ gives $n \ge (\ln\lvert\mathcal{H}\rvert + \ln(1/\delta))/\varepsilon$. For the conjunctions, $\ln 3^{10} = 10.99$ and $\ln(1/0.01) = 4.61$, so $n \ge 15.59/0.05 = 311.8$: **312 examples**.
#
# (c) In the agnostic case Corollary 3.2 gives an estimation error of at most $2\varepsilon'$ with $\varepsilon' = \sqrt{(\ln\lvert\mathcal{H}\rvert + \ln(2/\delta))/(2n)}$; setting $2\varepsilon' = 0.05$ gives $n \ge 4\,(\ln\lvert\mathcal{H}\rvert + \ln(2/\delta))/(2 \cdot 0.05^2) = 4 \cdot 16.28/0.005 =$ **13,028 examples**, about 42 times more. The difference is in the dependence on the accuracy: **$1/\varepsilon$** when the training error can be zero, **$1/\varepsilon^2$** in general. In the realizable case a function with true risk $\varepsilon$ is eliminated very quickly, because a mistake on it is *certain* to appear in the sample if it is made often enough; in the agnostic case the empirical risks of good and almost good functions differ by amounts of order $\varepsilon$ that fluctuate with standard deviation of order $1/\sqrt{n}$, and telling them apart takes $n \sim 1/\varepsilon^2$.
#
# **Solution 3.5 — Why $\sqrt{\ln m}$?**
#
# (a) For any $s > 0$, Jensen's inequality for the convex function $z \mapsto e^{sz}$ gives
# $$
# e^{s\,\mathbb{E}[\max_j Z_j]} \le \mathbb{E}\big[e^{s\max_j Z_j}\big] = \mathbb{E}\big[\max_j e^{sZ_j}\big] \le \sum_{j=1}^m \mathbb{E}\big[e^{sZ_j}\big] \le m\,e^{s^2\sigma^2/2}.
# $$
# (The maximum of non-negative numbers is at most their sum; this is the union bound in disguise, and requires no independence.) Taking logarithms and dividing by $s$,
# $$
# \mathbb{E}\big[\max_j Z_j\big] \le \frac{\ln m}{s} + \frac{s\sigma^2}{2}.
# $$
# The right-hand side is minimized at $s = \sqrt{2\ln m}/\sigma$, where it equals $\sigma\sqrt{2\ln m}$. (For $m = 1$ the bound is $0$, which also follows from $s \to 0$.)
#
# (b) Let $Z_j = \mu - \hat{R}_j = \tfrac1n\sum_{i=1}^n(\mu - \ell_{ji})$ be an average of $n$ independent centered variables, where each term $(\mu - \ell_{ji})/n$ lies in an interval of length $1/n$. By Hoeffding's lemma each term has $\mathbb{E}[e^{s(\mu - \ell_{ji})/n}] \le e^{s^2/(8n^2)}$, and the product of the $n$ independent factors is $\mathbb{E}[e^{sZ_j}] \le e^{s^2/(8n)}$, which is the hypothesis of (a) with $\sigma^2 = 1/(4n)$. Hence
# $$
# \mathbb{E}\big[\mu - \min_j\hat{R}_j\big] = \mathbb{E}\big[\max_j Z_j\big] \le \sqrt{\tfrac{1}{4n}}\sqrt{2\ln m} = \sqrt{\frac{\ln m}{2n}},
# $$
# the thin curves of Figure 3.4. Observe that independence *across candidates* was never used: the bound holds even if the $m$ candidates are strongly correlated (in that case it is just less tight). Only the *number* of candidates enters, through a logarithm, which is why we can afford enormous finite classes: $10^6$ candidates cost only $\sqrt{13.8/(2n)}$.
#
# ### Python exercises

# %%
def solution_3_6():
    from scipy import stats

    Sigma = np.array([[1.0, 0.5], [0.5, 1.0]])
    mu0, mu1 = np.array([0.0, 0.0]), np.array([2.0, 1.0])

    # (a) direction and threshold of the Bayes classifier (equal priors, equal covariances)
    w = np.linalg.solve(Sigma, mu1 - mu0)
    threshold = w @ (mu0 + mu1) / 2
    print(f"(a) w = {w.round(4)}, threshold = {threshold:.4f}: predict class 1 when w'x > threshold")

    # (b) Bayes risk from the Mahalanobis distance
    delta = np.sqrt((mu1 - mu0) @ w)
    print(f"(b) Delta = {delta:.4f}, Bayes risk Phi(-Delta/2) = {stats.norm.cdf(-delta / 2):.4f}")

    # (c) Monte Carlo
    rng = np.random.default_rng(SEED)
    n = 1_000_000
    y = rng.integers(0, 2, size=n)
    X = rng.multivariate_normal([0, 0], Sigma, size=n) + np.where(y[:, None] == 1, mu1, mu0)
    err_bayes = np.mean((X @ w > threshold) != y)
    print(f"(c) Monte Carlo risk of the Bayes classifier, n = 10^6: {err_bayes:.4f}")

    # (d) classifiers that use a single feature (threshold at the midpoint of the two means of that feature)
    for j in range(2):
        pred = X[:, j] > (mu0[j] + mu1[j]) / 2
        theory = stats.norm.cdf(-abs(mu1[j] - mu0[j]) / (2 * np.sqrt(Sigma[j, j])))
        print(f"(d) feature x{j + 1} alone: Monte Carlo {np.mean(pred != y):.4f}, theory Phi(-|dmu|/(2 sigma)) = {theory:.4f}")

    # Why x2 adds nothing: E[x2 | x1] is the same line in both classes
    slope = Sigma[0, 1] / Sigma[0, 0]
    for k, mu in enumerate((mu0, mu1)):
        print(f"E[x2 | x1, class {k}] = {mu[1] - slope * mu[0]:.1f} + {slope:.1f} x1")


solution_3_6()

# %% [markdown]
# (a) For equal covariances and equal priors the Bayes classifier is linear: $\mathbf{w} = \boldsymbol\Sigma^{-1}(\boldsymbol\mu_1 - \boldsymbol\mu_0) = (2, 0)^\top$ and the threshold is $\mathbf{w}^\top(\boldsymbol\mu_0 + \boldsymbol\mu_1)/2 = 2$: predict class 1 when $2x_1 > 2$, that is $x_1 > 1$. The classifier **does not use $x_2$ at all**. (b) $\Delta^2 = \mathbf{w}^\top(\boldsymbol\mu_1 - \boldsymbol\mu_0) = 4$, so $R^\ast = \Phi(-1) = 0.1587$, and (c) the Monte Carlo value $0.1590$ agrees within the sampling error (about $0.0004$ for $10^6$ points).
#
# (d) The feature $x_1$ alone reaches the Bayes risk, $0.1587$; the feature $x_2$ alone gives $\Phi(-0.5) = 0.3085$, which is much better than chance. Both facts are consistent: $x_2$ *is* informative by itself, because it is correlated with $x_1$ and the class shifts both means, but **given $x_1$ it adds nothing**, since the conditional mean $\mathbb{E}[x_2 \mid x_1] = 0.5\,x_1$ is the same line in the two classes. This is the first example of a principle that will return in feature selection (Chapter 10): the usefulness of a feature depends on which other features are already available.

# %%
def solution_3_7():
    rng = np.random.default_rng(SEED)
    sigma = 0.3

    def draw(n):
        x = rng.uniform(0, 1, n)
        return x, np.sin(2 * np.pi * x) + rng.normal(0, sigma, n)

    x_big, y_big = draw(100_000)
    x_test, y_test = draw(100_000)
    rows = []
    for m in (1, 3, 6):
        f_H = np.polyfit(x_big, y_big, m)
        risk_H = np.mean((y_test - np.polyval(f_H, x_test)) ** 2)
        approx = risk_H - sigma ** 2
        for n in (30, 300):
            risks = []
            for _ in range(300):
                x, y = draw(n)
                coef = np.polyfit(x, y, m)
                risks.append(np.mean((y_test - np.polyval(coef, x_test)) ** 2))
            rows.append({"degree m": m, "n": n, "R(f_H)": risk_H, "approximation": approx,
                         "E[R(f_S)]": np.mean(risks), "estimation": np.mean(risks) - risk_H,
                         "median R(f_S)": np.median(risks)})
    table = pd.DataFrame(rows)
    print(f"Bayes risk R* = {sigma ** 2:.4f}")
    print(table.round(4).to_string(index=False))


solution_3_7()

# %% [markdown]
# The approximation errors are $0.193$ for lines ($m = 1$, a sine period cannot be fitted by a line), $0.004$ for cubics and about zero for $m = 6$ (the value $-0.0001$ is a Monte Carlo error; the sine is almost exactly a degree-6 polynomial on $[0, 1]$). The estimation error is the opposite: it is largest for the richest class and shrinks with $n$.
#
# At $n = 30$ the best degree is $m = 3$ (mean risk $0.111$ against $0.304$ for $m = 1$ and $0.191$ for $m = 6$), at $n = 300$ it is $m = 6$ ($0.0921$ against $0.0956$ for $m = 3$): **the best complexity grows with the sample size**, as in Figure 3.3. The mean risk of $m = 6$ at $n = 30$ is much larger than its median ($0.191$ against $0.118$): a few of the 300 samples produce a polynomial that oscillates wildly near the edges of $[0, 1]$ and has an enormous risk. This is *variance* in its purest form, a rich class reacting to the idiosyncrasies of one small sample; a degree-9 polynomial fitted to 20 points has such an extreme mean risk, dominated by a handful of samples, that the mean is meaningless. Chapter 4 formalizes it with the bias–variance decomposition.

# %%
def solution_3_8():
    from itertools import product

    def dichotomies(points, rule_family):
        return len({tuple(rule(x) for x in points) for rule in rule_family(points)})

    def half_lines(points):                       # I[x > t]: thresholds between consecutive points
        cuts = np.concatenate(([points[0] - 1], (points[:-1] + points[1:]) / 2, [points[-1] + 1]))
        return [lambda x, t=t: int(x > t) for t in cuts]

    def interval_complements(points):             # I[x < a or x > b]
        cuts = np.concatenate(([points[0] - 1], (points[:-1] + points[1:]) / 2, [points[-1] + 1]))
        return [lambda x, a=a, b=b: int(x < a or x > b) for a in cuts for b in cuts if a <= b]

    print(" n | half-lines | n+1 | complements of intervals | n(n+1)/2+1")
    for n in range(1, 9):
        pts = np.arange(n, dtype=float)
        print(f"{n:>2} | {dichotomies(pts, half_lines):>10} | {n + 1:>3} | {dichotomies(pts, interval_complements):>24} | {n * (n + 1) // 2 + 1:>10}")

    # (b) sign(sin(omega x)) shatters x_j = 10^-j
    m = 6
    x = 10.0 ** -np.arange(1, m + 1)
    ok = 0
    for labels in product([-1, 1], repeat=m):
        b = (1 - np.array(labels)) / 2
        omega = np.pi * (1 + np.sum(b * 10.0 ** np.arange(1, m + 1)))
        ok += np.all(np.sign(np.sin(omega * x)) == np.array(labels))
    print(f"\nsign(sin(omega x)) reproduces {ok} of {2 ** m} labelings of the {m} points x_j = 10^-j")


solution_3_8()

# %% [markdown]
# (a) For $n$ distinct points on a line the half-lines produce $n + 1$ dichotomies (the threshold falls in one of the $n + 1$ gaps), so $\Pi(n) = n + 1$; since $\Pi(2) = 3 < 2^2$, no pair of points is shattered and $d_{\mathrm{VC}} = 1$. The complements of intervals produce $n(n + 1)/2 + 1$ dichotomies, exactly as the intervals do: the points labeled 0 form a contiguous block, which is empty or one of the $n(n+1)/2$ possible blocks. For $n = 2$ all four labelings are possible, but for $n = 3$ the labeling $(0, 1, 0)$ is not (its zeros are not contiguous), so $\Pi(3) = 7 < 8$ and $d_{\mathrm{VC}} = 2$. Both counts agree with the output above.
#
# (b) The table confirms that all $2^6 = 64$ labelings of $x_j = 10^{-j}$ are reproduced by $\mathrm{sign}(\sin(\omega x))$ with the prescribed $\omega$. The proof for general $m$ is the one outlined in the hint: for $i > j$ the term $\pi b_i 10^{i-j}$ is an even multiple of $\pi$ (it is $\pi$ times a multiple of 10) and does not change the sign of the sine; the term $i = j$ gives $\pi b_j$; the terms with $i < j$ add up to less than $\pi/5$ and the term $\pi 10^{-j}$ is smaller still. So the argument of the sine lies in $(\pi b_j, \pi b_j + \pi/2) \bmod 2\pi$, where the sign is $+$ for $b_j = 0$ and $-$ for $b_j = 1$. A class with a single parameter can therefore shatter arbitrarily large sets: the **number of parameters is not the capacity**.

# %%
def solution_3_9():
    from sklearn.datasets import load_breast_cancer
    from sklearn.preprocessing import StandardScaler

    rng = np.random.default_rng(SEED)
    X30 = StandardScaler().fit_transform(load_breast_cancer().data)[rng.choice(569, 100, replace=False)]
    n = 100
    sigmas = rng.choice([-1.0, 1.0], size=(2000, n))
    rows = []
    for d in (30, 100, 300, 1000, 3000):
        X = np.hstack([X30, rng.normal(size=(n, d - 30))])
        S = sigmas @ X                                                   # 2000 x d: the sums sum_i sigma_i x_ij
        r2 = np.mean(np.linalg.norm(S, axis=1)) / n
        r1 = np.mean(np.max(np.abs(S), axis=1)) / n
        b2 = np.sqrt(np.sum(X ** 2)) / n
        b1 = np.max(np.linalg.norm(X, axis=0)) * np.sqrt(2 * np.log(2 * d)) / n
        rows.append({"d": d, "l2 ball": r2, "bound l2": b2, "l1 ball": r1, "bound l1": b1})
    table = pd.DataFrame(rows)
    print(table.round(4).to_string(index=False))
    print(f"\nl2 complexity grows by a factor {table['l2 ball'].iloc[-1] / table['l2 ball'].iloc[0]:.2f} from d = 30 to d = 3000 "
          f"(sqrt(3000/30) = {np.sqrt(100):.0f});")
    print(f"l1 complexity grows by a factor {table['l1 ball'].iloc[-1] / table['l1 ball'].iloc[0]:.2f}")


solution_3_9()

# %% [markdown]
# The $\ell_2$ complexity grows like $\sqrt{d}$ (a factor 10.5 from $d = 30$ to $d = 3000$, against $\sqrt{100} = 10$) and the bound $\sqrt{\sum_i\lVert\mathbf{x}_i\rVert^2}/n$ is nearly exact, because the squared norms of the rows are dominated by the $d - 30$ noise coordinates, whose squares add up to about $d$ per row. The point of Proposition 3.6 is that the bound depends on the *norm* of the data and not on the dimension: if the norm grows with $d$, as it does when we append noise columns, so does the bound, and **bounding $\lVert\mathbf{w}\rVert_2 \le 1$ does not protect against a large number of irrelevant features of order 1 each**. The $\ell_1$ complexity grows only by a factor of 2, as $\sqrt{\ln 2d}$ (the maximum over $2d$ signed columns, each of which behaves like a Gaussian with the same variance proxy) and the bound follows with a small slack (ratio between 1.4 and 2). This is the mathematical reason why $\ell_1$ regularization (Lasso, Chapter 10) works well when there are many irrelevant features, *provided that the true weight vector has a small $\ell_1$ norm*, that is, that it is sparse.

# %%
def solution_3_10():
    from scipy import stats

    rng = np.random.default_rng(SEED)
    z = stats.norm.ppf(0.975)
    reps = 20_000
    rows = []
    for p in (0.03, 0.2):
        for m in (20, 50, 200):
            K = rng.binomial(m, p, size=reps)
            ph = K / m
            hoeff = np.sqrt(np.log(2 / 0.05) / (2 * m)) * np.ones(reps)
            wald = z * np.sqrt(ph * (1 - ph) / m)
            centre = (ph + z ** 2 / (2 * m)) / (1 + z ** 2 / m)
            half_w = z * np.sqrt(ph * (1 - ph) / m + z ** 2 / (4 * m ** 2)) / (1 + z ** 2 / m)
            for name, lo, hi in [("Hoeffding", ph - hoeff, ph + hoeff), ("Wald", ph - wald, ph + wald),
                                 ("Wilson", centre - half_w, centre + half_w)]:
                rows.append({"p": p, "m": m, "interval": name, "coverage": np.mean((lo <= p) & (p <= hi)),
                             "mean width": np.mean(hi - lo)})
    table = pd.DataFrame(rows).pivot(index=["p", "m"], columns="interval", values=["coverage", "mean width"])
    print(table.round(3).to_string())


solution_3_10()

# %% [markdown]
# **Hoeffding's interval is valid but very conservative**: its coverage is 1.000 (or 0.999) in every row, much above the nominal 0.95, and it is two to five times wider than the others (a half-width of 0.30 for $m = 20$, which is useless for estimating an error rate of 0.03). **The Wald interval fails where it matters:** for a small error rate and a small test set its coverage is only 0.46 ($p = 0.03$, $m = 20$) and 0.78 ($m = 50$), because when $K = 0$ it collapses to a point and in general it relies on a normal approximation that is not accurate for $mp < 5$. For $p = 0.2$ and $m \ge 50$ it is fine. **The Wilson interval** has coverage close to 0.95 in all cases (0.937 to 0.979) and a width that is similar to the Wald interval where the latter works and larger where the Wald fails. It is the interval to report in practice; the Clopper–Pearson interval (`method="exact"`) is a conservative alternative that guarantees coverage at least 0.95 at the price of being slightly wider. Hoeffding's interval remains the right tool when a *guaranteed* statement without any approximation is needed, and as the formula to plan the size of a test set in advance.

# %% [markdown]
# ## C.4 Chapter 4
#
# ### Manual exercises
#
# **Solution 4.1 — k-NN by hand, with weights.** The distances from $x = 5$ to $1, 2, 4, 7, 9, 10$ are $4, 3, 1, 2, 4, 5$. Sorted: $x = 4$ (distance 1, label 1), $x = 7$ (2, label 1), $x = 2$ (3, label 0), then $x = 1$ and $x = 9$ **tied** at distance 4 (labels 0 and 0), and $x = 10$ (5, label 0).
#
# (a) $k = 1$: label 1. $k = 3$: the neighbors are $4, 7, 2$ with labels $1, 1, 0$: label **1**. $k = 5$: the neighbors are $4, 7, 2, 1, 9$ (the tie at distance 4 does not matter, because both tied points enter) with labels $1, 1, 0, 0, 0$: label **0**. The prediction changes with $k$.
#
# (b) Weighted votes with $k = 5$: class 1 receives $1/1 + 1/2 = 1.5$; class 0 receives $1/3 + 1/4 + 1/4 = 0.833$. The predicted class is **1**: the two close neighbors outweigh the three far ones, and the weighted vote is less sensitive to the choice of $k$ (it agrees with $k = 1$ and $k = 3$).
#
# (c) With $k = 6$ all the training points vote: the labels are $0, 0, 1, 1, 0, 0$, four zeros against two ones, so the vote gives 0 **for every query whatsoever**. It is a property of the method with $k = n$, not of the query: it ignores $x$ and returns the majority class of the training set, which is the rule of the smallest flexibility (the constant predictor of Chapter 1). If the classes had been split evenly, the answer would have depended on the tie-breaking rule of the implementation, as in Worked example 4.1.
#
# (d) The training error of 1-NN is **0**: each training point is its own nearest neighbor (distance 0). For 6-NN it is the proportion of points whose label differs from the training majority (0): $2/6 = 1/3$. The training error cannot be used to choose $k$.
#
# **Solution 4.2 — Bias and variance at the boundary and in the interior.** With $f(x) = x$ and the formulas of Section 4.5.2:
#
# (a) At $x_0 = 0$ the $k$ nearest neighbors are $x_1, \dots, x_k$ (that is, $0, 0.01, \dots, (k-1)/100$), whose average is $(k - 1)/200$. Hence the bias is $-(k - 1)/200$, the variance is $\sigma^2/k = 0.25/k$, and the expected squared error is
# $$
# 0.25 + \Big(\frac{k - 1}{200}\Big)^2 + \frac{0.25}{k}.
# $$
# For $k = 1, 5, 11, 21, 31, 51$ it is $0.500$, $0.300$, $0.275$, $0.272$, $0.281$, $0.317$.
#
# (b) At $x_0 = 0.5$ and odd $k$ the neighbors are symmetric around $x_0$, so the average of the linear function over them is exactly $f(x_0)$: the **bias is zero for every odd $k$**, and the error is $0.25 + 0.25/k$, which decreases with $k$ down to $0.25 + 0.25/101 = 0.2525$ for $k = 101$.
#
# (c) At the boundary the best $k$ minimizes $((k - 1)/200)^2 + 0.25/k$; the derivative vanishes where $k^2(k - 1) = 5000$, which is $k \approx 17$ (integer minimum at $k = 17$, with an excess error of $0.0211$). In the interior the best $k$ is the largest possible, because there is no bias to pay for. A single $k$ for the whole range is therefore a compromise: $k = 17$ is too small in the interior (excess error $0.25/17 = 0.0147$, against $0.0025$ with $k = 101$), and a large $k$ is damaging at the boundary ($k = 101$: the bias is $-0.5$, so bias$^2 = 0.25$ and the excess error is $0.2525$). This is one reason why local methods that adapt the neighborhood to the location, or correct the boundary bias by fitting a *local line* instead of a local constant, are preferred in practice.
#
# **Solution 4.3 — Cover–Hart with numbers.**
#
# (a) $R^\ast = \tfrac12\min\{0.9, 0.1\} + \tfrac12\min\{0.2, 0.8\} = \tfrac12 (0.1) + \tfrac12 (0.2) = \mathbf{0.15}$.
#
# (b) $R_{1\text{-NN}} = \tfrac12\cdot 2 \cdot 0.9 \cdot 0.1 + \tfrac12 \cdot 2 \cdot 0.2 \cdot 0.8 = 0.09 + 0.16 = \mathbf{0.25}$. The bound is $2R^\ast(1 - R^\ast) = 2 \cdot 0.15 \cdot 0.85 = 0.255$: the 1-NN risk is just below it, almost twice the Bayes risk (the ratio is $1.67$). The bound is nearly attained here because $r = \min(\eta, 1-\eta)$ takes the two values 0.1 and 0.2, which are close to each other; Jensen's inequality used in the proof is an equality when $r$ is constant.
#
# (c) For $\eta = 0.9$: $p_1 = 3(0.81) - 2(0.729) = 0.972$ and the error is $0.9(0.028) + 0.1(0.972) = 0.1224$. For $\eta = 0.2$: $p_1 = 3(0.04) - 2(0.008) = 0.104$ and the error is $0.2(0.896) + 0.8(0.104) = 0.2624$. Averaging, $R_{3\text{-NN}} = \tfrac12(0.1224 + 0.2624) = \mathbf{0.1924}$.
#
# (d) The gap between 1-NN and Bayes is $0.25 - 0.15 = 0.10$; with $k = 3$ it is $0.1924 - 0.15 = 0.0424$, so $k = 3$ closes $(0.25 - 0.1924)/0.10 = 58\%$ of the gap. Larger $k$ closes more, and the limit is the Bayes risk.
#
# **Solution 4.4 — Counting in high dimensions.**
#
# (a) $n s^d = 1$ with $s = 0.1$ gives $n = 10^d$: $10, 100, 10^5, 10^{10}$ and $10^{20}$ points for $d = 1, 2, 5, 10, 20$. (Ten billion points in dimension 10 just to have one neighbor within 10% of the range of every feature.)
#
# (b) $s = (k/n)^{1/d} = (10^{-5})^{1/d}$: $0.003$ for $d = 2$, $0.316$ for $d = 10$, $0.794$ for $d = 50$ and $0.891$ for $d = 100$. With a million points, in dimension 10 the cube that contains ten points spans 32% of each range; in dimension 100, 89%.
#
# (c) A point is *not* within $0.05$ of the boundary when all its coordinates lie in $[0.05, 0.95]$, which has probability $0.9^d$. The fraction near the boundary is $1 - 0.9^d$: $0.19$ for $d = 2$, $0.65$ for $d = 10$ and $0.995$ for $d = 50$. In high dimensions almost all the points are near the boundary of the cube, and the neighbors of a typical point are all on one side of it: the boundary effect of Figures 4.4 and 4.5, now everywhere.
#
# **Solution 4.5 — The best $k$ in $d$ dimensions.**
#
# (a) The bias at $\mathbf{x}_0$ is $\frac1k\sum_{i}(f(\mathbf{x}_0) - f(\mathbf{x}_i))$, and each term is at most $L\lVert\mathbf{x}_0 - \mathbf{x}_i\rVert \le Lr$ in absolute value, so $\text{bias}^2 \le L^2r^2$. The variance is $\sigma^2/k$ (Section 4.5.2). From $k = n v_d r^d$ we get $r = (k/(n v_d))^{1/d}$ and the bound $L^2\big(k/(nv_d)\big)^{2/d} + \sigma^2/k$.
#
# (b) Differentiating, $\frac{2}{d}L^2(nv_d)^{-2/d}k^{2/d - 1} - \sigma^2k^{-2} = 0$, i.e. $k^{(d+2)/d} = \frac{d\sigma^2}{2L^2}(nv_d)^{2/d}$, and raising to the power $d/(d+2)$ gives
# $$
# k^\ast = \Big(\frac{d\sigma^2}{2L^2}\Big)^{d/(d+2)}(nv_d)^{2/(d+2)} .
# $$
# At the optimum the two terms are of the same order (the variance term is $\sigma^2/k^\ast \propto n^{-2/(d+2)}$), so the minimal bound is proportional to $n^{-2/(d+2)}$.
#
# (c) To halve a bound that is $\propto n^{-2/(d+2)}$ the sample size must be multiplied by $2^{(d+2)/2}$: $2.8$ for $d = 1$, $4$ for $d = 2$, $11.3$ for $d = 5$ and $64$ for $d = 10$.
#
# (d) For $n = 10^4$, $L = \sigma = 1$: $k^\ast = 585$ for $d = 1$ (a fraction $0.058$ of the data), $43$ for $d = 5$ and $21$ for $d = 10$, with bounds $0.0026$, $0.081$ and $0.289$ on the excess error (for a noise variance of 1). In dimension 10, even with 10,000 points the best neighborhood contains only 21 points and has a radius $r = (21/(10^4 \cdot 2.55))^{1/10} = 0.48$, about half of the range of each feature: the Lipschitz assumption is then not enough to say that the function is nearly constant in the neighborhood, and the guarantee is poor. (The bound is an upper bound and real problems are often easier, as Digits shows; but the exponent $2/(d+2)$ cannot be improved without assumptions beyond Lipschitz continuity.)
#
# ### Python exercises

# %%
def solution_4_6():
    from sklearn.datasets import load_diabetes
    from sklearn.model_selection import train_test_split
    from sklearn.neighbors import KNeighborsRegressor

    X, y = load_diabetes(return_X_y=True)

    def knn_regress(X_train, y_train, X_test, k):
        """k-NN regression with the Euclidean distance: average of the targets of the k nearest training points."""
        sq_train, sq_test = (X_train ** 2).sum(axis=1), (X_test ** 2).sum(axis=1)
        D2 = sq_test[:, None] + sq_train[None, :] - 2 * X_test @ X_train.T
        nearest = np.argpartition(D2, kth=k - 1, axis=1)[:, :k]
        return y_train[nearest].mean(axis=1)

    k, agree, mse_ours, mse_sk = 20, [], [], []
    for seed in range(30):
        Xa, Xb, ya, yb = train_test_split(X, y, test_size=0.3, random_state=seed)
        ours = knn_regress(Xa, ya, Xb, k)
        theirs = KNeighborsRegressor(n_neighbors=k).fit(Xa, ya).predict(Xb)
        agree.append(np.mean(np.isclose(ours, theirs)))
        mse_ours.append(np.mean((ours - yb) ** 2)); mse_sk.append(np.mean((theirs - yb) ** 2))
    print(f"fraction of identical predictions, averaged over 30 splits: {np.mean(agree):.4f} (minimum {np.min(agree):.4f})")
    print(f"mean test MSE, k = {k}: ours {np.mean(mse_ours):.1f} | scikit-learn {np.mean(mse_sk):.1f}")


solution_4_6()

# %% [markdown]
# The two implementations agree on **every** prediction of every split (the fraction of identical predictions is 1.0000), and the mean test MSE for $k = 20$ on the ten features is 3,310 on these 30 splits (the value 3,283 of Section 4.4 was obtained with 20 other splits). Regression has no vote, so the tie problem of classification is only relevant when the sum of the targets of the neighbors is affected by which of the tied points is chosen, which is a very rare event on continuous data.

# %%
def solution_4_7():
    import warnings

    rng = np.random.default_rng(SEED)
    f_step = lambda x: (x > 0.5).astype(float)
    sigma, n, n_sets = 0.3, 100, 2000
    points = np.array([0.2, 0.5])
    knn_ks, degrees = [1, 5, 10, 20, 50], [1, 3, 9]

    preds = {("k-NN", k): np.zeros((n_sets, 2)) for k in knn_ks}
    preds.update({("polynomial", m): np.zeros((n_sets, 2)) for m in degrees})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")                                   # polyfit warns about the conditioning of degree 9
        for s in range(n_sets):
            x = rng.uniform(0, 1, n)
            y = f_step(x) + rng.normal(0, sigma, n)
            order = np.argsort(np.abs(x[None, :] - points[:, None]), axis=1)
            for k in knn_ks:
                preds[("k-NN", k)][s] = y[order[:, :k]].mean(axis=1)
            for m in degrees:
                preds[("polynomial", m)][s] = np.polyval(np.polyfit(x, y, m), points)

    rows = []
    for (family, par), P in preds.items():
        for j, x0 in enumerate(points):
            b2 = (P[:, j].mean() - f_step(np.array([x0]))[0]) ** 2
            v = P[:, j].var()
            rows.append({"method": f"{family}, {'k' if family == 'k-NN' else 'degree'} = {par}", "x0": x0, "bias^2": b2, "variance": v, "expected error": sigma ** 2 + b2 + v})
    table = pd.DataFrame(rows).pivot(index="method", columns="x0", values=["bias^2", "variance", "expected error"])
    order_rows = [f"k-NN, k = {k}" for k in knn_ks] + [f"polynomial, degree = {m}" for m in degrees]
    print(table.loc[order_rows].round(4).to_string())
    print(f"\nnoise level sigma^2 = {sigma ** 2:.2f}")


solution_4_7()

# %% [markdown]
# **At $x_0 = 0.2$**, in the flat part of the function, k-NN has no bias until the neighborhood becomes wide enough to reach the jump ($k = 50$: bias$^2 = 0.0014$), so the expected error falls from $0.176$ at $k = 1$ (variance $0.086 \approx \sigma^2$) to a minimum of $0.094$ at $k = 20$, close to the noise floor $0.09$; for larger $k$ the bias starts to grow. Among the polynomials, degree 1 is best ($0.095$): a line is a good local approximation of a constant (bias$^2$ $0.0023$) and has small variance ($0.0029$), degree 3 has the largest bias at this point ($0.0118$, the cubic oscillates to approximate the step) and degree 9 a lower bias ($0.0022$) but the largest variance ($0.0079$).
#
# **At $x_0 = 0.5$**, exactly at the jump, *every* method has bias$^2 \approx 0.25$: a smooth predictor, or an average over neighbors on both sides of the jump, returns about $0.5$ while $f(0.5) = 0$, and the bias is $0.5$ whatever the method. Nothing can be done about it with this kind of method (a discontinuity is not "smooth"), so the ranking is decided by the variance, and it is *inverted* with respect to the previous point: the larger the $k$, the better ($0.684$ at $k = 1$, $0.347$ at $k = 50$), and the degree-1 polynomial, with the smallest variance, is best overall ($0.341$). The same method is therefore best or worst depending on the location: the optimal degree of smoothing depends on where we are in the input space, a fact that adaptive methods exploit (Chapter 11).

# %%
def solution_4_8():
    from sklearn.datasets import load_diabetes
    from sklearn.model_selection import train_test_split
    from sklearn.neighbors import KNeighborsRegressor

    X, y = load_diabetes(return_X_y=True)
    x = X[:, 2]                                                           # bmi

    def nadaraya_watson(x_train, y_train, x_test, h):
        d2 = (x_test[:, None] - x_train[None, :]) ** 2
        w = np.exp(-(d2 - d2.min(axis=1, keepdims=True)) / (2 * h * h))    # subtracting the smallest d2 avoids 0/0 far from the data
        return (w * y_train).sum(axis=1) / w.sum(axis=1)

    hs = np.array([0.004, 0.006, 0.008, 0.012, 0.016, 0.024, 0.032, 0.048, 0.064, 0.1])
    ks = [10, 20, 30, 40, 60, 80]
    mse_h, mse_k = np.zeros((20, len(hs))), np.zeros((20, len(ks)))
    for r in range(20):
        xa, xb, ya, yb = train_test_split(x, y, test_size=0.3, random_state=r)
        for j, h in enumerate(hs):
            mse_h[r, j] = np.mean((nadaraya_watson(xa, ya, xb, h) - yb) ** 2)
        for j, k in enumerate(ks):
            mse_k[r, j] = np.mean((KNeighborsRegressor(n_neighbors=k).fit(xa[:, None], ya).predict(xb[:, None]) - yb) ** 2)
    print("kernel regression, test MSE by bandwidth h:", {float(h): int(round(v)) for h, v in zip(hs, mse_h.mean(axis=0))})
    print("k-NN regression, test MSE by k           :", {k: int(round(v)) for k, v in zip(ks, mse_k.mean(axis=0))})
    h_best, k_best = hs[mse_h.mean(axis=0).argmin()], ks[mse_k.mean(axis=0).argmin()]
    print(f"best: h = {h_best} (MSE {mse_h.mean(axis=0).min():.0f}) | k = {k_best} (MSE {mse_k.mean(axis=0).min():.0f})")

    grid = np.linspace(x.min(), x.max(), 400)
    fit_h = nadaraya_watson(x, y, grid, h_best)
    fit_k = KNeighborsRegressor(n_neighbors=k_best).fit(x[:, None], y).predict(grid[:, None])
    for x_probe in (-0.05, 0.0, 0.1, 0.15):
        in_window = int(np.sum(np.abs(x - x_probe) <= h_best))
        print(f"x = {x_probe:+.2f}: points within +/- h: {in_window:>3} | radius of the {k_best}-NN neighborhood: {np.sort(np.abs(x - x_probe))[k_best - 1]:.3f}"
              f" | fits: kernel {nadaraya_watson(x, y, np.array([x_probe]), h_best)[0]:.0f}, k-NN {fit_k[np.argmin(np.abs(grid - x_probe))]:.0f}")

    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ax.scatter(x, y, s=12, color="gray", alpha=0.4, label="patients")
    ax.plot(grid, fit_h, color=VERMILION, linewidth=2.2, label=f"kernel regression, h = {h_best}")
    ax.plot(grid, fit_k, color=BLUE, linewidth=2.2, linestyle="--", label=f"k-NN, k = {k_best}")
    ax.set(xlabel="body-mass index (centered and scaled)", ylabel="disease progression", title="Fixed bandwidth against fixed number of neighbors")
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    plt.show()


solution_4_8()

# %% [markdown]
# With a bandwidth of $h = 0.016$ the kernel regression has a test MSE of 3,863, against 3,966 for the best k-NN ($k = 40$): about 3% lower, a difference that these 20 splits cannot establish as significant. The figure and the last lines of the output show where the two methods differ. In the **dense** region ($x = -0.05$ and $x = 0$: 88 and 112 points in the window $\pm h$) the two fits coincide (108 against 107, and 150 against 147), because both average a few dozen nearby points. In the **sparse** region ($x = 0.15$) only 2 patients fall within $\pm h$: the kernel estimate (286) is determined by two points and is therefore noisy (the wiggle at the right end of the figure), while k-NN is forced to average 40 patients, reaching out to a distance of $0.082$, which gives a flat, smoother and more biased estimate (248; all its neighbors lie on one side). This is the essential difference: **a fixed bandwidth has the same bias everywhere and a variance that depends on the local density, while a fixed $k$ has the same variance everywhere and a bias that grows where the data are sparse.** (Kernel regression also gives a smooth curve, whereas k-NN gives a staircase.) Both are special cases of local averaging with weights that decrease with the distance, and Chapter 9 will show kernels in a different role.

# %%
def solution_4_9():
    from sklearn.datasets import load_breast_cancer
    from sklearn.feature_selection import SelectKBest, f_classif
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import train_test_split
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    X, y = load_breast_cancer(return_X_y=True)
    rows = []
    for m in (100, 1000):
        res = {"5-NN": [], "selection + 5-NN (pipeline)": [], "logistic regression": [], "selection BEFORE the split + 5-NN (leak)": []}
        kept = []
        for r in range(15):
            Z = np.hstack([X, np.random.default_rng(r).normal(size=(len(X), m))])
            Za, Zb, ya, yb = train_test_split(Z, y, test_size=0.3, random_state=r, stratify=y)
            res["5-NN"].append(make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)).fit(Za, ya).score(Zb, yb))
            pipe = make_pipeline(StandardScaler(), SelectKBest(f_classif, k=30), KNeighborsClassifier(n_neighbors=5)).fit(Za, ya)
            res["selection + 5-NN (pipeline)"].append(pipe.score(Zb, yb))
            kept.append(pipe[1].get_support()[:30].sum())
            res["logistic regression"].append(make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)).fit(Za, ya).score(Zb, yb))
            # the mistake: the selection sees all the labels, test samples included
            Zs = SelectKBest(f_classif, k=30).fit_transform(StandardScaler().fit_transform(Z), y)
            Zsa, Zsb, ysa, ysb = train_test_split(Zs, y, test_size=0.3, random_state=r, stratify=y)
            res["selection BEFORE the split + 5-NN (leak)"].append(KNeighborsClassifier(n_neighbors=5).fit(Zsa, ysa).score(Zsb, ysb))
        print(f"\n{m} noise columns:")
        for name, v in res.items():
            print(f"  {name:<42}{np.mean(v):.4f}  (std {np.std(v):.4f})")
        print(f"  original features among the 30 selected: {np.mean(kept):.1f} of 30")


solution_4_9()

# %% [markdown]
# With 100 noise columns the plain 5-NN has an accuracy of 0.910; with the selection step inside the pipeline it recovers 0.955, better than logistic regression (0.945); with 1,000 noise columns the numbers are 0.803 and 0.957 against 0.923. On average 25 of the 30 selected features are original ones, out of 100 or 1,000 candidates that are mostly noise: the F-statistic of Chapter 10 finds the informative features easily because they carry a strong signal. The scores of 5-NN are almost the same with 100 and with 1,000 noise columns *after the selection*, which shows that it is the number of *irrelevant features that reach the distance* that damages k-NN, not the number of columns in the table.
#
# (c) The version with the selection done **before** the split (the leak of Section 2.7) gives 0.956 and 0.954: practically the same as the correct pipeline, and well inside the standard deviation over the splits (0.012 to 0.015). Here the leak is harmless because the signal is real and strong: the same 25 or so original features would be selected from the training set alone. As in Exercise 2.10, the leak becomes dangerous when the selection can exploit *chance* correlations, that is when there are many candidate features and few samples or no real signal; the pipeline is the safe habit in every case, because one cannot know beforehand which case one is in.

# %%
def solution_4_10():
    from scipy import stats
    from sklearn.neighbors import KNeighborsClassifier

    rng = np.random.default_rng(SEED)
    bayes = stats.norm.cdf(-1)
    sizes = [30, 100, 300, 1000, 3000, 10000]
    rules = {"k ≈ √n": lambda n: min(int(round(np.sqrt(n))) | 1, n), "k ≈ n^(2/3)": lambda n: min(int(round(n ** (2 / 3))) | 1, n)}

    def draw(n, d):
        y = rng.integers(0, 2, n)
        X = rng.normal(size=(n, d))
        X[:, 0] += 2 * y
        return X, y

    results = {}
    for d in (2, 10):
        X_fresh, y_fresh = draw(20_000, d)
        rows = []
        for n in sizes:
            errs = {name: [] for name in rules}
            for _ in range(6):
                X_s, y_s = draw(n, d)
                for name, k_of_n in rules.items():
                    model = KNeighborsClassifier(n_neighbors=k_of_n(n), algorithm="brute").fit(X_s, y_s)
                    errs[name].append(np.mean(model.predict(X_fresh) != y_fresh))
            rows.append({"n": n, **{name: np.mean(v) for name, v in errs.items()}})
        results[d] = pd.DataFrame(rows).set_index("n")
        print(f"d = {d}   (Bayes risk {bayes:.4f})")
        print(results[d].round(4).to_string())
        for name in rules:
            ok = results[d].index[(results[d][name] - bayes) <= 0.01]
            print(f"   smallest n within 0.01 of the Bayes risk, {name}: {ok.min() if len(ok) else 'none in the grid'}")
        print()

    fig, ax = plt.subplots(figsize=(7.4, 4.5))
    for d, (color, marker) in {2: (BLUE, "o"), 10: (VERMILION, "s")}.items():
        for name, ls in zip(rules, ["-", "--"]):
            ax.plot(sizes, results[d][name], color=color, marker=marker, linestyle=ls, linewidth=2, label=f"d = {d}, {name}")
    ax.axhline(bayes, color="black", linewidth=1.4)
    ax.text(32, bayes + 0.004, "Bayes risk", fontsize=9.5)
    ax.set_xscale("log")
    ax.set(xlabel="training-set size $n$", ylabel="test error", title="Consistency is slower in higher dimension (simulated data)")
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    plt.show()


solution_4_10()

# %% [markdown]
# In dimension 2 the error is within 0.01 of the Bayes risk (0.1587) from $n = 100$ on for both rules, and reaches 0.157 at $n = 10{,}000$, as in Figure 4.8. In dimension 10, **with exactly the same Bayes risk and with only the first coordinate informative**, the convergence is much slower: at $n = 100$ the errors are 0.213 and 0.205 (against 0.168 and 0.165 in dimension 2), and the smallest $n$ of the grid within 0.01 of the Bayes risk is 3,000 for $k \approx \sqrt{n}$ and 1,000 for $k \approx n^{2/3}$, 30 and 10 times larger than in dimension 2. Nine useless coordinates make the distances noisy: two points of the same class are as far apart as two of different classes unless $n$ is large enough for the nearest neighbors to be close in all ten coordinates at once, which is the third face of the curse (Section 4.7.1). Note also that the larger $k$ is better in dimension 10 at every $n$ of the grid: when the individual neighbors are less informative, averaging more of them pays. (Exercise 4.9 shows how to reduce the penalty, by removing the useless coordinates.)

# %% [markdown]
# ## C.5 Chapter 5
#
# ### Manual exercises
#
# **Solution 5.1 — How much can a validation set tell?**
#
# (a) $\hat p = 0.87$, so $\operatorname{SE} = \sqrt{0.87 \cdot 0.13/100} = 0.0336$ and the 95% interval is $0.87 \pm 1.96 \cdot 0.0336 = 0.87 \pm 0.066$, that is **[0.804, 0.936]**: a validation set of 100 examples cannot distinguish an 81% model from a 93% one.
#
# (b) We need $1.96\sqrt{p(1-p)/m} \le 0.02$, that is $m \ge 1.96^2\,p(1-p)/0.02^2$. For $p = 0.9$: $m \ge 3.8416 \cdot 0.09/0.0004 = 864.4$, so **865 examples**. In the worst case $p = \tfrac12$, $p(1-p) = 0.25$ and $m \ge 2{,}401$.
#
# (c) Hoeffding's inequality (Section 3.10.2) asks for $m \ge \ln(2/0.05)/(2 \cdot 0.02^2) = 4611.1$, that is **4,612 examples**: about twice the worst-case number of the normal approximation, and 5.3 times the number for $p = 0.9$. Hoeffding uses only the fact that the loss is in $[0, 1]$, so it holds for every $m$ and every $p$ without any approximation, but it ignores the variance $p(1-p)$, which is what makes the normal interval narrower when the accuracy is high. (The Wilson interval of Section 3.10.2 gets the best of both: it is valid for small samples and uses the variance.)
#
# (d) The first model is right on $85 + 5 = 90$ examples and the second on $85 + 2 = 87$. Only the $b + c = 7$ discordant examples carry information: if the models had the same error rate, $b \sim \text{Binomial}(7, \tfrac12)$, and
# $$
# p = 2\,\mathbb{P}\big(\text{Bin}(7, \tfrac12) \le 2\big) = 2\cdot\frac{1 + 7 + 21}{128} = \frac{58}{128} = \mathbf{0.453}.
# $$
# The unpaired comparison of two accuracies would give $z = 0.03/\sqrt{0.09/100 + 0.1131/100} = 0.67$, that is $p \approx 0.51$. Pairing helps, but here only slightly: with seven discordant examples the data simply contain little evidence about the difference.
#
# **Solution 5.2 — Counting model fits.**
#
# (a) Each of the $5 \times 4 = 20$ configurations is evaluated with $5 \times 3 = 15$ fits, so $20 \cdot 15 = 300$, plus one refit of the winner: **301 fits**.
#
# (b) Each outer fold runs the whole search on its training part (301 fits, including the refit of its winner, which is the model scored on the outer held-out fold): $5 \times 301 = \mathbf{1{,}505}$ fits.
#
# (c) Random search with 20 draws evaluates 20 configurations, exactly as many as the grid: $20 \cdot 15 + 1 = \mathbf{301}$ fits. (Random search saves nothing here; its advantage is that a *smaller* number of draws, say 8 or 10, often does as well as the full grid; see Exercise 5.8.)
#
# (d) Leave-one-out needs $n = 1000$ fits per configuration: $12 \cdot 1000 + 1 = \mathbf{12{,}001}$ fits.
#
# For a model that takes one minute to fit these are 301 minutes (five hours), 1,505 minutes (25 hours) and 12,001 minutes (more than eight days). The design must change: fewer folds or no repeats, a smaller or random search, successive halving, a faster surrogate model for the search, parallel execution, or a single validation split instead of cross-validation.
#
# **Solution 5.3 — ROC and AUC by hand.** Sorted by decreasing score, the examples are $0.9^{+}, 0.7^{-}, 0.6^{+}, 0.4^{+}, 0.4^{-}, 0.2^{-}, 0.1^{-}$, with $n_+ = 3$ and $n_- = 4$.
#
# (a) Lowering the threshold past each block of scores, the curve moves up by $1/3$ for each positive and right by $1/4$ for each negative; the two tied examples at 0.4 are passed together, a diagonal step. The points $(\text{FPR}, \text{TPR})$ are
# $$
# (0, 0),\ (0, \tfrac13),\ (\tfrac14, \tfrac13),\ (\tfrac14, \tfrac23),\ (\tfrac12, 1),\ (\tfrac34, 1),\ (1, 1).
# $$
#
# (b) Trapezoid rule: the vertical steps have zero width; the horizontal step from $(0, \tfrac13)$ to $(\tfrac14, \tfrac13)$ contributes $\tfrac14\cdot\tfrac13 = \tfrac1{12}$; the diagonal step from $(\tfrac14, \tfrac23)$ to $(\tfrac12, 1)$ contributes $\tfrac14\cdot\tfrac{(2/3 + 1)}{2} = \tfrac{5}{24}$; the last two steps contribute $\tfrac14 + \tfrac14 = \tfrac12$. The total is $\tfrac{2}{24} + \tfrac{5}{24} + \tfrac{12}{24} = \tfrac{19}{24} = \mathbf{0.7917}$. Counting pairs: the positive 0.9 beats all 4 negatives; the positive 0.6 beats 3 (0.4, 0.2, 0.1) and loses to 0.7; the positive 0.4 beats 2 (0.2, 0.1), loses to 0.7 and ties with the other 0.4, which counts $\tfrac12$. The total is $4 + 3 + 2.5 = 9.5$ pairs of 12, and $9.5/12 = \tfrac{19}{24}$: **the two computations agree**, as Proposition 5.1 says.
#
# (c) Predicting positive when the score is at least $t$:
#
# | $t$ | TP | FP | precision | recall | $F_1$ |
# |---|---|---|---|---|---|
# | 0.9 | 1 | 0 | 1 | 1/3 | 0.500 |
# | 0.7 | 1 | 1 | 1/2 | 1/3 | 0.400 |
# | 0.6 | 2 | 1 | 2/3 | 2/3 | 0.667 |
# | 0.4 | 3 | 2 | 3/5 | 1 | **0.750** |
# | 0.2 | 3 | 3 | 1/2 | 1 | 0.667 |
# | 0.1 | 3 | 4 | 3/7 | 1 | 0.600 |
#
# The $F_1$ score is maximal at $t = 0.4$, with $F_1 = 0.75$ (precision 0.6, recall 1). Note that the tied scores force us to flag both examples at 0.4 or neither.
#
# **Solution 5.4 — The cost-optimal threshold.**
#
# (a) Predicting positive costs, in expectation, $(1 - \hat p)\,c_{FP}$ (we are wrong when $y = 0$); predicting negative costs $\hat p\,c_{FN}$. We predict positive when $(1-\hat p)\,c_{FP} \le \hat p\,c_{FN}$, that is $c_{FP} \le \hat p\,(c_{FP} + c_{FN})$, which is $\hat p \ge t^\ast = c_{FP}/(c_{FP} + c_{FN})$.
#
# (b) $t^\ast = 5/(5 + 200) = \mathbf{0.0244}$: flag a transaction as soon as the estimated probability of fraud exceeds 2.4%.
#
# (c) Of 10,000 transactions, 50 are fraudulent and 9,950 are legitimate. TPR 0.90 gives $TP = 45$, $FN = 5$; FPR 0.02 gives $FP = 199$, $TN = 9{,}751$. Precision $= 45/(45 + 199) = \mathbf{0.184}$. The cost is $200 \cdot 5 + 5 \cdot 199 = 1{,}995$, that is **0.1995 per transaction**. "Flag nothing" costs $200 \cdot 50 = 10{,}000$ (1.0 per transaction) and "flag everything" costs $5 \cdot 9{,}950 = 49{,}750$ (4.975 per transaction). The detector cuts the cost by a factor of five although only 18% of its alarms are real: a low precision is perfectly acceptable when a miss costs forty times a false alarm.
#
# (d) It does not change: $t^\ast$ depends only on the **ratio** $c_{FN}/c_{FP}$, which here stays at 40. Doubling both costs doubles the total cost but leaves the optimal decision unchanged.
#
# **Solution 5.5 — Leave-one-out for least squares without refitting.** Write $\mathbf{A} = \mathbf{X}^\top\mathbf{X}$, so that $\hat{\boldsymbol\beta} = \mathbf{A}^{-1}\mathbf{X}^\top\mathbf{y}$ and $h_{ii} = \mathbf{x}_i^\top\mathbf{A}^{-1}\mathbf{x}_i$.
#
# (a) Without example $i$, $\mathbf{X}_{(i)}^\top\mathbf{X}_{(i)} = \mathbf{A} - \mathbf{x}_i\mathbf{x}_i^\top$ and $\mathbf{X}_{(i)}^\top\mathbf{y}_{(i)} = \mathbf{X}^\top\mathbf{y} - \mathbf{x}_i y_i$. By the Sherman–Morrison formula, $(\mathbf{A} - \mathbf{x}_i\mathbf{x}_i^\top)^{-1} = \mathbf{A}^{-1} + \dfrac{\mathbf{A}^{-1}\mathbf{x}_i\mathbf{x}_i^\top\mathbf{A}^{-1}}{1 - h_{ii}}$. Therefore
# $$
# \hat{\boldsymbol\beta}_{(i)} = \Big(\mathbf{A}^{-1} + \frac{\mathbf{A}^{-1}\mathbf{x}_i\mathbf{x}_i^\top\mathbf{A}^{-1}}{1 - h_{ii}}\Big)\big(\mathbf{X}^\top\mathbf{y} - \mathbf{x}_i y_i\big)
# = \hat{\boldsymbol\beta} - \mathbf{A}^{-1}\mathbf{x}_i y_i + \frac{\mathbf{A}^{-1}\mathbf{x}_i\,\hat y_i}{1 - h_{ii}} - \frac{\mathbf{A}^{-1}\mathbf{x}_i\,h_{ii}\,y_i}{1 - h_{ii}},
# $$
# using $\mathbf{x}_i^\top\mathbf{A}^{-1}\mathbf{X}^\top\mathbf{y} = \mathbf{x}_i^\top\hat{\boldsymbol\beta} = \hat y_i$ and $\mathbf{x}_i^\top\mathbf{A}^{-1}\mathbf{x}_i = h_{ii}$. Collecting the terms in $y_i$: $-y_i\big(1 + \tfrac{h_{ii}}{1 - h_{ii}}\big) = -\tfrac{y_i}{1 - h_{ii}}$, so
# $$
# \hat{\boldsymbol\beta}_{(i)} = \hat{\boldsymbol\beta} - \mathbf{A}^{-1}\mathbf{x}_i\,\frac{y_i - \hat y_i}{1 - h_{ii}} = \hat{\boldsymbol\beta} - \mathbf{A}^{-1}\mathbf{x}_i\,\frac{e_i}{1 - h_{ii}}.
# $$
# The prediction for example $i$ from the model that did not see it is $\mathbf{x}_i^\top\hat{\boldsymbol\beta}_{(i)} = \hat y_i - h_{ii}\,\dfrac{e_i}{1 - h_{ii}}$, and the leave-one-out residual is
# $$
# y_i - \mathbf{x}_i^\top\hat{\boldsymbol\beta}_{(i)} = e_i + \frac{h_{ii}\,e_i}{1 - h_{ii}} = \frac{e_i}{1 - h_{ii}}. \qquad\square
# $$
#
# (b) The leave-one-out mean squared error is $\dfrac{1}{n}\sum_{i=1}^n \Big(\dfrac{e_i}{1 - h_{ii}}\Big)^2$ (the PRESS statistic divided by $n$): it needs the residuals and the diagonal of the hat matrix of **one** fit on all the data, instead of $n$ fits. (The same trick works for every *linear smoother*, that is for every method whose fitted values are $\hat{\mathbf{y}} = \mathbf{H}\mathbf{y}$ for a matrix $\mathbf{H}$ that does not depend on $\mathbf{y}$, including ridge regression.)
#
# (c) The leverages satisfy $0 \le h_{ii} \le 1$ and $\sum_i h_{ii} = d$. An example with $h_{ii}$ close to 1 is far from the others in the input space: the fit passes almost through it, so its ordinary residual $e_i$ is small, but without it the model has nothing to extrapolate from, and the leave-one-out residual $e_i/(1 - h_{ii})$ can be large. High-leverage examples are exactly where the training residuals are most misleading about the prediction error.
#
# ### Python exercises

# %%
def solution_5_6():
    from sklearn.datasets import load_breast_cancer
    from sklearn.model_selection import cross_val_score
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    def stratified_kfold_splits(y, K, seed):
        """Shuffle the indices of each class and deal them out to the K folds in turn."""
        rng = np.random.default_rng(seed)
        folds = [[] for _ in range(K)]
        for cls in np.unique(y):
            idx = rng.permutation(np.flatnonzero(y == cls))
            for j, chunk in enumerate(np.array_split(idx, K)):
                folds[j].extend(chunk.tolist())
        folds = [np.array(sorted(f)) for f in folds]
        return [(np.setdiff1d(np.arange(len(y)), held), held) for held in folds]

    def shuffled_kfold_splits(n, K, seed):
        folds = np.array_split(np.random.default_rng(seed).permutation(n), K)
        return [(np.setdiff1d(np.arange(n), held), held) for held in folds]

    X, y = load_breast_cancer(return_X_y=True)
    y = 1 - y                                               # 1 = malignant
    rng = np.random.default_rng(SEED)
    keep = np.r_[np.flatnonzero(y == 0), rng.choice(np.flatnonzero(y == 1), size=20, replace=False)]
    Xs, ys = X[keep], y[keep]
    print(f"imbalanced data set: {len(ys)} patients, {int(ys.sum())} malignant ({ys.mean():.3f})")

    # (b) the class counts in each fold differ by at most one from the ideal proportion
    worst = 0
    for seed in range(50):
        for _, held in stratified_kfold_splits(ys, 5, seed):
            for cls in (0, 1):
                ideal = np.mean(ys == cls) * len(held)
                worst = max(worst, abs(np.sum(ys[held] == cls) - ideal))
    print(f"largest deviation from the ideal class count in a fold, over 50 seeds: {worst:.2f} examples")

    # (c) plain shuffled folds against stratified folds
    model = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5))
    out = {}
    for name, make in {"shuffled": lambda s: shuffled_kfold_splits(len(ys), 5, s),
                       "stratified": lambda s: stratified_kfold_splits(ys, 5, s)}.items():
        acc, min_pos = [], []
        for seed in range(50):
            splits = make(seed)
            acc.append(cross_val_score(model, Xs, ys, cv=splits).mean())
            min_pos.append(min(int(ys[held].sum()) for _, held in splits))
        out[name] = {"mean accuracy": np.mean(acc), "sd across seeds": np.std(acc, ddof=1),
                     "fewest malignant in a fold": int(np.min(min_pos)), "mean of that minimum": np.mean(min_pos)}
    table = pd.DataFrame(out).T.astype({"fewest malignant in a fold": int})
    print(table.round(4).to_string())


solution_5_6()

# %% [markdown]
# **(b)** In all 50 stratified 5-fold splits (250 folds) the number of examples of each class in a fold is within 0.03 of the ideal proportion. With 20 malignant examples and 5 folds every fold receives exactly 4 of them, and the 357 benign ones are dealt out as 72, 72, 71, 71, 71, so the deviation from the ideal count is only due to the fact that the folds themselves have 75 or 76 examples.
#
# **(c)** Stratification does **not** change the accuracy estimate: the mean accuracy is 0.978 for shuffled folds and 0.979 for stratified folds, and the standard deviation across seeds is 0.0022 against 0.0026, a difference that 50 seeds cannot resolve. What it changes is the **composition of the folds**. With shuffled folds there is, over the 50 seeds, at least one split in which a fold contains no malignant tumor at all (the smallest number found is 0), and the smallest fold contains on average 1.86 malignant examples; with stratified folds the smallest fold always contains 4. On a data set with 5% positives the accuracy hides the problem, because it is dominated by the benign class, but any metric that is computed *per fold* and involves the positive class (recall, precision, AUC) is undefined for a fold without positives and extremely noisy for a fold with one or two. Stratification costs nothing and removes the problem, which is why it is the default for classification in scikit-learn.

# %%
def solution_5_7():
    from sklearn.datasets import load_breast_cancer
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import KFold, cross_val_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    X, y = load_breast_cancer(return_X_y=True)
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    Ks = [2, 5, 10, 20]
    rng = np.random.default_rng(SEED)
    rows = []
    for rep in range(100):
        perm = rng.permutation(len(y))
        s, t = perm[:100], perm[100:]
        fitted = model.fit(X[s], y[s])
        row = {"test": fitted.score(X[t], y[t])}
        for K in Ks:
            row[f"cv{K}"] = cross_val_score(model, X[s], y[s], cv=KFold(K, shuffle=True, random_state=rep)).mean()
        rows.append(row)
    runs = pd.DataFrame(rows)
    table = pd.DataFrame({"K": Ks, "training size": [100 - 100 // K for K in Ks],
                          "bias (CV - test)": [(runs[f"cv{K}"] - runs["test"]).mean() for K in Ks],
                          "sd of (CV - test)": [(runs[f"cv{K}"] - runs["test"]).std() for K in Ks]})
    print(f"mean accuracy of the model fitted on 100 patients: {runs['test'].mean():.4f}")
    print(table.round(4).to_string(index=False))

    lc = {}
    for m in (25, 50, 75, 100, 200):
        accs = []
        for _ in range(100):
            perm = rng.permutation(len(y))
            accs.append(model.fit(X[perm[:m]], y[perm[:m]]).score(X[perm[m:]], y[perm[m:]]))
        lc[m] = np.mean(accs)
    print("learning curve of the logistic regression (mean accuracy by training size):", ", ".join(f"{m}: {v:.4f}" for m, v in lc.items()))


solution_5_7()

# %% [markdown]
# The model fitted on 100 patients has a mean accuracy of 0.9651 on the other 469. The CV estimates are again slightly pessimistic, but the bias is **much smaller** than for the 3-NN on Digits of Section 5.3.2: 1.04 points for $K = 2$, 0.37 for $K = 5$, 0.21 for $K = 10$ and 0.19 for $K = 20$, against 11, 3, 1.4 and 0.8 points. The standard deviation of $\mathrm{CV}_K - $ test accuracy is 0.028, 0.026, 0.025 and 0.024: it hardly depends on $K$, and it is smaller than the 0.042 of Digits (accuracies close to 1 leave less room for variation).
#
# The reason is the **learning curve** (last line of the output). The accuracy of the logistic regression grows from 0.9535 with 50 training patients to 0.9647 with 100: halving the training set costs 1.1 points, which is the bias that we measure for $K = 2$ (1.04). For the larger values of $K$ the training size is 80, 90 and 95 and the curve between 75 and 100 patients is almost flat (0.9615 and 0.9647), which accounts for biases of a few tenths of a point. A linear model with 30 features is already close to its best on 100 patients of this easy problem, while a 10-class nearest-neighbor classifier with 100 images is still far from it. The lesson is that the choice of $K$ should be made by looking at the learning curve of **the model at hand**: for a model that saturates early, $K = 5$ is as good as $K = 20$; for a data-hungry model, larger $K$ is worth its cost.

# %%
def solution_5_8():
    from sklearn.base import clone
    from sklearn.datasets import load_breast_cancer
    from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    X, y = load_breast_cancer(return_X_y=True)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=0, stratify=y)     # a fresh split
    pipe = Pipeline([("scale", StandardScaler()), ("knn", KNeighborsClassifier())])
    grid = {"knn__n_neighbors": list(range(1, 31, 2)), "knn__weights": ["uniform", "distance"], "knn__p": [1, 2]}
    gs = GridSearchCV(pipe, grid, cv=StratifiedKFold(5, shuffle=True, random_state=SEED)).fit(X_tr, y_tr)
    cv_scores = np.array(gs.cv_results_["mean_test_score"])
    test_scores = np.array([clone(pipe).set_params(**p).fit(X_tr, y_tr).score(X_te, y_te) for p in gs.cv_results_["params"]])
    print(f"{len(cv_scores)} configurations; CV accuracy ranges from {cv_scores.min():.3f} to {cv_scores.max():.3f}, "
          f"test accuracy from {test_scores.min():.3f} to {test_scores.max():.3f}")

    rng = np.random.default_rng(SEED)
    budgets = [2, 4, 8, 15, 30, 60]
    rows = []
    for B in budgets:
        picked_cv, picked_test = [], []
        for _ in range(500):
            idx = rng.choice(len(cv_scores), size=B, replace=False)
            best = idx[np.argmax(cv_scores[idx])]
            picked_cv.append(cv_scores[best]); picked_test.append(test_scores[best])
        rows.append({"budget B": B, "CV accuracy of the selected": np.mean(picked_cv), "test accuracy of the selected": np.mean(picked_test)})
    table = pd.DataFrame(rows)
    table["optimism"] = table["CV accuracy of the selected"] - table["test accuracy of the selected"]
    print(table.round(4).to_string(index=False))

    fig, ax = plt.subplots(figsize=(6.6, 4.2))
    ax.plot(table["budget B"], table["CV accuracy of the selected"], color=VERMILION, marker="o", linewidth=2, label="CV accuracy of the selected configuration")
    ax.plot(table["budget B"], table["test accuracy of the selected"], color=BLUE, marker="s", linestyle="--", linewidth=2, label="test accuracy of the selected configuration")
    ax.set_xscale("log")
    ax.set_xticks(budgets, labels=[str(b) for b in budgets])
    ax.minorticks_off()
    ax.set(xlabel="budget $B$ (configurations evaluated)", ylabel="accuracy", title="Random search on the $k$-NN grid")
    ax.legend(frameon=False, fontsize=9.5)
    fig.tight_layout()
    plt.show()


solution_5_8()

# %% [markdown]
# The 60 configurations are all reasonable: their CV accuracies range from 0.948 to 0.972 and their test accuracies from 0.944 to 0.958, and the test set has 143 patients, so one patient is 0.7 points. The table and the figure show what a random search with budget $B$ obtains. Most of the gain comes from the first evaluations: the test accuracy of the selected configuration rises from 0.9526 at $B = 2$ to 0.9554 at $B = 8$ and to 0.9566 at $B = 15$, and then only to 0.9580 at $B = 60$. From $B = 15$ to $B = 60$ the gain is 0.0014, about **one fifth of one patient**, while the cost is four times larger: the search stops paying at a budget of about 8 to 15 configurations, that is, 13% to 25% of the grid. This is the argument of Bergstra and Bengio (2012) in miniature: when many configurations are almost equivalent, a few random draws are almost as good as the full grid.
#
# The difference between the two curves is the optimism of the selection. It is 1.1 points at $B = 2$, 1.4 points from $B = 8$ on, and **0.0139 at $B = 60$**: the CV accuracy of the winner of the whole grid, 0.9719, is 1.4 points higher than the accuracy that the same configuration achieves on new patients. Unlike the coin-flip experiment of Exercise 5.9, the optimism does not keep growing with the number of candidates, because the configurations are not independent: neighboring values of $k$, or the same $k$ with the two distances, give nearly the same predictions and nearly the same scores, so evaluating 60 of them is like evaluating a handful of really different ones. This is why, with real hyperparameter grids, the optimism is moderate; and it is why the final number to report is the one measured on the test set and not the best CV score.

# %%
def solution_5_9():
    from sklearn.datasets import load_breast_cancer
    from sklearn.model_selection import KFold, cross_val_score
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    X, _ = load_breast_cancer(return_X_y=True)
    rng = np.random.default_rng(SEED)

    def best_cv_optimism(n, ms, m_max, n_rep=40):
        """Mean over repetitions of (best CV accuracy among the first m candidates) - 0.5, for each m in ms."""
        out = {m: [] for m in ms}
        for rep in range(n_rep):
            idx = rng.choice(len(X), size=n, replace=False)
            y_coin = rng.integers(0, 2, size=n)                                # labels unrelated to the features
            scores = []
            for _ in range(m_max):
                cols = rng.choice(X.shape[1], size=5, replace=False)
                model = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5))
                scores.append(cross_val_score(model, X[idx][:, cols], y_coin, cv=KFold(5, shuffle=True, random_state=rep)).mean())
            for m in ms:
                out[m].append(max(scores[:m]) - 0.5)
        return {m: np.mean(v) for m, v in out.items()}

    ms = [1, 4, 16, 64]
    res_m = best_cv_optimism(60, ms, 64)
    print("(a) n = 60")
    print(pd.DataFrame({"m": ms, "mean optimism": [res_m[m] for m in ms], "bound sqrt(ln m/(2n))": [np.sqrt(np.log(m) / 120) for m in ms]}).round(4).to_string(index=False))
    ns = [30, 60, 120, 240]
    res_n = {n: best_cv_optimism(n, [16], 16)[16] for n in ns}
    print("(b) m = 16")
    print(pd.DataFrame({"n": ns, "mean optimism": [res_n[n] for n in ns], "bound sqrt(ln m/(2n))": [np.sqrt(np.log(16) / (2 * n)) for n in ns]}).round(4).to_string(index=False))


solution_5_9()

# %% [markdown]
# **(a)** For $n = 60$ the mean optimism (best CV accuracy minus the true accuracy 0.5) is 0.019 for $m = 1$, 0.062 for $m = 4$, 0.111 for $m = 16$ and 0.139 for $m = 64$. The value for $m = 1$ should be zero, because a single candidate is not selected: 0.019 is the Monte Carlo error of 40 repetitions (the standard deviation of one CV accuracy on 60 coin flips is about $0.5/\sqrt{60} = 0.065$, so the mean of 40 has an error of about 0.01). **(b)** For $m = 16$ the optimism is 0.124, 0.108, 0.091 and 0.065 for $n = 30, 60, 120, 240$; the value 0.108 at $n = 60$ differs from the 0.111 of part (a) for the same reason, since the two runs use different random draws.
#
# **(c)** The bound $\sqrt{\ln m/(2n)}$ is 0, 0.108, 0.152 and 0.186 for the $m$ of part (a), and 0.215, 0.152, 0.108 and 0.076 for the $n$ of part (b): the measured optimism is **below the bound in every row**, as it must be. The qualitative shape is the predicted one: the optimism increases with the number of candidates, with diminishing increments (it grows by 0.049 from $m = 4$ to $m = 16$ but only by 0.028 from $m = 16$ to $m = 64$, as a function of $\ln m$ should), and it decreases when $n$ grows. The quantitative rate is not reproduced exactly: multiplying $n$ by 8 divides the bound by $\sqrt 8 = 2.8$, but the measured optimism only by 1.9, so the ratio of the measurement to the bound goes from 0.58 at $n = 30$ to 0.86 at $n = 240$. Two cautions are in order. The bound is derived for the error on a single validation set of $n$ examples, while here the estimate is a 5-fold CV accuracy on the same $n$ examples, so the comparison is a heuristic one; and it is a worst-case guarantee for any $m$ candidates, not an asymptotic equality, while our candidates share features and are therefore correlated. The practical message is the one of Section 5.2.3: with few examples, tuning a handful of candidates is enough to produce a CV accuracy that is more than **10 points** above the truth on labels that contain no signal at all.

# %%
def solution_5_10():
    from sklearn.datasets import load_breast_cancer
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    X, y = load_breast_cancer(return_X_y=True)
    y = 1 - y                                                 # 1 = malignant
    ts = np.linspace(0.005, 0.995, 199)
    ratios = [1, 5, 10, 50]

    def mean_cost(y_true, p, t, c_fn):
        flagged = p >= t
        return (np.sum(flagged & (y_true == 0)) + c_fn * np.sum(~flagged & (y_true == 1))) / len(y_true)

    records = []
    for split in range(50):
        X1, X2, y1, y2 = train_test_split(X, y, test_size=0.3, random_state=split, stratify=y)
        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
        oof = cross_val_predict(model, X1, y1, cv=StratifiedKFold(10, shuffle=True, random_state=split), method="predict_proba")[:, 1]
        p_test = model.fit(X1, y1).predict_proba(X2)[:, 1]
        for c_fn in ratios:
            t_data = ts[np.argmin([mean_cost(y1, oof, t, c_fn) for t in ts])]
            t_star = 1 / (1 + c_fn)
            records.append({"ratio": c_fn, "t_data": t_data, "t_star": t_star,
                            "cost 0.5": mean_cost(y2, p_test, 0.5, c_fn),
                            "cost theory": mean_cost(y2, p_test, t_star, c_fn),
                            "cost out-of-fold": mean_cost(y2, p_test, t_data, c_fn)})
    df = pd.DataFrame(records)
    summary = df.groupby("ratio").agg(**{"t* (theory)": ("t_star", "first"), "mean OOF threshold": ("t_data", "mean"), "sd OOF threshold": ("t_data", "std"),
                                          "cost, t = 0.5": ("cost 0.5", "mean"), "sd (0.5)": ("cost 0.5", "std"),
                                          "cost, t*": ("cost theory", "mean"), "sd (t*)": ("cost theory", "std"),
                                          "cost, OOF": ("cost out-of-fold", "mean"), "sd (OOF)": ("cost out-of-fold", "std")})
    print(summary.round(3).to_string())


solution_5_10()

# %% [markdown]
# The table gives, for each ratio $c_{FN}/c_{FP}$, the theoretical threshold $t^\ast = 1/(1 + c_{FN}/c_{FP})$, the mean and standard deviation of the threshold chosen from the out-of-fold scores, and the mean cost per patient (with its standard deviation over the 50 splits) of the three rules on the test part.
#
# For $c_{FN}/c_{FP} = 1$ the three rules coincide in practice ($t^\ast = 0.5$ is the conventional threshold, and the data-driven rule is 0.003 worse, the price of estimating a threshold that is already known). For a ratio of 5 the theory and the out-of-fold rule are equivalent (0.092 and 0.090) and both are a little better than 0.5 (0.101), a difference smaller than the spread across splits. As the ratio grows the conventional threshold becomes costly and the **theory threshold is the best rule**: at ratio 10 the costs are 0.196 for $t = 0.5$, 0.156 for the out-of-fold optimum and 0.136 for $t^\ast$; at ratio 50 they are 0.954, 0.331 and 0.256, so that keeping $t = 0.5$ costs 3.7 times as much as using $t^\ast$.
#
# The out-of-fold threshold is **highly variable**: its standard deviation is 0.074, 0.110 and 0.126 for the ratios 1, 5 and 10, as large as the threshold itself at ratio 10 (mean 0.162, against $t^\ast = 0.091$). The reason is visible in Figure 5.11(b): the cost curve of the logistic regression is nearly flat over a wide range of thresholds, with steps of one patient, so the minimum of a noisy curve can fall anywhere on the plateau, and the cost on new patients depends on where it fell (the standard deviation of the cost of this rule is 0.070 at ratio 10 and 0.225 at ratio 50, against 0.055 and 0.144 for $t^\ast$). The theory threshold has no such noise, but it is valid only if the scores are calibrated probabilities, which is the case for the logistic regression of this data set (Figure 5.11(a)); for a classifier with poorly calibrated scores, such as a $k$-NN with few neighbors or a decision tree, the threshold would have to be chosen from the data, after calibrating the scores, preferably with a smoother criterion than the minimum of a staircase.

# %% [markdown]
# ## C.6 Chapter 6
#
# ### Manual exercises
#
# **Solution 6.1 — Variances by hand.**
#
# (a) With rows $(1, x_i)$ for $x = -3, -1, 1, 3$: $\mathbf{X}^\top\mathbf{X} = \begin{pmatrix}4 & 0\\ 0 & 20\end{pmatrix}$ (the sum of the $x_i$ is $0$ and the sum of their squares is $9 + 1 + 1 + 9 = 20$). Then $\sigma^2(\mathbf{X}^\top\mathbf{X})^{-1} = 4\,\mathrm{diag}(\tfrac14, \tfrac1{20}) = \mathrm{diag}(1,\ 0.2)$: $\operatorname{Var}(\hat b) = 1$, $\operatorname{Var}(\hat w) = 0.2$, and the two estimators are uncorrelated because the design is centered.
#
# (b) With $\mathbf{x}_0 = (1, 2)^\top$: $h_0 = \mathbf{x}_0^\top(\mathbf{X}^\top\mathbf{X})^{-1}\mathbf{x}_0 = \tfrac14 + \tfrac{4}{20} = 0.45$. The variance of the fitted value is $\sigma^2 h_0 = \mathbf{1.8}$, and the expected squared error of a *new observation* is the noise plus that variance: $\sigma^2(1 + h_0) = 4 \cdot 1.45 = \mathbf{5.8}$ (Theorem 6.1).
#
# (c) $h_{ii} = \tfrac14 + x_i^2/20$, that is $0.7,\ 0.3,\ 0.3,\ 0.7$, and the sum is $2 = p$: the trace of the hat matrix equals the number of parameters. The two extreme points have leverage $0.7$, so they pull the line more than the central ones.
#
# (d) For $x = -3, -3, 3, 3$ we get $\sum_i(x_i - \bar x)^2 = 36$ instead of $20$ and $\operatorname{Var}(\hat w) = \sigma^2/36 = 0.111$ instead of $0.2$, a reduction of 44%. The variance of a slope is $\sigma^2/\sum_i(x_i - \bar x)^2$: *spreading the inputs to the ends of the range* is the best way to measure a slope (at the price of not being able to detect curvature, which needs points in the middle).
#
# **Solution 6.2 — Ridge by hand.**
#
# (a) $\mathbf{X}^\top\mathbf{X} = \begin{pmatrix}2&1\\1&2\end{pmatrix}$, $\mathbf{X}^\top\mathbf{y} = (3, 4)^\top$, and $(\mathbf{X}^\top\mathbf{X})^{-1} = \tfrac13\begin{pmatrix}2&-1\\-1&2\end{pmatrix}$, so $\hat{\mathbf{w}}_0 = \tfrac13(6 - 4,\ -3 + 8) = (\tfrac23, \tfrac53)$. The fitted values are $(\tfrac23, \tfrac53, \tfrac73)$, the residuals $(\tfrac13, \tfrac13, -\tfrac13)$ and $\mathrm{RSS} = \tfrac13$.
#
# (b) $\mathbf{X}^\top\mathbf{X} + \mathbf{I} = \begin{pmatrix}3&1\\1&3\end{pmatrix}$, with inverse $\tfrac18\begin{pmatrix}3&-1\\-1&3\end{pmatrix}$, so $\hat{\mathbf{w}}_1 = \tfrac18(9 - 4,\ -3 + 12) = (\tfrac58, \tfrac98)$. The fitted values are $(\tfrac58, \tfrac98, \tfrac{14}8)$, the residuals $(\tfrac38, \tfrac78, \tfrac28)$ and $\mathrm{RSS} = (9 + 49 + 4)/64 = \tfrac{31}{32} = 0.969$: the fit is worse than that of least squares ($\tfrac13$), and the squared norm of the weights has decreased from $\tfrac{29}{9} = 3.22$ to $\tfrac{53}{32} = 1.66$.
#
# (c) For $\tilde{\mathbf{X}} = (\mathbf{X}; \mathbf{I}_2)$ and $\tilde{\mathbf{y}} = (\mathbf{y}; \mathbf{0})$, $\tilde{\mathbf{X}}^\top\tilde{\mathbf{X}} = \mathbf{X}^\top\mathbf{X} + \mathbf{I}$ and $\tilde{\mathbf{X}}^\top\tilde{\mathbf{y}} = \mathbf{X}^\top\mathbf{y}$, so the normal equations of the augmented problem are those of ridge with $\lambda = 1$.
#
# (d) $\mathbf{v}_1^\top\hat{\mathbf{w}}_0 = (\tfrac23 + \tfrac53)/\sqrt2 = \tfrac{7}{3\sqrt2}$ and $\mathbf{v}_1^\top\hat{\mathbf{w}}_1 = (\tfrac58 + \tfrac98)/\sqrt2 = \tfrac{7}{4\sqrt2}$: the ratio is $\tfrac34 = \tfrac{3}{3 + 1} = \sigma_1^2/(\sigma_1^2 + \lambda)$. Along $\mathbf{v}_2$: $(\tfrac23 - \tfrac53)/\sqrt2 = -\tfrac1{\sqrt2}$ and $(\tfrac58 - \tfrac98)/\sqrt2 = -\tfrac{1}{2\sqrt2}$, ratio $\tfrac12 = \tfrac{1}{1 + 1}$. The direction with the smaller singular value is shrunk more. Finally $\mathrm{df}(1) = \tfrac34 + \tfrac12 = \tfrac54$: ridge with $\lambda = 1$ has an effective $1.25$ parameters out of 2.
#
# **Solution 6.3 — Logistic regression: a Newton step, and divergence.**
#
# (a) At $(b, w) = (0, 0)$, $\mathbf{p} = (\tfrac12, \tfrac12, \tfrac12)$, so $\mathbf{p} - \mathbf{y} = (\tfrac12, -\tfrac12, -\tfrac12)$. With the rows $(1, -1), (1, 0), (1, 1)$ of $\tilde{\mathbf{X}}$, the gradient is $\tilde{\mathbf{X}}^\top(\mathbf{p} - \mathbf{y}) = (\tfrac12 - \tfrac12 - \tfrac12,\ -\tfrac12 + 0 - \tfrac12) = (-\tfrac12, -1)$. The Hessian is $\tfrac14\tilde{\mathbf{X}}^\top\tilde{\mathbf{X}} = \tfrac14\mathrm{diag}(3, 2) = \mathrm{diag}(\tfrac34, \tfrac12)$. The Newton step is $-\mathbf{H}^{-1}\mathbf{g} = (\tfrac43\cdot\tfrac12,\ 2\cdot 1) = (\tfrac23, 2)$: the model starts to say that larger $x$ means $y = 1$, with a steep slope.
#
# (b) For $x = -1, y = 0$ the signed score is $m = (2\cdot 0 - 1)(w \cdot (-1)) = w$, and for $x = 1, y = 1$ it is $m = w$: so $L(w) = 2\log(1 + e^{-w})$. Then $L'(w) = -2\sigma(-w)$ and $L''(w) = 2\sigma(w)\sigma(-w)$, and Newton's method gives
# $$
# w_{t+1} = w_t - \frac{L'(w_t)}{L''(w_t)} = w_t + \frac{1}{\sigma(w_t)} = w_t + 1 + e^{-w_t}.
# $$
# From $w_0 = 0$: $w_1 = 2$, $w_2 = 2 + 1 + e^{-2} = 3.135$, $w_3 = 4.179$, $w_4 = 5.194$, $w_5 = 6.200$. The sequence grows by slightly more than $1$ at each step: **linearly, without limit**, while the loss $2\log(1 + e^{-w}) \to 0$ like $e^{-t}$. This is Proposition 6.10 in one dimension: the data are separable (any $w > 0$ classifies both points correctly) and there is no maximum-likelihood estimate.
#
# (c) $J'(w) = -\sigma(-w) + \lambda w$ and $J''(w) = \sigma(w)\sigma(-w) + \lambda > 0$, so $J$ is strictly convex and $J'$ is strictly increasing. Since $J'(0) = -\tfrac12 < 0$ and $J'(1/\lambda) = 1 - \sigma(-1/\lambda) > 0$, $J'$ has exactly one root, in $(0, 1/\lambda)$: the minimizer exists and is unique, and it solves $\sigma(-w) = \lambda w$, that is, $1/(1 + e^{w}) = \lambda w$. For $\lambda = 0.1$ bisection gives $w^\ast \approx \mathbf{1.634}$ (check: $\sigma(-1.634) = 0.1634 = 0.1 \cdot 1.634$). The Newton step for the penalized problem is $w \leftarrow w - J'(w)/J''(w)$ and converges in a few iterations. The penalty has turned a problem without a solution into one with a finite answer, here a model that gives probability $\sigma(1.634) = 0.837$ to the correct class of each example, instead of the probability tending to $1$.
#
# **Solution 6.4 — Ridge shrinks the norm, not each coefficient.**
#
# (a) In the SVD basis $\hat{\mathbf{w}}_\lambda = \sum_j\frac{\sigma_j c_j}{\sigma_j^2 + \lambda}\mathbf{v}_j$, and since the $\mathbf{v}_j$ are orthonormal, $\lVert\hat{\mathbf{w}}_\lambda\rVert^2 = \sum_j\frac{\sigma_j^2c_j^2}{(\sigma_j^2 + \lambda)^2}$. Each term with $c_j \ne 0$ is strictly decreasing in $\lambda$, so the norm is strictly decreasing. For the residual, write $\mathbf{y} = \sum_jc_j\mathbf{u}_j + \mathbf{r}$ with $\mathbf{r}$ orthogonal to the columns of $\mathbf{U}$; then $\mathbf{y} - \mathbf{Z}\hat{\mathbf{w}}_\lambda = \sum_j(1 - f_j)c_j\mathbf{u}_j + \mathbf{r}$ with $1 - f_j = \lambda/(\sigma_j^2 + \lambda)$, so
# $$
# \mathrm{RSS}(\lambda) = \sum_j\Big(\frac{\lambda}{\sigma_j^2 + \lambda}\Big)^2c_j^2 + \lVert\mathbf{r}\rVert^2,
# $$
# and every term increases with $\lambda$. Ridge trades a worse fit for a smaller norm, and does so monotonically.
#
# (b) For the data of Exercise 6.2, $\sigma_1^2 = 3$ and $\sigma_2^2 = 1$, and the components of $\hat{\mathbf{w}}_0$ along $\mathbf{v}_1, \mathbf{v}_2$ are $\tfrac{7}{3\sqrt2}$ and $-\tfrac1{\sqrt2}$. Shrinking them by $\tfrac{3}{3 + \lambda}$ and $\tfrac{1}{1 + \lambda}$,
# $$
# w_1(\lambda) = \frac{1}{\sqrt2}\Big(\frac{7}{\sqrt2(3 + \lambda)} - \frac{1}{\sqrt2(1 + \lambda)}\Big) = \frac{7}{2(3 + \lambda)} - \frac{1}{2(1 + \lambda)}, \qquad
# w_2(\lambda) = \frac{7}{2(3 + \lambda)} + \frac{1}{2(1 + \lambda)}.
# $$
# (Checks: $w_1(0) = \tfrac23$, $w_2(0) = \tfrac53$, and $w_1(1) = \tfrac58$, $w_2(1) = \tfrac98$.) Then $w_1'(\lambda) = -\frac{7}{2(3 + \lambda)^2} + \frac{1}{2(1 + \lambda)^2}$ and $w_1'(0) = -\tfrac7{18} + \tfrac12 = \tfrac19 > 0$: the coefficient **increases** for small $\lambda$. It vanishes when $7(1 + \lambda)^2 = (3 + \lambda)^2$, that is $\sqrt7(1 + \lambda) = 3 + \lambda$, $\lambda^\ast = \frac{3 - \sqrt7}{\sqrt7 - 1} = 0.215$, where $w_1 = 0.677 > w_1(0) = 0.667$; after that $w_1$ decreases to $0$. The other coefficient, $w_2$, decreases throughout.
#
# (c) The norm of the whole vector shrinks monotonically, but a *single* coefficient is a combination of several singular directions that are shrunk at different rates, and it can move in either direction (in Figure 6.3 `s2` even changes sign). The path of a coefficient is therefore not a measure of its importance, and the sign of a coefficient at a given $\lambda$ is not a reliable indicator of the direction of the effect, particularly when features are correlated.
#
# **Solution 6.5 — The softmax model.**
#
# (a) For one example of class $y$, with the one-hot vector $y_k$ ($\sum_ky_k = 1$), $L = -\sum_ky_k\log p_k = -\sum_ky_kz_k + \log\sum_je^{z_j}$. Since $\partial\log\sum_je^{z_j}/\partial z_k = p_k$, we get $\partial L/\partial z_k = p_k - y_k$. The chain rule with $z_k = \mathbf{w}_k^\top\mathbf{x} + b_k$ gives $\nabla_{\mathbf{w}_k}L = \sum_i(p_{ik} - y_{ik})\mathbf{x}_i$ and $\partial L/\partial b_k = \sum_i(p_{ik} - y_{ik})$.
#
# (b) For $K = 2$, $p_1 = \dfrac{e^{z_1}}{e^{z_0} + e^{z_1}} = \dfrac{1}{1 + e^{-(z_1 - z_0)}} = \sigma(z_1 - z_0)$ with $z_1 - z_0 = (\mathbf{w}_1 - \mathbf{w}_0)^\top\mathbf{x} + (b_1 - b_0)$: a logistic regression with $\mathbf{w} = \mathbf{w}_1 - \mathbf{w}_0$ and $b = b_1 - b_0$. The gradients of (a) are $\nabla_{\mathbf{w}_1}L = \sum_i(p_i - y_i)\mathbf{x}_i$, exactly that of Proposition 6.9 (with $p_i = p_{i1}$, $y_i = y_{i1}$), and $\nabla_{\mathbf{w}_0}L = -\nabla_{\mathbf{w}_1}L$ because $p_{i0} - y_{i0} = -(p_{i1} - y_{i1})$. The two gradients add up to zero, which is the infinitesimal form of the invariance of (c).
#
# (c) With $\mathbf{w}_k + \mathbf{c}$ in place of $\mathbf{w}_k$ every score changes to $z_{k} + \mathbf{c}^\top\mathbf{x}$, and $e^{z_k + \mathbf{c}^\top\mathbf{x}}/\sum_je^{z_j + \mathbf{c}^\top\mathbf{x}} = e^{z_k}/\sum_je^{z_j}$: the probabilities, and hence the loss $L$, do not change. Now let $\bar{\mathbf{w}} = \frac1K\sum_k\mathbf{w}_k$ and replace each $\mathbf{w}_k$ by $\mathbf{w}_k - \bar{\mathbf{w}}$. The loss $L$ is unchanged, and since $\sum_k\lVert\mathbf{w}_k - \bar{\mathbf{w}}\rVert^2 = \sum_k\lVert\mathbf{w}_k\rVert^2 - K\lVert\bar{\mathbf{w}}\rVert^2$, the penalty decreases strictly unless $\bar{\mathbf{w}} = \mathbf{0}$. A minimizer for which $\bar{\mathbf{w}} \ne \mathbf{0}$ could be improved, so every minimizer has $\sum_k\mathbf{w}_k = \mathbf{0}$. The intercepts are not penalized and are not constrained: the same shift would apply to them with no change in the penalty.

# %% [markdown]
# ### Python exercises

# %%
def solution_6_6():
    from sklearn.datasets import load_diabetes
    from sklearn.linear_model import LinearRegression, RidgeCV
    from sklearn.model_selection import train_test_split
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from scipy import stats

    X, y = load_diabetes(return_X_y=True)
    n_test = 111
    for n_train in [331, 60]:
        d, ols_mse, ridge_mse, alphas = [], [], [], []
        for r in range(100):
            Xa, Xb, ya, yb = train_test_split(X, y, train_size=n_train, test_size=n_test, random_state=r)
            ols = make_pipeline(StandardScaler(), LinearRegression()).fit(Xa, ya)
            ridge = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 4, 61))).fit(Xa, ya)
            e_ols, e_ridge = np.mean((yb - ols.predict(Xb)) ** 2), np.mean((yb - ridge.predict(Xb)) ** 2)
            ols_mse.append(e_ols); ridge_mse.append(e_ridge); d.append(e_ols - e_ridge); alphas.append(ridge[-1].alpha_)
        d = np.array(d)
        t = d.mean() / np.sqrt((1 / len(d) + n_test / n_train) * d.var(ddof=1))
        t_naive = d.mean() / np.sqrt(d.var(ddof=1) / len(d))
        p_corr = 2 * stats.t.sf(abs(t), df=len(d) - 1)
        print(f"n_train = {n_train}, n_test = {n_test}:  mean test MSE  least squares {np.mean(ols_mse):.1f}, ridge {np.mean(ridge_mse):.1f};  "
              f"mean difference (OLS - ridge) {d.mean():.1f};  ridge better in {int((d > 0).sum())}/100;  median alpha {np.median(alphas):.1f}")
        print(f"      naive t = {t_naive:.2f} (p = {2 * stats.t.sf(abs(t_naive), df=len(d) - 1):.4f});  corrected t = {t:.2f} (p = {p_corr:.3f})")


solution_6_6()

# %% [markdown]
# **(a)** With 331 training patients, least squares has a mean test MSE of 3024.0 and ridge 3032.1: ridge is slightly *worse* by 8.1 on average and better in 52 of the 100 splits. The naive paired $t$-test, which treats the 100 splits as independent, gives $t = -2.88$ ($p = 0.005$) and would declare ridge *significantly worse*, a false alarm: the splits share patients and the differences are not independent (Section 5.5.2). **(b)** The corrected resampled test gives $t = -0.49$ ($p = 0.63$): there is no evidence of any difference. This is the picture of Section 6.3.4: with $n = 331$ and $p = 10$ there is little for ridge to gain.
#
# **(c)** With 60 training patients the picture changes: least squares has a test MSE of 3672.3 and ridge 3411.0, a mean gain of 261.3 (7%), and ridge is better in 84 of the 100 splits (the median penalty chosen is $\alpha = 15.8$). Ridge lowers the variance of the estimator, which matters when $n$ is small, as in Section 6.3.4. The naive test is wildly confident ($t = 5.5$) but the *corrected* test is not: $t = 0.40$, $p = 0.69$. With a data set of only 442 patients the splits overlap heavily and the gain varies a lot from split to split, and the correction (which inflates the variance by $1/J + n_{\text{test}}/n_{\text{train}} = 1.86$) is conservative in this setting. The honest conclusion is that ridge was better in most of the splits, and that this data set is too small to turn the observation into a statistically significant statement; a new sample of patients would be needed for that.

# %%
def solution_6_7():
    from sklearn.datasets import load_diabetes
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler

    X, y = load_diabetes(return_X_y=True)
    Xtr, _, ytr, _ = train_test_split(X, y, test_size=0.25, random_state=SEED)
    Z = StandardScaler().fit_transform(Xtr)

    def ridge_svd(Z, y, lam):
        xm, ym = Z.mean(axis=0), y.mean()
        U, s, Vt = np.linalg.svd(Z - xm, full_matrices=False)
        w = Vt.T @ ((s / (s ** 2 + lam)) * (U.T @ (y - ym)))
        return ym - xm @ w, w

    def ridge_aug(Z, y, lam):
        xm, ym = Z.mean(axis=0), y.mean()
        d = Z.shape[1]
        A = np.vstack([Z - xm, np.sqrt(lam) * np.eye(d)])
        w = np.linalg.lstsq(A, np.r_[y - ym, np.zeros(d)], rcond=None)[0]
        return ym - xm @ w, w

    def ridge_normal(Z, y, lam):
        xm, ym = Z.mean(axis=0), y.mean()
        Zc = Z - xm
        w = np.linalg.solve(Zc.T @ Zc + lam * np.eye(Z.shape[1]), Zc.T @ (y - ym))
        return ym - xm @ w, w

    ref = Ridge(alpha=10.0).fit(Z, ytr)
    print("(a) maximum difference from scikit-learn's Ridge(alpha=10):")
    for name, f in [("SVD", ridge_svd), ("augmented", ridge_aug), ("normal equations", ridge_normal)]:
        b, w = f(Z, ytr, 10.0)
        print(f"    {name:<17} weights {np.abs(w - ref.coef_).max():.1e}   intercept {abs(b - ref.intercept_):.1e}")

    # (b), (c): df and GCV from one SVD
    lams = np.logspace(-2, 4, 61)
    n = len(ytr)
    U, s, _ = np.linalg.svd(Z - Z.mean(axis=0), full_matrices=False)
    uy = U.T @ (ytr - ytr.mean())
    rss_resid = np.sum((ytr - ytr.mean()) ** 2) - np.sum(uy ** 2)       # part of y orthogonal to the columns of U
    df = np.array([np.sum(s ** 2 / (s ** 2 + l)) for l in lams])
    rss = np.array([np.sum(((l / (s ** 2 + l)) * uy) ** 2) + rss_resid for l in lams])
    gcv = n * rss / (n - 1 - df) ** 2                                   # the trace of the whole smoother is 1 + df (the intercept)
    # leave-one-out curve of Proposition 6.8, for comparison
    h = lambda l: 1 / n + (U ** 2) @ (s ** 2 / (s ** 2 + l))
    loo = np.array([np.mean(((ytr - ytr.mean() - U @ ((s ** 2 / (s ** 2 + l)) * uy)) / (1 - h(l))) ** 2) for l in lams])
    print(f"(b) df(lambda): 10 at lambda = 0.01, {np.interp(np.log10(10), np.log10(lams), df):.2f} at 10, {np.interp(np.log10(1000), np.log10(lams), df):.2f} at 1000, {df[-1]:.2f} at 10^4")
    print(f"(c) minimizer of GCV: lambda = {lams[gcv.argmin()]:.2f};  minimizer of LOO: lambda = {lams[loo.argmin()]:.2f};  "
          f"largest relative difference between GCV and LOO on the grid: {np.max(np.abs(gcv / loo - 1)):.4f}")

    fig, axes = plt.subplots(1, 2, figsize=(10.6, 3.9))
    axes[0].semilogx(lams, df, color=BLUE, lw=2)
    axes[0].set(xlabel=r"$\lambda$", ylabel=r"$\mathrm{df}(\lambda)$", title="(b) Effective degrees of freedom")
    axes[1].semilogx(lams, loo, color=VERMILION, lw=2, label="leave-one-out")
    axes[1].semilogx(lams, gcv, color=GREEN, lw=2, ls="--", label="GCV")
    axes[1].set(xlabel=r"$\lambda$", ylabel="estimated prediction error", title="(c) GCV against LOO")
    axes[1].set(ylim=(3080, 3400), xlim=(lams[0], 1e3))
    axes[1].legend(frameon=False)
    fig.tight_layout()
    plt.show()

    # (d) the badly conditioned design of Section 6.2.3, tiny penalty, no intercept
    x_grid = np.linspace(0, 1, 50)
    V = np.vander(x_grid, 10, increasing=True)
    w_true = np.ones(10)
    y_exact = V @ w_true
    lam_d = 1e-10
    U9, s9, Vt9 = np.linalg.svd(V, full_matrices=False)
    w_ref = Vt9.T @ ((s9 / (s9 ** 2 + lam_d)) * (U9.T @ y_exact))
    w_a = np.linalg.lstsq(np.vstack([V, np.sqrt(lam_d) * np.eye(10)]), np.r_[y_exact, np.zeros(10)], rcond=None)[0]
    w_n = np.linalg.solve(V.T @ V + lam_d * np.eye(10), V.T @ y_exact)
    rel = lambda w: np.linalg.norm(w - w_ref) / np.linalg.norm(w_ref)
    print(f"(d) degree 9, lambda = {lam_d:g}, kappa(X) = {np.linalg.cond(V):.1e}: relative difference from the SVD solution: "
          f"augmented {rel(w_a):.1e}, normal equations {rel(w_n):.1e}")


solution_6_7()

# %% [markdown]
# **(a)** The three implementations agree with scikit-learn's `Ridge(alpha=10)` to $10^{-12}$ or better: on a well-conditioned design (the standardized Diabetes data) the choice of algorithm is a matter of cost, not of accuracy. **(b)** The effective degrees of freedom decrease from 10 (at $\lambda = 0.01$) to 8.66 at $\lambda = 10$, 2.09 at $\lambda = 1000$ and 0.31 at $\lambda = 10^4$.
#
# **(c)** GCV, which replaces each individual leverage $h_{ii}$ by their average $(1 + \mathrm{df})/n$, and the exact leave-one-out error give almost the same curve (the largest relative difference on the grid is 0.27%), but their minimizers differ by a factor of 16 ($\lambda = 25.1$ against $1.58$). The reason is the flatness of the curves: between $\lambda = 10^{-2}$ and $10^2$ the estimated error varies by a few units out of 3100, so a perturbation of a fraction of a percent moves the minimum far along the axis. The practical lesson of Section 6.3.4 applies: the value of $\lambda$ within the flat region hardly matters, and one should not read much into the exact location of the minimum.
#
# **(d)** On the degree-9 monomial design (condition number $3.6 \cdot 10^6$), with $\lambda = 10^{-10}$, least squares on the augmented data agrees with the SVD solution to $10^{-11}$, whereas the normal equations differ by $10^{-5}$: forming $\mathbf{X}^\top\mathbf{X}$ squares the condition number, exactly as in Section 6.2.3, and a penalty as small as $10^{-10}$ does not repair it. When $\lambda$ is large enough compared with the smallest squared singular values, the penalty is itself a cure for ill-conditioning, which is another reason for using ridge in practice.

# %%
def solution_6_8():
    from scipy.optimize import minimize, check_grad
    from scipy.special import softmax, logsumexp
    from sklearn.datasets import load_iris
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    def unpack(theta, K, d):
        return theta[:K * d].reshape(K, d), theta[K * d:]

    def loss_and_grad(theta, Z, y, K, lam):
        n, d = Z.shape
        W, b = unpack(theta, K, d)
        S = Z @ W.T + b
        logp = S - logsumexp(S, axis=1, keepdims=True)
        Y = np.eye(K)[y]
        J = -np.mean(np.sum(Y * logp, axis=1)) + 0.5 * lam * np.sum(W ** 2)
        P = np.exp(logp)
        gW = (P - Y).T @ Z / n + lam * W
        gb = (P - Y).mean(axis=0)
        return J, np.r_[gW.ravel(), gb]

    # (a) gradient check on random data
    rng = np.random.default_rng(SEED)
    Zr, yr, K, lam = rng.normal(size=(40, 5)), rng.integers(0, 3, 40), 3, 0.3
    th = rng.normal(size=3 * 5 + 3)
    err = check_grad(lambda t: loss_and_grad(t, Zr, yr, K, lam)[0], lambda t: loss_and_grad(t, Zr, yr, K, lam)[1], th)
    print(f"(a) norm of (analytic gradient - finite differences) = {err:.1e}   (norm of the gradient = {np.linalg.norm(loss_and_grad(th, Zr, yr, K, lam)[1]):.2f})")

    # (b) Iris
    X, y = load_iris(return_X_y=True)
    Z = StandardScaler().fit_transform(X)
    n, d = Z.shape
    K, lam = 3, 0.01
    res = minimize(loss_and_grad, np.zeros(K * d + K), args=(Z, y, K, lam), jac=True, method="L-BFGS-B", options={"maxiter": 5000, "gtol": 1e-10, "ftol": 1e-15})
    W, b = unpack(res.x, K, d)
    sk = LogisticRegression(C=1 / (n * lam), max_iter=10000, tol=1e-12).fit(Z, y)
    print(f"(b) L-BFGS: {res.nit} iterations, J = {res.fun:.6f}, norm of the gradient {np.linalg.norm(res.jac):.1e};  "
          f"max |W - sklearn| = {np.abs(W - sk.coef_).max():.1e},  max |b - sklearn| = {np.abs(b - sk.intercept_).max():.1e}")
    print(f"(c) sum over the classes of the weights, per feature: {np.round(W.sum(axis=0), 8)}")
    print("    the same, for the same model with an arbitrary vector added to all the class weights: probabilities change by "
          f"{np.abs(softmax(Z @ (W + 3.0).T + b, axis=1) - softmax(Z @ W.T + b, axis=1)).max():.1e}")


solution_6_8()

# %% [markdown]
# **(a)** The analytic gradient agrees with finite differences to $1.3 \cdot 10^{-7}$, while the gradient itself has norm 1.63: the implementation is correct. **(b)** L-BFGS converges in 35 iterations to $J = 0.243677$, with a gradient of norm $4 \cdot 10^{-9}$, and the weights agree with those of scikit-learn's `LogisticRegression(C=1/(n*lam))` to $5 \cdot 10^{-7}$ (the intercepts to $9 \cdot 10^{-7}$), which confirms the correspondence $C = 1/(n\lambda)$ of Section 6.5 for the multinomial model. **(c)** The sum over the three classes of the weights of each feature is zero to eight decimals, as shown in Exercise 6.5, and adding the same constant to all the class weights changes the probabilities only at the level of rounding, $6 \cdot 10^{-16}$.

# %%
def solution_6_9():
    from sklearn.datasets import load_diabetes
    from sklearn.preprocessing import StandardScaler

    diab = load_diabetes(as_frame=True)
    y = diab.target.to_numpy()
    Z0 = StandardScaler().fit_transform(diab.data)
    names = list(diab.data.columns)
    j = names.index("bmi")
    n = len(y)
    eps = np.random.default_rng(SEED).normal(size=n)
    B_boot, lam_r = 300, 10.0

    def fit_ols(Z, y):
        Zc = Z - Z.mean(axis=0)
        return np.linalg.lstsq(Zc, y - y.mean(), rcond=None)[0]

    def fit_ridge(Z, y, lam):
        Zc = Z - Z.mean(axis=0)
        return np.linalg.solve(Zc.T @ Zc + lam * np.eye(Z.shape[1]), Zc.T @ (y - y.mean()))

    rows = []
    for rho in [0.0, 0.9, 0.99, 0.999]:
        col = rho * Z0[:, j] + np.sqrt(1 - rho ** 2) * eps
        col = (col - col.mean()) / col.std()
        Z = np.column_stack([Z0, col])                                    # the last column is the constructed copy
        Zc = Z - Z.mean(axis=0)
        w = fit_ols(Z, y)
        sigma2 = np.sum((y - y.mean() - Zc @ w) ** 2) / (n - Z.shape[1] - 1)
        se = np.sqrt(sigma2 * np.linalg.inv(Zc.T @ Zc)[j, j])
        vif = np.linalg.inv(np.corrcoef(Z, rowvar=False))[j, j]
        rng = np.random.default_rng(SEED)
        bo, so, br, sr = [], [], [], []
        for _ in range(B_boot):
            idx = rng.integers(0, n, n)
            wo, wr = fit_ols(Z[idx], y[idx]), fit_ridge(Z[idx], y[idx], lam_r)
            bo.append(wo[j]); so.append(wo[j] + wo[-1]); br.append(wr[j]); sr.append(wr[j] + wr[-1])
        rows.append({"rho": rho, "VIF of bmi": vif, "SE formula": se, "sigma*sqrt(VIF/n)": np.sqrt(sigma2 * vif / n),
                     "OLS: SD bmi": np.std(bo, ddof=1), "OLS: SD of sum": np.std(so, ddof=1),
                     "ridge: SD bmi": np.std(br, ddof=1), "ridge: SD of sum": np.std(sr, ddof=1)})
    print(pd.DataFrame(rows).set_index("rho").to_string(float_format=lambda v: f"{v:.2f}"))


solution_6_9()

# %% [markdown]
# **(a)** For standardized columns $[(\mathbf{X}^\top\mathbf{X})^{-1}]_{jj} = \mathrm{VIF}_j/n$, so the standard error is exactly $\hat\sigma\sqrt{\mathrm{VIF}_j/n}$ (the two columns of the table agree). As the constructed copy becomes more similar to `bmi`, the VIF goes from 1.5 ($\rho = 0$) to 6.3, 56.7 and 559.2, and the standard error of the coefficient of `bmi` from 3.17 to 6.50, 19.42 and 60.96: a factor of 19.2, equal to $\sqrt{559.2/1.51}$.
#
# **(b)** The bootstrap standard deviations, 3.29, 6.18, 18.42 and 58.10, agree with the formula to within 10%: the theory holds. **(c)** The standard deviation of the **sum** of the two coefficients stays at about 3.3 for $\rho \ge 0.9$, however collinear the columns are. The data determine very well the *combined* effect of the two nearly identical features and cannot say how it is divided between them: the individual coefficients are unreliable, the prediction is not. (For $\rho = 0$ the sum has a larger deviation, 4.2, because the second column is then pure noise, which adds variance without information.)
#
# **(d)** Ridge ($\lambda = 10$) cuts the standard deviation of each coefficient (4.95 against 6.18 at $\rho = 0.9$, 5.29 against 18.42 at $\rho = 0.99$, 2.63 against 58.10 at $\rho = 0.999$) while the standard deviation of the sum stays at about 3.2: the penalty shares the weight between the two copies, which is the stable thing to do, and makes the individual coefficients readable again (at the price of a bias that the table does not show).

# %%
def solution_6_10():
    import warnings
    from sklearn.datasets import load_breast_cancer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import log_loss
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    X, y = load_breast_cancer(return_X_y=True)
    y = 1 - y
    C_grid = 10.0 ** np.arange(-3, 3.01, 0.5)
    clip = lambda p: np.clip(p, 1e-15, 1 - 1e-15)
    rows = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for n in [30, 60, 120, 240]:
            rng = np.random.default_rng(SEED)
            rec = {"C_cv": [], "C_oracle": [], "ll_cv": [], "ll_oracle": [], "ll_unpen": []}
            kept = 0
            while kept < 30:
                perm = rng.permutation(len(y))
                tr, te = perm[:n], perm[n:]
                if min(y[tr].sum(), n - y[tr].sum()) < 6:
                    continue
                kept += 1
                cv = StratifiedKFold(5, shuffle=True, random_state=int(rng.integers(10 ** 6)))
                cv_ll, te_ll = [], []
                for C in C_grid:
                    pipe = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000))
                    p_cv = cross_val_predict(pipe, X[tr], y[tr], cv=cv, method="predict_proba")[:, 1]
                    cv_ll.append(log_loss(y[tr], clip(p_cv)))
                    te_ll.append(log_loss(y[te], clip(pipe.fit(X[tr], y[tr]).predict_proba(X[te])[:, 1])))
                i_cv, i_or = int(np.argmin(cv_ll)), int(np.argmin(te_ll))
                unpen = make_pipeline(StandardScaler(), LogisticRegression(C=np.inf, max_iter=5000)).fit(X[tr], y[tr])
                rec["C_cv"].append(C_grid[i_cv]); rec["C_oracle"].append(C_grid[i_or])
                rec["ll_cv"].append(te_ll[i_cv]); rec["ll_oracle"].append(te_ll[i_or])
                rec["ll_unpen"].append(log_loss(y[te], clip(unpen.predict_proba(X[te])[:, 1])))
            rows.append({"n": n, "median C (CV)": np.median(rec["C_cv"]), "median C (oracle)": np.median(rec["C_oracle"]),
                         "lambda (CV)": 1 / (n * np.median(rec["C_cv"])), "lambda (oracle)": 1 / (n * np.median(rec["C_oracle"])),
                         "test log-loss, CV choice": np.mean(rec["ll_cv"]), "oracle": np.mean(rec["ll_oracle"]), "unpenalized": np.mean(rec["ll_unpen"])})
    print(pd.DataFrame(rows).set_index("n").to_string(float_format=lambda v: f"{v:.4g}"))


solution_6_10()

# %% [markdown]
# The best $C$ is remarkably stable. The oracle value (the one that minimizes the test log-loss) is $C = 1$ for every $n$, and so is the median value chosen by cross-validation for $n \ge 60$; only for $n = 30$ is the CV choice erratic (median 20.8): with 30 patients the cross-validated log-loss is a noisy criterion, the winner's-curse effect of Chapter 5. Since $\lambda = 1/(Cn)$, a constant $C$ means that **the best penalty decreases like $1/n$**: $0.0167$, $0.0083$ and $0.0042$ for $n = 60, 120, 240$. In the formulation of Section 6.5, with the loss averaged over the examples, the right strength of the penalty falls as the training set grows, while in the formulation of scikit-learn ($C$ multiplies the *sum* of the losses) it stays the same. This is the quantitative form of the principle that more data can support a more flexible model.
#
# The test log-loss of the model selected by cross-validation decreases from 0.214 to 0.094, and the gap to the oracle shrinks from 0.07 to 0.006 as $n$ grows. The unpenalized model is much worse and does not improve with $n$ (0.387, 0.387, 0.483 and 0.846): with 30 standardized features the training sets are separable, and the solver stops at the iteration limit with large weights and overconfident probabilities (Section 6.4.4); its figures reflect the optimizer's stopping rule, not a property of the model.

# %% [markdown]
# ## C.7 Chapter 7
#
# ### Manual exercises
#
# **Solution 7.1 — Gradient descent by hand.**
#
# (a) $\nabla f = (2w_1, 8w_2)$ and $\mathbf{H} = \mathrm{diag}(2, 8)$, so $\mu = 2$, $L = 8$, $\kappa = 4$, and the minimizer is $\mathbf{w}^\ast = \mathbf{0}$.
#
# (b) With $\eta = 1/L = \tfrac18$ the factors are $1 - \tfrac18\cdot 2 = \tfrac34$ and $1 - \tfrac18\cdot 8 = 0$, so $\mathbf{w}_k = (4\cdot(\tfrac34)^k,\ 0)$ for $k \ge 1$: the iterates are $(3, 0)$, $(2.25, 0)$, $(1.6875, 0)$. The steepest direction is solved in one step (its factor is zero) and the flat one decays like $\tfrac34$ per step, the rate $1 - 1/\kappa$ of Theorem 7.3.
#
# (c) The best step is $\eta^\ast = 2/(L + \mu) = 0.2$, with factors $1 - 0.4 = 0.6$ and $1 - 1.6 = -0.6$: the rate is $\rho = 0.6 = (\kappa - 1)/(\kappa + 1) = \tfrac35$, and both coordinates are multiplied by $\pm 0.6$. The iterates are $(2.4, -0.6)$, $(1.44, 0.36)$, $(0.864, -0.216)$. The step $\eta^\ast$ balances the two directions: the flat one converges from one side and the steep one overshoots to the other, by the same factor.
#
# (d) The iteration converges for $0 < \eta < 2/L = \tfrac14$. For $\eta = \tfrac14$ the factors are $\tfrac12$ and $-1$: $\mathbf{w}_k = (4\cdot 0.5^k,\ (-1)^k)$, which gives $(2, -1)$, $(1, 1)$, $(0.5, -1)$: the first coordinate converges, the second oscillates forever between $\pm 1$, so the iteration does not converge (it is the boundary case of Theorem 7.3, item 1).
#
# **Solution 7.2 — The smoothness constant of a logistic regression.**
#
# (a) With $s = \sigma(m)$, $\ell'(m) = -\sigma(-m)$ and $\ell''(m) = \sigma(m)\sigma(-m) = s(1 - s)$. Since $s \in (0, 1)$, $s(1 - s) \le \tfrac14$ (the maximum, at $s = \tfrac12$, i.e. $m = 0$), and it is positive. The Hessian of the objective is $\frac1n\tilde{\mathbf{X}}^\top\mathrm{diag}(\ell''(m_i))\tilde{\mathbf{X}} + \lambda\,\mathrm{diag}(\text{penalized coordinates}) \preceq \frac1{4n}\tilde{\mathbf{X}}^\top\tilde{\mathbf{X}} + \lambda\mathbf{I}$ (the signs $2y_i - 1 = \pm 1$ disappear in the squares), whose largest eigenvalue is $\lVert\tilde{\mathbf{X}}\rVert_2^2/(4n) + \lambda$.
#
# (b) For the rows $(1, -1), (1, 0), (1, 1)$ we get $\tilde{\mathbf{X}}^\top\tilde{\mathbf{X}} = \mathrm{diag}(3, 2)$, so $\lVert\tilde{\mathbf{X}}\rVert_2^2 = 3$ and $L = 3/(4\cdot 3) = \tfrac14$. At the origin all the scores vanish, $\ell'' = \tfrac14$ for every example, and the Hessian is exactly $\frac1{12}\,\mathrm{diag}(3, 2) = \mathrm{diag}(\tfrac14, \tfrac16)$: its largest eigenvalue is $\tfrac14 = L$. The bound is tight at the origin and is loose elsewhere (Section 7.3.4: fourteen times too large at the minimizer of the Breast Cancer problem).
#
# (c) At the origin $\mathbf{p} - \mathbf{y} = (\tfrac12, -\tfrac12, -\tfrac12)$ and $\nabla f = \frac13\tilde{\mathbf{X}}^\top(\mathbf{p} - \mathbf{y}) = \frac13(-\tfrac12,\ -1) = (-\tfrac16, -\tfrac13)$. With $\eta = 1/L = 4$, $\mathbf{w}_1 = (0, 0) + 4(\tfrac16, \tfrac13) = (\tfrac23, \tfrac43)$. The loss at the origin is $\log 2 = 0.6931$. At $\mathbf{w}_1$ the scores are $-\tfrac23, \tfrac23, 2$ and the mean loss is $\frac13[\log(1 + e^{-2/3}) + \log(1 + e^{-2/3}) + \log(1 + e^{-2})] = \frac13(0.4144 + 0.4144 + 0.1269) = 0.3186$. The descent lemma with $\eta = 1/L$ guarantees $f(\mathbf{w}_1) \le f(\mathbf{w}_0) - \frac1{2L}\lVert\nabla f(\mathbf{w}_0)\rVert^2 = 0.6931 - 2\cdot(\tfrac1{36} + \tfrac19) = 0.6931 - 0.2778 = 0.4153$. The actual value $0.3186$ satisfies the inequality, with a decrease of $0.3745$ against the guaranteed $0.2778$.
#
# **Solution 7.3 — The heavy ball on a quadratic.**
#
# (a) $\kappa = 100$. The best step is $2/(L + \mu) = 2/101$ with $\rho = 99/101 = 0.9802$, and $\rho^k = 10^{-6}$ gives $k = \ln 10^6/\ln(101/99) = 690.8$, so about $691$ iterations (equal to $\frac\kappa2\ln 10^6 = 50\cdot 13.82$, the bound of Theorem 7.3, item 4).
#
# (b) $\sqrt L + \sqrt\mu = 11$, so $\eta = 4/121 = 0.0331$, $\beta = (9/11)^2 = 0.6694$ and $\rho = \sqrt\beta = 9/11 = 0.8182$. Then $k = \ln 10^6/\ln(11/9) = 68.8$: about $69$ iterations, ten times fewer, the factor $\sqrt\kappa = 10$ of the theory.
#
# (c) For $\lambda = \mu = 1$: $1 + \beta - \eta\mu = 1 + 0.6694 - 0.0331 = 1.6364 = 2\cdot\tfrac9{11}$, so $z^2 - \tfrac{18}{11}z + (\tfrac9{11})^2 = (z - \tfrac9{11})^2$: a double root $\tfrac9{11} = \sqrt\beta$. For $\lambda = L = 100$: $1 + \beta - 100\eta = 1.6694 - 3.3058 = -1.6364$, so $z^2 + \tfrac{18}{11}z + (\tfrac9{11})^2 = (z + \tfrac9{11})^2$: a double root $-\tfrac9{11}$, of modulus $\sqrt\beta$. For the eigenvalues between the two the roots are complex conjugates of modulus exactly $\sqrt\beta$ (the product of the roots is $\beta$), so every direction contracts at the same rate $\sqrt\beta$ and the double roots at the two ends produce the factor $(k + 1)$ of Theorem 7.8.
#
# **Solution 7.4 — SGD for a mean.**
#
# (a) The update is $w_{k+1} = w_k - \eta_k(w_k - x_k) = (1 - \eta_k)w_k + \eta_kx_k$. With $\eta_k = 1/(k + 1)$: $\eta_0 = 1$ gives $w_1 = x_0$, and then $(k + 1)w_{k+1} = kw_k + x_k$, so $kw_k = x_0 + \dots + x_{k-1}$: $w_k$ is the sample mean of the first $k$ observations. Its variance is $\sigma^2/k$, and since $f(w) - f^\ast = \tfrac12(w - m)^2$, $\mathbb{E}f(w_k) - f^\ast = \sigma^2/(2k)$. This is the $O(1/k)$ rate of Theorem 7.12, and it is attained exactly: no step schedule can do better than the statistical error of the sample mean. The schedule $\eta_k = 1/(k + 1)$ has $\beta = 1/\mu$ and $\gamma = 1$, the limiting case of the hypothesis $\beta > 1/\mu$ of the theorem, for which its constant $\beta^2L\sigma^2/(2(\beta\mu - 1))$ is infinite; with $\beta = \gamma = 2$ ($\eta_k = 2/(k + 2)$) the theorem gives $\nu = \max\{2\sigma^2, 2(f(w_0) - f^\ast)\}$, of the same order $\sigma^2/k$ but with a larger constant.
#
# (b) Write $w_{k+1} - m = (1 - \eta)(w_k - m) + \eta(x_k - m)$. The two terms are independent, so $V_{k+1} = (1 - \eta)^2V_k + \eta^2\sigma^2$, which converges for $\lvert 1 - \eta\rvert < 1$ to $V_\infty = \eta^2\sigma^2/(1 - (1 - \eta)^2) = \eta\sigma^2/(2 - \eta)$. Then $\mathbb{E}f - f^\ast = \tfrac12V_\infty = \eta\sigma^2/(2(2 - \eta))$, against the floor $L\eta\sigma^2/(2\mu) = \eta\sigma^2/2$ of Theorem 7.11: the floor overestimates the true one by the factor $2 - \eta \in [1, 2)$.
#
# (c) For $\eta = 0.1$, $\sigma^2 = 1$: exact $0.1/(2\cdot 1.9) = 0.02632$, floor $0.05$, ratio $1.9$. The theorem is within a factor of two of the truth in this case, and the exact floor is proportional to $\eta$, as the theorem says.
#
# **Solution 7.5 — Early stopping and ridge in two directions.**
#
# (a) $\varphi_1(k) = 1 - (1 - 1)^k = 1$ for every $k \ge 1$ and $\varphi_2(k) = 1 - 0.99^k$.
#
# (b) The ridge factor with $\lambda = 1/(\eta k) = 1/k$ is $h_j/(h_j + 1/k)$:
#
# | $k$ | $\varphi_2(k) = 1 - 0.99^k$ | ridge $0.01/(0.01 + 1/k)$ | ratio |
# |---|---|---|---|
# | 1 | 0.0100 | 0.0099 | 1.010 |
# | 10 | 0.0956 | 0.0909 | 1.052 |
# | 100 | 0.6340 | 0.5000 | 1.268 |
# | 1000 | 0.99996 | 0.9091 | 1.100 |
#
# (c) We need $1 - 0.99^k \ge \tfrac12$, that is $k \ge \ln 2/(-\ln 0.99) = 68.97$, so $k = 69$. The ridge factor is $\tfrac12$ exactly when $\lambda = h_2 = 0.01$, which corresponds to $k = 1/(\eta\lambda) = 100$ in the correspondence $\lambda = 1/(\eta k)$: gradient descent recovers the second direction half way a little *earlier* than the correspondence predicts, as the ratio $1.27 > 1$ at $k = 100$ shows.
#
# (d) All the ratios of (b) lie between $1$ and $2$. For the first direction the ridge factor is $k/(k + 1)$ and the ratio is $(k + 1)/k$: $2$ at $k = 1$ (the upper bound of Proposition 7.13 is attained), $1.1$ at $k = 10$, and tends to $1$. For the second direction the ratio never exceeds $1.27$ in the table. Both factors increase from $0$ to $1$ together, which is the content of the proposition: stopping at $k$ steps and ridge with $\lambda = 1/(\eta k)$ filter the same directions to within a factor of two.
#
# ### Python exercises

# %%
def solution_7_6():
    from sklearn.datasets import load_diabetes
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler

    diab = load_diabetes()
    Xtr, _, ytr, _ = train_test_split(diab.data, diab.target, test_size=0.25, random_state=SEED)
    Z = StandardScaler().fit_transform(Xtr)
    n = len(ytr)
    yc = ytr - ytr.mean()

    def objective(w, lam):
        r = Z @ w - yc
        return 0.5 * np.mean(r**2) + 0.5 * lam * w @ w, Z.T @ r / n + lam * w

    # (a) gradient check by central differences
    rng = np.random.default_rng(SEED)
    w_try = rng.normal(size=Z.shape[1])
    g_fd = np.array([(objective(w_try + 1e-6 * e, 0.1)[0] - objective(w_try - 1e-6 * e, 0.1)[0]) / 2e-6 for e in np.eye(Z.shape[1])])
    g_an = objective(w_try, 0.1)[1]
    print(f"(a) relative error of the gradient: {np.linalg.norm(g_an - g_fd) / np.linalg.norm(g_fd):.1e}")

    rows = []
    for lam in [0.0, 0.01, 0.1, 1.0]:
        H = Z.T @ Z / n + lam * np.eye(Z.shape[1])
        ev = np.linalg.eigvalsh(H)
        L, mu = ev[-1], ev[0]
        w_star = np.linalg.solve(H, Z.T @ yc / n)
        w = np.zeros(Z.shape[1])
        k = 0
        while np.linalg.norm(w - w_star) > 1e-6 * np.linalg.norm(w_star) and k < 200_000:
            w = w - objective(w, lam)[1] / L
            k += 1
        rows.append({"lambda": lam, "L": L, "mu": mu, "kappa": L / mu, "iterations": k, "kappa ln(1e6)": L / mu * np.log(1e6)})
    df = pd.DataFrame(rows)
    print(df.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    slope, intercept = np.polyfit(np.log(df["kappa"]), np.log(df["iterations"]), 1)
    print(f"(d) slope of log(iterations) against log(kappa): {slope:.2f}")
    fig, ax = plt.subplots(figsize=(5.6, 3.8))
    ax.loglog(df["kappa"], df["iterations"], "o-", color=BLUE, label="measured")
    ax.loglog(df["kappa"], df["kappa ln(1e6)"], "s--", color=VERMILION, label=r"$\kappa\ln 10^6$")
    ax.set(xlabel=r"condition number $\kappa$", ylabel="iterations", title="Gradient descent on Diabetes, $\\eta = 1/L$")
    ax.legend(frameon=False)
    fig.tight_layout()
    plt.show()


solution_7_6()

# %% [markdown]
# The iteration counts follow the condition number almost proportionally: $5{,}677$, $2{,}676$, $426$ and $44$ iterations for $\kappa = 417.8$, $202.7$, $36.7$ and $4.9$, against $\kappa\ln 10^6 = 5{,}773$, $2{,}801$, $508$ and $67$. The bound of Theorem 7.3 is nearly attained for $\lambda = 0$ and $0.01$ ($98\%$ and $96\%$) and loose by about a third for $\lambda = 1$: the bound is the worst case, in which the starting error lies entirely along the flattest direction, and the measured count is smaller when the weight of $\mathbf{w}^\ast$ on that direction is only a part of $\lVert\mathbf{w}^\ast\rVert$. Because the ratio of measured count to bound is not constant, the slope of the log-log fit is $1.09$ and not exactly $1$. The gradient check gives a relative error of $7 \cdot 10^{-9}$. A ridge penalty of $\lambda = 1$ makes the problem $85$ times better conditioned than least squares and the descent $130$ times faster, the practical face of the remark of Section 7.2.2 that regularization helps the optimization as well as the statistics.



# %%
def solution_7_7():
    from scipy.optimize import minimize
    from scipy.special import expit
    from sklearn.datasets import load_iris
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler

    iris = load_iris()
    mask = iris.target > 0                                     # versicolor (0) against virginica (1)
    X, y = iris.data[mask], (iris.target[mask] == 2).astype(float)
    Xtr, _, ytr, _ = train_test_split(X, y, test_size=0.25, random_state=SEED, stratify=y)
    Z = StandardScaler().fit_transform(Xtr)
    A = np.c_[np.ones(len(ytr)), Z]
    n, p = A.shape
    lam = 0.01
    pen = np.r_[0.0, np.ones(p - 1)]

    def obj(w):
        s = A @ w
        return np.mean(np.logaddexp(0, s) - ytr * s) + 0.5 * lam * np.sum(pen * w**2), A.T @ (expit(s) - ytr) / n + lam * pen * w

    def hess(w):
        q = expit(A @ w)
        return (A.T * (q * (1 - q))) @ A / n + lam * np.diag(pen)

    w = np.zeros(p)
    for _ in range(30):
        w = w - np.linalg.solve(hess(w), obj(w)[1])
    w_star, f_star = w, obj(w)[0]
    L_glob = np.linalg.eigvalsh(A.T @ A / n)[-1] / 4 + lam
    ev = np.linalg.eigvalsh(hess(w_star))
    L_loc, mu_loc = ev[-1], ev[0]
    print(f"(a) f* = {f_star:.8f}; L_glob = {L_glob:.4f}; local L = {L_loc:.4f}, mu = {mu_loc:.4f}; L_glob/L_loc = {L_glob / L_loc:.1f}")

    def gd(eta, iters=4000):
        w, gaps = np.zeros(p), []
        for _ in range(iters):
            f, g = obj(w)
            gaps.append(f - f_star)
            w = w - eta * g
        return np.array(gaps)

    def first_below(gaps, tol=1e-8):
        above = np.flatnonzero(gaps >= tol)
        k = int(above[-1]) + 1 if len(above) else 0
        return k if k < len(gaps) else None

    curves = {"GD, 1/L_glob": gd(1 / L_glob)}
    best_eta, best_k = None, None
    for eta in np.linspace(1 / L_glob, 4 / L_loc, 60):
        k = first_below(gd(eta))
        if k is not None and (best_k is None or k < best_k):
            best_eta, best_k = eta, k
    curves[f"GD, eta = {best_eta:.2f}"] = gd(best_eta)
    # backtracking (Armijo, halving; the step is multiplied by 2 at the start of each iteration)
    w, eta, gaps_bt, n_grad = np.zeros(p), 1.0, [], 0
    for _ in range(4000):
        f, g = obj(w)
        gaps_bt.append(f - f_star)
        if gaps_bt[-1] < 1e-14:
            break
        eta *= 2
        while obj(w - eta * g)[0] > f - 0.5 * eta * g @ g:
            eta /= 2
        w = w - eta * g
    curves["backtracking"] = np.array(gaps_bt)
    # L-BFGS
    hist, count = [], [0]
    def fun(v):
        count[0] += 1
        return obj(v)
    minimize(fun, np.zeros(p), jac=True, method="L-BFGS-B", callback=lambda v: hist.append((obj(v)[0] - f_star, count[0])),
             options={"maxiter": 500, "gtol": 1e-12, "ftol": 1e-16})
    hist = np.array(hist)
    k_lb = int(np.flatnonzero(hist[:, 0] < 1e-8)[0])
    curves["L-BFGS"] = hist[:, 0]
    # Newton
    w, gaps_nt = np.zeros(p), []
    for _ in range(10):
        f, g = obj(w)
        gaps_nt.append(f - f_star)
        w = w - np.linalg.solve(hess(w), g)
    curves["Newton"] = np.array(gaps_nt)

    print(f"(b)-(c) gradient evaluations to a gap below 1e-8:")
    print(f"   GD 1/L_glob: {first_below(curves['GD, 1/L_glob'])};  GD best constant ({best_eta:.2f}): {best_k};  backtracking: {first_below(curves['backtracking'])};  "
          f"L-BFGS: {int(hist[k_lb, 1])} ({k_lb + 1} iterations);  Newton: {int(np.flatnonzero(np.array(gaps_nt) < 1e-8)[0])} steps")
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    for (name, c), color, ls in zip(curves.items(), [BLUE, GREEN, ORANGE, PURPLE, VERMILION], ["-", "-", "-", "--", "--"]):
        ax.plot(np.maximum(c, 1e-16), color=color, ls=ls, lw=2, label=name)
    ax.set(yscale="log", xlim=(0, 400), ylim=(1e-12, 1), xlabel="iteration", ylabel=r"suboptimality $f - f^\ast$",
           title="Iris, versicolor against virginica")
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    plt.show()


solution_7_7()

# %% [markdown]
# On this problem, versicolor against virginica, the two classes overlap (an unpenalized near-hard-margin classifier misclassifies two of the $75$ training flowers and the unpenalized logistic fit has a finite norm), so the penalty $\lambda = 0.01$ is not needed for existence, only for conditioning. The minimum is $f^\ast = 0.15264447$; the global bound is $L_{\text{glob}} = 0.757$, the curvature at the minimizer is $L_{\text{loc}} = 0.0625$ (with $\mu_{\text{loc}} = 0.0136$), a ratio of $12.1$. The numbers of gradient evaluations to reach a suboptimality of $10^{-8}$ are: gradient descent with $\eta = 1/L_{\text{glob}}$, $217$; with the best constant step found in the search, $\eta = 25.8$ (the stability limit is $2/L_{\text{loc}} = 32$), $15$; backtracking, $11$; L-BFGS, $10$ evaluations ($9$ iterations); Newton, $6$ steps. The gain of the best constant step, $217/15 = 14.5$, is of the order of the ratio $L_{\text{glob}}/L_{\text{loc}} = 12.1$, as in the Breast Cancer experiment of Section 7.3.4 (where the best constant step gained $1631/65 = 25$ against a ratio of $14.4$): the loss of a method that obeys the global bound is the ratio between the worst and the local curvature. The curves of the three first-order methods are straight lines on the logarithmic scale (linear convergence), those of L-BFGS and Newton bend downward (superlinear and quadratic).



# %%
def solution_7_8():
    from sklearn.datasets import load_diabetes
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler

    diab = load_diabetes()
    Xtr, _, ytr, _ = train_test_split(diab.data, diab.target, test_size=0.25, random_state=SEED)
    Z = StandardScaler().fit_transform(Xtr)
    n, lam = len(ytr), 0.1
    yc = ytr - ytr.mean()
    H = Z.T @ Z / n + lam * np.eye(Z.shape[1])
    b = Z.T @ yc / n
    ev = np.linalg.eigvalsh(H)
    L, mu = ev[-1], ev[0]
    kappa = L / mu
    w_star = np.linalg.solve(H, b)
    sk = np.sqrt(kappa)

    def run(eta, beta, kind, iters=6000):
        w, w_prev, dist = np.zeros(10), np.zeros(10), np.empty(iters)
        for k in range(iters):
            dist[k] = np.linalg.norm(w - w_star) / np.linalg.norm(w_star)
            if not np.isfinite(dist[k]) or dist[k] > 1e12:
                dist[k:] = np.inf
                break
            if kind == "hb":
                w_new = w - eta * (H @ w - b) + beta * (w - w_prev)
            else:
                y = w + beta * (w - w_prev)
                w_new = y - eta * (H @ y - b)
            w_prev, w = w, w_new
        return dist

    def count(d, tol=1e-8):
        above = np.flatnonzero(d >= tol)
        k = int(above[-1]) + 1 if len(above) else 0
        return k if k < len(d) else None

    eta_hb = 4 / (np.sqrt(L) + np.sqrt(mu)) ** 2
    beta_hb = ((sk - 1) / (sk + 1)) ** 2
    runs = {
        "GD, eta = 2/(L+mu)": run(2 / (L + mu), 0.0, "hb"),
        "heavy ball (Theorem 7.8)": run(eta_hb, beta_hb, "hb"),
        "Nesterov, strongly convex": run(1 / L, (sk - 1) / (sk + 1), "nag"),
        "heavy ball, beta = 0.99": run(eta_hb, 0.99, "hb"),
        "heavy ball, beta = 0": run(eta_hb, 0.0, "hb"),
    }
    print(f"kappa = {kappa:.2f}, sqrt(kappa) = {sk:.2f}; heavy-ball eta = {eta_hb:.3f} (2/L = {2 / L:.3f}), beta = {beta_hb:.4f}")
    cnt = {k: count(v) for k, v in runs.items()}
    for k, v in cnt.items():
        print(f"  {k:<28} {v if v else 'not reached'}")
    print(f"(a) iterations(GD) / iterations(heavy ball) = {cnt['GD, eta = 2/(L+mu)'] / cnt['heavy ball (Theorem 7.8)']:.1f}, "
          f"iterations(GD) / iterations(Nesterov) = {cnt['GD, eta = 2/(L+mu)'] / cnt['Nesterov, strongly convex']:.1f}; sqrt(kappa) = {sk:.1f}")
    d99 = runs["heavy ball, beta = 0.99"]
    print(f"(b) beta = 0.99: the distance after 100, 1000, 3000 iterations is {d99[100]:.1e}, {d99[1000]:.1e}, {d99[3000]:.1e}; "
          f"it increases at {100 * np.mean(np.diff(d99[:600]) > 0):.0f}% of the first 600 iterations (oscillation)")
    d0 = runs["heavy ball, beta = 0"]
    print(f"    beta = 0 keeps the heavy-ball step {eta_hb:.3f} > 2/L = {2 / L:.3f}: plain gradient descent diverges (distance above 1e12 at iteration {int(np.flatnonzero(~np.isfinite(d0))[0])})")
    fig, ax = plt.subplots(figsize=(6.6, 4.0))
    for (name, d), color, ls in zip(runs.items(), [BLUE, VERMILION, GREEN, ORANGE, PURPLE], ["-", "-", "-", "--", ":"]):
        ax.plot(np.maximum(d, 1e-14), color=color, ls=ls, lw=1.8, label=name)
    ax.set(yscale="log", xlim=(0, 1200), ylim=(1e-12, 1e3), xlabel="iteration $k$", ylabel=r"$\|\mathbf{w}_k - \mathbf{w}^\ast\| / \|\mathbf{w}^\ast\|$",
           title="Diabetes ridge, $\\lambda = 0.1$")
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    fig.tight_layout()
    plt.show()


solution_7_8()

# %% [markdown]
# With $\lambda = 0.1$ ($\kappa = 36.74$, $\sqrt\kappa = 6.06$) the counts to reach a relative distance of $10^{-8}$ are $328$ iterations for gradient descent with $\eta = 2/(L + \mu)$ (the bound $\frac\kappa2\ln 10^8 = 338$), $68$ for the heavy ball with the parameters of Theorem 7.8 ($\eta = 0.733$, $\beta = 0.514$), and $107$ for Nesterov's strongly convex version. (a) The ratios are $4.8$ and $3.1$, against $\sqrt\kappa = 6.1$: the heavy ball is not quite $\sqrt\kappa$ times faster at this moderate $\kappa$ because the error bound of Theorem 7.8 carries the factor $(k + 1)$ of the double roots (with only $\rho^k$ the ratio would be $6.1$), and Nesterov's version uses the smaller step $1/L$ and is slower still, as in Section 7.5. (b) The momentum parameter must be matched to the step. With $\beta = 0.99$ the rate falls to $\sqrt{0.99} = 0.995$, and the run needs $3{,}723$ iterations, eleven times more than plain gradient descent: the iterate overshoots and spirals toward $\mathbf{w}^\ast$ (the distance increases at $48\%$ of the first 600 iterations; it is $0.57$ after $100$ iterations, $7.7 \cdot 10^{-3}$ after $1{,}000$ and $1.9 \cdot 10^{-7}$ after $3{,}000$). With $\beta = 0$ and the heavy-ball step $\eta = 0.733$, which exceeds $2/L = 0.498$, the iteration is plain gradient descent *above its stability limit*: it diverges (the distance exceeds $10^{12}$ at iteration $43$). The step of Theorem 7.8 is stable only *together* with its momentum, which damps the oscillation of the steep directions: momentum is part of the stability of the method, not an optional accelerator.



# %%
def solution_7_9():
    from scipy.optimize import minimize
    from scipy.special import logsumexp
    from sklearn.datasets import load_digits
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler

    dg = load_digits()
    Xtr, Xte, ytr, yte = train_test_split(dg.data, dg.target, test_size=0.25, random_state=SEED, stratify=dg.target)
    sc = StandardScaler().fit(Xtr)
    Z = sc.transform(Xtr)
    n, d = Z.shape
    K = 10
    Y = np.eye(K)[ytr]
    lam = 1 / (3.16 * n)

    def obj(w, idx=None):
        W, b = w[:K * d].reshape(K, d), w[K * d:]
        A, Yb = (Z, Y) if idx is None else (Z[idx], Y[idx])
        S = A @ W.T + b
        logp = S - logsumexp(S, axis=1, keepdims=True)
        P = np.exp(logp)
        f = -np.mean(np.sum(Yb * logp, axis=1)) + 0.5 * lam * np.sum(W**2)
        return f, np.r_[((P - Yb).T @ A / len(A) + lam * W).ravel(), (P - Yb).mean(axis=0)]

    w0 = np.zeros(K * d + K)
    res = minimize(obj, w0, jac=True, method="L-BFGS-B", options={"maxiter": 5000, "gtol": 1e-12, "ftol": 1e-16})
    f_star = res.fun
    L = np.linalg.eigvalsh(Z.T @ Z / n)[-1] / 2 + lam

    def sgd(batch, eta, epochs=10):
        rng = np.random.default_rng(SEED)
        w = w0.copy()
        for _ in range(epochs):
            perm = rng.permutation(n)
            for start in range(0, n, batch):
                w = w - eta * obj(w, idx=perm[start:start + batch])[1]
        f = obj(w)[0]
        return f - f_star if np.isfinite(f) else np.inf

    batches = [1, 4, 16, 64, 256]
    etaLs = [0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30, 100, 300]
    grid = pd.DataFrame(index=batches, columns=etaLs, dtype=float)
    with np.errstate(all="ignore"):
        for B in batches:
            for e in etaLs:
                grid.loc[B, e] = sgd(B, e / L)
    print("suboptimality after 10 epochs (rows: batch size, columns: eta * L)")
    print(grid.to_string(float_format=lambda v: f"{v:.2e}"))
    best = grid.idxmin(axis=1).astype(float)
    best_gap = grid.min(axis=1)
    print("best eta * L:", dict(zip(batches, [float(v) for v in best])))
    slope = np.polyfit(np.log(batches), np.log(best.values), 1)[0]
    print(f"(b) slope of log(best eta L) against log(B): {slope:.2f}")
    print("(c) best suboptimality after 10 epochs:", "  ".join(f"B={B}: {g:.2e}" for B, g in best_gap.items()),
          f"  | updates per epoch: " + ", ".join(f"{int(np.ceil(n / B))}" for B in batches))
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.8))
    axes[0].loglog(batches, best.values, "o-", color=BLUE, label="best $\\eta L$")
    axes[0].loglog(batches, best.values[0] * np.array(batches), "--", color=VERMILION, label="proportional to $B$")
    axes[0].set(xlabel="batch size $B$", ylabel=r"best $\eta L$", title="(a) the best step size")
    axes[0].legend(frameon=False)
    axes[1].loglog(batches, best_gap.values, "o-", color=GREEN)
    axes[1].set(xlabel="batch size $B$", ylabel="suboptimality after 10 epochs", title="(b) the best result")
    fig.tight_layout()
    plt.show()


solution_7_9()

# %% [markdown]
# The best step sizes, in units of $1/L$, are $0.1$, $0.3$, $1$, $10$ and $30$ for $B = 1, 4, 16, 64, 256$, and the slope of their log-log fit is $1.08$: the best step is roughly proportional to the batch size, the linear scaling rule of Section 7.6. The grid has a spacing of a factor $3$ to $3.2$, so each best value is uncertain by that factor, and only the trend is established ($B$ multiplied by $256$, best step by $300$); in particular the jump between $B = 16$ and $B = 64$ ($1 \to 10$) is a grid effect, as the nearly equal entries at $\eta L = 3$ and $10$ for $B = 64$ show ($3.7 \cdot 10^{-2}$ and $3.0 \cdot 10^{-2}$). (c) The best suboptimalities after ten epochs, $1.1 \cdot 10^{-2}$, $1.7 \cdot 10^{-2}$, $2.2 \cdot 10^{-2}$, $3.0 \cdot 10^{-2}$ and $1.1 \cdot 10^{-2}$, all lie within a factor of three of one another, which a single seed and a coarse grid cannot resolve, while the number of updates per epoch varies from $1{,}347$ ($B = 1$) to $6$ ($B = 256$): the larger step compensates for the fewer updates, up to $B = 256$ on this problem. All the runs cost the same number of gradient evaluations (ten epochs), so on a vector machine the large-batch runs are the cheaper ones in time, because a batch gradient is computed with a matrix product; this is why large batches are used in practice, within the limits of the linear scaling rule (Goyal et al., 2017, in the further reading). Beyond $\eta L \approx 30$ the large batches get worse again, as the last columns of the table show.



# %%
def solution_7_10():
    from scipy.special import expit
    from sklearn.datasets import load_breast_cancer
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import LinearSVC

    bc = load_breast_cancer(as_frame=True)
    X, y = bc.data.to_numpy(), (1 - bc.target).to_numpy().astype(float)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=SEED, stratify=y)
    sc = StandardScaler().fit(Xtr)
    A, Ate = np.c_[np.ones(len(ytr)), sc.transform(Xtr)], np.c_[np.ones(len(yte)), sc.transform(Xte)]
    s = 2 * ytr - 1
    svm = LinearSVC(C=1e6, loss="hinge", fit_intercept=False, dual=True, max_iter=5_000_000, tol=1e-10).fit(A, ytr)
    w_hat = svm.coef_.ravel()
    m = s * (A @ w_hat)
    acc = lambda w: np.mean(((Ate @ w) > 0) == (yte == 1))
    print(f"(a) separable: {m.min() > 0}; smallest functional margin {m.min():.6f}; ||w_hat|| = {np.linalg.norm(w_hat):.3f}; "
          f"active constraints: {int(np.sum(m < 1 + 1e-6))}; hard-margin test accuracy {acc(w_hat):.4f}")
    n = len(ytr)
    L = np.linalg.eigvalsh(A.T @ A / n)[-1] / 4
    w = np.zeros(A.shape[1])
    rows = []
    for k in range(1, 1_000_001):
        w = w - (A.T @ (expit(A @ w) - ytr) / n) / L
        if k in (10, 100, 1000, 10_000, 100_000, 1_000_000):
            cos = w @ w_hat / (np.linalg.norm(w) * np.linalg.norm(w_hat))
            rows.append({"k": k, "norm": np.linalg.norm(w), "angle (deg)": np.degrees(np.arccos(min(1.0, cos))),
                         "margin ratio": (s * (A @ w)).min() / np.linalg.norm(w) * np.linalg.norm(w_hat),
                         "train loss": np.mean(np.logaddexp(0, A @ w) - ytr * (A @ w)), "test accuracy": acc(w)})
    print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:.4g}"))


solution_7_10()

# %% [markdown]
# The Breast Cancer training set is separable: the hard-margin classifier has $\lVert\hat{\mathbf{w}}\rVert = 28.4$, $24$ active constraints, and a test accuracy of $0.930$ ($133$ of $143$ patients). Gradient descent on the unpenalized logistic loss approaches this direction extremely slowly: the angle is $71^\circ$ after $10$ steps, $38^\circ$ after $10^4$ and $9.3^\circ$ after $10^6$; the geometric margin is *negative* (the training set is not yet separated) until a number of steps between $10^5$ and $10^6$, and equals $63\%$ of the maximum at $10^6$. The norm grows from $29$ to $76$ in the last decade ($+46$, approaching the $+65$ predicted by $\lVert\hat{\mathbf{w}}\rVert\ln 10$), and the training loss is still $2.6 \cdot 10^{-3}$. This is the $O(1/\ln k)$ of Theorem 7.14, much slower than on Iris (Section 7.7.3), where the margin was at $96\%$ of the maximum after $10^3$ steps and at $99\%$ after $10^4$: with $31$ parameters and $426$ points the data separate with a thin margin and the limit is reached only after astronomical times.
# (c) The test accuracy of the iterates is $0.972$, $0.986$, $0.965$, $0.965$, $0.937$ and $0.930$ at $k = 10, \dots, 10^6$: it falls as the iterate approaches the hard-margin classifier and ends at its value ($0.930$). The early-stopped iterates are *better* than the limit, by $5$ to $8$ patients out of $143$, the same lesson as Section 7.7.2: stopping early regularizes (Proposition 7.13), and the implicit bias of the limit, the maximum-margin classifier fitted without penalty in $31$ dimensions with $24$ active points, is not the best bias for these data (the unpenalized fit also had a test log-loss of $2.17$ against $0.078$ at $C = 1$ in Section 6.4.4). Two cautions: the test set is small, and the differences among the first four accuracies ($0.965$ to $0.986$, up to three patients) are within the noise of the evaluation; the difference to the limit is larger, but it comes from one split, and the number of steps would have to be chosen on validation data (Chapter 5), not on the test set.

# %% [markdown]
# ## C.8 Chapter 8
#
# ### Manual exercises
#
# **Solution 8.1 — A hard-margin SVM by hand.**
#
# (a) The closest points of the two classes are $\mathbf{x}_2 = (1, 1)$ (negative) and $\mathbf{x}_3 = (2, 0)$ (positive), at distance $\sqrt2$, and the direction of $\mathbf{w}$ is $\mathbf{x}_3 - \mathbf{x}_2 = (1, -1)$: write $\mathbf{w} = (a, -a)$. The constraints of the two points hold with equality: for $\mathbf{x}_2$, $-(a - a + b) = 1$ gives $b = -1$, and for $\mathbf{x}_3$, $2a + b = 1$ gives $a = 1$. So $\mathbf{w} = (1, -1)$, $b = -1$, $\lVert\mathbf{w}\rVert = \sqrt2$, margin $1/\lVert\mathbf{w}\rVert = 1/\sqrt2 \approx 0.707$ (the strip has width $\sqrt2$). The scores of the five points are $-1, -1, 1, 1, 4$ for $\mathbf{x}_1, \dots, \mathbf{x}_5$, so all the constraints $y_i(\mathbf{w}^\top\mathbf{x}_i + b)\ge 1$ hold.
#
# (b) With only $\mathbf{x}_2$ and $\mathbf{x}_3$ as support vectors, $\mathbf{w} = \alpha_3\mathbf{x}_3 - \alpha_2\mathbf{x}_2 = (2\alpha_3 - \alpha_2,\ -\alpha_2) = (1, -1)$, so $\alpha_2 = 1$ and $\alpha_3 = 1$; the other multipliers are zero. Then $\sum_i\alpha_iy_i = -1 + 1 = 0$ and $\lVert\mathbf{w}\rVert^2 = 2 = \alpha_2 + \alpha_3$. The multipliers are non-negative, the primal constraints hold, and complementary slackness holds (the two positive multipliers belong to points whose score has absolute value exactly $1$, and all the others are zero): by Theorem 8.2 this is the optimal solution.
#
# (c) The points on the margin hyperplanes ($y_if(\mathbf{x}_i) = 1$) are $\mathbf{x}_1$, $\mathbf{x}_2$, $\mathbf{x}_3$ and $\mathbf{x}_4$; $\mathbf{x}_5$ has score $4$. But only $\mathbf{x}_2$ and $\mathbf{x}_3$ are support vectors ($\alpha_i > 0$). **The support vectors are a subset of the points on the margin**: Theorem 8.2 says that $\alpha_i > 0$ implies $y_if(\mathbf{x}_i) = 1$, not the converse. Here $\mathbf{x}_1$ and $\mathbf{x}_4$ lie exactly on the margin hyperplanes without influencing the solution (this is the *degenerate* case in which a constraint is active with a zero multiplier). The solution is unique, and removing $\mathbf{x}_1$, $\mathbf{x}_4$ or $\mathbf{x}_5$ would not change it.
#
# **Solution 8.2 — Small $C$: the nearest-centroid classifier.**
#
# (a) Take $\alpha_i = C$ for all $i$, $\mathbf{w} = C\sum_iy_i\mathbf{x}_i$ and $b = 0$, and check the sufficient KKT conditions of Theorem 8.4. The box constraint $0\le\alpha_i\le C$ holds; $\sum_i\alpha_iy_i = C\sum_iy_i = 0$ because the classes are balanced; and since all $\alpha_i = C$ the only condition is $m_i\le 1$. Now $\lVert\mathbf{w}\rVert\le C\sum_j\lVert\mathbf{x}_j\rVert\le CnR$, so $m_i = y_i\mathbf{w}^\top\mathbf{x}_i\le\lVert\mathbf{w}\rVert R\le CnR^2\le\tfrac12 < 1$. The conditions are sufficient, hence this $\boldsymbol\alpha$ solves the dual, and $\mathbf{w} = C\big(\sum_{y_i = 1}\mathbf{x}_i - \sum_{y_i = -1}\mathbf{x}_i\big) = C\frac n2(\bar{\mathbf{x}}_+ - \bar{\mathbf{x}}_-)$. This is the direction of the nearest-centroid classifier: **in the limit of strong regularization the SVM looks only at the class means**, not at the margin.
#
# (b) With $n = 4$ and $R^2 = 5$ (the point $(1, 2)$), the condition is $C\le 1/40$. The class means are $\bar{\mathbf{x}}_+ = (\tfrac12, \tfrac32)$ and $\bar{\mathbf{x}}_- = (\tfrac12, 0)$, so $\mathbf{w} = C\cdot 2\cdot(0, \tfrac32) = (0, 3C)$; for $C = 1/40$, $\mathbf{w} = (0, 0.075)$. The margins $y_i\mathbf{w}^\top\mathbf{x}_i$ are $0, 0, 0.075, 0.15$, all below $1$.
#
# (c) No. With all $\alpha_i = C$ the KKT conditions only require $y_i(\mathbf{w}^\top\mathbf{x}_i + b)\le 1$, which for these data and $C = 1/40$ gives $-1\le b\le 0.85$ (the strictest constraints are those of the first negative point, $-b\le 1$, and of the last positive point, $0.15 + b\le 1$). Any such $b$ is optimal: the primal objective $\tfrac12\lVert\mathbf{w}\rVert^2 + C\sum_i(1 - y_i\mathbf{w}^\top\mathbf{x}_i - y_ib)$ does not depend on $b$ because $\sum_iy_i = 0$. The intercept is determined only when there is a free support vector ($0 < \alpha_i < C$); this is the degenerate case mentioned in Proposition 8.8.
#
# **Solution 8.3 — What the losses estimate.**
#
# (a) For $f\in[-1, 1]$ both terms of $g(f) = \eta(1 - f)^2 + (1 - \eta)(1 + f)^2$ are positive, and $g'(f) = -2\eta(1 - f) + 2(1 - \eta)(1 + f) = 2(f - (2\eta - 1))$, which vanishes at $f = 2\eta - 1\in[-1, 1]$, where $g$ is convex. For $f > 1$ we have $g = (1 - \eta)(1 + f)^2$, increasing, and for $f < -1$, $g = \eta(1 - f)^2$, decreasing; so $f^\ast = 2\eta - 1$. The minimum value is $\eta(2 - 2\eta)^2 + (1 - \eta)(2\eta)^2 = 4\eta(1 - \eta)[(1 - \eta) + \eta] = 4\eta(1 - \eta)$.
#
# (b) $g(f) = \eta\log(1 + e^{-f}) + (1 - \eta)\log(1 + e^f)$ has $g'(f) = -\eta\sigma(-f) + (1 - \eta)\sigma(f) = \sigma(f) - \eta$ (using $\sigma(-f) = 1 - \sigma(f)$), which vanishes at $\sigma(f) = \eta$, that is $f^\ast = \ln\frac{\eta}{1 - \eta}$; $g$ is convex ($g'' = \sigma(f)\sigma(-f) > 0$). Since $\log(1 + e^{-f^\ast}) = -\ln\sigma(f^\ast) = -\ln\eta$ and $\log(1 + e^{f^\ast}) = -\ln(1 - \eta)$, the minimum is $-\eta\ln\eta - (1 - \eta)\ln(1 - \eta)$, the entropy of a Bernoulli($\eta$) variable.
#
# (c) For $\eta = 0.8$: the hinge loss gives $f^\ast = +1$ with minimum $2(1 - \eta) = 0.4$; the squared hinge loss $f^\ast = 0.6$ with minimum $4\cdot 0.8\cdot 0.2 = 0.64$; the logistic loss $f^\ast = \ln 4 = 1.386$ with minimum $-0.8\ln 0.8 - 0.2\ln 0.2 = 0.500$. The hinge loss only says that $\eta > \tfrac12$, whatever the value of $\eta$ (the same $f^\ast = 1$ for $\eta = 0.51$ and $\eta = 0.99$); the squared hinge loss recovers $\eta = (1 + f^\ast)/2$ linearly (and saturates at $\pm1$ for $\eta\in\{0, 1\}$); the logistic loss recovers $\eta = \sigma(f^\ast)$. A classifier that has to output probabilities should be trained with the last two.
#
# **Solution 8.4 — From soft to hard.**
#
# (a) Let $F_{\text{hard}} = \{\boldsymbol\alpha\ge\mathbf{0} : \sum_i\alpha_iy_i = 0\}$ and $F_C = \{\boldsymbol\alpha\in F_{\text{hard}} : \alpha_i\le C\}\subseteq F_{\text{hard}}$. The dual function $D(\boldsymbol\alpha) = \sum_i\alpha_i - \tfrac12\sum_{i,j}\alpha_i\alpha_jy_iy_j\mathbf{x}_i^\top\mathbf{x}_j$ is the same for both problems. If $C\ge C_0 = \max_i\hat\alpha_i$ then $\hat{\boldsymbol\alpha}\in F_C$, and since $\hat{\boldsymbol\alpha}$ maximizes $D$ over the larger set $F_{\text{hard}}$, it maximizes it over $F_C$: it is a solution of the soft-margin dual. The corresponding $\mathbf{w} = \sum_i\hat\alpha_iy_i\mathbf{x}_i$ is the hard-margin one. The primal solution of the soft-margin problem is unique in $\mathbf{w}$ (its objective, written with the hinge loss, is strictly convex in $\mathbf{w}$), so it equals $\hat{\mathbf{w}}$; and since the hard-margin constraints hold, all the slacks are zero.
#
# (b) For Worked example 8.1, $\hat{\boldsymbol\alpha} = (\tfrac14, \tfrac14, \tfrac12, 0, 0)$, so $C_0 = \tfrac12$. For $C = 0.4 < C_0$ guess that $\alpha_3 = C$ (bounded), that $\mathbf{x}_1$, $\mathbf{x}_2$ are free and $\alpha_4 = \alpha_5 = 0$. Then $\mathbf{w} = (\alpha_3 - 2\alpha_2,\ 2\alpha_3) = (0.4 - 2\alpha_2,\ 0.8)$ and $\sum_i\alpha_iy_i = 0$ gives $\alpha_1 + \alpha_2 = 0.4$. The free support vectors have score exactly $-1$: $\mathbf{x}_1$ gives $-b = 1$, so $b = -1$; $\mathbf{x}_2$ gives $-(2w_1 + b) = 1$, so $w_1 = 0$ and $\alpha_2 = 0.2$, $\alpha_1 = 0.2$. The solution is $\mathbf{w} = (0, 0.8)$, $b = -1$, $\boldsymbol\alpha = (0.2, 0.2, 0.4, 0, 0)$. The KKT conditions hold: $\mathbf{x}_3$ has score $1.6 - 1 = 0.6\le 1$ with $\alpha_3 = C$; $\mathbf{x}_4$ and $\mathbf{x}_5$ have scores $1.4$ and $2.2$, above $1$ with $\alpha = 0$; $\mathbf{x}_1, \mathbf{x}_2$ have margin exactly $1$ with $0 < \alpha < C$. The margin $1/\lVert\mathbf{w}\rVert = 1.25$ is wider than the hard margin ($1$), and $\mathbf{x}_3$ is inside the strip.
#
# **Solution 8.5 — A kernel by hand.**
#
# (a) A function $x\mapsto wx + b$ is monotone, so if it is positive at $x = -3$ and at $x = 3$, it is positive at the midpoint $x = 0$ (its value there is the average of the two): the point $x = 0$, which is negative, is misclassified. No linear classifier in $x$ separates the classes.
#
# (b) In the plane of $\boldsymbol\phi(x) = (x, x^2)$ the negative points are $(-1, 1), (0, 0), (1, 1)$ and the positive points are $(-3, 9), (3, 9)$. The problem is symmetric under $x\mapsto -x$: if $(w_1, w_2, b)$ is feasible so is $(-w_1, w_2, b)$, and by convexity of the norm their average $(0, w_2, b)$ is feasible and no longer: the optimum has $w_1 = 0$. In the second coordinate $z = x^2$ the constraints are $-(w_2z + b)\ge 1$ for $z\in\{0, 1\}$ and $9w_2 + b\ge 1$, and the tight ones are those of $z = 1$ and $z = 9$: $-(w_2 + b) = 1$ and $9w_2 + b = 1$, so $w_2 = \tfrac14$, $b = -\tfrac54$. The margin is $1/\lVert\mathbf{w}\rVert = 4$ (the strip goes from $z = 1$ to $z = 9$), and the support vectors are the four points $x = \pm1$ and $x = \pm3$; $x = 0$ has score $-\tfrac54$, beyond the margin. By symmetry take $\alpha = a$ at $x = \pm1$ and $\alpha = c$ at $x = \pm3$: the first coordinate of $\mathbf{w}$ vanishes automatically, the second is $-2a + 18c = \tfrac14$, and $\sum_i\alpha_iy_i = -2a + 2c = 0$ gives $a = c$, hence $16a = \tfrac14$ and $a = \tfrac1{64}$. Check: $\sum_i\alpha_i = \tfrac4{64} = \tfrac1{16} = \lVert\mathbf{w}\rVert^2$.
#
# (c) $\hat f(x) = \sum_i\alpha_iy_ik(x_i, x) + b = \tfrac1{64}\big[-k(-1, x) - k(1, x) + k(-3, x) + k(3, x)\big] - \tfrac54$ with $k(x_i, x) = x_ix + x_i^2x^2$. The bracket is $-(-x + x^2) - (x + x^2) + (-3x + 9x^2) + (3x + 9x^2) = 16x^2$, so $\hat f(x) = \tfrac{x^2}4 - \tfrac54$, the same function as $\mathbf{w}^\top\boldsymbol\phi(x) + b$. Then $\hat f(0) = -1.25$, $\hat f(2) = -0.25$, $\hat f(\sqrt5) = 0$ and $\hat f(3) = 1$: the classifier is positive for $\lvert x\rvert > \sqrt5\approx 2.24$ and negative inside.
#
# (d) $\mathbf{w}$ and $b$ are unique, but the multipliers are not. With $\alpha_{\pm1}$ and $\alpha_{\pm3}$ for the four support vectors the three conditions of the dual give $\alpha_{-1} + \alpha_1 = \alpha_{-3} + \alpha_3 = \tfrac1{32}$ and $\alpha_{-1} - \alpha_1 = 3(\alpha_{-3} - \alpha_3)$, a one-parameter family (the free parameter is $\alpha_3 - \alpha_{-3}$); the symmetric solution above is one member, and the solver of scikit-learn returns another one (with unequal multipliers) for the same classifier. This happens when there are more support vectors than constraints that determine them.
#
# ### Python exercises

# %%
def solution_8_6():
    from sklearn.datasets import load_iris
    from sklearn.model_selection import LeaveOneOut, StratifiedKFold, cross_val_predict
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC

    iris = load_iris()
    mask = iris.target > 0                                              # versicolor and virginica
    X, y = iris.data[mask], 2.0 * (iris.target[mask] - 1) - 1
    n = len(y)
    skf = StratifiedKFold(10, shuffle=True, random_state=SEED)
    rows = []
    for C in [0.01, 0.03, 0.1, 0.3, 1, 3, 10, 100]:
        make = lambda: make_pipeline(StandardScaler(), SVC(kernel="linear", C=C, tol=1e-6))
        model = make().fit(X, y)
        n_sv = len(model[-1].support_)
        loo = np.mean(cross_val_predict(make(), X, y, cv=LeaveOneOut()) != y)
        cv = np.mean(cross_val_predict(make(), X, y, cv=skf) != y)
        rows.append({"C": C, "support vectors": n_sv, "SV fraction": n_sv / n, "training error": np.mean(model.predict(X) != y), "10-fold error": cv, "LOO error": loo})
    df = pd.DataFrame(rows)
    print(df.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print("Proposition 8.8 (LOO error <= SV fraction) holds for every C:", bool((df["LOO error"] <= df["SV fraction"] + 1e-12).all()))
    i = int(df["10-fold error"].idxmin())
    se = np.sqrt(df.loc[i, "10-fold error"] * (1 - df.loc[i, "10-fold error"]) / n)
    j = int(np.flatnonzero(df["10-fold error"] <= df.loc[i, "10-fold error"] + se)[0])
    print(f"minimum of the 10-fold error at C = {df.loc[i, 'C']:g} ({df.loc[i, '10-fold error']:.3f}); standard error {se:.3f}; one-standard-error rule: C = {df.loc[j, 'C']:g}")


solution_8_6()

# %% [markdown]
# With the four standardized features the two species overlap only slightly: the training error is between $2\%$ and $6\%$ for every $C$, and the number of support vectors falls from $72$ of $100$ at $C = 0.01$ to $9$ at $C = 100$. The leave-one-out error is below the fraction of support vectors for every $C$ (Proposition 8.8): the bound is loose for strong regularization ($0.07$ against $0.72$ at $C = 0.01$) and less so for weak regularization ($0.03$ against $0.09$ at $C = 100$). The $10$-fold error has its minimum at $C = 10$ ($0.04$, with a standard error of $0.02$) and stays within one standard error of it for every value of the grid except the smallest ($C = 0.01$, error $0.07$); the one-standard-error rule therefore picks the most regularized of the others, $C = 0.03$ ($10$-fold error $0.05$, $52$ support vectors). With $100$ flowers a difference of one flower is $1\%$: the data do not distinguish between these values of $C$, and the choice should be made on other grounds (simplicity, the margin, stability).

# %%
def solution_8_7():
    from sklearn.datasets import load_breast_cancer
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC

    bc = load_breast_cancer(as_frame=True)
    X, y01 = bc.data.to_numpy(), (1 - bc.target).to_numpy()
    Xtr, _, ytr, _ = train_test_split(X, y01, test_size=0.25, random_state=SEED, stratify=y01)
    Z = StandardScaler().fit_transform(Xtr)
    s = 2.0 * ytr - 1
    K = Z @ Z.T

    def smo(K, y, C, tol=1e-9, second_order=False, max_iter=500_000):
        n = len(y)
        alpha, G = np.zeros(n), -np.ones(n)
        for it in range(1, max_iter + 1):
            e = -y * G
            up = ((y == 1) & (alpha < C)) | ((y == -1) & (alpha > 0))
            low = ((y == 1) & (alpha > 0)) | ((y == -1) & (alpha < C))
            i = np.flatnonzero(up)[np.argmax(e[up])]
            if second_order:
                cand = np.flatnonzero(low & (e < e[i]))
                if len(cand) == 0:
                    break
                a_it = np.maximum(K[i, i] + np.diag(K)[cand] - 2 * K[i, cand], 1e-12)
                j = cand[np.argmin(-(e[i] - e[cand]) ** 2 / a_it)]
                gap = e[i] - e[np.flatnonzero(low)[np.argmin(e[low])]]            # the stopping rule stays the maximal violation
            else:
                j = np.flatnonzero(low)[np.argmin(e[low])]
                gap = e[i] - e[j]
            if gap <= tol:
                break
            a = max(K[i, i] + K[j, j] - 2 * K[i, j], 1e-12)
            t_i = (C - alpha[i]) if y[i] == 1 else alpha[i]
            t_j = alpha[j] if y[j] == 1 else (C - alpha[j])
            t = min((e[i] - e[j]) / a, t_i, t_j)
            d_i, d_j = y[i] * t, -y[j] * t
            alpha[i] += d_i
            alpha[j] += d_j
            G += (y * y[i]) * K[:, i] * d_i + (y * y[j]) * K[:, j] * d_j
        return alpha, it

    rows = []
    for C in [0.1, 1, 10]:
        a1, it1 = smo(K, s, C)
        a2, it2 = smo(K, s, C, second_order=True)
        ref = SVC(kernel="linear", C=C, tol=1e-9).fit(Z, s)
        w1, w2 = (a1 * s) @ Z, (a2 * s) @ Z
        rows.append({"C": C, "maximal violation": it1, "second order": it2, "SVC (libsvm) n_iter_": int(np.ravel(ref.n_iter_)[0]),
                     "rel. diff. of w (1st order)": np.linalg.norm(w1 - ref.coef_.ravel()) / np.linalg.norm(ref.coef_),
                     "rel. diff. of w (2nd order)": np.linalg.norm(w2 - ref.coef_.ravel()) / np.linalg.norm(ref.coef_)})
    print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:.2e}" if v < 1e-2 else f"{v:.4g}"))


solution_8_7()

# %% [markdown]
# Both versions converge to the same classifier (relative difference of $\mathbf{w}$ below $5\cdot 10^{-6}$ in all cases, limited by the tolerance of the reference solver). The second-order choice of the pair reduces the number of iterations substantially: $2{,}072$ against $3{,}216$ at $C = 0.1$, $9{,}890$ against $20{,}899$ at $C = 1$ and $19{,}077$ against $65{,}743$ at $C = 10$, a reduction by a factor of $1.6$ to $3.4$ that grows with $C$. The counts are close to those of libsvm ($2{,}117$, $9{,}524$, $20{,}452$), which uses the same criterion with a slightly different stopping rule. Each iteration is a little more expensive (it evaluates the criterion for all the candidates $t$, an $O(n)$ computation that is of the same order as the update of the gradient), so the reduction in iterations is a reduction of the time as well.

# %%
def solution_8_8():
    from sklearn.datasets import load_breast_cancer
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler

    bc = load_breast_cancer(as_frame=True)
    X, y01 = bc.data.to_numpy(), (1 - bc.target).to_numpy()
    Xtr, _, ytr, _ = train_test_split(X, y01, test_size=0.25, random_state=SEED, stratify=y01)
    Z = StandardScaler().fit_transform(Xtr)
    s = 2.0 * ytr - 1
    n = len(s)
    A = np.c_[np.ones(n), Z]                                            # the intercept is inside w (and penalized)
    C = 1.0
    lam = 1 / (n * C)
    f = lambda w: 0.5 * lam * w @ w + np.mean(np.maximum(0, 1 - s * (A @ w)))

    # exact minimum by dual coordinate descent
    rng = np.random.default_rng(SEED)
    alpha, w = np.zeros(n), np.zeros(A.shape[1])
    q = np.einsum("ij,ij->i", A, A)
    for sweep in range(1, 5001):
        for i in rng.permutation(n):
            g = s[i] * (w @ A[i]) - 1
            new = min(max(alpha[i] - g / q[i], 0.0), C)
            w += (new - alpha[i]) * s[i] * A[i]
            alpha[i] = new
        if sweep % 10 == 0 and (0.5 * w @ w + C * np.maximum(0, 1 - s * (A @ w)).sum() - alpha.sum() + 0.5 * w @ w) / (n * C) < 1e-9:
            break
    f_star = f(w)

    total = 200_000                                                     # examples processed, the same for every batch size
    epochs_marks = [1, 2, 5, 10, 20, 50, 100, 200, 400]
    results = {}
    for B in [1, 8, 64, 426]:
        rng = np.random.default_rng(SEED)
        radius = np.sqrt(2 / lam)
        v = np.zeros(A.shape[1])
        steps = total // B
        marks = {int(round(e * n / B)): e for e in epochs_marks if round(e * n / B) >= 1 and round(e * n / B) <= steps}
        gaps = {}
        for k in range(1, steps + 1):
            idx = rng.choice(n, size=B, replace=False) if B < n else np.arange(n)
            viol = s[idx] * (A[idx] @ v) < 1
            g = lam * v - (s[idx][viol, None] * A[idx][viol]).sum(axis=0) / B
            v = v - g / (lam * k)
            nv = np.linalg.norm(v)
            if nv > radius:
                v *= radius / nv
            if k in marks:
                gaps[marks[k]] = f(v) - f_star
        results[B] = gaps
    table = pd.DataFrame(results).T
    table.index.name = "batch size B"
    print(f"f* = {f_star:.6f}; suboptimality of the last iterate after the given number of epochs")
    print(table.to_string(float_format=lambda v: f"{v:.2e}"))
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    for B, color, marker in zip(results, [ORANGE, GREEN, BLUE, VERMILION], ["s", "^", "o", "D"]):
        e = np.array(list(results[B])); g = np.array(list(results[B].values()))
        ax.loglog(e, g, color=color, marker=marker, lw=1.8, ms=5, label=f"$B = {B}$")
        if len(e) >= 4:
            sel = e >= 10
            print(f"B = {B}: slope of the last-iterate gap against the epochs (epochs >= 10): {np.polyfit(np.log(e[sel]), np.log(g[sel]), 1)[0]:.2f}")
    ax.set(xlabel="epochs", ylabel=r"suboptimality $f - f^\ast$", title="Mini-batch subgradient method")
    ax.legend(frameon=False)
    fig.tight_layout()
    plt.show()


solution_8_8()

# %% [markdown]
# At an equal number of epochs, the batch sizes $B = 1, 8, 64$ are not distinguishable within the noise of a single run: after $200$ epochs the suboptimality of the last iterate is between $1.5\cdot 10^{-3}$ and $4.0\cdot 10^{-3}$ for the three and between $7\cdot 10^{-4}$ and $1.3\cdot 10^{-3}$ after $400$ epochs. The slopes of the last-iterate gap against the epochs are $-0.84$, $-0.98$ and $-0.91$, close to the $-1$ of the $O(1/k)$ rate of Theorem 8.6. The contrast with Section 7.7.1 is instructive: there each batch size had its own tuned step size, and the best step grew with $B$, which made the larger batches more efficient per epoch. Here the step $1/(\lambda k)$ is *fixed by the strong convexity*, with no learning rate to tune, so a larger batch only reduces the variance of the gradient, which is not what limits the speed of this method on a problem of $426$ examples. The full batch ($B = 426$, which is the deterministic subgradient method) starts much worse (suboptimality $23$ after two epochs, because the first steps are huge: $1/(\lambda k)$ is $426$ at $k = 1$) but catches up: $2.3\cdot 10^{-3}$ after $100$ epochs. Its apparent slope of $-1.7$ is that recovery from a bad start, not an asymptotic rate.

# %%
def solution_8_9():
    import time

    from sklearn.datasets import load_breast_cancer
    from sklearn.model_selection import LeaveOneOut, cross_val_predict, train_test_split
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC

    bc = load_breast_cancer(as_frame=True)
    X, y01 = bc.data.to_numpy(), (1 - bc.target).to_numpy()
    Xtr, Xte, ytr, yte = train_test_split(X, y01, test_size=0.25, random_state=SEED, stratify=y01)
    make = lambda: make_pipeline(StandardScaler(), SVC(kernel="linear", C=0.1, tol=1e-6))
    rows = []
    t0 = time.perf_counter()
    for n in [50, 100, 200, 426]:
        draws = 1 if n == len(ytr) else 30                              # n = 426 is the whole training set: a single draw
        out = []
        for d in range(draws):
            if n == len(ytr):
                Xs, ys = Xtr, ytr
            else:
                Xs, _, ys, _ = train_test_split(Xtr, ytr, train_size=n, stratify=ytr, random_state=SEED + d)
            model = make().fit(Xs, ys)
            loo = np.mean(cross_val_predict(make(), Xs, ys, cv=LeaveOneOut()) != ys)
            out.append((len(model[-1].support_) / n, loo, np.mean(model.predict(Xte) != yte)))
        out = np.array(out)
        rows.append({"n": n, "draws": draws, "SV fraction": out[:, 0].mean(), "SV fraction (sd)": out[:, 0].std(), "LOO error": out[:, 1].mean(),
                     "LOO error (sd)": out[:, 1].std(), "test error": out[:, 2].mean(), "test error (sd)": out[:, 2].std()})
    df = pd.DataFrame(rows)
    print(df.to_string(index=False, float_format=lambda v: f"{v:.4f}"), f"\n(elapsed {time.perf_counter() - t0:.0f} s)")
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    for col, color, marker, lab in [("SV fraction", PURPLE, "D", "fraction of support vectors"), ("LOO error", BLUE, "o", "leave-one-out error"), ("test error", VERMILION, "^", "test error")]:
        ax.errorbar(df["n"], df[col], yerr=df[col + " (sd)"], color=color, marker=marker, lw=1.8, capsize=3, label=lab)
    ax.set(xscale="log", yscale="log", xlabel="training-set size $n$", ylabel="fraction", title="Breast Cancer, $C = 0.1$")
    ax.set_xticks(df["n"]); ax.set_xticklabels(df["n"]); ax.minorticks_off()
    ax.legend(frameon=False)
    fig.tight_layout()
    plt.show()


solution_8_9()

# %% [markdown]
# The fraction of support vectors decreases with $n$: $25\%$, $20\%$, $15\%$ and $12\%$ for $n = 50, 100, 200, 426$ (a decrease by a factor of $2.1$ for a factor $8.5$ in $n$, roughly like $n^{-0.35}$). The leave-one-out error and the test error decrease too, from $4.5\%$ and $4.6\%$ at $n = 50$ to $2.6\%$ and $2.1\%$ at $n = 426$, and their standard deviations over the draws shrink from about $2\%$ to $1\%$. The leave-one-out error is, on average, a good (slightly pessimistic for $n\ge 100$) estimate of the test error, and both are far below the fraction of support vectors: the bound of Proposition 8.8 is correct in every case but is $4.6$ to $5.6$ times larger than the quantity it bounds. That a smaller training set has proportionally more support vectors is plausible, since the margin of a sparse sample is crossed by a larger fraction of its points, but we have not tested this explanation. The test error of the $n = 426$ row is that of the single model of Section 8.6 ($2.1\%$ at $C = 0.1$), and the corresponding standard deviations are zero because there is only one draw.

# %%
def solution_8_10():
    from scipy.stats import t as t_dist
    from sklearn.datasets import load_diabetes
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import GridSearchCV, KFold, train_test_split
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVR

    d = load_diabetes()
    J, n_test = 20, 111
    n_train = len(d.target) - n_test
    rows = []
    for j in range(J):
        Xtr, Xte, ytr, yte = train_test_split(d.data, d.target, test_size=n_test, random_state=1000 + j)
        kf = KFold(5, shuffle=True, random_state=SEED)
        svr = GridSearchCV(make_pipeline(StandardScaler(), SVR(kernel="linear", epsilon=50, tol=1e-4)), {"svr__C": np.logspace(-1, 2, 7)},
                           cv=kf, scoring="neg_root_mean_squared_error").fit(Xtr, ytr)
        ridge = GridSearchCV(make_pipeline(StandardScaler(), Ridge()), {"ridge__alpha": np.logspace(-2, 3, 11)}, cv=kf, scoring="neg_root_mean_squared_error").fit(Xtr, ytr)
        r = lambda m: np.sqrt(np.mean((m.predict(Xte) - yte) ** 2))
        rows.append({"SVR": r(svr), "ridge": r(ridge)})
    df = pd.DataFrame(rows)
    diff = (df["SVR"] - df["ridge"]).to_numpy()
    t_stat = diff.mean() / np.sqrt((1 / J + n_test / n_train) * diff.var(ddof=1))
    p = 2 * t_dist.sf(abs(t_stat), J - 1)
    print(f"test RMSE over {J} splits: SVR {df['SVR'].mean():.2f} (sd {df['SVR'].std():.2f}), ridge {df['ridge'].mean():.2f} (sd {df['ridge'].std():.2f})")
    print(f"paired difference SVR - ridge: mean {diff.mean():.3f}, sd {diff.std(ddof=1):.3f}; SVR better in {int((diff < 0).sum())} of {J} splits")
    print(f"corrected resampled t = {t_stat:.2f} with {J - 1} degrees of freedom, p = {p:.3f}; (naive t = {diff.mean() / np.sqrt(diff.var(ddof=1) / J):.2f})")


solution_8_10()

# %% [markdown]
# Over $20$ random splits the test RMSE is $55.23$ ($\pm 3.21$ across splits) for SVR with $\varepsilon = 50$ and $55.07$ ($\pm 3.42$) for ridge. The paired difference has mean $0.15$ and standard deviation $0.64$, and SVR is better in $8$ of the $20$ splits. The naive paired $t$ statistic is $1.08$, and the corrected resampled statistic of Section 5.5.2, which accounts for the overlap between the training sets, is $0.39$ with $19$ degrees of freedom ($p = 0.70$): **the data do not allow us to conclude anything**, and the difference of $0.15$ is a small fraction of the variation across splits ($3.2$). As in Section 8.8.2, the $\varepsilon$-insensitive loss changes the *sparsity* of the solution but not its accuracy on this problem, and a comparison on a single split (the $53.0$ of the chapter against $53.3$ for ridge) would have been misleading in either direction.

# %% [markdown]
# ## C.9 Chapter 9
#
# ### Manual exercises
#
# **Solution 9.1 — Kernel or not?**
#
# (a) $(xz)^2 = x^2\cdot z^2$ is the inner product of the one-dimensional features $\phi(x) = x^2$: a kernel. (b) $-(x - z)^2$ is not a kernel: for the points $0$ and $1$ the Gram matrix is $\begin{pmatrix}0&-1\\-1&0\end{pmatrix}$, with the eigenvalues $\pm1$; the negative one violates Theorem 9.1. (c) $\cos(x - z) = \cos x\cos z + \sin x\sin z$ is the inner product of $\boldsymbol\phi(x) = (\cos x, \sin x)$: a kernel. (d) $\max(x, z)$ is not a kernel: for the points $1$ and $2$ the Gram matrix is $\begin{pmatrix}1&2\\2&2\end{pmatrix}$, with determinant $2 - 4 = -2 < 0$, so one eigenvalue is negative. (e) $\min(x, z)$ is a kernel: $\min(x, z) = \int_0^\infty\mathbb{I}[t\le x]\mathbb{I}[t\le z]\,dt$ is the inner product in $L^2(0, \infty)$ of $\phi(x) = \mathbb{I}[\cdot\le x]$; equivalently $\sum_{i,j}c_ic_j\min(x_i, x_j) = \int_0^\infty\big(\sum_ic_i\mathbb{I}[t\le x_i]\big)^2dt\ge 0$.
#
# **Solution 9.2 — The feature space of the polynomial kernel.**
#
# (a) Expanding, $(\mathbf{x}^\top\mathbf{z} + c)^2 = \sum_ix_i^2z_i^2 + 2\sum_{i<j}x_ix_jz_iz_j + 2c\sum_ix_iz_i + c^2$, which is $\boldsymbol\phi(\mathbf{x})^\top\boldsymbol\phi(\mathbf{z})$ for $\boldsymbol\phi(\mathbf{x}) = \big(x_i^2\ (d),\ \sqrt2\,x_ix_j\ (i < j;\ \tfrac{d(d - 1)}2),\ \sqrt{2c}\,x_i\ (d),\ c\big)$, with $d + \frac{d(d - 1)}2 + d + 1 = \frac{(d + 1)(d + 2)}2$ coordinates. (b) A monomial of degree at most $p$ in $d$ variables is a vector of exponents $(e_1, \dots, e_d)$ with $\sum_le_l\le p$; adding the slack $e_0 = p - \sum_le_l\ge 0$ puts these in one-to-one correspondence with the non-negative integer solutions of $e_0 + e_1 + \dots + e_d = p$, of which there are $\binom{p + d}{d} = \binom{d + p}{p}$ (stars and bars). For $d = 30$: $\binom{32}{2} = 496$, $\binom{33}{3} = 5{,}456$ and $\binom{35}{5} = 324{,}632$ for $p = 2, 3, 5$. (c) $\lVert\boldsymbol\phi(\mathbf{x}) - \boldsymbol\phi(\mathbf{z})\rVert^2 = k(\mathbf{x}, \mathbf{x}) + k(\mathbf{z}, \mathbf{z}) - 2k(\mathbf{x}, \mathbf{z})$. With $c = 1$, $\mathbf{x} = (1, 0)$ and $\mathbf{z} = (1, 1)$: $k(\mathbf{x}, \mathbf{x}) = (1 + 1)^2 = 4$, $k(\mathbf{z}, \mathbf{z}) = (2 + 1)^2 = 9$ and $k(\mathbf{x}, \mathbf{z}) = (1 + 1)^2 = 4$, so the squared distance is $4 + 9 - 8 = 5$ and the cosine of the angle is $k(\mathbf{x}, \mathbf{z})/\sqrt{k(\mathbf{x}, \mathbf{x})k(\mathbf{z}, \mathbf{z})} = 4/6 = \tfrac23$.
#
# **Solution 9.3 — Kernel ridge regression by hand, and the leave-one-out shortcut.**
#
# (a) $\mathbf{K} + \mathbf{I} = \begin{pmatrix}2&1&1\\1&3&2\\1&2&4\end{pmatrix}$ and $\hat{\boldsymbol\alpha} = (\mathbf{K} + \mathbf{I})^{-1}\mathbf{y} = \frac1{13}(8\cdot 3 - 2\cdot 3 - 5,\ -2\cdot 3 + 7\cdot 3 - 3\cdot 5,\ -3 - 9 + 25) = \frac1{13}(13, 0, 13) = (1, 0, 1)$. Check: $(\mathbf{K} + \mathbf{I})(1, 0, 1)^\top = (3, 3, 5)^\top = \mathbf{y}$. So $\hat f(x) = \min(1, x) + \min(3, x)$, with fitted values $\mathbf{K}\hat{\boldsymbol\alpha} = (2, 3, 4)$ and residuals $(1, 0, 1) = \lambda\hat{\boldsymbol\alpha}$. (b) $\lVert\hat f\rVert^2_{\mathcal{H}} = \hat{\boldsymbol\alpha}^\top\mathbf{K}\hat{\boldsymbol\alpha} = K_{11} + 2K_{13} + K_{33} = 1 + 2 + 3 = 6$. (c) $\mathbf{H}_\lambda = \mathbf{K}(\mathbf{K} + \mathbf{I})^{-1} = \mathbf{I} - (\mathbf{K} + \mathbf{I})^{-1}$, so $(\mathbf{H}_\lambda)_{ii} = 1 - \frac{8}{13}, 1 - \frac7{13}, 1 - \frac5{13} = \frac5{13}, \frac6{13}, \frac8{13}$ and the leave-one-out errors $e_i/(1 - H_{ii})$ are $\frac{1}{8/13} = \frac{13}8 = 1.625$, $\frac0{7/13} = 0$ and $\frac1{5/13} = \frac{13}5 = 2.6$ (the leave-one-out mean squared error is $3.13$). *Check for the first point:* without $x = 1$ the data are $x = 2, 3$ with $y = 3, 5$, the Gram matrix is $\begin{pmatrix}2&2\\2&3\end{pmatrix}$, $\mathbf{K}' + \mathbf{I} = \begin{pmatrix}3&2\\2&4\end{pmatrix}$ with the inverse $\frac18\begin{pmatrix}4&-2\\-2&3\end{pmatrix}$, so $\boldsymbol\alpha' = \frac18(12 - 10,\ -6 + 15) = (\tfrac14, \tfrac98)$ and the prediction at $x = 1$ is $\tfrac14\min(2, 1) + \tfrac98\min(3, 1) = \tfrac{11}8 = 1.375$: the error is $3 - 1.375 = 1.625 = \tfrac{13}8$, as given by the formula.
#
# **Solution 9.4 — The two ends of the bandwidth.**
#
# (a) By Gershgorin's theorem every eigenvalue of $\mathbf{K}$ lies in a disc centered at a diagonal entry $K_{ii} = 1$ with radius $\sum_{j\ne i}K_{ij}\le(n - 1)e^{-\gamma d_{\min}^2}$, so $\lambda_{\min}\ge 1 - (n - 1)e^{-\gamma d_{\min}^2}$, which is positive as soon as $e^{-\gamma d_{\min}^2} < 1/(n - 1)$, that is $\gamma > \ln(n - 1)/d_{\min}^2$. (b) For $\gamma\to\infty$ every off-diagonal entry tends to $0$ and $\mathbf{K}\to\mathbf{I}$, so $\hat{\boldsymbol\alpha}\to(\mathbf{I} + \lambda\mathbf{I})^{-1}\mathbf{y} = \mathbf{y}/(1 + \lambda)$ and the fitted values $\mathbf{K}\hat{\boldsymbol\alpha}\to\mathbf{y}/(1 + \lambda)$. At a point $\mathbf{x}$ outside the sample $k(\mathbf{x}_i, \mathbf{x}) = e^{-\gamma\lVert\mathbf{x}_i - \mathbf{x}\rVert^2}\to 0$ for every $i$, so $\hat f(\mathbf{x}) = \sum_i\hat\alpha_ik(\mathbf{x}_i, \mathbf{x})\to 0$: after adding back the mean, the prediction is the mean of the training responses. The model has memorized the training set (it even reproduces it up to the factor $1/(1 + \lambda)$) and knows nothing about any other point. (c) The SVM behaves in the same way: for $\gamma\ge 1$ on Breast Cancer the Gram matrix has its eigenvalues between $0.64$ and $1.76$ (Section 9.3.3), every patient is its own support vector ($426$ of $426$), and for a new patient all the kernel values are near $0$, so that the score is the intercept $\hat b$, whose sign is that of the majority class: every test patient is classified benign.
#
# **Solution 9.5 — Random Fourier features.**
#
# (a) $T = 2\cos^2(wx + b) = 1 + \cos(2wx + 2b)$. For any fixed $w$, $2wx + 2b$ modulo $2\pi$ is uniform on $[0, 2\pi]$ when $b$ is, so $\cos(2wx + 2b)$ has the mean $0$ and the variance $\mathbb{E}\cos^2\theta = \tfrac12$ for $\theta$ uniform. Hence $\mathbb{E}\,T = 1 = k(x, x)$ and $\operatorname{Var}\,T = \tfrac12$. (b) The average of $D$ independent copies has the variance $\frac1{2D}$; a standard deviation of $0.01$ needs $\frac1{2D} = 10^{-4}$, that is $D = 5{,}000$. (c) Chebyshev: $\mathbb{P}(\lvert\bar T - 1\rvert\ge 0.1)\le\frac{1/(2D)}{0.01} = \frac{50}{D}\le 0.05$ for $D\ge 1{,}000$. Hoeffding (Theorem 9.7 (ii), for a single pair): $2e^{-D\cdot 0.01/8}\le 0.05$ for $D\ge 800\ln 40 = 2{,}951$. Hoeffding needs three times more features here, because it uses only the range of $T$ ($[-2, 2]$) and not its variance ($\tfrac12$); in exchange it extends, with a union bound, to all the pairs of a sample with an exponentially small failure probability, which Chebyshev's polynomial tail does not.
#
# ### Python exercises

# %%
def solution_9_6():
    from sklearn.datasets import load_breast_cancer
    from sklearn.metrics.pairwise import laplacian_kernel, linear_kernel, polynomial_kernel, rbf_kernel, sigmoid_kernel
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler

    bc = load_breast_cancer()
    Xtr, _, _, _ = train_test_split(bc.data, bc.target, test_size=0.25, random_state=SEED, stratify=bc.target)
    Z = StandardScaler().fit_transform(Xtr)[:200]
    raw = Xtr[:200] / Xtr.max(axis=0)                                    # non-negative features in [0, 1]

    def rel_min_eig(K):
        ev = np.linalg.eigvalsh((K + K.T) / 2)
        return ev.min() / ev.max(), int(np.sum(ev < -1e-10 * ev.max()))

    cos = (Z @ Z.T) / np.outer(np.linalg.norm(Z, axis=1), np.linalg.norm(Z, axis=1))
    hist = np.array([[np.minimum(a, b).sum() for b in raw] for a in raw])
    cands = {"linear": linear_kernel(Z), "polynomial (x.z + 1)^2": polynomial_kernel(Z, degree=2, gamma=1, coef0=1),
             "Gaussian (gamma = 0.01)": rbf_kernel(Z, gamma=0.01), "Laplacian (gamma = 0.01)": laplacian_kernel(Z, gamma=0.01),
             "cosine similarity": cos, "histogram intersection (raw / max)": hist,
             "tanh(0.01 x.z - 1)": sigmoid_kernel(Z, gamma=0.01, coef0=-1), "tanh(0.01 x.z)": sigmoid_kernel(Z, gamma=0.01, coef0=0),
             "tanh(0.01 x.z + 1)": sigmoid_kernel(Z, gamma=0.01, coef0=1)}
    rows = []
    for name, K in cands.items():
        r, neg = rel_min_eig(K)
        rows.append({"function": name, "smallest / largest eigenvalue": r, "negative eigenvalues": neg, "kernel?": "yes" if neg == 0 else "NO"})
    print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:.2e}"))


solution_9_6()

# %% [markdown]
# The linear, polynomial, Gaussian and Laplacian kernels, the cosine similarity and the histogram intersection are positive semidefinite: the smallest eigenvalue relative to the largest is at the level of rounding errors ($\lvert\cdot\rvert\le 2\cdot 10^{-16}$) or positive, with no negative eigenvalue beyond the tolerance. The three sigmoid functions are not kernels: $\tanh(0.01\,\mathbf{x}^\top\mathbf{z} - 1)$ has $13$ negative eigenvalues among $200$ (the smallest is $-10.8$ times the largest, an enormous violation), $\tanh(0.01\,\mathbf{x}^\top\mathbf{z})$ has $161$ and $\tanh(0.01\,\mathbf{x}^\top\mathbf{z} + 1)$ has $110$ (with relative smallest eigenvalues of only $-3\cdot 10^{-2}$ and $-8\cdot 10^{-3}$). The size of the violation is not the point: a single negative eigenvalue is enough to refute a kernel, and the sigmoid becomes "nearly" positive semidefinite only when its scale makes it nearly linear.

# %%
def solution_9_7():
    from sklearn.datasets import load_diabetes
    from sklearn.kernel_ridge import KernelRidge
    from sklearn.metrics.pairwise import laplacian_kernel, rbf_kernel
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler

    d = load_diabetes()
    Xtr, Xte, ytr, yte = train_test_split(d.data, d.target, test_size=0.25, random_state=SEED)
    sc = StandardScaler().fit(Xtr)
    Z, Zt = sc.transform(Xtr), sc.transform(Xte)
    ym = ytr.mean()
    yc = ytr - ym

    def loo_grid(K, yc, lams):
        mu, U = np.linalg.eigh(K)
        uy = U.T @ yc
        out = []
        for lam in lams:
            sh = mu / (mu + lam)
            resid = yc - U @ (sh * uy)
            h = (U**2) @ sh
            out.append(np.sqrt(np.mean((resid / (1 - h)) ** 2)))
        return np.array(out)

    lams = 10.0 ** np.arange(-3, 4, 0.5)
    rows = []
    for kname, kern, gammas in [("Gaussian", rbf_kernel, [0.001, 0.003, 0.01, 0.03, 0.1]), ("Laplacian", laplacian_kernel, [0.0003, 0.001, 0.003, 0.01, 0.03])]:
        for g in gammas:
            K = kern(Z, gamma=g)
            loo = loo_grid(K, yc, lams)
            j = int(np.argmin(loo))
            mu = np.linalg.eigvalsh(K)
            alpha = np.linalg.solve(K + lams[j] * np.eye(len(yc)), yc)
            pred = kern(Zt, Z, gamma=g) @ alpha + ym
            skl = KernelRidge(alpha=lams[j], kernel="precomputed").fit(K, yc).predict(kern(Zt, Z, gamma=g)) + ym
            rows.append({"kernel": kname, "gamma": g, "lambda": lams[j], "LOO RMSE": loo[j], "df": np.sum(mu / (mu + lams[j])),
                         "test RMSE": np.sqrt(np.mean((pred - yte) ** 2)), "max |ours - sklearn|": np.abs(pred - skl).max()})
    df = pd.DataFrame(rows)
    print(df.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    for kname in ["Gaussian", "Laplacian"]:
        b = df[df["kernel"] == kname].sort_values("LOO RMSE").iloc[0]
        print(f"best {kname}: gamma = {b['gamma']:g}, lambda = {b['lambda']:.3g}, LOO RMSE {b['LOO RMSE']:.2f}, df {b['df']:.1f}, test RMSE {b['test RMSE']:.2f}")


solution_9_7()

# %% [markdown]
# Our kernel ridge regression agrees with `KernelRidge` of scikit-learn to $10^{-10}$ in all cases. The best Gaussian model by the leave-one-out error has $\gamma = 0.01$, $\lambda = 0.32$, a leave-one-out RMSE of $55.51$, $18.7$ degrees of freedom and a test RMSE of $51.66$; the best Laplacian model has $\gamma = 0.001$, $\lambda = 0.032$, a leave-one-out RMSE of $55.88$ (slightly worse), $34.3$ degrees of freedom and a test RMSE of $51.44$ (slightly better). The two differences, $0.4$ in one direction and $0.2$ in the other, are far below what $331$ or $111$ patients resolve: the two kernels are indistinguishable on this problem. They do differ in flexibility: the Laplacian kernel produces rougher functions, and needs about $34$ effective parameters to reach the same leave-one-out error that the Gaussian reaches with $19$, and ridge regression with $10$ (Section 9.5.2).

# %%
def solution_9_8():
    from sklearn.datasets import load_wine
    from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC

    wine = load_wine()
    Xtr, Xte, ytr, yte = train_test_split(wine.data, wine.target, test_size=0.25, random_state=SEED, stratify=wine.target)
    sd = pd.Series(Xtr.std(axis=0), index=wine.feature_names)
    print(f"{len(ytr)} training wines, {len(yte)} test wines; standard deviations of the features: from {sd.min():.3g} ({sd.idxmin()}) to {sd.max():.3g} ({sd.idxmax()})")
    std = StandardScaler().fit(Xtr)
    versions = {"raw": (Xtr, Xte), "standardized": (std.transform(Xtr), std.transform(Xte)), "divided by the maximum": (Xtr / Xtr.max(axis=0), Xte / Xtr.max(axis=0))}
    C_grid, g_grid = 10.0 ** np.arange(-2, 4), 10.0 ** np.arange(-9, 1.01, 1)
    skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
    maps, rows = {}, []
    for name, (A, At) in versions.items():
        gs = GridSearchCV(SVC(kernel="rbf", tol=1e-4), {"C": C_grid, "gamma": g_grid}, cv=skf, scoring="accuracy").fit(A, ytr)
        maps[name] = gs.cv_results_["mean_test_score"].reshape(len(C_grid), len(g_grid))
        rows.append({"features": name, "C": gs.best_params_["C"], "gamma": gs.best_params_["gamma"], "5-fold accuracy": gs.best_score_, "test accuracy": gs.score(At, yte),
                     "support vectors": len(gs.best_estimator_.support_), "cells with accuracy >= 0.9": int((maps[name] >= 0.9).sum())})
    print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 3.9), sharey=True)
    for ax, (name, m) in zip(axes, maps.items()):
        im = ax.imshow(m, origin="lower", cmap="Blues", vmin=0.3, vmax=1.0, aspect="auto")
        ax.set_xticks(range(0, len(g_grid), 2)); ax.set_xticklabels([f"$10^{{{int(np.log10(g_grid[i]))}}}$" for i in range(0, len(g_grid), 2)])
        ax.set_yticks(range(len(C_grid))); ax.set_yticklabels([f"$10^{{{int(np.log10(c))}}}$" for c in C_grid])
        ax.set(xlabel=r"$\gamma$", title=name); ax.grid(False)
    axes[0].set_ylabel("$C$")
    fig.colorbar(im, ax=axes, label="5-fold accuracy", shrink=0.9)
    plt.show()


solution_9_8()

# %% [markdown]
# The standard deviations of the $13$ features range from $0.12$ (`nonflavanoid_phenols`) to $304$ (`proline`), and the next one, magnesium, is around $14$: in raw units the squared distance between two wines is dominated by the proline and, much less, by the magnesium, and the Gaussian kernel is essentially a kernel on these two features. The consequence is visible in the first map of the figure: the best $5$-fold accuracy on the raw features is only $0.880$ (for $C = 1000$ and $\gamma = 10^{-5}$), and *no* cell of the grid reaches $0.9$ (the test accuracy of that pair, $0.956$, is better than its cross-validation accuracy, which with $45$ test wines is a matter of luck). With the standardized features the best $5$-fold accuracy is $0.993$ ($C = 1$, $\gamma = 0.01$), $15$ cells of the grid reach $0.9$, and the test accuracy is $1.000$ ($73$ support vectors); with the features divided by their maximum it is $0.985$ ($C = 1$, $\gamma = 10$, a larger $\gamma$ because the features are in $[0, 1]$), $19$ cells reach $0.9$, and the test accuracy is $0.978$. The two sensible scalings shift the good region along the $\gamma$ axis by three orders of magnitude, which is why $\gamma$ cannot be chosen without looking at the scale, and the raw features make the problem hard for a reason that has nothing to do with the data: the kernel is sensitive to units.

# %%
def solution_9_9():
    from sklearn.datasets import load_digits
    from sklearn.kernel_approximation import Nystroem, RBFSampler
    from sklearn.metrics.pairwise import rbf_kernel
    from sklearn.model_selection import train_test_split
    from sklearn.svm import SVC, LinearSVC

    dg = load_digits()
    Xtr, Xte, ytr, yte = train_test_split(dg.data, dg.target, test_size=0.25, random_state=SEED, stratify=dg.target)
    A, At = Xtr / 16, Xte / 16
    sub = np.arange(300)
    sizes = [25, 50, 100, 200, 400, 800]
    rows = []
    for g in [0.03, 0.1, 0.316]:
        exact = SVC(kernel="rbf", gamma=g, C=10, tol=1e-4).fit(A, ytr).score(At, yte)
        K_sub = rbf_kernel(A[sub], gamma=g)
        for m in sizes:
            for method in ["Nystroem", "random Fourier features"]:
                feat = (Nystroem(gamma=g, n_components=m, random_state=SEED) if method == "Nystroem" else RBFSampler(gamma=g, n_components=m, random_state=SEED)).fit(A)
                F = feat.transform(A[sub])
                lin = LinearSVC(C=10, max_iter=20_000).fit(feat.transform(A), ytr)
                rows.append({"gamma": g, "method": method, "components": m, "mean |error| of K": np.abs(F @ F.T - K_sub).mean(),
                             "test accuracy": lin.score(feat.transform(At), yte), "exact SVM": exact})
    df = pd.DataFrame(rows)
    print(df.pivot_table(index=["gamma", "components"], columns="method", values=["mean |error| of K", "test accuracy"]).to_string(float_format=lambda v: f"{v:.4f}"))
    for g in [0.03, 0.1, 0.316]:
        for method in ["Nystroem", "random Fourier features"]:
            d = df[(df["gamma"] == g) & (df["method"] == method)]
            ok = d[d["test accuracy"] >= d["exact SVM"] - 0.005]
            print(f"gamma = {g}: {method}: smallest number of components within 0.5% of the exact accuracy {d['exact SVM'].iloc[0]:.4f}: "
                  f"{int(ok['components'].min()) if len(ok) else 'none up to 800'}")


solution_9_9()

# %% [markdown]
# For $\gamma = 0.03$ and $0.1$ the Nyström features reach the accuracy of the exact SVM ($0.991$) within $0.5\%$ with $200$ and $400$ landmarks, and the Fourier features with $400$ and $200$ components: the two are comparable at these bandwidths, and the single-seed comparison is too noisy to say more (the accuracy is not monotone in the number of components, because each size draws different random features). For $\gamma = 0.316$ the difference is large: the Nyström features need $100$ components and the Fourier features $800$. A larger $\gamma$ means a more slowly decaying spectrum of the Gram matrix (Figure 9.1(b)), and a Gram matrix that is close to the identity, which random Fourier features reproduce only with a large number of components, with an error that decreases like $D^{-1/2}$ whatever the spectrum; with very few components the Nyström features are already far ahead ($m = 25$ gives $0.920$ against $0.660$ for the Fourier features at $\gamma = 0.316$). The mean absolute error of the Gram matrix is a poor guide to the accuracy: for $\gamma = 0.03$ the Nyström error is more than an order of magnitude smaller than the Fourier one at the same number of components ($0.0013$ against $0.049$ at $100$), while the accuracies differ by $0.04$ at most, and by less than $0.005$ from $200$ components on.

# %%
def solution_9_10():
    from scipy.stats import binomtest
    from sklearn.datasets import load_digits
    from sklearn.metrics.pairwise import chi2_kernel, linear_kernel, rbf_kernel
    from sklearn.model_selection import StratifiedKFold, train_test_split
    from sklearn.svm import SVC

    dg = load_digits()
    Xtr, Xte, ytr, yte = train_test_split(dg.data, dg.target, test_size=0.25, random_state=SEED, stratify=dg.target)
    A, At = Xtr / 16, Xte / 16
    skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
    builders = {"Gaussian": lambda X, Y, g: rbf_kernel(X, Y, gamma=g),
                "chi-square": lambda X, Y, g: chi2_kernel(X, Y, gamma=g),
                "Gaussian + linear": lambda X, Y, g: rbf_kernel(X, Y, gamma=g) + linear_kernel(X, Y)}
    gammas = {"Gaussian": [0.03, 0.1, 0.316, 1.0], "chi-square": [0.03, 0.1, 0.3, 1.0], "Gaussian + linear": [0.03, 0.1, 0.316, 1.0]}
    rows, preds = [], {}
    for name, build in builders.items():
        best = None
        for g in gammas[name]:
            K = build(A, A, g)
            for C in [1, 10, 100]:
                accs = []
                for tr, va in skf.split(A, ytr):
                    m = SVC(kernel="precomputed", C=C, tol=1e-4).fit(K[np.ix_(tr, tr)], ytr[tr])
                    accs.append(m.score(K[np.ix_(va, tr)], ytr[va]))
                if best is None or np.mean(accs) > best[0]:
                    best = (np.mean(accs), g, C)
        acc_cv, g, C = best
        K = build(A, A, g)
        final = SVC(kernel="precomputed", C=C, tol=1e-6).fit(K, ytr)
        preds[name] = final.predict(build(At, A, g))
        rows.append({"kernel": name, "gamma": g, "C": C, "5-fold accuracy": acc_cv, "test accuracy": np.mean(preds[name] == yte), "test errors": int(np.sum(preds[name] != yte)),
                     "smallest eigenvalue of the Gram matrix": np.linalg.eigvalsh(K).min()})
    print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    for other in ["chi-square", "Gaussian + linear"]:
        a, b = preds[other] == yte, preds["Gaussian"] == yte
        only_a, only_b = int(np.sum(a & ~b)), int(np.sum(~a & b))
        p = binomtest(min(only_a, only_b), only_a + only_b, 0.5).pvalue if only_a + only_b else 1.0
        print(f"McNemar, {other} against Gaussian: {only_a} against {only_b} discordant images, p = {p:.3f}")


solution_9_10()

# %% [markdown]
# The three kernels have positive definite Gram matrices (the smallest eigenvalues are $0.012$, $0.044$ and $0.013$) and give practically the same results: test accuracies of $0.989$ ($5$ errors in $450$ images) for the Gaussian kernel and for the Gaussian plus linear kernel, and $0.987$ ($6$ errors) for the $\chi^2$ kernel, with $5$-fold accuracies of $0.991$, $0.984$ and $0.989$. McNemar's test finds no difference: $0$ against $1$ discordant images for the $\chi^2$ kernel and $2$ against $2$ for the sum ($p = 1$ in both cases). There is no advantage in the kernel designed for non-negative histograms on this data set: the $\chi^2$ kernel is a natural choice for histograms of counts, and the pixel intensities of an $8\times 8$ image are not that; the lesson is that *a kernel is a statement about similarity*, and that the choice among reasonable kernels matters much less than the scale of the features (Section 9.6.4) or the choice of $(C, \gamma)$.

# %% [markdown]
# ## C.10 Chapter 10
#
# ### Manual exercises
#
# **Solution 10.1 — Four estimators by hand.**
#
# (a) The lasso with $\lambda=1$ soft-thresholds each coordinate (Proposition 10.6): $S_1(4)=3$, $S_1(-2.5)=-1.5$, $S_1(1.2)=0.2$, and the last two are set to zero, so $\hat{\mathbf{w}}=(3, -1.5, 0.2, 0, 0)$. (b) Ridge divides by $1+\lambda_2=2$: $(2, -1.25, 0.6, -0.3, 0.1)$. (c) Best subset of size 2 keeps the two largest coordinates in absolute value and does not shrink them: $(4, -2.5, 0, 0, 0)$. (d) By Exercise 10.4 the elastic net is $S_{\lambda_1}(\hat w_j^{\rm ols})/(1+\lambda_2)$, that is the weights of (a) halved: $(1.5, -0.75, 0.1, 0, 0)$. (e) The lasso keeps the coordinate $j$ if and only if $\lvert\hat w^{\rm ols}_j\rvert>\lambda$, so it keeps exactly two when $1.2\le\lambda<2.5$ (at $\lambda=1.2$ the third coordinate is exactly zero). The two weights are then $4-\lambda$ and $-(2.5-\lambda)$: each is smaller in absolute value than the corresponding weight of (c) by exactly $\lambda$, between $1.2$ and $2.5$, which for the second coordinate is between $48\%$ and $100\%$ of its size. This is the shrinkage bias of Section 10.5.6, and it is why one refits on the selected support.
#
# **Solution 10.2 — A two-feature lasso path.**
#
# (a) $\lambda_{\max}=\max_j\lvert c_j\rvert=0.8$, and feature 1 is the first to enter (Theorem 10.7 at $\mathbf{w}=\mathbf{0}$). (b) With only feature 1 active, $\hat w_1=c_1-\lambda=0.8-\lambda$. Feature 2 enters when the absolute value of its correlation with the residual reaches $\lambda$: $c_2-\rho\hat w_1=0.6-0.5(0.8-\lambda)=0.2+0.5\lambda=\lambda$, so $\lambda=0.4$. Below $0.4$ both are active with positive signs, and $\begin{pmatrix}1&\rho\\\rho&1\end{pmatrix}\hat{\mathbf{w}}=\mathbf{c}-\lambda\mathbf{1}$ gives
# $$
# \hat w_1=\frac{(0.8-\lambda)-0.5(0.6-\lambda)}{0.75}=\tfrac23-\tfrac23\lambda,\qquad\hat w_2=\frac{(0.6-\lambda)-0.5(0.8-\lambda)}{0.75}=\tfrac4{15}-\tfrac23\lambda,
# $$
# which are continuous at $\lambda=0.4$ ($\hat w_1=0.4$, $\hat w_2=0$) and equal $(\frac23,\frac4{15})$ at $\lambda=0$, the least-squares solution of $\begin{pmatrix}1&0.5\\0.5&1\end{pmatrix}\mathbf{w}=(0.8,0.6)^\top$. (c) With $c_2=0.3$ the correlation of feature 2 with the residual is $0.3-0.5(0.8-\lambda)=-0.1+0.5\lambda$, which is *negative* below $\lambda=0.2$ and reaches $-\lambda$ at $\lambda=0.1/1.5=\frac1{15}\approx0.067$ (the positive branch, $-0.1+0.5\lambda=\lambda$, would need $\lambda<0$). So feature 2 enters late, with a **negative** sign, although its marginal correlation with $\mathbf{y}$ is positive. For $\lambda<\frac1{15}$, $\hat w_1=(0.65-1.5\lambda)/0.75$ and $\hat w_2=(-0.1+1.5\lambda)/0.75$; at $\lambda=0$ they are $(0.867,-0.133)$, the least-squares solution. The mechanism is the one of `s3` in Figure 10.5: once the correlated feature 1 has explained what it can, what is left of feature 2 is related to the residual with the opposite sign, and the sign of a weight in a joint model need not be the sign of the marginal correlation.
#
# **Solution 10.3 — Repeated columns.**
#
# (a) If $\mathbf{z}_j=\mathbf{z}_k$ then $\mathbf{Z}\mathbf{w}=\sum_{l\ne j,k}w_l\mathbf{z}_l+(w_j+w_k)\mathbf{z}_j$, so the data term depends on $w_j,w_k$ only through $s=w_j+w_k$. (b) Let $\hat{\mathbf{w}}$ be a lasso solution with $\hat w_j\hat w_k\ge0$ and $s=\hat w_j+\hat w_k$. Replace $(\hat w_j,\hat w_k)$ by any $(w_j',w_k')$ with the same sign as $s$ and $w_j'+w_k'=s$. The data term is unchanged by (a), and $\lvert w_j'\rvert+\lvert w_k'\rvert=\lvert s\rvert=\lvert\hat w_j\rvert+\lvert\hat w_k\rvert$ because the two have the same sign, so the objective is unchanged: the new vector is also a solution, and the set of solutions contains a whole segment (for $s\ne0$). The lasso does not say how to split the weight, and a solver returns one point of the segment, which is what we saw for `bmi` and its copy in Section 10.8. (c) With $\lambda_2>0$ the objective is strictly convex, so the solution is unique, and for a fixed sum $s$ the data term and the $\ell_1$ term are constant on the segment of (b) while $\frac{\lambda_2}2(w_j^2+w_k^2)\ge\frac{\lambda_2}{4}s^2$ with equality only at $w_j=w_k=s/2$ (by $w_j^2+w_k^2=\frac{s^2}2+\frac{(w_j-w_k)^2}2$). Opposite signs cannot be optimal either, because replacing the pair by the equal split of the same sum lowers the $\ell_1$ term or leaves it unchanged, and lowers the $\ell_2$ term strictly. Hence $\hat w_j=\hat w_k$. This is Theorem 10.14 with $\rho_{jk}=1$: the right-hand side of (10.9) is zero.
#
# **Solution 10.4 — The elastic net for an orthonormal design.**
#
# (a) If $\frac1n\mathbf{Z}^\top\mathbf{Z}=\mathbf{I}$ then $\frac1{2n}\lVert\mathbf{y}-\mathbf{Z}\mathbf{w}\rVert^2=\frac1{2n}\lVert\mathbf{y}-\mathbf{Z}\hat{\mathbf{w}}^{\rm ols}\rVert^2+\frac12\lVert\mathbf{w}-\hat{\mathbf{w}}^{\rm ols}\rVert^2$, so the objective separates by coordinates, and with $a=\hat w_j^{\rm ols}$ each coordinate minimizes $\frac12(w-a)^2+\lambda_1\lvert w\rvert+\frac{\lambda_2}2w^2=\frac{1+\lambda_2}2\big(w-\frac a{1+\lambda_2}\big)^2+\lambda_1\lvert w\rvert+\text{const}$. Dividing by $1+\lambda_2$, this is the soft-threshold problem of Proposition 10.6 for $b=a/(1+\lambda_2)$ and threshold $\lambda_1/(1+\lambda_2)$, whose solution is $S_{\lambda_1/(1+\lambda_2)}\big(\frac a{1+\lambda_2}\big)=\frac{S_{\lambda_1}(a)}{1+\lambda_2}$. (b) The factor $1/(1+\lambda_2)$ shrinks the soft-thresholded value once more. Multiplying the elastic net by $1+\lambda_2$ undoes it and gives $S_{\lambda_1}(a)$: *for an orthonormal design the rescaled elastic net is exactly the lasso*, and the ridge term has done nothing but shrink (this is the rescaling that Zou and Hastie propose to compensate the double shrinkage). (c) There is no contradiction: Theorem 10.14 is about pairs of features with $\rho_{ij}$ near one, and an orthonormal design has $\rho_{ij}=0$ for every pair. The grouping effect is a property of the *interaction* between the ridge term and correlated columns, and it is invisible when the columns are orthogonal.
#
# **Solution 10.5 — The lasso path is piecewise linear.**
#
# (a) On an interval where the active set $A$ and the signs $\mathbf{s}_A$ are fixed, (10.5) on $A$ reads $\frac1n\mathbf{Z}_A^\top(\mathbf{y}-\mathbf{Z}_A\hat{\mathbf{w}}_A)=\lambda\mathbf{s}_A$, that is $\big(\frac1n\mathbf{Z}_A^\top\mathbf{Z}_A\big)\hat{\mathbf{w}}_A=\frac1n\mathbf{Z}_A^\top\mathbf{y}-\lambda\mathbf{s}_A$, whence $\hat{\mathbf{w}}_A(\lambda)=\boldsymbol\theta-\lambda\mathbf{u}$ (the matrix is invertible when the columns of $A$ are linearly independent), and $\hat{\mathbf{w}}_{A^c}=\mathbf{0}$: the path is linear in $\lambda$ on the interval. (b) The residual is $\mathbf{r}(\lambda)=\mathbf{y}-\mathbf{Z}_A\boldsymbol\theta+\lambda\mathbf{Z}_A\mathbf{u}$, so for $j\notin A$ the correlation $c_j(\lambda)=\frac1n\mathbf{z}_j^\top\mathbf{r}(\lambda)=a_j+\lambda b_j$ is affine in $\lambda$. The inactive feature $j$ enters when $c_j(\lambda)=\lambda$ (sign $+$), at $\lambda=a_j/(1-b_j)$, or when $c_j(\lambda)=-\lambda$ (sign $-$), at $\lambda=-a_j/(1+b_j)$; an active feature $k$ leaves when $\theta_k-\lambda u_k=0$, at $\lambda=\theta_k/u_k$. The next knot is the largest of these values that is smaller than the current $\lambda$ (the others are ignored). (c) In Exercise 10.2 with $A=\{1\}$, $s=+1$: $\theta=c_1=0.8$, $u=1$, and for $j=2$: $a_2=c_2-\rho\theta=0.2$, $b_2=\rho u=0.5$, so the knot is $0.2/(1-0.5)=0.4$. With $c_2=0.3$: $a_2=-0.1$; the $+$ branch gives a negative $\lambda$ and is discarded, and the $-$ branch gives $0.1/1.5=\frac1{15}$, with sign $-$. After feature 2 has entered, $\boldsymbol\theta$ is the least-squares solution and the possible exits are at $\theta_k/u_k$, which fall outside $(0,\text{knot})$: the path ends at least squares, as found. (d) A feature can leave the model after it has entered, when $\theta_k-\lambda u_k$ crosses zero, and enter again later: each such departure and return adds two knots. On Diabetes `s2` entered at $4.12$, left at $3.64$ and re-entered at $0.31$, and `s3` left at $0.13$ and re-entered at $0.08$, which makes $10+4=14$ events and the $15$ knots of Section 10.5.5 (counting $\lambda=0$ as the last one).
#
# ### Python exercises

# %%
import time
import warnings

from sklearn.exceptions import ConvergenceWarning

# %%
def solution_10_6():
    from sklearn.datasets import load_wine
    from sklearn.linear_model import Lasso, LassoCV, LassoLarsIC, LinearRegression, RidgeCV, lasso_path
    from sklearn.model_selection import KFold, train_test_split
    from sklearn.preprocessing import StandardScaler

    wine = load_wine()
    j_alc = list(wine.feature_names).index("alcohol")
    names = [f for f in wine.feature_names if f != "alcohol"]
    X, y = np.delete(wine.data, j_alc, axis=1), wine.data[:, j_alc]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=SEED)
    sc = StandardScaler().fit(Xtr)
    Z, Zt = sc.transform(Xtr), sc.transform(Xte)
    n = len(ytr)
    print(f"{n} training and {len(yte)} test wines, {len(names)} features; standard deviation of alcohol in the training set: {ytr.std():.3f}")

    kf = KFold(10, shuffle=True, random_state=SEED)
    lc = LassoCV(alphas=100, cv=kf).fit(Z, ytr)
    mean, se = lc.mse_path_.mean(axis=1), lc.mse_path_.std(axis=1, ddof=1) / np.sqrt(10)
    i_min = int(np.argmin(mean))
    i_1se = int(np.where(mean <= mean[i_min] + se[i_min])[0].min())          # alphas_ is decreasing: the first index is the largest lambda
    lam = {"lasso, CV minimum": lc.alphas_[i_min], "lasso, one-SE rule": lc.alphas_[i_1se]}
    models = {name: Lasso(alpha=a, tol=1e-12, max_iter=200000).fit(Z, ytr) for name, a in lam.items()}
    for crit in ["aic", "bic"]:
        ic = LassoLarsIC(criterion=crit).fit(Z, ytr)
        lam[f"lasso, {crit.upper()}"] = ic.alpha_
        models[f"lasso, {crit.upper()}"] = Lasso(alpha=ic.alpha_, tol=1e-12, max_iter=200000).fit(Z, ytr)
    rows = []
    for name, m in models.items():
        sel = [names[j] for j in np.flatnonzero(m.coef_)]
        rows.append({"model": name, "lambda": lam[name], "features": len(sel), "test RMSE": np.sqrt(np.mean((m.predict(Zt) - yte) ** 2))})
        print(f"{name:<20} lambda = {lam[name]:.4f}: {', '.join(sel)}")
    ols = LinearRegression().fit(Z, ytr)
    rg = RidgeCV(alphas=np.logspace(-3, 3, 50)).fit(Z, ytr)
    rows += [{"model": "least squares", "lambda": 0.0, "features": len(names), "test RMSE": np.sqrt(np.mean((ols.predict(Zt) - yte) ** 2))},
             {"model": f"ridge (alpha = {rg.alpha_:.2f})", "lambda": rg.alpha_, "features": len(names), "test RMSE": np.sqrt(np.mean((rg.predict(Zt) - yte) ** 2))}]
    print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:.4g}"))

    m = models["lasso, CV minimum"]
    r = ytr - m.predict(Z)
    g = Z.T @ r / n
    act = m.coef_ != 0
    print(f"KKT at the CV minimum (lambda = {lam['lasso, CV minimum']:.4f}): max |g_j - lambda sign(w_j)| over active = {np.abs(g[act] - lam['lasso, CV minimum'] * np.sign(m.coef_[act])).max():.1e}; "
          f"max |g_j| over inactive = {np.abs(g[~act]).max() if (~act).any() else 0:.4f} <= lambda")

    alphas, coefs, _ = lasso_path(Z, ytr - ytr.mean(), alphas=lc.alphas_)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    ax = axes[0]
    palette = [BLUE, ORANGE, GREEN, VERMILION, SKY, PURPLE, "black"]
    for j in range(len(names)):
        ax.plot(np.log10(alphas), coefs[j], color=palette[j % 7], ls=["-", "--", ":"][j // 7 % 3], lw=1.8, label=names[j])
    for a, ls in [(lam["lasso, CV minimum"], ":"), (lam["lasso, one-SE rule"], "--")]:
        ax.axvline(np.log10(a), color="gray", ls=ls, lw=1)
    ax.set(xlabel=r"$\log_{10}\lambda$", ylabel="weight (standardized features)", title="(a) lasso path for alcohol (dotted: CV min.; dashed: one-SE)")
    ax.legend(frameon=False, fontsize=7, ncol=2, loc="upper left")
    ax = axes[1]
    ax.semilogx(lc.alphas_, mean, color=BLUE, lw=2)
    ax.fill_between(lc.alphas_, mean - se, mean + se, color=BLUE, alpha=0.2)
    ax.axvline(lam["lasso, CV minimum"], color="gray", ls=":", lw=1)
    ax.axvline(lam["lasso, one-SE rule"], color="gray", ls="--", lw=1)
    ax.set(xlabel=r"$\lambda$", ylabel="10-fold CV mean squared error", title="(b) cross-validation")
    plt.show()


solution_10_6()

# %% [markdown]
# The criteria choose $\lambda=0.046$ (CV minimum, 7 of the 12 features), $0.172$ (one-SE rule, only `color_intensity` and `proline`), $0.031$ (AIC, 8 features) and $0.075$ (BIC, 4 features: `alcalinity_of_ash`, `total_phenols`, `color_intensity`, `proline`): the BIC and the one-SE rule give the small models, as in Section 10.7. On the 45 test wines the test RMSE is $0.434$ (AIC), $0.436$ (ridge), $0.437$ (CV minimum), $0.443$ (least squares) and $0.449$ (BIC), all within $0.015$ of each other, and $0.486$ for the two-feature model of the one-SE rule, about $11\%$ higher: here the parsimonious model has a visible cost, which 45 test wines cannot confirm. At the CV minimum the optimality conditions hold to $2\cdot10^{-13}$ on the active set, and the largest correlation with the residual among the five features that are zero is $0.037$, below $\lambda=0.046$.

# %%
def solution_10_7():
    from sklearn.datasets import load_diabetes, load_wine
    from sklearn.linear_model import ElasticNet
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import PolynomialFeatures, StandardScaler

    def soft(a, t):
        return np.sign(a) * np.maximum(np.abs(a) - t, 0.0)

    def objective(Z, y, w, lam1, lam2):
        r = y - Z @ w
        return r @ r / (2 * len(y)) + lam1 * np.abs(w).sum() + 0.5 * lam2 * w @ w

    def cd_enet(Z, y, lam1, lam2, sweeps):
        n, p = Z.shape
        w, r = np.zeros(p), y.copy()
        col = (Z ** 2).sum(axis=0) / n
        objs = []
        for _ in range(sweeps):
            for j in range(p):
                rho = Z[:, j] @ r / n + col[j] * w[j]
                new = soft(rho, lam1) / (col[j] + lam2)
                r -= (new - w[j]) * Z[:, j]
                w[j] = new
            objs.append(objective(Z, y, w, lam1, lam2))
        return w, np.array(objs)

    # (a) Wine, alcohol against the other 12 features
    wine = load_wine()
    j_alc = list(wine.feature_names).index("alcohol")
    X, y = np.delete(wine.data, j_alc, axis=1), wine.data[:, j_alc]
    Xtr, _, ytr, _ = train_test_split(X, y, test_size=0.25, random_state=SEED)
    Z = StandardScaler().fit_transform(Xtr)
    yc = ytr - ytr.mean()
    rows = []
    for lam1, lam2 in [(0.05, 0.0), (0.05, 0.1), (0.1, 0.3)]:
        w, _ = cd_enet(Z, yc, lam1, lam2, 300)
        sk = ElasticNet(alpha=lam1 + lam2, l1_ratio=lam1 / (lam1 + lam2), fit_intercept=False, tol=1e-14, max_iter=500000).fit(Z, yc)
        rows.append({"lambda1": lam1, "lambda2": lam2, "non-zeros": int((w != 0).sum()), "max |ours - ElasticNet|": np.abs(w - sk.coef_).max()})
    print("(a) Wine:")
    print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:.3g}"))

    # (b) sweeps to reach a gap of 1e-10 on the 65 quadratic features of Diabetes
    d = load_diabetes()
    Xd, _, yd, _ = train_test_split(d.data, d.target, test_size=0.25, random_state=SEED)
    P = StandardScaler().fit_transform(PolynomialFeatures(2, include_bias=False).fit_transform(Xd))
    yc = yd - yd.mean()
    n = len(yc)
    ev = np.linalg.eigvalsh(P.T @ P / n)
    print(f"(b) {P.shape[1]} quadratic features, 331 patients: smallest and largest eigenvalue of the Hessian of the data term: {ev.min():.2e}, {ev.max():.2f}")
    rows = []
    for lam2 in [0.0, 0.1, 1.0]:
        _, objs = cd_enet(P, yc, 1.0, lam2, 20000)
        gap = objs - objs[-1]
        k = int(np.argmax(gap[:-1] < 1e-10)) + 1
        rows.append({"lambda2": lam2, "smallest eigenvalue of the Hessian": ev.min() + lam2, "sweeps to a gap of 1e-10": k})
    print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:.3g}"))


solution_10_7()

# %% [markdown]
# (a) Our coordinate descent agrees with `ElasticNet` to $10^{-14}$ in the three settings, with 6, 7 and 4 non-zero weights. (b) The 65 standardized quadratic features have a Hessian of the data term with the smallest eigenvalue at rounding level ($3\cdot10^{-17}$): the feature `sex` takes two values, so `sex^2` is an affine function of `sex` and, after standardizing, the two columns are equal up to sign. The lasso is therefore not strongly convex and coordinate descent needs $79$ sweeps to bring the objective gap below $10^{-10}$; with $\lambda_2=0.1$ it needs $64$ and with $\lambda_2=1$ only $22$. The ridge term adds $\lambda_2$ to every eigenvalue of the Hessian, so that the problem is $\lambda_2$-strongly convex, and by Theorem 7.5 the convergence is linear with a rate that improves with $\lambda_2$. The gain is the one of the augmented-data form of Proposition 10.13: the extra rows make the design full rank and better conditioned.

# %%
def solution_10_8():
    from sklearn.datasets import load_wine
    from sklearn.linear_model import ElasticNetCV, LassoCV, LinearRegression, RidgeCV
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler

    wine = load_wine()
    j_alc = list(wine.feature_names).index("alcohol")
    X, y = np.delete(wine.data, j_alc, axis=1), wine.data[:, j_alc]
    p0 = X.shape[1]
    rows = []
    t0 = time.time()
    for m in [0, 10, 100, 1000]:
        res = {k: [] for k in ["least squares", "ridge", "lasso", "elastic net"]}
        noise_sel = {"lasso": [], "elastic net": []}
        for s in range(20):
            rng = np.random.default_rng(1000 * s + m)
            Xa = np.column_stack([X, rng.normal(size=(len(y), m))]) if m else X
            Xtr, Xte, ytr, yte = train_test_split(Xa, y, test_size=0.25, random_state=s)
            sc = StandardScaler().fit(Xtr)
            Z, Zt = sc.transform(Xtr), sc.transform(Xte)
            if Z.shape[1] < len(ytr) - 2:
                res["least squares"].append(np.mean((LinearRegression().fit(Z, ytr).predict(Zt) - yte) ** 2))
            res["ridge"].append(np.mean((RidgeCV(alphas=np.logspace(-2, 5, 30)).fit(Z, ytr).predict(Zt) - yte) ** 2))
            lc = LassoCV(alphas=50, cv=5, random_state=s).fit(Z, ytr)
            en = ElasticNetCV(l1_ratio=0.5, alphas=50, cv=5, random_state=s).fit(Z, ytr)
            res["lasso"].append(np.mean((lc.predict(Zt) - yte) ** 2))
            res["elastic net"].append(np.mean((en.predict(Zt) - yte) ** 2))
            noise_sel["lasso"].append(int((lc.coef_[p0:] != 0).sum()))
            noise_sel["elastic net"].append(int((en.coef_[p0:] != 0).sum()))
        rows.append({"noise columns m": m, "p": p0 + m, "baseline": np.sqrt(np.var(y)),
                     **{k: (np.sqrt(np.mean(v)) if v else np.nan) for k, v in res.items()},
                     "noise kept (lasso)": np.mean(noise_sel["lasso"]), "noise kept (elastic net)": np.mean(noise_sel["elastic net"])})
    df = pd.DataFrame(rows)
    print(df.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"[{time.time() - t0:.0f} s]")
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2), sharey=True)
    for ax, xs, xl in [(axes[0], np.log(df["p"]), r"$\ln p$"), (axes[1], df["p"], "$p$ (number of features)")]:
        for name, c, mk in [("ridge", BLUE, "s"), ("lasso", VERMILION, "o"), ("elastic net", GREEN, "^"), ("least squares", "gray", "x")]:
            ax.plot(xs, df[name], marker=mk, color=c, lw=2, label=name)
        ax.axhline(df["baseline"].iloc[0], color="black", lw=0.8, ls="--")
        ax.set(xlabel=xl)
    axes[0].set(ylabel="test RMSE (mean of 20 splits)")
    axes[0].legend(frameon=False)
    plt.show()


with warnings.catch_warnings():
    warnings.simplefilter("ignore", category=ConvergenceWarning)   # LassoCV tries very small lambdas, where the solver stops at its iteration cap
    solution_10_8()

# %% [markdown]
# With alcohol as the response and no noise, the four methods are within $0.013$ of each other ($0.544$ to $0.556$; the baseline, the standard deviation of the response, is $0.810$). When useless columns are appended, least squares goes from $0.556$ to $0.584$ with 10 noise columns and to $1.52$ with 100 ($p=112$ for 133 training wines), and is undefined for 1,000. Ridge degrades steadily, to $0.776$ at $m=1000$, which is $87\%$ of the way from its own error to the baseline. The lasso goes from $0.544$ to $0.574$, $11\%$ of the way, and keeps on average $10$ of the $1000$ noise columns; the elastic net behaves like the lasso for prediction ($0.586$) and keeps more noise columns ($15$). Against $\ln p$ the lasso errors ($0.544$, $0.551$, $0.556$, $0.574$ at $\ln p=2.5, 3.1, 4.7, 6.9$) are close to a straight line, while those of ridge rise much faster; this is what Theorem 10.12 allows, but a bound is not a measurement, and with four values of $m$ and noisy estimates we cannot say more than that the data agree with it.

# %%
def solution_10_9():
    from sklearn.datasets import load_diabetes
    from sklearn.linear_model import ElasticNet, ElasticNetCV, Lasso, LassoCV
    from sklearn.model_selection import KFold, train_test_split
    from sklearn.preprocessing import StandardScaler

    d = load_diabetes()
    Xtr, _, ytr, _ = train_test_split(d.data, d.target, test_size=0.25, random_state=SEED)
    rng = np.random.default_rng(SEED)
    Xa = np.column_stack([Xtr, rng.normal(size=(len(ytr), 20))])
    names = list(d.feature_names) + [f"noise{j + 1}" for j in range(20)]
    Z = StandardScaler().fit_transform(Xa)
    n = len(ytr)
    kf = KFold(10, shuffle=True, random_state=SEED)

    def one_se(model):
        mean = model.mse_path_.mean(axis=1)
        se = model.mse_path_.std(axis=1, ddof=1) / np.sqrt(10)
        i = int(np.argmin(mean))
        return model.alphas_[int(np.where(mean <= mean[i] + se[i])[0].min())]

    lam_l = one_se(LassoCV(alphas=100, cv=kf).fit(Z, ytr))
    lam_e = one_se(ElasticNetCV(l1_ratio=0.5, alphas=100, cv=kf).fit(Z, ytr))
    cfg = {"lasso": lambda: Lasso(alpha=lam_l, tol=1e-8, max_iter=50000), "elastic net": lambda: ElasticNet(alpha=lam_e, l1_ratio=0.5, tol=1e-8, max_iter=50000)}
    sub_rng = np.random.default_rng(SEED + 1)
    halves = [sub_rng.choice(n, n // 2, replace=False) for _ in range(100)]
    freq, full = {}, {}
    for name, make in cfg.items():
        sel = np.array([make().fit(Z[h], ytr[h]).coef_ != 0 for h in halves])
        freq[name] = sel.mean(axis=0)
        full[name] = make().fit(Z, ytr).coef_ != 0
    print(f"alpha at the one-SE rule: lasso {lam_l:.2f}, elastic net {lam_e:.2f} (l1_ratio 0.5)")
    rows = []
    for name in cfg:
        stable = freq[name] >= 0.7
        rows.append({"method": name, "full fit: real / noise": f"{int(full[name][:10].sum())} / {int(full[name][10:].sum())}",
                     "frequency >= 0.7: real / noise": f"{int(stable[:10].sum())} / {int(stable[10:].sum())}",
                     "noise columns with frequency >= 0.2": int((freq[name][10:] >= 0.2).sum()),
                     "largest noise frequency": freq[name][10:].max()})
    print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    for name in cfg:
        top = np.argsort(-freq[name])[:12]
        print(f"{name}: " + ", ".join(f"{names[j]} {freq[name][j]:.2f}" for j in top))
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2), sharey=True)
    for ax, (name, c) in zip(axes, [("lasso", VERMILION), ("elastic net", BLUE)]):
        colors = [c if j < 10 else "gray" for j in range(30)]
        ax.bar(range(30), freq[name], color=colors)
        ax.axhline(0.7, color="black", ls="--", lw=1)
        ax.set(xlabel="column (10 real features, then 20 noise columns)", title=f"{name}: selection frequency over 100 half-samples")
    axes[0].set_ylabel("selection frequency")
    plt.show()


with warnings.catch_warnings():
    warnings.simplefilter("ignore", category=ConvergenceWarning)   # LassoCV tries very small lambdas, where the solver stops at its iteration cap
    solution_10_9()

# %% [markdown]
# The one-SE penalty of the lasso is $7.49$; the one-SE penalty of the elastic net is much smaller ($1.72$, with $\lambda_1=0.86$), because its cross-validation curve is flat and the ridge term makes the noise columns almost harmless for prediction. A single lasso fit on the full training set keeps 4 real features and 2 of the 20 noise columns. Stability selection with a threshold of $0.7$ keeps exactly the four real features that are always selected (`bp`, `bmi`, `s5` at frequency $1.00$, `s3` at $0.97$) and none of the noise: the most frequent noise column (`noise8`) has frequency $0.50$, and `sex`, with $0.32$, is left out. The elastic net tells another story: with its cross-validated penalty it keeps all ten real features and *all twenty* noise columns in more than $90\%$ of the half-samples (the most frequent noise column has frequency $0.99$), so no threshold separates real from noise. The elastic net is a prediction method that happens to be sparse; when the goal is to find the few features that matter among many useless ones, the penalty must be chosen for selection (the larger one-SE value of the lasso), and the frequencies, not a single fit, tell which columns to trust.

# %%
def solution_10_10():
    from sklearn.datasets import load_diabetes
    from sklearn.linear_model import LassoCV
    from sklearn.model_selection import KFold
    from sklearn.preprocessing import StandardScaler

    d = load_diabetes()
    reps, n, m = 30, 60, 200
    rows = []
    t0 = time.time()
    for r in range(reps):
        rng = np.random.default_rng(r)
        idx = rng.choice(len(d.target), n, replace=False)
        X = np.column_stack([d.data[idx], rng.normal(size=(n, m))])
        y = rng.permutation(d.target[idx])                                  # shuffled response: no feature carries information
        Z = StandardScaler().fit_transform(X)
        lc = LassoCV(alphas=50, cv=5, random_state=r).fit(Z, y)
        cv_min = lc.mse_path_.mean(axis=1).min()
        outer, errs = KFold(5, shuffle=True, random_state=r), []
        for tr, te in outer.split(Z):
            sc = StandardScaler().fit(X[tr])
            inner = LassoCV(alphas=50, cv=5, random_state=r).fit(sc.transform(X[tr]), y[tr])
            errs.append(np.mean((inner.predict(sc.transform(X[te])) - y[te]) ** 2))
        rows.append({"variance of y": np.var(y), "CV minimum": cv_min, "nested CV": np.mean(errs)})
    df = pd.DataFrame(rows)
    print(f"[{time.time() - t0:.0f} s]")
    ratio = df[["CV minimum", "nested CV"]].div(df["variance of y"], axis=0)
    print(pd.DataFrame({"estimate / variance of the response": ["CV minimum of LassoCV (reported)", "nested CV of the whole procedure"],
                        "mean": [ratio["CV minimum"].mean(), ratio["nested CV"].mean()],
                        "5th percentile": [ratio["CV minimum"].quantile(0.05), ratio["nested CV"].quantile(0.05)],
                        "95th percentile": [ratio["CV minimum"].quantile(0.95), ratio["nested CV"].quantile(0.95)],
                        "repetitions below 1": [int((ratio["CV minimum"] < 1).sum()), int((ratio["nested CV"] < 1).sum())]}).to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    fig, ax = plt.subplots(figsize=(6.6, 4.0))
    b = np.linspace(0.6, 1.6, 26)
    ax.hist(ratio["CV minimum"], bins=b, color=VERMILION, alpha=0.75, label="minimum of the CV curve")
    ax.hist(ratio["nested CV"], bins=b, color=BLUE, alpha=0.65, label="nested CV")
    ax.axvline(1.0, color="black", ls="--", lw=1)
    ax.set(xlabel="estimated error / variance of the response (1 = null model)", ylabel="repetitions (of 30)")
    ax.legend(frameon=False)
    plt.show()


with warnings.catch_warnings():
    warnings.simplefilter("ignore", category=ConvergenceWarning)   # LassoCV tries very small lambdas, where the solver stops at its iteration cap
    solution_10_10()

# %% [markdown]
# With the response shuffled, the null model has the mean squared error of the variance of the response (ratio 1), and no estimate of the error of a method that learns nothing can honestly be below it. The minimum of the cross-validation curve of `LassoCV`, the number that is usually reported, has a mean ratio of $1.02$ and is below $1$ in $7$ of the 30 repetitions (5th to 95th percentile $0.93$ to $1.10$): in one repetition out of four the method appears to predict better than the null model although there is nothing to predict. The nested estimate of the whole procedure has a mean ratio of $1.10$, is below $1$ in only one repetition, and shows what is true: a lasso with $\lambda$ chosen on noise does worse than the null model, because the selected noise columns add variance. The difference between the two estimates, $0.08$ of the variance on average, is the winner's curse of Section 5.4.3 for the choice of $\lambda$: the minimum of 50 estimated errors is optimistic, and the optimism is largest exactly when the signal is weak.

# %% [markdown]
# ## C.11 Chapter 11
#
# ### Manual exercises
#
# **Solution 11.1 — A tree and its pruning by hand.**
#
# (a) The root has $\bar y=45/8=5.625$ and $\mathrm{RSS}=103.875$. The gains $\frac{n_Ln_R}{8}(\bar y_L-\bar y_R)^2$ of the seven thresholds $1.5,2.5,\dots,7.5$ are $7.875$, $35.042$, $63.075$, $28.125$, $2.408$, $3.375$ and $0.446$, so the first split is at $x\le3.5$, with gain $63.075$. Check: the left child $(3,1,2)$ has mean $2$ and $\mathrm{RSS}=2$, the right child $(9,11,10,4,5)$ has mean $7.8$ and $\mathrm{RSS}=38.8$, and $103.875-2-38.8=63.075$.
#
# (b) In the left child the threshold $1.5$ separates $(3)$ from $(1,2)$ with gain $\frac{1\cdot2}{3}(3-1.5)^2=1.5$ (the threshold $2.5$ gains $0$). In the right child the thresholds $4.5,5.5,6.5,7.5$ gain $1.8$, $16.13$, $36.3$ and $9.8$, so the split is at $x\le6.5$, separating $(9,11,10)$ from $(4,5)$. The four leaves have values $3$, $1.5$, $10$ and $4.5$, residual sums of squares $0$, $0.5$, $2$ and $0.5$, and the training $\mathrm{RSS}$ of the tree is $3$, that is $97.1\%$ less than the root's.
#
# (c) The internal nodes are the root, the left child $L=(3,1,2)$ and the right child $R=(9,11,10,4,5)$. With $R(t)$ the RSS of the node taken as a leaf and $R(T_t)$ that of its subtree:
# $$g(L)=\frac{2-0.5}{2-1}=1.5,\qquad g(R)=\frac{38.8-2.5}{2-1}=36.3,\qquad g(\text{root})=\frac{103.875-3}{4-1}=33.625 .$$
# The weakest link is $L$: pruning it gives the tree with three leaves $(3,1,2)$, $(9,11,10)$, $(4,5)$ and $\mathrm{RSS}=4.5$. **The values must be recomputed**: now $g(R)=36.3$ is unchanged but $g(\text{root})=\frac{103.875-4.5}{3-1}=49.6875$, so the next weakest link is $R$, not the root, although the root had the smaller value before the first pruning. Pruning $R$ gives the two leaves $(3,1,2)$, $(9,11,10,4,5)$ with $\mathrm{RSS}=40.8$, and $g(\text{root})=\frac{103.875-40.8}{2-1}=63.075$, the gain of the first split; pruning the root leaves a single leaf. The nested sequence is therefore: four leaves for $\alpha<1.5$, three leaves for $1.5\le\alpha<36.3$, two leaves for $36.3\le\alpha<63.075$ and the root alone for $\alpha\ge63.075$ (in units of the residual sum of squares; scikit-learn divides by the number of examples).
#
# **Solution 11.2 — The Gini gain in closed form.**
#
# (a) With $p=(n_Lp_L+n_Rp_R)/n$ the gain is $2p(1-p)-\frac{n_L}{n}2p_L(1-p_L)-\frac{n_R}{n}2p_R(1-p_R)$. The linear terms cancel because $p$ is the weighted average of $p_L$ and $p_R$, and what is left is $2\big[\frac{n_L}{n}p_L^2+\frac{n_R}{n}p_R^2-p^2\big]$, twice the variance of a variable that takes the values $p_L$ and $p_R$ with probabilities $n_L/n$ and $n_R/n$, that is $2\,\frac{n_Ln_R}{n^2}(p_L-p_R)^2$.
#
# (b) With class $1$ as the second class: $p_L=0$, $p_R=10/35=2/7$, $n_L=25$, $n_R=35$, $n=60$, so the gain is $2\cdot\frac{25\cdot35}{3600}\cdot\big(\frac27\big)^2=0.0397$. Directly: the parent has Gini index $2\cdot\frac16\cdot\frac56=0.2778$, the left child $0$ and the right child $2\cdot\frac27\cdot\frac57=0.4082$, weighted $\frac{35}{60}0.4082=0.2381$, and $0.2778-0.2381=0.0397$.
#
# (c) The misclassification rate of the parent is $10/60$, that of the children is $0$ and $10/60$ (weighted): the gain is **zero**, because the majority class is class $0$ in the parent and in both children, so that the error does not see that one child has become pure. The misclassification rate is piecewise linear in $p$ and not strictly concave, so that a split that keeps the majority classes is invisible to it, while the Gini index is strictly concave: by Proposition 11.4 its gain is never negative and it is strictly positive whenever $p_L\ne p_R$, here $0.0397$, a split that isolates a pure node of $25$ examples.
#
# **Solution 11.3 — How many trees?**
#
# (a) By (11.2) the excess of the variance over the floor $\rho\sigma^2$ is $(1-\rho)\sigma^2/B$; requiring it to be at most $0.05\,\rho\sigma^2$ gives $B\ge20\,(1-\rho)/\rho$. For $\rho=0.3$ this is $20\cdot0.7/0.3=46.7$, so $B=47$ trees. For $\rho=0.1$ it is $180$ trees and for $\rho=0.6$ only $14$: the more correlated the trees, the fewer are needed, and the less they help.
#
# (b) Setting $380+\frac{3382-380}{B}=229+\frac{3736-229}{B}$ gives $151=505/B$, that is $B=3.34$: the forest has the smaller variance from $B=4$ on (the measured values at $B=5$ are $980$ and $930$, in Section 11.6.4). For $B=1$ the variance is $\sigma^2$ itself, and the forest's is larger ($3736$ against $3382$) because its trees are not allowed to use the best split at every node.
#
# (c) The derivative of (11.2) with respect to $B$ is $-(1-\rho)\sigma^2/B^2\le0$, so the variance decreases with $B$, and its limit is $\rho\sigma^2$. If $\rho$ is close to $1$ the floor is nearly $\sigma^2$: the average of any number of nearly identical trees is as variable as one of them, and the only remedy is to decorrelate the trees, which is what $m_{\text{try}}$ does.
#
# **Solution 11.4 — The weak learner is useless in the next round.**
#
# (a) After the update the examples misclassified by $h_m$ have total weight $\varepsilon_me^{\alpha_m}/Z_m$, with $e^{\alpha_m}=\sqrt{(1-\varepsilon_m)/\varepsilon_m}$ and $Z_m=2\sqrt{\varepsilon_m(1-\varepsilon_m)}$ (Proposition 11.11 with normalized weights). So the weighted error is $\dfrac{\varepsilon_m\sqrt{(1-\varepsilon_m)/\varepsilon_m}}{2\sqrt{\varepsilon_m(1-\varepsilon_m)}}=\dfrac{\sqrt{\varepsilon_m(1-\varepsilon_m)}}{2\sqrt{\varepsilon_m(1-\varepsilon_m)}}=\dfrac12$.
#
# (b) $\varepsilon_m=0.2$, $\alpha_m=\frac12\ln4=0.693$, $e^{\alpha_m}=2$. The misclassified point has weight $0.2\cdot2=0.4$ and each of the four others $0.2\cdot\frac12=0.1$, so $Z_m=0.4+0.4=0.8=2\sqrt{0.2\cdot0.8}$ and the new weights are $0.5$ for the misclassified point and $0.125$ for each of the other four. The weighted error of $h_m$ is $0.5$.
#
# (c) Under the new weights the classifier $h_m$ is no better than a coin toss, so the next learner has to be a different one, one that is right where $h_m$ was wrong: this is how each round brings new information, and why the same stump is never useful twice in a row.
#
# **Solution 11.5 — AdaBoost is gradient boosting for the exponential loss.**
#
# (a) $-\partial\ell/\partial F=ye^{-yF}$, and $e^{-y_iF_{m-1}(\mathbf{x}_i)}=Ww_i$, so $r_i=Wy_iw_i$.
#
# (b) $\sum_ir_ih(\mathbf{x}_i)=W\sum_iw_iy_ih(\mathbf{x}_i)$, and $y_ih(\mathbf{x}_i)=+1$ on the examples that $h$ classifies correctly (total weight $1-\varepsilon$) and $-1$ on the others (total weight $\varepsilon$), so the sum is $W(1-2\varepsilon)$. Among classifiers with values $\pm1$ the one that is most correlated with the pseudo-residuals is the one with the least weighted error, the choice of AdaBoost.
#
# (c) $\sum_ie^{-y_i(F_{m-1}(\mathbf{x}_i)+\alpha h(\mathbf{x}_i))}=W\big[(1-\varepsilon)e^{-\alpha}+\varepsilon e^{\alpha}\big]$, minimized at $\alpha=\frac12\ln\frac{1-\varepsilon}{\varepsilon}$ (Proposition 11.11).
#
# (d) $g_i=\partial\ell/\partial F=-y_iWw_i$ and $q_i=\partial^2\ell/\partial F^2=y_i^2Ww_i=Ww_i$, so the Newton value of a leaf is $w_j^\ast=-G_j/Q_j=\sum_{i\in R_j}y_iw_i\big/\sum_{i\in R_j}w_i$, the weighted mean of the labels in the leaf, a number in $[-1,1]$. It is the leaf value of Gentle AdaBoost. A pure leaf gets $\pm1$, whereas the line search of (c) applied to a leaf of weighted error $0$ would give an infinite value: the Newton step is a damped version of it.

# %% [markdown]
# ### Python exercises

# %%
def solution_11_6():
    from sklearn.datasets import load_wine
    from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score, train_test_split
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.tree import DecisionTreeClassifier

    wine = load_wine()
    Xtr, Xte, ytr, yte = train_test_split(wine.data, wine.target, test_size=0.25, random_state=SEED, stratify=wine.target)
    print(f"{len(ytr)} training and {len(yte)} test wines, {Xtr.shape[1]} features, class counts in the training set {np.bincount(ytr)}")
    full = DecisionTreeClassifier(random_state=SEED).fit(Xtr, ytr)
    raw = full.cost_complexity_pruning_path(Xtr, ytr).ccp_alphas
    alphas = np.unique(np.round(raw, 12))[:-1]                       # distinct break points, without the one that leaves only the root
    leaves = np.array([DecisionTreeClassifier(ccp_alpha=a * (1 + 1e-9), random_state=SEED).fit(Xtr, ytr).get_n_leaves() for a in alphas])
    print(f"the full tree has {full.get_n_leaves()} leaves; the path has {len(alphas)} distinct break points (without the root-only one)")

    skf = StratifiedKFold(10, shuffle=True, random_state=SEED)
    err = np.array([1 - cross_val_score(DecisionTreeClassifier(ccp_alpha=a * (1 + 1e-9), random_state=SEED), Xtr, ytr, cv=skf) for a in alphas])
    mean, se = err.mean(axis=1), err.std(axis=1, ddof=1) / np.sqrt(skf.get_n_splits())
    i_min = int(np.argmin(mean))
    i_1se = int(np.where(mean <= mean[i_min] + se[i_min])[0].max())  # the largest alpha within one SE of the minimum
    print(f"CV minimum: alpha = {alphas[i_min]:.4f}, {leaves[i_min]} leaves, error {mean[i_min]:.3f} (SE {se[i_min]:.3f});"
          f"  one-SE rule: alpha = {alphas[i_1se]:.4f}, {leaves[i_1se]} leaves, error {mean[i_1se]:.3f}")

    ada = GridSearchCV(AdaBoostClassifier(DecisionTreeClassifier(max_depth=1), random_state=SEED), {"n_estimators": [1, 2, 5, 10, 20, 50, 100, 200]}, cv=skf).fit(Xtr, ytr)
    models = {
        "full tree": full,
        "pruned tree, CV minimum": DecisionTreeClassifier(ccp_alpha=alphas[i_min] * (1 + 1e-9), random_state=SEED).fit(Xtr, ytr),
        "pruned tree, one-SE": DecisionTreeClassifier(ccp_alpha=alphas[i_1se] * (1 + 1e-9), random_state=SEED).fit(Xtr, ytr),
        "random forest (300)": RandomForestClassifier(300, random_state=SEED, n_jobs=2).fit(Xtr, ytr),
        f"AdaBoost, stumps ({ada.best_params_['n_estimators']} rounds)": ada.best_estimator_,
        "logistic regression (standardized)": make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)).fit(Xtr, ytr),
    }
    rows = []
    for name, m in models.items():
        e = float(np.mean(m.predict(Xte) != yte))
        rows.append({"model": name, "test errors": int(round(e * len(yte))), "error rate": e, "SE": float(np.sqrt(e * (1 - e) / len(yte)))})
    print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.0))
    axes[0].step(alphas, leaves, where="post", color=BLUE, lw=2)
    axes[0].set(xlabel=r"$\alpha$", ylabel="number of leaves", title="(a) the nested sequence of subtrees")
    axes[1].plot(leaves, mean, color=BLUE, lw=2, marker="o", ms=4)
    axes[1].fill_between(leaves, mean - se, mean + se, color=BLUE, alpha=0.2)
    axes[1].axvline(leaves[i_min], color="gray", ls=":", lw=1)
    axes[1].axvline(leaves[i_1se], color="gray", ls="--", lw=1)
    axes[1].set(xlabel="number of leaves", ylabel="10-fold CV error rate", title="(b) cross-validation (dotted: minimum; dashed: one-SE)")
    plt.show()


solution_11_6()

# %% [markdown]
# The full tree has only $8$ leaves (the three Wine classes are easy to separate and the training set has $133$ wines), so pruning has little room: the cross-validated error is $0.089$ (SE $0.030$) at the minimum, with $5$ leaves, and $0.112$ at the one-SE value, with $3$ leaves. On the $45$ test wines the full tree makes $2$ errors, the tree of the CV minimum $3$, AdaBoost with $20$ stumps $3$, the one-SE tree $6$, and the forest and the standardized logistic regression none. With $45$ test examples the standard error of an error rate is $0.03$ to $0.05$, so the order among the full tree, the minimum-CV tree and AdaBoost ($2$ or $3$ errors) means nothing, and the $6$ errors of the three-leaf tree are the price of its simplicity, which the cross-validation had put within one standard error of the minimum. A rate of zero errors gives a standard error of zero by the formula, which is not a sensible estimate; the "rule of three" bounds the true error rate by about $3/45\approx0.07$ with $95\%$ confidence. What can be concluded is that the ensembles and the linear model are at least as good as any single tree on these data, and that a test set of $45$ wines cannot rank methods that are a few errors apart.

# %%
def solution_11_7():
    from sklearn.datasets import load_diabetes
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.model_selection import train_test_split
    from sklearn.tree import DecisionTreeRegressor

    d = load_diabetes()
    Xtr, Xte, ytr, yte = train_test_split(d.data, d.target, test_size=0.25, random_state=SEED)
    n, B = len(ytr), 300
    rng = np.random.default_rng(SEED)
    inbag = np.zeros((B, n), dtype=bool)
    P_tr, P_te = np.zeros((B, n)), np.zeros((B, len(yte)))
    for b in range(B):
        idx = rng.integers(0, n, n)
        tree = DecisionTreeRegressor(max_features=1 / 3, min_samples_leaf=5, random_state=int(rng.integers(2 ** 31 - 1))).fit(Xtr[idx], ytr[idx])
        inbag[b, idx] = True
        P_tr[b], P_te[b] = tree.predict(Xtr), tree.predict(Xte)
    oob = ~inbag
    has = oob.sum(axis=0) > 0
    oob_pred = (P_tr * oob).sum(axis=0)[has] / oob.sum(axis=0)[has]
    rmse = lambda a, b_: float(np.sqrt(np.mean((a - b_) ** 2)))
    rf = RandomForestRegressor(B, max_features=1 / 3, min_samples_leaf=5, oob_score=True, random_state=SEED, n_jobs=2).fit(Xtr, ytr)
    print(f"each patient is out of the bag for {oob.sum(axis=0).mean():.1f} of the {B} trees on average ({oob.mean():.3f}; theory {np.exp(-1):.3f})")
    print(pd.DataFrame([{"forest": "ours", "OOB RMSE": rmse(oob_pred, ytr[has]), "test RMSE": rmse(P_te.mean(axis=0), yte)},
                        {"forest": "scikit-learn", "OOB RMSE": rmse(rf.oob_prediction_, ytr), "test RMSE": rmse(rf.predict(Xte), yte)}]).to_string(index=False, float_format=lambda v: f"{v:.2f}"))

    # (b) patients that are in the bootstrap sample of every one of 10 trees
    no_oob = int((oob[:10].sum(axis=0) == 0).sum())
    sims = [np.sum(np.all([np.isin(np.arange(n), rng.integers(0, n, n)) for _ in range(10)], axis=0)) for _ in range(500)]
    print(f"with B = 10 trees: {no_oob} of {n} patients have no OOB tree in our forest; expected n (1 - (1-1/n)^n)^10 = {n * (1 - (1 - 1 / n) ** n) ** 10:.2f};"
          f" simulation over 500 repetitions: {np.mean(sims):.2f}")
    cum = [int(np.sum(oob[:k].sum(axis=0) == 0)) for k in [5, 10, 20, 50]]
    print("patients without any OOB tree for B = 5, 10, 20, 50 (our forest):", cum)


solution_11_7()

# %% [markdown]
# Our forest agrees with the library's up to the variation between two forests of $300$ trees grown from different random draws: the OOB RMSE is $58.12$ against $57.96$ and the test RMSE $52.21$ against $52.50$. Each patient is out of the bag for $110.5$ of the $300$ trees on average, $36.8\%$ as in Proposition 11.9. For (b), a patient is in the bootstrap sample of a given tree with probability $0.632$, so the probability of being in all $10$ samples is $0.632^{10}=0.0102$ and the expected number of patients without an OOB tree is $331\cdot0.0102=3.40$; a simulation over $500$ repetitions gives $3.37$. Our forest has one such patient, which is unremarkable (the count is close to a Poisson variable with mean $3.4$, which takes a value of at most $1$ about $15\%$ of the time). With $B=5$ trees $37$ patients ($11\%$) have no OOB prediction, with $B=20$ essentially none ($331\cdot0.632^{20}=0.03$): the OOB error of a very small forest is computed on fewer patients, or on fewer trees per patient, and is more variable.

# %%
def solution_11_8():
    from sklearn.datasets import load_diabetes
    from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
    from sklearn.model_selection import train_test_split

    d = load_diabetes()
    Xtr, Xte, ytr, yte = train_test_split(d.data, d.target, test_size=0.25, random_state=SEED)
    R, n_small, B = 40, 100, 50
    makers = {
        "random forest": lambda s: RandomForestRegressor(B, max_features=1 / 3, min_samples_leaf=5, random_state=s, n_jobs=2),
        "extremely randomized trees": lambda s: ExtraTreesRegressor(B, max_features=1 / 3, min_samples_leaf=5, random_state=s, n_jobs=2),
    }
    rng = np.random.default_rng(SEED)
    sets = [rng.choice(len(ytr), n_small, replace=False) for _ in range(R)]
    rows = []
    for name, make in makers.items():
        P = np.zeros((R, B, len(yte)))
        for r, idx in enumerate(sets):
            f = make(r).fit(Xtr[idx], ytr[idx])
            P[r] = np.array([t.predict(Xte) for t in f.estimators_])
        sigma2 = P.var(axis=0, ddof=1).mean()
        cov = np.mean([np.mean((P[:, 2 * k] - P[:, 2 * k].mean(axis=0)) * (P[:, 2 * k + 1] - P[:, 2 * k + 1].mean(axis=0))) * R / (R - 1) for k in range(B // 2)])
        var_avg = P.mean(axis=1).var(axis=0, ddof=1).mean()
        full = make(0).fit(Xtr, ytr)
        rows.append({"method": name, "sigma^2": sigma2, "rho": cov / sigma2, "rho sigma^2": cov, "variance of the average of 50": var_avg,
                     "formula (11.2)": cov + (sigma2 - cov) / B, "test RMSE (full training set)": float(np.sqrt(np.mean((full.predict(Xte) - yte) ** 2)))})
    print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:.3g}"))


solution_11_8()

# %% [markdown]
# The extra randomization acts almost entirely on $\sigma^2$, not on $\rho$. The variance of a single tree falls from $\sigma^2=1970$ for the random forest to $1220$ for the extremely randomized trees ($-38\%$), while the correlation is about the same ($0.068$ and $0.063$), so the variance of the average of $50$ trees is $171$ against $92$. Equation (11.2) reproduces both ($170$ and $171$ for the forest, $98.9$ and $92.1$ for the extremely randomized trees, a $7\%$ difference with only $40$ training sets). The price is the bias: a random threshold is a worse cut than the best one, and on the whole training set the test RMSE is $53.3$ against $51.8$ for the forest. Whether the variance saved is worth the bias added depends on the data, which is why `ExtraTreesRegressor` is a candidate to try next to the forest and not a replacement for it.

# %%
def solution_11_9():
    from sklearn.datasets import load_breast_cancer
    from sklearn.ensemble import GradientBoostingClassifier
    from sklearn.metrics import log_loss
    from sklearn.model_selection import StratifiedKFold, train_test_split
    from sklearn.tree import DecisionTreeRegressor

    bc = load_breast_cancer()
    y_all = 1 - bc.target
    Xtr, Xte, ytr, yte = train_test_split(bc.data, y_all, test_size=0.25, random_state=SEED, stratify=y_all)

    def boost(X, y, M, nu=0.1, depth=2, lam=0.0, Xva=None, yva=None):
        """Gradient boosting with the logistic loss and Newton leaf values. Returns the model and, if a validation set is given, its log loss after each round."""
        p0 = y.mean()
        F0 = np.log(p0 / (1 - p0))
        F, Fva = np.full(len(y), F0), (np.full(len(yva), F0) if Xva is not None else None)
        trees, vals, va_loss = [], [], []
        for m in range(M):
            p = 1 / (1 + np.exp(-F))
            r = y - p
            t = DecisionTreeRegressor(max_depth=depth, random_state=SEED).fit(X, r)
            leaf = t.apply(X)
            num = np.bincount(leaf, weights=r, minlength=t.tree_.node_count)
            den = np.bincount(leaf, weights=p * (1 - p), minlength=t.tree_.node_count)
            val = np.divide(num, den + lam, out=np.zeros_like(num), where=den > 1e-150)
            F = F + nu * val[leaf]
            trees.append(t); vals.append(val)
            if Xva is not None:
                Fva = Fva + nu * val[t.apply(Xva)]
                va_loss.append(log_loss(yva, np.clip(1 / (1 + np.exp(-Fva)), 1e-12, 1 - 1e-12)))
        return (F0, trees, vals, nu), np.array(va_loss)

    def decision(model, X, upto=None):
        F0, trees, vals, nu = model
        return F0 + nu * sum(v[t.apply(X)] for t, v in list(zip(trees, vals))[:upto])

    model, _ = boost(Xtr, ytr, 100)
    for M in [20, 100]:
        sk = GradientBoostingClassifier(n_estimators=M, learning_rate=0.1, max_depth=2, random_state=SEED).fit(Xtr, ytr)
        diff = np.abs(decision(model, Xte, M) - sk.decision_function(Xte))
        print(f"M = {M:3d}: largest difference of the decision functions on the test inputs {diff.max():.1e} (mean {diff.mean():.1e}); same predicted classes: {np.array_equal(decision(model, Xte, M) > 0, sk.decision_function(Xte) > 0)}")

    skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
    M_max = 300
    curves = {}
    for lam in [0.0, 1.0, 10.0]:
        c = np.zeros(M_max)
        for tr, va in skf.split(Xtr, ytr):
            _, l = boost(Xtr[tr], ytr[tr], M_max, lam=lam, Xva=Xtr[va], yva=ytr[va])
            c += l / skf.get_n_splits()
        curves[lam] = c
    print(pd.DataFrame([{"lambda": lam, "minimum CV log loss": c.min(), "at round": int(np.argmin(c)) + 1, "CV log loss at round 300": c[-1]} for lam, c in curves.items()]).to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    fig, ax = plt.subplots(figsize=(6.6, 4.0))
    for (lam, c), color, ls in zip(curves.items(), [BLUE, ORANGE, GREEN], ["-", "--", ":"]):
        ax.plot(np.arange(1, M_max + 1), c, color=color, ls=ls, lw=2, label=rf"$\lambda$ = {lam:g}")
    ax.set(xlabel="boosting rounds", ylabel="5-fold CV log loss", ylim=(0, 0.4), title=r"Newton boosting, depth 2, $\nu=0.1$")
    ax.legend(frameon=False)
    plt.show()


solution_11_9()

# %% [markdown]
# After $20$ rounds the decision functions agree to $2\cdot10^{-15}$, and at $100$ rounds the largest difference over the test inputs is $0.69$ on the log-odds scale for one input (mean $0.007$), with the same predicted class for every test patient: the pattern of Section 11.9.2, agreement to rounding and then a divergence at a near-tie (we did not trace this particular divergence). Without regularization the minimum of the $5$-fold cross-validated log loss is $0.1259$ at round $100$, as for the library in Section 11.9.5, and it rises to $0.1597$ at round $300$. With $\lambda=1$ the minimum is **lower and later**, $0.1077$ at round $252$, and the curve is flat up to $300$ rounds ($0.1081$); with $\lambda=10$ learning is too slow, and at round $300$ the curve ($0.1208$) is still falling. The reason is in the denominator of the leaf value $\sum(y_i-p_i)/(\sum p_i(1-p_i)+\lambda)$: a leaf that holds a few patients whom the model already predicts with confidence has $\sum p_i(1-p_i)\approx0$, and without $\lambda$ the step is huge there; this is the source of the overconfidence of Section 11.9.5, and the penalty of Proposition 11.14 removes it where it matters. A moderate $\lambda$ is better than none and than a large one.

# %%
def solution_11_10():
    from sklearn.datasets import load_diabetes
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.linear_model import LassoCV
    from sklearn.model_selection import KFold, train_test_split
    from sklearn.preprocessing import StandardScaler

    d = load_diabetes()
    names = list(d.feature_names)
    Xtr, _, ytr, _ = train_test_split(d.data, d.target, test_size=0.25, random_state=SEED)
    Xf, Xv, yf, yv = train_test_split(Xtr, ytr, test_size=0.25, random_state=SEED)
    print(f"forest grown on {len(yf)} patients, importances measured on {len(yv)} others")
    rg = np.random.default_rng(SEED)

    def study(X_fit, X_val, n_perm=30, groups=()):
        rf = RandomForestRegressor(300, max_features=1 / 3, min_samples_leaf=5, random_state=SEED, n_jobs=2).fit(X_fit, yf)
        base = rf.predict(X_val)
        cols = [[j] for j in range(X_val.shape[1])] + [list(g) for g in groups]
        preds = np.zeros((len(cols), n_perm, len(yv)))
        for c, cc in enumerate(cols):
            for k in range(n_perm):
                Xp = X_val.copy()
                Xp[:, cc] = X_val[rg.permutation(len(yv))][:, cc]
                preds[c, k] = rf.predict(Xp)
        return rf, base, cols, preds

    def increase(base, preds, idx):
        rm = lambda p: np.sqrt(np.mean((p - yv[idx]) ** 2, axis=-1))
        return (rm(preds[..., idx]) - rm(base[idx])).mean(axis=-1)

    j1, j2 = names.index("s1"), names.index("s2")
    rf, base, cols, preds = study(Xf, Xv, groups=[(j1, j2)])
    all_idx = np.arange(len(yv))
    imp = increase(base, preds, all_idx)
    boots = np.array([increase(base, preds, rg.integers(0, len(yv), len(yv))) for _ in range(500)])
    lo, hi = np.percentile(boots, [2.5, 97.5], axis=0)
    tab = pd.DataFrame({"feature": names + ["s1 + s2 together"], "MDI": list(rf.feature_importances_) + [np.nan],
                        "permutation: RMSE increase": imp, "95% CI low": lo, "95% CI high": hi})
    print(tab.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"correlation of s1 and s2 in the training set: {np.corrcoef(Xtr[:, j1], Xtr[:, j2])[0, 1]:.3f}; baseline RMSE on the validation patients {np.sqrt(np.mean((base - yv) ** 2)):.2f}")

    # (c) twenty noise columns
    noise_f, noise_v = rg.standard_normal((len(yf), 20)), rg.standard_normal((len(yv), 20))
    rf2, base2, cols2, preds2 = study(np.c_[Xf, noise_f], np.c_[Xv, noise_v], n_perm=20)
    imp2 = increase(base2, preds2, all_idx)
    print(f"\nwith 20 noise columns: largest MDI among them {rf2.feature_importances_[10:].max():.4f} (largest MDI of a real feature {rf2.feature_importances_[:10].max():.4f});"
          f" largest permutation increase among them {imp2[10:].max():.3f} (largest of a real feature {imp2[:10].max():.3f}); sum of the MDI of the noise {rf2.feature_importances_[10:].sum():.4f}")

    # (d) the lasso at the one-SE value of lambda
    sc = StandardScaler().fit(Xtr)
    lc = LassoCV(alphas=100, cv=KFold(10, shuffle=True, random_state=SEED)).fit(sc.transform(Xtr), ytr)
    mean, se = lc.mse_path_.mean(axis=1), lc.mse_path_.std(axis=1, ddof=1) / np.sqrt(10)
    i_min = int(np.argmin(mean))
    i_1se = int(np.where(mean <= mean[i_min] + se[i_min])[0].min())
    from sklearn.linear_model import Lasso
    w = Lasso(alpha=lc.alphas_[i_1se], max_iter=100000).fit(sc.transform(Xtr), ytr).coef_
    print(f"\nlasso at the one-SE value (lambda = {lc.alphas_[i_1se]:.2f}) keeps: {[n for n, v in zip(names, w) if v != 0]}")
    print("permutation importance with a 95% interval above zero:", [n for n, l in zip(names, lo[:10]) if l > 0])
    print("the three largest MDI:", [names[j] for j in np.argsort(-rf.feature_importances_)[:3]])


solution_11_10()

# %% [markdown]
# With only $83$ validation patients the intervals are wide. The permutation importance singles out `bmi` ($6.52$ RMSE units, interval $3.18$ to $9.91$) and `s5` ($5.75$, $1.89$ to $9.88$); `sex` is small but its interval is above zero ($0.37$, $0.15$ to $0.56$); `bp` ($2.10$) and `s3` ($0.83$) have intervals that contain zero. For (b), the result is not the one of Section 11.7.2: `s1` and `s2` have *negative* importances ($-0.89$ and $-0.63$) and the pair permuted together $-1.50$ (interval $-2.61$ to $-0.31$), that is, the forest does *better* on the validation patients when they are scrambled. They are correlated at $0.893$, but they carry no information that the other features lack, and a forest that splits on them fits noise; the MDI nevertheless gives them $0.046$ and $0.049$, about $10\%$ of the total. The rule of permuting a correlated group together matters when the group carries information, as the six size features of Breast Cancer do, and does not turn a useless group into an important one; a negative importance is a sign that the model is hurt by the feature. For (c) the contrast is sharp: the $20$ noise columns receive in all $0.264$ of the MDI (the largest, $0.0237$, against $0.2378$ for the best real feature), while the largest permutation importance among them is $0.29$ RMSE units against $8.26$ for the best real feature. For (d) the lasso at the one-SE value keeps `sex`, `bmi`, `bp`, `s3` and `s5`, the five features of Chapter 10; the permutation importance with an interval above zero gives `sex`, `bmi` and `s5`, and the three largest MDI are `bmi`, `s5` and `bp`. The three lists agree on `bmi` and `s5`, and differ on the features that the lasso keeps and the forest measures with an interval that includes zero, a difference that $83$ validation patients cannot resolve.

# %% [markdown]
# ## C.12 Chapter 12
#
# ### Manual exercises
#
# **Solution 12.1 — A fixed point of Lloyd's algorithm as bad as one likes.**
#
# (a) The mean of the left pair $(-a,\pm\frac12)$ is $(-a,0)$ and each of the two points is at distance $\frac12$ from it, so the pair contributes $2\cdot\frac14=\frac12$, and the same holds for the right pair: $J_{\mathrm{LR}}=1$. The mean of the upper pair $(\pm a,\frac12)$ is $(0,\frac12)$ and each point is at distance $a$ from it, so $J_{\mathrm{UD}}=2\cdot2a^2=4a^2$.
#
# (b) With the centers $(\mp a,0)$ the point $(-a,\pm\frac12)$ is at squared distance $\frac14$ from the left center and $4a^2+\frac14$ from the right one, so the assignment does not change, and the means of the two pairs are again the centers: a fixed point. With the centers $(0,\pm\frac12)$ the point $(\pm a,\frac12)$ is at squared distance $a^2$ from the upper center and $a^2+1$ from the lower one: again nothing moves.
#
# (c) The ratio of the two objectives is $J_{\mathrm{UD}}/J_{\mathrm{LR}}=4a^2$, which is as large as one likes. The left/right partition is optimal for $a>\frac12$: the diagonal pairs give $4a^2+1$, and the partitions into three points and one point give $\frac13(8a^2+2)$ (the sum of the squared distances of the three points divided by $3$), which exceeds $1$ as soon as $a^2>\frac18$. So *a fixed point of Lloyd's algorithm carries no guarantee on its objective*: the monotone decrease of Section 12.3 proves convergence, not quality.
#
# (d) The squared distances of the other three points from $(-a,-\frac12)$ are $1$ for $(-a,\frac12)$, $4a^2$ for $(a,-\frac12)$ and $4a^2+1$ for $(a,\frac12)$, with sum $8a^2+2$. The probability that the second center is $(-a,\frac12)$ is therefore
# $$\frac{1}{8a^2+2}\ \ (=0.100\text{ for }a=1,\ 0.029\text{ for }a=2,\ 0.005\text{ for }a=5),\qquad\longrightarrow0\ \text{ as }a\to\infty .$$
# With the centers $(-a,-\frac12)$ and $(-a,\frac12)$ the point $(a,-\frac12)$ is closer to the first (by $1$ in squared distance) and $(a,\frac12)$ to the second, so Lloyd's algorithm starts from the upper/lower partition, the bad fixed point. With either other second center the assignment is left/right, the optimum. Uniform seeding of two distinct points ends in the bad fixed point with probability $\frac13$ (two of the six pairs of points are a left or a right pair) whatever $a$, and $k$-means++ with probability $1/(8a^2+2)$, which vanishes as the configuration gets worse: this is the mechanism of Theorem 12.6.
#
# **Solution 12.2 — The $k$-means objective with a Gram matrix.**
#
# (a) $\mathbf{Z}^\top\mathbf{Z}=\mathrm{diag}(n_1,\dots,n_k)$, so $\mathbf{H}^\top\mathbf{H}=\mathrm{diag}(n_j^{-1/2})\,\mathrm{diag}(n_j)\,\mathrm{diag}(n_j^{-1/2})=\mathbf{I}_k$. The $j$-th column of $\mathbf{H}$ is $\mathbf{1}_{C_j}/\sqrt{n_j}$, so $(\mathbf{H}^\top\mathbf{K}\mathbf{H})_{jj}=\frac1{n_j}\mathbf{1}_{C_j}^\top\mathbf{K}\mathbf{1}_{C_j}=n_j\lVert\boldsymbol\mu_j\rVert^2$. By the hint, $J=\sum_j\big(\sum_{i\in C_j}\lVert\mathbf{x}_i\rVert^2-n_j\lVert\boldsymbol\mu_j\rVert^2\big)=\mathrm{tr}(\mathbf{K})-\mathrm{tr}(\mathbf{H}^\top\mathbf{K}\mathbf{H})$. (Checked numerically on the best $3$-means partition of Iris, with $J=78.85$.)
#
# (b) $\mathrm{tr}(\mathbf{K})$ does not depend on the clustering, so minimizing $J$ is maximizing $\mathrm{tr}(\mathbf{H}^\top\mathbf{K}\mathbf{H})$ over the matrices $\mathbf{H}$ of the form above. These matrices have orthonormal columns, so the maximum over *all* $\mathbf{H}\in\mathbb{R}^{n\times k}$ with $\mathbf{H}^\top\mathbf{H}=\mathbf{I}_k$ is at least as large; by Ky Fan's theorem it is $\sum_{j\le k}\lambda_j(\mathbf{K})$, attained by the $k$ leading eigenvectors. Hence $J^\ast\ge\sum_{j>k}\lambda_j(\mathbf{K})$. The bound is not tight: for the centered Iris data and $k=3$ the eigenvalues of $\mathbf{K}$ are $630.0,\ 36.2,\ 11.7,\ 3.6,\ \dots$ with $\mathrm{tr}(\mathbf{K})=681.4$, so the bound is $3.55$ against $J^\ast=78.85$. It improves to $\sum_{j\ge3}\lambda_j=15.20$ if one uses that for centered data the vector $\mathbf{1}/\sqrt{n}$ is in the span of the columns of $\mathbf{H}$ and in the null space of $\mathbf{K}$, so that only $k-1$ directions are free; it remains far from $78.85$. The relaxed solution is a continuous embedding, and one still has to round it to a partition, which is what the $k$-means step of Section 12.8.2 does.
#
# (c) With the Gram matrix of a kernel in place of $\mathbf{X}\mathbf{X}^\top$ the algorithm is **kernel $k$-means**: the centers live in the feature space and are never computed, the distance of $\mathbf{x}_i$ to the center of $C_j$ is $K_{ii}-\frac2{n_j}\sum_{l\in C_j}K_{il}+\frac1{n_j^2}\sum_{l,m\in C_j}K_{lm}$. Its relaxation uses the leading eigenvectors of $\mathbf{K}$, while the relaxation of the normalized cut in Section 12.8.2 uses the leading eigenvectors of $\mathbf{D}^{-1/2}\mathbf{W}\mathbf{D}^{-1/2}$, that is, of the similarity matrix *normalized by the degrees*. The two coincide when all the degrees are equal; in general Dhillon, Guan and Kulis (2004) show that the normalized cut is the objective of a *weighted* kernel $k$-means, with weight $d_i$ for the example $i$ and the kernel $\mathbf{D}^{-1}\mathbf{W}\mathbf{D}^{-1}$ (up to a diagonal shift that makes it positive semidefinite).
#
# **Solution 12.3 — The adjusted Rand index by hand.**
#
# (a) The pairs together in both partitions are $\sum_{ij}\binom{n_{ij}}2=\binom32+0+0+\binom32=6$. Each partition has two classes of $4$, so it has $12$ pairs together and $28-12=16$ pairs apart; $6$ pairs are together in both, $(12-6)+(12-6)=12$ are together in exactly one, and $28-(12+12-6)=10$ are apart in both. The partitions agree on $6+10=16$ pairs: $\mathrm{RI}=16/28=0.571$. The expected number of pairs together in both under independence is $12\cdot12/28=5.143$, so
# $$\mathrm{ARI}=\frac{6-5.143}{\frac12(12+12)-5.143}=\frac{0.857}{6.857}=\frac18=0.125 .$$
#
# (b) Most of the agreement of the Rand index comes from the $10$ pairs that are apart in both partitions, and two unrelated partitions into two classes of four also have many such pairs: the expected value of $\mathrm{RI}$ under independence is $(28+2\cdot5.143-24)/28=0.510$. The observed $0.571$ is only $0.061$ above that, out of the $0.490$ that separates chance from perfect agreement: $0.061/0.490=0.125$, the ARI.
#
# (c) The margins fix $n_{11}=k$, $n_{12}=n_{21}=4-k$, $n_{22}=k$. The table $\begin{pmatrix}2&2\\2&2\end{pmatrix}$ has $\sum_{ij}\binom{n_{ij}}2=4$ pairs together in both, below the $5.143$ expected, so
# $$\mathrm{ARI}=\frac{4-5.143}{12-5.143}=-\frac16=-0.167,\qquad \mathrm{RI}=\frac{28+8-24}{28}=0.429 .$$
# This is the least favorable table with these margins ($k=0$ and $k=4$ give $\mathrm{ARI}=1$, $k=1$ and $k=3$ give $0.125$): each class of the first partition is split evenly by the second, which is *less* agreement than chance.
#
# **Solution 12.4 — Two triangles and a bridge.**
#
# (a) The degrees are $(2,2,3,3,2,2)$ and
# $$\mathbf{L}=\begin{pmatrix}2&-1&-1&0&0&0\\-1&2&-1&0&0&0\\-1&-1&3&-1&0&0\\0&0&-1&3&-1&-1\\0&0&0&-1&2&-1\\0&0&0&-1&-1&2\end{pmatrix}.$$
#
# (b) Only the bridge crosses: $\mathrm{cut}(A,\bar A)=1$. $\mathrm{RatioCut}=1\cdot(\frac13+\frac13)=\frac23$, and since $\mathrm{vol}(A)=\mathrm{vol}(\bar A)=7$, $\mathrm{Ncut}=1\cdot(\frac17+\frac17)=\frac27=0.286$. For $\mathbf{f}=(1,1,1,-1,-1,-1)$, $\mathbf{f}^\top\mathbf{L}\mathbf{f}=\sum_{\text{edges}}(f_i-f_j)^2$ has the single nonzero term $(1-(-1))^2=4$, and $n\cdot\mathrm{RatioCut}=6\cdot\frac23=4$: the identity of Proposition 12.16(a). Moreover $\mathbf{f}^\top\mathbf{1}=0$ and $\lVert\mathbf{f}\rVert^2=6=n$, as the proposition requires.
#
# (c) For $\mathbf{v}=(a,a,b,-b,-a,-a)$ the equations of the vertices $1$ and $3$ are $(\mathbf{L}\mathbf{v})_1=2a-a-b=\lambda a$ and $(\mathbf{L}\mathbf{v})_3=3b-2a+b=\lambda b$. From the first, $b=(1-\lambda)a$; inserting it in the second, $4(1-\lambda)-2=\lambda(1-\lambda)$, that is,
# $$\lambda^2-5\lambda+2=0,\qquad\lambda=\frac{5\mp\sqrt{17}}{2}=0.4384\ \text{ or }\ 4.5616 .$$
# The smaller is $\lambda_2$ (the eigenvalues of $\mathbf{L}$ are $0,\ 0.4384,\ 3,\ 3,\ 3,\ 4.5616$, checked numerically), and $\lambda_2=0.438\le\mathrm{RatioCut}=0.667$, as the relaxation bound of Section 12.8.2 requires. The Fiedler vector is proportional to $(1,1,0.562,-0.562,-1,-1)$, since $b=(1-\lambda_2)a=0.562\,a$: its signs recover exactly the two triangles, which is the cut of minimum RatioCut here (every other cut of this graph removes at least two edges).
#
# **Solution 12.5 — Harmonic functions and random walks.**
#
# (a) The system (12.6) says $d_if_i=\sum_jw_{ij}f_j$ for every unlabeled $i$: $f_i$ is the average of the values of its neighbors, weighted by $w_{ij}$. First, $\mathbf{L}_{uu}$ is invertible: for the auxiliary vector $\mathbf{f}=(\mathbf{0},\mathbf{f}_u)$, which vanishes on the labeled vertices, $\mathbf{f}_u^\top\mathbf{L}_{uu}\mathbf{f}_u=\mathbf{f}^\top\mathbf{L}\mathbf{f}=\frac12\sum w_{ij}(f_i-f_j)^2\ge0$, with equality only if $\mathbf{f}$ is constant on the connected graph, hence zero. Now let $M$ be the maximum of $f$ over all vertices and suppose it is attained at an unlabeled vertex $i$ with $M>1$. Then $f_i$ is an average of values at most $M$, so all its neighbors have value $M$; repeating along a path to a labeled vertex, where the value is at most $1<M$, gives a contradiction. Hence $f\le1$ and, by the same argument, $f\ge0$. For several classes each column of the score matrix is harmonic with labels in $\{0,1\}$, hence in $[0,1]$, and the sum $\mathbf{s}$ of the columns solves $\mathbf{L}_{uu}\mathbf{s}=\mathbf{W}_{ul}\mathbf{1}_l$ (the labeled rows of the one-hot matrix sum to $1$); since $\mathbf{L}\mathbf{1}=\mathbf{0}$, the vector $\mathbf{1}_u$ solves the same system, and by invertibility $\mathbf{s}=\mathbf{1}_u$.
#
# (b) Conditioning on the first step, $h_i=\sum_jP_{ij}h_j$ for an unlabeled $i$, with $h_j=f_j\in\{0,1\}$ at a labeled vertex (the walk stops there). Multiplying by $d_i$: $d_ih_i-\sum_{j\in u}w_{ij}h_j=\sum_{j\in l}w_{ij}f_j$, that is, $\mathbf{L}_{uu}\mathbf{h}_u=\mathbf{W}_{ul}\mathbf{f}_l$, the system (12.6). On a finite connected graph with a labeled vertex the walk reaches the labeled set with probability $1$, so $\mathbf{h}$ is well defined; the solution of the system is unique, so $\mathbf{h}_u=\mathbf{f}_u$.
#
# (c) On the path with $f_1=0$ and $f_5=1$ the harmonic conditions are $f_2=\frac12(f_1+f_3)$, $f_3=\frac12(f_2+f_4)$, $f_4=\frac12(f_3+f_5)$, solved by linear interpolation: $\mathbf{f}=(0,\ 0.25,\ 0.5,\ 0.75,\ 1)$, the gambler's ruin probabilities $(i-1)/4$ (checked by solving $\mathbf{L}_{uu}\mathbf{f}_u=\mathbf{W}_{ul}\mathbf{f}_l$).
#
# (d) If a connected component has no labeled vertex, the block of $\mathbf{L}_{uu}$ for its vertices is the Laplacian of the component, which is singular (the indicator of the component is in its null space), and the right-hand side vanishes there because no edge leaves the component. The system has infinitely many solutions, one for each constant on the component: the labels say nothing about it, and the random walk never reaches a labeled vertex, so $\mathbf{h}$ is not defined. In practice the graph must be connected (a larger $m$ for the nearest-neighbor graph, Section 12.8.4) or each component must receive a label; this is the situation of the examples that no label can reach in Section 12.9.2.

# %% [markdown]
# ### Python exercises

# %%
def solution_12_6():
    from sklearn.cluster import KMeans
    from sklearn.datasets import load_breast_cancer
    from sklearn.metrics import adjusted_rand_score, silhouette_score
    from sklearn.preprocessing import StandardScaler

    bc = load_breast_cancer()
    y = 1 - bc.target                                              # malignant = 1, as in the chapter
    X = StandardScaler().fit_transform(bc.data)
    ks = list(range(1, 9))

    def gap_statistic(X, ks, B=20):
        rng = np.random.default_rng(SEED)
        lo, hi = X.min(axis=0), X.max(axis=0)
        log_j = np.array([np.log(KMeans(k, n_init=10, random_state=SEED).fit(X).inertia_) for k in ks])
        ref = np.array([[np.log(KMeans(k, n_init=3, random_state=SEED).fit(rng.uniform(lo, hi, X.shape)).inertia_) for k in ks] for _ in range(B)])
        gap, s = ref.mean(axis=0) - log_j, ref.std(axis=0) * np.sqrt(1 + 1 / B)
        chosen = next((ks[i] for i in range(len(ks) - 1) if gap[i] >= gap[i + 1] - s[i + 1]), None)
        return gap, chosen

    def stability(X, k, reps=15):
        rng = np.random.default_rng(SEED)
        out = []
        for _ in range(reps):
            perm = rng.permutation(len(X))
            half = len(X) // 2
            m1 = KMeans(k, n_init=3, random_state=int(rng.integers(10 ** 9))).fit(X[perm[:half]])
            m2 = KMeans(k, n_init=3, random_state=int(rng.integers(10 ** 9))).fit(X[perm[half:2 * half]])
            out.append(adjusted_rand_score(m1.predict(X), m2.predict(X)))
        return np.mean(out)

    models = {k: KMeans(k, n_init=10, random_state=SEED).fit(X) for k in ks}
    gap, k_gap = gap_statistic(X, ks)
    table = pd.DataFrame({"k": ks, "J": [models[k].inertia_ for k in ks], "silhouette": [np.nan] + [silhouette_score(X, models[k].labels_) for k in ks[1:]],
                          "gap": gap, "stability": [np.nan] + [stability(X, k) for k in ks[1:]], "ARI with the diagnosis": [adjusted_rand_score(y, models[k].labels_) for k in ks]})
    print(table.to_string(index=False, float_format=lambda v: f"{v:.3f}" if abs(v) < 100 else f"{v:.1f}"))
    print(f"\nbest silhouette: k = {int(table.loc[table['silhouette'].idxmax(), 'k'])}; best stability: k = {int(table.loc[table['stability'].idxmax(), 'k'])}; "
          f"gap rule: " + (f"k = {k_gap}" if k_gap else "no k up to 8 satisfies the rule"))

    # (b) the scale of the features at k = 2
    rows = []
    for name, Z in [("standardized", X), ("raw", bc.data), ("min-max", (bc.data - bc.data.min(0)) / np.ptp(bc.data, axis=0))]:
        lab = KMeans(2, n_init=10, random_state=SEED).fit_predict(Z)
        groups = sorted(((int((lab == c).sum()), round(float(y[lab == c].mean()), 3)) for c in range(2)), reverse=True)
        rows.append({"features": name, "ARI with the diagnosis": adjusted_rand_score(y, lab), "clusters (size, malignant share)": groups})
    print("\n" + pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    raw = bc.data.std(axis=0)
    print("raw features with the largest standard deviation:", ", ".join(f"{bc.feature_names[j]} ({raw[j]:.0f})" for j in np.argsort(-raw)[:3]))

    # (c) the features that separate the two clusters of the standardized solution
    m2 = models[2]
    diff = np.abs(m2.cluster_centers_[0] - m2.cluster_centers_[1])
    top = np.argsort(-diff)[:6]
    print("\nstandardized solution, k = 2: features with the largest difference of the cluster means (standard-deviation units)")
    for j in top:
        print(f"  {bc.feature_names[j]:<24s} {diff[j]:.2f}")
    print(f"smallest differences: " + ", ".join(f"{bc.feature_names[j]} {diff[j]:.2f}" for j in np.argsort(diff)[:3]))
    print(f"mean difference over the 30 features {diff.mean():.2f}; distance between the two centers {np.linalg.norm(m2.cluster_centers_[0] - m2.cluster_centers_[1]):.2f}")


solution_12_6()

# %% [markdown]
# For (a), the objective gives no clear elbow beyond $k=2$: $J^\ast(k)$ falls by $5475$ from $k=1$ to $k=2$ and then by $1534$, $803$, $700$, $588$, $430$ and $286$. The silhouette is largest at $k=2$ ($0.343$, against $0.314$ at $k=3$) and so is the stability ($0.893$, against $0.835$ at $k=3$ and $0.591$ at $k=4$). The gap statistic grows from $1.64$ to $2.28$ without leveling off, so that the one-standard-error rule selects no $k$ up to $8$; as on the data sets of Section 12.5, the gap statistic is uninformative here. The silhouette, the stability and the largest drop of $J^\ast$ point to $k=2$, which is also the number of diagnoses; the gap statistic points to none. The partition at $k=2$ has ARI $0.654$ with the diagnosis: clusters of $375$ and $194$ patients with $9.6\%$ and $90.7\%$ malignant tumors. The ARI of the partitions with $3$ and $4$ clusters is lower ($0.511$ and $0.552$), as it must be when the labels have two classes.
#
# For (b) the scale of the features matters, as in Section 12.3.5. On the raw features the largest standard deviations are those of the area features (`worst area` $569$, `mean area` $352$, `area error` $45$, against values of at most a few units for most of the others), so that the distances are almost entirely distances in area: the ARI falls to $0.491$, with clusters of $438$ patients ($18.7\%$ malignant, about $82$ of the $212$ malignant tumors) and $131$ patients ($99.2\%$ malignant). With the features scaled to $[0,1]$ the ARI is $0.730$ (clusters of $380$ and $189$ patients, $8.4\%$ and $95.2\%$ malignant), *higher* than the $0.654$ of the standardized features. No scaling is best in general (on Wine the standardized features were the best, with ARI $0.897$ against $0.854$ for $[0,1]$), and choosing the scaling by its ARI with the diagnosis would use the labels that the clustering is supposed not to see.
#
# For (c), the six features with the largest difference of the two cluster means, in standard deviations of the feature, are `mean concave points` ($1.72$), `worst concave points` ($1.70$), `mean concavity` ($1.70$), `worst concavity` ($1.57$), `worst perimeter` ($1.56$) and `mean compactness` ($1.54$): the clusters differ above all in the irregularity of the contour of the nuclei (concavity, concave points, compactness) and in their size. The features that contribute least are standard-error features, `texture error` ($0.06$), `smoothness error` ($0.07$) and `symmetry error` ($0.22$). The mean difference over the $30$ features is $1.10$ and the two centers are $6.54$ apart.

# %%
def solution_12_7():
    from sklearn.cluster import KMeans, MiniBatchKMeans
    from sklearn.datasets import load_sample_image

    pix = load_sample_image("china.jpg").reshape(-1, 3).astype(float) / 255
    k = 16
    rng0 = np.random.default_rng(SEED)
    sub = pix[rng0.choice(len(pix), 20000, replace=False)]                # the fixed evaluation subsample
    pool = pix[rng0.choice(len(pix), 2000, replace=False)]                 # a small pool for the k-means++ seeding of every method

    def distortion(C):
        return float(((sub[:, None, :] - C[None]) ** 2).sum(-1).min(axis=1).mean())

    def pp_seeds(P, rng):
        C = [P[rng.integers(len(P))]]
        for _ in range(k - 1):
            d2 = ((P[:, None, :] - np.array(C)[None]) ** 2).sum(-1).min(axis=1)
            C.append(P[rng.choice(len(P), p=d2 / d2.sum())])
        return np.array(C)

    def minibatch(b, iters, seed, record):
        """Sculley's algorithm. The sequential update mu <- mu + (x - mu)/v, with v incremented at each assigned pixel,
        is the running mean of all the pixels ever assigned to the center, so a whole batch can be processed at once."""
        rng = np.random.default_rng(seed)
        C = pp_seeds(pool, rng)
        v = np.zeros(k)
        hist = {}
        for t in range(1, iters + 1):
            batch = pix[rng.integers(0, len(pix), b)]
            nearest = ((batch[:, None, :] - C[None]) ** 2).sum(-1).argmin(axis=1)
            cnt = np.bincount(nearest, minlength=k)
            sums = np.zeros((k, 3))
            np.add.at(sums, nearest, batch)
            hit = cnt > 0
            C[hit] = (v[hit, None] * C[hit] + sums[hit]) / (v[hit] + cnt[hit])[:, None]
            v += cnt
            if t in record:
                hist[t] = distortion(C)
        return hist

    def lloyd(seed):
        """Lloyd's algorithm on the subsample; returns the distortion after every iteration."""
        C = pp_seeds(pool, np.random.default_rng(seed))
        hist = []
        for _ in range(300):
            lab = ((sub[:, None, :] - C[None]) ** 2).sum(-1).argmin(axis=1)
            newC = np.array([sub[lab == j].mean(axis=0) if (lab == j).any() else C[j] for j in range(k)])
            hist.append(distortion(newC))
            if np.allclose(newC, C, atol=1e-12):
                break
            C = newC
        return np.array(hist)

    reps, iters = 5, 2000
    record = set(range(10, iters + 1, 10))
    cost_it = len(sub) * k                                              # distance evaluations of one Lloyd iteration
    ref = KMeans(k, n_init=10, random_state=SEED).fit(sub)
    ll = [lloyd(r) for r in range(reps)]
    d_lloyd = np.mean([h[-1] for h in ll])
    to_1pct = [int(np.argmax(h <= 1.01 * h[-1])) + 1 for h in ll]
    print(f"Lloyd on the {len(sub):,} pixels ({reps} seedings): final distortion {d_lloyd:.5f} (best of ten starts of scikit-learn: {distortion(ref.cluster_centers_):.5f});"
          f" {np.mean([len(h) for h in ll]):.0f} iterations to convergence, {np.mean(to_1pct):.0f} to come within 1% of the final value; {cost_it:,} distance evaluations per iteration")
    mb = {b: [minibatch(b, iters, 1000 + r, record) for r in range(reps)] for b in (100, 1000)}
    rows = [{"batch size": b, **{f"after {t} it.": np.mean([h[t] for h in H]) for t in (10, 50, 100, 500, 2000)}} for b, H in mb.items()]
    print("\ndistortion of the mini-batch algorithm (mean over the repetitions):")
    print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:.5f}"))
    sk = MiniBatchKMeans(k, batch_size=1000, n_init=1, random_state=SEED).fit(sub)
    print(f"scikit-learn MiniBatchKMeans (batch 1000, fitted on the subsample): distortion {distortion(sk.cluster_centers_):.5f}, {sk.n_steps_} mini-batch steps = {sk.n_steps_ * 1000 * k:,} distance evaluations")
    print("\ndistance evaluations needed to come within 1% and within 3% of the final distortion of Lloyd (the first multiple of 10 iterations that gets there):")
    print(f"  Lloyd: {np.mean(to_1pct) * cost_it:,.0f} for 1% (all {reps} runs)")
    for b, H in mb.items():
        for tol in (1.01, 1.03):
            hit = [min(t for t in record if h[t] <= tol * d_lloyd) for h in H if any(h[t] <= tol * d_lloyd for t in record)]
            print(f"  mini-batch, b = {b}, within {100 * (tol - 1):.0f}%: reached in {len(hit)} of {reps} runs"
                  + (f", after {np.mean(hit):.0f} iterations on average = {np.mean(hit) * b * k:,.0f} distance evaluations" if hit else ""))
    fig, ax = plt.subplots()
    ts = np.array(sorted(record))
    for b, col in [(100, BLUE), (1000, ORANGE)]:
        ax.plot(ts * b * k, np.mean([[h[t] for t in ts] for h in mb[b]], axis=0), color=col, label=f"mini-batch, b = {b} (mean of {reps})")
    T = max(len(h) for h in ll)
    h = np.mean([np.r_[h, [h[-1]] * (T - len(h))] for h in ll], axis=0)       # a run that has converged keeps its final value
    ax.plot(np.arange(1, T + 1) * cost_it, h, color=GREEN, marker="o", ms=3, label=f"Lloyd (mean of {reps})")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set(xlabel="distance evaluations", ylabel="distortion on the subsample", title="mini-batch k-means and Lloyd, k = 16")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3, fontsize=9, frameon=False)
    plt.show()


solution_12_7()

# %% [markdown]
# The sequential update of Sculley's algorithm, $\boldsymbol\mu_j\leftarrow\boldsymbol\mu_j+(\mathbf{x}-\boldsymbol\mu_j)/v_j$ with $v_j$ incremented at every pixel assigned to the center, is the running mean of all the pixels ever assigned to it, so that a whole batch can be processed at once by $\boldsymbol\mu_j\leftarrow(v_j\boldsymbol\mu_j+\sum\mathbf{x})/(v_j+m_j)$, where $m_j$ pixels of the batch go to the center $j$; the code does so, and the table below is identical, to the digits shown, to the one obtained with a loop over the pixels. All the methods are seeded by $k$-means++ on the same pool of $2000$ pixels, with five seedings.
#
# Lloyd's algorithm on the subsample of $20{,}000$ pixels converges in $55$ iterations on average, to a distortion of $0.00554$ (about $320{,}000$ distance evaluations per iteration). The best of ten $k$-means++ starts of scikit-learn reaches $0.00526$: the difference between local minima ($5\%$) is as large as the differences between the methods below, so that the comparison is a comparison of orders of magnitude and not of the last digit. The mini-batch algorithm has these distortions (mean of five runs):
#
# | batch | after $10$ it. | $50$ | $100$ | $500$ | $2000$ |
# |---|---|---|---|---|---|
# | $b=100$ | $0.00621$ | $0.00589$ | $0.00581$ | $0.00564$ | $0.00558$ |
# | $b=1000$ | $0.00618$ | $0.00585$ | $0.00579$ | $0.00570$ | $0.00566$ |
#
# At the same number of *iterations* the larger batch is slightly better up to $100$ iterations and worse from $500$ on, which is consistent with the fact that the steps $1/v_j$ shrink ten times faster when ten times more pixels are assigned at each iteration; at the same number of *distance evaluations* (an iteration costs $bk=1{,}600$ evaluations for $b=100$ and $16{,}000$ for $b=1000$) the small batch is far better, as the figure shows. To come within $1\%$ of the final distortion of Lloyd's algorithm, Lloyd needs $12$ iterations, that is, $3.97$ million distance evaluations (all five runs); the mini-batch algorithm with $b=100$ gets there in $3$ of the $5$ runs, after $517$ iterations on average, that is, $0.83$ million evaluations, about one fifth; with $b=1000$ only $2$ runs get there, after $200$ iterations, $3.2$ million evaluations, a small saving for the runs that get there. Within $3\%$ the algorithm with $b=100$ succeeds in all five runs after $278$ iterations ($0.44$ million evaluations) and the one with $b=1000$ in four runs after $338$ iterations ($5.4$ million). The mini-batch algorithm is thus a way to a *rough* solution at a fraction of the cost, and it does not converge to the exact local minimum: its distortion after $2000$ iterations is still above that of Lloyd's algorithm. scikit-learn's `MiniBatchKMeans` ($b=1000$, its own greedy $k$-means++ seeding and its own stopping rule, $55$ steps, $0.88$ million evaluations) reaches $0.00543$; its seeding differs from ours, so this number is only indicative. The count of distance evaluations does not include the seeding or the evaluation of the distortion, and it is machine independent, unlike running times.

# %%
def solution_12_8():
    from scipy.special import logsumexp
    from sklearn.cluster import KMeans
    from sklearn.datasets import load_iris
    from sklearn.metrics import adjusted_rand_score

    X = load_iris().data
    km = KMeans(3, n_init=10, random_state=SEED).fit(X)
    C0 = km.cluster_centers_
    rows = []
    for s2 in (4, 1, 0.25, 0.0625, 0.0156):
        M = C0.copy()
        for it in range(1, 200001):
            d2 = ((X[:, None, :] - M[None]) ** 2).sum(-1)
            logr = -d2 / (2 * s2)
            R = np.exp(logr - logsumexp(logr, axis=1, keepdims=True))      # responsibilities, equal weights
            M_new = (R.T @ X) / R.sum(axis=0)[:, None]                     # M-step: weighted means
            moved = np.linalg.norm(M_new - M, axis=1).max()
            M = M_new
            if moved < 1e-8:
                break
        d2 = ((X[:, None, :] - M[None]) ** 2).sum(-1)
        logr = -d2 / (2 * s2)
        R = np.exp(logr - logsumexp(logr, axis=1, keepdims=True))
        rows.append({"sigma^2": s2, "mean max r": R.max(axis=1).mean(), "EM iterations": it,
                     "ARI with k-means": adjusted_rand_score(km.labels_, R.argmax(axis=1)),
                     "max |mu - mu_kmeans|": np.linalg.norm(M - C0, axis=1).max(),
                     "examples with max r < 0.9": int((R.max(axis=1) < 0.9).sum())})
    print(f"Iris, k-means (best of 10 starts): J = {km.inertia_:.4f}; within-cluster variance per coordinate J/(np) = {km.inertia_ / X.size:.4f}")
    print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:.5g}"))


solution_12_8()

# %% [markdown]
# The scale of the problem is the within-cluster variance of the $k$-means solution, $J/(np)=78.85/600=0.131$ per coordinate: $\sigma^2=4$ and $1$ describe components much blurrier than the clusters, $\sigma^2=0.0156$ much sharper. As $\sigma^2$ decreases the mean largest responsibility rises from $0.443$ (not far above $1/3$, the value of equal responsibilities) through $0.751$, $0.950$ and $0.994$ to $0.999$, and the number of flowers whose largest responsibility is below $0.9$ falls from $150$ (all) to $100$, $25$, $2$ and $1$. The hard assignments of the mixture agree more and more with the $k$-means partition (ARI $0.485$, $0.866$, $0.961$, $0.980$, $1.000$) and the means approach the $k$-means centers (largest distance $1.90$, $0.72$, $0.153$, $0.019$, $0.0067$). This is Proposition 12.12: in the limit $\sigma^2\to0$ the responsibilities become $0$ or $1$ and the M-step becomes Lloyd's update. For a finite $\sigma^2$ the equality is never exact: at $\sigma^2=0.0156$ one flower still has a largest responsibility below $0.9$ and the means differ from the $k$-means centers by $0.0067$. The number of EM iterations until the means move by less than $10^{-8}$ falls from $160$ to $78$, $36$ and $17$ and is $31$ for the smallest variance; we do not interpret the last value.

# %%
def solution_12_9():
    from sklearn.cluster import KMeans
    from sklearn.datasets import load_digits
    from sklearn.metrics import adjusted_rand_score, pairwise_distances
    from sklearn.neighbors import NearestNeighbors, kneighbors_graph

    dig = load_digits()
    X, y = dig.data / 16, dig.target

    def laplacians(W):
        d = W.sum(axis=1)
        return np.eye(len(W)) - W / np.sqrt(d)[:, None] / np.sqrt(d)[None, :], d

    def shi_malik(W, k=10):
        L_sym, d = laplacians(W)
        ev, U = np.linalg.eigh(L_sym)
        V = U[:, :k] / np.sqrt(d)[:, None]
        return KMeans(k, n_init=10, random_state=SEED).fit_predict(V), ev, d

    D = pairwise_distances(X)
    delta = float(np.median(NearestNeighbors(n_neighbors=11).fit(X).kneighbors(X)[0][:, 10]))
    print(f"median distance to the 10th neighbor: {delta:.3f}; median distance between two examples: {np.median(D[np.triu_indices(len(X), 1)]):.3f}")
    rows, spectra = [], {}
    for c in (0.5, 1, 2, 4):
        sigma = c * delta
        W = np.exp(-D ** 2 / (2 * sigma ** 2))
        np.fill_diagonal(W, 0)
        lab, ev, d = shi_malik(W)
        spectra[c] = ev
        sizes = np.bincount(lab, minlength=10)
        rows.append({"c": c, "sigma": sigma, "ARI": adjusted_rand_score(y, lab), "smallest / largest cluster": f"{sizes.min()} / {sizes.max()}", "mean degree d": d.mean(), "min d": d.min(),
                     "lambda_2": ev[1], "lambda_10": ev[9], "lambda_11": ev[10], "gap l11 - l10": ev[10] - ev[9], "lambda_max": ev[-1]})
    A = kneighbors_graph(X, 10, mode="connectivity", include_self=False)
    Wk = ((A + A.T) > 0).astype(float).toarray()
    lab, ev, d = shi_malik(Wk)
    sizes = np.bincount(lab, minlength=10)
    spectra["10-NN"] = ev
    rows.append({"c": "10-NN", "sigma": np.nan, "ARI": adjusted_rand_score(y, lab), "smallest / largest cluster": f"{sizes.min()} / {sizes.max()}", "mean degree d": d.mean(), "min d": d.min(),
                 "lambda_2": ev[1], "lambda_10": ev[9], "lambda_11": ev[10], "gap l11 - l10": ev[10] - ev[9], "lambda_max": ev[-1]})
    print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    print("\nsmallest 12 eigenvalues of L_sym:")
    for c, e in spectra.items():
        print(f"  c = {c}:" if c != "10-NN" else "  10-NN: ", np.array2string(e[:12], precision=4, max_line_width=200))
    print("fraction of the weights larger than 0.01 (off-diagonal), by c:", {c: round(float((np.exp(-D ** 2 / (2 * (c * delta) ** 2))[np.triu_indices(len(X), 1)] > 0.01).mean()), 4) for c in (0.5, 1, 2, 4)})


solution_12_9()

# %% [markdown]
# The median distance of a digit to its tenth neighbor is $\bar\delta=1.431$, against a median distance between two digits of $3.068$. The results, with the $10$-nearest-neighbor graph of Section 12.8.4 in the last row:
#
# | graph | ARI | mean degree | smallest degree | $\lambda_2$ | $\lambda_{10}$ | $\lambda_{11}$ | gap $\lambda_{11}-\lambda_{10}$ | share of weights $>0.01$ |
# |---|---|---|---|---|---|---|---|---|
# | $c=0.5$ ($\sigma=0.715$) | $0.546$ | $8.2$ | $0.24$ | $0.053$ | $0.165$ | $0.238$ | $0.0723$ | $6.0\%$ |
# | $c=1$ ($\sigma=1.431$) | $0.639$ | $235$ | $83$ | $0.648$ | $0.891$ | $0.896$ | $0.0048$ | $99.9\%$ |
# | $c=2$ ($\sigma=2.861$) | $0.654$ | $1028$ | $791$ | $0.914$ | $0.980$ | $0.982$ | $0.0020$ | $100\%$ |
# | $c=4$ ($\sigma=5.723$) | $0.652$ | $1558$ | $1458$ | $0.979$ | $0.996$ | $0.996$ | $0.0004$ | $100\%$ |
# | $10$-NN | $0.757$ | $13.7$ | $10$ | $0.0028$ | $0.034$ | $0.037$ | $0.0035$ | — |
#
# The *largest gap* is that of the smallest bandwidth, $c=0.5$ ($0.072$, twenty times the gap of the nearest-neighbor graph), and it has the *worst* ARI ($0.546$, with clusters of $25$ and $544$ digits): the eigengap heuristic of Section 12.8.4, which looks for a large gap after the $k$-th eigenvalue, does not identify the best graph, because the gap is large here for a reason that has nothing to do with the digits (the eigenvalues $\lambda_2,\dots,\lambda_{10}$ are all between $0.05$ and $0.17$, and the next ones start at $0.24$). With this bandwidth the graph is the *almost disconnected* one: only $6\%$ of the pairs have a weight above $0.01$, the mean degree is $8.2$, and some digits are nearly isolated (the smallest degree is $0.24$, against $10$ for the nearest-neighbor graph, in which every vertex has at least ten edges of weight $1$). For $c=2$ and $c=4$ the graph is *almost complete*: all the weights are above $0.01$, the mean degree is $1028$ and $1558$ of a possible $1796$, and the spectrum of $\mathbf{L}_{\mathrm{sym}}$ is that of the complete graph, which has the eigenvalue $0$ once and $n/(n-1)=1.0006$ with multiplicity $n-1$: $\lambda_2$ is $0.914$ and $0.979$, $\lambda_{\max}$ is $1.001$, and the gap is $0.002$ and $0.0004$, so that the structure of the data hardly shows. The bandwidth $c=1$, the value suggested by the $10$-th neighbor distance, is already in the dense regime ($99.9\%$ of the weights above $0.01$, $\lambda_2=0.648$). The ARI is flat, between $0.64$ and $0.65$, for $c=1,2,4$, close to the $0.667$ of $k$-means on the pixels (Section 12.5); this is plausible, since for a very large $\sigma$ the Gaussian weight is $1-\lVert\mathbf{x}-\mathbf{x}'\rVert^2/2\sigma^2$ to first order, and the leading eigenvectors of the graph are those of the centered Gram matrix, the principal directions that Chapter 13 studies. None of the Gaussian graphs approaches the nearest-neighbor graph ($0.757$): a single bandwidth must serve regions of different density, while the neighbors of a digit are defined by rank and adapt to the local scale, which is the usual argument for preferring nearest-neighbor graphs (von Luxburg, 2007) and is consistent with this experiment.

# %%
def solution_12_10():
    from sklearn.datasets import load_digits
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import train_test_split

    dig = load_digits()
    X, y = dig.data / 16, dig.target
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=SEED, stratify=y)
    per, reps, rounds, K = 10, 20, 10, 10
    taus = (0.7, 0.9, 0.99)
    fit = lambda A, b: LogisticRegression(C=1, max_iter=2000).fit(A, b)

    def self_training(idx, tau):
        lab = np.zeros(len(Xtr), bool)
        lab[idx] = True
        yhat = ytr.copy()            # true labels on idx, pseudo-labels on the added examples; the other true labels are only used to measure
        log = []
        for _ in range(rounds):
            model = fit(Xtr[lab], yhat[lab])
            pool = np.where(~lab)[0]
            P = model.predict_proba(Xtr[pool])
            take = P.max(axis=1) >= tau
            new, pseudo, conf = pool[take], P[take].argmax(axis=1), P[take].max(axis=1)
            wrong = pseudo != ytr[new]
            log.append({"added": len(new), "wrong": int(wrong.sum()), "conf_wrong": conf[wrong]})
            yhat[new], lab[new] = pseudo, True
        final = fit(Xtr[lab], yhat[lab])
        added = np.setdiff1d(np.where(lab)[0], idx)
        return log, final.score(Xte, yte), final.predict(Xte), np.bincount(yhat[added], minlength=K)

    base, base_pred, runs = [], [], {tau: [] for tau in taus}
    calib = []                       # confidence and correctness of the first model on the unlabeled examples
    for r in range(reps):
        rng = np.random.default_rng([SEED, per, r])
        idx = np.concatenate([rng.choice(np.where(ytr == c)[0], per, replace=False) for c in range(K)])
        m0 = fit(Xtr[idx], ytr[idx])
        base.append(m0.score(Xte, yte))
        base_pred.append(m0.predict(Xte))
        pool = np.setdiff1d(np.arange(len(Xtr)), idx)
        P0 = m0.predict_proba(Xtr[pool])
        calib.append(pd.DataFrame({"conf": P0.max(axis=1), "ok": P0.argmax(axis=1) == ytr[pool]}))
        for tau in taus:
            runs[tau].append(self_training(idx, tau))
    base = np.array(base)
    se = lambda v: np.std(v, ddof=1) / np.sqrt(len(v))
    print(f"logistic regression on the {per * K} labeled examples alone: test accuracy {base.mean():.4f} (s.e. {se(base):.4f}) over {reps} labeled sets")

    for tau in taus:
        res = runs[tau]
        finals = np.array([f for _, f, _, _ in res])
        added = np.array([[l["added"] for l in log] for log, *_ in res])
        wrong = np.array([[l["wrong"] for l in log] for log, *_ in res])
        print(f"\ntau = {tau}: test accuracy after {rounds} rounds {finals.mean():.4f}; paired difference with the baseline {np.mean(finals - base):+.4f} (s.e. {se(finals - base):.4f});"
              f" pseudo-labels added over the rounds: {added.sum(axis=1).mean():.0f} of {len(Xtr) - per * K}, of which {wrong.sum(axis=1).mean():.1f} wrong")
        if added.sum() == 0:
            continue
        rows = []
        for t in range(rounds):
            cw = np.concatenate([log[t]["conf_wrong"] for log, *_ in res])
            rows.append({"round": t + 1, "added": added[:, t].mean(), "wrong": wrong[:, t].mean(),
                         "pseudo-label accuracy": 1 - wrong[:, t].sum() / added[:, t].sum() if added[:, t].sum() else np.nan,
                         "mean confidence of the wrong ones": cw.mean() if len(cw) else np.nan})
        print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    # the first round at tau = 0.7 and the calibration of the first model
    cw = np.concatenate([log[0]["conf_wrong"] for log, *_ in runs[0.7]])
    first_added = np.mean([log[0]["added"] for log, *_ in runs[0.7]])
    print(f"\nfirst round, tau = 0.7: {first_added:.1f} pseudo-labels added per labeled set, of which {len(cw) / reps:.2f} wrong; the wrong ones have confidence "
          f"{cw.mean():.3f} on average (largest {cw.max():.3f}, none above 0.9: {(cw >= 0.9).sum() == 0})")
    c = pd.concat(calib)
    c["bin"] = pd.cut(c["conf"], [0, 0.5, 0.7, 0.8, 0.9, 0.99, 1.0001], right=False)
    t = c.groupby("bin", observed=True).agg(examples=("ok", lambda v: len(v) / reps), accuracy=("ok", "mean"), mean_confidence=("conf", "mean"))
    print("\nthe first model on the unlabeled examples, by confidence (mean over the labeled sets):")
    print(t.to_string(float_format=lambda v: f"{v:.3f}"))
    print(f"overall: accuracy {c['ok'].mean():.3f}, mean confidence {c['conf'].mean():.3f}")

    # which classes are added at tau = 0.9, and what happens to the recall of each class
    pool_size = np.bincount(ytr, minlength=K) - per
    added_cls = np.mean([a for *_, a in runs[0.9]], axis=0)
    rec = lambda preds: np.mean([[np.mean(p[yte == k] == k) for k in range(K)] for p in preds], axis=0)
    tab = pd.DataFrame({"class": range(K), "unlabeled": pool_size, "added (tau = 0.9)": added_cls, "test recall, labeled only": rec(base_pred),
                        "test recall, after self-training": rec([p for _, _, p, _ in runs[0.9]])})
    print("\ntau = 0.9, mean over the labeled sets:")
    print(tab.to_string(index=False, float_format=lambda v: f"{v:.3f}"))


solution_12_10()

# %% [markdown]
# The logistic regression on the $100$ labeled examples alone has a test accuracy of $0.8924$ (standard error $0.0035$ over the $20$ labeled sets). With self-training the answers to the questions of the exercise are these.
#
# **The threshold decides everything, and not through the quality of the pseudo-labels.** For $\tau=0.99$ *no* example is ever added: the first model has no unlabeled example with a largest probability of $0.99$ or more, the labeled set does not change in ten rounds, and the result is that of the baseline. For $\tau=0.9$ the algorithm adds $588$ of the $1247$ unlabeled examples over the ten rounds, and only $2.1$ of those pseudo-labels are wrong ($99.6\%$ correct; $67$ are added in the first round, none of them wrong): the pseudo-labels are excellent, and yet the test accuracy *falls* to $0.8628$, a paired difference of $-0.0297$ (standard error $0.0033$). For $\tau=0.7$ the algorithm adds $1111$ examples, $46$ of them wrong ($95.9\%$ correct), and gains $+0.0116$ (standard error $0.0027$): small, although about four standard errors from zero. So the lack of improvement cannot be blamed on wrong pseudo-labels.
#
# **Which examples are added.** The last table shows the classes of the pseudo-labels at $\tau=0.9$: the model adds $112$ of the $123$ unlabeled zeros, $108$ of the $126$ sixes, $91$ of the $124$ sevens, but only $21.5$ of the $126$ ones, $27.6$ of the $127$ threes, $2.9$ of the $125$ nines and $0.85$ of the $121$ eights. These are the examples that the model already classifies correctly and confidently, and they come from the classes that it already separates well, so that the augmented training set is strongly unbalanced and says nothing new about the difficult classes. The test recall confirms it: it rises for the easy classes (from $0.974$ to $0.978$ for the zeros, by $0.011$ to $0.019$ for the classes $2$, $4$, $5$, $6$ and $7$) and falls for the difficult ones: from $0.730$ to $0.586$ for the eights, from $0.821$ to $0.682$ for the nines, from $0.767$ to $0.693$ for the ones, and from $0.939$ to $0.916$ for the threes. The drop of $0.03$ is the net of these changes.
#
# **Calibration (Section 11.10).** In the first round at $\tau=0.7$ the model adds $632.5$ pseudo-labels per labeled set, of which $2.85$ are wrong ($99.5\%$ correct); the wrong ones have a confidence of $0.754$ on average, the largest being $0.872$, so that none would have passed $\tau=0.9$: the mistakes are concentrated just above the threshold, and a higher threshold removes them, at the price of adding fewer and easier examples. The confidence of this model is informative as a ranking, but it is not a probability, and here the error is in the opposite direction from the ensembles of Section 11.10: a logistic regression with $C=1$ fitted on $100$ examples is **underconfident**. On the unlabeled examples its mean confidence is $0.664$ for an accuracy of $0.902$; the examples with a confidence between $0.5$ and $0.7$ ($334$ per labeled set) are classified correctly $93.4\%$ of the time (mean confidence $0.608$), those between $0.7$ and $0.8$ $99.1\%$ ($0.753$), those between $0.8$ and $0.9$ $99.8\%$ ($0.849$) and the $67$ above $0.9$ all of them. A threshold of $0.9$ is therefore not "accept $10\%$ of errors" but "accept the $5\%$ most extreme examples", and $\tau=0.7$ is not "$30\%$ of errors" but about $1\%$ at the first round. In later rounds the model, retrained on its own labels, is more sure of itself and the mistakes accumulate: at $\tau=0.7$ the pseudo-label accuracy is $0.938$ in the second round ($19.8$ wrong) and $0.881$ in the third ($11.1$ wrong), with a mean confidence of the wrong ones of $0.788$ and $0.759$. Two remedies address the two causes found here: a calibrated model (Platt scaling, Section 8.7.3), so that a threshold means what it says, and a selection that respects the classes, for instance the same number of most confident examples per class. Without them self-training adds to the labeled set only the examples that the classifier already handles, which is why it gains so little.

# %% [markdown]
# ## C.13 Chapter 13
#
# ### Manual exercises
#
# **Solution 13.1 — An SVD by hand.**
#
# (a) $\mathbf{A}^\top\mathbf{A}=\begin{pmatrix}5&3\\3&5\end{pmatrix}$ has trace $10$ and determinant $16$, so its eigenvalues are $8$ and $2$, with eigenvectors $\mathbf{v}_1=(1,1)/\sqrt2$ and $\mathbf{v}_2=(1,-1)/\sqrt2$. The singular values are $\sigma_1=2\sqrt2\approx2.828$ and $\sigma_2=\sqrt2\approx1.414$. Then $\mathbf{A}\mathbf{v}_1=(2\sqrt2,0)^\top$ gives $\mathbf{u}_1=(1,0)^\top$, and $\mathbf{A}\mathbf{v}_2=(0,-\sqrt2)^\top$ gives $\mathbf{u}_2=(0,-1)^\top$:
# $$\mathbf{A}=\underbrace{\begin{pmatrix}1&0\\0&-1\end{pmatrix}}_{\mathbf{U}}\underbrace{\begin{pmatrix}2\sqrt2&0\\0&\sqrt2\end{pmatrix}}_{\boldsymbol\Sigma}\underbrace{\frac1{\sqrt2}\begin{pmatrix}1&1\\1&-1\end{pmatrix}}_{\mathbf{V}^\top},$$
# and indeed $\sigma_1\mathbf{u}_1\mathbf{v}_1^\top=\begin{pmatrix}2&2\\0&0\end{pmatrix}$ and $\sigma_2\mathbf{u}_2\mathbf{v}_2^\top=\begin{pmatrix}0&0\\-1&1\end{pmatrix}$ add up to $\mathbf{A}$. The signs of each pair $(\mathbf{u}_j,\mathbf{v}_j)$ are a convention (NumPy returns $\mathbf{u}_1=(-1,0)^\top$ and $\mathbf{v}_1=-(1,1)^\top/\sqrt2$).
#
# (b) $\mathbf{A}_1=\sigma_1\mathbf{u}_1\mathbf{v}_1^\top=\begin{pmatrix}2&2\\0&0\end{pmatrix}$, and $\mathbf{A}-\mathbf{A}_1=\begin{pmatrix}0&0\\-1&1\end{pmatrix}$ has the single singular value $\sqrt2$. Hence $\lVert\mathbf{A}-\mathbf{A}_1\rVert_2=\lVert\mathbf{A}-\mathbf{A}_1\rVert_F=\sigma_2=\sqrt2$ (Theorem 13.3), and the relative squared Frobenius error is $\sigma_2^2/(\sigma_1^2+\sigma_2^2)=2/10=0.2$.
#
# (c) $\mathbf{A}^{+}=\mathbf{A}^{-1}=\mathbf{V}\boldsymbol\Sigma^{-1}\mathbf{U}^\top=\frac14\begin{pmatrix}1&-2\\1&2\end{pmatrix}$; as a check, $\det\mathbf{A}=4=\sigma_1\sigma_2$. The condition number is $\kappa_2(\mathbf{A})=\sigma_1/\sigma_2=2$.
#
# (d) The image of the unit circle is an ellipse with semi-axes $\sigma_1=2\sqrt2$ along $\mathbf{u}_1=(1,0)^\top$ (the horizontal direction, the image of $\mathbf{v}_1$) and $\sigma_2=\sqrt2$ along $\mathbf{u}_2$ (the vertical direction, the image of $\mathbf{v}_2$): the two directions $\mathbf{v}_1,\mathbf{v}_2$ of the circle that are mapped to the axes of the ellipse are the right singular vectors, as in Figure 13.1.
#
# **Solution 13.2 — PCA by hand, and the effect of scaling.**
#
# (a) With $\sum x^2=10$, $\sum y^2=2$ and $\sum xy=3$, $\mathbf{S}=\frac13\begin{pmatrix}10&3\\3&2\end{pmatrix}$. The matrix $\begin{pmatrix}10&3\\3&2\end{pmatrix}$ has trace $12$ and determinant $11$, so its eigenvalues are $11$ and $1$, and those of $\mathbf{S}$ are $\lambda_1=11/3\approx3.667$ and $\lambda_2=1/3\approx0.333$. The eigenvector for $11$ solves $-a+3b=0$: $\mathbf{v}_1=(3,1)/\sqrt{10}\approx(0.949,0.316)$, and $\mathbf{v}_2=(-1,3)/\sqrt{10}$.
#
# (b) The first scores are $z=(3x+y)/\sqrt{10}$: $\;7/\sqrt{10}=2.214$, $\;3/\sqrt{10}=0.949$, $\;-4/\sqrt{10}=-1.265$, $\;-6/\sqrt{10}=-1.897$. Their squares add up to $(49+9+16+36)/10=11$, so the variance is $11/3=\lambda_1$ and the share of variance explained is $\lambda_1/(\lambda_1+\lambda_2)=11/12=0.917$.
#
# (c) The reconstruction of $(2,1)$ is $z\,\mathbf{v}_1=\frac{7}{\sqrt{10}}\frac{(3,1)}{\sqrt{10}}=(2.1,\,0.7)$, with error $(-0.1,\,0.3)$ of squared norm $0.1$. The second scores are $(-x+3y)/\sqrt{10}=(1,-1,-2,2)/\sqrt{10}$, so the squared errors of the four points add up to $(1+1+4+4)/10=1=(n-1)\lambda_2$, and the *mean* squared reconstruction error is $1/4=0.25=\frac{n-1}{n}\lambda_2$: with the divisor $n$ in place of $n-1$ it is exactly the discarded eigenvalue.
#
# (d) The variances are $\mathrm{var}(x)=10/3$ and $\mathrm{var}(y)=2/3$, and the correlation is $r=3/\sqrt{20}=0.671$. The correlation matrix $\begin{pmatrix}1&r\\r&1\end{pmatrix}$ has the eigenvalues $1\pm r=1.671$ and $0.329$ and the principal axes $(1,1)/\sqrt2$ and $(1,-1)/\sqrt2$; the shares of variance are $0.835$ and $0.165$, against $0.917$ and $0.083$ before. The two analyses differ because PCA of $\mathbf{S}$ sees the scale of the coordinates: $x$ has five times the variance of $y$, which tilts the first axis towards $x$ (the direction $(3,1)$) and inflates the first share. After standardization both coordinates have the same variance, only the correlation is left, and the axes of a $2\times2$ correlation matrix are always the two diagonals.
#
# **Solution 13.3 — When is the best low-rank approximation unique?**
#
# (a) Let $\mathbf{X}=\mathbf{U}\boldsymbol\Sigma\mathbf{V}^\top$ with $\sigma_k>\sigma_{k+1}$, and let $\mathbf{B}$ be a matrix of rank at most $k$ with $\lVert\mathbf{X}-\mathbf{B}\rVert_F^2=\sum_{j>k}\sigma_j^2$, the minimum of Theorem 13.3. Let $\mathbf{Q}$ have $k$ orthonormal columns that span a space containing the column space of $\mathbf{B}$, so that $\mathbf{B}=\mathbf{Q}\mathbf{Q}^\top\mathbf{B}$. Since $\mathbf{X}-\mathbf{Q}\mathbf{Q}^\top\mathbf{X}$ is orthogonal to the columns of $\mathbf{Q}$ and $\mathbf{Q}\mathbf{Q}^\top\mathbf{X}-\mathbf{B}$ is in their span,
# $$\lVert\mathbf{X}-\mathbf{B}\rVert_F^2=\lVert\mathbf{X}-\mathbf{Q}\mathbf{Q}^\top\mathbf{X}\rVert_F^2+\lVert\mathbf{Q}\mathbf{Q}^\top\mathbf{X}-\mathbf{B}\rVert_F^2 .$$
# The first term is $\lVert\mathbf{X}\rVert_F^2-\mathrm{tr}(\mathbf{Q}^\top\mathbf{X}\mathbf{X}^\top\mathbf{Q})\ge\sum_{j>k}\sigma_j^2$ by Lemma 13.2, so the minimality of $\mathbf{B}$ forces two equalities. The second term is zero, that is $\mathbf{B}=\mathbf{Q}\mathbf{Q}^\top\mathbf{X}$. And $\mathrm{tr}(\mathbf{Q}^\top\mathbf{X}\mathbf{X}^\top\mathbf{Q})=\sum_j\sigma_j^2c_j$ with $c_j=\lVert\mathbf{Q}^\top\mathbf{u}_j\rVert^2\in[0,1]$ and $\sum_jc_j=k$ equals $\sigma_1^2+\dots+\sigma_k^2$ only if $c_j=1$ for $j\le k$: if some weight were placed on an index $j>k$, it would be taken from an index $i\le k$ with $\sigma_i^2\ge\sigma_k^2>\sigma_{k+1}^2\ge\sigma_j^2$, and the sum would be strictly smaller. Then $\mathbf{u}_1,\dots,\mathbf{u}_k$ lie in the span of $\mathbf{Q}$, which is therefore the span of $\mathbf{u}_1,\dots,\mathbf{u}_k$, and $\mathbf{B}=\mathbf{U}_k\mathbf{U}_k^\top\mathbf{X}=\mathbf{X}_k$.
#
# (b) For $\mathbf{X}=\mathbf{I}_2$ we have $\sigma_1=\sigma_2=1$, so the hypothesis fails. For a unit vector $\mathbf{q}$ the matrix $\mathbf{I}-\mathbf{q}\mathbf{q}^\top$ is the projector on the orthogonal line, with Frobenius norm $1=\sigma_2$, the minimum. Every $\mathbf{q}\mathbf{q}^\top$ is a minimizer: a whole circle of them.
#
# (c) For $\mathbf{X}=\mathrm{diag}(2,1)$ and $\mathbf{B}_t=\mathrm{diag}(t,0)$, $\mathbf{X}-\mathbf{B}_t=\mathrm{diag}(2-t,1)$ has spectral norm $\max(|2-t|,1)=1=\sigma_2$ for every $t\in[1,3]$. All these rank-one matrices are minimizers in the spectral norm, although $\sigma_1>\sigma_2$; only $t=2$ (the matrix $\mathbf{X}_1$) is a minimizer in the Frobenius norm, where the error $(2-t)^2+1$ is strictly convex in $t$. The Frobenius norm is strictly convex on the matrices and the spectral norm is not, which is where the uniqueness comes from.
#
# **Solution 13.4 — Why the eigenvalues of noise are spread.**
#
# (a) $\mathrm{tr}\,\mathbf{S}=\frac1n\sum_{i,a}X_{ia}^2$ has expectation $\frac1n\cdot np=p$.
#
# (b) $\mathrm{tr}(\mathbf{S}^2)=\sum_{a,b}S_{ab}^2=n^{-2}\sum_{a,b}\big(\sum_iX_{ia}X_{ib}\big)^2$. For $a\ne b$ the inner sum is a sum of $n$ independent products of mean $0$ and variance $1$, with second moment $n$. For $a=b$ it is a $\chi^2_n$ variable, with second moment $\mathbb{E}\chi_n^4=n^2+2n$. There are $p(p-1)$ pairs with $a\ne b$ and $p$ with $a=b$, so
# $$\mathbb{E}\,\mathrm{tr}(\mathbf{S}^2)=\frac{p(p-1)n+p(n^2+2n)}{n^2}=p+\frac{p(p+1)}{n}=\frac{p(n+p+1)}{n}.$$
#
# (c) The empirical variance of the $p$ eigenvalues about their mean is $\frac1p\mathrm{tr}(\mathbf{S}^2)-(\mathrm{tr}\,\mathbf{S}/p)^2$. Its expectation is $\frac{n+p+1}{n}-\mathbb{E}(\mathrm{tr}\,\mathbf{S}/p)^2=\frac{n+p+1}{n}-1-\frac{2}{np}=\frac{p+1}{n}-\frac2{np}\approx\frac{p+1}{n}$, because $\mathrm{tr}\,\mathbf{S}=\chi^2_{np}/n$ has variance $2p/n$. All the population eigenvalues are $1$, and still the sample eigenvalues are spread, with variance about $p/n$. This is the variance of the Marchenko–Pastur law with $\gamma=p/n$ (mean $1$ and variance $\gamma$), as it must be.
#
# (d) The sample eigenvalues have a standard deviation of about $\sqrt{\gamma}$ about $1$, and they fill the interval $[(1-\sqrt\gamma)^2,(1+\sqrt\gamma)^2]$ (Theorem 13.7). To lie in $[1-\delta,1+\delta]$ one needs $\sqrt\gamma\lesssim\delta$, that is $p/n\lesssim\delta^2$: with $p/n=0.1$ the eigenvalues range over $[0.47,1.73]$ although the truth is the identity, which is what the experiment of Section 13.4.2 shows ($n=1000$, $p=100$: $[0.492,1.711]$ observed). The estimate of the individual eigenvalues is useless unless $n\gg p$; this is why the *shape* of the spectrum, and not the size of each eigenvalue, is the evidence for the signal.
#
# **Solution 13.5 — Kernel PCA by hand.**
#
# (a) $k(x,x')=(1+xx')^2$ gives $k(-1,-1)=k(1,1)=4$, $k(-1,0)=k(0,1)=k(0,0)=1$ and $k(-1,1)=0$:
# $$\mathbf{K}=\begin{pmatrix}4&1&0\\1&1&1\\0&1&4\end{pmatrix},\quad\text{row means }\big(\tfrac53,1,\tfrac53\big),\quad\text{overall mean }\tfrac{13}9,\quad\tilde{\mathbf{K}}=\frac19\begin{pmatrix}19&-2&-17\\-2&4&-2\\-17&-2&19\end{pmatrix}$$
# by (13.11); for instance $\tilde K_{11}=4-\frac{10}3+\frac{13}9=\frac{19}9$. The rows of $\tilde{\mathbf{K}}$ add up to zero.
#
# (b) $\tilde{\mathbf{K}}(1,0,-1)^\top=\frac19(36,0,-36)^\top=4\,(1,0,-1)^\top$ and $\tilde{\mathbf{K}}(1,-2,1)^\top=\frac19(6,-12,6)^\top=\frac23(1,-2,1)^\top$. The nonzero eigenvalues are therefore $\mu_1=4$ and $\mu_2=\frac23$ (their sum is $\mathrm{tr}\,\tilde{\mathbf{K}}=\frac{42}9=\frac{14}3$), with the unit eigenvectors $\mathbf{a}_1=(1,0,-1)/\sqrt2$ and $\mathbf{a}_2=(1,-2,1)/\sqrt6$. The scores of the training points are $\sqrt{\mu_j}\,a_{ji}$: $\;(\sqrt2,\,0,\,-\sqrt2)$ for the first component and $\big(\frac13,-\frac23,\frac13\big)$ for the second.
#
# (c) The feature vectors are $(1,-\sqrt2,1)$, $(1,0,0)$, $(1,\sqrt2,1)$ with mean $(1,0,\frac23)$; the centered vectors are $(0,-\sqrt2,\frac13)$, $(0,0,-\frac23)$, $(0,\sqrt2,\frac13)$. The first coordinate is constant, the cross-product of the other two is $-\frac{\sqrt2}3+\frac{\sqrt2}3=0$, and the sums of squares are $4$ and $\frac19+\frac49+\frac19=\frac23$. So the principal axes are the second and the third coordinate axes, with the eigenvalues $4$ and $\frac23$ of $\tilde{\boldsymbol\Phi}^\top\tilde{\boldsymbol\Phi}$: the same as those of $\tilde{\mathbf{K}}$, as Theorem 13.10 says (the nonzero eigenvalues of $\tilde{\boldsymbol\Phi}\tilde{\boldsymbol\Phi}^\top$ and $\tilde{\boldsymbol\Phi}^\top\tilde{\boldsymbol\Phi}$ coincide). The scores are $(-\sqrt2,0,\sqrt2)$ and $(\frac13,-\frac23,\frac13)$: those of (b) up to the sign of the first component.
#
# (d) For $x^\ast=2$: $k(x_i,x^\ast)=(1+2x_i)^2=(1,1,9)$, with mean $\frac{11}3$. By (13.12), $\tilde k(x^\ast,x_i)=k_i-r_i-\frac{11}3+\frac{13}9$ with $r=(\frac53,1,\frac53)$: $\;\tilde{\mathbf{k}}=\frac19(-26,-20,46)$. Then
# $$z_1=\frac{\mathbf{a}_1^\top\tilde{\mathbf{k}}}{\sqrt{\mu_1}}=\frac{(-26-46)/(9\sqrt2)}{2}=-2\sqrt2,\qquad z_2=\frac{\mathbf{a}_2^\top\tilde{\mathbf{k}}}{\sqrt{\mu_2}}=\frac{(-26+40+46)/(9\sqrt6)}{\sqrt{2/3}}=\frac{10}3 .$$
# With the explicit features, $\varphi(2)=(1,2\sqrt2,4)$ minus the training mean $(1,0,\frac23)$ is $(0,2\sqrt2,\frac{10}3)$, with coordinates $2\sqrt2$ and $\frac{10}3$ on the two principal axes: the same scores, again with the sign of the first one reversed ($\mathbf{a}_1$ and the axis point in opposite directions).
#
# ### Python exercises

# %%
def solution_13_6():
    from sklearn.datasets import load_diabetes
    from sklearn.linear_model import LinearRegression, Ridge
    from sklearn.model_selection import GridSearchCV, KFold, cross_val_score, train_test_split
    from sklearn.decomposition import PCA
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import PolynomialFeatures, StandardScaler

    X, y = load_diabetes(return_X_y=True)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=SEED)             # the split of Chapter 6
    cv10 = KFold(10, shuffle=True, random_state=SEED)
    feats = lambda: [PolynomialFeatures(2, include_bias=False), StandardScaler()]
    rmse = lambda m: np.sqrt(np.mean((m.predict(Xte) - yte) ** 2))

    ols = make_pipeline(*feats(), LinearRegression())
    cv_ols = np.sqrt(-cross_val_score(ols, Xtr, ytr, cv=cv10, scoring="neg_mean_squared_error").mean())
    ols.fit(Xtr, ytr)
    ridge = GridSearchCV(make_pipeline(*feats(), Ridge()), {"ridge__alpha": np.logspace(-1, 4, 51)}, cv=cv10, scoring="neg_mean_squared_error").fit(Xtr, ytr)
    pcr = GridSearchCV(make_pipeline(*feats(), PCA(), LinearRegression()), {"pca__n_components": list(range(1, 66))}, cv=cv10, scoring="neg_mean_squared_error").fit(Xtr, ytr)
    lam, k = ridge.best_params_["ridge__alpha"], pcr.best_params_["pca__n_components"]
    p = ols[:-1].transform(Xtr).shape[1]
    print(f"{p} features after the degree-2 expansion, {len(Xtr)} training and {len(Xte)} test patients")
    print(pd.DataFrame({"model": ["least squares", f"ridge (lambda = {lam:.1f})", f"PCR (k = {k})"],
                        "CV RMSE": [cv_ols, np.sqrt(-ridge.best_score_), np.sqrt(-pcr.best_score_)],
                        "test RMSE": [rmse(ols), rmse(ridge), rmse(pcr)]}).to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    cvk = np.sqrt(-pcr.cv_results_["mean_test_score"])
    print("PCR cross-validated RMSE for k = 5, 10, 15, 20, 30, 40, 50, 65:", ", ".join(f"{cvk[j - 1]:.1f}" for j in [5, 10, 15, 20, 30, 40, 50, 65]))

    # (b), (c): the filter factors from the SVD of the standardized, centered training matrix
    Z = ols[:-1].transform(Xtr)
    U, s, Vt = np.linalg.svd(Z - Z.mean(axis=0), full_matrices=False)
    print(f"rank of the standardized expanded matrix: {np.linalg.matrix_rank(Z - Z.mean(axis=0))} of {p}  (the column 'sex^2' equals the column 'sex' once standardized: sex takes two values)")
    f_ridge = s ** 2 / (s ** 2 + lam)
    f_pcr = (np.arange(1, p + 1) <= k).astype(float)
    print(f"\neffective degrees of freedom: ridge {f_ridge.sum():.2f}, PCR {f_pcr.sum():.0f} (+1 for the intercept in both)")
    print(f"ridge filter factors: j = 1: {f_ridge[0]:.3f}, j = 10: {f_ridge[9]:.3f}, j = 20: {f_ridge[19]:.3f}, j = 30: {f_ridge[29]:.3f}, j = 40: {f_ridge[39]:.3f}, j = 65: {f_ridge[-1]:.5f}")
    print(f"singular values squared: sigma_1^2 = {s[0] ** 2:.1f}, sigma_{k}^2 = {s[k - 1] ** 2:.2f}, sigma_{k + 1}^2 = {s[k] ** 2:.2f}, sigma_65^2 = {s[-1] ** 2:.4f}; lambda = {lam:.1f}")
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ax.plot(np.arange(1, p + 1), f_ridge, color=BLUE, lw=2, label=f"ridge, $\\lambda$ = {lam:.1f}")
    ax.step(np.arange(1, p + 1), f_pcr, where="mid", color=ORANGE, lw=2, label=f"PCR, $k$ = {k}")
    ax.set_xlabel("index $j$ of the singular value"); ax.set_ylabel("filter factor $f_j$"); ax.legend(frameon=False)
    plt.tight_layout(); plt.show()

    # (d) the scores most related to the response
    T = (Z - Z.mean(axis=0)) @ Vt.T
    corr = np.array([np.corrcoef(T[:, j], ytr)[0, 1] for j in range(p)])
    top = np.argsort(-np.abs(corr))[:5]
    print("\nfive scores with the largest |corr(score, y)| on the training set:")
    for j in top:
        print(f"  score {j + 1:2d}: corr {corr[j]:+.3f}  (share of the variance {s[j] ** 2 / np.sum(s ** 2):.4f})")
    print(f"scores 1, 2, 3 against y: " + ", ".join(f"{corr[j]:+.3f}" for j in range(3)) + f"; the first {k} scores contain {int(np.sum(np.isin(top, np.arange(k))))} of these five; the largest |corr| among the scores j > {k}: {np.max(np.abs(corr[k:])):.3f} (score {k + 1 + int(np.argmax(np.abs(corr[k:])))})")


solution_13_6()

# %% [markdown]
# For (a), the degree-2 expansion has $65$ columns but rank $64$: `sex` takes two values, so its square is an affine function of itself and the standardized columns coincide. The printed table has the cross-validated and test RMSE of least squares ($60.98$, $56.42$), of ridge with $\lambda=100$ ($57.65$, $52.36$) and of PCR with $k=35$ ($58.76$, $51.55$): both regularized models beat least squares by a wide margin on both measures, and the two of them cannot be separated. Ridge is better by cross-validation and PCR by the test set, and a difference of $0.8$ RMSE units on $111$ test patients is well inside the noise of such a set. The cross-validated RMSE of PCR is $65.7$ at $k=5$, $60.9$ at $10$, $59.5$ at $30$ and back to $61.0$ at $k=65$ (least squares up to the redundant column): a flat valley between $k\approx20$ and $k\approx45$ rather than a sharp minimum, like the Digits curves of Section 13.6.3.
#
# For (b), Proposition 13.8 is visible in the figure: the ridge factors $\sigma_j^2/(\sigma_j^2+\lambda)$ decrease smoothly from $0.973$ at $j=1$ to $0.868$ at $j=10$, $0.610$ at $j=30$, $0.414$ at $j=40$ and $0$ at the end, while PCR keeps the first $35$ directions untouched and discards the others. The two cut the spectrum at the same place, since $\sigma_{35}^2=103.1$ is almost equal to $\lambda=100$, the point at which the ridge factor is $\frac12$ ($0.51$ at $j=35$); a coincidence of this data set, not a law. For (c), the effective degrees of freedom are $\sum_jf_j=31.66$ for ridge and $35$ for PCR (plus one for the intercept in both): about the same model size, but ridge spends it on a graded shrinkage.
#
# For (d), the order of the variance is not the order of the relevance. The five scores most correlated with the response are the third ($-0.351$), the fourth ($+0.339$), the tenth ($+0.239$), the second ($+0.232$) and the eighth ($-0.169$), whereas the first, which has the largest variance, has a correlation of only $+0.098$. All five happen to be among the $35$ retained scores, and no score beyond the $35$th has a correlation above $0.112$; but PCR with fewer components throws away the tenth and the eighth ($k=5$ gives a cross-validated RMSE of $65.7$ against $59.5$ at $k=30$), which is why the number of components has to be chosen by validation and cannot be read from a threshold on the variance.

# %%
def solution_13_7():
    from sklearn.datasets import load_digits
    from sklearn.decomposition import PCA
    from sklearn.model_selection import KFold

    dg = load_digits()
    Xall, yall = dg.data / 16, dg.target

    def parallel_analysis(X, n_perm=200, q=95, seed=SEED):
        rng = np.random.default_rng(seed)
        ev = np.linalg.eigvalsh(np.cov(X.T))[::-1]
        sims = np.empty((n_perm, X.shape[1]))
        for b in range(n_perm):
            Xp = np.column_stack([rng.permutation(X[:, j]) for j in range(X.shape[1])])
            sims[b] = np.linalg.eigvalsh(np.cov(Xp.T))[::-1]
        thr = np.percentile(sims, q, axis=0)
        return int(np.argmax(ev <= thr)) if np.any(ev <= thr) else X.shape[1]

    def gavish_donoho(X):
        n, p = X.shape
        s = np.linalg.svd(X - X.mean(axis=0), compute_uv=False)
        beta = min(n, p) / max(n, p)
        omega = 0.56 * beta ** 3 - 0.95 * beta ** 2 + 1.82 * beta + 1.43
        return int(np.sum(s > omega * np.median(s)))

    def press_curve(X, k_max, n_folds=10):
        n, p = X.shape
        err = np.zeros(k_max + 1)
        for tr, te in KFold(n_folds, shuffle=True, random_state=SEED).split(X):
            mu = X[tr].mean(axis=0)
            V = np.linalg.svd(X[tr] - mu, full_matrices=False)[2].T
            Xte = X[te] - mu
            for j in range(p):
                others = np.arange(p) != j
                for k in range(1, k_max + 1):
                    A = V[:, :k][others]
                    z = Xte[:, others] @ A @ np.linalg.pinv(A.T @ A)
                    err[k] += np.sum((Xte[:, j] - z @ V[j, :k]) ** 2)
                err[0] += np.sum(Xte[:, j] ** 2)
        return err / (n * p)

    rows = []
    for name, X in [("digit 3 only", Xall[yall == 3]), ("all digits", Xall)]:
        X = X[:, X.std(axis=0) > 0]                                        # constant pixels removed
        n, p = X.shape
        ev = np.linalg.eigvalsh(np.cov(X.T))[::-1]
        pr = press_curve(X, 25)
        rows.append({"data": name, "n": n, "p": p, "90%": int(np.searchsorted(np.cumsum(ev / ev.sum()), 0.90) + 1), "95%": int(np.searchsorted(np.cumsum(ev / ev.sum()), 0.95) + 1),
                     "Kaiser": int(np.sum(ev > ev.mean())), "parallel": parallel_analysis(X), "Gavish-Donoho": gavish_donoho(X), "entry-wise CV": int(np.argmin(pr))})
    print(pd.DataFrame(rows).to_string(index=False))

    # (c) denoising the images of the 3 with Gaussian noise of standard deviation 0.3 (constructed)
    X3 = Xall[yall == 3]
    sigma = 0.3
    rng = np.random.default_rng(SEED)
    X3n = X3 + sigma * rng.normal(size=X3.shape)
    ks = [1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 30, 40]
    err = np.zeros(len(ks))
    for tr, te in KFold(5, shuffle=True, random_state=SEED).split(X3):
        for i, k in enumerate(ks):
            pca = PCA(k).fit(X3n[tr])
            err[i] += np.sum((pca.inverse_transform(pca.transform(X3n[te])) - X3[te]) ** 2)
    err /= len(X3)
    k_best = ks[int(np.argmin(err))]
    ev_clean = np.linalg.eigvalsh(np.cov(X3.T))[::-1]
    print(f"\ndigit 3 with noise of standard deviation {sigma}: mean squared error against the clean images (noise energy {64 * sigma ** 2:.2f})")
    print("  k:    " + " ".join(f"{k:6d}" for k in ks))
    print("  error:" + " ".join(f"{e:6.3f}" for e in err))
    print(f"chosen k = {k_best}; clean eigenvalues larger than sigma^2 = {sigma ** 2:.2f}: {int(np.sum(ev_clean > sigma ** 2))}")
    formula = np.array([k * sigma ** 2 + ev_clean[k:].sum() for k in ks])
    print("  formula k sigma^2 + sum_{j>k} lambda_j (clean eigenvalues of the 183 images):" + " ".join(f"{e:6.3f}" for e in formula) + f"   minimum at k = {ks[int(np.argmin(formula))]}")
    print(f"n = {len(X3)}, p = {X3.shape[1]}: the noisy sample covariance is estimated from few images, p/n = {X3.shape[1] / len(X3):.2f}; training folds have {len(X3) - len(X3) // 5} images")


solution_13_7()

# %% [markdown]
# For (a) and (b), on the $183$ images of the digit $3$ ($54$ pixels are not constant) and on all the digits ($61$ pixels), the rules give
#
# | rule | digit 3 only | all digits |
# |---|---|---|
# | $90\%$ of the variance | $17$ | $21$ |
# | $95\%$ of the variance | $24$ | $29$ |
# | Kaiser | $12$ | $14$ |
# | parallel analysis | $6$ | $9$ |
# | Gavish–Donoho | $13$ | $21$ |
# | entry-wise cross-validation | $14$ | $18$ |
#
# Every rule gives a smaller $k$ for the subset, which is more homogeneous (the variance is spread over fewer directions), but the rules do not agree more on it: they range from $6$ to $24$ on the subset and from $9$ to $29$ on the full set, and the ordering is the same. The variance-based rules and Kaiser's count directions with a large variance, parallel analysis asks which directions stand out of the permutation noise, and the thresholds of Gavish–Donoho and cross-validation sit in between. With only $183$ images the estimate of the small eigenvalues is also noisier ($p/n=0.30$), so that the answer of every data-driven rule is less stable than on the whole set.
#
# For (c) the noise is constructed (Gaussian, standard deviation $0.3$, added to all $64$ pixels of the $183$ images, noise energy $64\cdot0.09=5.76$ per image), and the PCA is fitted on the noisy images of the training folds. The mean squared error against the clean validation images, in five folds, is $2.156$, $1.951$, $1.888$, $1.819$, $1.805$, $1.806$, $1.817$, $1.925$, $2.056$ for $k=1,2,3,4,5,6,8,10,12$, then $2.251$ ($15$), $2.569$ ($20$), $3.274$ ($30$) and $3.967$ ($40$). The minimum is at $k=5$ (with $k=6$ equal to within $0.001$), and the error, $1.81$, is $31\%$ of the noise energy. There are $8$ eigenvalues of the clean images above $\sigma^2=0.09$, and the formula (13.8) evaluated on them has its minimum at $k=8$ ($1.383$), but the validated optimum is smaller: the formula assumes that the true principal subspace is known, whereas here it is estimated from $147$ noisy images, and the directions $6$ to $8$, whose eigenvalues barely exceed the noise, cost as much in estimation error as they bring in signal. The curve is flat between $k=5$ and $k=8$ (the difference is $0.012$), so that every value in this range is as good as the others.

# %%
def solution_13_8():
    from scipy.linalg import subspace_angles

    def randomized_svd_hmt(A, k, over=10, n_iter=0, rng=None):
        rng = rng if rng is not None else np.random.default_rng(SEED)
        Y = A @ rng.normal(size=(A.shape[1], k + over))
        for _ in range(n_iter):
            Y = A @ np.linalg.qr(A.T @ np.linalg.qr(Y)[0])[0]
        Q = np.linalg.qr(Y)[0]
        Ub, sb, Vb = np.linalg.svd(Q.T @ A, full_matrices=False)
        return (Q @ Ub)[:, :k], sb[:k], Vb[:k]

    rng = np.random.default_rng(SEED)
    m, n, k = 2000, 500, 20
    U = np.linalg.qr(rng.normal(size=(m, n)))[0]
    V = np.linalg.qr(rng.normal(size=(n, n)))[0]
    j = np.arange(1, n + 1)
    overs, qs = [0, 5, 10, 20], [0, 1, 2, 4]
    for alpha in [0.5, 1, 2]:
        sv = j ** (-float(alpha))
        A = (U * sv) @ V.T
        opt = np.sqrt(np.sum(sv[k:] ** 2))                                  # Eckart-Young: the optimal error is known exactly
        rows = []
        for over in overs:
            row = {"oversampling": over}
            for q in qs:
                row[f"q = {q}"] = np.mean([np.linalg.norm(A - (lambda a, b, c: (a * b) @ c)(*randomized_svd_hmt(A, k, over, q, np.random.default_rng(rep)))) / opt for rep in range(10)])
            row["bound (13.10)"] = np.sqrt(1 + k / (over - 1)) if over >= 2 else np.nan
            rows.append(row)
        print(f"alpha = {alpha}: sigma_j = j^(-alpha), gap sigma_20/sigma_21 = {sv[k - 1] / sv[k]:.3f}; error / optimal error (mean of 10 runs)")
        print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:.4f}") + "\n")

    print("spectral-norm error of the sketch, ||A - Q Q^T A||_2 / sigma_{k+rho+1} = sigma_31, the best possible for 30 columns (rho = 10, mean of 5 runs)")
    for alpha in [0.5, 1, 2]:
        sv = j ** (-float(alpha))
        A = (U * sv) @ V.T
        vals = []
        for q in qs:
            r = []
            for rep in range(5):
                Y = A @ np.random.default_rng(rep).normal(size=(n, k + 10))
                for _ in range(q):
                    Y = A @ np.linalg.qr(A.T @ np.linalg.qr(Y)[0])[0]
                Q = np.linalg.qr(Y)[0]
                r.append(np.linalg.norm(A - Q @ (Q.T @ A), 2) / sv[k + 10])
            vals.append(np.mean(r))
        print(f"  alpha = {alpha}: " + ", ".join(f"q = {q}: {v:.3f}" for q, v in zip(qs, vals)))
    print()
    sv = j ** (-1.0)
    A = (U * sv) @ V.T
    print(f"alpha = 1: largest principal angle (degrees) between the exact and the randomized {k}-dimensional right subspaces, rho = 10, mean of 10 runs")
    for q in qs:
        ang = [np.degrees(subspace_angles(V[:, :k], randomized_svd_hmt(A, k, 10, q, np.random.default_rng(rep))[2].T).max()) for rep in range(10)]
        print(f"  q = {q}: {np.mean(ang):6.2f}")
    print(f"gap sigma_20/sigma_21 = {sv[k - 1] / sv[k]:.3f}; relative gap after q power iterations (2q+1 powers): " + ", ".join(f"q = {q}: {(sv[k - 1] / sv[k + 10]) ** (2 * q + 1):.3f}" for q in qs))


solution_13_8()

# %% [markdown]
# For (a) the optimal error is known exactly, $(\sum_{j>20}j^{-2\alpha})^{1/2}$, and the ratios in the tables are those of the randomized SVD to it. At $\rho=10$ the ratio is $1.167$, $1.341$, $1.370$ for $\alpha=0.5,1,2$ with $q=0$; it falls to $1.0135$, $1.0089$, $1.0017$ with $q=1$, to $1.0027$, $1.0009$, $1.0000$ with $q=2$ and to $1.0003$ or less with $q=4$. The bound (13.10), $1.795$ at $\rho=10$ and $2.449$ at $\rho=5$, holds in all cases (the largest ratio observed with $\rho\ge5$ and $q=0$ is $1.62$) and is rather pessimistic; for $\rho=0$ the bound does not exist, and the ratio is $1.21$, $1.56$, $2.17$.
#
# For (b), the experiment does not show the textbook pattern "slow decay needs power iterations, fast decay is fine with oversampling", and it is better to say so. In the Frobenius norm one power iteration brings the ratio within $1.09$ of the optimum for every $\alpha$ and every $\rho$ (within $1.02$ if $\rho\ge5$), whereas oversampling alone leaves the ratio at $1.13$ to $1.22$ even with $\rho=20$ and $q=0$; the error is largest for the *fastest* decay at small $\rho$, because there the optimal error is tiny and the sketch, which has to resolve the gap between $\sigma_{20}$ and $\sigma_{21}$, misses it. The spectral norm tells the same story and makes the need of the power iterations clear in all three cases: relative to the best possible error for $30$ columns, $\sigma_{31}$, the sketch has a ratio of $2.43$, $2.84$, $3.33$ at $q=0$, $1.26$, $1.26$, $1.23$ at $q=1$, $1.14$, $1.12$, $1.11$ at $q=2$ and $1.06$, $1.06$, $1.05$ at $q=4$. The reason is that all three spectra are power laws whose consecutive singular values near $j=20$ are close to each other ($\sigma_{20}/\sigma_{21}=1.025$, $1.050$, $1.103$): a fast decay in the sense of a geometric one, like that of the $4000\times1500$ matrix of Section 13.8, is the case in which oversampling is enough.
#
# For (c) with $\alpha=1$ and $\rho=10$, the largest principal angle between the exact and the randomized $20$-dimensional right subspaces is $66.1^\circ$ for $q=0$, $22.6^\circ$ for $q=1$, $8.2^\circ$ for $q=2$ and $1.1^\circ$ for $q=4$. With the gap $\sigma_{20}/\sigma_{21}=1.05$ the subspace is not identified by the plain sketch: it is as if the matrix had a gap $1.05^{2q+1}$, that is $1.05$, $1.16$, $1.28$, $1.55$, and the angle decreases by a factor of about $2.7$ with each additional iteration. The error in the *approximation* ($1.0000$ for $q=4$ in (a)) is much smaller than the error in the *subspace* because the singular vectors of nearby singular values can be exchanged at almost no cost in the approximation (Theorem 13.9).

# %%
def solution_13_9():
    from sklearn.base import BaseEstimator, TransformerMixin
    from sklearn.datasets import load_breast_cancer
    from sklearn.decomposition import PCA, KernelPCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import KFold, cross_val_score, train_test_split
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    class GlobalScale(BaseEstimator, TransformerMixin):
        def fit(self, X, y=None):
            self.scale_ = X.std()
            return self
        def transform(self, X):
            return X / self.scale_

    bc = load_breast_cancer()
    Xtr, Xte, ytr, yte = train_test_split(bc.data, 1 - bc.target, test_size=0.25, random_state=SEED, stratify=bc.target)
    cv10 = KFold(10, shuffle=True, random_state=SEED)
    ks = [2, 5, 10, 20]
    clf = lambda: LogisticRegression(C=1, max_iter=5000)
    rows = []
    for g in [1e-4, 1e-3, 1e-2, 1e-1]:
        for k in ks:
            pipe = make_pipeline(StandardScaler(), KernelPCA(k, kernel="rbf", gamma=g), GlobalScale(), clf())
            rows.append({"features": f"kernel PCA, gamma = {g:g}", "k": k, "CV accuracy": cross_val_score(pipe, Xtr, ytr, cv=cv10).mean(), "test accuracy": pipe.fit(Xtr, ytr).score(Xte, yte)})
    for k in ks:
        pipe = make_pipeline(StandardScaler(), PCA(k), clf())
        rows.append({"features": "linear PCA", "k": k, "CV accuracy": cross_val_score(pipe, Xtr, ytr, cv=cv10).mean(), "test accuracy": pipe.fit(Xtr, ytr).score(Xte, yte)})
    pipe = make_pipeline(StandardScaler(), clf())
    rows.append({"features": "all 30 features", "k": 30, "CV accuracy": cross_val_score(pipe, Xtr, ytr, cv=cv10).mean(), "test accuracy": pipe.fit(Xtr, ytr).score(Xte, yte)})
    print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    # (c) the limit gamma -> 0
    Z = StandardScaler().fit_transform(Xtr)
    sv2 = np.linalg.svd(Z - Z.mean(axis=0), compute_uv=False) ** 2
    lin = PCA(3).fit_transform(Z)
    med = np.median(np.sqrt(((Z[:, None, :] - Z[None, :, :]) ** 2).sum(-1))[np.triu_indices(len(Z), 1)])
    print(f"\nmedian pairwise distance of the standardized training data {med:.2f} (median-heuristic gamma = {1 / (2 * med ** 2):.4f})")
    rows = []
    for g in [1e-1, 1e-2, 1e-3, 1e-4]:
        kp = KernelPCA(3, kernel="rbf", gamma=g).fit(Z)
        S = kp.transform(Z)
        rows.append({"gamma": g, **{f"mu_{j + 1}/(2 gamma sigma_{j + 1}^2)": kp.eigenvalues_[j] / (2 * g * sv2[j]) for j in range(3)},
                     "min |corr| with the PC scores": min(abs(np.corrcoef(S[:, j], lin[:, j])[0, 1]) for j in range(3))})
    print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:.6g}"))


solution_13_9()

# %% [markdown]
# For (a) and (b) the pipeline is scaler $\to$ kernel PCA $\to$ one global scale $\to$ logistic regression, with the first two steps fitted inside every fold. Cross-validated and test accuracy:
#
# | features | $k=2$ | $k=5$ | $k=10$ | $k=20$ |
# |---|---|---|---|---|
# | kernel PCA, $\gamma=10^{-4}$ | $0.9366$ / $0.9510$ | $0.9718$ / $0.9580$ | $0.9741$ / $0.9860$ | $0.9741$ / $0.9860$ |
# | kernel PCA, $\gamma=10^{-3}$ | $0.9389$ / $0.9510$ | $0.9741$ / $0.9650$ | $0.9764$ / $0.9860$ | $0.9765$ / $0.9790$ |
# | kernel PCA, $\gamma=10^{-2}$ | $0.9413$ / $0.9510$ | $0.9460$ / $0.9580$ | $0.9718$ / $0.9720$ | $0.9695$ / $0.9650$ |
# | kernel PCA, $\gamma=10^{-1}$ | $0.8683$ / $0.8951$ | $0.9367$ / $0.9301$ | $0.9436$ / $0.9161$ | $0.9436$ / $0.9371$ |
# | linear PCA | $0.9554$ / $0.9441$ | $0.9765$ / $0.9650$ | $0.9788$ / $0.9790$ | $0.9743$ / $0.9860$ |
#
# and all thirty features give $0.9743$ / $0.9860$. For (d): there is no gain. The best cross-validated accuracy of kernel PCA is $0.9765$ and that of linear PCA is $0.9788$, the one of the logistic regression on all the features $0.9743$: the differences are of the order of one image out of $426$, well inside the fold-to-fold variation. The Gaussian kernel with $\gamma\le10^{-3}$ is practically linear on these data (see (c)) and reproduces PCA; with $\gamma=10^{-1}$ the kernel is too local (the median squared distance of the standardized data is $6.42^2=41$, so a typical pair has $\gamma d^2\approx4$) and the accuracy drops to $0.94$; the median-heuristic value is $\gamma=0.0121$. On a data set that a linear model already separates ($0.974$), a nonlinear feature map has nothing to add, as in the Diabetes experiment of Section 13.9.5.
#
# For (c), the ratio $\mu_j/(2\gamma\sigma_j^2)$ for $j=1,2,3$ is $0.989$, $0.985$, $0.989$ for $\gamma=10^{-4}$, $0.897$, $0.873$, $0.905$ for $10^{-3}$, $0.445$, $0.410$, $0.594$ for $10^{-2}$ and $0.030$, $0.035$, $0.065$ for $10^{-1}$, and the smallest absolute correlation of the three kernel scores with the principal scores is $0.99993$, $0.9935$, $0.772$ and $0.401$. The limit of Section 13.9.3 is reached when $\gamma\,\lVert\mathbf{x}-\mathbf{x}'\rVert^2\ll1$ for *all* pairs, and with thirty standardized features, with outliers at much more than the median distance, this requires $\gamma\lesssim10^{-3}$: a much smaller value than on the Digits of the chapter, where the distances are shorter.

# %%
def solution_13_10():
    from sklearn.base import BaseEstimator, TransformerMixin
    from sklearn.cluster import KMeans
    from sklearn.datasets import load_breast_cancer, load_wine
    from sklearn.metrics import adjusted_rand_score
    from sklearn.model_selection import RepeatedStratifiedKFold
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    class ZCA(BaseEstimator, TransformerMixin):
        """Regularized ZCA whitening: V (Lambda + eps I)^(-1/2) V^T (x - mean)."""
        def __init__(self, eps=0.0):
            self.eps = eps
        def fit(self, X, y=None):
            self.mean_ = X.mean(axis=0)
            _, s, Vt = np.linalg.svd(X - self.mean_, full_matrices=False)
            lam = s ** 2 / (len(X) - 1)
            self.W_ = Vt.T @ np.diag((lam + self.eps) ** -0.5) @ Vt
            return self
        def transform(self, X):
            return (X - self.mean_) @ self.W_

    wine, bc = load_wine(), load_breast_cancer()
    Xw = StandardScaler().fit_transform(wine.data)
    Zw = ZCA(0.0).fit_transform(Xw)
    print(f"(a) Wine, eps = 0: max |cov(transformed) - I| = {np.max(np.abs(np.cov(Zw.T) - np.eye(13))):.1e}")

    eps_list = [0, 1e-3, 1e-2, 1e-1, 1, 10]
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=SEED)
    sigma = 0.3
    rows = []
    for eps in eps_list:
        row = {"eps": eps}
        for name, (X, y) in {"Wine": (wine.data, wine.target), "Breast Cancer": (bc.data, bc.target)}.items():
            acc, acc_noisy = [], []
            rng = np.random.default_rng(SEED)
            for tr, te in cv.split(X, y):
                pipe = make_pipeline(StandardScaler(), ZCA(eps), KNeighborsClassifier(5)).fit(X[tr], y[tr])
                acc.append(pipe.score(X[te], y[te]))
                # constructed noise, in standardized units, added to the validation images only
                sc = pipe[0]
                Xn = sc.inverse_transform(sc.transform(X[te]) + sigma * rng.normal(size=X[te].shape))
                acc_noisy.append(pipe.score(Xn, y[te]))
            row[f"{name} 5-NN"], row[f"{name} 5-NN, noisy"] = np.mean(acc), np.mean(acc_noisy)
        row["Wine k-means ARI"] = adjusted_rand_score(wine.target, KMeans(3, n_init=10, random_state=SEED).fit_predict(ZCA(eps).fit_transform(Xw)))
        rows.append(row)
    df = pd.DataFrame(rows)
    print(df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print("\nloss caused by the noise (clean minus noisy 5-NN accuracy):")
    for name in ["Wine", "Breast Cancer"]:
        print(f"  {name:14s}" + ", ".join(f"eps = {e:g}: {a - b:.3f}" for e, a, b in zip(df['eps'], df[f'{name} 5-NN'], df[f'{name} 5-NN, noisy'])))
    ev = np.linalg.eigvalsh(np.cov(Xw.T))[::-1]
    print(f"\nWine, eigenvalues of the correlation matrix: largest {ev[0]:.2f}, smallest {ev[-1]:.3f}; Breast Cancer smallest: {np.linalg.eigvalsh(np.cov(StandardScaler().fit_transform(bc.data).T))[0]:.5f}")


solution_13_10()

# %% [markdown]
# For (a), after the regularized ZCA transform with $\varepsilon=0$ the covariance of the standardized Wine data is the identity to $2\times10^{-15}$. For (b), the accuracy of $5$-NN (five folds, three repetitions) and the adjusted Rand index of $k$-means on Wine are
#
# | $\varepsilon$ | Wine 5-NN | Breast Cancer 5-NN | Wine $k$-means ARI |
# |---|---|---|---|
# | $0$ | $0.9306$ | $0.8149$ | $0.811$ |
# | $10^{-3}$ | $0.9306$ | $0.8266$ | $0.811$ |
# | $10^{-2}$ | $0.9307$ | $0.8477$ | $0.811$ |
# | $10^{-1}$ | $0.9344$ | $0.8969$ | $0.871$ |
# | $1$ | $0.9512$ | $0.9344$ | $0.899$ |
# | $10$ | $0.9605$ | $0.9602$ | $0.898$ |
#
# The values for $\varepsilon=0$ are those of Section 13.6.6. For large $\varepsilon$ the transform tends to $\varepsilon^{-1/2}\mathbf{I}$ on the centered data, so that the data are the standardized ones up to a scale: $5$-NN reaches $0.9660$ and $0.9666$ and $k$-means $0.897$, the values for the standardized features of the chapter. The accuracy increases with $\varepsilon$ on the whole grid, and the best value is the limit: no amount of whitening beats plain standardization for distance-based methods on these data, and regularizing the whitening only removes part of the damage that it does.
#
# For (c), with constructed Gaussian noise of standard deviation $0.3$ (variance $0.09$ in every standardized direction) added to the validation images only, the loss of $5$-NN accuracy is $0.037$, $0.037$, $0.038$, $0.009$, $0.004$, $0.006$ on Wine and $0.365$, $0.192$, $0.021$, $0.005$, $-0.001$, $0.006$ on Breast Cancer for $\varepsilon=0,10^{-3},10^{-2},10^{-1},1,10$. In direction $j$ the whitened signal has variance $\lambda_j/(\lambda_j+\varepsilon)$ and the whitened noise $0.09/(\lambda_j+\varepsilon)$, so the ratio of noise to signal is $0.09/\lambda_j$ *whatever* $\varepsilon$: what $\varepsilon$ changes is the weight $1/(\lambda_j+\varepsilon)$ that the direction receives in the squared distance. The directions with $\lambda_j\ll0.09$ are mostly noise, and with $\varepsilon=0$ they receive the largest weights of all. The smallest eigenvalue of Breast Cancer is $0.00013$, three orders of magnitude below the noise variance: its direction is multiplied by $1/\sqrt{\lambda_j}\approx88$, so that the noise of standard deviation $0.3$ becomes a perturbation of about $26$ in that coordinate while the other whitened coordinates have unit variance, and the classifier is lost ($0.815\to0.449$ with noise). The loss disappears once $\varepsilon$ is of the order of the noise variance, which caps all the weights at $1/\varepsilon$ ($\varepsilon=0.1$: $0.005$). The smallest eigenvalue of Wine is $0.104$, just above the noise variance, and whitening hurts less there ($0.037$), with the same cure at $\varepsilon=0.1$. The rule of thumb is that the regularization should be at least as large as the variance of the noise in the weak directions.

# %% [markdown]
# ## C.14 Chapter 14 — Neural Network Fundamentals
#
# ### Manual exercises
#
# **Solution 14.1 — Derivatives of the activations.**
#
# (a) With $\sigma(z)=1/(1+e^{-z})$, $\sigma'(z)=e^{-z}/(1+e^{-z})^2=\sigma(z)\,(1-\sigma(z))$. Next, $\tanh z=\dfrac{1-e^{-2z}}{1+e^{-2z}}=\dfrac{2}{1+e^{-2z}}-1=2\sigma(2z)-1$. Differentiating, $\tanh'z=4\sigma'(2z)=4\sigma(2z)(1-\sigma(2z))$, and since $\sigma(2z)=(1+\tanh z)/2$ this is $(1+\tanh z)(1-\tanh z)=1-\tanh^2z$.
#
# (b) $\sigma(1-\sigma)$ is largest when $\sigma=\tfrac12$, that is at $z=0$, where it equals $\tfrac14$; $1-\tanh^2z$ is largest at $z=0$, where it equals $1$.
#
# (c) The chain rule gives $\dfrac{\partial a_{10}}{\partial a_0}=\prod_{l=1}^{10}w\,\sigma'(z_l)$, whose absolute value is at most $(|w|/4)^{10}$; for $w=1$ this is $4^{-10}=9.5\times10^{-7}$. The bound does not shrink only if $|w|\ge4$, and then the pre-activations $wa_{l-1}$ are large unless $a_{l-1}$ is near $0$, so that the units saturate and the factors $\sigma'(z_l)$ are far below $\tfrac14$: the weights cannot compensate in general. This is the vanishing gradient that Chapter 15 studies.
#
# (d) The derivative of the ReLU is $1$ on the active side, so there is no systematic factor $\tfrac14$: the product is a product of the weights of the active units, which is stable when they have norm about $1$ and explodes or vanishes geometrically otherwise. What can go wrong is the other value of the derivative: a unit with $z<0$ has derivative $0$ and cuts the signal completely, and a unit that is negative for every example is dead (Worked example 14.1).
#
# **Solution 14.2 — The perceptron by hand.**
#
# (a) The augmented points are $\mathbf{x}_1=(1,0,1)$, $\mathbf{x}_2=(0,1,1)$, $\mathbf{x}_3=(-1,-1,1)$ with $y=(+1,+1,-1)$. From $\mathbf{w}=\mathbf{0}$: the first point has $y\,\mathbf{w}^\top\mathbf{x}=0\le0$, a mistake, and $\mathbf{w}=(1,0,1)$. The second has $\mathbf{w}^\top\mathbf{x}_2=1>0$: correct. The third has $\mathbf{w}^\top\mathbf{x}_3=-1+0+1=0$, so $y\,\mathbf{w}^\top\mathbf{x}_3=0$, a mistake, and $\mathbf{w}=(1,0,1)-(-1,-1,1)=(2,1,0)$. In the second pass $\mathbf{w}^\top\mathbf{x}_1=2$, $\mathbf{w}^\top\mathbf{x}_2=1$ and $y\,\mathbf{w}^\top\mathbf{x}_3=3$ are all positive: the algorithm stops after $2$ mistakes, with $\mathbf{w}=(2,1,0)$, the line $2x_1+x_2=0$ through the origin.
#
# (b) For $\mathbf{w}^\ast=(1,1,0)/\sqrt2$ the values $y_i\mathbf{w}^{\ast\top}\mathbf{x}_i$ are $1/\sqrt2$, $1/\sqrt2$ and $2/\sqrt2$, so $\gamma=1/\sqrt2=0.707$. The largest norm is that of $\mathbf{x}_3$, $R=\sqrt3$, and $(R/\gamma)^2=3/\tfrac12=6$. The algorithm made $2\le6$ mistakes: the bound holds with a good margin of safety, as it does on Iris.
#
# (c) If the points are multiplied by $10$ and then the $1$ is appended, the vectors are $(10,0,1)$, $(0,10,1)$, $(-10,-10,1)$. The first point is a mistake and $\mathbf{w}=(10,0,1)$; then $\mathbf{w}^\top\mathbf{x}_2=1>0$ and $y\,\mathbf{w}^\top\mathbf{x}_3=99>0$, and nothing else is wrong: $1$ mistake. The margin is $10/\sqrt2=7.07$, $R=\sqrt{201}=14.18$ and the bound is $4.02$: it changed, because the bias coordinate was not scaled. If the whole augmented vector is multiplied by $10$, then $R$ and $\gamma$ are both multiplied by $10$, the bound is $6$ again and the run is the same as in (a) ($2$ mistakes, $\mathbf{w}=(20,10,0)$): the bound $(R/\gamma)^2$ is invariant to the scale of the data as a whole, and depends only on its shape.
#
# **Solution 14.3 — Building networks by hand.**
#
# (a) $|x|=\max(0,x)+\max(0,-x)$: two hidden units with input weights $(1,-1)$, zero biases and output weights $(1,1)$.
#
# (b) With $\mathbf{x}=(x_1,x_2)$, $\max(x_1,x_2)=x_2+\max(0,x_1-x_2)$ and $x_2=\max(0,x_2)-\max(0,-x_2)$, so $\max(x_1,x_2)=\max(0,x_1-x_2)+\max(0,x_2)-\max(0,-x_2)$: three hidden units with input weights $(1,-1)$, $(0,1)$, $(0,-1)$, zero biases and output weights $(1,1,-1)$. For $\mathbf{x}=(2,3)$ it gives $0+3-0=3$ and for $(5,-2)$ it gives $7+0-2=5$.
#
# (c) By (14.5), $784\cdot256+256=200\,960$, $256\cdot128+128=32\,896$ and $128\cdot10+10=1\,290$, in all $235\,146$ parameters, against $784\cdot10+10=7\,850$ for the softmax regression: about $30$ times as many.
#
# **Solution 14.4 — The ReLU interpolation of $x^2$.**
#
# (a) The values at the knots $0,\tfrac14,\tfrac12,\tfrac34,1$ are $0,\tfrac1{16},\tfrac14,\tfrac9{16},1$, so the slopes of the chords are $s_k=4\,(f(x_{k+1})-f(x_k))=\tfrac14,\tfrac34,\tfrac54,\tfrac74$, and the output weights $c_0=s_0=\tfrac14$, $c_k=s_k-s_{k-1}=\tfrac12$ for $k=1,2,3$:
# $$f_4(x)=\tfrac14\max(0,x)+\tfrac12\max(0,x-\tfrac14)+\tfrac12\max(0,x-\tfrac12)+\tfrac12\max(0,x-\tfrac34).$$
#
# (b) $c_k=s_k-s_{k-1}=n\big[(f(x_{k+1})-f(x_k))-(f(x_k)-f(x_{k-1}))\big]=n\,(f(x_{k+1})-2f(x_k)+f(x_{k-1}))$, the second difference. For $f=x^2$ the second difference is $2h^2=2/n^2$, so $c_k=2/n=\tfrac12$. Inside the cell $[x_k,x_{k+1}]$ the chord of $x^2$ lies above the parabola by exactly $(x-x_k)(x_{k+1}-x)$, which is largest at the midpoint, where it is $h^2/4=\tfrac1{64}=0.015625$ (for instance $f_4(\tfrac18)=\tfrac14\cdot\tfrac18=\tfrac1{32}$ against $f(\tfrac18)=\tfrac1{64}$). The bound of Theorem 14.3 is $\lVert f''\rVert_\infty/(8n^2)=2/128=\tfrac1{64}$: it is attained, so it cannot be improved for this function.
#
# (c) The error is $1/(4n^2)\le10^{-4}$ when $n^2\ge2500$, that is for $n\ge50$ hidden units.
#
# **Solution 14.5 — The softmax cross-entropy by hand.**
#
# (a) $\sum_je^{z_j}=e^2+1+e^{-1}=7.3891+1+0.3679=8.7570$, so $\mathbf{p}=(0.8438,\,0.1142,\,0.0420)$. The loss is $-\ln p_3=\ln8.7570+1=2.1698+1=3.1698$, and the gradient is $\mathbf{p}-\mathbf{e}_3=(0.8438,\,0.1142,\,-0.9580)$.
#
# (b) Adding $c$ to all the logits multiplies every exponential by $e^{c}$, which cancels in the ratios $p_k$, so $\mathbf{p}$ and the gradient are unchanged; the loss $\ln\sum_je^{z_j+c}-(z_3+c)=c+\ln\sum_je^{z_j}-z_3-c$ is unchanged too. (This is why subtracting the largest logit is harmless, and why the Hessian has a zero eigenvalue along $\mathbf{1}$.)
#
# (c) The trace of $\mathrm{diag}(\mathbf{p})-\mathbf{p}\mathbf{p}^\top$ is $\sum_ip_i(1-p_i)=1-\sum_ip_i^2=1-0.7268=0.2732$, and the sum of the principal $2\times2$ minors is $3p_1p_2p_3=3\cdot0.8438\cdot0.1142\cdot0.0420=0.01214$. With the eigenvalue $0$ the other two satisfy $\lambda^2-0.2732\lambda+0.01214=0$, that is $\lambda=\big(0.2732\pm\sqrt{0.02608}\big)/2=0.2173$ and $0.0559$ (the same as a numerical eigenvalue computation). The Hessian is positive semidefinite, and its curvature is small when one class has almost all of the probability.

# %% [markdown]
# ### Python exercises
#
# The five solutions share the setup cell below (the Digits split of Chapter 14 and the imports) and the helper functions of Section 14.7.4, repeated so that this appendix runs on its own. Every network is trained with Adam at $10^{-3}$ on mini-batches of $32$ for $100$ epochs, and the epoch with the smallest validation loss is kept; the numbers quoted below are those printed by the code.

# %%
import copy
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

torch.manual_seed(SEED)
dg = load_digits()
Xd_trf, Xd_te, yd_trf, yd_te = train_test_split(dg.data / 16, dg.target, test_size=0.25, random_state=SEED, stratify=dg.target)
Xd_tr, Xd_va, yd_tr, yd_va = train_test_split(Xd_trf, yd_trf, test_size=0.2, random_state=SEED, stratify=yd_trf)
print("torch", torch.__version__, "| Digits train / validation / test:", len(Xd_tr), len(Xd_va), len(Xd_te))

# %%
def tt(a, dtype=torch.float32):
    return torch.as_tensor(np.asarray(a), dtype=dtype)


def make_data(Xtr, ytr, Xva, yva, Xte, yte, task):
    """Tensors for (train, validation, test). Binary and regression targets have shape (n, 1); class indices are int64."""
    def prep(y):
        y = tt(y, torch.long if task == "multiclass" else torch.float32)
        return y.reshape(-1, 1) if task in ("binary", "regression") else y
    return [tt(Xtr), prep(ytr), tt(Xva), prep(yva), tt(Xte), prep(yte)]


LOSSES = {"binary": nn.BCEWithLogitsLoss, "multiclass": nn.CrossEntropyLoss, "regression": nn.MSELoss}


def score(task, out, y, y_sd=1.0):
    """Accuracy for the classification tasks; RMSE in the original units for the regression (y_sd undoes the standardization)."""
    if task == "binary":
        return float(((out > 0).float() == y).float().mean())
    if task == "multiclass":
        return float((out.argmax(dim=1) == y).float().mean())
    return float(torch.sqrt(((out - y) ** 2).mean()) * y_sd)


def fit(model, task, data, epochs, lr, batch_size, seed, weight_decay=0.0, y_sd=1.0):
    """Train with Adam on mini-batches; keep the epoch with the smallest validation loss; return the scores at that epoch."""
    Xtr, ytr, Xva, yva, Xte, yte = data
    loss_fn = LOSSES[task]()
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=weight_decay)
    gen = torch.Generator()
    gen.manual_seed(seed)
    loader = DataLoader(TensorDataset(Xtr, ytr), batch_size=batch_size, shuffle=True, generator=gen)
    hist = {"train": [], "val": []}
    best = {"val": float("inf"), "epoch": 0, "state": None}
    for epoch in range(1, epochs + 1):
        model.train()
        for xb, yb in loader:
            opt.zero_grad()
            loss_fn(model(xb), yb).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            l_tr, l_va = loss_fn(model(Xtr), ytr).item(), loss_fn(model(Xva), yva).item()
        hist["train"].append(l_tr); hist["val"].append(l_va)
        if l_va < best["val"]:
            best = {"val": l_va, "epoch": epoch, "state": copy.deepcopy(model.state_dict())}
    model.load_state_dict(best["state"])
    model.eval()
    with torch.no_grad():
        return {"epoch": best["epoch"], "val_loss": best["val"], "hist": hist, "train": score(task, model(Xtr), ytr, y_sd),
                "val": score(task, model(Xva), yva, y_sd), "test": score(task, model(Xte), yte, y_sd)}


def run_seeds(make, task, data, epochs, lr, batch_size, seeds=range(5), **kw):
    """Train one model per seed (the seed fixes the initial weights and the order of the mini-batches)."""
    out = []
    for s in seeds:
        torch.manual_seed(s)
        out.append(fit(make(), task, data, epochs, lr, batch_size, seed=s, **kw))
    return out


def summarize(results, n_test=None):
    test = np.array([r["test"] for r in results])
    d = {"test mean": test.mean(), "test sd": test.std(ddof=1), "best epoch (median)": float(np.median([r["epoch"] for r in results])),
         "validation loss": np.mean([r["val_loss"] for r in results]), "train score": np.mean([r["train"] for r in results])}
    if n_test is not None:
        d["test errors (mean)"] = (1 - test.mean()) * n_test
    return d

data_d = make_data(Xd_tr, yd_tr, Xd_va, yd_va, Xd_te, yd_te, "multiclass")
mk_d = lambda: nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 10))

# %% [markdown]
# **Solution 14.6 — Dead units.**

# %%
def solution_14_6(seeds=range(5)):
    """Dead ReLU units (never active on the training set) at initialization and at the selected epoch."""
    Xt = tt(Xd_tr)
    rows = []
    for s in seeds:
        torch.manual_seed(s)
        net = mk_d()
        with torch.no_grad():
            frac0 = (net[0](Xt) > 0).float().mean(dim=0)
        r = fit(net, "multiclass", data_d, epochs=100, lr=1e-3, batch_size=32, seed=s)
        with torch.no_grad():
            frac1 = (net[0](Xt) > 0).float().mean(dim=0)
        rows.append({"seed": s, "dead at init": int((frac0 == 0).sum()), "dead after training": int((frac1 == 0).sum()),
                     "median active fraction at init": float(frac0.median()), "median active fraction after": float(frac1.median()),
                     "test accuracy": r["test"], "selected epoch": r["epoch"]})
    df = pd.DataFrame(rows)
    print(df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print("mean dead units at init / after training:", df["dead at init"].mean(), "/", df["dead after training"].mean())


solution_14_6()

# %% [markdown]
# For (a), at initialization $2$ or $3$ of the $64$ hidden units are never active on the $1077$ training images (mean $2.4$ over the five seeds); at the selected epoch it is $4$ to $9$ (mean $6.4$). The two counts are not matched unit by unit, so the table does not say whether a unit that is dead after training was already dead at the start. For (b), the median unit is active on $35\%$ to $63\%$ of the images at initialization (mean $45\%$) and on $89\%$ to $91\%$ at the selected epoch (mean $90\%$). For (c), the statement is right on average at initialization (the median fraction is close to one half) but it varies from seed to seed, and it stops being true after training: most units are then active on most images, and about a tenth of them are dead. The test accuracies of the five networks are $0.9756$, $0.9800$, $0.9800$, $0.9756$ and $0.9667$, the values of Section 14.8, and the selected epochs are between $96$ and $100$.

# %% [markdown]
# **Solution 14.7 — Weight decay.**

# %%
def solution_14_7(wds=(0.0, 1e-4, 1e-3, 1e-2), seeds=range(3)):
    """Adam with coupled L2 weight decay on Digits: test accuracy, validation loss and size of the first-layer weights."""
    rows = []
    for wd in wds:
        res, norms = [], []
        for s in seeds:
            torch.manual_seed(s)
            net = mk_d()
            res.append(fit(net, "multiclass", data_d, epochs=100, lr=1e-3, batch_size=32, seed=s, weight_decay=wd))
            norms.append(float(net[0].weight.norm()))
        rows.append({"weight decay": wd, "train accuracy": np.mean([r["train"] for r in res]), "validation loss": np.mean([r["val_loss"] for r in res]),
                     "test accuracy": np.mean([r["test"] for r in res]), "test sd": np.std([r["test"] for r in res], ddof=1),
                     "selected epoch (median)": float(np.median([r["epoch"] for r in res])), "Frobenius norm of W1": np.mean(norms)})
    df = pd.DataFrame(rows)
    print(df.to_string(index=False, float_format=lambda v: f"{v:.4g}"))


solution_14_7()

# %% [markdown]
# For (a), with weight decay $0$, $10^{-4}$, $10^{-3}$, $10^{-2}$ the test accuracies are $0.9785$, $0.9800$, $0.9763$, $0.9570$, the validation losses $0.0714$, $0.0682$, $0.0856$, $0.2351$, and the Frobenius norms of the first-layer weights $15.96$, $13.96$, $9.98$, $6.02$ (the initial norm is $\sqrt{4096/192}=4.62$). The training accuracy is $1$ for the first three values and $0.979$ for $10^{-2}$, which already underfits. For (b), the validation loss selects $10^{-4}$, with a test accuracy of $0.9800$ against $0.9785$ without weight decay: a difference of $0.7$ images out of $450$, smaller than the spread across the seeds ($0.002$ to $0.003$). Weight decay does not help measurably on this problem and this network; a value that is too large hurts. For (c), the term $\lambda\mathbf{w}$ added to the gradient is the gradient of the ridge penalty $\tfrac\lambda2\lVert\mathbf{w}\rVert^2$ of Chapter 6, on all the parameters, biases included. At a minimum the gradient of the data loss balances $\lambda\mathbf{w}$, so that a larger $\lambda$ gives a smaller $\mathbf{w}$, which is the monotone decrease of the norm in the table. Because the term enters the gradient that Adam rescales, it is not the penalty of SGD; Chapter 15 describes the decoupled version.

# %% [markdown]
# **Solution 14.8 — Activation functions.**

# %%
def solution_14_8(seeds=range(3)):
    """The same network 64-64-10 with four activation functions."""
    acts = {"ReLU": nn.ReLU, "tanh": nn.Tanh, "sigmoid": nn.Sigmoid, "GELU": nn.GELU}
    rows = []
    for name, A in acts.items():
        res = run_seeds(lambda: nn.Sequential(nn.Linear(64, 64), A(), nn.Linear(64, 10)), "multiclass", data_d, epochs=100, lr=1e-3, batch_size=32, seeds=seeds)
        rows.append({"activation": name, "train accuracy": np.mean([r["train"] for r in res]), "validation loss": np.mean([r["val_loss"] for r in res]),
                     "test accuracy": np.mean([r["test"] for r in res]), "test sd": np.std([r["test"] for r in res], ddof=1),
                     "selected epoch (median)": float(np.median([r["epoch"] for r in res])), "epoch-1 train loss": np.mean([r["hist"]["train"][0] for r in res])})
    df = pd.DataFrame(rows)
    print(df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))


solution_14_8()

# %% [markdown]
# For (a), the test accuracies of ReLU, tanh, sigmoid and GELU are $0.9785$, $0.9770$, $0.9719$ and $0.9748$, the validation losses $0.0714$, $0.0729$, $0.1176$ and $0.0723$, the selected epochs $98$, $98$, $100$ and $96$, and the training losses after the first epoch $2.086$, $1.996$, $2.246$ and $2.108$ (a network that predicts the ten classes with equal probability has $\ln10=2.303$). For (b), the three activations ReLU, tanh and GELU are within $0.0037$ of one another, which is $1.7$ test images and no more than the spread across the seeds ($0.0013$ to $0.0026$): no difference can be claimed. The sigmoid is different: its validation loss is $0.118$ against $0.07$, its training accuracy is only $0.991$ at its last epoch, and its test accuracy is $0.0066$ (three images) below that of the ReLU, about two and a half standard deviations of the seeds; with three seeds this is a weak but consistent sign. For (c), Section 14.2.2: the derivative of the sigmoid is at most $\tfrac14$ while that of the tanh reaches $1$, so the gradient that reaches the first layer is up to four times smaller, and its outputs are in $(0,1)$ with a mean near $\tfrac12$, not centered. The sigmoid network has not finished training after $100$ epochs; it is consistent with this explanation, which the experiment does not isolate.

# %% [markdown]
# **Solution 14.9 — Depth.**

# %%
def solution_14_9(depths=(1, 2, 3, 4), seeds=range(3)):
    """Networks with 1 to 4 hidden layers of 64 ReLU units on Digits."""
    def make(k):
        layers, d = [], 64
        for _ in range(k):
            layers += [nn.Linear(d, 64), nn.ReLU()]; d = 64
        return nn.Sequential(*layers, nn.Linear(d, 10))
    rows = []
    for k in depths:
        res = run_seeds(lambda: make(k), "multiclass", data_d, epochs=100, lr=1e-3, batch_size=32, seeds=seeds)
        rows.append({"hidden layers": k, "parameters": sum(p.numel() for p in make(k).parameters()), "train accuracy": np.mean([r["train"] for r in res]),
                     "validation loss": np.mean([r["val_loss"] for r in res]), "test accuracy": np.mean([r["test"] for r in res]),
                     "test sd": np.std([r["test"] for r in res], ddof=1), "selected epoch (median)": float(np.median([r["epoch"] for r in res]))})
    df = pd.DataFrame(rows)
    print(df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))


solution_14_9()

# %% [markdown]
# For (a), with $1$, $2$, $3$ and $4$ hidden layers the numbers of parameters are $4810$, $8970$, $13\,130$ and $17\,290$; the test accuracies $0.9785$, $0.9667$, $0.9615$, $0.9556$; the validation losses $0.0714$, $0.1064$, $0.1313$, $0.1405$; the training accuracies at the selected epoch $1.0000$, $0.9966$, $0.9957$, $0.9981$; and the selected epochs $98$, $35$, $33$, $36$. For (b), depth does not help here: the validation loss increases with every layer added, and the test accuracy drops by $1.2$ points (five images) from one to two layers and by about $0.5$ points for each of the next two, which is within the spread across seeds ($0.002$ to $0.008$). This is a negative result, and it is not a contradiction of Section 14.4: the digits are $8\times8$ images of $1077$ training examples, a problem a single hidden layer solves, and nothing in the architecture or in the training (no normalization, no regularization) helps the deeper networks. For (c), the deeper networks reach their smallest validation loss around epoch $35$ and never go below it later: they fit the training set faster and overfit earlier, the pattern of Figure 14.5c, which the one-hidden-layer network, still improving at epoch $98$, does not show on this budget.

# %% [markdown]
# **Solution 14.10 — The singular values of a first layer.**

# %%
def solution_14_10(seeds=range(5)):
    """Singular values of the first-layer weight matrix of the network 64-64-10, at initialization and after training."""
    def stats(W):
        sv = np.linalg.svd(W, compute_uv=False)
        energy = np.cumsum(sv ** 2) / np.sum(sv ** 2)
        return {"largest": sv[0], "smallest": sv[-1], "condition number": sv[0] / sv[-1], "stable rank": np.sum(sv ** 2) / sv[0] ** 2,
                "components for 90% of the energy": int(np.searchsorted(energy, 0.9) + 1)}
    rows = []
    for s in seeds:
        torch.manual_seed(s)
        net = mk_d()
        w_init = net[0].weight.detach().numpy().copy()
        fit(net, "multiclass", data_d, epochs=100, lr=1e-3, batch_size=32, seed=s)
        w_end = net[0].weight.detach().numpy().copy()
        for when, W in [("initialization", w_init), ("selected epoch", w_end)]:
            rows.append({"seed": s, "weights": when, **stats(W), "Frobenius norm of the change": np.linalg.norm(w_end - w_init) if when != "initialization" else 0.0})
    df = pd.DataFrame(rows)
    print(df.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    print(df.groupby("weights").mean(numeric_only=True).drop(columns="seed").to_string(float_format=lambda v: f"{v:.4g}"))


solution_14_10()

# %% [markdown]
# For (a), averaged over the five seeds, at initialization and at the selected epoch: the largest singular value is $1.108$ and $7.046$; the smallest $0.0100$ and $0.0055$; the condition number $146.8$ and $3286$; the stable rank $17.3$ and $5.2$; and the number of components that carry $90\%$ of the squared Frobenius norm $33$ and $10.4$. The Frobenius norm of the change of the matrix is $14.9$ (between $14.6$ and $15.2$). For (b), the weights are uniform on $[-\tfrac18,\tfrac18]$ with variance $1/192$, so the Frobenius norm of the initial matrix is $\sqrt{4096/192}=4.62$; the table agrees, since the stable rank times $\sigma_1^2$ is $17.3\cdot1.108^2=21.2=4.60^2$. After training it is $\sqrt{5.17}\cdot7.046=16.0$, the value of the first row of Exercise 14.7: the matrix moved three times its initial norm away from the start. For (c), the largest singular value ($6.84$ to $7.30$ after training), the stable rank ($4.98$ to $5.41$) and the number of components ($10$ or $11$) are stable across the seeds; the smallest singular value ($0.0013$ to $0.0130$) and the condition number ($541$ to $5347$) are not, because they are determined by the weakest direction, which is noise (Section 13.2.4). Training turns a matrix whose energy is spread over $33$ directions into one dominated by about ten, which is the number of classes: an observation about this network, and not a theorem.

# %% [markdown]
# ## C.15 Chapter 15 — Training Deep Networks
#
# ### Manual exercises
#
# **Solution 15.1 — Backpropagation by hand.**
#
# (a) The pre-activations are $\mathbf{z}=\mathbf{W}_1\mathbf{x}+\mathbf{b}_1=(1\cdot1-1\cdot2+0,\ 0.5\cdot1+1\cdot2-1)=(-1,\ 1.5)$, the activations $\mathbf{a}=\mathrm{ReLU}(\mathbf{z})=(0,\ 1.5)$, the output $\hat y=\mathbf{w}_2^\top\mathbf{a}+b_2=2\cdot0-1\cdot1.5+0.5=-1$, and the loss $\tfrac12(\hat y-y)^2=\tfrac12(-2)^2=2$.
#
# (b) The error at the output is $\delta_2=\hat y-y=-2$. Then $\nabla_{\mathbf{w}_2}=\delta_2\,\mathbf{a}=(0,\,-3)$ and $\nabla_{b_2}=-2$. The error of the hidden layer is $\boldsymbol\delta_1=(\mathbf{w}_2\,\delta_2)\odot\mathbb{1}[\mathbf{z}>0]=(2\cdot(-2)\cdot0,\ (-1)\cdot(-2)\cdot1)=(0,\ 2)$, so that $\nabla_{\mathbf{W}_1}=\boldsymbol\delta_1\mathbf{x}^\top=\begin{pmatrix}0&0\\2&4\end{pmatrix}$ and $\nabla_{\mathbf{b}_1}=(0,\,2)$. A central difference on the entry $(2,2)$ of $\mathbf{W}_1$ gives $4.0000000002$.
#
# (c) The step with the rate $0.1$ gives $\mathbf{W}_1=\begin{pmatrix}1&-1\\0.3&0.6\end{pmatrix}$, $\mathbf{b}_1=(0,-1.2)$, $\mathbf{w}_2=(2,-0.7)$, $b_2=0.7$. Then $\mathbf{z}=(-1,\ 0.3+1.2-1.2)=(-1,\ 0.3)$, $\mathbf{a}=(0,\ 0.3)$, $\hat y=-0.7\cdot0.3+0.7=0.49$ and the loss is $\tfrac12(0.49-1)^2=0.13005$: from $2$ to $0.13$ in one step.
#
# (d) The first hidden unit has $z_1=-1<0$, so that its ReLU has slope $0$ and $\delta_{1,1}=0$: neither its input weights nor its bias change. A unit that is inactive on **every** training example receives a zero gradient from every example and never changes: it is dead, and it stays dead for as long as the layers below do not move its pre-activation back above zero (Worked example 14.1).
#
# **Solution 15.2 — The variance of a leaky ReLU network.**
#
# (a) Split the expectation at $0$: $\mathbb{E}\,\varphi(z)^2=\mathbb{E}[z^2\mathbb{I}\{z>0\}]+a^2\mathbb{E}[z^2\mathbb{I}\{z\le0\}]$, and by the symmetry about $0$ each term is half of $q$, so that $\mathbb{E}\,\varphi(z)^2=\tfrac{1+a^2}2q$. A simulation with $2\times10^6$ Gaussian values gives $0.5006$, $0.5007$, $0.5206$ and $2.996$ for $a=0,\ 0.01,\ 0.2,\ \sqrt5$, against $0.5$, $0.5$, $0.52$ and $3.0$ from the formula with $q=1$.
#
# (b) By Proposition 15.3 the second moment of the pre-activations of the next layer is $q'=n_\mathrm{in}\sigma_w^2\,\mathbb{E}\varphi(z)^2=n_\mathrm{in}\sigma_w^2\frac{1+a^2}2\,q$. It is constant if $\sigma_w^2=\dfrac{2}{(1+a^2)\,n_\mathrm{in}}$; for $a=0$ this is the He variance $2/n_\mathrm{in}$ and for $a=1$ (a linear network) it is $1/n_\mathrm{in}$.
#
# (c) The variance of a uniform variable on $[-b,b]$ is $b^2/3$, so that the default weights have the variance $\frac1{3n_\mathrm{in}}$. Setting $\frac2{(1+a^2)n_\mathrm{in}}=\frac1{3n_\mathrm{in}}$ gives $1+a^2=6$, $a=\sqrt5$: the default is the He initialization written for a leaky ReLU of slope $\sqrt5$, which is what `kaiming_uniform_(w, a=math.sqrt(5))` does inside `nn.Linear`. With $a=0$ (a plain ReLU) the factor per layer is $n_\mathrm{in}\sigma_w^2\frac{1}{2}=\tfrac1{3}\cdot\tfrac12=\tfrac16$, the value measured in Section 15.3.3 ($7.4\times10^{-4}$ against $(1/6)^4=7.7\times10^{-4}$ at the fifth layer).
#
# (d) The backward signal is $\boldsymbol\delta_l=(\mathbf{W}^\top\boldsymbol\delta_{l+1})\odot\varphi'(\mathbf{z}_l)$ with $\varphi'\in\{1,a\}$, each with probability $\tfrac12$, so that, with the same independence assumption between $\varphi'(\mathbf{z}_l)$ and the signal, $\mathbb{E}\varphi'^2=\frac{1+a^2}2$, and the sum in $\mathbf{W}^\top\boldsymbol\delta$ runs over the $n_\mathrm{out}$ outputs: the factor is $n_\mathrm{out}\sigma_w^2\frac{1+a^2}2$, the same with $n_\mathrm{out}$ in place of $n_\mathrm{in}$. The two coincide when the layer is square; the Glorot compromise uses $n_\mathrm{in}+n_\mathrm{out}$ when it is not.
#
# **Solution 15.3 — Two forms of momentum.**
#
# (a) Define $\mathbf{v}_t=-\eta\mathbf{u}_t$. Then $\mathbf{v}_t=-\eta(\mu\mathbf{u}_{t-1}+\mathbf{g}_t)=\mu\mathbf{v}_{t-1}-\eta\mathbf{g}_t$ and $\theta_t=\theta_{t-1}-\eta\mathbf{u}_t=\theta_{t-1}+\mathbf{v}_t$: the heavy ball with $\beta=\mu$. With a constant $\eta$ the two forms produce the same $\theta_t$ (the largest difference over $100$ steps on the quadratic of (c) is $3\times10^{-18}$).
#
# (b) With a rate $\eta_t$ that varies, the PyTorch form stores the velocity $\mathbf{u}$ in units of *gradients* and multiplies the whole of it by the current rate, $\theta_t=\theta_{t-1}-\eta_t\mathbf{u}_t$, while the Chapter 7 form stores it in units of *displacement*. Let the rate drop from $\eta$ to $\eta'$ at step $T$, and let $\mathbf{v}_T=-\eta\mathbf{u}_T$ be the velocity of the second form (the two agree up to $T$). The step of the heavy ball at $T+1$ is $\beta\mathbf{v}_T-\eta'\mathbf{g}=-\eta\mu\mathbf{u}_T-\eta'\mathbf{g}$, and the step of the PyTorch form is $-\eta'(\mu\mathbf{u}_T+\mathbf{g})=-\eta'\mu\mathbf{u}_T-\eta'\mathbf{g}$. They differ in the term of the accumulated velocity, and the ratio of this term is $\eta'/\eta$: the PyTorch form rescales the whole history at once (for $\eta'=\eta/10$ its velocity term is divided by $10$ and it brakes immediately), the heavy ball keeps the velocity it has accumulated and loses it only over the next $\approx1/(1-\mu)=10$ steps, as the new small gradients replace it.
#
# (c) On the quadratic $\tfrac12\theta^\top\mathrm{diag}(1,10)\theta$ from $(1,1)$ with $\mu=0.9$, after $50$ steps at $0.02$ and $50$ at $0.002$ the PyTorch form is at $(0.0259,\,-0.0016)$ and the Chapter 7 form at $(0.0050,\,0.0046)$; the largest coordinate difference is $0.021$. Neither is better: the second is closer to the minimum in the slow coordinate and the first in the fast one. The point is that the two forms are different algorithms as soon as the rate is scheduled, and that a recipe tuned with one cannot be copied to the other.
#
# **Solution 15.4 — Adam and the scale of the loss.**
#
# (a) Replace $\mathbf{g}$ by $c\mathbf{g}$: the averages become $c\mathbf{m}$ and $c^2\mathbf{v}$, and the update $\eta\,\hat{\mathbf{m}}/(\sqrt{\hat{\mathbf{v}}}+\varepsilon)$ becomes $\eta\,c\hat{\mathbf{m}}/(c\sqrt{\hat{\mathbf{v}}}+\varepsilon)$, which is the same for $\varepsilon=0$ and differs from it only when $c\sqrt{\hat{\mathbf{v}}}$ is comparable to $\varepsilon$. The update of SGD is $-\eta\,c\,\mathbf{g}$, multiplied by $c$. This is why the learning rate of Adam does not need to be rescaled when the loss is averaged instead of summed over the batch, and why that of SGD does.
#
# (b) In the stationary regime $\hat m\approx\mathbb{E}\,g=m$ and $\hat v\approx\mathbb{E}\,g^2=m^2+s^2$, so that the step is $\eta\,m/\sqrt{m^2+s^2}$: the signal-to-noise ratio of the gradient, in $[-1,1]$. For $(m,s)=(1,0)$ it is $1$; for $(1,1)$ it is $0.707$; for $(1,10)$, $0.0995$; for $(0.1,1)$, $0.0995$. A simulation of $38{,}000$ steps after a burn-in gives the mean steps $1.000$, $0.706$, $0.093$ and $0.104$ (in units of $\eta$): the formula is right to within the sampling error of the mean.
#
# (c) Near a minimum $m\to0$ while the noise $s$ of the mini-batch gradient stays: the *mean* step $\eta\,m/s$ vanishes, as it should, but the individual steps do not. The momentum average $\hat m$ of about ten noisy gradients has the standard deviation $s\sqrt{(1-\beta_1)/(1+\beta_1)}=0.23\,s$, so that each step is a random move of root mean square $\approx0.23\,\eta$ whatever the size of $s$ (a simulation with $m=0$ gives $0.226$ for $s=1$ and $0.224$ for $s=10$). Adam therefore fluctuates around the minimum at a distance proportional to $\eta$, which is the reason for decreasing the learning rate at the end of the training (Section 15.4.5).
#
# **Solution 15.5 — Dropout on one feature.**
#
# (a) By (15.7) summed over the examples, the expected loss over the masks is $\mathcal{L}(w)=\sum_i(y_i-wx_i)^2+\frac p{1-p}\,w^2\sum_ix_i^2$. Setting the derivative to zero, $-\sum_ix_iy_i+w\sum_ix_i^2+\frac p{1-p}w\sum_ix_i^2=0$, so that $w=\dfrac{\sum_ix_iy_i}{\sum_ix_i^2}\cdot(1-p)$: the least-squares coefficient multiplied by $1-p$.
#
# (b) Here $\sum x_iy_i=1.1+3.8+9.6=14.5$ and $\sum x_i^2=14$, so that the least-squares coefficient is $14.5/14=1.0357$ and the dropout solution for $p=0.5$ is $0.5179$ (a grid search on the loss gives $0.51786$).
#
# (c) The loss is that of a ridge regression, $\sum_i(y_i-wx_i)^2+\lambda w^2$, with $\lambda=\frac p{1-p}\sum_ix_i^2=14$ for $p=0.5$; the ridge solution $\sum x_iy_i/(\sum x_i^2+\lambda)=14.5/28=0.5179$ is the same number. With several features $\lambda_j=\frac p{1-p}\sum_ix_{ij}^2$ is different for each coefficient: a ridge penalty on the coefficients of the columns scaled to the same norm, $w_j^2\sum_ix_{ij}^2=(w_j\|\mathbf{x}_{\cdot j}\|)^2$.
#
# (d) The factor $1/(1-p)$ makes $\mathbb{E}[\hat y]=wx$ during the training, so that the network used at test time, with no mask and no factor, has the same expected output. If it is omitted in training (the "non-inverted" form), the expected output during training is $(1-p)wx$ and the weights must be multiplied by $1-p$ at test time.
#
# **Solution 15.6 — Batch normalization on a batch of two.**
#
# (a) With $\mu=(Z_1+Z_2)/2$ and $\sigma^2=\big((Z_1-Z_2)/2\big)^2$, $\hat Z_1=\dfrac{Z_1-\mu}{\sigma}=\dfrac{(Z_1-Z_2)/2}{|Z_1-Z_2|/2}=\mathrm{sign}(Z_1-Z_2)$ and $\hat Z_2=-\hat Z_1$. The outputs $(\gamma\hat Z_i+\beta)$ are $\beta\pm\gamma$, whatever the pre-activations: only their order is kept. A numerical check gives $(-1,\,1)$ for $Z=(0.3,\,1.7)$ and for $Z=(0.3,\,5.0)$, and $(1,\,-1)$ for $(3.0,\,2.9)$.
#
# (b) The output does not depend on the values of $Z_1,Z_2$ except through the sign of their difference, so that the gradient with respect to them is zero everywhere that $Z_1\ne Z_2$. By (15.9) with $\hat Z=(1,-1)$ (the case $Z_1>Z_2$) and $\hat G=\gamma G$ the gradient with respect to $Z_1$ is $\frac1\sigma\Big(\hat G_1-\frac{\hat G_1+\hat G_2}2-\hat Z_1\frac{\hat G_1-\hat G_2}2\Big)=\frac1\sigma\Big(\frac{\hat G_1-\hat G_2}2-\frac{\hat G_1-\hat G_2}2\Big)=0$, and in the same way for $Z_2$. The layers below the normalization receive no gradient through it.
#
# (c) Take $\varepsilon=0$ and write $c=\frac1m\sum_k\hat G_k\hat Z_k$. Summing (15.9) over the batch gives $\frac1\sigma\big(\sum_i\hat G_i-m\cdot\frac1m\sum_k\hat G_k-c\sum_i\hat Z_i\big)=0$, because $\sum_i\hat Z_i=0$. Multiplying by $\hat Z_i$ and summing gives $\frac1\sigma\big(mc-0-c\sum_i\hat Z_i^2\big)=\frac1\sigma(mc-mc)=0$, because $\sum_i\hat Z_i^2=m$. So the gradient with respect to the column is orthogonal to $\mathbf{1}$ and to $\hat Z$, two independent vectors for $m\ge3$, and lives in a space of dimension $m-2$; the Jacobian of the normalization has rank $m-2$ (a numerical check gives singular values below $10^{-10}$ for $m=2$ and rank $1$, $2$, $6$ for $m=3$, $4$, $8$). A batch of $2$ gives no gradient, a batch of $3$ one direction and a batch of $4$ two directions, and the statistics $\mu$ and $\sigma$ estimated from so few examples are very noisy: the normalization is meant for batches of tens of examples, which is what Exercise 15.10 measures. For $\varepsilon>0$ the orthogonality to $\hat Z$ holds up to the factor $\varepsilon/(\sigma^2+\varepsilon)$.
#
# ### Python exercises
#
# The Python solutions share the setup below: the imports and the device of Section 15.1, the Digits split of Chapter 15 and the helpers `tt`, `make_mlp`, `evaluate`, `fit`, `ece`, `run_seeds` and `summarize` of Section 15.4.6, repeated so that this appendix runs on its own (they replace the helpers of C.14, which are no longer needed). The same protocol is used throughout: the epoch with the smallest validation loss is kept, the test set is evaluated once per model, the networks are trained on the CPU, and the numbers are means over the seeds.

# %%
import copy
import platform
import sys
import time
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.special import expit, logsumexp
from sklearn.datasets import load_diabetes, load_digits
from sklearn.model_selection import train_test_split

import torch
import torch.nn as nn
import torch.nn.functional as F

SEED = 42
BLUE, ORANGE, GREEN = "#0072B2", "#E69F00", "#009E73"
VERMILION, SKY, PURPLE = "#D55E00", "#56B4E9", "#CC79A7"
plt.rcParams.update({"figure.dpi": 110, "figure.figsize": (6.4, 4.0), "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25, "font.size": 11, "axes.titlesize": 12, "axes.labelsize": 11})
warnings.filterwarnings("ignore", category=UserWarning)

# The device on which a model can run: an NVIDIA GPU, an Apple GPU, or the CPU (always available).
if torch.cuda.is_available():
    DEVICE = torch.device("cuda")
elif getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
else:
    DEVICE = torch.device("cpu")
CPU = torch.device("cpu")          # the numerical experiments of this chapter run here, so that they can be reproduced on any machine

print(f"Python {platform.python_version()}, NumPy {np.__version__}, PyTorch {torch.__version__}")
print("device available for the GPU section:", DEVICE, "|", torch.cuda.get_device_name(0) if DEVICE.type == "cuda" else "no GPU used")
_ = torch.manual_seed(SEED)

# %%
dg = load_digits()
Xd_trf, Xd_te, yd_trf, yd_te = train_test_split(dg.data / 16, dg.target, test_size=0.25, random_state=SEED, stratify=dg.target)
Xd_tr, Xd_va, yd_tr, yd_va = train_test_split(Xd_trf, yd_trf, test_size=0.2, random_state=SEED, stratify=yd_trf)
print(pd.DataFrame({"Digits": [len(Xd_tr), len(Xd_va), len(Xd_te), Xd_tr.shape[1]]}, index=["train", "validation", "test", "features"]).T.to_string())

# %%
def tt(X, y=None, device=CPU):
    Xt = torch.tensor(np.asarray(X), dtype=torch.float32, device=device)
    return Xt if y is None else (Xt, torch.tensor(np.asarray(y), dtype=torch.long, device=device))


DATA = {"train": tt(Xd_tr, yd_tr), "val": tt(Xd_va, yd_va), "test": tt(Xd_te, yd_te)}


def make_mlp(sizes, act="relu", init="default", dropout=0.0, norm=None, residual=False, residual_scale=1.0, seed=0):
    """MLP of Linear layers with the given hidden widths. init: 'default' (PyTorch), 'he' or 'glorot'. norm: None, 'batch' or 'layer'.
    residual=True makes every hidden block of equal width a skip connection x + f(x) (pre-activation order: norm, activation, dropout, linear);
    residual_scale multiplies the initial weights of the linear map of every residual branch."""
    torch.manual_seed(seed)
    A = {"relu": nn.ReLU, "tanh": nn.Tanh, "sigmoid": nn.Sigmoid}[act]
    Norm = {None: None, "batch": nn.BatchNorm1d, "layer": nn.LayerNorm}[norm]

    class Block(nn.Module):
        def __init__(s, n_in, n_out):
            super().__init__()
            s.skip = residual and n_in == n_out
            s.norm = Norm(n_out) if Norm is not None else nn.Identity()   # n_in == n_out for a skip block, and the norm follows the linear map otherwise
            s.lin, s.act, s.drop = nn.Linear(n_in, n_out), A(), nn.Dropout(dropout)

        def forward(s, x):
            h = s.lin(s.drop(s.act(s.norm(x)))) if s.skip else s.drop(s.act(s.norm(s.lin(x))))
            return x + h if s.skip else h

    layers, n_prev = [], sizes[0]
    for n in sizes[1:-1]:
        layers.append(Block(n_prev, n)); n_prev = n
    layers.append(nn.Linear(n_prev, sizes[-1]))
    net = nn.Sequential(*layers)
    for m in net.modules():
        if isinstance(m, nn.Linear) and init != "default":
            (nn.init.kaiming_normal_(m.weight, nonlinearity="relu") if init == "he" else nn.init.xavier_normal_(m.weight))
            nn.init.zeros_(m.bias)
    for m in net.modules():
        if getattr(m, "skip", False):
            with torch.no_grad():
                m.lin.weight.mul_(residual_scale)
    return net


@torch.no_grad()
def evaluate(model, X, y, bs=2048):
    model.eval()
    logits = torch.cat([model(X[i:i + bs]) for i in range(0, len(X), bs)])
    return F.cross_entropy(logits, y).item(), (logits.argmax(1) == y).float().mean().item()


def fit(model, opt, epochs=60, batch=32, seed=0, device=CPU, data=None, sched=None, clip=None, l1=0.0, labels=None, keep_best=True):
    """Train for `epochs` epochs. Returns a dict with the curves, the epoch of the smallest validation loss and, for that epoch, the validation and test accuracy.
    `sched(opt, step)` sets the learning rate before each step; `clip` is a maximum gradient norm; `l1` an l1 penalty on the weight matrices; `labels` replaces the training labels."""
    data = data or DATA
    model.to(device)
    Xtr, ytr = data["train"][0].to(device), (data["train"][1] if labels is None else labels).to(device)
    Xva, yva, Xte, yte = (t.to(device) for t in (*data["val"], *data["test"]))
    g = torch.Generator().manual_seed(seed)
    hist = {k: [] for k in ("train_loss", "val_loss", "val_acc", "train_acc", "grad_norm")}
    best, best_state, step = (np.inf, -1), None, 0
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(Xtr), generator=g).to(device)
        tot, gn, seen, nb = 0.0, 0.0, 0, 0
        for i in range(0, len(perm), batch):
            idx = perm[i:i + batch]
            if len(idx) < 2:                  # a last batch of one example would make a batch-normalization layer fail
                continue
            if sched is not None:
                sched(opt, step)
            ce = F.cross_entropy(model(Xtr[idx]), ytr[idx])
            loss = ce + l1 * sum(p.abs().sum() for n, p in model.named_parameters() if p.dim() == 2) if l1 > 0 else ce
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), clip if clip else float("inf")).item()
            opt.step()
            tot += ce.item() * len(idx); gn += gnorm; step += 1; seen += len(idx); nb += 1
        hist["train_loss"].append(tot / seen); hist["grad_norm"].append(gn / nb)
        vl, va = evaluate(model, Xva, yva)
        hist["val_loss"].append(vl); hist["val_acc"].append(va)
        hist["train_acc"].append(evaluate(model, Xtr, ytr)[1])
        if vl < best[0]:
            best = (vl, ep)
            if keep_best:
                best_state = copy.deepcopy(model.state_dict())
        if not np.isfinite(tot):
            break
    if keep_best and best_state is not None:
        model.load_state_dict(best_state)
    tl, ta = evaluate(model, Xte, yte)
    return {"hist": hist, "best_epoch": best[1] + 1, "val_loss": best[0], "val_acc": hist["val_acc"][best[1]], "test_acc": ta, "test_loss": tl,
            "final_train_loss": hist["train_loss"][-1], "final_train_acc": hist["train_acc"][-1], "final_val_acc": hist["val_acc"][-1]}


@torch.no_grad()
def ece(model, X, y, bins=10):
    """Expected calibration error: weighted mean over confidence bins of |accuracy - mean confidence|."""
    model.eval()
    pr = F.softmax(model(X), dim=1)
    conf, pred = pr.max(1)
    ok = (pred == y).float()
    edges, tot = torch.linspace(0, 1, bins + 1), 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (conf > lo) & (conf <= hi)
        if sel.any():
            tot += sel.float().mean().item() * abs(ok[sel].mean().item() - conf[sel].mean().item())
    return tot


def run_seeds(build, seeds=(0, 1, 2, 3, 4), **kw):
    """build(seed) -> (model, optimizer); returns the list of results of fit() over seeds."""
    out = []
    for s in seeds:
        model, opt = build(s)
        out.append(fit(model, opt, seed=s, **kw))
    return out


def summarize(res, keys=("val_acc", "test_acc", "best_epoch", "final_train_loss")):
    return {k: (np.mean([r[k] for r in res]), np.std([r[k] for r in res])) for k in keys}

# %% [markdown]
# **Solution 15.7 — The initialization of a 20-layer network.**

# %%
def solution_15_7():
    """Initialization of a 20-layer network of width 64 on Digits: initial loss, gradient ratio and accuracy after 30 epochs."""
    rows = []
    for act in ("relu", "tanh"):
        for init in ("default", "he", "glorot"):
            m0 = make_mlp([64] + [64] * 20 + [10], act=act, init=init, seed=0)
            m0.train()
            loss0 = F.cross_entropy(m0(DATA["train"][0]), DATA["train"][1])
            m0.zero_grad(); loss0.backward()
            gn = [b.lin.weight.grad.norm().item() for b in m0 if hasattr(b, "lin")]
            res = run_seeds(lambda s: (lambda m: (m, torch.optim.Adam(m.parameters(), lr=1e-3)))(make_mlp([64] + [64] * 20 + [10], act=act, init=init, seed=s)), seeds=(0, 1, 2), epochs=30)
            rows.append({"activation": act, "initialization": init, "initial loss": loss0.item(), "gradient norm, first / last layer": gn[0] / gn[-1],
                         "validation loss": np.mean([r["val_loss"] for r in res]), "test accuracy": np.mean([r["test_acc"] for r in res]), "sd": np.std([r["test_acc"] for r in res])})
    print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:.4g}"))


solution_15_7()

# %% [markdown]
# For (a), the ReLU network with the default initialization has an initial loss of $2.304$ and a ratio of the gradient norms of the first and the last matrix of $2.3\times10^{-6}$; the tanh network $2.305$ and $7.5\times10^{-4}$. With He and with Glorot the ratios are $1.1$ to $1.8$ for ReLU and $1.1$ to $1.4$ for tanh: the gradients reach the first layer. The initial loss is $2.303$ (that of an output of zero) for ReLU with Glorot and $3.04$ for ReLU with He, above $\ln10$ because the logits are not small.
#
# For (b), the two default networks **do not train** in $30$ epochs: the validation loss stays at $2.303$ (the ReLU network, a test accuracy of $0.1015$, chance) or falls only to $2.037$ (tanh, $0.184$). With He the ReLU network has a validation loss of $0.197$ and a test accuracy of $0.944\pm0.015$ and the tanh network $0.155$ and $0.958\pm0.005$ (He with $2/n$). Glorot gives $0.941\pm0.006$ for tanh with the same validation loss ($0.154$) and $0.899\pm0.022$ for ReLU, with a validation loss of $0.498$.
#
# For (c), the recursions of Section 15.3.2 predict that the signal of the default networks is tiny after $20$ layers: the factor $\tfrac16$ per layer for ReLU leaves $6^{-20}\approx3\times10^{-16}$ of the second moment, and $\tfrac13$ per layer for tanh in its linear range $3^{-20}\approx3\times10^{-10}$; and they predict that Glorot (the variance $1/n$ for equal widths) keeps the tanh signal and that it is *not* the right variance for ReLU, which needs $2/n$. The measurements agree in direction: the gradient ratios are $1.1$ to $1.4$ for tanh with He or Glorot and $1.1$ to $1.8$ for ReLU with them, while they are $7.5\times10^{-4}$ (tanh) and $2.3\times10^{-6}$ (ReLU) with the default. For ReLU with Glorot the factor is $\tfrac12$ per layer, so that the logits at the output are of the order of $2^{-10}\approx10^{-3}$ and the initial loss is $2.303$ (the loss of an output of zero); the network trains, but it ends $4.5$ points of test accuracy below the one with He ($0.899$ against $0.944$). We did not isolate the reason for this gap. What the recursions do not predict is the difference between the two initializations that both keep the signal: for tanh, He and Glorot have the same validation loss ($0.1546$ and $0.1544$) and test accuracies that differ by $1.7$ points ($0.958$ and $0.941$, about eight images of $450$, three times the standard deviation across seeds). The recursion is a statement about the signal at initialization and not about what the network learns afterwards.
#
# **Solution 15.8 — Learning-rate schedules.**

# %%
def schedule(kind, T, lr0=1.0, warmup=0, lr_min=0.0):
    t = np.arange(T)
    if kind == "constant":
        lr = np.full(T, lr0)
    elif kind == "step":
        lr = lr0 * 0.1 ** (t // (T // 3))
    elif kind == "cosine":
        lr = lr_min + 0.5 * (lr0 - lr_min) * (1 + np.cos(np.pi * t / T))
    if warmup:
        lr = lr * np.minimum(1.0, (t + 1) / warmup)
    return lr


def make_sched(kind, epochs, lr0, warmup_epochs=0, steps_per_epoch=34):
    T = epochs * steps_per_epoch
    table = schedule(kind, T, lr0=lr0, warmup=warmup_epochs * steps_per_epoch)
    def sched(opt, step):
        for g in opt.param_groups:
            g["lr"] = float(table[min(step, T - 1)])
    return sched


def solution_15_8():
    """Learning-rate schedules for AdamW on the 64-256-256-10 network, two peak learning rates, five seeds."""
    rows = []
    for lr0 in (1e-3, 1e-2):
        for name, kind, wu in [("constant", "constant", 0), ("step", "step", 0), ("cosine", "cosine", 0), ("warm-up 5 epochs + cosine", "cosine", 5)]:
            res = []
            for s in range(5):
                m = make_mlp([64, 256, 256, 10], init="he", seed=s)
                res.append(fit(m, torch.optim.AdamW(m.parameters(), lr=lr0, weight_decay=0.01), epochs=60, seed=s, sched=make_sched(kind, 60, lr0, wu)))
            rows.append({"peak lr": lr0, "schedule": name, "validation loss": np.mean([r["val_loss"] for r in res]), "selected epoch": np.mean([r["best_epoch"] for r in res]),
                         "last-epoch validation loss": np.mean([r["hist"]["val_loss"][-1] for r in res]), "test accuracy": np.mean([r["test_acc"] for r in res]), "sd": np.std([r["test_acc"] for r in res])})
    print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:.4g}"))


solution_15_8()

# %% [markdown]
# For (a) and (b), the schedule matters for the peak rate $10^{-2}$ and hardly for $10^{-3}$. At $10^{-3}$ the four schedules have validation losses between $0.0585$ and $0.0597$ and test accuracies between $0.9818$ and $0.9827$ (standard deviations of $0.0017$ to $0.0022$): they cannot be told apart. At $10^{-2}$ the constant rate has a validation loss of $0.0712$ and a selected epoch of $52$ (mean over the seeds); the **cosine** lowers the validation loss to $0.0601$ (test accuracy $0.9836$), and the **step decay** raises it to $0.0780$ with a test accuracy of $0.976\pm0.007$ and a selected epoch of $13$, that is before the first drop of the rate (at epoch $20$ for $60$ epochs). The cosine at $10^{-2}$ reaches the validation loss of the runs at $10^{-3}$ ($0.0601$ against $0.0585$ to $0.0597$) and not less: the schedule brings a large rate back to the level of a small one. The constant rate at $10^{-2}$ has the highest test accuracy of the table ($0.9844$) with a validation loss that is $0.012$ higher, so that the two criteria do not rank the schedules in the same way.
#
# For (c), the warm-up gives $0.0585$ at $10^{-3}$ (the lowest value of the table, $0.0007$ below the constant rate, a difference that the seeds do not let us call real: the test accuracies differ by $0.001$, with a standard deviation of $0.002$) and, at $10^{-2}$, $0.0660$ and a test accuracy of $0.977\pm0.009$, worse than the cosine without warm-up ($0.0601$ and $0.9836\pm0.003$). On this network, with this short training and AdamW, the warm-up did not help.
#
# **Solution 15.9 — Temperature scaling.**

# %%
@torch.no_grad()
def logits_of(model, X):
    model.eval()
    return model(X)


def ece_logits(logits, y, bins=10):
    pr = F.softmax(logits, dim=1)
    conf, pred = pr.max(1)
    ok = (pred == y).float()
    edges, tot = torch.linspace(0, 1, bins + 1), 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (conf > lo) & (conf <= hi)
        if sel.any():
            tot += sel.float().mean().item() * abs(ok[sel].mean().item() - conf[sel].mean().item())
    return tot


def solution_15_9():
    """Temperature scaling of an unregularized network trained for 120 epochs (last epoch kept: no early stopping)."""
    rows = []
    for s in range(5):
        m = make_mlp([64, 256, 256, 10], init="he", seed=s)
        fit(m, torch.optim.Adam(m.parameters(), lr=1e-3), epochs=120, seed=s, keep_best=False)
        zv, zt = logits_of(m, DATA["val"][0]), logits_of(m, DATA["test"][0])
        grid = np.exp(np.linspace(np.log(0.3), np.log(20), 400))
        T = grid[int(np.argmin([F.cross_entropy(zv / t, DATA["val"][1]).item() for t in grid]))]
        rows.append({"seed": s, "T": T, "test accuracy before": (zt.argmax(1) == DATA["test"][1]).float().mean().item(), "after": ((zt / T).argmax(1) == DATA["test"][1]).float().mean().item(),
                     "test NLL before": F.cross_entropy(zt, DATA["test"][1]).item(), "NLL after": F.cross_entropy(zt / T, DATA["test"][1]).item(),
                     "ECE before": ece_logits(zt, DATA["test"][1]), "ECE after": ece_logits(zt / T, DATA["test"][1])})
    df = pd.DataFrame(rows)
    print(df.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    print("mean:", {c: round(float(df[c].mean()), 4) for c in df.columns if c != "seed"})


solution_15_9()

# %% [markdown]
# For (a) and (b), the optimal temperature is $T=1.71$ on average ($1.57$ to $1.85$ across the five seeds): all of them are above $1$. The test accuracy is unchanged ($0.9831$ before and after, and identical seed by seed); the test cross-entropy falls from $0.0791$ to $0.0638$ and the ECE from $0.0120$ to $0.0084$, with a decrease in every one of the five seeds ($0.0119\to0.0096$, $0.0134\to0.0124$, $0.0114\to0.0090$, $0.0121\to0.0043$, $0.0109\to0.0068$).
#
# For (c), dividing the logits by a positive $T$ does not change their order, so that the predicted class, and the accuracy, are unchanged; only the confidence changes. $T>1$ flattens the probabilities, so that the network trained for $120$ epochs without regularization and used at its **last** epoch is *overconfident*, as Guo et al. (2017) reported for modern networks. The usual explanation is that, once the training examples are fitted, the loss keeps decreasing by increasing the norm of the logits; we did not test it here. The scaling has one parameter, is fitted on the validation set and needs no retraining. The networks of Section 15.5.2, which keep the epoch of the smallest validation loss, had an ECE of $0.008$ to $0.015$, of the same size as the value here after the scaling ($0.0084$), so that the choice of the epoch also acts on the calibration, in the same direction.
#
# **Solution 15.10 — Batch size and normalization.**

# %%
def solution_15_10():
    """Batch size and normalization: a plain 8-layer network of width 64, with no normalization, batch norm and layer norm."""
    rows = []
    for norm in (None, "batch", "layer"):
        for bs in (4, 16, 32, 128):
            res = run_seeds(lambda s: (lambda m: (m, torch.optim.Adam(m.parameters(), lr=1e-3)))(make_mlp([64] + [64] * 8 + [10], init="he", norm=norm, seed=s)), seeds=(0, 1, 2), epochs=40, batch=bs)
            rows.append({"normalization": norm or "none", "batch size": bs, "validation loss": np.mean([r["val_loss"] for r in res]), "selected epoch": np.mean([r["best_epoch"] for r in res]),
                         "test accuracy": np.mean([r["test_acc"] for r in res]), "sd": np.std([r["test_acc"] for r in res])})
    print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:.4g}"))


solution_15_10()

# %% [markdown]
# For (a), without normalization the test accuracy decreases when the batch size increases, $0.977$, $0.968$, $0.967$, $0.962$ for $4$, $16$, $32$, $128$. Batch normalization gives $0.830\pm0.054$ at the batch size $4$ (validation loss $0.917$), and $0.970$, $0.962$, $0.940$ (validation loss $0.207$) for $16$, $32$, $128$. Layer normalization gives $0.967$, $0.964$, $0.950$, $0.952$. The selected epochs are $33$ to $35$ of $40$ for batch normalization, $12$ to $30$ for layer normalization and $18$ to $25$ without normalization.
#
# For (b), batch normalization fails at the batch size $4$ and layer normalization, whose statistics are computed over the $64$ features of each example, does not ($0.967$ at the same batch size). With four examples the means and the variances of a column are very noisy, and the gradient through the normalization is the one of Exercise 15.6, with $m-2=2$ directions per column. A further plausible contribution is the mismatch between the running averages used at test time, collected over noisy batches, and the training statistics; this experiment does not isolate it. At the batch sizes $16$ and $32$ batch normalization is not better than no normalization on this network of $8$ layers ($0.970$ against $0.968$ at $16$, $0.962$ against $0.967$ at $32$), and at $128$ it is worse ($0.940$ against $0.962$).
#
# For (c), the batch size is confounded with the **number of updates**. With $1077$ images and $40$ epochs the batch size $4$ makes $\approx10{,}800$ updates, $16$ makes $\approx2700$, $32$ makes $1360$ and $128$ makes $360$. The improvement of the unnormalized network with smaller batches, and the poor result of batch normalization at $128$ (a selected epoch of $34.7$ of $40$, near the end of the training), can be, at least in part, a matter of the number of steps. The confound is removed by fixing the number of *updates* instead of the number of epochs (the epochs are then proportional to the batch size), or by scaling the learning rate with the batch size (Section 7.6.3), and by repeating the comparison.

# %% [markdown]
# ## C.16 Chapter 16 — Convolutional Networks I: Convolution and Architectures
#
# The manual exercises 16.1 to 16.6 have a numerical check in NumPy (the functions `solution_16_1()` to `solution_16_6()`, which use the functions of Sections 16.3 to 16.6 copied in the next cell). The computational exercises 16.7 to 16.10 train convolutional networks on Fashion-MNIST on `DEVICE`; the numbers quoted in the comments come from one execution on an NVIDIA RTX 4060 Ti, and a re-execution on a GPU changes the last digits (Section 16.12), not the conclusions. The whole section takes about $15$ minutes on that GPU.

# %%
from scipy import signal


def out_size(n, k, p=0, s=1, d=1):
    """Equation (16.3)."""
    return (n + 2 * p - d * (k - 1) - 1) // s + 1


def conv2d_naive(x, W, b, p=0, s=1, d=1, pad_mode="constant"):
    """Equation (16.2) with loops. x: (N, C, H, Wd); W: (O, C, kh, kw); b: (O,)."""
    N, C, H, Wd = x.shape
    O, _, kh, kw = W.shape
    xp = np.pad(x, ((0, 0), (0, 0), (p, p), (p, p)), mode=pad_mode)
    Ho, Wo = out_size(H, kh, p, s, d), out_size(Wd, kw, p, s, d)
    y = np.zeros((N, O, Ho, Wo))
    for n in range(N):
        for o in range(O):
            for i in range(Ho):
                for j in range(Wo):
                    acc = b[o]
                    for c in range(C):
                        for a in range(kh):
                            for bb in range(kw):
                                acc += W[o, c, a, bb] * xp[n, c, s * i + d * a, s * j + d * bb]
                    y[n, o, i, j] = acc
    return y


def im2col(x, kh, kw, p=0, s=1, d=1, pad_mode="constant"):
    """Patches of the padded image as columns: (N, C*kh*kw, Ho*Wo). The order of the rows is (channel, row, column), that of W.reshape(O, -1)."""
    N, C, H, Wd = x.shape
    xp = np.pad(x, ((0, 0), (0, 0), (p, p), (p, p)), mode=pad_mode)
    Ho, Wo = out_size(H, kh, p, s, d), out_size(Wd, kw, p, s, d)
    cols = np.empty((N, C, kh, kw, Ho, Wo), dtype=x.dtype)
    for a in range(kh):
        for bb in range(kw):
            cols[:, :, a, bb] = xp[:, :, a * d: a * d + s * Ho: s, bb * d: bb * d + s * Wo: s]
    return cols.reshape(N, C * kh * kw, Ho * Wo), (Ho, Wo)


def conv2d(x, W, b, p=0, s=1, d=1, pad_mode="constant"):
    """The same convolution as a matrix product."""
    O, C, kh, kw = W.shape
    cols, (Ho, Wo) = im2col(x, kh, kw, p, s, d, pad_mode)
    y = np.matmul(W.reshape(O, -1), cols) + b[None, :, None]
    return y.reshape(x.shape[0], O, Ho, Wo)


def circ_conv(x, W, b):
    """A 'same' convolution with a periodic padding (stride 1, odd filter)."""
    return conv2d(x, W, b, p=(W.shape[-1] - 1) // 2, pad_mode="wrap")


def shift(x, u, v):
    return np.roll(x, (u, v), axis=(-2, -1))


def commutant(H, Wd):
    """Dimension of the matrices commuting with both translations, and the largest violation of (16.5) on a random element of that space."""
    N = H * Wd

    def shift_matrix(u, v):
        P = np.zeros((N, N))
        for i in range(H):
            for j in range(Wd):
                P[((i + u) % H) * Wd + (j + v) % Wd, i * Wd + j] = 1
        return P

    I = np.eye(N)
    M = np.vstack([np.kron(I, P) - np.kron(P.T, I) for P in (shift_matrix(1, 0), shift_matrix(0, 1))])      # vec(PA - AP) = (I x P - P^T x I) vec(A)
    _, sv, Vt = np.linalg.svd(M, full_matrices=True)
    null = Vt[np.sum(sv > 1e-9):]
    A = (np.random.default_rng(0).standard_normal(len(null)) @ null).reshape(N, N, order="F")
    viol = max(abs(A[i * Wd + j, ip * Wd + jp] - A[((i - ip) % H) * Wd + (j - jp) % Wd, 0]) for i in range(H) for j in range(Wd) for ip in range(H) for jp in range(Wd))
    return len(null), viol


def receptive_field(layers):
    """layers: list of (kernel, stride, dilation). Returns [(r_l, j_l)] for l = 1..L, equation (16.6)."""
    r, j, out = 1, 1, []
    for k, s, d in layers:
        r = r + d * (k - 1) * j
        j = j * s
        out.append((r, j))
    return out


def col2im(cols, shape, kh, kw, p=0, s=1, d=1):
    """The adjoint of im2col: sum the patches back to the (unpadded) image positions they were copied from."""
    N, C, H, Wd = shape
    Ho, Wo = out_size(H, kh, p, s, d), out_size(Wd, kw, p, s, d)
    cols = cols.reshape(N, C, kh, kw, Ho, Wo)
    xp = np.zeros((N, C, H + 2 * p, Wd + 2 * p))
    for a in range(kh):
        for bb in range(kw):
            xp[:, :, a * d: a * d + s * Ho: s, bb * d: bb * d + s * Wo: s] += cols[:, :, a, bb]
    return xp[:, :, p:p + H, p:p + Wd]


def conv_forward(x, W, b, p=0, s=1, d=1):
    O, C, kh, kw = W.shape
    cols, (Ho, Wo) = im2col(x, kh, kw, p, s, d)
    y = (np.matmul(W.reshape(O, -1), cols) + b[None, :, None]).reshape(x.shape[0], O, Ho, Wo)
    return y, (x.shape, cols, W, p, s, d)


def conv_backward(G, cache):
    """Equation (16.9): the gradients with respect to the input, the weights and the bias."""
    xshape, cols, W, p, s, d = cache
    O, C, kh, kw = W.shape
    Gm = G.reshape(G.shape[0], O, -1)
    dW = np.einsum("nol,nkl->ok", Gm, cols).reshape(W.shape)
    db = Gm.sum(axis=(0, 2))
    dx = col2im(np.einsum("ok,nol->nkl", W.reshape(O, -1), Gm), xshape, kh, kw, p, s, d)
    return dx, dW, db


def maxpool_forward(x, k=2):
    N, C, H, Wd = x.shape
    Ho, Wo = H // k, Wd // k
    win = x[:, :, :Ho * k, :Wo * k].reshape(N, C, Ho, k, Wo, k).transpose(0, 1, 2, 4, 3, 5).reshape(N, C, Ho, Wo, k * k)
    idx = win.argmax(axis=-1)
    return np.take_along_axis(win, idx[..., None], axis=-1)[..., 0], (x.shape, idx, k)


def maxpool_backward(G, cache):
    xshape, idx, k = cache
    N, C, Ho, Wo = G.shape
    scattered = np.zeros((N, C, Ho, Wo, k * k))
    np.put_along_axis(scattered, idx[..., None], G[..., None], axis=-1)
    dx = np.zeros(xshape)
    dx[:, :, :Ho * k, :Wo * k] = scattered.reshape(N, C, Ho, Wo, k, k).transpose(0, 1, 2, 4, 3, 5).reshape(N, C, Ho * k, Wo * k)
    return dx


def num_grad(f, x, eps=1e-6):
    g = np.zeros_like(x)
    for idx in np.ndindex(*x.shape):
        old = x[idx]
        x[idx] = old + eps; fp = f()
        x[idx] = old - eps; fm = f()
        x[idx] = old
        g[idx] = (fp - fm) / (2 * eps)
    return g

# %% [markdown]
# ### Manual exercises
#
# **Solution 16.1 — Arithmetic of a stack.**
#
# The sizes follow (16.3), $n_\mathrm{out}=\lfloor(n+2p-d(k-1)-1)/s\rfloor+1$. The first convolution keeps $32\times32$ ($p=2$, $k=5$); the pooling gives $16\times16$; the stride-2 convolution gives $\lfloor(16+2-2-1)/2\rfloor+1=8$; the dilated one, with the effective extent $d(k-1)+1=5$ and the padding $2$, keeps $8\times8$. The parameters are $O(Ck^2+1)$ and the multiply–adds $OCk^2H_\mathrm{out}W_\mathrm{out}$:
#
# | layer | output | parameters | multiply–adds | receptive field | jump |
# |---|---|---|---|---|---|
# | $5\times5$, $16$ filters, $p=2$ | $16\times32\times32$ | $16(3\cdot25+1)=1216$ | $16\cdot3\cdot25\cdot1024=1{,}228{,}800$ | $5$ | $1$ |
# | max pooling $2\times2$ | $16\times16\times16$ | $0$ | $0$ | $6$ | $2$ |
# | $3\times3$, $64$ filters, $s=2$, $p=1$ | $64\times8\times8$ | $64(16\cdot9+1)=9280$ | $64\cdot16\cdot9\cdot64=589{,}824$ | $10$ | $4$ |
# | $3\times3$, $64$ filters, $d=2$, $p=2$ | $64\times8\times8$ | $64(64\cdot9+1)=36{,}928$ | $64\cdot64\cdot9\cdot64=2{,}359{,}296$ | $26$ | $4$ |
# | global average and linear | $10$ | $64\cdot10+10=650$ | $640$ | | |
#
# The receptive field is $r_l=r_{l-1}+d_l(k_l-1)j_{l-1}$ and $j_l=j_{l-1}s_l$ (16.6): $5$; the pooling adds $(2-1)\cdot1$ to give $6$ and doubles the jump; the stride-2 convolution adds $(3-1)\cdot2=4$ to give $10$ and the jump becomes $4$; the dilated one adds $2\cdot(3-1)\cdot4=16$ to give $26$. The totals are $48{,}074$ parameters and $4{,}178{,}560$ multiply–adds. The dilated layer is the most expensive in parameters and in multiply–adds ($2.36$ million, $56\%$ of the total) although its receptive field is the largest only because of the dilation, which costs nothing.

# %%
def solution_16_1():
    """Layer arithmetic of a small stack on a 3 x 32 x 32 image: sizes, parameters, multiply-adds, receptive field."""
    layers = [("conv 5x5, 16, pad 2", dict(op="conv", cin=3, cout=16, k=5, s=1, p=2, d=1)),
              ("max pooling 2x2", dict(op="pool", k=2)),
              ("conv 3x3, 64, stride 2, pad 1", dict(op="conv", cin=16, cout=64, k=3, s=2, p=1, d=1)),
              ("conv 3x3, 64, dilation 2, pad 2", dict(op="conv", cin=64, cout=64, k=3, s=1, p=2, d=2))]
    c, h, rows, axis = 3, 32, [], []
    for name, L in layers:
        if L["op"] == "conv":
            ho = out_size(h, L["k"], L["p"], L["s"], L["d"])
            params = L["cout"] * (L["cin"] * L["k"] ** 2 + 1); macs = L["cout"] * L["cin"] * L["k"] ** 2 * ho * ho
            c, h = L["cout"], ho; axis.append((L["k"], L["s"], L["d"]))
        else:
            h //= L["k"]; params = macs = 0; axis.append((L["k"], L["k"], 1))
        rows.append({"layer": name, "output": (c, h, h), "parameters": params, "multiply-adds": macs, "receptive field": receptive_field(axis)[-1][0], "jump": receptive_field(axis)[-1][1]})
    rows.append({"layer": "global average + linear 64 -> 10", "output": (10,), "parameters": 64 * 10 + 10, "multiply-adds": 640, "receptive field": "", "jump": ""})
    print(pd.DataFrame(rows).to_string(index=False))
    print("total parameters:", sum(r["parameters"] for r in rows), "| total multiply-adds:", sum(r["multiply-adds"] for r in rows))


solution_16_1()

# %% [markdown]
# **Solution 16.2 — Dilation.**
#
# (a) A dilated filter with dilation $d$ reads the input at the offsets $d\,a$, $a=0,\dots,k-1$ (equation 16.2). It is therefore the filter of size $d(k-1)+1$ that has the weight $w[a]$ at the position $da$ and zero elsewhere: for $d=2$, $k=3$ the $5\times5$ filter with the nine weights at the even rows and columns. The two layers give the same output (the largest difference is $0$ in the check below).
#
# (b) By (16.6), layer $l$ with the dilation $2^{l-1}$ adds $2\cdot2^{l-1}$ (stride $1$, so $j=1$): $r_L=1+2(1+2+\dots+2^{L-1})=2^{L+1}-1$. The receptive fields after each of the four layers are $3,7,15,31$. Ordinary layers add $2$ each, so $2^L-1$ of them are needed: $15$ for $L=4$.
#
# (c) With $C=32$ and no biases the dilated stack of four layers has $4\cdot9\cdot32^2=36{,}864$ weights, the ordinary stack of $15$ layers $138{,}240$ ($3.75$ times more), and one $31\times31$ convolution $961\cdot32^2=984{,}064$ ($26.7$ times more). The dilated stack gets an exponentially growing field from a linearly growing number of weights, at the price of a sparse sampling of the input.

# %%
def solution_16_2():
    """Dilated convolutions: the kernel with holes, and the receptive field of a stack with dilations 1, 2, 4, 8."""
    rng = np.random.default_rng(0)
    x = rng.standard_normal((2, 3, 20, 20)); W = rng.standard_normal((4, 3, 3, 3)); b = rng.standard_normal(4)
    y1 = conv_forward(x, W, b, p=2, d=2)[0]
    W5 = np.zeros((4, 3, 5, 5)); W5[:, :, ::2, ::2] = W
    y2 = conv_forward(x, W5, b, p=2, d=1)[0]
    print("dilated 3x3 (d=2) equals the 5x5 kernel with zeros between the weights:", np.abs(y1 - y2).max())
    dil = receptive_field([(3, 1, 1), (3, 1, 2), (3, 1, 4), (3, 1, 8)])
    plain = receptive_field([(3, 1, 1)] * 15)
    C = 32
    print("receptive field after each dilated layer:", [r for r, j in dil], "| plain stack of 15 layers:", plain[-1][0])
    print(f"weights without biases, C = {C}: dilated stack of 4 layers {4 * 9 * C * C:,}, plain stack of 15 layers {15 * 9 * C * C:,}, one 31 x 31 convolution {31 * 31 * C * C:,}")


solution_16_2()

# %% [markdown]
# **Solution 16.3 — Two more backward passes.**
#
# (a) The output is $y[i,j]=\frac14\sum_{a,b\in\{0,1\}}x[2i+a,2j+b]$, so that $\partial y[i,j]/\partial x[2i+a,2j+b]=\frac14$ and the gradient is the incoming gradient $G[i,j]$ divided by $4$ and copied to the four pixels of the window: `np.repeat(np.repeat(G, 2, 0), 2, 1) / 4`. No pixel is in two windows, so there is no sum.
#
# (b) A depthwise convolution is $y[c,i,j]=b_c+\sum_{a,b}W[c,a,b]\,x[c,i+a,j+b]$ (with the padding): the channels do not interact, so Proposition 16.7 applies to each channel with $C=O=1$: $\partial J/\partial W[c,a,b]=\sum_{n,i,j}G[n,c,i,j]\,x_\mathrm{pad}[n,c,i+a,j+b]$, $\partial J/\partial b_c=\sum_{n,i,j}G[n,c,i,j]$, and the gradient with respect to the input is the full correlation of $G[n,c]$ with the flipped filter of the channel $c$ (16.8). The weight tensor has the shape $(C,k,k)$ instead of $(O,C,k,k)$.
#
# (c) The check applies `conv_forward` and `conv_backward` to each channel and compares with central differences, as in Section 16.6.

# %%
def solution_16_3():
    """Backward pass of average pooling and of a depthwise convolution, checked against central differences."""
    rng = np.random.default_rng(1)
    def avgpool_f(x, k=2):
        n, c, h, w = x.shape
        return x.reshape(n, c, h // k, k, w // k, k).mean(axis=(3, 5))
    def avgpool_b(G, k=2):
        return np.repeat(np.repeat(G, k, axis=2), k, axis=3) / k ** 2
    def dw_f(x, W, b, p=1):
        return np.concatenate([conv_forward(x[:, c:c + 1], W[c:c + 1, None], b[c:c + 1], p=p)[0] for c in range(x.shape[1])], axis=1)
    def dw_b(x, W, b, G, p=1):
        gx, gW, gb = [], [], []
        for c in range(x.shape[1]):
            _, cache = conv_forward(x[:, c:c + 1], W[c:c + 1, None], b[c:c + 1], p=p)
            a, bb, cc = conv_backward(G[:, c:c + 1], cache)
            gx.append(a); gW.append(bb[:, 0]); gb.append(cc)
        return np.concatenate(gx, axis=1), np.concatenate(gW, axis=0), np.concatenate(gb)
    x = rng.standard_normal((2, 3, 6, 6)); W = rng.standard_normal((3, 3, 3)); b = rng.standard_normal(3)
    R = rng.standard_normal((2, 3, 3, 3)); R2 = rng.standard_normal((2, 3, 6, 6))
    gx = avgpool_b(R)
    print("average pooling, gradient with respect to the input:", np.abs(gx - num_grad(lambda: (avgpool_f(x) * R).sum(), x)).max())
    gx, gW, gb = dw_b(x, W, b, R2)
    f = lambda: (dw_f(x, W, b) * R2).sum()
    print("depthwise convolution, errors of the gradients (input, weights, biases):", np.abs(gx - num_grad(f, x)).max(), np.abs(gW - num_grad(f, W)).max(), np.abs(gb - num_grad(f, b)).max())
    print("shapes of the weight tensor: depthwise", W.shape, "| standard convolution with 3 input and 3 output channels would have", (3, 3, 3, 3))


solution_16_3()

# %% [markdown]
# The error of the average pooling is $2\times10^{-10}$ and those of the depthwise convolution are $7\times10^{-9}$ (input), $1\times10^{-8}$ (weights) and $3\times10^{-9}$ (bias), which is the accuracy of the central differences of Section 16.6.
#
# **Solution 16.4 — Commuting with translations and with the mirror image.**
#
# (a) The circular convolution with the kernel $a$ is $\mathbf{A}=\sum_{m,n}a[m,n]\,\mathbf{S}_1^m\mathbf{S}_2^n$. The mirror image $\mathbf{M}$ commutes with the vertical translation, $\mathbf{M}\mathbf{S}_1\mathbf{M}^{-1}=\mathbf{S}_1$, and reverses the horizontal one, $\mathbf{M}\mathbf{S}_2\mathbf{M}^{-1}=\mathbf{S}_2^{-1}$. Therefore $\mathbf{M}\mathbf{A}\mathbf{M}^{-1}=\sum a[m,n]\,\mathbf{S}_1^m\mathbf{S}_2^{-n}$ is the circular convolution with the kernel $\tilde a[m,n]=a[m,-n\bmod W]$. A circular convolution is determined by its kernel ($\mathbf{A}\mathbf{e}_{0,0}=a$, Theorem 16.5), so $\mathbf{A}$ commutes with $\mathbf{M}$ if and only if $\tilde a=a$.
#
# (b) The commutant of the translations and of $\mathbf{M}$ is therefore the set of the circular convolutions with a kernel that is symmetric in the columns. In each of the $H$ rows the columns $j$ and $-j\bmod W$ are tied, which leaves $\lfloor W/2\rfloor+1$ free values (the columns $j=0,\dots,\lfloor W/2\rfloor$): the dimension is $H(\lfloor W/2\rfloor+1)$, for $H=W=6$ equal to $24$, against $36$ for the translations alone. The check below finds $24$ as the rank deficiency of the constraints, that the circulant matrix of a generic kernel does not commute with $\mathbf{M}$, and that that of a symmetric kernel does.
#
# (c) For a convolutional layer, the layer $\mathbf{x}\mapsto\mathbf{x}\star\mathbf{w}$ with an odd filter and the same padding satisfies $(\mathbf{M}\mathbf{x})\star\mathbf{w}=\mathbf{M}(\mathbf{x}\star\tilde{\mathbf{w}})$, with the mirrored filter $\tilde{\mathbf{w}}$. The layer treats an image and its mirror image alike if and only if $\mathbf{w}=\tilde{\mathbf{w}}$: for a $3\times3$ filter $w[a,0]=w[a,2]$, which leaves $3\cdot2=6$ free weights instead of $9$. The filters that the network of Figure 16.4 learned are not of this form, because nothing in the training asks for it, and the mirror augmentation of Section 16.11 teaches the network the symmetry approximately, from the data, instead of building it in.

# %%
def solution_16_4():
    """Dimension of the space of linear maps that commute with all periodic translations, and with the mirror too."""
    for H, Wd in [(3, 3), (4, 4), (3, 4), (5, 5)]:
        dim, viol = commutant(H, Wd)
        print(f"{H} x {Wd} images: dimension of the commutant {dim} (= H W = {H * Wd}); all linear maps: {(H * Wd) ** 2}; violation of (16.5): {viol:.1e}")
    n = 6
    rng = np.random.default_rng(0)
    def circulant(a):
        return np.array([[a[(i - k) % n, (j - l) % n] for k in range(n) for l in range(n)] for i in range(n) for j in range(n)])
    M = np.array([[1.0 if (k == i and l == (-j) % n) else 0.0 for k in range(n) for l in range(n)] for i in range(n) for j in range(n)])
    a = rng.standard_normal((n, n)); a_sym = (a + a[:, (-np.arange(n)) % n]) / 2
    print(f"n = {n}: circulant of a generic kernel commutes with the mirror: {np.allclose(circulant(a) @ M, M @ circulant(a))}; of a mirror-symmetric kernel: {np.allclose(circulant(a_sym) @ M, M @ circulant(a_sym))}")
    cons = []
    for i in range(n):
        for j in range(n):
            e = np.zeros((n, n)); e[i, j] = 1; e[i, (-j) % n] -= 1
            cons.append(e.ravel())
    print(f"dimension of the mirror-symmetric kernels: {n * n - np.linalg.matrix_rank(np.array(cons))} (= n (n // 2 + 1) = {n * (n // 2 + 1)})")


solution_16_4()

# %% [markdown]
# **Solution 16.5 — A bias before a batch normalization.**
#
# (a) Let $z$ be the output of the convolution without the bias. With the bias, the channel $o$ is $z+b_o$ at every position; its mean over the batch and the positions is $\mu+b_o$ and its variance is that of $z$. The normalized value $(z+b_o-\mu-b_o)/\sqrt{\sigma^2+\varepsilon}$ does not depend on $b_o$, and neither does the output of the layer. The loss is therefore a function of the network that does not depend on $\mathbf{b}$, and its gradient with respect to $\mathbf{b}$ is exactly zero (the backward pass of the batch normalization removes the mean of the incoming gradient, and the gradient of a bias is the sum over the positions). In the check, the outputs with a bias of standard deviation $3$ and with no bias differ by $2\times10^{-15}$, and a central difference of the loss with respect to the bias is $2\times10^{-8}$, the accuracy of the central differences.
#
# (b) The four convolutions of the reference network of Section 16.8.3 have $32$, $32$, $64$ and $64$ filters, so that $32+32+64+64=192$ of the $66{,}026$ parameters are redundant ($0.3\%$). `nn.Conv2d(..., bias=False)` removes them, as the convolutions of ResNet do.
#
# (c) Yes, once the running mean has converged. The running mean is an average of the batch means of $z+b_o$, so that it contains the bias and the evaluation also subtracts it. (During the first iterations the running mean is still near its initial value $0$ and the bias is not yet cancelled.)

# %%
def solution_16_5():
    """A bias before batch normalization is redundant."""
    rng = np.random.default_rng(2)
    x = rng.standard_normal((16, 3, 8, 8)); W = rng.standard_normal((5, 3, 3, 3)); b = rng.standard_normal(5) * 3
    def bn(z, gamma, beta, eps=1e-5):
        m = z.mean(axis=(0, 2, 3), keepdims=True); v = z.var(axis=(0, 2, 3), keepdims=True)
        return gamma[None, :, None, None] * (z - m) / np.sqrt(v + eps) + beta[None, :, None, None]
    gamma, beta = rng.standard_normal(5), rng.standard_normal(5)
    out_b = bn(conv_forward(x, W, b, p=1)[0], gamma, beta)
    out_0 = bn(conv_forward(x, W, np.zeros(5), p=1)[0], gamma, beta)
    print("largest difference of the outputs with and without the bias:", np.abs(out_b - out_0).max())
    R = rng.standard_normal(out_b.shape)
    g = num_grad(lambda: (bn(conv_forward(x, W, b, p=1)[0], gamma, beta) * R).sum(), b)
    print("gradient with respect to the bias (central differences):", np.abs(g).max())
    print("redundant parameters of the reference network of Section 16.8.3 (4 convolutions with 32, 32, 64, 64 filters):", 32 + 32 + 64 + 64)


solution_16_5()

# %% [markdown]
# **Solution 16.6 — Convolutions that are dense layers.**
#
# (a) With $k_h=k_w=1$ and no padding, (16.2) reads $y[o,i,j]=b_o+\sum_cW[o,c,0,0]\,x[c,i,j]$: at every position $(i,j)$ the vector of the $C$ channels is multiplied by the same $O\times C$ matrix $\mathbf{W}[:,:,0,0]$ and the same bias is added. It is a dense layer shared by all the positions. In the check the two computations differ by $9\times10^{-16}$.
#
# (b) If the filter has the size $H\times W$ of the image and there is no padding, the output has the single position $(0,0)$ and $y[o]=b_o+\sum_{c,a,b}W[o,c,a,b]\,x[c,a,b]$, the dense layer with the matrix $\mathbf{W}$ reshaped to $O\times CHW$ (difference $1\times10^{-14}$ in the check). A "fully convolutional" network is one where the dense layers have been written in this form, so that the network can be applied to a larger image and produce a map of outputs.
#
# (c) The $1\times1$ convolution from $5$ to $7$ channels has $7(5+1)=42$ parameters, whatever the size of the image; the dense layer from the $5\cdot6\cdot6=180$ values to $7$ outputs has $7(180+1)=1267$, and the number grows with the image.

# %%
def solution_16_6():
    """A 1x1 convolution is a dense layer shared by all positions; a convolution whose kernel is the size of the image is a dense layer."""
    rng = np.random.default_rng(3)
    x = rng.standard_normal((4, 5, 6, 6)); W = rng.standard_normal((7, 5, 1, 1)); b = rng.standard_normal(7)
    y = conv_forward(x, W, b)[0]
    z = np.einsum("nchw,oc->nohw", x, W[:, :, 0, 0]) + b[None, :, None, None]
    print("1x1 convolution against a dense layer applied at every position:", np.abs(y - z).max())
    Wf = rng.standard_normal((10, 5, 6, 6)); bf = rng.standard_normal(10)
    yf = conv_forward(x, Wf, bf)[0]
    zf = x.reshape(4, -1) @ Wf.reshape(10, -1).T + bf
    print("convolution with a 6x6 kernel on a 6x6 image against a dense layer on the flattened image:", yf.shape, np.abs(yf.reshape(4, 10) - zf).max())
    print("parameters: 1x1 convolution 5 -> 7:", 7 * (5 + 1), "| dense layer on the 5 x 6 x 6 = 180 inputs to 7 outputs:", 7 * (180 + 1))


solution_16_6()

# %% [markdown]
# ### Computational exercises
#
# The next cell has the setup, the functions of Sections 16.7 to 16.11 that the solutions use (the list of layers, `fit`, `run_seeds`, the subsets, the translation and the augmentation) and the Fashion-MNIST data, loaded from the folder of the chapter if it was already downloaded.

# %%
import copy
import math
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import train_test_split

try:
    import torchvision
except ImportError:
    torchvision = None

if torch.cuda.is_available():
    DEVICE = torch.device("cuda")
elif getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
else:
    DEVICE = torch.device("cpu")
CPU = torch.device("cpu")
print("DEVICE:", DEVICE, "|", torch.cuda.get_device_name(0) if DEVICE.type == "cuda" else "no GPU used")
_ = torch.manual_seed(SEED)


class Normalize(nn.Module):
    """Standardizes the input with fixed statistics (they are part of the model, so that the data stay in [0, 1])."""
    def __init__(self, mean, std):
        super().__init__()
        self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32).view(1, -1, 1, 1))
        self.register_buffer("std", torch.tensor(std, dtype=torch.float32).view(1, -1, 1, 1))

    def forward(self, x):
        return (x - self.mean) / self.std


def cnn_spec(widths=(32, 64), per_block=2, k=3, norm=True, down="max", head="gap", depthwise=False, size=28, in_ch=1, n_classes=10, stats=None):
    """List of layers of a CNN: blocks of `per_block` convolutions, each followed by BN (optional) and ReLU, then a downsampling; then a head.
    down: 'max' or 'avg' (2x2 pooling) or 'stride' (the last convolution of each block has stride 2); head: 'gap' (global average pooling) or 'flatten'.
    depthwise=True replaces every convolution but the first by a depthwise k x k convolution followed by a 1 x 1 convolution (Proposition 16.8)."""
    spec, c, s = [], in_ch, size
    if stats is not None:
        spec.append({"op": "normalize", "mean": stats[0], "std": stats[1]})
    for w in widths:
        for i in range(per_block):
            stride = 2 if (down == "stride" and i == per_block - 1) else 1
            if depthwise and c != in_ch:
                spec.append({"op": "conv", "cin": c, "cout": c, "k": k, "stride": stride, "pad": k // 2, "groups": c})
                spec.append({"op": "conv", "cin": c, "cout": w, "k": 1, "stride": 1, "pad": 0, "groups": 1})
            else:
                spec.append({"op": "conv", "cin": c, "cout": w, "k": k, "stride": stride, "pad": k // 2, "groups": 1})
            if stride == 2:
                s = out_size(s, k, k // 2, 2)
            if norm:
                spec.append({"op": "bn", "c": w})
            spec.append({"op": "relu"})
            c = w
        if down in ("max", "avg"):
            spec.append({"op": down + "pool", "k": 2})
            s //= 2
    if head == "gap":
        spec += [{"op": "gap"}, {"op": "flatten"}, {"op": "linear", "nin": c, "nout": n_classes}]
    else:
        spec += [{"op": "flatten"}, {"op": "linear", "nin": c * s * s, "nout": n_classes}]
    return spec


def analyze(spec, c=1, h=28, w=28):
    """Output shape, parameters and multiply-adds of every layer (equations 16.3 and 16.4), and the receptive field and jump of the convolutional part."""
    rows, axis = [], []
    for L in spec:
        op, p, macs = L["op"], 0, 0
        if op == "conv":
            ho, wo = out_size(h, L["k"], L["pad"], L["stride"]), out_size(w, L["k"], L["pad"], L["stride"])
            p = L["cout"] * (L["cin"] // L["groups"] * L["k"] ** 2 + 1)
            macs = L["cout"] * (L["cin"] // L["groups"]) * L["k"] ** 2 * ho * wo
            c, h, w = L["cout"], ho, wo
            axis.append((L["k"], L["stride"], 1))
        elif op in ("maxpool", "avgpool"):
            h, w = h // L["k"], w // L["k"]
            axis.append((L["k"], L["k"], 1))
        elif op == "bn":
            p = 2 * L["c"]
        elif op == "gap":
            h, w = 1, 1
        elif op == "flatten":
            c, h, w = c * h * w, 1, 1
        elif op == "linear":
            p, macs, c = L["nin"] * L["nout"] + L["nout"], L["nin"] * L["nout"], L["nout"]
        rows.append({"op": op, "output": (c, h, w), "params": p, "macs": macs})
    rf = receptive_field(axis)[-1] if axis else (1, 1)
    return rows, {"params": sum(r["params"] for r in rows), "macs": sum(r["macs"] for r in rows), "receptive field": rf[0], "jump": rf[1], "output": rows[-1]["output"]}


def build_cnn(spec, seed=0):
    """The PyTorch model of a list of layers, with He initialization and zero biases (Chapter 15)."""
    torch.manual_seed(seed)
    mods = []
    for L in spec:
        op = L["op"]
        if op == "normalize":
            mods.append(Normalize(L["mean"], L["std"]))
        elif op == "conv":
            mods.append(nn.Conv2d(L["cin"], L["cout"], L["k"], stride=L["stride"], padding=L["pad"], groups=L["groups"]))
        elif op == "bn":
            mods.append(nn.BatchNorm2d(L["c"]))
        elif op == "relu":
            mods.append(nn.ReLU())
        elif op == "maxpool":
            mods.append(nn.MaxPool2d(L["k"]))
        elif op == "avgpool":
            mods.append(nn.AvgPool2d(L["k"]))
        elif op == "gap":
            mods.append(nn.AdaptiveAvgPool2d(1))
        elif op == "flatten":
            mods.append(nn.Flatten())
        elif op == "linear":
            mods.append(nn.Linear(L["nin"], L["nout"]))
    net = nn.Sequential(*mods)
    for m in net.modules():
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
            nn.init.zeros_(m.bias)
    return net


def sync(device=None):
    d = device or DEVICE
    if d.type == "cuda":
        torch.cuda.synchronize()
    elif d.type == "mps":
        torch.mps.synchronize()


@torch.no_grad()
def evaluate(model, X, y, bs=2000):
    model.eval()
    loss, correct = 0.0, 0
    for i in range(0, len(X), bs):
        out = model(X[i:i + bs])
        loss += F.cross_entropy(out, y[i:i + bs], reduction="sum").item()
        correct += (out.argmax(1) == y[i:i + bs]).sum().item()
    return loss / len(X), correct / len(X)


def fit(model, data, epochs, lr=1e-3, batch=128, seed=0, weight_decay=0.0, augment=None, sched=None, device=None):
    """AdamW on mini-batches. The epoch with the smallest validation loss is kept and the test set is evaluated once, at that epoch.
    `data` = {"train": (X, y), "val": (X, y), "test": (X, y)} with tensors in the layout (N, C, H, W); `augment(xb)` transforms a training batch."""
    device = device or DEVICE
    model.to(device)
    (Xtr, ytr), (Xva, yva), (Xte, yte) = (tuple(t.to(device) for t in data[k]) for k in ("train", "val", "test"))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    g = torch.Generator().manual_seed(seed)
    hist = {"train_loss": [], "val_loss": [], "val_acc": [], "seconds": []}
    best_val, best_ep, best_state, step = np.inf, 0, None, 0
    for ep in range(1, epochs + 1):
        sync(device)
        t0 = time.perf_counter()
        model.train()
        perm = torch.randperm(len(Xtr), generator=g).to(device)
        total, seen = torch.zeros((), device=device), 0
        for i in range(0, len(perm), batch):
            idx = perm[i:i + batch]
            if len(idx) < 2:                      # a batch of one example would make a batch-normalization layer fail
                continue
            xb = Xtr[idx]
            if augment is not None:
                xb = augment(xb)
            if sched is not None:
                sched(opt, step)
            loss = F.cross_entropy(model(xb), ytr[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += loss.detach() * len(idx)
            seen += len(idx); step += 1
        sync(device)
        hist["seconds"].append(time.perf_counter() - t0)
        hist["train_loss"].append(total.item() / seen)
        vl, va = evaluate(model, Xva, yva)
        hist["val_loss"].append(vl); hist["val_acc"].append(va)
        if vl < best_val:
            best_val, best_ep, best_state = vl, ep, copy.deepcopy(model.state_dict())
        if not np.isfinite(hist["train_loss"][-1]):
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    tl, ta = evaluate(model, Xte, yte)
    m = min(len(Xtr), 10000)
    return {"model": model, "hist": hist, "best_epoch": best_ep, "val_loss": best_val, "val_acc": hist["val_acc"][max(best_ep, 1) - 1], "test_acc": ta, "test_loss": tl,
            "train_acc": evaluate(model, Xtr[:m], ytr[:m])[1], "seconds_per_epoch": float(np.mean(hist["seconds"])), "params": sum(p.numel() for p in model.parameters())}


def run_seeds(build, data, seeds=(0, 1, 2), **kw):
    """build(seed) returns a freshly initialized model; the seed also fixes the order of the mini-batches."""
    return [fit(build(s), data, seed=s, **kw) for s in seeds]


def table_row(name, res):
    t = np.array([r["test_acc"] for r in res])
    return {"model": name, "parameters": res[0]["params"], "val loss": np.mean([r["val_loss"] for r in res]), "train acc": np.mean([r["train_acc"] for r in res]),
            "test acc": t.mean(), "sd": t.std(), "selected epoch": np.mean([r["best_epoch"] for r in res]), "s/epoch": np.mean([r["seconds_per_epoch"] for r in res])}


def load_fashion(root="../chapters/data"):
    if torchvision is None:
        raise RuntimeError("torchvision is needed for Fashion-MNIST: see Section 16.1.1")
    tr = torchvision.datasets.FashionMNIST(root, train=True, download=True)
    te = torchvision.datasets.FashionMNIST(root, train=False, download=True)
    return tr.data.numpy(), tr.targets.numpy(), te.data.numpy(), te.targets.numpy()


def img_tensors(X, y):
    return torch.tensor(X, dtype=torch.float32, device=DEVICE).unsqueeze(1) / 255.0, torch.tensor(y, dtype=torch.long, device=DEVICE)


def subset_idx(n, seed=SEED, total=55000):
    return torch.randperm(total, generator=torch.Generator().manual_seed(seed))[:n]


def subset(data, n):
    if n >= len(data["train"][1]):
        return data
    idx = subset_idx(n).to(DEVICE)
    return {"train": (data["train"][0][idx], data["train"][1][idx]), "val": data["val"], "test": data["test"]}


def epochs_for(n, target_updates=3000, batch=128):
    return int(np.clip(round(target_updates / math.ceil(n / batch)), 20, 200))


def translate(x, dx, dy=0):
    """Shift images by dx columns to the right and dy rows down, filling with zeros (the black background)."""
    out = torch.zeros_like(x)
    H, W = x.shape[-2:]
    out[..., max(dy, 0):H + min(dy, 0), max(dx, 0):W + min(dx, 0)] = x[..., max(-dy, 0):H - max(dy, 0), max(-dx, 0):W - max(dx, 0)]
    return out


def affine_shift(x, dx, dy=None, flip=None):
    """Shift each image of the batch by dx[i] pixels (positive: the content moves left) and dy[i] pixels, and mirror it horizontally where flip[i] is True."""
    n, _, H, W = x.shape
    theta = torch.zeros(n, 2, 3, device=x.device, dtype=x.dtype)
    theta[:, 0, 0] = 1.0 if flip is None else 1.0 - 2.0 * flip.to(x.dtype)
    theta[:, 1, 1] = 1.0
    theta[:, 0, 2] = dx.to(x.dtype) * 2.0 / W
    if dy is not None:
        theta[:, 1, 2] = dy.to(x.dtype) * 2.0 / H
    grid = F.affine_grid(theta, tuple(x.shape), align_corners=False)
    return F.grid_sample(x, grid, mode="nearest", padding_mode="zeros", align_corners=False)


def make_augment(max_shift=2, flip=False):
    def augment(x):
        n = len(x)
        dx = torch.randint(-max_shift, max_shift + 1, (n,), device=x.device)
        dy = torch.randint(-max_shift, max_shift + 1, (n,), device=x.device)
        fl = torch.rand(n, device=x.device) < 0.5 if flip else None
        return affine_shift(x, dx, dy, fl)
    return augment


CLASSES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat", "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]
Xf_all, yf_all, Xf_te, yf_te = load_fashion()
idx_tr, idx_va = train_test_split(np.arange(len(yf_all)), test_size=5000, random_state=SEED, stratify=yf_all)
FM = {"train": img_tensors(Xf_all[idx_tr], yf_all[idx_tr]), "val": img_tensors(Xf_all[idx_va], yf_all[idx_va]), "test": img_tensors(Xf_te, yf_te)}
FM_STATS = ([float(FM["train"][0].mean())], [float(FM["train"][0].std())])
REF_SPEC = cnn_spec(widths=(32, 64), per_block=2, k=3, norm=True, down="max", head="gap", size=28, stats=FM_STATS)
ABL_BASE = dict(widths=(32, 64), per_block=2, k=3, norm=True, down="max", head="gap", depthwise=False, size=28, stats=FM_STATS)
print("Fashion-MNIST:", {k: tuple(v[0].shape) for k, v in FM.items()}, "| pixel statistics", FM_STATS)

# %% [markdown]
# **Solution 16.7 — Test-time augmentation.**

# %%
def predict_proba(model, X, views, bs=2000):
    model.eval()
    total = 0
    with torch.no_grad():
        for v in views:
            total = total + torch.cat([F.softmax(model(v(X[i:i + bs])), dim=1) for i in range(0, len(X), bs)])
    return total / len(views)


def solution_16_7():
    """Test-time augmentation: average the predicted probabilities over the original, the mirrored and the shifted test image."""
    n = 20000
    d = subset(FM, n)
    res = run_seeds(lambda s: build_cnn(REF_SPEC, s), d, seeds=(0, 1, 2), epochs=2 * epochs_for(n), lr=1e-3, batch=128, augment=make_augment(2, flip=True))
    Xte, yte = FM["test"]
    ident, mirror = (lambda x: x), (lambda x: torch.flip(x, dims=[-1]))
    shifts = [lambda x, a=a, b=b: translate(x, a, b) for a, b in [(1, 0), (-1, 0), (0, 1), (0, -1)]]
    views = {"single view": [ident], "mirror image only": [mirror], "original + mirror": [ident, mirror], "original + 4 shifts of 1 px": [ident] + shifts, "original + mirror + 4 shifts": [ident, mirror] + shifts}
    rows = []
    for name, vs in views.items():
        acc = np.array([(predict_proba(r["model"], Xte, vs).argmax(dim=1) == yte).float().mean().item() for r in res])
        rows.append({"views": name, "test accuracy": acc.mean(), "sd": acc.std()})
    print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:.4f}"))


solution_16_7()

# %% [markdown]
# A model trained with mirror images does not distinguish them: the mirror image alone has $0.8967$ against $0.8973$ for the original. Averaging the probabilities over the original and its mirror image gives $0.8999$ ($+0.0026$), over the original and four shifts of one pixel $0.9009$ ($+0.0036$), and over all six versions $0.9015$ ($+0.0042$), about four images per thousand, at the price of two to six forward passes for each image. The standard deviations of the column ($0.001$ to $0.0035$) are the spread of the *level* across the three models; the three models are the same in every row, and we did not print the gain of each, so that the table cannot say how stable the gain is from model to model. The first row reproduces, to four digits, the row of $20{,}000$ images with shifts and mirror images of Section 16.11 ($0.8973\pm0.0034$).
#
# **Solution 16.8 — Batch normalization and the learning rate.**

# %%
def solution_16_8():
    """Batch normalization and the learning rate: validation loss and test accuracy of the reference network, with and without BN."""
    d = subset(FM, 20000)
    rows = []
    for norm in (True, False):
        spec = cnn_spec(**{**ABL_BASE, "norm": norm})
        for lr in (1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2):
            res = run_seeds(lambda s: build_cnn(spec, s), d, seeds=(0, 1, 2), epochs=10, lr=lr, batch=128)
            rows.append({"batch normalization": norm, "learning rate": lr, "val loss": np.mean([r["val_loss"] for r in res]), "test acc": np.mean([r["test_acc"] for r in res]),
                         "sd": np.std([r["test_acc"] for r in res]), "diverged runs": sum(not np.isfinite(r["hist"]["train_loss"][-1]) for r in res)})
    print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:.4g}"))


solution_16_8()

# %% [markdown]
# With batch normalization all six rates train: the test accuracy rises from $0.817$ at $10^{-4}$ to $0.883$ at $3\cdot10^{-3}$ and $0.886$ at $3\cdot10^{-2}$, and the validation loss from $0.551$ to $0.279$; it is still falling at the largest rate, so that the grid does not locate the best one. Without it, the useful rates are $10^{-3}$ and $3\cdot10^{-3}$ ($0.867$ and $0.888$, with the best validation loss of that family, $0.2805$, at the second); at $10^{-2}$ the runs are unstable ($0.820\pm0.045$, validation loss $0.442$), and at $3\cdot10^{-2}$ they all fail: the accuracy is $0.1000$ and the validation loss $2.303=\ln10$, a network that predicts the same distribution for every image. The column "diverged runs" is $0$ in the whole table, because the criterion is a non-finite training loss: **a run that has failed need not produce a `nan`**, and the loss at $\ln K$ is the symptom (Section 15.8.1).
#
# At the rates that work for both, the best accuracies are equal within their standard deviations ($0.8859\pm0.0007$ with batch normalization at $3\cdot10^{-2}$, $0.8878\pm0.0008$ without it at $3\cdot10^{-3}$), and the validation losses too ($0.279$ and $0.281$). Batch normalization is better at the small rates ($0.817$ against $0.782$ at $10^{-4}$, $0.855$ against $0.818$ at $3\cdot10^{-4}$), where a network that is trained for $10$ epochs is far from its minimum. What it changes is the **width of the usable range**: the rates within two points of the best accuracy of the family are $10^{-3}$ to $3\cdot10^{-2}$, a factor of $30$, with batch normalization, and $3\cdot10^{-3}$ alone without it ($10^{-3}$ is just outside). It lowers the cost of a wrong guess of the learning rate; it does not raise the accuracy that one reaches with the right one.
#
# **Solution 16.9 — A transformation that changes the label.**

# %%
def solution_16_9():
    """A transformation that changes the label: vertical flips as an augmentation of Fashion-MNIST."""
    n = 20000
    d = subset(FM, n)
    vflip = lambda x: torch.where(torch.rand(len(x), 1, 1, 1, device=x.device) < 0.5, torch.flip(x, dims=[-2]), x)
    Xte, yte = FM["test"]
    out = {}
    for name, aug in [("none", None), ("vertical flips", vflip)]:
        res = run_seeds(lambda s: build_cnn(REF_SPEC, s), d, seeds=(0, 1, 2), epochs=2 * epochs_for(n), lr=1e-3, batch=128, augment=aug)
        per_class = np.zeros(10)
        for r in res:
            r["model"].eval()
            with torch.no_grad():
                pred = torch.cat([r["model"](Xte[i:i + 2000]).argmax(1) for i in range(0, len(Xte), 2000)])
            per_class += np.array([(pred[yte == c] == c).float().mean().item() for c in range(10)]) / len(res)
        out[name] = (np.mean([r["test_acc"] for r in res]), np.std([r["test_acc"] for r in res]), per_class)
        print(f"{name}: test accuracy {out[name][0]:.4f} +- {out[name][1]:.4f}")
    print(pd.DataFrame({"class": CLASSES, "none": out["none"][2], "vertical flips": out["vertical flips"][2], "difference": out["vertical flips"][2] - out["none"][2]}).to_string(index=False, float_format=lambda v: f"{v:.3f}"))


solution_16_9()

# %% [markdown]
# The prediction is not obvious: an upside-down trouser is still a trouser, and many items are recognizable upside down. The overall test accuracy goes from $0.8945\pm0.0039$ to $0.8897\pm0.0059$, a loss of half a point, within the spread of the seeds: **the number that one would look at does not flag the transformation**. The classes do not move together. Coat loses $7.8$ points ($0.883$ to $0.806$), Dress $2.6$, T-shirt/top $2.4$ and Ankle boot $2.3$, while Shirt *gains* $9.8$ ($0.652$ to $0.750$), Sneaker $1.0$, Pullover $0.4$ and Sandal $0.3$; Trouser and Bag are nearly unchanged. The two largest changes have opposite signs and similar sizes, in two classes of the cluster of garments with sleeves, which suggests that the flips moved the boundary between neighboring classes (a plausible reading: the position of the collar and of the hem is information that distinguishes them, and the augmentation removes it) and not that they made the model worse everywhere; the confusion matrices, which we did not compute, would settle it. Each class has $1000$ test images, so that the accuracy of a class has a standard error of about $0.01$ for one model, and only the two largest changes are clearly beyond it. Whether a transformation keeps the label is a fact about the task and it is checked by the quantity that the task cares about, here the accuracy of each class.
#
# **Solution 16.10 — The width of the network.**

# %%
def solution_16_10():
    """Width of the network: parameters against test error."""
    d = subset(FM, 20000)
    rows = []
    for widths in [(8, 16), (16, 32), (32, 64), (64, 128), (128, 256)]:
        spec = cnn_spec(**{**ABL_BASE, "widths": widths})
        res = run_seeds(lambda s: build_cnn(spec, s), d, seeds=(0, 1, 2), epochs=20, lr=1e-3, batch=128)
        rows.append({"widths": widths, "parameters": res[0]["params"], "val loss": np.mean([r["val_loss"] for r in res]), "train acc": np.mean([r["train_acc"] for r in res]),
                     "test acc": np.mean([r["test_acc"] for r in res]), "sd": np.std([r["test_acc"] for r in res]), "s/epoch": np.mean([r["seconds_per_epoch"] for r in res])})
    t = pd.DataFrame(rows)
    print(t.to_string(index=False, float_format=lambda v: f"{v:,.4f}" if abs(v) < 10 else f"{v:,.0f}"))
    slope = np.polyfit(np.log(t["parameters"]), np.log(1 - t["test acc"]), 1)[0]
    print(f"slope of log(test error) against log(parameters): {slope:.3f}")


solution_16_10()

# %% [markdown]
# From $4418$ to $1{,}038{,}218$ parameters ($235$ times more) the test accuracy rises from $0.8544$ to $0.8963$, $4.2$ points. The path is not monotone: the width $(64,128)$ has $0.8825$ against $0.8847$ for $(32,64)$, a difference far inside the standard deviation of the first ($0.0086$). The training accuracy rises at every step ($0.866$, $0.900$, $0.920$, $0.924$, $0.949$), so that the difference between the training and the test accuracy grows, from $0.012$ for the narrowest network to $0.053$ for the widest: a larger network fits the training set better, and generalizes a little better, with diminishing returns. The slope of $\log(\text{test error})$ against $\log(\text{parameters})$ is $-0.053$, with $R^2=0.86$ and residuals within $5\%$ of the error, so that the line describes the five points reasonably and no more: it says that at this budget a hundredfold increase in the parameters divides the error by about $1.3$, and that halving it would take some $5\times10^5$ times more parameters, an extrapolation that nothing here supports. The time per epoch is nearly flat for the two narrowest networks ($0.31$ and $0.33$ s, for $3.8$ times more parameters), which is the fixed cost of every step on a GPU, and then grows like the multiply–adds ($0.57$, $1.47$, $3.99$ s).
