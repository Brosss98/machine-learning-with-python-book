# %% [markdown]
# # Chapter 13 — Dimensionality Reduction: SVD, PCA and Kernel PCA
#
# *Chapter 12 searched for groups. This chapter searches for **coordinates**: a short list of numbers $\mathbf{z}=g(\mathbf{x})\in\mathbb{R}^k$, with $k$ much smaller than the number $p$ of features, that keeps what matters of $\mathbf{x}\in\mathbb{R}^p$. We start from the singular value decomposition, the tool that already explained least squares and ridge regression in Chapter 6; we derive principal component analysis from it in two different ways, learn how to choose $k$, and see what the components can and cannot do for compression, denoising and prediction; we finish with the computation of the decomposition at scale and with its nonlinear extension through the Gram matrices of Chapter 9.*
#
# ## 13.1 Learning objectives
#
# Two facts of the previous chapters point at this topic. In Section 4.7.3 the accuracy of $5$-NN on Digits was almost unchanged when the $64$ pixels were replaced by $20$ principal components, and in Section 12.6.3 the slope of the rate–distortion curve gave an effective dimension of about $6$ for the same data: the images do not fill the space of pixels. A representation with fewer numbers is cheaper to store, to plot and to feed to a method that suffers from the curse of dimensionality, and it can remove part of the noise, but it throws information away, and the question of this chapter is *which* information is thrown away, and at what price.
#
# After working through the chapter you will be able to:
#
# 1. state and prove the **singular value decomposition** (SVD), read its geometry, relate it to the eigendecompositions of $\mathbf{X}^\top\mathbf{X}$ and $\mathbf{X}\mathbf{X}^\top$, and explain why $\mathbf{X}^\top\mathbf{X}$ should not be formed to compute it;
# 2. prove the **Eckart–Young–Mirsky theorem** (the best rank-$k$ approximation of a matrix is the truncated SVD) with the help of Ky Fan's maximum principle, and use it to compress a photograph;
# 3. derive **principal component analysis** (PCA) as the subspace of maximum variance and as the subspace of minimum reconstruction error, prove that the two coincide, compute it with the SVD of the centered data, and interpret scores, loadings and explained variance, with the effect of centering and scaling;
# 4. write the **probabilistic PCA** model, show that PCA is its maximum likelihood solution, and use the **Marchenko–Pastur** law and the spiked model to understand why the eigenvalues of pure noise are spread out and when a weak direction cannot be recovered;
# 5. choose the number of components by the scree plot, parallel analysis, the Gavish–Donoho threshold, cross-validation of held-out entries and the probabilistic likelihood, and see on real data that the rules disagree, and why the reconstruction error of held-out examples can never choose $k$;
# 6. use PCA for compression and **denoising**, as a preprocessing step in a pipeline, and in **principal component regression**, where ridge regression appears as a soft version of the truncation; and know when it hurts: variance is not relevance, whitening amplifies noise, and a rotation to the principal axes does not help forests on real data;
# 7. judge the **stability** of components under resampling with the help of the Davis–Kahan theorem;
# 8. compute a truncated SVD of a large matrix with the **randomized SVD** of Halko, Martinsson and Tropp, and avoid the pitfalls of uncentered or incremental versions;
# 9. derive **kernel PCA** from the centered Gram matrix, project new examples, show that it becomes PCA when the Gaussian bandwidth goes to infinity, and measure what the nonlinear version gains on circles, Digits and noisy images.
#
# We use five real data sets: **Iris** ($150$ flowers, $4$ features), **Wine** ($178$ wines, $13$ chemical measurements; standardized), **Breast Cancer** ($569$ tumors, $30$ features; standardized), **Digits** ($1797$ images of $8\times8$ pixels in $[0,1]$) and **Diabetes** ($442$ patients, $10$ features, with the split of Chapter 6), plus the sample photograph of scikit-learn. Constructed examples are used when the theory needs them (a $2\times2$ matrix, four points, concentric circles, an elongated cloud, random noise) and are always flagged as such.
#
# ```{admonition} How to read this chapter
# :class: note
# Sections 13.2 and 13.3 are the core and are needed for everything else. Sections 13.4 and 13.5 (noise and the number of components) and 13.6 (using PCA) are the practice. Section 13.7 (stability) and 13.8 (computation) can be read independently, and 13.9 (kernel PCA) needs Chapter 9.
# ```

# %%
import time
import warnings
from itertools import combinations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from scipy.linalg import subspace_angles
from scipy.sparse.linalg import svds
from scipy.stats import norm
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.cluster import KMeans
from sklearn.datasets import (load_breast_cancer, load_diabetes, load_digits, load_iris, load_sample_image,
                              load_wine, make_circles)
from sklearn.decomposition import PCA, IncrementalPCA, KernelPCA, TruncatedSVD
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import adjusted_rand_score, pairwise_distances
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.model_selection import GridSearchCV, KFold, RepeatedStratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore", category=ConvergenceWarning)

SEED = 42  # fixed seed: random operations give the same result every time

# Plotting style used throughout the book (Okabe-Ito colors, safe for color-vision deficiencies).
BLUE, ORANGE, GREEN = "#0072B2", "#E69F00", "#009E73"
VERMILION, SKY, PURPLE = "#D55E00", "#56B4E9", "#CC79A7"
CLASS_COLORS = [BLUE, ORANGE, GREEN, VERMILION, SKY, PURPLE, "#000000", "#999999", "#F0E442", "#8C564B"]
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

# The data sets. PCA never sees the labels; they are used only to color plots and to score classifiers.
iris = load_iris()
X_iris, y_iris = iris.data, iris.target

wine = load_wine()
X_wine, y_wine = StandardScaler().fit_transform(wine.data), wine.target

bc = load_breast_cancer()
X_bc, y_bc = StandardScaler().fit_transform(bc.data), 1 - bc.target          # malignant = 1, as in Chapter 6

dig = load_digits()
X_dig, y_dig = dig.data / 16, dig.target                                       # pixels in [0, 1]

dia = load_diabetes()
X_dia, y_dia = dia.data, dia.target

datasets = {"Iris": X_iris, "Wine": X_wine, "Breast Cancer": X_bc, "Digits": X_dig, "Diabetes": X_dia}
print(pd.DataFrame({name: {"examples": X.shape[0], "features": X.shape[1]} for name, X in datasets.items()}).T.to_string())

# %% [markdown]
# ## 13.2 The singular value decomposition
#
# ### 13.2.1 The decomposition
#
# Let $\mathbf{X}\in\mathbb{R}^{n\times p}$ be any matrix of rank $r$: for us the data matrix, with the examples as rows. The eigendecomposition of Chapter 2 needs a square symmetric matrix; the singular value decomposition needs nothing.
#
# :::{admonition} Theorem 13.1 (singular value decomposition)
# :class: tip
# There are orthonormal vectors $\mathbf{u}_1,\dots,\mathbf{u}_r\in\mathbb{R}^n$ and $\mathbf{v}_1,\dots,\mathbf{v}_r\in\mathbb{R}^p$ and numbers $\sigma_1\ge\cdots\ge\sigma_r>0$, the **singular values**, such that
# $$
# \mathbf{X}=\sum_{j=1}^r\sigma_j\,\mathbf{u}_j\mathbf{v}_j^\top=\mathbf{U}\boldsymbol\Sigma\mathbf{V}^\top,\qquad \mathbf{X}\mathbf{v}_j=\sigma_j\mathbf{u}_j,\quad \mathbf{X}^\top\mathbf{u}_j=\sigma_j\mathbf{v}_j,\tag{13.1}
# $$
# where $\mathbf{U}=[\mathbf{u}_1,\dots,\mathbf{u}_r]$, $\mathbf{V}=[\mathbf{v}_1,\dots,\mathbf{v}_r]$ and $\boldsymbol\Sigma=\mathrm{diag}(\sigma_1,\dots,\sigma_r)$. The $\sigma_j^2$ are the nonzero eigenvalues of $\mathbf{X}^\top\mathbf{X}$ and of $\mathbf{X}\mathbf{X}^\top$, with eigenvectors $\mathbf{v}_j$ and $\mathbf{u}_j$ respectively.
# :::
#
# :::{admonition} Proof
# :class: dropdown
# The matrix $\mathbf{X}^\top\mathbf{X}$ is symmetric and positive semidefinite, so by the spectral theorem it has orthonormal eigenvectors $\mathbf{v}_1,\dots,\mathbf{v}_p$ with eigenvalues $\lambda_1\ge\dots\ge\lambda_p\ge0$, of which exactly $r$ are positive (the rank of $\mathbf{X}^\top\mathbf{X}$ is the rank of $\mathbf{X}$). Put $\sigma_j=\sqrt{\lambda_j}$ and $\mathbf{u}_j=\mathbf{X}\mathbf{v}_j/\sigma_j$ for $j\le r$. These vectors are orthonormal: $\mathbf{u}_i^\top\mathbf{u}_j=\mathbf{v}_i^\top\mathbf{X}^\top\mathbf{X}\mathbf{v}_j/(\sigma_i\sigma_j)=\lambda_j\mathbf{v}_i^\top\mathbf{v}_j/(\sigma_i\sigma_j)=\delta_{ij}$. For $j>r$, $\lVert\mathbf{X}\mathbf{v}_j\rVert^2=\lambda_j=0$, so $\mathbf{X}\mathbf{v}_j=\mathbf{0}$. Hence $\mathbf{X}\mathbf{v}_j=\sigma_j\mathbf{u}_j$ for $j\le r$ and $\mathbf{X}\mathbf{v}_j=\mathbf{0}$ for $j>r$, and since the $\mathbf{v}_j$ form a basis, $\mathbf{X}=\mathbf{X}\sum_{j}\mathbf{v}_j\mathbf{v}_j^\top=\sum_{j\le r}\sigma_j\mathbf{u}_j\mathbf{v}_j^\top$. Finally $\mathbf{X}^\top\mathbf{u}_j=\mathbf{X}^\top\mathbf{X}\mathbf{v}_j/\sigma_j=\sigma_j\mathbf{v}_j$, and $\mathbf{X}\mathbf{X}^\top\mathbf{u}_j=\sigma_j\mathbf{X}\mathbf{v}_j=\sigma_j^2\mathbf{u}_j$. $\square$
# :::
#
# This is the *thin* (or compact) SVD, which is what `np.linalg.svd(X, full_matrices=False)` returns; the *full* SVD completes $\mathbf{U}$ and $\mathbf{V}$ to orthogonal matrices and pads $\boldsymbol\Sigma$ with zeros. Three consequences are used constantly. The squared norms are $\lVert\mathbf{X}\rVert_F^2=\sum_j\sigma_j^2$ and $\lVert\mathbf{X}\rVert_2=\sigma_1$ (the largest stretch, $\max_{\lVert\mathbf{v}\rVert=1}\lVert\mathbf{X}\mathbf{v}\rVert$); the **condition number** is $\kappa(\mathbf{X})=\sigma_1/\sigma_r$ (the same $\kappa$ whose square appeared for $\mathbf{X}^\top\mathbf{X}$ in Section 7.2.2); and the **geometry** is that of Figure 13.1: $\mathbf{X}$ rotates (by $\mathbf{V}^\top$), stretches the coordinate axes by $\sigma_j$, and rotates again (by $\mathbf{U}$), so that the image of the unit sphere of the row space is an ellipsoid with semi-axes $\sigma_j\mathbf{u}_j$. The right singular vectors $\mathbf{v}_j$ are the directions in input space that are stretched by exactly $\sigma_j$, the left singular vectors $\mathbf{u}_j$ their images.

# %%
Xc_iris = X_iris - X_iris.mean(axis=0)                           # centered Iris, 150 x 4
U, s, Vt = np.linalg.svd(Xc_iris, full_matrices=False)

print("shapes U, s, Vt:", U.shape, s.shape, Vt.shape)
print("singular values:", np.round(s, 4))
print(f"reconstruction error max|X - U S V'|          : {np.abs(Xc_iris - (U * s) @ Vt).max():.1e}")
print(f"orthonormality   max|U'U - I|, max|V'V - I|   : {np.abs(U.T @ U - np.eye(4)).max():.1e}, {np.abs(Vt @ Vt.T - np.eye(4)).max():.1e}")
print("eigenvalues of X'X        :", np.round(np.sort(np.linalg.eigvalsh(Xc_iris.T @ Xc_iris))[::-1], 4), " = sigma^2:", np.round(s ** 2, 4))
print("four largest eigenvalues of XX' (150 x 150):", np.round(np.sort(np.linalg.eigvalsh(Xc_iris @ Xc_iris.T))[::-1][:4], 4))
print(f"Frobenius norm^2 {np.linalg.norm(Xc_iris, 'fro') ** 2:.4f} = sum sigma^2 {np.sum(s ** 2):.4f};  spectral norm {np.linalg.norm(Xc_iris, 2):.4f} = sigma_1 {s[0]:.4f};  condition number {s[0] / s[-1]:.1f}")

# %%
def figure_13_1():
    """The four steps of x -> Ax for a constructed 2 x 2 matrix: V', then Sigma, then U."""
    A = np.array([[1.6, 0.9], [-0.4, 1.3]])                       # constructed matrix, for illustration only
    Ua, sa, Vta = np.linalg.svd(A)
    theta = np.linspace(0, 2 * np.pi, 200)
    circle = np.vstack([np.cos(theta), np.sin(theta)])
    marks = np.vstack([np.cos(np.linspace(0, 2 * np.pi, 13)[:-1]), np.sin(np.linspace(0, 2 * np.pi, 13)[:-1])])
    steps = [("(a) the unit circle and $v_1$, $v_2$", np.eye(2), Vta.T),
             ("(b) after $V^\\top$: axes become coordinates", Vta, np.eye(2)),
             ("(c) after $\\Sigma$: stretch by $\\sigma_1$, $\\sigma_2$", np.diag(sa) @ Vta, np.diag(sa)),
             ("(d) after $U$: semi-axes $\\sigma_j u_j$", Ua @ np.diag(sa) @ Vta, Ua @ np.diag(sa))]
    fig, axes = plt.subplots(1, 4, figsize=(11.5, 3.2), sharex=True, sharey=True)
    for ax, (title, T, axes_vectors) in zip(axes, steps):
        ax.plot(*(T @ circle), color="#555555", lw=1.2)
        pts = T @ marks
        ax.scatter(*pts, c=np.arange(12), cmap="viridis", s=28, zorder=3)
        for col, vec in zip([BLUE, ORANGE], axes_vectors.T):
            ax.annotate("", xy=vec, xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color=col, lw=2.2))
        ax.set_title(title, fontsize=9.5)
        ax.set_aspect("equal")
        ax.axhline(0, color="#999999", lw=0.6)
        ax.axvline(0, color="#999999", lw=0.6)
    axes[0].set_xlim(-2.3, 2.3)
    axes[0].set_ylim(-2.3, 2.3)
    fig.suptitle(f"Geometry of the SVD of a constructed matrix, $\\sigma_1$ = {sa[0]:.2f}, $\\sigma_2$ = {sa[1]:.2f} (blue: first axis, orange: second axis)", y=1.04, fontsize=10.5)
    plt.show()


figure_13_1()

# %% [markdown]
# **Figure 13.1.** The map $\mathbf{x}\mapsto\mathbf{A}\mathbf{x}$ of a constructed $2\times2$ matrix, in the three steps of the SVD. The colored dots follow the same points of the circle through the steps, so that one sees that the first and the last rotation change the orientation while only the middle step changes the lengths. Panel (a) draws the right singular vectors $\mathbf{v}_1$ and $\mathbf{v}_2$ (the two directions that the matrix maps to orthogonal directions), panel (d) the semi-axes $\sigma_1\mathbf{u}_1$ and $\sigma_2\mathbf{u}_2$ of the ellipse.
#
# The table of Theorem 13.1 on the centered Iris matrix (the cell above) shows nothing surprising, and that is the point: the reconstruction is exact to rounding, the squared singular values are the eigenvalues of $\mathbf{X}^\top\mathbf{X}$, the four nonzero eigenvalues of the $150\times150$ matrix $\mathbf{X}\mathbf{X}^\top$ are the same numbers, and the Frobenius and spectral norms are read off the singular values. **Computing** an SVD is a different matter: it is never done through $\mathbf{X}^\top\mathbf{X}$ (Section 13.2.4).
#
# ### 13.2.2 The best low-rank approximation
#
# Truncating the sum (13.1) after $k$ terms gives the matrix $\mathbf{X}_k=\sum_{j\le k}\sigma_j\mathbf{u}_j\mathbf{v}_j^\top$ of rank $k$. The theorem below says that no matrix of rank $k$ is closer to $\mathbf{X}$. It needs a lemma on traces, which will also drive the proof of PCA.
#
# :::{admonition} Lemma 13.2 (Ky Fan's maximum principle)
# :class: tip
# Let $\mathbf{A}\in\mathbb{R}^{p\times p}$ be symmetric with eigenvalues $\lambda_1\ge\dots\ge\lambda_p$ and let $\mathbf{Q}\in\mathbb{R}^{p\times k}$ have orthonormal columns. Then $\mathrm{tr}(\mathbf{Q}^\top\mathbf{A}\mathbf{Q})\le\lambda_1+\dots+\lambda_k$, with equality when the columns of $\mathbf{Q}$ are eigenvectors of the $k$ largest eigenvalues.
# :::
#
# :::{admonition} Proof
# :class: dropdown
# Let $\mathbf{w}_1,\dots,\mathbf{w}_p$ be orthonormal eigenvectors of $\mathbf{A}$ and $\mathbf{P}=\mathbf{Q}\mathbf{Q}^\top$, the orthogonal projector on the column space of $\mathbf{Q}$. Then $\mathrm{tr}(\mathbf{Q}^\top\mathbf{A}\mathbf{Q})=\mathrm{tr}(\mathbf{A}\mathbf{P})=\sum_j\lambda_jc_j$ with $c_j=\mathbf{w}_j^\top\mathbf{P}\mathbf{w}_j=\lVert\mathbf{Q}^\top\mathbf{w}_j\rVert^2\in[0,1]$ and $\sum_jc_j=\mathrm{tr}(\mathbf{P})=k$. Therefore
# $$
# \sum_j\lambda_jc_j-\sum_{j\le k}\lambda_j=\sum_{j\le k}\lambda_j(c_j-1)+\sum_{j>k}\lambda_jc_j\le\lambda_k\sum_{j\le k}(c_j-1)+\lambda_k\sum_{j>k}c_j=\lambda_k\Big(\sum_jc_j-k\Big)=0,
# $$
# because $c_j-1\le0$ and $\lambda_j\ge\lambda_k$ for $j\le k$, while $c_j\ge0$ and $\lambda_j\le\lambda_k$ for $j>k$. Equality holds for the leading eigenvectors, for which $c_j=1$ ($j\le k$) and $c_j=0$ ($j>k$). $\square$
# :::
#
# :::{admonition} Theorem 13.3 (Eckart–Young–Mirsky)
# :class: tip
# Let $\mathbf{X}$ have the SVD (13.1) and $k<r$. For every matrix $\mathbf{B}$ of rank at most $k$,
# $$
# \lVert\mathbf{X}-\mathbf{B}\rVert_2\ge\sigma_{k+1}=\lVert\mathbf{X}-\mathbf{X}_k\rVert_2,\qquad
# \lVert\mathbf{X}-\mathbf{B}\rVert_F^2\ge\sum_{j>k}\sigma_j^2=\lVert\mathbf{X}-\mathbf{X}_k\rVert_F^2 .\tag{13.2}
# $$
# :::
#
# :::{admonition} Proof
# :class: dropdown
# *The values for $\mathbf{X}_k$.* $\mathbf{X}-\mathbf{X}_k=\sum_{j>k}\sigma_j\mathbf{u}_j\mathbf{v}_j^\top$ has the singular values $\sigma_{k+1}\ge\sigma_{k+2}\ge\cdots$, so its spectral norm is $\sigma_{k+1}$ and its squared Frobenius norm is $\sum_{j>k}\sigma_j^2$.
#
# *Spectral norm.* A matrix $\mathbf{B}$ of rank at most $k$ has a null space of dimension at least $p-k$, which meets the $(k+1)$-dimensional space spanned by $\mathbf{v}_1,\dots,\mathbf{v}_{k+1}$ in a unit vector $\mathbf{z}=\sum_{j\le k+1}c_j\mathbf{v}_j$. Then $\lVert\mathbf{X}-\mathbf{B}\rVert_2^2\ge\lVert(\mathbf{X}-\mathbf{B})\mathbf{z}\rVert^2=\lVert\mathbf{X}\mathbf{z}\rVert^2=\sum_{j\le k+1}\sigma_j^2c_j^2\ge\sigma_{k+1}^2$.
#
# *Frobenius norm.* Let $\mathbf{Q}\in\mathbb{R}^{n\times k}$ be an orthonormal basis of the column space of $\mathbf{B}$. The closest matrix to $\mathbf{X}$ with columns in that space is $\mathbf{Q}\mathbf{Q}^\top\mathbf{X}$ (least squares, column by column), so $\lVert\mathbf{X}-\mathbf{B}\rVert_F^2\ge\lVert\mathbf{X}-\mathbf{Q}\mathbf{Q}^\top\mathbf{X}\rVert_F^2=\lVert\mathbf{X}\rVert_F^2-\lVert\mathbf{Q}^\top\mathbf{X}\rVert_F^2=\lVert\mathbf{X}\rVert_F^2-\mathrm{tr}(\mathbf{Q}^\top\mathbf{X}\mathbf{X}^\top\mathbf{Q})$ by Pythagoras. By Lemma 13.2 applied to $\mathbf{A}=\mathbf{X}\mathbf{X}^\top$, whose eigenvalues are the $\sigma_j^2$, the trace is at most $\sum_{j\le k}\sigma_j^2$, so the error is at least $\sum_{j>k}\sigma_j^2$. $\square$
# :::
#
# The approximation is unique when $\sigma_k>\sigma_{k+1}$ (Exercise 13.3). It is also *global*: the optimum over all matrices of rank $k$, a nonconvex set, is found by a single SVD, which is rare. To see what it buys, the cell below compares on the standardized Wine data the error of the best rank-$k$ approximation with that of two other ways of keeping $k$ "directions": the best random subspace out of $20{,}000$ drawn, and the best choice of $k$ of the $13$ original columns, the feature selection of Chapter 10 (each column is replaced by its best approximation by the selected columns).

# %%
rng = np.random.default_rng(SEED)
s_w = np.linalg.svd(X_wine, compute_uv=False)
total = np.sum(s_w ** 2)
rows = []
for k in [1, 2, 3, 5]:
    best_rank = np.sum(s_w[k:] ** 2)
    errs = []
    for _ in range(20000):
        Q, _ = np.linalg.qr(rng.normal(size=(X_wine.shape[1], k)))
        errs.append(total - np.sum((X_wine @ Q) ** 2))                # ||X||^2 - ||X Q||^2, the error of projecting the rows on span(Q)
    if k <= 3:                                                         # exhaustive search over the subsets of k columns
        col_err = min(total - np.sum((np.linalg.qr(X_wine[:, list(c)])[0].T @ X_wine) ** 2)      # ||X||^2 - ||Q'X||^2, Q = basis of the chosen columns
                      for c in combinations(range(13), k))
    else:
        col_err = np.nan
    rows.append({"k": k, "best rank-k (SVD)": best_rank / total, "best of 20,000 random subspaces": min(errs) / total,
                 "best k original columns": col_err / total, "sigma_{k+1} (spectral)": s_w[k]})
print("squared Frobenius error as a fraction of ||X||^2, standardized Wine")
print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:.4f}"))

# %% [markdown]
# The SVD wins by a wide margin, as the theorem says it must, and the random subspaces are far behind: a good subspace of dimension $k$ is a very small part of the set of all of them. The best $k$ original columns lose to the SVD because each singular vector mixes all the columns, which is the price of interpretability (the columns are measured quantities, the singular vectors are not).
#
# ### 13.2.3 A photograph as a matrix
#
# A gray-scale image is a matrix of intensities, so Theorem 13.3 compresses it: storing $\mathbf{X}_k$ needs $k(m+n+1)$ numbers instead of $mn$ (the $k$ triples $\sigma_j,\mathbf{u}_j,\mathbf{v}_j$). The sample photograph of scikit-learn (`china.jpg`, $427\times640$ pixels) is averaged over its three color channels.

# %%
photo = load_sample_image("china.jpg").astype(float) / 255
A_img = photo.mean(axis=2)                                  # gray-scale version, 427 x 640
m_img, n_img = A_img.shape
U_i, s_i, Vt_i = np.linalg.svd(A_img, full_matrices=False)
energy = np.sum(s_i ** 2)
rel_err = np.sqrt(np.maximum(energy - np.cumsum(s_i ** 2), 0) / energy)       # relative Frobenius error of the rank-k approximation, k = 1, 2, ...
storage = lambda k: k * (m_img + n_img + 1) / (m_img * n_img)

rows = [{"k": k, "relative error": rel_err[k - 1], "storage": storage(k), "sigma_{k+1} / sigma_1": s_i[k] / s_i[0]} for k in [1, 5, 10, 20, 50, 100]]
print(f"image {m_img} x {n_img}, {m_img * n_img:,} numbers; the first singular value carries {s_i[0] ** 2 / energy:.1%} of the squared norm (the mean brightness: the image is not centered)")
print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:.4f}"))
print("smallest k with relative error at most 20%, 10%, 5%:", [int(np.argmax(rel_err <= t)) + 1 for t in (0.2, 0.1, 0.05)])


def figure_13_2():
    fig = plt.figure(figsize=(10.5, 6.2))
    gs_top = fig.add_gridspec(1, 4, top=0.93, bottom=0.55, left=0.04, right=0.98, wspace=0.08)
    gs_bot = fig.add_gridspec(1, 2, top=0.44, bottom=0.09, left=0.07, right=0.98, wspace=0.28)
    for j, k in enumerate([None, 5, 20, 50]):
        ax = fig.add_subplot(gs_top[0, j])
        img = A_img if k is None else (U_i[:, :k] * s_i[:k]) @ Vt_i[:k]
        ax.imshow(np.clip(img, 0, 1), cmap="gray", vmin=0, vmax=1)
        ax.set_title("original" if k is None else f"k = {k}  ({storage(k):.1%} of the numbers)", fontsize=10)
        ax.axis("off")
    ax = fig.add_subplot(gs_bot[0, 0])
    ax.semilogy(np.arange(1, len(s_i) + 1), s_i, color=BLUE, lw=1.8)
    ax.set(xlabel="index $j$", ylabel="singular value $\\sigma_j$", title="(a) spectrum of the image")
    ax = fig.add_subplot(gs_bot[0, 1])
    ks = np.arange(1, 121)
    ax.plot(storage(ks), rel_err[:120], color=VERMILION, lw=1.8)
    ax.set(xlabel="storage (fraction of $mn$)", ylabel="relative error", title="(b) error $\\|X-X_k\\|_F/\\|X\\|_F$ against storage")
    plt.show()


figure_13_2()

# %% [markdown]
# **Figure 13.2.** Rank-$k$ approximations of a photograph (top), the singular values (a) and the error against the storage (b). Because the photograph is not centered, the first singular value, which is essentially the mean brightness, carries most of the squared norm, and the error of the rank-one approximation is therefore already moderate; but the spectrum then decays slowly, so that an error below $10\%$ needs the order of fifty terms and one below $5\%$ the order of a hundred and fifty. The images with $k=20$ and $k=50$ keep the large shapes and lose the fine texture: this is the lossy compression of Eckart–Young, optimal in the Frobenius norm, *not* optimal for the human eye, and not a competitor of JPEG, which uses a fixed basis chosen for natural images and a perceptual error. The same spectrum controls the cost of the randomized SVD of Section 13.8.
#
# ### 13.2.4 The SVD and least squares
#
# Chapter 6 minimized $\lVert\mathbf{y}-\mathbf{X}\mathbf{w}\rVert^2$ with the normal equations, with the QR decomposition and with the SVD, and reported that the three differ in accuracy. We can now state exactly what the SVD gives, including the case of a rank-deficient $\mathbf{X}$ or of more features than examples.
#
# :::{admonition} Proposition 13.4 (least squares by the SVD)
# :class: tip
# Let $\mathbf{X}=\mathbf{U}\boldsymbol\Sigma\mathbf{V}^\top$ be the thin SVD. The set of minimizers of $\lVert\mathbf{y}-\mathbf{X}\mathbf{w}\rVert^2$ is $\{\mathbf{X}^+\mathbf{y}+\mathbf{n}:\mathbf{X}\mathbf{n}=\mathbf{0}\}$, where $\mathbf{X}^+=\mathbf{V}\boldsymbol\Sigma^{-1}\mathbf{U}^\top$ is the **pseudoinverse**, and $\mathbf{X}^+\mathbf{y}$ is the minimizer of smallest norm. If $\mathbf{X}$ has full column rank, the minimizer is unique.
# :::
#
# :::{admonition} Proof
# :class: dropdown
# Write $\mathbf{w}=\mathbf{V}\mathbf{c}+\mathbf{n}$ with $\mathbf{n}$ in the null space of $\mathbf{X}$ (orthogonal to the $\mathbf{v}_j$). Then $\mathbf{X}\mathbf{w}=\mathbf{U}\boldsymbol\Sigma\mathbf{c}$ and $\lVert\mathbf{y}-\mathbf{X}\mathbf{w}\rVert^2=\lVert\mathbf{U}^\top\mathbf{y}-\boldsymbol\Sigma\mathbf{c}\rVert^2+\lVert(\mathbf{I}-\mathbf{U}\mathbf{U}^\top)\mathbf{y}\rVert^2$ by Pythagoras, minimized exactly when $\mathbf{c}=\boldsymbol\Sigma^{-1}\mathbf{U}^\top\mathbf{y}$, whatever $\mathbf{n}$. The norm $\lVert\mathbf{w}\rVert^2=\lVert\mathbf{c}\rVert^2+\lVert\mathbf{n}\rVert^2$ is smallest for $\mathbf{n}=\mathbf{0}$. $\square$
# :::
#
# This is what `np.linalg.lstsq` and `np.linalg.pinv` compute. In the singular basis the solution is $\sum_j(\mathbf{u}_j^\top\mathbf{y}/\sigma_j)\mathbf{v}_j$, so that a small $\sigma_j$ amplifies the component of $\mathbf{y}$ along $\mathbf{u}_j$ by $1/\sigma_j$: this is the instability of Sections 6.2.3 and 6.2.4, and the ridge solution of Proposition 6.4 replaces $1/\sigma_j$ by $\sigma_j/(\sigma_j^2+\lambda)$ (Section 13.6.2 makes the comparison with truncation exact).
#
# *Never form $\mathbf{X}^\top\mathbf{X}$ to find the singular values.* The eigenvalues of $\mathbf{X}^\top\mathbf{X}$ are computed with an absolute error of the order $\varepsilon\sigma_1^2$, where $\varepsilon\approx10^{-16}$ is the machine precision, so $\sigma_{\min}^2$ is resolved only if $\sigma_{\min}^2\gtrsim\varepsilon\sigma_1^2$, that is, for $\kappa\lesssim\varepsilon^{-1/2}\approx10^8$; an SVD of $\mathbf{X}$ itself resolves $\sigma_{\min}$ itself, with an absolute error $\varepsilon\sigma_1$. The experiment uses real data: the polynomial features $1,x,\dots,x^d$ of the standardized body mass index of Diabetes, whose condition number grows quickly with $d$.

# %%
bmi = StandardScaler().fit_transform(X_dia[:, [2]]).ravel()
rows = []
for deg in [3, 5, 7, 9, 11, 13, 15, 17]:
    V_ = np.vander(bmi, deg + 1, increasing=True)
    sv = np.linalg.svd(V_, compute_uv=False)
    ev = np.linalg.eigvalsh(V_.T @ V_)[0]                                # smallest eigenvalue of X'X, as computed
    rows.append({"degree": deg, "kappa(X)": sv[0] / sv[-1], "sigma_min (SVD of X)": sv[-1],
                 "from eig(X'X)": np.sqrt(ev) if ev > 0 else np.nan, "eig(X'X) smallest": ev})
print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:.4g}"))

eps_ = 1e-9
Lauchli = np.array([[1, 1, 1], [eps_, 0, 0], [0, eps_, 0], [0, 0, eps_]])            # a constructed matrix with two tiny singular values
print("\nconstructed Lauchli matrix with eps = 1e-9: singular values of X      :", np.linalg.svd(Lauchli, compute_uv=False))
print("                                           sqrt of eigenvalues of X'X :", np.sqrt(np.abs(np.linalg.eigvalsh(Lauchli.T @ Lauchli)))[::-1])

# more features than examples: the minimum-norm least-squares solution (Diabetes, 40 patients, all products of two features)
Xs40 = PolynomialFeatures(2, include_bias=False).fit_transform(X_dia[:40])
Xs40 = Xs40 - Xs40.mean(axis=0)
Xs40 = Xs40 / Xs40.std(axis=0)
y40 = y_dia[:40] - y_dia[:40].mean()
w_pinv = np.linalg.pinv(Xs40) @ y40
w_lstsq = np.linalg.lstsq(Xs40, y40, rcond=None)[0]
nullvec = np.linalg.svd(Xs40)[2][-1]                                      # a unit vector of the null space of X
print(f"\n40 patients, {Xs40.shape[1]} features: rank {np.linalg.matrix_rank(Xs40)} (centering costs one), ||w_pinv - w_lstsq|| = {np.linalg.norm(w_pinv - w_lstsq):.1e}")
print(f"residual norm of the minimum-norm solution {np.linalg.norm(y40 - Xs40 @ w_pinv):.1e};  after adding 3 x (null vector): {np.linalg.norm(y40 - Xs40 @ (w_pinv + 3 * nullvec)):.1e}")
print(f"solution norm {np.linalg.norm(w_pinv):.3f} -> {np.linalg.norm(w_pinv + 3 * nullvec):.3f} (the null component adds length and nothing else)")
for lam in [1e-2, 1e-4, 1e-6, 1e-8]:
    w_ridge = Ridge(alpha=lam, fit_intercept=False).fit(Xs40, y40).coef_
    print(f"ridge lambda = {lam:.0e}: relative distance to the minimum-norm solution {np.linalg.norm(w_ridge - w_pinv) / np.linalg.norm(w_pinv):.1e}")

# %% [markdown]
# The SVD gives $\sigma_{\min}$ correctly up to the highest degree, and the eigenvalues of $\mathbf{X}^\top\mathbf{X}$ do not: the relative error of the square root grows with $\kappa^2\varepsilon$ and from $\kappa\approx10^9$ the computed smallest eigenvalue is no longer accurate, and at degree $17$ it is not even positive. The constructed Läuchli matrix shows the same loss in its pure form: the two singular values $10^{-9}$ are lost entirely when one squares the matrix, because $1+\varepsilon^2$ rounds to $1$. In the last lines of the cell the $65$ features of $40$ patients (all products of two of the ten features, centered and scaled) have a null space. Every solution of the least-squares problem has the same residual, of the order of rounding errors since $40$ points are interpolated exactly, and adding a null vector only makes the solution longer; the pseudoinverse picks the shortest one, and the ridge solution approaches it as $\lambda\to0$, with a relative distance proportional to $\lambda$. This is the statement of Section 6.3.2 that ridge regression regularizes a problem with many solutions by selecting a short one.

# %% [markdown]
# ## 13.3 Principal component analysis
#
# ### 13.3.1 Two problems with one solution
#
# Let $\mathbf{x}_1,\dots,\mathbf{x}_n\in\mathbb{R}^p$ be the examples, $\boldsymbol\mu=\frac1n\sum_i\mathbf{x}_i$ their mean, $\mathbf{X}_c$ the matrix of the centered rows $\mathbf{x}_i-\boldsymbol\mu$, and
# $$
# \mathbf{S}=\frac{1}{n-1}\mathbf{X}_c^\top\mathbf{X}_c=\mathbf{V}\boldsymbol\Lambda\mathbf{V}^\top,\qquad \lambda_j=\frac{\sigma_j^2}{n-1},\tag{13.3}
# $$
# the sample covariance matrix, where $\sigma_j$ and $\mathbf{v}_j$ are the singular values and the right singular vectors of $\mathbf{X}_c$ (Theorem 13.1). We look for a $k$-dimensional subspace of $\mathbb{R}^p$, described by an orthonormal basis $\mathbf{Q}=[\mathbf{q}_1,\dots,\mathbf{q}_k]\in\mathbb{R}^{p\times k}$, in which the examples are represented by their coordinates $\mathbf{z}_i=\mathbf{Q}^\top(\mathbf{x}_i-\boldsymbol\mu)$. There are two natural criteria. One asks that the coordinates keep as much of the **variability** of the data as possible; the other asks that the point $\boldsymbol\mu+\mathbf{Q}\mathbf{z}_i$ of the subspace be as close as possible to $\mathbf{x}_i$, that is, that the **reconstruction error** be small. The next theorem says that these are the same problem.
#
# :::{admonition} Theorem 13.5 (principal component analysis)
# :class: tip
# For every $\mathbf{Q}\in\mathbb{R}^{p\times k}$ with orthonormal columns,
#
# (a) the total sample variance of the $k$ coordinates is $\sum_{l\le k}\mathrm{Var}(\mathbf{q}_l^\top\mathbf{x})=\mathrm{tr}(\mathbf{Q}^\top\mathbf{S}\mathbf{Q})\le\lambda_1+\dots+\lambda_k$;
#
# (b) the mean squared reconstruction error is $\frac{1}{n-1}\sum_i\lVert(\mathbf{x}_i-\boldsymbol\mu)-\mathbf{Q}\mathbf{Q}^\top(\mathbf{x}_i-\boldsymbol\mu)\rVert^2=\mathrm{tr}(\mathbf{S})-\mathrm{tr}(\mathbf{Q}^\top\mathbf{S}\mathbf{Q})\ge\lambda_{k+1}+\dots+\lambda_p$.
#
# Both bounds are attained by $\mathbf{Q}=\mathbf{V}_k=[\mathbf{v}_1,\dots,\mathbf{v}_k]$, the **principal axes** (or loadings), which is unique up to the sign of each column when $\lambda_k>\lambda_{k+1}$. The coordinates $\mathbf{z}_i=\mathbf{V}_k^\top(\mathbf{x}_i-\boldsymbol\mu)$, the **scores** or principal components, are uncorrelated and have variances $\lambda_1,\dots,\lambda_k$.
# :::
#
# :::{admonition} Proof
# :class: dropdown
# (a) The sample variance of the $l$-th coordinate is $\frac1{n-1}\sum_i(\mathbf{q}_l^\top(\mathbf{x}_i-\boldsymbol\mu))^2=\mathbf{q}_l^\top\mathbf{S}\mathbf{q}_l$, and the sum over $l$ is $\mathrm{tr}(\mathbf{Q}^\top\mathbf{S}\mathbf{Q})$. Lemma 13.2 bounds it by $\sum_{j\le k}\lambda_j$, with equality for $\mathbf{Q}=\mathbf{V}_k$.
#
# (b) For each centered example, Pythagoras gives $\lVert\mathbf{x}\rVert^2=\lVert\mathbf{Q}\mathbf{Q}^\top\mathbf{x}\rVert^2+\lVert\mathbf{x}-\mathbf{Q}\mathbf{Q}^\top\mathbf{x}\rVert^2$ and $\lVert\mathbf{Q}\mathbf{Q}^\top\mathbf{x}\rVert^2=\lVert\mathbf{Q}^\top\mathbf{x}\rVert^2$. Summing over the examples and dividing by $n-1$, the total variance $\mathrm{tr}(\mathbf{S})=\sum_j\lambda_j$ splits as the variance kept, $\mathrm{tr}(\mathbf{Q}^\top\mathbf{S}\mathbf{Q})$, plus the error. Minimizing the error is therefore maximizing the variance, and (a) gives the value $\sum_{j>k}\lambda_j$.
#
# The covariance matrix of the scores is $\mathbf{V}_k^\top\mathbf{S}\mathbf{V}_k=\boldsymbol\Lambda_k$, which is diagonal. Uniqueness follows from the equality case of Lemma 13.2. $\square$
# :::
#
# So the principal axes are the leading eigenvectors of the covariance matrix, or, in the form that is computed, the right singular vectors of the centered data matrix; the second form is just Theorem 13.3 for $\mathbf{X}_c$, whose best rank-$k$ approximation $\mathbf{X}_c\mathbf{V}_k\mathbf{V}_k^\top$ is the reconstruction. The **explained variance ratio** of the $j$-th component is $\lambda_j/\sum_l\lambda_l$, and the cumulative ratio of the first $k$ is the fraction of the total variance kept (it is $1-$ the relative reconstruction error). Everything in the next cell is a restatement of the theorem on the standardized Wine data and a check against `sklearn.decomposition.PCA`, which is implemented by an SVD of the centered data.

# %%
Xc_w = X_wine - X_wine.mean(axis=0)
n_w = len(Xc_w)
U_w, s_w, Vt_w = np.linalg.svd(Xc_w, full_matrices=False)
lam_w = s_w ** 2 / (n_w - 1)                                             # eigenvalues of the covariance matrix (13.3)
pca_w = PCA().fit(X_wine)

print(f"max |components_ - V'| up to sign : {np.abs(np.abs(pca_w.components_) - np.abs(Vt_w)).max():.1e}   (the sign of a singular vector is arbitrary)")
print(f"max |explained_variance_ - sigma^2/(n-1)| : {np.abs(pca_w.explained_variance_ - lam_w).max():.1e}")
Z_w = Xc_w @ Vt_w.T
print(f"max |cov(scores) - diag(lambda)|          : {np.abs(np.cov(Z_w.T) - np.diag(lam_w)).max():.1e}   (uncorrelated scores)")
print(f"total variance {np.trace(np.cov(Xc_w.T)):.4f} = sum of eigenvalues {lam_w.sum():.4f} (p = 13 times n/(n-1), because StandardScaler divides by the sd with ddof = 0)")

rows = []
for k in [1, 2, 3, 5, 8]:
    Vk = Vt_w[:k].T
    err = np.sum((Xc_w - Xc_w @ Vk @ Vk.T) ** 2) / (n_w - 1)             # mean squared reconstruction error of Theorem 13.5 (b)
    rows.append({"k": k, "variance kept": lam_w[:k].sum(), "reconstruction error": err, "sum of discarded lambda": lam_w[k:].sum(), "kept / total": lam_w[:k].sum() / lam_w.sum()})
print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:.4f}"))

# %% [markdown]
# ### 13.3.2 A computation by hand
#
# We can follow the whole recipe on four constructed points, $(3,1)$, $(1,3)$, $(-1,-3)$, $(-3,-1)$, whose mean is the origin. The matrix $\mathbf{X}^\top\mathbf{X}$ has the entries $3^2+1^2+1^2+3^2=20$ on the diagonal and $3\cdot1+1\cdot3+(-1)(-3)+(-3)(-1)=12$ outside it, so $\mathbf{S}=\frac13\begin{pmatrix}20&12\\12&20\end{pmatrix}$, with characteristic polynomial $(\frac{20}{3}-\lambda)^2-16=0$, hence $\lambda_1=\frac{32}{3}$ with $\mathbf{v}_1=(1,1)^\top/\sqrt2$ and $\lambda_2=\frac83$ with $\mathbf{v}_2=(-1,1)^\top/\sqrt2$ (the sign is a convention). The scores on the first axis are $\mathbf{x}_i^\top\mathbf{v}_1=\pm2\sqrt2$, whose variance is $\frac13\cdot4\cdot8=\frac{32}3=\lambda_1$; the first component keeps $\frac{32/3}{40/3}=80\%$ of the variance, and the reconstruction error of a one-dimensional description is $\lambda_2=\frac83$, the sum of the squared distances of the points from the axis, $4\cdot2=8$, divided by $n-1=3$. The cell below reproduces these numbers and draws, next to them, the first two components of two real data sets, with the labels used only to color the points.

# %%
X_hand = np.array([[3, 1], [1, 3], [-1, -3], [-3, -1]], dtype=float)         # constructed example
S_hand = X_hand.T @ X_hand / 3
lam_h, V_h = np.linalg.eigh(S_hand)
lam_h, V_h = lam_h[::-1], V_h[:, ::-1]
print("S =\n", np.round(S_hand * 3, 4), "/ 3")
print("eigenvalues:", np.round(lam_h, 4), "= 32/3, 8/3;   first axis:", np.round(np.abs(V_h[:, 0]), 4), "= 1/sqrt(2) each")
print("scores on the first axis:", np.round(np.abs(X_hand @ V_h[:, 0]), 4), " variance:", np.round(np.var(X_hand @ V_h[:, 0], ddof=1), 4))
print(f"share of the first component: {lam_h[0] / lam_h.sum():.1%}; reconstruction error with one component: {lam_h[1]:.4f} = {np.sum((X_hand - np.outer(X_hand @ V_h[:, 0], V_h[:, 0])) ** 2) / 3:.4f}")


def figure_13_3():
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.7))
    ax = axes[0]
    ax.scatter(*X_hand.T, color=BLUE, s=60, zorder=3)
    for j, col in enumerate([VERMILION, ORANGE]):
        ax.annotate("", xy=V_h[:, j] * np.sqrt(lam_h[j]) * 1.5, xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color=col, lw=2.2))
        ax.annotate("", xy=-V_h[:, j] * np.sqrt(lam_h[j]) * 1.5, xytext=(0, 0), arrowprops=dict(arrowstyle="-", color=col, lw=2.2))
        ax.text(*(V_h[:, j] * np.sqrt(lam_h[j]) * 1.5 + np.array([0.15, -0.35])), f"PC{j + 1}", color=col, fontsize=10)
    ax.set(xlim=(-4.2, 4.2), ylim=(-4.2, 4.2), xlabel="$x_1$", ylabel="$x_2$", title="(a) four constructed points")
    ax.set_aspect("equal")
    pc_wine = PCA(2).fit(X_wine)
    Zw = pc_wine.transform(X_wine)
    ax = axes[1]
    for c, name in enumerate(wine.target_names):
        ax.scatter(*Zw[y_wine == c].T, s=18, color=CLASS_COLORS[c], label=f"cultivar {c + 1}", alpha=0.85)
    ax.set(xlabel=f"PC1 ({pc_wine.explained_variance_ratio_[0]:.1%})", ylabel=f"PC2 ({pc_wine.explained_variance_ratio_[1]:.1%})", title="(b) Wine (standardized)")
    ax.legend(fontsize=8, frameon=False)
    pc_bc = PCA(2).fit(X_bc)
    Zb = pc_bc.transform(X_bc)
    ax = axes[2]
    for c, (name, col) in enumerate([("benign", BLUE), ("malignant", VERMILION)]):
        ax.scatter(*Zb[y_bc == c].T, s=12, color=col, label=name, alpha=0.6)
    ax.set(xlabel=f"PC1 ({pc_bc.explained_variance_ratio_[0]:.1%})", ylabel=f"PC2 ({pc_bc.explained_variance_ratio_[1]:.1%})", title="(c) Breast Cancer (standardized)")
    ax.legend(fontsize=8, frameon=False)
    plt.tight_layout()
    plt.show()


figure_13_3()

# %% [markdown]
# **Figure 13.3.** (a) The principal axes of the four constructed points, with lengths proportional to $\sqrt{\lambda_j}$; (b) and (c) the first two principal components of Wine and of Breast Cancer, colored by class. The classes were not given to PCA, and yet in (b) the three cultivars occupy different regions of the plane: this is the case in which the directions of large variance also separate the classes. Section 13.6.4 shows that this is a property of the data and not of PCA.
#
# ### 13.3.3 Loadings, and what the components mean
#
# The columns of $\mathbf{V}$ are the weights with which the features enter each component: $z_{ij}=\sum_l v_{lj}(x_{il}-\mu_l)$. The correlation between feature $l$ and the $j$-th score is $v_{lj}\sqrt{\lambda_j}/s_l$, where $s_l$ is the standard deviation of the feature, so that for standardized features it is $v_{lj}\sqrt{\lambda_j}$ (up to the factor $\sqrt{n/(n-1)}$ explained in the cell); this is why large loadings are read as "this component is mostly feature $l$". On Wine the first component is mainly the phenolic content (flavanoids, total phenols, OD280/OD315 and proanthocyanins on one side, nonflavanoid phenols with the opposite sign), and the second one is mainly color intensity, alcohol and proline, which have the same sign.

# %%
load = pd.DataFrame(Vt_w[:2].T, index=wine.feature_names, columns=["PC1", "PC2"])
corr_check = np.corrcoef(np.column_stack([X_wine, Z_w[:, :2]]).T)[:13, 13:]                  # correlation of each feature with the scores
sd_w = X_wine.std(axis=0, ddof=1)                                                           # equal to 1 up to the factor sqrt(n/(n-1)): StandardScaler divides by the sd with ddof = 0
print(f"max | v_lj sqrt(lambda_j) / sd_l - corr(feature l, score j) | = {np.abs(Vt_w[:2].T * np.sqrt(lam_w[:2]) / sd_w[:, None] - corr_check).max():.1e}")
print("\nlargest loadings in absolute value (the sign of a whole component is arbitrary)")
print(load.reindex(load["PC1"].abs().sort_values(ascending=False).index).head(5).round(3).T.to_string())
print(load.reindex(load["PC2"].abs().sort_values(ascending=False).index).head(5).round(3).T.to_string())

# %% [markdown]
# The reading must be done with care. Loadings of correlated features are unstable (Section 13.7), the sign of every component is arbitrary, and a component is a statement about the *variance* of the sample, not about a cause: nothing in the algorithm says that "flavanoids" is a latent factor.
#
# ### 13.3.4 Centering and scaling
#
# PCA is defined through the covariance matrix, and that matrix depends on the **units** of the features: changing a length from meters to millimeters multiplies the variance of that feature by $10^6$ and moves the first component towards it. Centering is a different matter. Without it, the first singular vector tends to point at the mean of the data, because $\sum_i\lVert\mathbf{x}_i\rVert^2=\sum_i\lVert\mathbf{x}_i-\boldsymbol\mu\rVert^2+n\lVert\boldsymbol\mu\rVert^2$, which is the effect already seen in the photograph of Section 13.2.3 (the first singular value carried $91.5\%$ of the squared norm) and which Section 13.8 meets again in `TruncatedSVD`.

# %%
rows = []
for name, X_raw, X_std, feats in [("Iris", X_iris, StandardScaler().fit_transform(X_iris), iris.feature_names),
                                  ("Wine", wine.data, X_wine, wine.feature_names),
                                  ("Breast Cancer", bc.data, X_bc, bc.feature_names),
                                  ("Diabetes", X_dia, StandardScaler().fit_transform(X_dia), dia.feature_names)]:
    a, b = PCA().fit(X_raw), PCA().fit(X_std)
    j = np.argmax(np.abs(a.components_[0]))
    rows.append({"data": name, "largest/smallest sd": X_raw.std(axis=0).max() / X_raw.std(axis=0).min(), "PC1 share, raw": a.explained_variance_ratio_[0],
                 "PC1 share, standardized": b.explained_variance_ratio_[0], "PC1 raw is mostly": feats[j], "its loading": abs(a.components_[0][j])})
print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:.4f}"))

# %% [markdown]
# :::{admonition} Pitfall: PCA of raw features is PCA of the largest unit
# :class: warning
# On the raw Wine data the largest standard deviation (that of the proline content, in hundreds of milligrams per liter) is about $2500$ times the smallest; the first component *is* proline (loading $1.000$) and carries $99.8\%$ of the variance, and the other twelve features are invisible to it. On Breast Cancer the ratio is more than $2\times10^5$ and the first component, dominated by the worst area, carries $98.2\%$. On Iris, whose four features are all lengths in centimeters, the raw and the standardized analyses are both defensible and differ by a moderate amount ($92.5\%$ against $73.0\%$ for the first component); on Diabetes the features were already scaled by the data set's authors to the same standard deviation, and the two columns coincide.
# :::
#
# The rule of thumb is: **standardize** (that is, analyze the correlation matrix) when the features have different units or very different spreads, and keep the raw scale when all the features are measurements of the same kind and the difference in variance is information (pixels of an image, gene expressions in the same units). Both choices are modeling decisions, not defaults, and they must be made *before* looking at the components. In a pipeline the scaler is fitted on the training data only, like every other step (Chapter 5), as in all the experiments of Section 13.6.
#
# ### 13.3.5 Variance explained in the data sets of the book
#
# The explained variance ratios of the five sets are the first thing one computes. We use the standardized versions for Wine and Breast Cancer, the pixels in $[0,1]$ for Digits, and the data as given for Iris (four lengths in centimeters) and Diabetes. Three pixels of Digits are constant in all the images, so the matrix has rank $61$ and the last three eigenvalues are zero.

# %%
ratios = {name: PCA().fit(X).explained_variance_ratio_ for name, X in datasets.items()}
rows = []
for name, r in ratios.items():
    cum = np.cumsum(r)
    rows.append({"data": name, "p": len(r), "PC1": r[0], "PC2": r[1], "PC3": r[2], "first two": cum[1],
                 "k for 90%": int(np.searchsorted(cum, 0.90) + 1), "k for 95%": int(np.searchsorted(cum, 0.95) + 1), "k for 99%": int(np.searchsorted(cum, 0.99) + 1)})
print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:.4f}"))
print(f"\nDigits: rank of the centered matrix {np.linalg.matrix_rank(X_dig - X_dig.mean(axis=0))}, constant pixels: {int(np.sum(X_dig.std(axis=0) == 0))}")

# %% [markdown]
# The numbers differ a lot. Iris in centimeters is nearly one-dimensional ($92.5\%$ in the first component, $97.8\%$ in two), Wine and Diabetes need eight and seven components for $90\%$, Breast Cancer seven, and Digits needs twenty-one of its sixty-one: the "intrinsic dimension" of Digits is not small in the sense of a threshold on explained variance, although the nearest-neighbor accuracy of Section 4.7.3 saturates earlier. Section 13.5 compares the rules for choosing $k$; the first thing to know is that a fixed percentage of variance is a convention and not a result.

# %% [markdown]
# ## 13.4 A model for the noise: probabilistic PCA and random matrices
#
# PCA as derived above is a procedure, not a model: it does not say what the discarded directions *are*. This section gives it a probabilistic reading, which assigns a number to the discarded variance and a likelihood to held-out data, and then looks at what the eigenvalues of a sample covariance matrix do when there is nothing but noise.
#
# ### 13.4.1 Probabilistic PCA
#
# **Probabilistic PCA** (PPCA, Tipping and Bishop, 1999) assumes that the data are generated by $k$ latent factors that are mixed linearly and observed with isotropic noise:
# $$
# \mathbf{x}=\boldsymbol\mu+\mathbf{W}\mathbf{z}+\boldsymbol\varepsilon,\qquad \mathbf{z}\sim\mathcal{N}(\mathbf{0},\mathbf{I}_k),\quad\boldsymbol\varepsilon\sim\mathcal{N}(\mathbf{0},\sigma^2\mathbf{I}_p),\quad \mathbf{W}\in\mathbb{R}^{p\times k},\tag{13.4}
# $$
# so that $\mathbf{x}\sim\mathcal{N}(\boldsymbol\mu,\mathbf{C})$ with $\mathbf{C}=\mathbf{W}\mathbf{W}^\top+\sigma^2\mathbf{I}$: a covariance matrix that has $k$ directions of larger variance and $p-k$ directions with the same variance $\sigma^2$.
#
# :::{admonition} Theorem 13.6 (maximum likelihood estimate of PPCA)
# :class: tip
# Let $\lambda_1\ge\dots\ge\lambda_p$ be the eigenvalues of the sample covariance matrix $\mathbf{S}$ (computed with the divisor $n$, that is, the maximum likelihood one) with eigenvectors $\mathbf{v}_j$, and $k<p$. The maximum of the likelihood of $n$ independent examples is attained at
# $$
# \hat\sigma^2=\frac{1}{p-k}\sum_{j>k}\lambda_j,\qquad \hat{\mathbf{W}}=\mathbf{V}_k(\boldsymbol\Lambda_k-\hat\sigma^2\mathbf{I}_k)^{1/2}\mathbf{R},\tag{13.5}
# $$
# with $\mathbf{R}$ an arbitrary $k\times k$ orthogonal matrix (which changes $\mathbf{W}$ but not $\mathbf{C}$), and $\hat{\mathbf{\mu}}$ the sample mean. The maximum value of the average log-likelihood is $-\frac12\big[p\log2\pi+\sum_{j\le k}\log\lambda_j+(p-k)\log\hat\sigma^2+p\big]$.
# :::
#
# :::{admonition} Proof
# :class: dropdown
# The average log-likelihood is $-\frac12[p\log2\pi+\log\det\mathbf{C}+\mathrm{tr}(\mathbf{C}^{-1}\mathbf{S})]$. Tipping and Bishop show that every stationary point has $\mathbf{C}$ with the same eigenvectors as $\mathbf{S}$, and that the maximum is attained when the $k$ eigenvectors of the model are the *leading* ones (every other choice is a saddle point); we refer to their paper for these two steps and reproduce the computation of the optimal eigenvalues. If $\mathbf{C}$ has the eigenvectors $\mathbf{v}_j$ and eigenvalues $c_j$, then $\log\det\mathbf{C}+\mathrm{tr}(\mathbf{C}^{-1}\mathbf{S})=\sum_j(\log c_j+\lambda_j/c_j)$, where $c_j=\sigma^2+\lVert\text{column }j\text{ of }\mathbf{W}\rVert^2\ge\sigma^2$ for the $k$ directions of the model and $c_j=\sigma^2$ for the $p-k$ others. Each function $c\mapsto\log c+\lambda_j/c$ is minimized at $c=\lambda_j$, which gives $c_j=\lambda_j$ for the directions of the model (admissible because $\lambda_j\ge\hat\sigma^2$ for the leading ones), and for the others $\sigma^2$ minimizes $(p-k)\log\sigma^2+\sigma^{-2}\sum_{j>k}\lambda_j$, whose derivative vanishes at the mean of the discarded eigenvalues. Substituting gives the value stated. $\square$
# :::
#
# The theorem identifies the subspace of PPCA with the principal subspace, and gives a meaning to the part that PCA throws away: it is **noise with variance $\hat\sigma^2$ per direction**, the average of the discarded eigenvalues. The cell below checks the statement on Wine with $k=3$ against scikit-learn, which implements this model (its `noise_variance_`, `get_covariance` and `score` are exactly (13.5)), and verifies that perturbing $\sigma^2$ lowers the likelihood. (Scikit-learn computes the eigenvalues with the divisor $n-1$ instead of $n$, which multiplies all of them by the same factor and changes nothing else.)

# %%
k_ppca = 3
pca3 = PCA(k_ppca).fit(X_wine)
ev_all = PCA().fit(X_wine).explained_variance_                                  # eigenvalues with divisor n - 1
sigma2 = ev_all[k_ppca:].mean()
W_hat = pca3.components_.T * np.sqrt(np.maximum(pca3.explained_variance_ - sigma2, 0))
C_hat = W_hat @ W_hat.T + sigma2 * np.eye(13)
print(f"noise_variance_ {pca3.noise_variance_:.5f}  =  mean of the {13 - k_ppca} discarded eigenvalues {sigma2:.5f}")
print(f"max |get_covariance() - (W W' + sigma^2 I)| = {np.abs(pca3.get_covariance() - C_hat).max():.1e}")


def avg_loglik(Xd, C):
    """Average log-likelihood of the centered data under N(0, C)."""
    Xd = Xd - Xd.mean(axis=0)
    _, logdet = np.linalg.slogdet(C)
    quad = np.einsum("ij,jk,ik->i", Xd, np.linalg.inv(C), Xd)
    return -0.5 * (Xd.shape[1] * np.log(2 * np.pi) + logdet + quad.mean())


print(f"average log-likelihood: formula {avg_loglik(X_wine, C_hat):.4f},  PCA.score {pca3.score(X_wine):.4f}")
for factor in [0.5, 0.8, 1.0, 1.25, 2.0]:
    C_alt = pca3.components_.T @ np.diag(np.maximum(pca3.explained_variance_ - sigma2, 0)) @ pca3.components_ + factor * sigma2 * np.eye(13)
    print(f"  sigma^2 multiplied by {factor:4.2f}: average log-likelihood {avg_loglik(X_wine, C_alt):.4f}")

# %% [markdown]
# Two remarks. First, **factor analysis** is the same model with a *diagonal* noise covariance $\boldsymbol\Psi$ in place of $\sigma^2\mathbf{I}$: a different noise level for each feature, and no closed-form solution (it is estimated by EM, `sklearn.decomposition.FactorAnalysis`). The isotropic noise of PPCA is what makes the principal subspace the answer, and what makes the model wrong when the features have different noise levels, as in the likelihood experiment of Section 13.5.2. Second, the posterior mean of the latent variable is $\mathbb{E}[\mathbf{z}\mid\mathbf{x}]=(\mathbf{W}^\top\mathbf{W}+\sigma^2\mathbf{I})^{-1}\mathbf{W}^\top(\mathbf{x}-\boldsymbol\mu)$, which is the PCA score *shrunk* towards zero by the factor $(\lambda_j-\hat\sigma^2)/\lambda_j$ along each axis; it tends to the PCA score when $\hat\sigma^2\to0$.
#
# ### 13.4.2 The eigenvalues of pure noise: the Marchenko–Pastur law
#
# Suppose that the $n\times p$ matrix $\mathbf{X}$ has independent entries of mean $0$ and variance $\sigma^2$, so that the population covariance is $\sigma^2\mathbf{I}$ and *all* the true eigenvalues are equal to $\sigma^2$. One expects the sample eigenvalues of $\mathbf{S}=\mathbf{X}^\top\mathbf{X}/n$ to be close to $\sigma^2$; they are not, unless $p/n$ is small. The following theorem, which we state without proof, describes how they spread.
#
# :::{admonition} Theorem 13.7 (Marchenko–Pastur, 1967)
# :class: tip
# Let $n,p\to\infty$ with $p/n\to\gamma\in(0,1]$. The empirical distribution of the eigenvalues of $\mathbf{S}=\mathbf{X}^\top\mathbf{X}/n$ converges to the distribution with density
# $$
# f_\gamma(x)=\frac{\sqrt{(b-x)(x-a)}}{2\pi\gamma\sigma^2x},\qquad a=\sigma^2(1-\sqrt\gamma)^2\le x\le b=\sigma^2(1+\sqrt\gamma)^2,\tag{13.6}
# $$
# and the extreme eigenvalues converge to the edges $a$ and $b$ (for Gaussian entries, or entries with finite fourth moment).
# :::
#
# The spread is a **sampling effect that grows with $\gamma$**, and it is large: at $\gamma=0.5$ the interval is $[0.086,2.914]\sigma^2$, and at $\gamma=1$ it is $[0,4]\sigma^2$, so that the largest eigenvalue of pure noise is four times the true one. The simulation below is **constructed** (Gaussian noise with $\sigma^2=1$, the only controlled example in which the truth is known) and shows that the law describes finite samples well.

# %%
def mp_density(x, gamma, sigma2=1.0):
    a, b = sigma2 * (1 - np.sqrt(gamma)) ** 2, sigma2 * (1 + np.sqrt(gamma)) ** 2
    out = np.zeros_like(x)
    inside = (x > a) & (x < b)
    out[inside] = np.sqrt((b - x[inside]) * (x[inside] - a)) / (2 * np.pi * gamma * sigma2 * x[inside])
    return out


rng = np.random.default_rng(SEED)
cases = [(1000, 100), (1000, 500), (500, 500)]
eigs_mp = {}
rows = []
for n_, p_ in cases:
    Xn = rng.normal(size=(n_, p_))
    ev_ = np.linalg.eigvalsh(Xn.T @ Xn / n_)
    g = p_ / n_
    eigs_mp[(n_, p_)] = ev_
    rows.append({"n": n_, "p": p_, "gamma": g, "smallest eigenvalue": ev_[0], "edge a": (1 - np.sqrt(g)) ** 2, "largest eigenvalue": ev_[-1], "edge b": (1 + np.sqrt(g)) ** 2})
print("eigenvalues of X'X/n for pure Gaussian noise with sigma^2 = 1 (true value of every eigenvalue: 1)")
print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:.3f}"))


def figure_13_4():
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.3), sharey=True)
    for ax, (n_, p_) in zip(axes, cases):
        g = p_ / n_
        ax.hist(eigs_mp[(n_, p_)], bins=15 if p_ <= 100 else 40, density=True, color=SKY, edgecolor="white")
        xs = np.linspace(1e-3, (1 + np.sqrt(g)) ** 2 + 0.2, 600)
        ax.plot(xs, mp_density(xs, g), color=VERMILION, lw=2)
        ax.axvline(1, color="#444444", ls="--", lw=1)
        ax.set(xlabel="eigenvalue", title=f"$n$ = {n_}, $p$ = {p_}, $\\gamma$ = {g:.1f}")
        ax.set_ylim(0, 1.6)
    axes[0].set_ylabel("density")
    plt.tight_layout()
    plt.show()


figure_13_4()

# %% [markdown]
# **Figure 13.4.** Eigenvalues of the sample covariance matrix of constructed Gaussian noise (histogram) and the Marchenko–Pastur density (13.6) (red curve); the dashed line is the true value $1$ of all the eigenvalues. The spread around $1$ is not a property of the data: it is what a finite sample does to a covariance matrix in dimension $p$. For $\gamma=1$ the density is unbounded at $0$ (the vertical axis is cut).
#
# ### 13.4.3 When does a real direction rise above the noise?
#
# Add one real direction to the noise: the **spiked model**, with population covariance $\mathbf{I}+\theta\mathbf{v}\mathbf{v}^\top$ ($\mathbf{v}$ a unit vector, $\theta>0$ the strength of the signal). The Baik–Ben Arous–Péché phase transition (2005) says that, as $n,p\to\infty$ with $p/n\to\gamma$, there is a sharp threshold at $\theta=\sqrt\gamma$:
#
# - if $\theta\le\sqrt\gamma$ the largest sample eigenvalue converges to the edge $(1+\sqrt\gamma)^2$ of the noise, and the leading eigenvector is asymptotically *orthogonal* to $\mathbf{v}$: the direction cannot be recovered at all;
# - if $\theta>\sqrt\gamma$ the largest sample eigenvalue converges to $(1+\theta)(1+\gamma/\theta)$, which is larger than $1+\theta$ (the sample overestimates the variance of a real direction) and larger than the edge, and the squared cosine between the leading sample eigenvector and $\mathbf{v}$ converges to $(1-\gamma/\theta^2)/(1+\gamma/\theta)<1$.
#
# So even a real direction is estimated with an angle, which is large when it is only just above the threshold. The experiment is **constructed**, with $n=2000$ and $p=1000$ ($\gamma=0.5$, threshold $\sqrt{0.5}=0.707$), and averages $5$ independent samples for each $\theta$.

# %%
n_s, p_s = 2000, 1000
gam = p_s / n_s
rng = np.random.default_rng(SEED)
v_true = np.zeros(p_s)
v_true[0] = 1.0
rows = []
for theta in [0.3, 0.5, 0.7, 1.0, 2.0, 4.0]:
    top, cos2 = [], []
    for _ in range(5):
        Xs_ = rng.normal(size=(n_s, p_s))
        Xs_[:, 0] *= np.sqrt(1 + theta)                                              # covariance I + theta e_1 e_1'
        w_, V_ = np.linalg.eigh(Xs_.T @ Xs_ / n_s)
        top.append(w_[-1])
        cos2.append(V_[0, -1] ** 2)                                                  # squared cosine of the leading eigenvector with e_1
    pred_top = (1 + theta) * (1 + gam / theta) if theta > np.sqrt(gam) else (1 + np.sqrt(gam)) ** 2
    pred_cos2 = (1 - gam / theta ** 2) / (1 + gam / theta) if theta > np.sqrt(gam) else 0.0
    rows.append({"theta": theta, "above threshold": theta > np.sqrt(gam), "top eigenvalue": np.mean(top), "predicted": pred_top, "cos^2 with v": np.mean(cos2), "predicted cos^2": pred_cos2})
print(f"spiked model, n = {n_s}, p = {p_s}, gamma = {gam:.1f}, threshold sqrt(gamma) = {np.sqrt(gam):.3f}; mean of 5 samples")
print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:.3f}"))

# %% [markdown]
# Below the threshold the top eigenvalue sits at the edge of the noise whatever $\theta$ is, and the eigenvector is almost orthogonal to the true direction (the squared cosine is $0.002$ for $\theta=0.3$; it grows slowly as $\theta$ approaches the threshold, a finite-size effect, $0.054$ at $\theta=0.7$). Above it the top eigenvalue is larger than the true $1+\theta$ and the eigenvector is only partly aligned with the truth: for $\theta=2$ and $4$ the formulas are accurate to within $0.01$ for the cosine and $1\%$ for the eigenvalue, while at $\theta=1$, close to the threshold where the convergence is slowest, the predicted cosine ($0.333$) overestimates the observed one ($0.266$). Two lessons for real data: the eigenvalues of the noise cannot be compared with a flat line at the noise variance (the scree plots of Section 13.5 must be read against a *spread* of noise eigenvalues), and a weak direction that lies just above the threshold is estimated with a large error, which is the root of the instability of Section 13.7.

# %% [markdown]
# ## 13.5 How many components?
#
# PCA delivers all $p$ components; the choice of $k$ is up to us. There is no single answer, because the question has no single meaning: "$k$ such that the signal is separated from the noise", "$k$ such that the reconstruction of a *new* example is good", "$k$ such that a classifier built on the scores is accurate" and "$k$ that keeps a given share of the variance" are different problems. This section collects the rules in use, computes them on the real data sets, and shows where they disagree.
#
# ### 13.5.1 The rules
#
# 1. **Fraction of variance.** The smallest $k$ with $\sum_{j\le k}\lambda_j/\sum_j\lambda_j\ge$ a threshold ($90\%$, $95\%$, $99\%$). It is a convention, the one already tabulated in Section 13.3.5.
# 2. **Scree plot and elbow.** Plot $\lambda_j$ against $j$ and look for a sharp bend. Subjective, but informative: a clear elbow is a sign of structure.
# 3. **Kaiser's rule.** Keep the components with $\lambda_j$ larger than the average eigenvalue (for standardized features, larger than $1$). The rationale is that a component that explains less variance than one original feature adds nothing. Section 13.4.2 shows why it is too generous when the noise eigenvalues spread out.
# 4. **Parallel analysis** (Horn, 1965). Destroy the correlations by permuting independently each column of the data, which keeps every marginal distribution; compute the eigenvalues of the permuted data many times; keep the components whose eigenvalue exceeds the $95$th percentile of the corresponding permuted eigenvalue. It is a direct use of the lesson of Section 13.4.2: the comparison is against the *spread* of the noise.
# 5. **The Gavish–Donoho threshold** (2014). For data equal to a low-rank matrix plus i.i.d. noise of *unknown* level, the optimal hard threshold on the singular values (the one that minimizes the Frobenius error of the reconstruction of the signal) is $\tau=\omega(\beta)\,\mathrm{median}(\sigma_j)$, with $\beta=\min(n,p)/\max(n,p)$ and $\omega(\beta)\approx0.56\beta^3-0.95\beta^2+1.82\beta+1.43$; the components with $\sigma_j>\tau$ are kept.
# 6. **Cross-validation of held-out entries.** The right way to cross-validate PCA, which is not what one first tries (Section 13.5.2).
# 7. **Held-out likelihood of PPCA.** Choose $k$ that maximizes the average log-likelihood of the validation examples under the model of Section 13.4.1 (`PCA.score`).
#
# ### 13.5.2 Cross-validation of PCA is not obvious
#
# The natural idea is to fit PCA on the training examples and measure on the validation ones the reconstruction error $\lVert\mathbf{x}-\mathbf{V}_k\mathbf{V}_k^\top\mathbf{x}\rVert^2$ (centered). *It decreases as $k$ increases, always*, on training data (Theorem 13.5) and on validation data: for a fixed orthonormal $\mathbf{V}_k\subset\mathbf{V}_{k+1}$, the projection on a larger subspace cannot be farther from any point, and at $k=p$ the error is zero. The criterion rewards the model for being able to *read the answer*: the validation example is itself part of the input of the reconstruction. The remedy of Wold (1978) and Bro et al. (2008) is to hold out **entries** instead of examples: for a validation example $\mathbf{x}$ and a feature $j$, estimate the scores of $\mathbf{x}$ by least squares from the other $p-1$ features, with the loadings fitted on the training set, predict $\hat x_j=\mathbf{v}_{(j)}^\top\hat{\mathbf{z}}$, and average $(x_j-\hat x_j)^2$ over all the $n\times p$ held-out entries (the PRESS statistic). This error has a minimum, because a component that has no predictive content for the missing entry adds estimation noise to $\hat{\mathbf{z}}$.
#
# The next cell implements the rules and applies them to the data sets (Digits without its three constant pixels for the entry-wise criterion, since a constant column cannot be predicted from the others in any meaningful way; the PPCA likelihood is evaluated for at most $40$ components). The Iris data are the raw ones, as in the previous section.

# %%
def parallel_analysis(X, n_perm=200, q=95, seed=SEED):
    rng = np.random.default_rng(seed)
    p = X.shape[1]
    ev = np.linalg.eigvalsh(np.cov(X.T))[::-1]
    sims = np.empty((n_perm, p))
    for b in range(n_perm):
        Xp = np.column_stack([rng.permutation(X[:, j]) for j in range(p)])         # permute every column on its own
        sims[b] = np.linalg.eigvalsh(np.cov(Xp.T))[::-1]
    thr = np.percentile(sims, q, axis=0)
    return int(np.argmax(ev <= thr)) if np.any(ev <= thr) else p, ev, thr


def gavish_donoho(X):
    n, p = X.shape
    s = np.linalg.svd(X - X.mean(axis=0), compute_uv=False)
    beta = min(n, p) / max(n, p)
    omega = 0.56 * beta ** 3 - 0.95 * beta ** 2 + 1.82 * beta + 1.43
    return int(np.sum(s > omega * np.median(s)))


def press_curve(X, k_max, n_folds=10):
    """Entry-wise cross-validation: mean squared error of predicting each feature of held-out examples from the others, for k = 0..k_max."""
    n, p = X.shape
    err = np.zeros(k_max + 1)
    for tr, te in KFold(n_folds, shuffle=True, random_state=SEED).split(X):
        mu = X[tr].mean(axis=0)
        V = np.linalg.svd(X[tr] - mu, full_matrices=False)[2].T
        Xte = X[te] - mu
        for j in range(p):
            others = np.arange(p) != j
            for k in range(1, k_max + 1):
                A = V[:, :k][others]                                              # loadings of the p-1 observed features
                z = Xte[:, others] @ A @ np.linalg.pinv(A.T @ A)                   # least-squares scores from the observed features only
                err[k] += np.sum((Xte[:, j] - z @ V[j, :k]) ** 2)
            err[0] += np.sum(Xte[:, j] ** 2)
    return err / (n * p)


def reconstruction_curve(X, k_max, seed=SEED):
    """The tempting criterion: reconstruction error of validation examples projected on the training components (decreasing in k)."""
    idx = np.random.default_rng(seed).permutation(len(X))
    tr, te = idx[: int(0.75 * len(X))], idx[int(0.75 * len(X)):]
    mu = X[tr].mean(axis=0)
    V = np.linalg.svd(X[tr] - mu, full_matrices=False)[2].T
    Xte = X[te] - mu
    return np.array([np.mean(np.sum((Xte - Xte @ V[:, :k] @ V[:, :k].T) ** 2, axis=1)) for k in range(k_max + 1)])


def ppca_curve(X, k_max, n_folds=10):
    return np.array([np.mean([PCA(k).fit(X[tr]).score(X[te]) for tr, te in KFold(n_folds, shuffle=True, random_state=SEED).split(X)]) for k in range(1, k_max + 1)])


digits_nz = X_dig[:, X_dig.std(axis=0) > 0]
press_data = {"Iris": X_iris, "Wine": X_wine, "Breast Cancer": X_bc, "Diabetes": X_dia, "Digits": digits_nz}
kmax_press = {"Iris": 2, "Wine": 11, "Breast Cancer": 25, "Diabetes": 8, "Digits": 25}
press_res, recon_res, rules = {}, {}, []
for name, X in datasets.items():
    ev = np.linalg.eigvalsh(np.cov(X.T))[::-1]
    k_pa, ev_pa, thr_pa = parallel_analysis(X)
    kk = kmax_press[name]
    pr = press_curve(press_data[name], kk)
    rc = reconstruction_curve(press_data[name], kk)
    pp = ppca_curve(X, min(X.shape[1] - 1, 40))
    press_res[name], recon_res[name] = pr, rc
    rules.append({"data": name, "p": X.shape[1], "90% variance": int(np.searchsorted(np.cumsum(ev / ev.sum()), 0.9) + 1), "Kaiser": int(np.sum(ev > ev.mean())),
                  "parallel": k_pa, "Gavish-Donoho": gavish_donoho(X), "entry-wise CV": int(np.argmin(pr)), "PPCA likelihood": int(np.argmax(pp) + 1),
                  "(PPCA k_max)": len(pp)})
    if name in ("Wine", "Breast Cancer", "Digits"):
        globals()[f"_pa_{name.split()[0]}"] = (ev, thr_pa)
print(pd.DataFrame(rules).to_string(index=False))
print("\nheld-out reconstruction error decreasing in k on every data set:", {n: bool(np.all(np.diff(r) <= 1e-12)) for n, r in recon_res.items()})
print("entry-wise error, relative to k = 0 (first values):")
for name in ["Wine", "Breast Cancer", "Diabetes", "Digits"]:
    print(f"  {name:14s}", np.round(press_res[name][:12] / press_res[name][0], 3))

# %% [markdown]
# The rules do **not** agree, and the disagreement has a pattern. Fractions of variance and Kaiser's rule ask about the amount of variance, parallel analysis and Gavish–Donoho ask whether a component is distinguishable from noise: on Wine they agree on three, on Breast Cancer parallel analysis stops at five and the Gavish–Donoho threshold at thirteen, and on Digits they differ by more than a factor two. The entry-wise cross-validation, which measures the *predictive* content of the components, gives three for Wine and Diabetes, a minimum at fourteen for Breast Cancer (on a flat stretch that starts around seven) and at eighteen for Digits. The likelihood of PPCA nearly always chooses the largest $k$ allowed, because the isotropic noise of the model is a poor description of data whose discarded directions have very different variances (Section 13.4.1, second remark): it is a poor tool for this purpose on these data. The tempting criterion, the held-out reconstruction error, decreases with $k$ on all the data sets, as the theory says, and chooses $k=p$.
#
# The figure shows the scree plots with the thresholds of parallel analysis, and the entry-wise error curves.

# %%
def figure_13_5():
    fig, axes = plt.subplots(2, 3, figsize=(11.5, 6.4))
    for ax, name in zip(axes[0], ["Wine", "Breast Cancer", "Digits"]):
        ev, thr = globals()[f"_pa_{name.split()[0]}"]
        m = 20 if name != "Wine" else 13
        ax.plot(np.arange(1, m + 1), ev[:m], "o-", color=BLUE, ms=4, label="data")
        ax.plot(np.arange(1, m + 1), thr[:m], "s--", color=VERMILION, ms=3, lw=1.2, label="95th percentile, permuted")
        ax.axhline(ev.mean(), color="#555555", ls=":", lw=1.2, label="Kaiser (mean eigenvalue)")
        ax.set(xlabel="component", ylabel="eigenvalue", title=f"{name}", yscale="log")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        if name == "Wine":
            ax.legend(fontsize=8, frameon=False)
    for ax, name in zip(axes[1], ["Wine", "Breast Cancer", "Digits"]):
        pr = press_res[name]
        ax.plot(np.arange(len(pr)), pr / pr[0], "o-", color=GREEN, ms=4, label="held-out entries (PRESS)")
        rc = recon_res[name]
        ax.plot(np.arange(len(rc)), rc / rc[0], "s--", color=ORANGE, ms=3, lw=1.2, label="held-out reconstruction")
        ax.axvline(np.argmin(pr), color=GREEN, lw=1, alpha=0.6)
        ax.set(xlabel="number of components $k$", ylabel="error relative to $k$ = 0", ylim=(0, 1.05))
        if name == "Wine":
            ax.legend(fontsize=8, frameon=False)
    plt.tight_layout()
    plt.show()


figure_13_5()

# %% [markdown]
# **Figure 13.5.** Top: eigenvalues (log scale) against the permuted-data threshold of parallel analysis and Kaiser's line; the Wine and Breast Cancer eigenvalues cross the threshold quickly, those of Digits much later. Bottom: the entry-wise error (green) has a minimum, shown by the vertical line, while the held-out reconstruction error of validation examples (orange, dashed) decreases for all $k$ and cannot choose.
#
# ### 13.5.3 What to do in practice
#
# When PCA is a step of a larger pipeline, **the downstream task chooses $k$**: treat $k$ as a hyperparameter and tune it by cross-validation of the final metric (accuracy, RMSE), with the scaler and the PCA inside the pipeline; Section 13.6 does this on Breast Cancer, Digits and Diabetes. When PCA is used to *describe* data, report the scree plot with a reference (permuted or Marchenko–Pastur), state the criterion, and show that the conclusions do not depend on it. When PCA is used to denoise or compress, the target is a reconstruction error that is measured against the *clean* signal or at the cost of bits, as in Sections 13.2.3 and 13.6.7. In no case should one pick $k$ from the held-out reconstruction error of the whole example, and in no case is "$90\%$ of the variance" an answer to the question of how many components there are.

# %% [markdown]
# ## 13.6 Using PCA
#
# ### 13.6.1 Looking at the data: Digits and the eigen-digits
#
# The first use of PCA is to *look*. Projecting the $64$-dimensional images on the plane of the first two components gives a picture that can be drawn; the labels are used only to color the points and to place the class averages.

# %%
pca_d = PCA().fit(X_dig)
Z_d = pca_d.transform(X_dig)
print(f"explained variance of the first two components of Digits: {pca_d.explained_variance_ratio_[:2].sum():.3f}")


def figure_13_6():
    fig = plt.figure(figsize=(11.5, 4.9))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.15, 1.0], wspace=0.12)
    ax = fig.add_subplot(gs[0])
    for c in range(10):
        ax.scatter(*Z_d[y_dig == c, :2].T, s=7, color=CLASS_COLORS[c], alpha=0.55)
    for c in range(10):
        ax.text(*Z_d[y_dig == c, :2].mean(axis=0), str(c), fontsize=15, fontweight="bold", ha="center", va="center",
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec=CLASS_COLORS[c], lw=1.2, alpha=0.9))
    ax.set(xlabel=f"PC1 ({pca_d.explained_variance_ratio_[0]:.1%})", ylabel=f"PC2 ({pca_d.explained_variance_ratio_[1]:.1%})", title="(a) the 1797 digits in the first two components")
    sub = gs[1].subgridspec(3, 4, wspace=0.05, hspace=0.25)
    for j in range(12):
        ax = fig.add_subplot(sub[j // 4, j % 4])
        img = pca_d.mean_ if j == 0 else pca_d.components_[j - 1]
        lim = np.abs(img).max()
        ax.imshow(img.reshape(8, 8), cmap="gray" if j == 0 else "RdBu_r", vmin=0 if j == 0 else -lim, vmax=1 if j == 0 else lim)
        ax.set_title("mean" if j == 0 else f"PC{j}", fontsize=9)
        ax.axis("off")
    fig.text(0.74, 0.94, "(b) the mean and the first 11 principal axes", ha="center", fontsize=12)
    plt.show()


figure_13_6()

# %% [markdown]
# **Figure 13.6.** (a) The $1797$ digits in the plane of the first two principal components, which keep only $28.5\%$ of the variance; the numbers mark the class averages. (b) The mean image and the first eleven principal axes, drawn as $8\times8$ images (red: positive weights, blue: negative). The 0's, 4's and 6's form compact groups, the 1's and 7's and the 5's, 8's and 9's overlap in the middle: a plane is not enough to separate ten classes (the accuracy of $5$-NN on these two coordinates is $0.62$, Section 13.6.3), but it already shows which digits resemble each other. Each principal axis is itself an image, an *eigen-digit*, and a digit is approximated by the mean image plus a weighted sum of them.
#
# Figure 13.7 shows what the number of components means in pixels. Eight digits are reconstructed with $k=2,5,10,20,40$ components, $\hat{\mathbf{x}}=\boldsymbol\mu+\mathbf{V}_k\mathbf{V}_k^\top(\mathbf{x}-\boldsymbol\mu)$.

# %%
ks_show = [2, 5, 10, 20, 40]


def figure_13_7():
    rng = np.random.default_rng(SEED)
    show = rng.choice(len(X_dig), 8, replace=False)
    fig, axes = plt.subplots(1 + len(ks_show), 8, figsize=(9.6, 7.0))
    for r, k in enumerate([None] + ks_show):
        rec = X_dig[show] if k is None else pca_d.mean_ + (X_dig[show] - pca_d.mean_) @ pca_d.components_[:k].T @ pca_d.components_[:k]
        for c in range(8):
            axes[r, c].imshow(rec[c].reshape(8, 8), cmap="gray_r", vmin=0, vmax=1)
            axes[r, c].axis("off")
        axes[r, 0].text(-0.15, 0.5, "original" if k is None else f"k = {k}", transform=axes[r, 0].transAxes, ha="right", va="center", fontsize=10)
    plt.tight_layout()
    plt.show()


figure_13_7()
rel = [np.sum((X_dig - X_dig.mean(axis=0) - (pca_d.transform(X_dig)[:, :k]) @ pca_d.components_[:k]) ** 2) / np.sum((X_dig - X_dig.mean(axis=0)) ** 2) for k in ks_show]
print("relative squared reconstruction error of the whole data set at k =", ks_show, ":", np.round(rel, 4))

# %% [markdown]
# **Figure 13.7.** Eight digits of the data set (top row) reconstructed with $k=2,5,10,20,40$ principal components. With two components every digit is a blurred average; with ten the identity of each digit is clear; with forty the images are visually indistinguishable from the originals. The relative squared reconstruction errors of the whole data set are $71.5\%$, $45.5\%$, $26.2\%$, $10.6\%$ and $1.2\%$.
#
# ### 13.6.2 Principal component regression and ridge regression
#
# **Principal component regression** (PCR) fits a linear model on the first $k$ scores: $\hat y=\bar y+\mathbf{z}^\top\hat{\boldsymbol\beta}$ with $\mathbf{z}=\mathbf{V}_k^\top(\mathbf{x}-\boldsymbol\mu)$ and $\hat{\boldsymbol\beta}$ the least-squares coefficients. Chapter 6 controlled the variance of least squares by shrinking the weights (ridge); PCR does it by *deleting* directions. The two are closer than they look.
#
# :::{admonition} Proposition 13.8 (spectral filters)
# :class: tip
# Let $\mathbf{X}_c=\mathbf{U}\boldsymbol\Sigma\mathbf{V}^\top$ be the thin SVD of the centered training matrix of rank $r$ and $\mathbf{y}_c=\mathbf{y}-\bar y\mathbf{1}$. The fitted values on the training set are $\sum_{j\le r}f_j\,(\mathbf{u}_j^\top\mathbf{y}_c)\,\mathbf{u}_j$, with the **filter factors**
# $$
# f_j=1\ \ \text{(least squares)},\qquad f_j=\frac{\sigma_j^2}{\sigma_j^2+\lambda}\ \ \text{(ridge)},\qquad f_j=\mathbb{1}[j\le k]\ \ \text{(PCR with }k\text{ components)}.\tag{13.7}
# $$
# :::
#
# *Proof.* For least squares the fitted values are the orthogonal projection of $\mathbf{y}_c$ on the column space of $\mathbf{X}_c$, which is spanned by the orthonormal vectors $\mathbf{u}_j$. For ridge regression this is Proposition 6.4. For PCR the matrix of the scores is $\mathbf{Z}_k=\mathbf{X}_c\mathbf{V}_k=\mathbf{U}_k\boldsymbol\Sigma_k$, whose columns span the same space as those of $\mathbf{U}_k$, so the fitted values are the projection $\mathbf{U}_k\mathbf{U}_k^\top\mathbf{y}_c$. $\square$
#
# The three methods are therefore the same operation in the singular basis, with a different profile of the filter: ridge decays smoothly at the scale of $\lambda$, PCR is a step at $k$. Both decide how much of the direction $\mathbf{u}_j$ to keep from $\sigma_j$ *alone*: a direction with a large $\sigma_j$ that is unrelated to $\mathbf{y}$ is kept, and one with a small $\sigma_j$ that would predict $\mathbf{y}$ well is shrunk or removed. We test both on Diabetes with the training and test sets of Chapter 6, choosing $\lambda$ and $k$ by $10$-fold cross-validation on the training set.

# %%
Xtr_d, Xte_d, ytr_d, yte_d = train_test_split(X_dia, y_dia, test_size=0.25, random_state=SEED)        # the split of Chapter 6
rmse = lambda m, A, b: np.sqrt(np.mean((m.predict(A) - b) ** 2))
cv10 = KFold(10, shuffle=True, random_state=SEED)
ols = LinearRegression().fit(Xtr_d, ytr_d)
rcv = GridSearchCV(Ridge(), {"alpha": np.logspace(-4, 1, 60)}, cv=cv10, scoring="neg_mean_squared_error").fit(Xtr_d, ytr_d)
print(f"training {len(Xtr_d)}, test {len(Xte_d)};  OLS test RMSE {rmse(ols, Xte_d, yte_d):.2f};  ridge (alpha = {rcv.best_params_['alpha']:.4f} by 10-fold CV) test RMSE {rmse(rcv.best_estimator_, Xte_d, yte_d):.2f}")
rows = []
for k in range(1, 11):
    pipe = make_pipeline(PCA(k), LinearRegression())
    cv_rmse = np.sqrt(-cross_val_score(pipe, Xtr_d, ytr_d, cv=cv10, scoring="neg_mean_squared_error").mean())
    rows.append({"k": k, "CV RMSE": cv_rmse, "test RMSE": rmse(pipe.fit(Xtr_d, ytr_d), Xte_d, yte_d)})
pcr = pd.DataFrame(rows)
print(pcr.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
k_pcr = int(pcr.loc[pcr["CV RMSE"].idxmin(), "k"])
print(f"k chosen by cross-validation: {k_pcr}, test RMSE {pcr.loc[pcr['k'] == k_pcr, 'test RMSE'].item():.2f}")

# the spectral filters: ridge multiplies the component along u_j by sigma_j^2/(sigma_j^2 + alpha), PCR by 1 (j <= k) or 0 (j > k)
Xc_tr = Xtr_d - Xtr_d.mean(axis=0)
U_d, s_d, Vt_d = np.linalg.svd(Xc_tr, full_matrices=False)
yc = ytr_d - ytr_d.mean()
alpha_cv = rcv.best_params_["alpha"]
fit_ridge_svd = U_d @ ((s_d ** 2 / (s_d ** 2 + alpha_cv)) * (U_d.T @ yc))
fit_pcr_svd = U_d[:, :k_pcr] @ (U_d[:, :k_pcr].T @ yc)
fit_pcr_sk = make_pipeline(PCA(k_pcr), LinearRegression()).fit(Xtr_d, ytr_d).predict(Xtr_d) - ytr_d.mean()
print(f"\nmax |ridge fitted values - SVD formula| = {np.abs(rcv.best_estimator_.predict(Xtr_d) - ytr_d.mean() - fit_ridge_svd).max():.1e};   max |PCR fitted values - SVD formula| = {np.abs(fit_pcr_sk - fit_pcr_svd).max():.1e}")
scores_tr = PCA().fit(Xtr_d).transform(Xtr_d)
tab = pd.DataFrame({"j": np.arange(1, 11), "sigma_j^2": s_d ** 2, "ridge factor": s_d ** 2 / (s_d ** 2 + alpha_cv), f"PCR (k={k_pcr})": (np.arange(10) < k_pcr).astype(float),
                    "corr(y, PC_j)": [np.corrcoef(scores_tr[:, j], ytr_d)[0, 1] for j in range(10)]})
print(tab.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

# %% [markdown]
# The two SVD formulas reproduce the fitted values of ridge and of the PCR pipeline to rounding. The results are the same within the precision of the experiment: the test RMSE is $53.37$ for least squares, $53.10$ for ridge and $53.22$ for PCR with the $7$ components chosen by cross-validation. The test RMSE of PCR is lower for $k=4$ and $5$ ($52.48$ and $52.46$), but the cross-validation does not choose them (its RMSE is $56.60$ and $56.76$ against $55.56$ for $k=7$), and the differences between all these numbers are smaller than the sampling error of a test set of $111$ patients. The honest conclusion is that on this problem truncation gains nothing over ridge or over least squares: $p=10$ features and $331$ patients leave little variance to remove, as already found in Chapter 6.
#
# The table of filters shows why the two differ. Ridge with the chosen $\lambda$ barely touches the first eight directions (factors above $0.86$) and shrinks only the last two, whose $\sigma_j^2$ are $0.058$ and $0.007$ (factors $0.53$ and $0.12$); PCR with $k=7$ removes the last three outright, including the eighth direction that ridge keeps at $0.87$. The last column shows that the order of the variance is not the order of relevance: the correlation of the response with the first score is $0.54$, but the fourth score ($-0.31$) is more related to it than the second ($-0.23$) and the third ($0.22$), and the fifth is not related at all ($-0.005$). A method that ranks the directions by $\sigma_j$ cannot know this, which is the subject of Section 13.6.4.
#
# ### 13.6.3 PCA before a classifier
#
# PCA is often placed in front of a classifier to reduce the dimension, remove collinearity and shorten the computation. The number $k$ is then a hyperparameter of the pipeline, tuned by cross-validation of the final metric, with the scaler and the PCA **inside** the pipeline so that they are fitted on the training part of each fold (Chapter 5). Two experiments: logistic regression on Breast Cancer (standardized inside the pipeline) and $5$-NN and logistic regression on Digits.

# %%
Xb_tr, Xb_te, yb_tr, yb_te = train_test_split(bc.data, 1 - bc.target, test_size=0.25, random_state=SEED, stratify=bc.target)
cv10s = KFold(10, shuffle=True, random_state=SEED)
rows = []
for k in [1, 2, 3, 5, 10, 15, 20, 30]:
    pipe = make_pipeline(StandardScaler(), PCA(k), LogisticRegression(C=1, max_iter=5000))
    rows.append({"k": k, "CV accuracy": cross_val_score(pipe, Xb_tr, yb_tr, cv=cv10s).mean(), "test accuracy": pipe.fit(Xb_tr, yb_tr).score(Xb_te, yb_te)})
full = make_pipeline(StandardScaler(), LogisticRegression(C=1, max_iter=5000))
rows.append({"k": "30 (no PCA)", "CV accuracy": cross_val_score(full, Xb_tr, yb_tr, cv=cv10s).mean(), "test accuracy": full.fit(Xb_tr, yb_tr).score(Xb_te, yb_te)})
print(f"Breast Cancer, scaler -> PCA(k) -> logistic regression; {len(Xb_tr)} training, {len(Xb_te)} test examples")
print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:.4f}"))

Xd_tr, Xd_te, yd_tr, yd_te = train_test_split(X_dig, y_dig, test_size=0.25, random_state=SEED, stratify=y_dig)
rows = []
cv5s = KFold(5, shuffle=True, random_state=SEED)
for k in [2, 5, 10, 20, 30, 40, 61]:
    row = {"k": k}
    for cname, clf in [("5-NN", KNeighborsClassifier(5)), ("logistic", LogisticRegression(C=10, max_iter=5000))]:
        pipe = make_pipeline(PCA(k), clf)
        row[f"{cname} CV"] = cross_val_score(pipe, Xd_tr, yd_tr, cv=cv5s).mean()
        row[f"{cname} test"] = pipe.fit(Xd_tr, yd_tr).score(Xd_te, yd_te)
    rows.append(row)
row = {"k": "64 (no PCA)"}
for cname, clf in [("5-NN", KNeighborsClassifier(5)), ("logistic", LogisticRegression(C=10, max_iter=5000))]:
    row[f"{cname} CV"] = cross_val_score(clf, Xd_tr, yd_tr, cv=cv5s).mean()
    row[f"{cname} test"] = clf.fit(Xd_tr, yd_tr).score(Xd_te, yd_te)
rows.append(row)
print(f"\nDigits (pixels in [0,1]), PCA(k) -> classifier; {len(Xd_tr)} training, {len(Xd_te)} test examples")
print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:.4f}"))

# %% [markdown]
# On Breast Cancer the cross-validated accuracy rises from $0.913$ with one component to $0.979$ with ten, and the logistic regression on all thirty standardized features, already well regularized, is no better ($0.974$ in cross-validation, $0.986$ on the test set, the same as with fifteen or more components): PCA brings no gain in accuracy, only a smaller model. On Digits the $5$-NN classifier reaches its full accuracy with twenty to thirty components (cross-validated $0.982$–$0.984$ against $0.983$ with all $64$ pixels), which is the statement of Section 4.7.3 now measured with a proper validation, and with $61$ components it is *identical* to the full one because a rotation preserves distances. Logistic regression needs many more components ($0.930$ with ten, $0.969$ with sixty-one): the class information of Digits is spread over many directions, and the linear classifier cannot compensate for the ones that are dropped, while the neighbors do not need them. The test accuracies are shown for reference; the choice of $k$ belongs to the cross-validation columns.
#
# ### 13.6.4 Variance is not relevance
#
# PCA never sees the response or the labels. It keeps the directions in which the data vary, and nothing guarantees that the variable we want to predict varies along them. Here is a **constructed** example in which this happens in the most extreme way: two Gaussian clouds, elongated along $\mathbf{u}=(1,1)/\sqrt2$ (standard deviation $3$), that differ only along the orthogonal direction $\mathbf{v}=(-1,1)/\sqrt2$ (means $\mp1$, standard deviation $0.5$). The Bayes error is $1-\Phi(2)=2.3\%$.

# %%
def make_oblique(n, rng):
    """CONSTRUCTED data: a cloud elongated along u = (1,1)/sqrt(2) (sd 3); the two classes differ only along v = (-1,1)/sqrt(2) (means -1, +1, sd 0.5)."""
    u, v = np.array([1.0, 1.0]) / np.sqrt(2), np.array([-1.0, 1.0]) / np.sqrt(2)
    y = rng.integers(0, 2, n)
    z = rng.normal(size=(n, 2))
    return np.outer(z[:, 0] * 3.0, u) + np.outer((2 * y - 1) * 1.0 + z[:, 1] * 0.5, v), y


rng = np.random.default_rng(SEED)
Xo_tr, yo_tr = make_oblique(200, rng)
Xo_te, yo_te = make_oblique(20000, rng)
pca_o = PCA().fit(Xo_tr)
Zo_tr, Zo_te = pca_o.transform(Xo_tr), pca_o.transform(Xo_te)
print("principal axes (rows):", np.round(pca_o.components_, 3).tolist(), " variance ratios:", ", ".join(f"{r:.3f}" for r in pca_o.explained_variance_ratio_))
print("correlation of the class with PC1, PC2:", ", ".join(f"{np.corrcoef(Zo_tr[:, j], yo_tr)[0, 1]:.3f}" for j in range(2)))
rows = []
for d in [1, 2, 4, 8, None]:
    rows.append({"tree depth": "None" if d is None else d,
                 "tree on (x1, x2)": DecisionTreeClassifier(max_depth=d, random_state=SEED).fit(Xo_tr, yo_tr).score(Xo_te, yo_te),
                 "tree on PCA scores": DecisionTreeClassifier(max_depth=d, random_state=SEED).fit(Zo_tr, yo_tr).score(Zo_te, yo_te)})
print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:.3f}"))
print(f"logistic on (x1, x2): {LogisticRegression().fit(Xo_tr, yo_tr).score(Xo_te, yo_te):.3f};  on the first PC only: {LogisticRegression().fit(Zo_tr[:, :1], yo_tr).score(Zo_te[:, :1], yo_te):.3f};  on both PCs: {LogisticRegression().fit(Zo_tr, yo_tr).score(Zo_te, yo_te):.3f};  LDA: {LinearDiscriminantAnalysis().fit(Xo_tr, yo_tr).score(Xo_te, yo_te):.3f};  Bayes rate {norm.cdf(2.0):.3f}")


def figure_13_8():
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.2))
    ax = axes[0]
    for c, col in enumerate([BLUE, ORANGE]):
        ax.scatter(*Xo_tr[yo_tr == c].T, s=16, color=col, alpha=0.8, label=f"class {c}")
    for j, col in enumerate([VERMILION, GREEN]):
        ax.annotate("", xy=pca_o.components_[j] * 4.5 * (1 if j == 0 else 1.0), xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color=col, lw=2.2))
        ax.text(*(pca_o.components_[j] * 4.9), f"PC{j + 1}", color=col, fontsize=10)
    ax.set(xlabel="$x_1$", ylabel="$x_2$", title="(a) the data and the principal axes", xlim=(-8, 8), ylim=(-8, 8))
    ax.set_aspect("equal")
    ax.legend(fontsize=8, frameon=False, loc="lower right")
    ax = axes[1]
    for c, col in enumerate([BLUE, ORANGE]):
        ax.scatter(*Zo_tr[yo_tr == c].T, s=16, color=col, alpha=0.8)
    ax.set(xlabel="PC1 (86% of the variance, no class information)", ylabel="PC2 (14%, all the class information)", title="(b) the scores", xlim=(-9, 9), ylim=(-4, 4))
    ax.set_aspect("equal")
    plt.tight_layout()
    plt.show()


figure_13_8()

# %% [markdown]
# **Figure 13.8.** The constructed example. (a) The two classes (colors) and the principal axes: the first, along the long direction of the cloud, carries $86.5\%$ of the variance and none of the class information. (b) In the coordinates of the scores the classes are separated by the *second* component.
#
# The first principal component is correlated with the class at $-0.03$ and the second at $-0.91$. A logistic regression on the first component alone is at chance ($0.504$); on both components or on the original coordinates it reaches $0.976$, close to the Bayes rate $0.977$, and so does linear discriminant analysis, which uses the labels. Reducing the dimension of this data set by PCA to $k=1$ destroys the problem. Choosing $k$ by the explained variance, as in Section 13.5, would have kept exactly the useless component.
#
# The same example shows the other side of the coin, which we use in the next section. A tree on the original coordinates must approximate the oblique boundary by a staircase and needs depth four to reach $0.905$ (and $0.926$ at full depth), while a depth-one tree on the principal scores, which cuts the second component at zero, reaches $0.976$. The rotation helps because the boundary happens to be aligned with a principal axis, and PCA found that axis without knowing the labels; in the previous paragraph it was the first component that was useless. Whether the rotation helps depends on the data, not on the method.
#
# *Supervised* directions are the remedy when the labels are available: linear discriminant analysis for classification and partial least squares for regression choose the directions by their relation to the response instead of by their variance. They belong to the methods of Chapters 6 and 10 and to the further reading below; PCA is the right tool when no response is available, or when the response is to be found in the large-variance directions.
#
# ### 13.6.5 A rotation for trees
#
# Section 11.5.4 pointed out that trees cut parallel to the axes and that an oblique boundary becomes a staircase, and the example above shows that rotating the features may cure this. The principal axes are a natural rotation, since they are free of correlation between the coordinates. Does it help on real data? The experiment compares, with $5$-fold cross-validation repeated three times, the same model on the standardized features and on **all** the principal scores (a pure rotation, no dimension reduction), for a depth-$4$ tree, a random forest and boosted trees of depth $2$.

# %%
cv_rep = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=SEED)
models = {"tree (depth 4)": lambda: DecisionTreeClassifier(max_depth=4, random_state=SEED),
          "random forest": lambda: RandomForestClassifier(200, random_state=SEED),
          "boosted trees (depth 2)": lambda: HistGradientBoostingClassifier(max_depth=2, max_iter=100, random_state=SEED)}
tasks = {"Iris": (X_iris, y_iris), "Wine": (wine.data, y_wine), "Breast Cancer": (bc.data, y_bc), "Digits": (X_dig, y_dig)}
rows = []
for dname, (X_, y_) in tasks.items():
    for mname, make in models.items():
        a = cross_val_score(make_pipeline(StandardScaler(), make()), X_, y_, cv=cv_rep)
        b = cross_val_score(make_pipeline(StandardScaler(), PCA(), make()), X_, y_, cv=cv_rep)
        d = b - a
        rows.append({"data": dname, "model": mname, "raw features": a.mean(), "PCA-rotated": b.mean(), "difference": d.mean(), "se of difference": d.std(ddof=1) / np.sqrt(len(d))})
print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:.4f}"))

# %% [markdown]
# The answer is **no, in general**. The rotation lowers the accuracy of the random forest on every data set (by $0.013$ on Iris and Wine, $0.024$ on Breast Cancer, $0.015$ on Digits) and of the boosted trees on three of four; it helps a single shallow tree on Wine ($+0.032$) and does nothing on Breast Cancer, and it ruins the tree on Digits ($-0.087$). (The column *se of difference* treats the fifteen folds as independent, which they are not: it is a rough scale of the fluctuation, not a confidence interval. Only the forest on Breast Cancer and on Digits, and the tree on Digits, are well beyond it.) The reasons are what Section 13.6.4 would predict. The original features have a meaning that the trees exploit, such as a single pixel or a single chemical measurement that is informative by itself, and a principal score mixes all of them; and the rotation is chosen without the labels, so it need not align with any boundary. The constructed example is the case in which it does. A rotation that uses the labels (a tree whose cuts are linear combinations of the features, an *oblique forest*) is the consistent alternative; it is more expensive and outside the scope of the book.
#
# ### 13.6.6 Whitening
#
# The scores have variances $\lambda_1,\dots,\lambda_k$; **whitening** divides each by $\sqrt{\lambda_j}$, $z_j=\mathbf{v}_j^\top(\mathbf{x}-\boldsymbol\mu)/\sqrt{\lambda_j}$, so that the covariance matrix of the new coordinates is the identity (`PCA(whiten=True)`). The Euclidean distance between whitened examples is the **Mahalanobis distance** of the originals: $\lVert\mathbf{z}-\mathbf{z}'\rVert^2=(\mathbf{x}-\mathbf{x}')^\top\mathbf{V}\boldsymbol\Lambda^{-1}\mathbf{V}^\top(\mathbf{x}-\mathbf{x}')=(\mathbf{x}-\mathbf{x}')^\top\mathbf{S}^{-1}(\mathbf{x}-\mathbf{x}')$. (Rotating back with $\mathbf{V}$ gives the *ZCA* whitening, the one closest to the original coordinates.) Giving the same weight to every direction sounds attractive for distance-based methods; the weak directions, however, are those with the smallest signal-to-noise ratio, and whitening amplifies exactly them. The experiment uses $5$-NN with the standardized features, with the full rotation (distances are unchanged), and with the whitened features, and $k$-means on Wine.

# %%
rows = []
cvw = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=SEED)
for dname, (X_, y_) in tasks.items():
    ncomp = 60 if dname == "Digits" else None                                       # Digits has rank 61 and constant pixels: drop the zero-variance directions
    scores_w = {}
    scores_w["standardized"] = cross_val_score(make_pipeline(StandardScaler(), KNeighborsClassifier(5)), X_, y_, cv=cvw).mean()
    scores_w["rotated (all)"] = cross_val_score(make_pipeline(StandardScaler(), PCA(ncomp), KNeighborsClassifier(5)), X_, y_, cv=cvw).mean()
    scores_w["whitened (all)"] = cross_val_score(make_pipeline(StandardScaler(), PCA(ncomp, whiten=True), KNeighborsClassifier(5)), X_, y_, cv=cvw).mean()
    rows.append({"data": dname, **scores_w})
print("5-NN accuracy (5-fold x 3 repeats)")
print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:.4f}"))
Xw_std = X_wine
Xw_white = PCA(whiten=True).fit_transform(X_wine)
for nm, Zk in [("standardized", Xw_std), ("whitened", Xw_white)]:
    print(f"Wine, k-means with 3 clusters on the {nm} features: adjusted Rand index {adjusted_rand_score(y_wine, KMeans(3, n_init=10, random_state=SEED).fit_predict(Zk)):.3f}")
S_w = np.cov(X_wine.T)
dvec = X_wine[0] - X_wine[5]
print(f"squared Mahalanobis distance {dvec @ np.linalg.inv(S_w) @ dvec:.4f}  =  squared Euclidean distance after whitening {np.sum((Xw_white[0] - Xw_white[5]) ** 2):.4f}")
print(f"covariance of the whitened Wine data: max |cov - I| = {np.abs(np.cov(Xw_white.T) - np.eye(13)).max():.1e}")

# %% [markdown]
# The rotation changes nothing, as it must (the accuracies of the first two columns coincide to all digits), and whitening *lowers* the accuracy on every data set: from $0.962$ to $0.882$ on Iris, from $0.967$ to $0.815$ on Breast Cancer, from $0.966$ to $0.931$ on Wine and from $0.976$ to $0.947$ on Digits; $k$-means on Wine falls from an adjusted Rand index of $0.897$ to $0.811$. The Mahalanobis identity holds to all printed digits and the whitened covariance is the identity to rounding. Whitening is the right preprocessing for methods that assume uncorrelated, unit-variance inputs (independent component analysis, some initialization and optimization schemes of neural networks), but not a default for distance-based methods, and if it is used the discarded directions must be discarded *before* the division, or the noise directions come to dominate the distance.
#
# ### 13.6.7 Denoising
#
# Suppose that we observe $\mathbf{x}=\mathbf{s}+\boldsymbol\varepsilon$, a clean example $\mathbf{s}$ plus noise of variance $\sigma^2$ in every direction, and reconstruct $\mathbf{s}$ by projecting on the first $k$ principal axes of the *clean* signal. In a direction $\mathbf{v}_j$ that is kept, the reconstruction contains the signal exactly and the noise of that coordinate, with mean squared error $\sigma^2$; in a direction that is discarded the error is the signal variance $\lambda_j$ lost. The expected squared error is
# $$
# \mathbb{E}\lVert\hat{\mathbf{s}}_k-\mathbf{s}\rVert^2=k\sigma^2+\sum_{j>k}\lambda_j,\tag{13.8}
# $$
# which decreases when a direction is added if and only if $\lambda_j>\sigma^2$: the optimal number of components is the number of directions whose *signal* variance exceeds the noise variance. (In practice the axes and eigenvalues are estimated from the noisy data, whose eigenvalues are inflated by the noise, as in Section 13.4.2; (13.8) is a guide, not an exact formula.)
#
# We test it on Digits. The noise is **constructed**: independent Gaussian noise with standard deviation $0.3$ ($\sigma^2=0.09$ per pixel, an expected squared error of $64\times0.09=5.76$ per image) is added to the pixels, which are in $[0,1]$. PCA is fitted on the *noisy* training images, as one would have to do in practice; $k$ is chosen on a validation part of the training set, for which the clean images are used as the target, and the final model is refitted on the whole noisy training set and evaluated once on the noisy test images against the clean ones.

# %%
noise_sd = 0.3
rng = np.random.default_rng(SEED)
N_tr = Xd_tr + noise_sd * rng.normal(size=Xd_tr.shape)                  # constructed noise, added to the training images of Section 13.6.3
N_te = Xd_te + noise_sd * rng.normal(size=Xd_te.shape)
perm = np.random.default_rng(SEED + 1).permutation(len(Xd_tr))
fit_idx, val_idx = perm[:1010], perm[1010:]                              # fit on 1010 noisy images, validate on 337
img_mse = lambda A, B: np.mean(np.sum((A - B) ** 2, axis=1))             # squared error per image, summed over the 64 pixels
lam_clean = PCA().fit(Xd_tr).explained_variance_                          # eigenvalues of the clean signal (not available in practice)
print(f"squared error of the noisy images themselves: validation {img_mse(N_tr[val_idx], Xd_tr[val_idx]):.3f}, test {img_mse(N_te, Xd_te):.3f}  (expected {64 * noise_sd ** 2:.2f})")

rows = []
for k in [2, 5, 8, 10, 12, 15, 20, 30, 40, 64]:
    p_ = PCA(k).fit(N_tr[fit_idx])
    rows.append({"k": k, "validation error": img_mse(p_.inverse_transform(p_.transform(N_tr[val_idx])), Xd_tr[val_idx]), "formula (13.8)": k * noise_sd ** 2 + lam_clean[k:].sum()})
den = pd.DataFrame(rows)
print(den.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
k_den = int(den.loc[den["validation error"].idxmin(), "k"])
pca_den = PCA(k_den).fit(N_tr)
den_test = img_mse(pca_den.inverse_transform(pca_den.transform(N_te)), Xd_te)
print(f"\nk chosen on the validation set: {k_den};  test error of the denoised images {den_test:.3f}  (noisy images: {img_mse(N_te, Xd_te):.3f})")
edge = noise_sd ** 2 * (1 + np.sqrt(64 / len(N_tr))) ** 2
print(f"clean eigenvalues above the noise variance {noise_sd ** 2:.2f}: {int(np.sum(lam_clean > noise_sd ** 2))};  noisy eigenvalues above the Marchenko-Pastur edge {edge:.3f}: {int(np.sum(PCA().fit(N_tr).explained_variance_ > edge))}")

# %% [markdown]
# In this run the validation error is smallest at $k=12$ components, and the formula (13.8), evaluated with the eigenvalues of the *clean* images, is smallest at the same $k$: exactly twelve of the clean eigenvalues exceed $\sigma^2=0.09$. The formula lies below the measured error by $0.1$–$0.2$ (the axes are estimated from the noisy data, which costs accuracy) and has the same shape: noise is removed by the discarded directions, and beyond $k\approx12$ every added component brings more noise than signal. At the chosen $k$ the test error falls from $5.81$ for the noisy images to $2.23$ for the denoised ones, a reduction of $62\%$. Note the last line of the output. Twenty-two eigenvalues of the noisy data rise above the Marchenko–Pastur edge of the noise ($0.134$), that is, twenty-two directions are *detectable* in the sense of Section 13.4.3; but only twelve are *worth keeping*, because the signal variance of directions $13$ to $22$ is smaller than the noise that keeping them lets in. Detectability and usefulness are different criteria, and for denoising it is the second that counts. Figure 13.11 of Section 13.9.4 shows the denoised images next to those of the nonlinear version of PCA.
#
# ## 13.7 How stable are the components?
#
# The principal axes are computed from a sample, and a different sample gives different axes. How different depends on the *gaps* between the eigenvalues. The classical result is the Davis–Kahan $\sin\Theta$ theorem, in the form of Yu, Wang and Samworth (2015), which we state without proof.
#
# :::{admonition} Theorem 13.9 (Davis–Kahan)
# :class: tip
# Let $\mathbf{S}$ be a symmetric matrix with eigenvalues $\lambda_1\ge\dots\ge\lambda_p$ and $\hat{\mathbf{S}}=\mathbf{S}+\mathbf{E}$ a perturbation, and let $\mathbf{V}_k$ and $\hat{\mathbf{V}}_k$ be the matrices of the $k$ leading eigenvectors of the two matrices. If $\lambda_k>\lambda_{k+1}$, then the sines of the principal angles $\Theta_1,\dots,\Theta_k$ between the two $k$-dimensional subspaces satisfy
# $$
# \lVert\sin\Theta(\hat{\mathbf{V}}_k,\mathbf{V}_k)\rVert_F\le\frac{2\min\big(\sqrt{k}\,\lVert\mathbf{E}\rVert_2,\ \lVert\mathbf{E}\rVert_F\big)}{\lambda_k-\lambda_{k+1}}.\tag{13.9}
# $$
# :::
#
# Read (13.9) with $\mathbf{S}$ the population covariance and $\hat{\mathbf{S}}$ the sample covariance: the error of the estimated subspace is controlled by the ratio between the size of the sampling fluctuation $\mathbf{E}$ (of the order $n^{-1/2}$) and the **eigengap** at the boundary of the subspace. Two consequences. A subspace is well determined when the eigenvalue $\lambda_k$ is clearly larger than $\lambda_{k+1}$, whatever happens inside it, and a *single* component $\mathbf{v}_j$ needs a gap on both sides, because it can mix with the neighbor above and with the neighbor below. When two eigenvalues are nearly equal, the individual axes are not determined at all: any rotation of the plane they span is almost as good as the estimated axes, and the loadings of Section 13.3.3 for these components mean nothing.
#
# We measure this by the **bootstrap**: resample the examples with replacement, recompute PCA, and compare the $j$-th axis of each replicate with the $j$-th axis of the full sample by $|\cos|$ (the sign is arbitrary), and the $k$-dimensional subspaces by their largest principal angle (`scipy.linalg.subspace_angles`). $200$ resamples, the data of Section 13.5 (Iris raw, Wine and Breast Cancer standardized, Digits without its constant pixels).

# %%
def bootstrap_pca(X, n_boot=200, j_max=6, seed=SEED):
    rng = np.random.default_rng(seed)
    n = len(X)
    ev, V = np.linalg.eigh(np.cov(X.T))
    ev, V = ev[::-1], V[:, ::-1]
    cosines = np.zeros((n_boot, j_max))
    angles = np.zeros((n_boot, j_max))
    for b in range(n_boot):
        Vb = np.linalg.eigh(np.cov(X[rng.integers(0, n, n)].T))[1][:, ::-1]
        cosines[b] = np.abs(np.sum(V[:, :j_max] * Vb[:, :j_max], axis=0))                          # |cos| between the j-th axes
        for k in range(1, j_max + 1):
            angles[b, k - 1] = np.degrees(subspace_angles(V[:, :k], Vb[:, :k]).max())             # largest principal angle of the k-dim subspaces
    return ev, cosines, angles


boot_data = {"Iris": X_iris, "Wine": X_wine, "Breast Cancer": X_bc, "Digits": digits_nz}
boot_res, rows = {}, []
for name, X in boot_data.items():
    j_top = min(6, X.shape[1])
    ev, cosines, angles = bootstrap_pca(X, j_max=j_top)
    boot_res[name] = cosines
    for j in range(j_top):
        rows.append({"data": name, "j": j + 1, "eigenvalue": ev[j], "lambda_j / lambda_{j+1}": ev[j] / ev[j + 1] if j + 1 < len(ev) else np.nan, "median |cos|": np.median(cosines[:, j]),
                     "5th percentile |cos|": np.percentile(cosines[:, j], 5), "median angle of the j-dim subspace (deg)": np.median(angles[:, j])})
print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:.3f}"))


def figure_13_9():
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.6), sharey=True)
    for ax, name in zip(axes, ["Wine", "Breast Cancer", "Digits"]):
        ax.boxplot([boot_res[name][:, j] for j in range(6)], whis=(5, 95), showfliers=False, patch_artist=True,
                   boxprops=dict(facecolor=SKY, color="#333333"), medianprops=dict(color=VERMILION, lw=2))
        ax.set(xlabel="component $j$", title=name, ylim=(0, 1.02))
    axes[0].set_ylabel("$|\\cos|$ with the full-sample axis")
    plt.tight_layout()
    plt.show()


figure_13_9()

# %% [markdown]
# **Figure 13.9.** Stability of the first six principal axes under the bootstrap: box from the first to the third quartile, whiskers at the 5th and 95th percentile, red line at the median. The first components are very stable; on Wine the fourth, fifth and sixth, whose eigenvalues ($0.92$, $0.86$, $0.65$) are close to one another, fluctuate widely.
#
# The table and the figure agree with the theorem. On Iris all the axes are reproduced almost exactly (the eigenvalues are well separated and $n=150$ is enough). On Wine the first three axes are stable (median $|\cos|$ above $0.95$), but the fourth and the fifth, whose eigenvalues $0.92$ and $0.86$ differ by only $8\%$, have medians of $0.75$ and $0.66$, and in one resample out of twenty the cosine with the full-sample axis is almost zero: the plane of the two is determined, the two axes in it are not (the largest angle between the four-dimensional subspaces is about $39^\circ$, between the three-dimensional ones about $15^\circ$). Breast Cancer is intermediate. Digits has even smaller gaps ($1.09$–$1.45$), and yet the median cosine of each of its first six axes is above $0.97$ (the 5th percentile above $0.81$): the gap has to be compared with the size of the fluctuation, and with $1797$ examples in $61$ dimensions the fluctuation is small. The stability of the loadings is therefore a property of the particular sample and must be checked, not assumed; when two eigenvalues are close, interpret the plane, not the axes.
#
# ## 13.8 Computing the SVD at scale
#
# The thin SVD of an $m\times n$ matrix costs a number of operations of the order $mn\min(m,n)$ and needs the whole matrix in memory. For the matrices of this book that is nothing, but for a $10^5\times10^4$ matrix it is a lot, and when only $k\ll\min(m,n)$ components are wanted it is a waste. Three alternatives are in common use.
#
# **Iterative methods** (Lanczos or Arnoldi, `scipy.sparse.linalg.svds`, the `arpack` solver of `PCA`) compute the $k$ leading singular triplets using only products of the matrix with vectors. **The randomized SVD** (Halko, Martinsson and Tropp, 2011) replaces the search by a random sketch of the range: draw a Gaussian matrix $\boldsymbol\Omega\in\mathbb{R}^{n\times(k+\rho)}$ with a small *oversampling* $\rho$, form $\mathbf{Y}=(\mathbf{A}\mathbf{A}^\top)^q\mathbf{A}\boldsymbol\Omega$ with $q$ *power iterations*, orthonormalize it, $\mathbf{Y}=\mathbf{Q}\mathbf{R}$, and compute the SVD of the small matrix $\mathbf{B}=\mathbf{Q}^\top\mathbf{A}$, $\mathbf{B}=\tilde{\mathbf{U}}\boldsymbol\Sigma\mathbf{V}^\top$, which gives $\mathbf{A}\approx(\mathbf{Q}\tilde{\mathbf{U}})\boldsymbol\Sigma\mathbf{V}^\top$. For $q=0$ and $\rho\ge2$ the expected error is bounded (HMT, Theorem 10.5, not proved here) by
# $$
# \mathbb{E}\lVert\mathbf{A}-\mathbf{Q}\mathbf{Q}^\top\mathbf{A}\rVert_F\le\Big(1+\frac{k}{\rho-1}\Big)^{1/2}\Big(\sum_{j>k}\sigma_j^2\Big)^{1/2},\tag{13.10}
# $$
# so that the factor over the optimal error of Theorem 13.3 is small already for modest $\rho$; the power iterations sharpen the sketch when the spectrum decays slowly, since they raise the singular values to the power $2q+1$ and enlarge the relative gap, at the price of $2q$ more passes over the matrix (the orthonormalization in the code is the standard protection against loss of accuracy). **Incremental PCA** processes the data in mini-batches and updates a running decomposition, with memory independent of $n$.

# %%
def randomized_svd_hmt(A, k, over=10, n_iter=0, rng=None):
    rng = rng if rng is not None else np.random.default_rng(SEED)
    Y = A @ rng.normal(size=(A.shape[1], k + over))                    # sketch of the range of A
    for _ in range(n_iter):                                            # power iterations, re-orthonormalizing at every step
        Y = A @ np.linalg.qr(A.T @ np.linalg.qr(Y)[0])[0]
    Q = np.linalg.qr(Y)[0]
    Ub, sb, Vb = np.linalg.svd(Q.T @ A, full_matrices=False)
    return (Q @ Ub)[:, :k], sb[:k], Vb[:k]


k_r = 20
opt_err = np.sqrt(np.sum(s_i[k_r:] ** 2))                                # Eckart-Young: the best rank-20 error of the photograph
rows = []
for over in [0, 5, 10, 20]:
    row = {"oversampling": over}
    for q in [0, 1, 2, 4]:
        errs = [np.linalg.norm(A_img - (lambda U, s, V: (U * s) @ V)(*randomized_svd_hmt(A_img, k_r, over, q, np.random.default_rng(rep)))) / opt_err for rep in range(10)]
        row[f"q = {q}"] = np.mean(errs)
    row["bound (13.10)"] = np.sqrt(1 + k_r / (over - 1)) if over >= 2 else np.nan
    rows.append(row)
print(f"photograph, k = {k_r}: Frobenius error of the randomized SVD divided by the optimal error (mean of 10 runs)")
print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:.4f}"))

# a larger constructed matrix with a decaying spectrum: full SVD, Lanczos (svds) and randomized SVD for the top 10 triplets
rng = np.random.default_rng(SEED)
m_b, n_b, r_b = 4000, 1500, 50
B_big = (rng.normal(size=(m_b, r_b)) * 0.9 ** np.arange(r_b)) @ rng.normal(size=(r_b, n_b)) + 0.05 * rng.normal(size=(m_b, n_b))
t0 = time.perf_counter(); s_full = np.linalg.svd(B_big, compute_uv=False); t_full = time.perf_counter() - t0
t0 = time.perf_counter(); s_lanc = np.sort(svds(B_big, k=10, return_singular_vectors=False))[::-1]; t_lanc = time.perf_counter() - t0
t0 = time.perf_counter(); s_rand = randomized_svd_hmt(B_big, 10, 10, 2)[1]; t_rand = time.perf_counter() - t0
print(f"\nconstructed {m_b} x {n_b} matrix, top 10 singular values: max relative error of svds {np.max(np.abs(s_lanc - s_full[:10]) / s_full[:10]):.1e}, of the randomized SVD (rho = 10, q = 2) {np.max(np.abs(s_rand - s_full[:10]) / s_full[:10]):.1e}")
print(f"time: full SVD {t_full:.2f} s, svds {t_lanc:.2f} s, randomized {t_rand:.2f} s  (this machine; only the ordering is meaningful)")

# %% [markdown]
# On the photograph, the error of the randomized approximation of rank $20$ is within $23\%$ of the optimal one without power iterations and oversampling $10$, within $1.3\%$ with one power iteration and within $0.25\%$ with two; and for $q=0$ it stays well below the bound (13.10) (for example $1.23$ against $1.80$ at $\rho=10$). Oversampling helps less than power iterations on this slowly decaying spectrum: with $\rho=0$ and $q=4$ the ratio is $1.005$ while with $\rho=20$ and $q=0$ it is still $1.17$. On the large constructed matrix, whose top singular values are well separated from the bulk, both the Lanczos method and the randomized SVD return the leading singular values to a relative error of the order of $10^{-5}$ or better, and both are faster than the full decomposition: the cost of the randomized method is dominated by a few products of the matrix with a thin matrix, which is also what makes it suitable for sparse matrices and for parallel and out-of-core computation.
#
# Two variants have pitfalls that come up in practice, and both can be seen on Digits.

# %%
pca10 = PCA(10).fit(X_dig)
ipca = IncrementalPCA(10, batch_size=100).fit(X_dig)
tsvd = TruncatedSVD(10, random_state=SEED).fit(X_dig)                                          # no centering
tsvd_c = TruncatedSVD(10, random_state=SEED).fit(X_dig - X_dig.mean(axis=0))                  # on the centered data
cos_inc = [abs(pca10.components_[j] @ ipca.components_[j]) for j in range(10)]
print("IncrementalPCA (batches of 100) against PCA, |cos| of the axes j = 1..10:", np.round(cos_inc, 4))
print(f"  explained variance of the first component: PCA {pca10.explained_variance_[0]:.5f}, IncrementalPCA {ipca.explained_variance_[0]:.5f}")
print(f"TruncatedSVD on the uncentered data: |cos| of its first axis with the first principal axis {abs(tsvd.components_[0] @ pca10.components_[0]):.4f},  with the mean image {abs(tsvd.components_[0] @ (X_dig.mean(axis=0) / np.linalg.norm(X_dig.mean(axis=0)))):.4f}")
print(f"TruncatedSVD on the centered data: |cos| of its first axis with the first principal axis {abs(tsvd_c.components_[0] @ pca10.components_[0]):.4f}")

# %% [markdown]
# **`IncrementalPCA` is an approximation, not a reimplementation**: its first axes coincide with those of PCA to a cosine of $0.9999$, but the cosine falls to $0.95$ for the eighth axis and $0.90$ for the tenth, because the running decomposition keeps only $10$ components while the batches arrive, and what is discarded in a batch cannot be recovered. The directions with similar eigenvalues are the ones that suffer, as in Section 13.7. **`TruncatedSVD` does not center the data**, by design, so that it can be applied to sparse matrices without destroying their sparsity; on dense centered data it returns the PCA axes (last line), but on the raw pixels its first axis is the *mean image* (cosine $1.000$ with it, to four decimals) and has almost nothing to do with the first principal axis (cosine $0.007$), exactly as the photograph of Section 13.2.3 had a first singular value $91.5\%$ of the squared norm. This is the right tool for sparse text matrices (latent semantic analysis) and the wrong one for a PCA of dense features.

# %% [markdown]
# ## 13.9 Kernel PCA
#
# PCA finds the best *linear* subspace. When the data lie near a curved set (a circle, a spiral, a manifold of images) no linear subspace describes them, but the same idea can be applied in the feature space of a kernel, where the curved set may become flat. The tool is the one of Chapter 9: an algorithm that uses the data only through inner products can be run in the (possibly infinite-dimensional) feature space of a kernel without ever computing the features.
#
# ### 13.9.1 PCA in a feature space
#
# Let $\varphi$ be a feature map with kernel $k(\mathbf{x},\mathbf{x}')=\langle\varphi(\mathbf{x}),\varphi(\mathbf{x}')\rangle$, $\mathbf{K}$ the Gram matrix of the training set, $K_{il}=k(\mathbf{x}_i,\mathbf{x}_l)$, and $\bar{\boldsymbol\varphi}=\frac1n\sum_i\varphi(\mathbf{x}_i)$. PCA in the feature space is the PCA of the centered feature vectors $\tilde\varphi(\mathbf{x}_i)=\varphi(\mathbf{x}_i)-\bar{\boldsymbol\varphi}$, whose matrix $\tilde{\boldsymbol\Phi}$ (examples in the rows, possibly infinitely many columns) we can never write down. Its Gram matrix, however, is computable: with the centering matrix $\mathbf{H}=\mathbf{I}-\frac1n\mathbf{1}\mathbf{1}^\top$,
# $$
# \tilde{\boldsymbol\Phi}\tilde{\boldsymbol\Phi}^\top=\mathbf{H}\mathbf{K}\mathbf{H}=:\tilde{\mathbf{K}},\qquad \tilde K_{il}=K_{il}-\frac1n\sum_mK_{im}-\frac1n\sum_mK_{ml}+\frac1{n^2}\sum_{m,m'}K_{mm'}.\tag{13.11}
# $$
#
# :::{admonition} Theorem 13.10 (kernel PCA)
# :class: tip
# Let $\tilde{\mathbf{K}}=\mathbf{A}\mathbf{M}\mathbf{A}^\top$ with orthonormal eigenvectors $\mathbf{a}_1,\mathbf{a}_2,\dots$ and eigenvalues $\mu_1\ge\mu_2\ge\dots>0$ (the nonzero ones). Then the covariance operator $\frac1n\tilde{\boldsymbol\Phi}^\top\tilde{\boldsymbol\Phi}$ of the centered features has the nonzero eigenvalues $\mu_j/n$, with the unit eigenvectors ("principal axes in feature space") $\mathbf{w}_j=\tilde{\boldsymbol\Phi}^\top\mathbf{a}_j/\sqrt{\mu_j}$. The $j$-th score of a training example is $\langle\mathbf{w}_j,\tilde\varphi(\mathbf{x}_i)\rangle=\sqrt{\mu_j}\,a_{ji}$, and that of a *new* example $\mathbf{x}$ is
# $$
# z_j(\mathbf{x})=\frac1{\sqrt{\mu_j}}\sum_{i=1}^na_{ji}\,\tilde k(\mathbf{x},\mathbf{x}_i),\qquad \tilde k(\mathbf{x},\mathbf{x}_i)=k(\mathbf{x},\mathbf{x}_i)-\frac1n\sum_lk(\mathbf{x},\mathbf{x}_l)-\frac1n\sum_lk(\mathbf{x}_l,\mathbf{x}_i)+\frac1{n^2}\sum_{l,m}K_{lm}.\tag{13.12}
# $$
# :::
#
# *Proof.* This is Theorem 13.1 applied to $\tilde{\boldsymbol\Phi}$. The nonzero eigenvalues of $\tilde{\boldsymbol\Phi}\tilde{\boldsymbol\Phi}^\top=\tilde{\mathbf{K}}$ and of $\tilde{\boldsymbol\Phi}^\top\tilde{\boldsymbol\Phi}$ coincide and are the $\sigma_j^2$; the left singular vectors $\mathbf{u}_j$ are the eigenvectors $\mathbf{a}_j$ of $\tilde{\mathbf{K}}$ and the right ones are $\mathbf{w}_j=\tilde{\boldsymbol\Phi}^\top\mathbf{u}_j/\sigma_j$ by (13.1), with $\sigma_j=\sqrt{\mu_j}$. The scores of the training set are the coordinates $\tilde{\boldsymbol\Phi}\mathbf{w}_j=\sigma_j\mathbf{u}_j$. For a new point, $\langle\mathbf{w}_j,\tilde\varphi(\mathbf{x})\rangle=\mathbf{a}_j^\top\tilde{\boldsymbol\Phi}\tilde\varphi(\mathbf{x})/\sqrt{\mu_j}$, and the entries of $\tilde{\boldsymbol\Phi}\tilde\varphi(\mathbf{x})$ are $\langle\varphi(\mathbf{x}_i)-\bar{\boldsymbol\varphi},\varphi(\mathbf{x})-\bar{\boldsymbol\varphi}\rangle$, which expand into the four terms of $\tilde k$. $\square$
#
# ### 13.9.2 An implementation, and two circles
#
# Two points deserve emphasis. **The centering must be done in the feature space**, and for a new point it must use the means of the *training* kernel values, as in (13.12); forgetting it is the usual error of an implementation from scratch. And the **number of components is at most $n-1$** (the rank of $\tilde{\mathbf{K}}$), however large the feature space. The cell implements (13.11) and (13.12) for the Gaussian kernel $k(\mathbf{x},\mathbf{x}')=\exp(-\gamma\lVert\mathbf{x}-\mathbf{x}'\rVert^2)$ and checks it against `sklearn.decomposition.KernelPCA` on **constructed** data: $400$ points on two concentric circles (`make_circles`, radius ratio $0.3$, noise $0.05$).

# %%
class KernelPCAFromScratch:
    """Kernel PCA with the Gaussian kernel: eigendecomposition of the centered Gram matrix (13.11) and out-of-sample scores (13.12)."""

    def __init__(self, n_components, gamma):
        self.n_components, self.gamma = n_components, gamma

    def fit(self, X):
        self.X_ = X
        K = rbf_kernel(X, X, gamma=self.gamma)
        self.col_mean_, self.all_mean_ = K.mean(axis=0), K.mean()
        K_c = K - self.col_mean_[None, :] - self.col_mean_[:, None] + self.all_mean_             # H K H
        mu, A = np.linalg.eigh(K_c)
        order = np.argsort(mu)[::-1][: self.n_components]
        self.mu_, A = mu[order], A[:, order]
        self.alpha_ = A / np.sqrt(self.mu_)                                                      # a_j / sqrt(mu_j)
        return self

    def transform(self, X_new):
        K_new = rbf_kernel(X_new, self.X_, gamma=self.gamma)
        K_new_c = K_new - K_new.mean(axis=1, keepdims=True) - self.col_mean_[None, :] + self.all_mean_      # centering with the TRAINING means
        return K_new_c @ self.alpha_


X_circ, y_circ = make_circles(400, factor=0.3, noise=0.05, random_state=SEED)                   # constructed data
gamma_c = 2.0
mine = KernelPCAFromScratch(2, gamma_c).fit(X_circ)
sk_kpca = KernelPCA(2, kernel="rbf", gamma=gamma_c).fit(X_circ)
Z_mine, Z_sk = mine.transform(X_circ), sk_kpca.transform(X_circ)
print("max |scores - scikit-learn scores| (up to sign) for the two components:", [f"{min(np.abs(Z_mine[:, j] - Z_sk[:, j]).max(), np.abs(Z_mine[:, j] + Z_sk[:, j]).max()):.1e}" for j in range(2)])
print("eigenvalues mu_j / n:", np.round(mine.mu_ / len(X_circ), 4), "  scikit-learn:", np.round(sk_kpca.eigenvalues_ / len(X_circ), 4))
x_new = np.array([[0.2, -0.1], [0.9, 0.3]])
print(f"out-of-sample scores of two new points, from scratch vs scikit-learn: max difference {np.abs(np.abs(mine.transform(x_new)) - np.abs(sk_kpca.transform(x_new))).max():.1e}")
pc_lin = PCA(2).fit_transform(X_circ)
print("correlation of the class with the two linear PCs:", ", ".join(f"{np.corrcoef(pc_lin[:, j], y_circ)[0, 1]:.3f}" for j in range(2)),
      " | with the two kernel PCs:", ", ".join(f"{np.corrcoef(Z_mine[:, j], y_circ)[0, 1]:.3f}" for j in range(2)))
rows = []
for g in [0.05, 0.2, 0.5, 1, 2, 5, 20, 100]:
    Zg = KernelPCAFromScratch(2, g).fit(X_circ).transform(X_circ)
    rows.append({"gamma": g, "best single score": max(LogisticRegression().fit(Zg[:, [j]], y_circ).score(Zg[:, [j]], y_circ) for j in range(2)),
                 "both scores": LogisticRegression().fit(Zg, y_circ).score(Zg, y_circ)})
print("\ntraining accuracy of a logistic regression on the kernel scores")
print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:.3f}"))


def figure_13_10():
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.6))
    panels = [(X_circ, "(a) the data", "$x_1$", "$x_2$"), (pc_lin, "(b) linear PCA", "PC1", "PC2"), (Z_mine, f"(c) kernel PCA, $\\gamma$ = {gamma_c:g}", "kPC1", "kPC2")]
    for ax, (Z, title, xl, yl) in zip(axes, panels):
        for c, col in enumerate([BLUE, ORANGE]):
            ax.scatter(*Z[y_circ == c].T, s=12, color=col, alpha=0.8, label=["outer circle", "inner circle"][c])
        ax.set(title=title, xlabel=xl, ylabel=yl)
    axes[0].set_aspect("equal")
    axes[0].legend(fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2)
    plt.tight_layout()
    plt.show()


figure_13_10()

# %% [markdown]
# **Figure 13.10.** (a) Two concentric circles (constructed data). (b) Their principal scores: linear PCA only rotates the plane and the circles stay concentric. (c) The first two scores of kernel PCA with $\gamma=2$: the first separates the two circles.
#
# The implementation agrees with scikit-learn to rounding, for the training scores, for the eigenvalues ($\mu_1/n=0.150$ and $\mu_2/n=0.122$) and for the scores of new points. The circles show what the nonlinear version can do. Linear PCA has no direction that separates them (the correlation of the class with the two principal scores is $-0.001$ and $0.004$), while the first kernel score has a correlation of $-0.994$ with the class and a logistic regression on that single score classifies the $400$ points without error. The bandwidth decides: for $\gamma\le1$ the kernel is nearly linear (Section 13.9.3) and the accuracy is that of chance; for $\gamma=2$ and $5$ the circles are separated; for larger $\gamma$ the Gram matrix tends to the identity, each point being similar only to itself, and the accuracy falls to $0.71$–$0.76$.
#
# ### 13.9.3 The limit of a wide Gaussian: kernel PCA becomes PCA
#
# The bandwidth $\gamma$ interpolates between two regimes. If $\gamma$ is large the Gram matrix tends to the identity (each point is similar only to itself) and the scores carry no structure, as in the last rows of the table above. If $\gamma\to0$ the kernel becomes nearly constant and kernel PCA turns into the PCA of the original features, which we can prove. Expanding $\exp(-\gamma d)=1-\gamma d+O(\gamma^2)$ with $d_{il}=\lVert\mathbf{x}_i-\mathbf{x}_l\rVert^2$, the Gram matrix is $\mathbf{K}=\mathbf{1}\mathbf{1}^\top-\gamma\mathbf{D}+O(\gamma^2)$, and since $\mathbf{H}\mathbf{1}=\mathbf{0}$ the constant part is killed by the centering: $\tilde{\mathbf{K}}=-\gamma\mathbf{H}\mathbf{D}\mathbf{H}+O(\gamma^2)$. Writing $d_{il}=\lVert\mathbf{x}_i\rVert^2+\lVert\mathbf{x}_l\rVert^2-2\mathbf{x}_i^\top\mathbf{x}_l$, the first two terms are of the form $\mathbf{c}\mathbf{1}^\top+\mathbf{1}\mathbf{c}^\top$ and are also killed by $\mathbf{H}$, so that $-\frac12\mathbf{H}\mathbf{D}\mathbf{H}=\mathbf{H}\mathbf{X}\mathbf{X}^\top\mathbf{H}=\mathbf{X}_c\mathbf{X}_c^\top$ and
# $$
# \tilde{\mathbf{K}}=2\gamma\,\mathbf{X}_c\mathbf{X}_c^\top+O(\gamma^2),\tag{13.13}
# $$
# whose eigenvectors are the left singular vectors of $\mathbf{X}_c$ and whose eigenvalues are $2\gamma\sigma_j^2$. This is the statement used in Chapter 12 for the Gaussian graph with a large bandwidth (Exercise 12.9, where the graph is almost complete): the leading directions of a very smooth kernel are the principal directions. The cell verifies it on the Digits training set.

# %%
Xd_tr, Xd_te, yd_tr, yd_te = train_test_split(X_dig, y_dig, test_size=0.25, random_state=SEED, stratify=y_dig)       # the split of Section 13.6.3
Xd_trc = Xd_tr - Xd_tr.mean(axis=0)
sv2 = np.linalg.svd(Xd_trc, compute_uv=False) ** 2
Z_lin = PCA(5).fit_transform(Xd_tr)
rows = []
for g in [1e-1, 1e-2, 1e-3, 1e-4, 1e-5]:
    kp = KernelPCA(5, kernel="rbf", gamma=g).fit(Xd_tr)
    Zk = kp.transform(Xd_tr)
    rows.append({"gamma": g, "mu_1 / (2 gamma sigma_1^2)": kp.eigenvalues_[0] / (2 * g * sv2[0]), "mu_5 / (2 gamma sigma_5^2)": kp.eigenvalues_[4] / (2 * g * sv2[4]),
                 "min |corr| of the 5 scores with PCA": min(abs(np.corrcoef(Zk[:, j], Z_lin[:, j])[0, 1]) for j in range(5))})
print("Digits training set: kernel PCA with the Gaussian kernel against PCA")
print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:.6g}"))

# %% [markdown]
# The ratio of the leading eigenvalues of $\tilde{\mathbf{K}}$ to $2\gamma\sigma_j^2$ tends to $1$ at a rate proportional to $\gamma$ ($0.42$, $0.91$, $0.991$, $0.9991$, $0.99991$ for $\gamma=10^{-1},\dots,10^{-5}$), and the five scores agree with the principal scores to a correlation of $0.9996$ at $\gamma=10^{-2}$ and $0.999996$ at $\gamma=10^{-3}$. At $\gamma=10^{-1}$, which is larger than the median heuristic below ($0.053$), the two analyses already differ (minimum correlation $0.88$). The Gaussian kernel is therefore a *family* of methods that contains PCA at one end, and the useful bandwidths are those in which the kernel is curved enough to bend the data and still smooth enough to ignore the noise.
#
# ### 13.9.4 Digits, and denoising with a pre-image
#
# Does the nonlinear version help on real data? The experiment of Section 13.6.3 is repeated with kernel PCA in place of PCA: the features are the first $k$ kernel scores, rescaled by one common constant (the scores of kernel PCA have an arbitrary scale that depends on $\gamma$; one constant keeps the relative sizes of the components, unlike a per-component standardization, which is whitening). The median heuristic suggests $\gamma=1/(2\,\mathrm{median}\lVert\mathbf{x}-\mathbf{x}'\rVert^2)$.

# %%
class GlobalScale(BaseEstimator, TransformerMixin):
    """Divide all the features by one constant (their overall standard deviation), learned on the training data."""
    def fit(self, X, y=None):
        self.scale_ = X.std()
        return self

    def transform(self, X):
        return X / self.scale_


med = np.median(pairwise_distances(Xd_tr)[np.triu_indices(len(Xd_tr), 1)])
print(f"median pairwise distance on the Digits training set: {med:.3f};  median heuristic gamma = {1 / (2 * med ** 2):.4f}")
rows = []
for g in [0.001, 0.01, 0.05, 0.1]:
    for k in [30, 60]:
        row = {"gamma": g, "k": k}
        for cname, clf in [("5-NN", KNeighborsClassifier(5)), ("logistic", LogisticRegression(C=10, max_iter=5000))]:
            pipe = make_pipeline(KernelPCA(k, kernel="rbf", gamma=g), GlobalScale(), clf)
            row[f"{cname} CV"] = cross_val_score(pipe, Xd_tr, yd_tr, cv=cv5s).mean()
            row[f"{cname} test"] = pipe.fit(Xd_tr, yd_tr).score(Xd_te, yd_te)
        rows.append(row)
print("Digits, kernel PCA(k) -> classifier (5-fold CV on the 1347 training images; test accuracy shown for reference)")
print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:.4f}"))

# %% [markdown]
# For the $5$-NN classifier nothing changes: every combination gives a cross-validated accuracy between $0.983$ and $0.986$, the same as with linear PCA ($0.982$ to $0.984$, Section 13.6.3), and the differences between them are smaller than the sampling error of a cross-validation on $1347$ images, about $0.003$. Kernel PCA does not help the neighbors on Digits. For the logistic regression the gain is real: with a nearly linear kernel ($\gamma\le0.01$) the cross-validated accuracy is $0.965$–$0.970$, as for linear PCA ($0.969$ with all $61$ components), and it rises with $\gamma$ and with $k$ to $0.981$ for $\gamma=0.1$ and $k=60$, because the linear classifier is now applied to nonlinear features. This is what a kernel method does (Chapter 9), and it takes a bandwidth near the median heuristic or larger.
#
# **Denoising with kernel PCA** needs one more ingredient. In PCA the denoised image is the reconstruction $\boldsymbol\mu+\mathbf{V}_k\mathbf{z}$, a point of the input space. In kernel PCA the reconstruction $\sum_{j\le k}z_j\mathbf{w}_j$ lives in the feature space, and there is in general no image $\mathbf{x}$ with $\varphi(\mathbf{x})$ equal to it: one must find a **pre-image**. `KernelPCA(fit_inverse_transform=True)` learns an approximate one by kernel ridge regression from the scores to the inputs (Bakır, Weston and Schölkopf, 2004), with a regularization parameter $\alpha$ that becomes one more hyperparameter. The protocol is that of Section 13.6.7: the same noisy images, the model fitted on the noisy training images, and all the hyperparameters ($\gamma$, $\alpha$, $k$) chosen on the *validation* images against the clean ones; the test images are used once.

# %%
rows = []
for g in [0.01, 0.03, 0.1, 0.3]:
    for alpha in [0.1, 1.0, 10.0]:
        for k in [20, 40, 80]:
            kp = KernelPCA(k, kernel="rbf", gamma=g, alpha=alpha, fit_inverse_transform=True).fit(N_tr[fit_idx])
            rows.append({"gamma": g, "alpha": alpha, "k": k, "validation error": img_mse(kp.inverse_transform(kp.transform(N_tr[val_idx])), Xd_tr[val_idx])})
kden = pd.DataFrame(rows)
print(kden.sort_values("validation error").head(6).to_string(index=False, float_format=lambda v: f"{v:.3f}"))
best = kden.loc[kden["validation error"].idxmin()]
kp_den = KernelPCA(int(best["k"]), kernel="rbf", gamma=best["gamma"], alpha=best["alpha"], fit_inverse_transform=True).fit(N_tr)
den_k_test = img_mse(kp_den.inverse_transform(kp_den.transform(N_te)), Xd_te)
print(f"\nchosen on the validation set: gamma = {best['gamma']}, alpha = {best['alpha']}, k = {int(best['k'])};  test error {den_k_test:.3f}   (linear PCA: {den_test:.3f}, noisy images: {img_mse(N_te, Xd_te):.3f})")


def figure_13_11():
    rng = np.random.default_rng(SEED)
    show = rng.choice(len(Xd_te), 8, replace=False)
    rows_img = [("clean", Xd_te[show]), ("noisy", N_te[show]), (f"PCA, k = {k_den}", pca_den.inverse_transform(pca_den.transform(N_te[show]))),
                (f"kernel PCA, k = {int(best['k'])}", kp_den.inverse_transform(kp_den.transform(N_te[show])))]
    fig, axes = plt.subplots(len(rows_img), 8, figsize=(9.6, 5.4))
    for r, (name, imgs) in enumerate(rows_img):
        for c in range(8):
            axes[r, c].imshow(np.clip(imgs[c], 0, 1).reshape(8, 8), cmap="gray_r", vmin=0, vmax=1)
            axes[r, c].axis("off")
        axes[r, 0].text(-0.15, 0.5, name, transform=axes[r, 0].transAxes, ha="right", va="center", fontsize=10)
    plt.tight_layout()
    plt.show()


figure_13_11()

# %% [markdown]
# **Figure 13.11.** Eight test digits (top row), with the constructed noise (second row), denoised by PCA with $k=12$ (third row) and by kernel PCA with the hyperparameters chosen on the validation set (bottom row).
#
# The validation set selects an interior point of the grid ($\gamma=0.1$, $\alpha=1$, $k=40$), and the test error is $1.67$ against $2.23$ for linear PCA and $5.81$ for the noisy images: the nonlinear version removes a quarter more of the remaining error. The two rows of Figure 13.11 are visibly alike, since both remove the grain and keep the shape; the gain is in the finer strokes. Two reservations apply. The pre-image is learned, not computed, and its quality depends on the regularization $\alpha$, an extra hyperparameter that has to be tuned with a clean validation set, which exists here only because the noise is constructed; and the cost is the $O(n^3)$ eigendecomposition of the next paragraphs.
#
# ### 13.9.5 Kernel PCR, kernel ridge regression and the spectral view
#
# Theorem 13.10 puts kernel PCA in the same frame as the rest of the chapter. The eigenvectors $\mathbf{a}_j$ of the centered Gram matrix are the left singular vectors of the feature matrix, so Proposition 13.8 holds verbatim with $\mathbf{u}_j\to\mathbf{a}_j$ and $\sigma_j^2\to\mu_j$: **kernel ridge regression** (Chapter 9) fits the response with the filter factors $\mu_j/(\mu_j+\lambda)$ and **kernel principal component regression** with the step $\mathbb{1}[j\le k]$. This is the statement made in Section 9.5 that ridge in a feature space shrinks the eigenvectors of the Gram matrix with small eigenvalues, now as an identity that we can check. The experiment is on Diabetes, with the split of Section 13.6.2 and the median-heuristic bandwidth.

# %%
Xtr_d, Xte_d, ytr_d, yte_d = train_test_split(X_dia, y_dia, test_size=0.25, random_state=SEED)
med_d = np.median(pairwise_distances(Xtr_d)[np.triu_indices(len(Xtr_d), 1)])
gam_d = 1 / (2 * med_d ** 2)
print(f"Diabetes training set: median distance {med_d:.3f}, gamma = {gam_d:.2f}")
rows = []
for k in [3, 5, 8, 12, 20, 40]:
    pipe = make_pipeline(KernelPCA(k, kernel="rbf", gamma=gam_d), LinearRegression())
    rows.append({"k": k, "kernel PCR, CV RMSE": np.sqrt(-cross_val_score(pipe, Xtr_d, ytr_d, cv=cv10, scoring="neg_mean_squared_error").mean()),
                 "test RMSE": rmse(pipe.fit(Xtr_d, ytr_d), Xte_d, yte_d)})
print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:.2f}"))
krr = GridSearchCV(KernelRidge(kernel="rbf", gamma=gam_d), {"alpha": np.logspace(-4, 1, 21)}, cv=cv10, scoring="neg_mean_squared_error").fit(Xtr_d, ytr_d - ytr_d.mean())
print(f"kernel ridge (lambda = {krr.best_params_['alpha']:.3f} by CV): CV RMSE {np.sqrt(-krr.best_score_):.2f}, test RMSE {np.sqrt(np.mean((krr.predict(Xte_d) + ytr_d.mean() - yte_d) ** 2)):.2f};   linear PCR (Section 13.6.2): CV RMSE {pcr['CV RMSE'].min():.2f};  linear ridge: test RMSE {rmse(rcv.best_estimator_, Xte_d, yte_d):.2f}")

# the identity: both are spectral filters of the centered Gram matrix
n_d = len(Xtr_d)
H_d = np.eye(n_d) - 1 / n_d
Kc_d = H_d @ rbf_kernel(Xtr_d, Xtr_d, gamma=gam_d) @ H_d
mu_d, A_d = np.linalg.eigh(Kc_d)
mu_d, A_d = mu_d[::-1], A_d[:, ::-1]
yc_d = ytr_d - ytr_d.mean()
lam_k = krr.best_params_["alpha"]
fit_filter = A_d @ ((mu_d / (mu_d + lam_k)) * (A_d.T @ yc_d))
fit_krr = KernelRidge(kernel="precomputed", alpha=lam_k).fit(Kc_d, yc_d).predict(Kc_d)
k_kp = 8
fit_kpcr = make_pipeline(KernelPCA(k_kp, kernel="rbf", gamma=gam_d), LinearRegression()).fit(Xtr_d, ytr_d).predict(Xtr_d) - ytr_d.mean()
print(f"\nkernel ridge: fitted values vs sum_j mu_j/(mu_j+lambda) (a_j'y) a_j: max difference {np.abs(fit_filter - fit_krr).max():.1e}")
print(f"kernel PCR (k = {k_kp}): fitted values vs sum_(j<=k) (a_j'y) a_j: max difference {np.abs(A_d[:, :k_kp] @ (A_d[:, :k_kp].T @ yc_d) - fit_kpcr).max():.1e}")
print("filter factors mu_j/(mu_j + lambda), j = 1..12:", np.round(mu_d[:12] / (mu_d[:12] + lam_k), 3), f"; effective degrees of freedom sum_j f_j = {np.sum(mu_d / (mu_d + lam_k)):.2f}")

# %% [markdown]
# Both identities hold to rounding ($2\times10^{-12}$ and $3\times10^{-13}$): kernel ridge regression is a soft filter on the eigenvectors of the centered Gram matrix (the factors decrease from $0.97$ for the first direction to $0.66$ for the twelfth, for an effective number of degrees of freedom $\sum_jf_j=24.5$), kernel PCR is a hard cut. On this problem the nonlinear features do not improve the *cross-validated* prediction: the best kernel PCR has an RMSE of $55.64$ ($k=8$), as against $55.56$ for linear PCR with $7$ components, and kernel ridge $55.84$. The test RMSE of the kernel methods ($51.2$ to $52.1$) is lower than that of the linear ones ($53.1$ to $53.4$), but a test set of $111$ patients cannot resolve a difference of one or two units, and the cross-validation, which uses all $331$ training patients ten times, sees none: the ten measurements of Diabetes are, for these methods, an essentially linear problem.
#
# The same picture explains two other facts. The eigenvalues of the Gaussian Gram matrix decay quickly (Figure 9.1b), so that only a few directions have filter factors near one, and the smoothness of the fitted function is the smoothness of its leading eigenvectors. And the *uncentered* version of the problem is the one met in Chapter 12: the relaxation of the $k$-means objective of Exercise 12.2 maximizes $\mathrm{tr}(\mathbf{H}^\top\mathbf{K}\mathbf{H})$ over orthonormal matrices and is solved by the leading eigenvectors of $\mathbf{K}$, while spectral clustering (Section 12.8) takes the eigenvectors of a *normalized* affinity matrix. Kernel PCA, the kernelized relaxation of $k$-means and the spectral embedding are three normalizations of the same eigenproblem.
#
# ### 13.9.6 Costs and limits
#
# - **Cost.** The Gram matrix has $n^2$ entries and its eigendecomposition costs $O(n^3)$ ($O(n^2k)$ for the leading $k$ with the iterative or randomized solvers of Section 13.8), against $O(np\min(n,p))$ for PCA; and the score of a new point needs $n$ kernel evaluations. For large $n$ the Nyström approximation and the random Fourier features of Section 9.7 turn kernel PCA into an ordinary PCA of an explicit finite-dimensional map.
# - **Hyperparameters.** The bandwidth decides everything (circles) and must be chosen with the downstream task or, for denoising, against clean validation data; the median heuristic is a starting point, not a rule.
# - **No explicit reconstruction.** The pre-image problem has no exact solution and the learned inverse is another model to tune.
# - **Nonlinear alternatives.** The autoencoder of Chapter 20 learns a nonlinear compression with an explicit encoder and decoder at a cost linear in $n$, and the manifold methods (Isomap, locally linear embedding, $t$-SNE, UMAP), which are outside the scope of this book, replace the kernel by the geometry of a neighborhood graph (Isomap is kernel PCA with a geodesic distance kernel).
#
# ## 13.10 Summary
#
# - **The SVD (Section 13.2).** Every matrix is a sum of $r$ rank-one terms $\sigma_j\mathbf{u}_j\mathbf{v}_j^\top$ (Theorem 13.1; reconstruction to $3\times10^{-15}$ on Iris), with $\sigma_j^2$ the eigenvalues of $\mathbf{X}^\top\mathbf{X}$ and of $\mathbf{X}\mathbf{X}^\top$. The truncation at rank $k$ is the best rank-$k$ approximation in the spectral and Frobenius norms (Eckart–Young–Mirsky, Theorem 13.3, proved with Ky Fan's lemma): on Wine the best two-dimensional subspace leaves $44.6\%$ of the squared norm against $53.8\%$ for the best two original columns. A photograph is compressed to a relative error of $10\%$ with $54$ of its $427$ singular triplets ($21\%$ of the numbers), a convenience and not a competitor of JPEG. The pseudoinverse gives the minimum-norm least-squares solution (Proposition 13.4), and singular values must be computed from $\mathbf{X}$ and not from $\mathbf{X}^\top\mathbf{X}$, which loses half the digits (degree $17$ on Diabetes: the smallest eigenvalue of $\mathbf{X}^\top\mathbf{X}$ comes out as $-196$).
# - **PCA (Section 13.3).** The leading eigenvectors of the covariance matrix maximize the variance of the projections and minimize the reconstruction error, the same subspace (Theorem 13.5), computed by the SVD of the centered data; the scores are uncorrelated with variances $\sigma_j^2/(n-1)$. On the raw Wine data PCA is proline ($99.8\%$ of the variance, loading $1.000$): standardize unless the features share a unit and a scale.
# - **Noise (Section 13.4).** PPCA has the PCA subspace as maximum likelihood estimate and the mean of the discarded eigenvalues as noise variance ($0.4376$ on Wine with $k=3$, equal to scikit-learn's to all digits). The eigenvalues of pure noise follow the Marchenko–Pastur law, spreading over $[(1-\sqrt\gamma)^2,(1+\sqrt\gamma)^2]$ (at $\gamma=0.5$, $[0.086,2.914]$ against a true value of $1$), and in the spiked model a direction below $\theta=\sqrt\gamma$ cannot be recovered at all.
# - **How many components (Section 13.5).** The rules disagree: on Breast Cancer $90\%$ of the variance gives $7$, Kaiser $6$, parallel analysis $5$, Gavish–Donoho $13$, the entry-wise cross-validation $14$, and the likelihood of PPCA the maximum; on Digits $21$, $14$, $9$, $22$, $18$ and the maximum. The held-out reconstruction error decreases with $k$ on every data set and cannot choose; the downstream task chooses.
# - **Using PCA (Section 13.6).** Visualization and eigen-digits; ridge and PCR are spectral filters (Proposition 13.8: on Diabetes the test RMSE is $53.37$, $53.10$ and $53.22$ for OLS, ridge and PCR with $7$ components); $20$ to $30$ components keep the accuracy of $5$-NN on Digits ($0.982$–$0.984$ against $0.983$). Variance is not relevance (the constructed example: the first component, $86.5\%$ of the variance, is at chance); the rotation hurts forests on all four real data sets ($-0.013$ to $-0.024$); whitening hurts $5$-NN everywhere (Breast Cancer $0.967\to0.815$) and $k$-means on Wine ($0.897\to0.811$); noise removal on Digits with the number of components chosen on a validation set takes the error from $5.81$ to $2.23$, and the optimal $k=12$ is the number of eigenvalues of the signal above the noise variance.
# - **Stability (Section 13.7).** The eigengap against the sampling fluctuation controls the error of a subspace (Davis–Kahan, Theorem 13.9): on Wine the fourth and fifth axes (eigenvalues $0.92$ and $0.86$) have a median bootstrap cosine of $0.75$ and $0.66$ with the full-sample ones; interpret the plane, not the axes.
# - **Computing (Section 13.8).** The randomized SVD with power iterations is within $0.25\%$ of the optimal rank-$20$ error of the photograph with $q=2$ (bound (13.10) respected); `IncrementalPCA` is an approximation (cosine $0.90$ for the tenth axis on Digits) and `TruncatedSVD` does not center (its first axis on Digits is the mean image).
# - **Kernel PCA (Section 13.9).** It is the SVD of the centered feature matrix reached through the centered Gram matrix (Theorem 13.10; equal to scikit-learn's to $3\times10^{-15}$), separates two concentric circles with one score where linear PCA cannot, tends to PCA when $\gamma\to0$ (correlation $0.999996$ at $10^{-3}$), helps a logistic regression on Digits ($0.969\to0.981$) but not $5$-NN, lowers the denoising error from $2.23$ to $1.67$, and is as linear PCR on Diabetes (CV RMSE $55.6$): kernel ridge is its soft filter.
#
# :::{admonition} Which tool for which situation
# :class: tip
# | situation | start with | reason |
# |---|---|---|
# | a rank-$k$ approximation of a matrix; compression; least squares with a rank-deficient or ill-conditioned matrix | the SVD of the matrix itself (`np.linalg.svd`, `lstsq`, `pinv`), never the eigenvalues of $\mathbf{X}^\top\mathbf{X}$ | optimal (Theorem 13.3) and numerically sound (Section 13.2.4) |
# | features in different units | standardize, then PCA; raw PCA only if the variance is itself the information | otherwise the largest unit is the first component (Section 13.3.4) |
# | a picture of the data | the first two or three components, colored by whatever is known, plus the scree plot | fast and interpretable; the explained variance says how much the picture shows |
# | a reduced dimension $k$ for a pipeline | $k$ as a hyperparameter, cross-validated on the final metric, PCA inside the pipeline | the criteria for $k$ disagree and the held-out reconstruction error cannot choose (Section 13.5) |
# | noise removal or compression | PCA with $k$ chosen against clean validation data; kernel PCA only if the gain is worth the cost | $k$ is the number of directions with signal variance above the noise (Section 13.6.7) |
# | collinear features in a regression | ridge first; PCR if a hard cut is wanted | same spectral filter, smooth against abrupt (Proposition 13.8) |
# | the labels matter more than the variance | a supervised direction (LDA, PLS) or a model with its own selection | PCA does not see the response (Section 13.6.4) |
# | trees or forests | the original features | the PCA rotation lowered accuracy on all four real data sets (Section 13.6.5) |
# | distance-based methods | standardization; no whitening | whitening amplifies the noise directions (Section 13.6.6) |
# | a very large matrix, only the top $k$ triplets | randomized SVD with $q=1$ or $2$ and a small oversampling; `IncrementalPCA` if it does not fit in memory | cost and accuracy (Section 13.8) |
# | sparse data (text) | `TruncatedSVD` | it does not center and so keeps the sparsity (Section 13.8) |
# | curved structure, $n$ up to a few thousand | kernel PCA with a bandwidth tuned on the task; Nyström features beyond that | the same eigenproblem on the Gram matrix, $O(n^3)$ (Section 13.9) |
# :::
#
# ### Data sources
#
# - *Iris*: R. A. Fisher, "The use of multiple measurements in taxonomic problems", *Annals of Eugenics* 7(2), 179–188 (1936). Bundled with scikit-learn; all $150$ flowers, the four measurements in centimeters.
# - *Wine*: M. Forina *et al.*, "PARVUS: An Extendible Package for Data Exploration, Classification and Correlation", Institute of Pharmaceutical and Food Analysis and Technologies, Genoa (1991), UCI Machine Learning Repository. Bundled with scikit-learn; all $178$ wines, $13$ measurements, standardized except where stated.
# - *Breast Cancer Wisconsin (Diagnostic)*: W. N. Street, W. H. Wolberg and O. L. Mangasarian, "Nuclear feature extraction for breast tumor diagnosis", *IS&T/SPIE 1993 International Symposium on Electronic Imaging: Science and Technology*, volume 1905, 861–870 (1993). Bundled with scikit-learn; $569$ tumors, $30$ features, malignant coded $1$.
# - *Digits*: E. Alpaydin and C. Kaynak, "Optical Recognition of Handwritten Digits", UCI Machine Learning Repository (1998). Bundled with scikit-learn; all $1797$ images, pixels divided by $16$, and the stratified $1347/450$ split of Chapters 6, 9, 11 and 12.
# - *Diabetes*: B. Efron, T. Hastie, I. Johnstone and R. Tibshirani, "Least angle regression", *Annals of Statistics* 32(2), 407–499 (2004). Bundled with scikit-learn; $442$ patients, $10$ features, and the $331/111$ split of Chapter 6.
# - *The photograph of Section 13.2.3*: `china.jpg`, distributed with scikit-learn (`sklearn.datasets.load_sample_image`), a photograph of a pagoda by danielbuechele (Flickr), retrieved in 2011 by Robert Layton and released under a Creative Commons Attribution 2.0 license.
# - *Constructed data* (flagged in the text): the $2\times2$ matrix of Figure 13.1, the four points of Section 13.3.2, the Läuchli matrix of Section 13.2.4, the Gaussian noise of the Marchenko–Pastur and spiked-model simulations of Section 13.4, the oblique clouds of Section 13.6.4, the Gaussian noise added to the Digits images in Sections 13.6.7 and 13.9.4, the large low-rank matrix of Section 13.8 and the concentric circles of Section 13.9.2 (`make_circles`, $400$ points, noise $0.05$); each is a feature of the experiment and not a property of any real data set.
#
# ### Further reading
#
# - C. Eckart and G. Young, "The approximation of one matrix by another of lower rank", *Psychometrika* 1(3), 211–218 (1936), and L. Mirsky, "Symmetric gauge functions and unitarily invariant norms", *Quarterly Journal of Mathematics* 11(1), 50–59 (1960). Theorem 13.3. K. Fan, "On a theorem of Weyl concerning eigenvalues of linear transformations I", *Proceedings of the National Academy of Sciences* 35(11), 652–655 (1949), for Lemma 13.2.
# - G. H. Golub and C. F. Van Loan, *Matrix Computations*, 4th edition, Johns Hopkins University Press, 2013, Chapter 8. The SVD, its computation and its numerical properties (Section 13.2.4); L. N. Trefethen and D. Bau, *Numerical Linear Algebra*, SIAM, 1997, Lectures 4 and 31–32, for a shorter account.
# - H. Hotelling, "Analysis of a complex of statistical variables into principal components", *Journal of Educational Psychology* 24(6), 417–441 and 24(7), 498–520 (1933); K. Pearson, "On lines and planes of closest fit to systems of points in space", *Philosophical Magazine* 2(11), 559–572 (1901). The two origins of PCA, the variance and the reconstruction. I. T. Jolliffe, *Principal Component Analysis*, 2nd edition, Springer, 2002, the standard monograph.
# - M. E. Tipping and C. M. Bishop, "Probabilistic principal component analysis", *Journal of the Royal Statistical Society B* 61(3), 611–622 (1999). Theorem 13.6.
# - V. A. Marchenko and L. A. Pastur, "Distribution of eigenvalues for some sets of random matrices", *Matematicheskii Sbornik* 72(114)(4), 507–536 (1967); J. Baik, G. Ben Arous and S. Péché, "Phase transition of the largest eigenvalue for non-null complex sample covariance matrices", *Annals of Probability* 33(5), 1643–1697 (2005). Section 13.4; M. Gavish and D. L. Donoho, "The optimal hard threshold for singular values is $4/\sqrt3$", *IEEE Transactions on Information Theory* 60(8), 5040–5053 (2014), for the threshold of Section 13.5.
# - J. L. Horn, "A rationale and test for the number of factors in factor analysis", *Psychometrika* 30(2), 179–185 (1965), parallel analysis; S. Wold, "Cross-validatory estimation of the number of components in factor and principal components models", *Technometrics* 20(4), 397–405 (1978), and R. Bro, K. Kjeldahl, A. K. Smilde and H. A. L. Kiers, "Cross-validation of component models: a critical look at current methods", *Analytical and Bioanalytical Chemistry* 390(5), 1241–1251 (2008), the entry-wise cross-validation of Section 13.5.2.
# - Y. Yu, T. Wang and R. J. Samworth, "A useful variant of the Davis–Kahan theorem for statisticians", *Biometrika* 102(2), 315–323 (2015). Theorem 13.9; C. Davis and W. M. Kahan, "The rotation of eigenvectors by a perturbation III", *SIAM Journal on Numerical Analysis* 7(1), 1–46 (1970).
# - N. Halko, P.-G. Martinsson and J. A. Tropp, "Finding structure with randomness: probabilistic algorithms for constructing approximate matrix decompositions", *SIAM Review* 53(2), 217–288 (2011). Section 13.8 and the bound (13.10); D. A. Ross, J. Lim, R.-S. Lin and M.-H. Yang, "Incremental learning for robust visual tracking", *International Journal of Computer Vision* 77, 125–141 (2008), for the algorithm behind `IncrementalPCA`.
# - B. Schölkopf, A. Smola and K.-R. Müller, "Nonlinear component analysis as a kernel eigenvalue problem", *Neural Computation* 10(5), 1299–1319 (1998). Theorem 13.10; G. H. Bakır, J. Weston and B. Schölkopf, "Learning to find pre-images", *Advances in Neural Information Processing Systems* 16 (2003), the pre-image of Section 13.9.4; J. Ham, D. D. Lee, S. Mika and B. Schölkopf, "A kernel view of the dimensionality reduction of manifolds", *Proceedings of ICML 2004*, which includes Isomap in the family.
# - T. Hastie, R. Tibshirani and J. Friedman, *The Elements of Statistical Learning*, 2nd edition, Springer, 2009 (free online), Sections 3.4–3.5 (ridge, principal components regression and partial least squares) and 14.5 (principal components), and C. M. Bishop, *Pattern Recognition and Machine Learning*, Springer, 2006, Chapter 12.

# %% [markdown]
# ## 13.11 Exercises
#
# Difficulty: ★ warm-up, ★★ core, ★★★ challenge. Try each exercise before reading the hint; solutions and detailed outlines are in [Appendix C](../appendices/appendix_c_solutions.ipynb).
#
# ### Manual (analytical) exercises
#
# **Exercise 13.1 ★ — An SVD by hand.** Let $\mathbf{A}=\begin{pmatrix}2&2\\-1&1\end{pmatrix}$. (a) Compute $\mathbf{A}^\top\mathbf{A}$, its eigenvalues and eigenvectors, and write the SVD $\mathbf{A}=\mathbf{U}\boldsymbol\Sigma\mathbf{V}^\top$; check that $\mathbf{A}\mathbf{v}_j=\sigma_j\mathbf{u}_j$. (b) Find the best rank-one approximation $\mathbf{A}_1$ and its errors in the spectral and in the Frobenius norm. (c) Compute $\mathbf{A}^{+}$ (here $\mathbf{A}$ is invertible) and the condition number of $\mathbf{A}$. (d) The image of the unit circle under $\mathbf{x}\mapsto\mathbf{A}\mathbf{x}$ is an ellipse: give its semi-axes and their directions.
#
# *Hint.* $\mathbf{A}^\top\mathbf{A}=\begin{pmatrix}5&3\\3&5\end{pmatrix}$ has the eigenvectors $(1,1)/\sqrt2$ and $(1,-1)/\sqrt2$. Then $\mathbf{u}_j=\mathbf{A}\mathbf{v}_j/\sigma_j$, and (d) is Figure 13.1.
#
# **Exercise 13.2 ★★ — PCA by hand, and the effect of scaling.** The four points $(2,1)$, $(1,0)$, $(-1,-1)$, $(-2,0)$ have mean zero. (a) Compute the covariance matrix $\mathbf{S}$ (divisor $n-1$), its eigenvalues and the principal axes. (b) Compute the first principal score of each point, its variance and the share of the variance explained. (c) Reconstruct the point $(2,1)$ with one component, and compute the mean squared reconstruction error of the four points; compare it with $\lambda_2$. (d) Standardize both coordinates to unit variance and repeat (a): what are the principal axes of the correlation matrix and the shares of variance? Why do they differ from those of (a)?
#
# *Hint.* $\sum x^2=10$, $\sum y^2=2$ and $\sum xy=3$, so $\mathbf{X}^\top\mathbf{X}=\begin{pmatrix}10&3\\3&2\end{pmatrix}$, with eigenvalues $11$ and $1$. For (d) the correlation is $3/\sqrt{20}$, and a $2\times2$ correlation matrix has the eigenvectors $(1,\pm1)/\sqrt2$.
#
# **Exercise 13.3 ★★ — When is the best low-rank approximation unique?** (a) Prove that if $\sigma_k>\sigma_{k+1}$ the matrix $\mathbf{X}_k$ is the *only* matrix of rank at most $k$ that minimizes $\lVert\mathbf{X}-\mathbf{B}\rVert_F$. (b) For $\mathbf{X}=\mathbf{I}_2$ and $k=1$, show that every orthogonal projector of rank one is a minimizer. (c) In the *spectral* norm the minimizer is not unique even when $\sigma_k>\sigma_{k+1}$: for $\mathbf{X}=\mathrm{diag}(2,1)$ and $k=1$ find a family of rank-one matrices with $\lVert\mathbf{X}-\mathbf{B}\rVert_2=\sigma_2$.
#
# *Hint.* (a) In the proof of Theorem 13.3 the inequality $\lVert\mathbf{X}-\mathbf{B}\rVert_F\ge\lVert\mathbf{X}-\mathbf{Q}\mathbf{Q}^\top\mathbf{X}\rVert_F$ becomes an equality only if $\mathbf{B}=\mathbf{Q}\mathbf{Q}^\top\mathbf{X}$, and the equality case of Lemma 13.2 forces $c_j=1$ for $j\le k$ when $\lambda_k>\lambda_{k+1}$. (c) Try $\mathbf{B}_t=\mathrm{diag}(t,0)$.
#
# **Exercise 13.4 ★★ — Why the eigenvalues of noise are spread.** Let $\mathbf{X}\in\mathbb{R}^{n\times p}$ have independent $\mathcal{N}(0,1)$ entries and $\mathbf{S}=\mathbf{X}^\top\mathbf{X}/n$. (a) Show that $\mathbb{E}\,\mathrm{tr}\,\mathbf{S}=p$. (b) Show that $\mathbb{E}\,\mathrm{tr}(\mathbf{S}^2)=p(n+p+1)/n$. (c) Deduce that the *empirical variance of the $p$ eigenvalues* of $\mathbf{S}$ has expectation about $(p+1)/n$ although all the population eigenvalues are equal to $1$, and compare with the variance of the Marchenko–Pastur law with $\gamma=p/n$. (d) Why does this make the interval $[1-\delta,1+\delta]$ impossible for the sample eigenvalues unless $p/n$ is small?
#
# *Hint.* (b) $\mathrm{tr}(\mathbf{S}^2)=n^{-2}\sum_{a,b}(\sum_iX_{ia}X_{ib})^2$; for $a\ne b$ the inner sum has second moment $n$, and for $a=b$ it is a $\chi^2_n$ variable with $\mathbb{E}\chi_n^4=n^2+2n$.
#
# **Exercise 13.5 ★★ — Kernel PCA by hand.** Take the three points $x=-1,0,1$ and the kernel $k(x,x')=(1+xx')^2$. (a) Write the Gram matrix $\mathbf{K}$ and the centered matrix $\tilde{\mathbf{K}}=\mathbf{H}\mathbf{K}\mathbf{H}$. (b) Find its nonzero eigenvalues and eigenvectors, and the scores of the three points. (c) The kernel has the explicit feature map $\varphi(x)=(1,\sqrt2x,x^2)$: do PCA of the three feature vectors and compare the eigenvalues and the scores with those of (b). (d) Compute the score of the new point $x^\ast=2$ with the formula (13.12) and with the explicit features.
#
# *Hint.* The matrix $\tilde{\mathbf{K}}$ has constant row sums equal to zero; the vectors $(1,0,-1)$ and $(1,-2,1)$ are eigenvectors, by symmetry. In (d) the training means of the kernel values enter (13.12).
#
# ### Python (computational) exercises
#
# **Exercise 13.6 ★★ — PCR against ridge with many collinear features.** On Diabetes with the split of Chapter 6, expand the ten features with all products of degree at most two (`PolynomialFeatures(2, include_bias=False)`, $65$ columns) and standardize them inside the pipeline. (a) Fit least squares, ridge ($\lambda$ by $10$-fold cross-validation) and principal component regression ($k=1,\dots,65$ by cross-validation); report the cross-validated and the test RMSE. (b) Plot the filter factors of ridge at the chosen $\lambda$ and of PCR at the chosen $k$ against the index $j$ of the singular value (Proposition 13.8). (c) Compare the effective degrees of freedom $\sum_jf_j$ of the two. (d) The first $k$ scores are not necessarily the ones most related to $y$: list the five scores with the largest absolute correlation with $y$ and their rank in the variance order.
#
# *Hint.* The pipeline `make_pipeline(StandardScaler(), PCA(k), LinearRegression())` is PCR; for the filters use the SVD of the standardized, centered training matrix. The degrees of freedom of PCR are $k$.
#
# **Exercise 13.7 ★★ — The rules for $k$ on a subset of Digits.** Take the images of the digit $3$ only (pixels in $[0,1]$, constant pixels removed). (a) Compute the number of components given by $90\%$ and $95\%$ of the variance, Kaiser's rule, parallel analysis, the Gavish–Donoho threshold and the entry-wise cross-validation of Section 13.5. (b) Repeat with all the digits and compare the two columns: do the rules agree more or less on the subset? (c) Add Gaussian noise with standard deviation $0.3$ to the images of the $3$, choose $k$ by cross-validation of the reconstruction error against the clean images, and compare it with the number of eigenvalues of the clean images larger than $0.09$ (Section 13.6.7).
#
# *Hint.* Reuse `parallel_analysis`, `gavish_donoho` and `press_curve` of Section 13.5 (with $k_{\max}$ well below the number of examples, which is small for one class). For (c) the PCA is fitted on the noisy training folds and the error is measured on the clean validation images.
#
# **Exercise 13.8 ★★ — Randomized SVD and the decay of the spectrum.** Build the constructed matrices $\mathbf{A}_\alpha=\mathbf{U}\,\mathrm{diag}(j^{-\alpha})\mathbf{V}^\top$ of size $2000\times500$, with $\mathbf{U}$ and $\mathbf{V}$ obtained by the QR decomposition of Gaussian matrices and $\alpha\in\{0.5,1,2\}$. (a) For $k=20$, oversampling $\rho\in\{0,5,10,20\}$ and $q\in\{0,1,2,4\}$ power iterations, compute the ratio of the Frobenius error of the randomized SVD to the optimal one (mean of $10$ runs) and compare it with the bound (13.10). (b) For which $\alpha$ are the power iterations necessary and for which is oversampling enough? (c) For $\alpha=1$ compute the largest principal angle between the exact and the randomized $20$-dimensional right subspaces as a function of $q$, and relate it to the gap $\sigma_{20}/\sigma_{21}$.
#
# *Hint.* Use `randomized_svd_hmt` of Section 13.8 and `scipy.linalg.subspace_angles`. The singular values of $\mathbf{A}_\alpha$ are exactly $j^{-\alpha}$, so the optimal error is known without computing an SVD.
#
# **Exercise 13.9 ★★ — Kernel PCA on Breast Cancer.** Use the standardized Breast Cancer data with the stratified split $426/143$ of Section 13.6.3. (a) Build the pipeline kernel PCA $(k)$ $\to$ logistic regression ($C=1$, features rescaled by one global constant) for $\gamma\in\{10^{-4},10^{-3},10^{-2},10^{-1}\}$ and $k\in\{2,5,10,20\}$, and report the $10$-fold cross-validated accuracy and the test accuracy. (b) Compare with linear PCA of the same $k$ and with the logistic regression on all thirty features. (c) Verify the limit of Section 13.9.3 on this data: the ratio $\mu_j/(2\gamma\sigma_j^2)$ for $j=1,2,3$ and the correlation with the principal scores for $\gamma=10^{-1},\dots,10^{-4}$. (d) Is there any gain from the nonlinear version on this data set?
#
# *Hint.* `KernelPCA(k, kernel="rbf", gamma=g)` with `eigenvalues_` for (c); the singular values of the centered training matrix give $\sigma_j$.
#
# **Exercise 13.10 ★★★ — Regularized whitening.** Replace the whitening $\lambda_j^{-1/2}$ by $(\lambda_j+\varepsilon)^{-1/2}$ and implement the **ZCA** transform $\mathbf{V}(\boldsymbol\Lambda+\varepsilon\mathbf{I})^{-1/2}\mathbf{V}^\top(\mathbf{x}-\boldsymbol\mu)$ from the SVD, inside a scikit-learn pipeline (a custom transformer with `fit` and `transform`). (a) Verify that for $\varepsilon=0$ the covariance of the transformed standardized Wine data is the identity. (b) For $\varepsilon\in\{0,10^{-3},10^{-2},10^{-1},1,10\}$ compute the $5$-NN accuracy ($5$-fold cross-validation repeated three times) on Wine and Breast Cancer, and the adjusted Rand index of $k$-means on Wine; what is the limit for large $\varepsilon$ and which $\varepsilon$ is best? (c) Add constructed Gaussian noise with standard deviation $0.3$ to the standardized features (new noise at each repetition, in the test folds only) and measure how much each $\varepsilon$ loses; relate your finding to the signal-to-noise ratio of the small-variance directions.
#
# *Hint.* For large $\varepsilon$ the transform is $\approx\varepsilon^{-1/2}\mathbf{I}$, which is the identity up to scale, hence the standardized data. For (c) the noise is added after the fit, to the validation images only, which is the case in which the whitening learned on clean data meets noisy inputs.

# %% [markdown]
# ## What comes next
#
# Chapter 13 closes the classical part of the book, and it closes it on a linear-algebra theme that does not end here. The singular value decomposition explained least squares and ridge regression (Chapter 6), gave the principal components of the covariance matrix of Chapter 2, filtered the noise of Digits, and in kernel PCA diagonalized the Gram matrices of Chapter 9; two questions are left open by what we saw. The components were chosen by a variance, never by a task: Section 13.6.4 showed that the directions that matter for a response may be the weakest ones, and a method that *learns* its features from the labels is what Part IV builds. And the coordinates are linear or fixed by a kernel; the autoencoder of Chapter 20 learns a nonlinear compression with an explicit encoder and decoder, and a network with one hidden layer and no nonlinearity already recovers the principal subspace of this chapter, which is the best starting point for understanding what the nonlinearity adds.
#
# Part IV (Chapters 14 to 21) leaves the classical methods and builds **neural networks**. Chapter 14 introduces the neuron and the layer and gives the installation instructions for PyTorch, the framework used from there on. Chapter 15 derives backpropagation and studies how deep networks are trained (losses, regularization, optimizers); the conditioning of a Hessian, which Chapter 7 tied to the singular values of the data, is what makes the choice of the optimizer matter there. Chapters 16 and 17 are convolutional networks, Chapter 18 sequence models, Chapter 19 attention and transformers, Chapter 20 generative models, and Chapter 21 graph networks, where the graph Laplacian of Section 12.8 returns as the operator that a layer applies.
