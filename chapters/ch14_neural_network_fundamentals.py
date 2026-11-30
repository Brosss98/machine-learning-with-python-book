# %% [markdown]
# # Chapter 14 — Neural Network Fundamentals
#
# *The first thirteen chapters built models by choosing a family of functions and a loss, and then solving for the parameters: a hyperplane, a kernel expansion, a tree, a set of centroids, a subspace. In every case the features of the model were given, by us or by a kernel. This chapter opens Part IV with a different idea: a model whose **features are learned**. A neuron is a linear model followed by a simple nonlinear function, and a network is a composition of layers of neurons, each layer learning the inputs of the next. We define the neuron, the layer and the network, study what such compositions can and cannot represent, write the losses of the output layer, derive the gradient of a small network by hand, and then meet **PyTorch**, the framework that computes such gradients for any composition and that we shall use for the rest of the book.*
#
# ## 14.1 Learning objectives
#
# Almost everything in this chapter is a new reading of something we already know. The logistic regression of Chapter 6 is a network with one neuron; the softmax regression of Section 6.6 is a network with one layer; the random Fourier features of Section 9.7 are a network whose first layer is drawn at random and never trained; the gradient of a loss with respect to the weights was the object of Chapter 7. What is new is the composition, and with it two questions that no earlier chapter had to ask: what can a composition of simple functions represent, and how do we compute the gradient of a loss through many layers?
#
# After working through the chapter you will be able to:
#
# 1. define the **artificial neuron**, its activation functions and their derivatives, and recognize the linear and logistic regression, and the SVM score, as single neurons;
# 2. state and prove the **perceptron** mistake bound, relate it to the margin of Chapter 8, and explain why no single neuron computes the XOR function and how two hidden units do;
# 3. define a **multilayer perceptron**, count its parameters, write its forward pass for a mini-batch, and show that without a nonlinearity any number of layers collapses to one linear map;
# 4. prove the **ReLU interpolation theorem** (a one-hidden-layer network with $n$ units reproduces the piecewise linear interpolant of any function on an interval, with an explicit error bound), state the **universal approximation theorem**, and prove that depth can be exponentially more economical than width;
# 5. choose the output activation and the loss for regression, binary and multiclass problems, derive the gradient $\mathbf{p}-\mathbf{y}$ of the softmax cross-entropy with respect to the logits, and compute a loss in a numerically stable way;
# 6. derive the **gradient of a two-layer network** by the chain rule, check it with finite differences, and see why the initial weights must break the symmetry between hidden units;
# 7. install **PyTorch**, use tensors and **automatic differentiation**, write a network as an `nn.Module`, and write the training loop with a mini-batch loader and an optimizer, checking every step against the NumPy computations of the earlier sections;
# 8. train a first network on three real data sets (Breast Cancer, Digits, Diabetes), compare it honestly with the models of Part II, and measure the effect of the width of the layer, of learning the first layer instead of drawing it at random, and of the scale of the inputs.
#
# We use three real data sets with the splits of the earlier chapters: **Breast Cancer** ($569$ tumors, $30$ features, malignant $=1$; the stratified split $426/143$ of Chapter 5), **Digits** ($1797$ images of $8\times8$ pixels, divided by $16$; the stratified split $1347/450$) and **Diabetes** ($442$ patients, $10$ features; the split $331/111$ of Chapter 6). Because a network has many hyperparameters and an epoch count to choose, we also set aside a *validation* part of every training set ($20\%$) and select the epoch on it, so that the test examples are touched only once per model. Constructed examples (XOR, a few one-dimensional functions, a small network with hand-picked weights) are flagged as such.
#
# :::{admonition} How to read this chapter
# :class: note
# Sections 14.2 to 14.6 use only NumPy, and they are the theory: they can be read before PyTorch is installed. Section 14.7 installs PyTorch and rebuilds in it the objects of the previous sections; Sections 14.8 to 14.10 are the experiments. Chapter 15 continues with the training of deeper networks: backpropagation for any depth, initialization, regularization and optimizers.
# :::

# %%
import copy
import platform
import sys
import time
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.special import erf, expit, logsumexp
from sklearn.datasets import load_breast_cancer, load_diabetes, load_digits, load_iris
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

warnings.filterwarnings("ignore", category=UserWarning)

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

print(f"Python {platform.python_version()}, NumPy {np.__version__}, PyTorch {torch.__version__}")
print("CUDA available:", torch.cuda.is_available(), "| MPS available:", torch.backends.mps.is_available())
_ = torch.manual_seed(SEED)

# %%
# The three data sets, each with a train / validation / test split. The standardization (or the division by 16)
# is fitted on the training part only. Targets: malignant = 1 for Breast Cancer; Diabetes is a regression.
bc = load_breast_cancer()
Xb_trf, Xb_te, yb_trf, yb_te = train_test_split(bc.data, 1 - bc.target, test_size=0.25, random_state=SEED, stratify=bc.target)
Xb_tr, Xb_va, yb_tr, yb_va = train_test_split(Xb_trf, yb_trf, test_size=0.2, random_state=SEED, stratify=yb_trf)
sc_b = StandardScaler().fit(Xb_tr)
Zb_tr, Zb_va, Zb_te = sc_b.transform(Xb_tr), sc_b.transform(Xb_va), sc_b.transform(Xb_te)

dg = load_digits()
Xd_trf, Xd_te, yd_trf, yd_te = train_test_split(dg.data / 16, dg.target, test_size=0.25, random_state=SEED, stratify=dg.target)
Xd_tr, Xd_va, yd_tr, yd_va = train_test_split(Xd_trf, yd_trf, test_size=0.2, random_state=SEED, stratify=yd_trf)

dia = load_diabetes()
Xe_trf, Xe_te, ye_trf, ye_te = train_test_split(dia.data, dia.target, test_size=0.25, random_state=SEED)
Xe_tr, Xe_va, ye_tr, ye_va = train_test_split(Xe_trf, ye_trf, test_size=0.2, random_state=SEED)
sc_e = StandardScaler().fit(Xe_tr)
Ze_tr, Ze_va, Ze_te = sc_e.transform(Xe_tr), sc_e.transform(Xe_va), sc_e.transform(Xe_te)
y_mu, y_sd = ye_tr.mean(), ye_tr.std()                      # the target is standardized for training

print(pd.DataFrame({"Breast Cancer": [len(Xb_tr), len(Xb_va), len(Xb_te), Xb_tr.shape[1]],
                    "Digits": [len(Xd_tr), len(Xd_va), len(Xd_te), Xd_tr.shape[1]],
                    "Diabetes": [len(Xe_tr), len(Xe_va), len(Xe_te), Xe_tr.shape[1]]},
                   index=["train", "validation", "test", "features"]).to_string())

# %% [markdown]
# ## 14.2 The artificial neuron
#
# ### 14.2.1 A linear model followed by a function
#
# An **artificial neuron** with $d$ inputs computes
# $$
# a=\varphi(\mathbf{w}^\top\mathbf{x}+b),\qquad \mathbf{w}\in\mathbb{R}^d,\ b\in\mathbb{R},\tag{14.1}
# $$
# where $\varphi:\mathbb{R}\to\mathbb{R}$ is the **activation function**, $\mathbf{w}$ the vector of **weights** and $b$ the **bias**; the number $z=\mathbf{w}^\top\mathbf{x}+b$ is the **pre-activation** and $a$ the **activation**. The name comes from a crude model of a nerve cell that sums its inputs and fires when the sum is large enough; for us it is a plain mathematical object, and most of the models of Part II are neurons:
#
# | activation $\varphi$ | neuron | where we met it |
# |---|---|---|
# | identity | linear regression, $\hat y=\mathbf{w}^\top\mathbf{x}+b$ | Chapter 6 |
# | sigmoid $\sigma(z)=1/(1+e^{-z})$ | logistic regression, $\hat p=\sigma(\mathbf{w}^\top\mathbf{x}+b)$ | Section 6.4 |
# | identity, read through its sign | the score of a linear SVM, $\mathrm{sign}(\mathbf{w}^\top\mathbf{x}+b)$ | Chapter 8 |
# | the step function | the perceptron of Section 14.2.3 | here |
#
# What a neuron adds to these models is nothing: it *is* these models. The novelty comes from feeding the activations of many neurons to other neurons.
#
# ### 14.2.2 Activation functions
#
# The activation function must be nonlinear (Section 14.3 shows what happens otherwise), and it must be differentiable almost everywhere, because the weights are found by gradient methods. The common choices are, with their derivatives,
#
# | name | $\varphi(z)$ | $\varphi'(z)$ | range |
# |---|---|---|---|
# | sigmoid | $\dfrac1{1+e^{-z}}$ | $\varphi(z)\,(1-\varphi(z))$ | $(0,1)$ |
# | tanh | $\dfrac{e^z-e^{-z}}{e^z+e^{-z}}$ | $1-\varphi(z)^2$ | $(-1,1)$ |
# | ReLU | $\max(z,0)$ | $\mathbb{I}\{z>0\}$ | $[0,\infty)$ |
# | leaky ReLU | $\max(z,\alpha z)$, $\alpha=0.01$ | $1$ if $z>0$, else $\alpha$ | $\mathbb{R}$ |
# | GELU | $z\,\Phi(z)$, $\Phi$ the standard normal c.d.f. | $\Phi(z)+z\,\phi(z)$ | $[-0.17,\infty)$ |
# | SiLU (swish) | $z\,\sigma(z)$ | $\sigma(z)\,(1+z(1-\sigma(z)))$ | $[-0.28,\infty)$ |
#
# The **sigmoid** and the **tanh** are the same function up to scale and shift, $\tanh z=2\sigma(2z)-1$ (the two sides agree to $2\times10^{-16}$ in the code below), and both **saturate**: for large $|z|$ the derivative is almost zero, so that a neuron with a large pre-activation learns very slowly. The **ReLU** (rectified linear unit) does not saturate for $z>0$, is cheap, and is the default in most networks of the last decade; its derivative is $0$ for $z<0$, so that a unit whose pre-activation is negative for every example receives no gradient and cannot recover (a "dead" unit; Worked example 14.1 has one), and at $z=0$ the function is not differentiable and the convention is to take the derivative $0$, as PyTorch does. The leaky ReLU, GELU and SiLU are smooth or leaky variants that avoid the dead region; GELU and SiLU are the activations of the transformers of Chapter 19.

# %%
phi = {"sigmoid": expit, "tanh": np.tanh, "ReLU": lambda z: np.maximum(z, 0),
       "leaky ReLU": lambda z: np.where(z > 0, z, 0.01 * z), "GELU": lambda z: 0.5 * z * (1 + erf(z / np.sqrt(2))), "SiLU": lambda z: z * expit(z)}
dphi = {"sigmoid": lambda z: expit(z) * (1 - expit(z)), "tanh": lambda z: 1 - np.tanh(z) ** 2, "ReLU": lambda z: (z > 0) * 1.0,
        "leaky ReLU": lambda z: np.where(z > 0, 1.0, 0.01),
        "GELU": lambda z: 0.5 * (1 + erf(z / np.sqrt(2))) + z * np.exp(-z ** 2 / 2) / np.sqrt(2 * np.pi),
        "SiLU": lambda z: expit(z) * (1 + z * (1 - expit(z)))}

# the derivatives checked by central differences, and the identity tanh = 2 sigmoid(2z) - 1
zz = np.linspace(-4, 4, 17) + 0.013
err = {k: np.abs((phi[k](zz + 1e-6) - phi[k](zz - 1e-6)) / 2e-6 - dphi[k](zz)).max() for k in phi}
print("largest error of the derivative formulas by central differences:", ", ".join(f"{k} {v:.0e}" for k, v in err.items()))
print(f"tanh(z) - (2 sigmoid(2z) - 1): {np.abs(np.tanh(zz) - (2 * expit(2 * zz) - 1)).max():.1e}")
print(f"maximum of the sigmoid derivative: {dphi['sigmoid'](0.0):.2f}; of the tanh derivative: {dphi['tanh'](0.0):.2f}")
print(pd.DataFrame({"sigmoid'": [dphi["sigmoid"](z) for z in [0, 1, 2, 5, 10]], "tanh'": [dphi["tanh"](z) for z in [0, 1, 2, 5, 10]]},
                   index=pd.Index([0, 1, 2, 5, 10], name="z")).to_string(float_format=lambda v: f"{v:.3e}"))

# %%
def figure_14_1():
    zg = np.linspace(-4, 4, 400)
    cols = {"sigmoid": BLUE, "tanh": ORANGE, "ReLU": GREEN, "leaky ReLU": SKY, "GELU": VERMILION, "SiLU": PURPLE}
    styles = {"sigmoid": "-", "tanh": "--", "ReLU": "-", "leaky ReLU": ":", "GELU": "-.", "SiLU": "--"}
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8))
    for k in phi:
        axes[0].plot(zg, phi[k](zg), color=cols[k], ls=styles[k], lw=2, label=k)
        axes[1].plot(zg, dphi[k](zg), color=cols[k], ls=styles[k], lw=2, label=k)
    axes[0].set_ylim(-1.3, 3.2); axes[1].set_ylim(-0.1, 1.3)
    axes[0].set_title("(a) activation $\\varphi(z)$"); axes[1].set_title("(b) derivative $\\varphi'(z)$")
    for ax in axes:
        ax.set_xlabel("pre-activation $z$")
    axes[0].legend(frameon=False, ncol=2, loc="upper left")
    plt.tight_layout(); plt.show()


figure_14_1()

# %% [markdown]
# **Figure 14.1** shows the six functions and their derivatives. The sigmoid never has a derivative above $0.25$ and the tanh never above $1$; at $z=5$ the derivatives are $6.6\times10^{-3}$ and $1.8\times10^{-4}$, and at $z=10$ they are $4.5\times10^{-5}$ and $8.2\times10^{-9}$, so a unit that is pushed far into saturation is almost impossible to move by gradient descent. This is the first appearance of a problem that dominates Chapter 15: the gradient of a deep network is a product of such derivatives.
#
# ### 14.2.3 The perceptron
#
# The first learning machine of this kind was the **perceptron** of Rosenblatt (1958): a neuron with the step activation, $\hat y=\mathrm{sign}(\mathbf{w}^\top\mathbf{x}+b)\in\{-1,+1\}$, trained by a rule that is a remarkable precursor of Chapter 7: cycle through the examples, and whenever one is misclassified, add it to the weight vector. To simplify the notation we absorb the bias into the weights by appending a constant coordinate, $\tilde{\mathbf{x}}=(\mathbf{x},1)$ and $\tilde{\mathbf{w}}=(\mathbf{w},b)$, so that the neuron is $\mathrm{sign}(\tilde{\mathbf{w}}^\top\tilde{\mathbf{x}})$.
#
# > **Perceptron algorithm.** Start from $\tilde{\mathbf{w}}=\mathbf{0}$. Repeat until a full pass makes no mistake: for each example $i$, if $y_i\,\tilde{\mathbf{w}}^\top\tilde{\mathbf{x}}_i\le0$, set $\tilde{\mathbf{w}}\leftarrow\tilde{\mathbf{w}}+y_i\tilde{\mathbf{x}}_i$.
#
# The update is a step of stochastic gradient descent with step $1$ on the loss $\max(0,-y\,\tilde{\mathbf{w}}^\top\tilde{\mathbf{x}})$, the hinge loss of Chapter 8 with the margin $1$ replaced by $0$. The algorithm terminates when the data are linearly separable, and the number of updates is bounded by a quantity that depends on the margin of Chapter 8.
#
# :::{admonition} Theorem 14.1 (perceptron mistake bound, Novikoff 1962)
# :class: tip
# Let $\tilde{\mathbf{x}}_1,\dots,\tilde{\mathbf{x}}_n$ satisfy $\lVert\tilde{\mathbf{x}}_i\rVert\le R$, and suppose that there is a unit vector $\mathbf{u}$ and a number $\gamma>0$ with $y_i\,\mathbf{u}^\top\tilde{\mathbf{x}}_i\ge\gamma$ for all $i$. Then the perceptron algorithm makes at most
# $$
# \Big(\frac{R}{\gamma}\Big)^2\tag{14.2}
# $$
# mistakes in total, whatever the order in which the examples are presented, and so it terminates.
# :::
#
# :::{admonition} Proof
# :class: dropdown
# Let $\tilde{\mathbf{w}}_t$ be the weight vector after $t$ mistakes, $\tilde{\mathbf{w}}_0=\mathbf{0}$. At the $t$-th mistake the example $(\tilde{\mathbf{x}},y)$ satisfies $y\,\tilde{\mathbf{w}}_{t-1}^\top\tilde{\mathbf{x}}\le0$ and $\tilde{\mathbf{w}}_t=\tilde{\mathbf{w}}_{t-1}+y\tilde{\mathbf{x}}$. Two facts follow. First, $\mathbf{u}^\top\tilde{\mathbf{w}}_t=\mathbf{u}^\top\tilde{\mathbf{w}}_{t-1}+y\,\mathbf{u}^\top\tilde{\mathbf{x}}\ge\mathbf{u}^\top\tilde{\mathbf{w}}_{t-1}+\gamma$, so $\mathbf{u}^\top\tilde{\mathbf{w}}_t\ge t\gamma$. Second, $\lVert\tilde{\mathbf{w}}_t\rVert^2=\lVert\tilde{\mathbf{w}}_{t-1}\rVert^2+2y\,\tilde{\mathbf{w}}_{t-1}^\top\tilde{\mathbf{x}}+\lVert\tilde{\mathbf{x}}\rVert^2\le\lVert\tilde{\mathbf{w}}_{t-1}\rVert^2+R^2$, so $\lVert\tilde{\mathbf{w}}_t\rVert^2\le tR^2$. By the Cauchy–Schwarz inequality $t\gamma\le\mathbf{u}^\top\tilde{\mathbf{w}}_t\le\lVert\tilde{\mathbf{w}}_t\rVert\le\sqrt t\,R$, hence $t\le R^2/\gamma^2$. $\square$
# :::
#
# The bound has the shape of the margin bounds of Chapter 8: the ratio of the radius of the data to the margin, squared, and nothing else; in particular it does not depend on the dimension or on the number of examples. On the two linearly separable Iris species of Section 8.2 (petal length and width, in centimeters) we can check it: the margin $\gamma$ of the maximum-margin separator, computed in the augmented space, gives a bound, and the algorithm is run with $20$ random orders of the examples.

# %%
iris = load_iris()
m01 = iris.target < 2
X_ir = iris.data[m01][:, 2:4]                                   # petal length and width of setosa and versicolor
y_ir = np.where(iris.target[m01] == 0, -1, 1)


def perceptron(Xa, y, seed, max_epochs=1000):
    """Return (number of mistakes, number of epochs used or None if it never stopped, weights)."""
    rng = np.random.default_rng(seed)
    w, mistakes = np.zeros(Xa.shape[1]), 0
    for epoch in range(max_epochs):
        errors = 0
        for i in rng.permutation(len(y)):
            if y[i] * (Xa[i] @ w) <= 0:
                w += y[i] * Xa[i]
                mistakes += 1
                errors += 1
        if errors == 0:
            return mistakes, epoch + 1, w
    return mistakes, None, w


def bound_and_run(X, y, n_orders=20):
    Xa = np.c_[X, np.ones(len(X))]
    svm = SVC(kernel="linear", C=1e8).fit(X, y)                 # a hard-margin separator
    u = np.r_[svm.coef_[0], svm.intercept_[0]]
    gamma = np.min(y * (Xa @ u)) / np.linalg.norm(u)            # its margin in the augmented space
    R = np.max(np.linalg.norm(Xa, axis=1))
    runs = [perceptron(Xa, y, s) for s in range(n_orders)]
    return gamma, R, (R / gamma) ** 2, [r[0] for r in runs], [r[1] for r in runs]


rows = []
for name, X in [("petal cm (raw)", X_ir), ("petal cm (standardized)", (X_ir - X_ir.mean(axis=0)) / X_ir.std(axis=0))]:
    gamma, R, bnd, mist, eps = bound_and_run(X, y_ir)
    rows.append({"features": name, "gamma": gamma, "R": R, "bound (R/gamma)^2": bnd, "mistakes (min / median / max)": f"{min(mist)} / {np.median(mist):.1f} / {max(mist)}", "max epochs": max(eps)})
print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:.3f}"))

# %% [markdown]
# The bound is valid in both cases and is far from tight (at most $20$ mistakes against a bound of $494$ in raw centimeters, at most $2$ against $14.6$ for the standardized features), but it shows something useful: the bound depends on the *scale* through the ratio $R/\gamma$ of the radius to the margin in the augmented space, and the standardized features, whose margin is large compared with the radius, have a much smaller bound, and the algorithm too makes fewer mistakes. The same lesson, that the scale of the inputs matters for a learning algorithm that uses the raw coordinates, comes back in Section 14.10.
#
# When the data are *not* separable the perceptron never stops. The algorithm below, run for a large number of epochs, does not terminate on the XOR data (Section 14.2.4) or on the Iris species versicolor and virginica, which overlap in petal length and width: the weights keep cycling, and the perceptron has no mechanism for settling on a good compromise. This is the reason why the later models replace the step function by a smooth activation and the mistakes by a smooth loss, so that gradient descent converges to a minimum of the loss even when no perfect separator exists.

# %%
XOR_X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
XOR_y = np.array([-1, 1, 1, -1])                               # the XOR function, with labels in {-1, +1}
mist_xor, ep_xor, _ = perceptron(np.c_[XOR_X, np.ones(4)], XOR_y, 0, max_epochs=200)
m12 = iris.target > 0
mist_vv, ep_vv, _ = perceptron(np.c_[iris.data[m12][:, 2:4], np.ones(m12.sum())], np.where(iris.target[m12] == 1, -1, 1), 0, max_epochs=500)
print(f"XOR: {mist_xor} mistakes in 200 epochs, stopped: {ep_xor is not None}")
print(f"versicolor vs virginica (petal length and width): {mist_vv} mistakes in 500 epochs, stopped: {ep_vv is not None}")

# %% [markdown]
# ### 14.2.4 What one neuron cannot do, and what two can
#
# The XOR function, $y=1$ when exactly one of the two inputs is $1$, is the simplest function that no single neuron of the form (14.1) computes with a threshold: the points $(0,0)$ and $(1,1)$ have label $0$, the points $(0,1)$ and $(1,0)$ have label $1$, and the segment that joins the two points of one class crosses the segment that joins the two of the other, at $(\tfrac12,\tfrac12)$. A half-plane that contains both points of a class contains their midpoint, which is also the midpoint of the other pair, so it cannot exclude the other class; no hyperplane separates the classes. The observation that a single perceptron cannot compute XOR was one of the arguments of Minsky and Papert (1969) against the early enthusiasm for neural networks.
#
# Two hidden units solve it. Consider the **constructed** network with weights chosen by hand
# $$
# h_1=\max(0,x_1+x_2),\qquad h_2=\max(0,x_1+x_2-1),\qquad \hat y=h_1-2h_2 .\tag{14.3}
# $$
# On the four inputs the hidden vectors $(h_1,h_2)$ are $(0,0)$, $(1,0)$, $(1,0)$ and $(2,1)$, and the outputs are $0,1,1,0$, the XOR function. The first layer maps the plane to another plane in which the two points of the class $1$ are *merged* at $(1,0)$ and the classes are separated by a line (**Figure 14.2**): the hidden layer has learned (here, been given) a representation in which the problem is linear. This is what the layers of a network do.

# %%
def figure_14_2():
    X = XOR_X
    Hh = np.maximum(X @ np.array([[1, 1], [1, 1]]).T + np.array([0, -1]), 0)       # hidden activations of (14.3)
    out = Hh @ np.array([1, -2])
    assert np.array_equal(out, [0, 1, 1, 0])
    cls = np.array([0, 1, 1, 0])
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.0))
    for ax, P, title, labels in [(axes[0], X, "(a) input plane $(x_1,x_2)$", ("$x_1$", "$x_2$")), (axes[1], Hh, "(b) hidden plane $(h_1,h_2)$", ("$h_1$", "$h_2$"))]:
        for c, mk, col in [(0, "o", BLUE), (1, "^", VERMILION)]:
            ax.scatter(P[cls == c, 0], P[cls == c, 1], s=110, marker=mk, color=col, edgecolor="black", zorder=3,
                       label=f"class {c}" if c == 0 else "class 1 (two points merged)" if P is Hh else "class 1")
        ax.set_title(title); ax.set_xlabel(labels[0]); ax.set_ylabel(labels[1])
    axes[0].set_xlim(-0.4, 1.4); axes[0].set_ylim(-0.4, 1.4)
    axes[0].plot([0, 1], [0, 1], color="#999999", lw=1.5, ls=":"); axes[0].plot([0, 1], [1, 0], color="#999999", lw=1.5, ls=":")
    hh = np.linspace(-0.2, 2.4, 50)
    axes[1].plot(hh, 0.5 * hh - 0.25, color="black", lw=2, ls="--", label="linear separator $h_1-2h_2=1/2$")
    axes[1].set_xlim(-0.3, 2.4); axes[1].set_ylim(-0.4, 1.4)
    for ax in axes:
        ax.legend(frameon=False, loc="upper left", fontsize=9)
    plt.tight_layout(); plt.show()


figure_14_2()

# %% [markdown]
# ## 14.3 Layers and networks
#
# ### 14.3.1 The multilayer perceptron
#
# A **multilayer perceptron** (MLP, also called a fully connected or *dense* feed-forward network) stacks layers of neurons, each layer reading the activations of the previous one. With $L$ layers, widths $n_0=d$ (the input), $n_1,\dots,n_L$ and activations $\varphi_1,\dots,\varphi_L$,
# $$
# \mathbf{a}^{(0)}=\mathbf{x},\qquad \mathbf{z}^{(l)}=\mathbf{W}^{(l)}\mathbf{a}^{(l-1)}+\mathbf{b}^{(l)},\qquad \mathbf{a}^{(l)}=\varphi_l\big(\mathbf{z}^{(l)}\big),\quad l=1,\dots,L,\tag{14.4}
# $$
# with $\mathbf{W}^{(l)}\in\mathbb{R}^{n_l\times n_{l-1}}$ the weight matrix of layer $l$, whose row $j$ holds the weights of neuron $j$, and $\mathbf{b}^{(l)}\in\mathbb{R}^{n_l}$ the biases; the network computes $f(\mathbf{x})=\mathbf{a}^{(L)}$. The layers $1,\dots,L-1$ are the **hidden layers**, and their activations are the **learned features** of the model; the last layer is the **output layer**, whose activation depends on the task (Section 14.5). The word *deep* refers to the number of hidden layers.
#
# The number of parameters is
# $$
# \sum_{l=1}^Ln_l\,(n_{l-1}+1),\tag{14.5}
# $$
# one weight per connection and one bias per neuron. For a mini-batch with the examples as the rows of a matrix $\mathbf{X}\in\mathbb{R}^{m\times d}$, the whole layer is one matrix product, $\mathbf{A}^{(l)}=\varphi_l\big(\mathbf{A}^{(l-1)}\mathbf{W}^{(l)\top}+\mathbf{1}\mathbf{b}^{(l)\top}\big)$, which is why networks run so well on hardware designed for matrix multiplication; this is also the convention of PyTorch, where `nn.Linear(n_in, n_out)` stores a weight of shape `(n_out, n_in)`.
#
# The weight matrix of a layer has an SVD (Chapter 13), and it gives the geometry of the linear part of the layer: a rotation $\mathbf{V}^\top$ of the input, a stretching of each axis by a singular value $\sigma_j$, a rotation $\mathbf{U}$ in the output space, and then the bias and the activation bend the result. The singular values of a weight matrix, their spread (the condition number of Section 13.2) and their rank are therefore natural measures of what a layer does; Exercise 14.10 measures them on a trained network.

# %%
def n_params(sizes):
    """Number of parameters (14.5) of a dense network with layer widths sizes = [n_0, n_1, ..., n_L]."""
    return sum(n_out * (n_in + 1) for n_in, n_out in zip(sizes[:-1], sizes[1:]))


archs = {"Digits: softmax regression 64-10": [64, 10], "Digits: 64-64-10": [64, 64, 10], "Digits: 64-128-64-10": [64, 128, 64, 10],
         "Breast Cancer: logistic 30-1": [30, 1], "Breast Cancer: 30-16-1": [30, 16, 1], "Breast Cancer: 30-64-32-1": [30, 64, 32, 1],
         "Diabetes: linear 10-1": [10, 1], "Diabetes: 10-32-1": [10, 32, 1], "Diabetes: 10-64-64-1": [10, 64, 64, 1]}
print(pd.DataFrame({"parameters": {k: n_params(v) for k, v in archs.items()}}).to_string())


def mlp_forward(params, X, act=np.tanh):
    """Forward pass (14.4) on a batch; params = [(W1, b1), ..., (WL, bL)], identity on the last layer."""
    A = X
    for i, (W, b) in enumerate(params):
        Z = A @ W.T + b
        A = act(Z) if i < len(params) - 1 else Z
    return A

# %% [markdown]
# ### 14.3.2 Why the activations must be nonlinear
#
# :::{admonition} Proposition 14.2 (a network without nonlinearity is a linear model)
# :class: tip
# If all the activations $\varphi_l$ are the identity, the network computes $f(\mathbf{x})=\mathbf{W}\mathbf{x}+\mathbf{b}$ with $\mathbf{W}=\mathbf{W}^{(L)}\cdots\mathbf{W}^{(1)}$, and $\mathrm{rank}(\mathbf{W})\le\min_l n_l$.
# :::
#
# *Proof.* By induction on the layers, $\mathbf{a}^{(l)}=\mathbf{W}^{(l)}\cdots\mathbf{W}^{(1)}\mathbf{x}+\mathbf{c}^{(l)}$ for a vector $\mathbf{c}^{(l)}$ that does not depend on $\mathbf{x}$. The rank of a product is at most the smallest rank of its factors, and the rank of $\mathbf{W}^{(l)}$ is at most $n_l$. $\square$
#
# Depth buys nothing without a nonlinearity: a network with $100$ linear layers is a linear model with a factorized matrix, and a layer of width $k$ in the middle limits the model to maps of rank at most $k$. The nonlinear activation is what makes the composition richer than any of its layers. (A *linear* bottleneck is nevertheless useful: a network with identity activations and a hidden layer of width $k$, trained to reconstruct its input, finds the principal subspace of Chapter 13; this is the starting point of the autoencoders of Chapter 20.)
#
# ### 14.3.3 Equivalent parameters
#
# Different parameters can give the same function. Permuting the hidden units of a layer (rows of $\mathbf{W}^{(1)}$ and entries of $\mathbf{b}^{(1)}$, together with the corresponding columns of $\mathbf{W}^{(2)}$) does not change the output, so a layer of $m$ hidden units has at least $m!$ equivalent parameter vectors; for the tanh, changing the signs of the incoming and the outgoing weights of a unit does not change it either, and for the ReLU, multiplying the incoming weights and bias by $c>0$ and the outgoing weights by $1/c$ does not. The loss function of a network is therefore never convex in the parameters (the average of two equivalent solutions is generally not a solution): the non-convex landscape of Section 7.9 is the normal case here, and we shall see in Chapter 15 that this is much less of an obstacle than it seems.

# %%
rng = np.random.default_rng(SEED)
sizes_demo = [8, 5, 3, 6, 5]
Ws = [rng.normal(size=(a, b)) for a, b in zip(sizes_demo[1:], sizes_demo[:-1])]          # four linear layers, shapes (5,8), (3,5), (6,3), (5,6)
Wprod = Ws[3] @ Ws[2] @ Ws[1] @ Ws[0]
print(f"product of the four weight matrices: shape {Wprod.shape}, rank {np.linalg.matrix_rank(Wprod)} (smallest width: {min(sizes_demo[1:])})")
x_demo = rng.normal(size=8)
a_demo = x_demo
for W in Ws:
    a_demo = W @ a_demo
print(f"network with identity activations versus the single matrix: max difference {np.abs(a_demo - Wprod @ x_demo).max():.1e}")

# equivalent parameters: permutation of the hidden units (tanh) and rescaling (ReLU)
W1, b1 = rng.normal(size=(7, 5)), rng.normal(size=7)
W2, b2 = rng.normal(size=(3, 7)), rng.normal(size=3)
Xq = rng.normal(size=(10, 5))
f0 = mlp_forward([(W1, b1), (W2, b2)], Xq)
perm = rng.permutation(7)
f1 = mlp_forward([(W1[perm], b1[perm]), (W2[:, perm], b2)], Xq)
relu = lambda z: np.maximum(z, 0)
c = np.exp(rng.normal(size=7))
fr0 = mlp_forward([(W1, b1), (W2, b2)], Xq, relu)
fr1 = mlp_forward([(c[:, None] * W1, c * b1), (W2 / c, b2)], Xq, relu)
print(f"permuting the 7 hidden units: max change of the output {np.abs(f0 - f1).max():.1e}; ReLU rescaling by c: {np.abs(fr0 - fr1).max():.1e}")

# %% [markdown]
# ## 14.4 What can a network represent?
#
# ### 14.4.1 One hidden layer in one dimension: the ReLU interpolation theorem
#
# How rich is the family of functions that a one-hidden-layer network computes? In one dimension and with the ReLU activation the answer is exact and elementary. Let $f:[0,1]\to\mathbb{R}$ be continuous, divide the interval at the knots $x_k=k/n$, $k=0,\dots,n$, and let $s_k=n\,(f(x_{k+1})-f(x_k))$ be the slope of the chord over the $k$-th cell. Define
# $$
# f_n(x)=f(0)+\sum_{k=0}^{n-1}c_k\,\max(0,x-x_k),\qquad c_0=s_0,\quad c_k=s_k-s_{k-1}\ (k\ge1).\tag{14.6}
# $$
# This is a network with $n$ hidden ReLU units (input weight $1$, bias $-x_k$) and output weights $c_k$.
#
# :::{admonition} Theorem 14.3 (ReLU interpolation)
# :class: tip
# The function $f_n$ of (14.6) is the continuous piecewise linear interpolant of $f$ at the knots: $f_n(x_k)=f(x_k)$ for all $k$, and it is linear on each cell. Consequently
# $$
# \lVert f-f_n\rVert_\infty\le\omega_f\Big(\frac1n\Big),\tag{14.7}
# $$
# where $\omega_f(\delta)=\sup_{|x-y|\le\delta}|f(x)-f(y)|$ is the modulus of continuity of $f$. If $f$ is $L$-Lipschitz the error is at most $L/(2n)$, and if $f$ is twice continuously differentiable it is at most $\lVert f''\rVert_\infty/(8n^2)$.
# :::
#
# :::{admonition} Proof
# :class: dropdown
# On the cell $[x_k,x_{k+1}]$ only the units $0,\dots,k$ are active, and the slope of $f_n$ there is $c_0+\dots+c_k=s_k$ (the sum telescopes), the slope of the chord. The function $f_n$ is continuous and $f_n(x_0)=f(0)$; since it is linear with slope $s_k$ on the $k$-th cell, $f_n(x_{k+1})=f_n(x_k)+s_k/n=f(x_{k+1})$ by induction, so it interpolates. Inside a cell write $x=\lambda x_k+(1-\lambda)x_{k+1}$ with $\lambda\in[0,1]$; then $f_n(x)=\lambda f(x_k)+(1-\lambda)f(x_{k+1})$ and $f(x)-f_n(x)=\lambda\,(f(x)-f(x_k))+(1-\lambda)\,(f(x)-f(x_{k+1}))$, whose absolute value is at most $\omega_f(1/n)$ since both $x$-distances are at most $1/n$. For an $L$-Lipschitz $f$ the two distances are $(1-\lambda)/n$ and $\lambda/n$, so the bound becomes $L\cdot2\lambda(1-\lambda)/n\le L/(2n)$. For $f\in C^2$ the classical error formula of linear interpolation gives $|f(x)-f_n(x)|=\tfrac12|f''(\xi)|\,(x-x_k)(x_{k+1}-x)\le\lVert f''\rVert_\infty/(8n^2)$. $\square$
# :::
#
# The theorem says more than "networks can approximate": it gives the *rate* in terms of the number of hidden units, and the rate depends on how regular the function is. Let us check the three cases on constructed functions on $[0,1]$: the smooth $\sin(2\pi x)$ (with $\lVert f''\rVert_\infty=4\pi^2$), the Lipschitz $|x-\tfrac13|$ (with $L=1$) and the function $\sqrt{|x-\tfrac13|}$, which is only Hölder continuous of order $\tfrac12$ (so $\omega_f(\delta)\le\sqrt\delta$).

# %%
relu = lambda z: np.maximum(z, 0)


def relu_interpolant(f, n):
    """The network (14.6): returns the function x -> f_n(x) and its output weights c."""
    xk = np.linspace(0, 1, n + 1)
    fk = f(xk)
    slopes = np.diff(fk) * n
    c = np.r_[slopes[0], np.diff(slopes)]
    return (lambda x: fk[0] + relu(np.asarray(x)[..., None] - xk[:-1]) @ c), c


targets = {"sin(2 pi x)": (lambda x: np.sin(2 * np.pi * x), lambda n: (2 * np.pi) ** 2 / (8 * n ** 2)),
           "|x - 1/3|": (lambda x: np.abs(x - 1 / 3), lambda n: 1 / (2 * n)),
           "sqrt|x - 1/3|": (lambda x: np.sqrt(np.abs(x - 1 / 3)), lambda n: 1 / np.sqrt(n))}
xg = np.linspace(0, 1, 20001)
ns = [4, 8, 16, 32, 64, 128]
interp_err = {name: [np.max(np.abs(f(xg) - relu_interpolant(f, n)[0](xg))) for n in ns] for name, (f, _) in targets.items()}
tab = pd.DataFrame({f"{name}: {kind}": [(interp_err[name] if kind == "error" else [bnd(n) for n in ns])[i] for i in range(len(ns))]
                    for name, (_, bnd) in targets.items() for kind in ["error", "bound"]}, index=pd.Index(ns, name="n"))
print(tab.to_string(float_format=lambda v: f"{v:.2e}"))
slopes_fit = {name: np.polyfit(np.log(ns[2:]), np.log(interp_err[name][2:]), 1)[0] for name in targets}
print("fitted slope of log error against log n (n >= 16):", ", ".join(f"{k}: {v:.2f}" for k, v in slopes_fit.items()))

# an exact check of the theorem: the network interpolates, and the output weights are the slope changes
f_sin, _ = targets["sin(2 pi x)"]
fn8, c8 = relu_interpolant(f_sin, 8)
print(f"n = 8: error at the knots {np.abs(fn8(np.linspace(0, 1, 9)) - f_sin(np.linspace(0, 1, 9))).max():.1e}; the 8 output weights are", np.round(c8, 3))


def figure_14_3():
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.9))
    xg2 = np.linspace(0, 1, 800)
    axes[0].plot(xg2, f_sin(xg2), color="black", lw=2, label="$f(x)=\\sin 2\\pi x$")
    for n, col, ls in [(4, ORANGE, "-"), (8, VERMILION, "--")]:
        fn, _ = relu_interpolant(f_sin, n)
        axes[0].plot(xg2, fn(xg2), color=col, ls=ls, lw=2, label=f"$n={n}$ hidden units")
        axes[0].plot(np.linspace(0, 1, n + 1), f_sin(np.linspace(0, 1, n + 1)), "o", color=col, ms=5)
    axes[0].set_title("(a) the network (14.6) interpolates at its knots"); axes[0].set_xlabel("$x$"); axes[0].legend(frameon=False, fontsize=9, loc="upper right")
    styles = {"sin(2 pi x)": (BLUE, "o"), "|x - 1/3|": (ORANGE, "s"), "sqrt|x - 1/3|": (GREEN, "^")}
    for name, (col, mk) in styles.items():
        axes[1].loglog(ns, interp_err[name], marker=mk, color=col, lw=1.8, label=f"{name.replace('pi', 'π').replace('sqrt', '√')}: slope {slopes_fit[name]:.2f}")
        axes[1].loglog(ns, [targets[name][1](n) for n in ns], color=col, ls=":", lw=1.5)
    axes[1].set_title("(b) error against $n$ (dotted: bounds of Theorem 14.3)"); axes[1].set_xlabel("number of hidden units $n$"); axes[1].set_ylabel("maximum error")
    axes[1].set_xticks(ns); axes[1].set_xticklabels(ns); axes[1].minorticks_off(); axes[1].legend(frameon=False, fontsize=9, loc="lower left")
    plt.tight_layout(); plt.show()


figure_14_3()

# %% [markdown]
# In **Figure 14.3(b)** the smooth function has an error that decays like $n^{-2}$ (slope $-2$ on the log–log plot), the Lipschitz function like $n^{-1}$ and the Hölder function like $n^{-1/2}$, matching the three bounds of Theorem 14.3, which hold in every row of the table. The rate of approximation by $n$ hidden units is the same as that of the piecewise linear interpolation, and it is governed by the regularity of the target, not by the architecture.
#
# ### 14.4.2 The universal approximation theorem
#
# The one-dimensional construction extends, with different arguments, to any dimension and to a large class of activations. The result below is the cornerstone of the theory of neural networks; we state it without proof.
#
# :::{admonition} Theorem 14.4 (universal approximation; Cybenko 1989, Hornik 1991, Leshno et al. 1993)
# :class: tip
# Let $\varphi:\mathbb{R}\to\mathbb{R}$ be continuous and not a polynomial, let $K\subset\mathbb{R}^d$ be compact and let $f:K\to\mathbb{R}$ be continuous. For every $\varepsilon>0$ there are a width $m$ and parameters $\mathbf{w}_j\in\mathbb{R}^d$, $b_j,c_j\in\mathbb{R}$ such that
# $$
# \sup_{\mathbf{x}\in K}\Big|f(\mathbf{x})-\sum_{j=1}^mc_j\,\varphi(\mathbf{w}_j^\top\mathbf{x}+b_j)\Big|<\varepsilon .
# $$
# :::
#
# For $d=1$, $K=[0,1]$ and the ReLU, Theorem 14.3 is a proof, with the explicit width $m=n$. Three remarks keep the theorem in perspective. First, it is an *existence* statement: it does not say how large $m$ must be, how to find the parameters, or that gradient descent on the training loss finds them. Second, the width needed may be enormous: for functions that are only Lipschitz in $d$ dimensions the known rates have the number of units growing like $\varepsilon^{-d}$, the curse of dimensionality of Section 4.7 reappearing in another form (Pinkus 1999 surveys the results). Third, the statement is about approximation; the generalization of a network trained on $n$ examples is a different question, which Chapter 3 formulated and which we shall meet again in Chapter 15. What the theorem does say is reassuring and important: the hidden layer family is not too small, and the approximation error can be driven to zero by the width alone.
#
# ### 14.4.3 Depth against width
#
# If one hidden layer is enough, why use many? A clean answer comes from counting the linear pieces of a ReLU network on the real line.
#
# :::{admonition} Proposition 14.5 (depth can be exponentially more economical than width)
# :class: tip
# (a) A function computed by a network with one hidden layer of $m$ ReLU units on $\mathbb{R}$ is piecewise linear with at most $m+1$ pieces.
#
# (b) Let $g(x)=2\max(0,x)-4\max(0,x-\tfrac12)$, the tent map of $[0,1]$ ($g(x)=2x$ on $[0,\frac12]$, $g(x)=2-2x$ on $[\frac12,1]$). The $k$-fold composition $g^{\circ k}$ is a ReLU network with $k$ hidden layers of width $2$ and has exactly $2^k$ linear pieces on $[0,1]$.
#
# (c) Hence a network with *one* hidden layer that equals $g^{\circ k}$ on $[0,1]$ needs at least $2^k-1$ hidden units.
# :::
#
# :::{admonition} Proof
# :class: dropdown
# (a) Each unit $\max(0,wx+b)$ is linear except at the single point $-b/w$, so the sum of $m$ units, plus an affine function, is linear between at most $m$ breakpoints. (b) Induction on $k$: $g$ maps $[0,\tfrac12]$ and $[\tfrac12,1]$ linearly onto $[0,1]$, one increasing and one decreasing. Suppose $g^{\circ(k-1)}$ has $2^{k-1}$ linear pieces, each mapped onto $[0,1]$. Applying $g$ splits each piece into two linear pieces (the part where the inner function is below $\tfrac12$ and the part where it is above), each mapped onto $[0,1]$, so $g^{\circ k}$ has $2^k$ pieces. (c) follows from (a). $\square$
# :::
#
# The composition has $2k$ hidden units and $6k+1$ parameters; a shallow network that reproduces it needs at least $2^k-1$ units and so $3(2^k-1)+1$ parameters: for $k=10$ that is $61$ parameters against at least $3070$. The reason is that a deep network *reuses* the pieces: each layer folds the interval onto itself, and the next layer acts on the folded picture. The statement is for a constructed function; what it shows is that depth is not merely a convenience, and that the compositional structure of a problem (a hierarchy of features) can be matched by the architecture. Whether real data have this structure is an empirical question that the convolutional networks of Chapters 16 and 17 answer in the affirmative for images.

# %%
tent = lambda x: 2 * relu(x) - 4 * relu(x - 0.5)


def tent_power(x, k):
    for _ in range(k):
        x = tent(x)
    return x


def count_pieces(y, x):
    """Number of linear pieces of the sampled function: slope changes plus one."""
    slopes = np.diff(y) / np.diff(x)
    return int(np.sum(np.abs(np.diff(slopes)) > 1e-6 * np.abs(slopes).max()) + 1)


xs_t = np.linspace(0, 1, 2 ** 14 + 1)
rows = []
for k in range(1, 10):
    p = count_pieces(tent_power(xs_t, k), xs_t)
    rows.append({"depth k": k, "hidden units 2k": 2 * k, "parameters 6k+1": 6 * k + 1, "pieces": p, "2^k": 2 ** k, "shallow net needs at least": 2 ** k - 1})
print(pd.DataFrame(rows).to_string(index=False))
print("range of g^k on [0, 1] for k = 1..9:", sorted({(round(float(tent_power(xs_t, k).min()), 3), round(float(tent_power(xs_t, k).max()), 3)) for k in range(1, 10)}))


def figure_14_4():
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4))
    xs = np.linspace(0, 1, 2001)
    for k, col, ls in [(1, BLUE, "-"), (2, ORANGE, "--"), (3, VERMILION, "-")]:
        axes[0].plot(xs, tent_power(xs, k), color=col, ls=ls, lw=2, label=f"$k={k}$: {2 ** k} pieces, {2 * k} hidden units")
    axes[0].set_title("(a) compositions of the tent map $g$"); axes[0].set_xlabel("$x$"); axes[0].legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=1)
    ks = np.arange(1, 10)
    axes[1].semilogy(2 * ks, 2.0 ** ks, "o-", color=BLUE, lw=2, label="deep: $2k$ units in $k$ layers of width 2")
    axes[1].semilogy(2 * ks, 2 * ks + 1.0, "s--", color=ORANGE, lw=2, label="shallow: at most $m+1$ pieces")
    axes[1].set_title("(b) linear pieces against hidden units"); axes[1].set_xlabel("number of hidden units"); axes[1].set_ylabel("number of linear pieces")
    axes[1].legend(frameon=False, fontsize=9, loc="upper left")
    plt.tight_layout(); plt.show()


figure_14_4()

# %% [markdown]
# ## 14.5 The output layer and the loss
#
# The hidden layers learn features; the **output layer** and the **loss** say what the network is asked to predict, and they are the models of Chapter 6 with the linear score $\mathbf{w}^\top\mathbf{x}$ replaced by the output $\mathbf{z}=\mathbf{z}^{(L)}$ of the last affine layer (the **logits**). The choices are the same as there.
#
# | task | output layer | loss $\ell$ | origin |
# |---|---|---|---|
# | regression | identity, $\hat y=z$ | squared error $\tfrac12(\hat y-y)^2$ | Gaussian maximum likelihood (Section 2.6.7) |
# | binary classification, $y\in\{0,1\}$ | sigmoid, $\hat p=\sigma(z)$ | binary cross-entropy $-y\ln\hat p-(1-y)\ln(1-\hat p)=\ln(1+e^{z})-yz$ | Bernoulli maximum likelihood (Section 6.4) |
# | $K$ classes, $y\in\{1,\dots,K\}$ | softmax, $p_k=e^{z_k}/\sum_je^{z_j}$ | cross-entropy $-\ln p_y=\ln\sum_je^{z_j}-z_y$ | categorical maximum likelihood (Section 6.6) |
# | classification by margin | identity | hinge $\max(0,1-yz)$, $y\in\{-1,+1\}$ | Chapter 8 |
#
# The training objective is the average of $\ell$ over the training examples, possibly plus a penalty on the weights. What the loss estimates matters, as in Proposition 8.5: the cross-entropy is minimized, in the population, by the true class probabilities, so that the network output is a probability that can be calibrated and used for decisions (Section 5.6), while the hinge loss estimates only the sign of $2\eta(\mathbf{x})-1$ and the squared error of a regression the conditional mean.
#
# :::{admonition} Proposition 14.6 (gradient of the softmax cross-entropy)
# :class: tip
# For the logits $\mathbf{z}\in\mathbb{R}^K$ and the label $y$, the loss $\ell(\mathbf{z},y)=\ln\sum_je^{z_j}-z_y$ has the gradient and the Hessian
# $$
# \frac{\partial\ell}{\partial\mathbf{z}}=\mathbf{p}-\mathbf{e}_y,\qquad \frac{\partial^2\ell}{\partial\mathbf{z}\,\partial\mathbf{z}^\top}=\mathrm{diag}(\mathbf{p})-\mathbf{p}\mathbf{p}^\top\succeq0,\tag{14.8}
# $$
# where $\mathbf{p}=\mathrm{softmax}(\mathbf{z})$ and $\mathbf{e}_y$ is the $y$-th unit vector. The loss does not change when the same constant is added to all the logits. For $K=2$ with logits $(0,z)$ it is the binary cross-entropy of the table, with $\partial\ell/\partial z=\sigma(z)-y$.
# :::
#
# *Proof.* The derivative of $\ln\sum_je^{z_j}$ with respect to $z_k$ is $e^{z_k}/\sum_je^{z_j}=p_k$, and that of $-z_y$ is $-\mathbb{I}\{k=y\}$. Differentiating $p_k$ gives $\partial p_k/\partial z_l=p_k(\mathbb{I}\{k=l\}-p_l)$, which is the stated matrix. It is positive semidefinite because $\mathbf{v}^\top(\mathrm{diag}(\mathbf{p})-\mathbf{p}\mathbf{p}^\top)\mathbf{v}=\sum_kp_kv_k^2-(\sum_kp_kv_k)^2$ is the variance of $v_K$ for $K\sim\mathbf{p}$, and it is zero for $\mathbf{v}=\mathbf{1}$ (the invariance). With the logits $(0,z)$, $p_2=e^z/(1+e^z)=\sigma(z)$. $\square$
#
# The gradient (14.8) is the *error* $\hat{\mathbf{p}}-\mathbf{y}$ of the softmax regression of Section 6.6 and of the logistic regression of Section 6.4, which is why the gradient formulas of Chapter 7 reappear unchanged at the top of every network.
#
# The expression $\ln\sum_je^{z_j}$ must be computed with care: for $\mathbf{z}=(1000,1001,999)$ the exponentials overflow and the naive formula returns `nan`, while the **log-sum-exp trick**, $\ln\sum_je^{z_j}=m+\ln\sum_je^{z_j-m}$ with $m=\max_jz_j$, gives the exact value because the largest exponent is $0$. For this reason the loss functions of deep learning libraries take the *logits*, not the probabilities, and fuse the activation and the loss.

# %%
z_big = np.array([1000.0, 1001.0, 999.0])
with np.errstate(all="ignore"):
    naive = np.exp(z_big) / np.exp(z_big).sum()
print("naive softmax of (1000, 1001, 999):", naive, "| stable:", np.round(np.exp(z_big - logsumexp(z_big)), 4))

rng = np.random.default_rng(0)
z5 = rng.normal(size=5)
y5 = 2
ce = lambda z: logsumexp(z) - z[y5]
p5 = np.exp(z5 - logsumexp(z5))
g_formula = p5 - np.eye(5)[y5]
g_numeric = np.array([(ce(z5 + 1e-6 * np.eye(5)[i]) - ce(z5 - 1e-6 * np.eye(5)[i])) / 2e-6 for i in range(5)])
H_formula = np.diag(p5) - np.outer(p5, p5)
print(f"gradient p - e_y against central differences: max error {np.abs(g_formula - g_numeric).max():.1e}")
print(f"Hessian: smallest eigenvalue {np.linalg.eigvalsh(H_formula)[0]:.1e} (zero, along the vector of ones), "
      f"H @ 1 = {np.abs(H_formula @ np.ones(5)).max():.1e}; shift invariance of the loss: {abs(ce(z5 + 3.7) - ce(z5)):.1e}")
print(f"binary case: sigma(z) = softmax(0, z)[1]: {abs(expit(0.8) - np.exp(0.8 - logsumexp([0, 0.8]))):.1e}")

# the pitfall of applying the softmax twice: a loss function that expects logits is given probabilities
z_conf = np.array([5.0, 0.0, 0.0])
soft = lambda z: np.exp(z - logsumexp(z))
print(f"logits (5, 0, 0), true class 0: cross-entropy {logsumexp(z_conf) - z_conf[0]:.4f}; "
      f"if the softmax output is passed as logits: {logsumexp(soft(z_conf)) - soft(z_conf)[0]:.4f}")

# %% [markdown]
# :::{admonition} Pitfall: the softmax is applied by the loss, not by the network
# :class: warning
# In PyTorch `nn.CrossEntropyLoss` takes the **logits** and the class indices, and `nn.BCEWithLogitsLoss` takes the logit of the positive class; both apply the activation inside, in the stable way. A network that ends with a softmax layer *and* is trained with `CrossEntropyLoss` applies the softmax twice: the last line above shows what happens: a confident correct prediction (logit gap $5$, loss $0.0134$) is turned into a loss of $0.56$, and with three classes the loss can never fall below $\ln(1+2/e)=0.551$, however confident the network becomes: the loss no longer measures the logits. The softmax is applied only when probabilities are needed, at prediction time.
# :::
#
# ## 14.6 The gradient of a network
#
# ### 14.6.1 The chain rule through two layers
#
# The weights of a network are found by the gradient methods of Chapter 7, so we need the gradient of the loss with respect to *all* the weights. Chapter 15 derives it for any depth (**backpropagation**); here we do it for the network with one hidden layer, which already contains the whole idea. For a mini-batch of $m$ examples, with $\mathbf{X}\in\mathbb{R}^{m\times d}$ and the labels $\mathbf{y}$,
# $$
# \mathbf{Z}=\mathbf{X}\mathbf{W}_1^\top+\mathbf{1}\mathbf{b}_1^\top,\quad \mathbf{H}=\varphi(\mathbf{Z}),\quad \mathbf{L}=\mathbf{H}\mathbf{W}_2^\top+\mathbf{1}\mathbf{b}_2^\top,\quad J=\frac1m\sum_{i=1}^m\ell(\mathbf{L}_{i\cdot},y_i),\tag{14.9}
# $$
# with $\mathbf{W}_1\in\mathbb{R}^{h\times d}$, $\mathbf{W}_2\in\mathbb{R}^{K\times h}$ ($K=1$ for a regression or a binary problem).
#
# :::{admonition} Proposition 14.7 (gradient of a two-layer network)
# :class: tip
# Let $\mathbf{D}_2=\frac1m\,\partial\ell/\partial\mathbf{L}\in\mathbb{R}^{m\times K}$ be the matrix whose rows are the gradients of the loss with respect to the logits, divided by $m$ (for the softmax cross-entropy, $\mathbf{D}_2=(\mathbf{P}-\mathbf{Y})/m$ by Proposition 14.6). Then
# $$
# \nabla_{\mathbf{W}_2}J=\mathbf{D}_2^\top\mathbf{H},\qquad \nabla_{\mathbf{b}_2}J=\mathbf{D}_2^\top\mathbf{1},\qquad \mathbf{D}_1=(\mathbf{D}_2\mathbf{W}_2)\odot\varphi'(\mathbf{Z}),\qquad \nabla_{\mathbf{W}_1}J=\mathbf{D}_1^\top\mathbf{X},\qquad \nabla_{\mathbf{b}_1}J=\mathbf{D}_1^\top\mathbf{1},\tag{14.10}
# $$
# where $\odot$ is the entrywise product.
# :::
#
# *Proof.* The last layer is a linear model, so, as in Chapters 6 and 7, the gradient of the loss with respect to $\mathbf{W}_2$ is the "residual times features" matrix $\mathbf{D}_2^\top\mathbf{H}$, and that with respect to $\mathbf{b}_2$ the sum of the residuals. For the first layer we need $\partial J/\partial\mathbf{H}$: since $\mathbf{L}=\mathbf{H}\mathbf{W}_2^\top+\cdots$, the chain rule gives $\partial J/\partial\mathbf{H}=\mathbf{D}_2\mathbf{W}_2$, the error signal of the output *sent back* through the weights. The activation acts entrywise, $\mathbf{H}=\varphi(\mathbf{Z})$, so $\partial J/\partial\mathbf{Z}=(\partial J/\partial\mathbf{H})\odot\varphi'(\mathbf{Z})=\mathbf{D}_1$. Finally $\mathbf{Z}=\mathbf{X}\mathbf{W}_1^\top+\cdots$ is again a linear layer whose "features" are the inputs, so $\nabla_{\mathbf{W}_1}J=\mathbf{D}_1^\top\mathbf{X}$ and $\nabla_{\mathbf{b}_1}J=\mathbf{D}_1^\top\mathbf{1}$. $\square$
#
# Read (14.10) from the top: the error at the output, $\mathbf{D}_2$, is multiplied by the transposed weights to reach the hidden layer, multiplied there by the local slope of the activation, and used as the error of the first layer. This *backward pass* costs about as much as the forward pass; the gradient of a loss with respect to millions of weights is computed in a time comparable to that of one evaluation. The factor $\varphi'(\mathbf{Z})$ is where the saturation of Section 14.2.2 acts: a unit with $\varphi'(z)\approx0$ passes back almost no error.
#
# :::{admonition} Worked example 14.1 (a gradient by hand, with a dead unit)
# :class: note
# A **constructed** network with two inputs, two ReLU hidden units and one output, one training example $\mathbf{x}=(1,2)$, $y=1$, the squared loss $\ell=\tfrac12(\hat y-y)^2$, and the weights
# $$
# \mathbf{W}_1=\begin{pmatrix}1&-1\\2&\tfrac12\end{pmatrix},\quad \mathbf{b}_1=\begin{pmatrix}0\\-1\end{pmatrix},\quad \mathbf{w}_2=\begin{pmatrix}1\\-\tfrac12\end{pmatrix},\quad b_2=\tfrac12 .
# $$
# *Forward.* $\mathbf{z}=\mathbf{W}_1\mathbf{x}+\mathbf{b}_1=(1-2+0,\ 2+1-1)=(-1,\ 2)$, $\mathbf{h}=(0,\ 2)$, $\hat y=1\cdot0-\tfrac12\cdot2+\tfrac12=-\tfrac12$, $\ell=\tfrac12(-\tfrac32)^2=\tfrac98$.
#
# *Backward.* The error at the output is $\delta=\hat y-y=-\tfrac32$. Then $\nabla_{\mathbf{w}_2}=\delta\,\mathbf{h}=(0,-3)$, $\nabla_{b_2}=-\tfrac32$, the error at the hidden layer is $\delta\,\mathbf{w}_2=(-\tfrac32,\ \tfrac34)$, multiplied by $\varphi'(\mathbf{z})=(0,1)$ it becomes $(0,\ \tfrac34)$, and so $\nabla_{\mathbf{W}_1}=\begin{pmatrix}0&0\\ \tfrac34&\tfrac32\end{pmatrix}$ and $\nabla_{\mathbf{b}_1}=(0,\tfrac34)$.
#
# The first hidden unit has $z_1=-1<0$ on this example: it is *dead* for it, its output weight receives no gradient ($h_1=0$) and neither do its input weights ($\varphi'(z_1)=0$), although the error signal reaching it, $-\tfrac32$, was not small. A gradient step changes only the second unit and the output bias. The code checks every number against a central difference.
# :::

# %%
# Worked example 14.1, and the batch formulas (14.10) checked by central differences.
x_w = np.array([1.0, 2.0]); y_w = 1.0
W1_w = np.array([[1.0, -1.0], [2.0, 0.5]]); b1_w = np.array([0.0, -1.0]); w2_w = np.array([1.0, -0.5]); b2_w = 0.5


def loss_w(W1, b1, w2, b2):
    return 0.5 * (w2 @ np.maximum(W1 @ x_w + b1, 0) + b2 - y_w) ** 2


z_w = W1_w @ x_w + b1_w; h_w = np.maximum(z_w, 0); yhat_w = w2_w @ h_w + b2_w
delta = yhat_w - y_w
dz_w = delta * w2_w * (z_w > 0)
grads_w = {"W1": np.outer(dz_w, x_w), "b1": dz_w, "w2": delta * h_w, "b2": delta}
print(f"z = {z_w}, h = {h_w}, yhat = {yhat_w}, loss = {loss_w(W1_w, b1_w, w2_w, b2_w)}")
params_w = {"W1": W1_w, "b1": b1_w, "w2": w2_w, "b2": np.array(b2_w)}
for name, g in grads_w.items():
    num = np.zeros_like(params_w[name], dtype=float)
    for idx in np.ndindex(*num.shape):
        up = {k: v.copy() for k, v in params_w.items()}; dn = {k: v.copy() for k, v in params_w.items()}
        up[name][idx] += 1e-6; dn[name][idx] -= 1e-6
        num[idx] = (loss_w(**up) - loss_w(**dn)) / 2e-6
    print(f"gradient of {name}: {(np.round(g, 4) + 0.0).tolist()}  (max difference from central differences {np.abs(num - g).max():.1e})")


def loss_ce(P, X, Y, act, wd=0.0):
    W1, b1, W2, b2 = P
    L = act(X @ W1.T + b1) @ W2.T + b2
    return np.mean(logsumexp(L, axis=1) - L[np.arange(len(Y)), Y]) + 0.5 * wd * (W1 ** 2).sum()


def grad_ce(P, X, Y, act, dact):
    """Proposition 14.7 for the softmax cross-entropy."""
    W1, b1, W2, b2 = P
    Z = X @ W1.T + b1; H = act(Z); L = H @ W2.T + b2
    D2 = np.exp(L - logsumexp(L, axis=1, keepdims=True)); D2[np.arange(len(Y)), Y] -= 1; D2 /= len(Y)
    D1 = (D2 @ W2) * dact(Z)
    return [D1.T @ X, D1.sum(axis=0), D2.T @ H, D2.sum(axis=0)]


rng = np.random.default_rng(1)
Xg, Yg = rng.normal(size=(20, 6)), rng.integers(0, 4, 20)
P_g = [rng.normal(size=(7, 6)) * 0.5, rng.normal(size=7) * 0.1, rng.normal(size=(4, 7)) * 0.5, rng.normal(size=4) * 0.1]
for name, act, dact in [("tanh", np.tanh, lambda z: 1 - np.tanh(z) ** 2), ("ReLU", lambda z: np.maximum(z, 0), lambda z: (z > 0) * 1.0)]:
    G = grad_ce(P_g, Xg, Yg, act, dact)
    rel = 0.0
    for k in range(4):
        num = np.zeros_like(P_g[k])
        for idx in np.ndindex(*num.shape):
            P_g[k][idx] += 1e-6; lp = loss_ce(P_g, Xg, Yg, act)
            P_g[k][idx] -= 2e-6; lm = loss_ce(P_g, Xg, Yg, act)
            P_g[k][idx] += 1e-6; num[idx] = (lp - lm) / 2e-6
        rel = max(rel, np.abs(num - G[k]).max() / np.abs(G[k]).max())
    print(f"{name} network (6-7-4, 20 examples): largest relative error of (14.10) against central differences {rel:.1e}")

# %% [markdown]
# ### 14.6.2 Gradient descent, and why the weights cannot start equal
#
# With the gradient in hand, training is the gradient descent of Chapter 7 applied to $J(\mathbf{W}_1,\mathbf{b}_1,\mathbf{W}_2,\mathbf{b}_2)$, with the step $\eta$ and, for large data sets, mini-batches. To see all the pieces at work we train, in NumPy and with the full batch, a network $30$–$16$–$1$ with tanh hidden units and the binary cross-entropy on the standardized Breast Cancer training part ($340$ tumors). The weights are drawn at random with a scale $1/\sqrt{\text{fan-in}}$ (the number of inputs of the unit), the biases start at zero.
#
# There is a subtle point in the initialization. If all the hidden units start with the *same* weights, they compute the same activation for every example, receive the same gradient (14.10), and are updated in the same way: they stay identical forever, and a layer of $16$ units is only one unit repeated. The weights must therefore be random, to **break the symmetry**; the scale of the random weights matters too, and Chapter 15 studies how to choose it. The second run below starts from equal hidden units.

# %%
def bce_loss_grad(W1, b1, w2, b2, X, y):
    """Mean binary cross-entropy of a tanh network with one output logit, and its gradient (14.10)."""
    Z = X @ W1.T + b1; H = np.tanh(Z); logit = H @ w2 + b2
    loss = np.mean(np.logaddexp(0, logit) - y * logit)
    d = (expit(logit) - y) / len(y)
    D1 = np.outer(d, w2) * (1 - H ** 2)
    return loss, [D1.T @ X, D1.sum(axis=0), H.T @ d, np.array(d.sum())]


def gd_binary(P0, X, y, lr, steps):
    P = [p.copy() for p in P0]
    losses = []
    for _ in range(steps):
        loss, g = bce_loss_grad(*P, X, y)
        losses.append(loss)
        for p, gp in zip(P, g):
            p -= lr * gp
    return P, losses


rng = np.random.default_rng(SEED)
P0_np = [rng.normal(size=(16, 30)) / np.sqrt(30), np.zeros(16), rng.normal(size=16) / np.sqrt(16), np.zeros(())]
LR, STEPS = 0.5, 200
P_np, loss_np = gd_binary(P0_np, Zb_tr, yb_tr, LR, STEPS)
acc = lambda P, X, y: np.mean(((np.tanh(X @ P[0].T + P[1]) @ P[2] + P[3]) > 0) == y)
print(f"random start: loss after 0 / 50 / 100 / 200 steps: " + " / ".join(f"{loss_np[i]:.4f}" for i in [0, 50, 100, 199]) + f"; train accuracy {acc(P_np, Zb_tr, yb_tr):.4f}, validation {acc(P_np, Zb_va, yb_va):.4f}")

P_sym = [np.full((16, 30), 0.1), np.zeros(16), np.full(16, 0.1), np.zeros(())]
P_sym_end, loss_sym = gd_binary(P_sym, Zb_tr, yb_tr, LR, STEPS)
print(f"equal hidden units: loss after 200 steps {loss_sym[-1]:.4f}; largest difference between two hidden units' weights {np.abs(P_sym_end[0] - P_sym_end[0][0]).max():.1e}")
print(f"random start: the hidden units differ: largest difference between the first-layer rows {np.abs(P_np[0] - P_np[0][0]).max():.2f}")

# %% [markdown]
# The loss falls from $0.611$ to $0.041$ in $200$ steps, and the network classifies $98.8\%$ of the training and $97.7\%$ of the validation tumors. The network that starts with equal hidden units also learns (its loss reaches $0.052$), but the difference between any two of its hidden units is exactly $0$ after $200$ steps: the $16$ units are one unit repeated, and the layer is worth a single neuron, while in the random start the rows of the first-layer matrix differ by up to $0.77$.

# %% [markdown]
# ## 14.7 PyTorch
#
# ### 14.7.1 Installing PyTorch
#
# **PyTorch** is an open-source library for numerical computing on arrays called *tensors*, with **automatic differentiation**: it records the operations performed on tensors and computes the gradient of any scalar result with respect to its inputs, which is exactly what (14.10) does by hand, for any composition of operations. It runs on CPUs and, when available, on GPUs. It needs Python 3.10 or later. The installation depends on the operating system and on the hardware, and it changes from release to release, so the authoritative source is the selector on the page *Get Started* of pytorch.org, which prints the exact command for your system. The two commands that cover most readers are the following, to be run in the same environment as the rest of the book (the setup guide of Chapter 1), with the environment activated.
#
# ```bash
# # macOS: the default wheel includes everything that is needed (and can use the Apple GPU)
# # Windows: the default wheel is a CPU build; for an NVIDIA GPU use the command of the selector, for example:
# #   pip install torch --index-url https://download.pytorch.org/whl/cu128
# pip install torch
#
# # Linux, CPU only (a smaller download, enough for every notebook of this book)
# pip install torch --index-url https://download.pytorch.org/whl/cpu
# ```
#
# On Linux the plain `pip install torch` downloads a build with CUDA libraries for NVIDIA GPUs, which is several times larger; the `--index-url` of the second command selects the CPU build. On Windows the plain wheel has no CUDA support. With an NVIDIA GPU, the selector gives the command for the CUDA version that matches your driver. With conda, the selector also gives a `conda install` command. The repository's `requirements.txt` and `environment.yml` list `torch` from this chapter on. Chapters 16 and 17 need the companion package `torchvision` as well, which has the same installation command and is introduced there.
#
# To check the installation, import the library and look at the version and at the devices:
#
# ```python
# import torch
# print(torch.__version__, torch.cuda.is_available())
# ```
#
# The first cell of this chapter printed these two facts for the machine on which the book was executed. **A GPU is optional**: every network of this book trains in seconds or minutes on a CPU, and the notebooks use the CPU explicitly. For a larger problem a tensor or a model is moved to a GPU with `.to("cuda")` (or `"mps"` on recent Macs), and the data must be moved along with it.
#
# ### 14.7.2 Tensors
#
# A **tensor** is a multidimensional array with a data type (`dtype`), a shape, and a device. Most NumPy operations have a direct counterpart, with two differences that matter. The first is the default **data type**: NumPy creates `float64` arrays from Python floats, PyTorch creates `float32`; deep learning uses single precision for speed and memory, and the price is a precision of about $10^{-7}$ instead of $10^{-16}$. The second is the **memory**: `torch.from_numpy` shares memory with the array, `torch.tensor` copies it.

# %%
a_np = np.arange(6, dtype=np.float64).reshape(2, 3)
t_shared = torch.from_numpy(a_np)                     # shares the memory of the array
t_copy = torch.tensor(a_np)                           # makes a copy
a_np[0, 0] = 100.0
print("shape", tuple(t_shared.shape), "| dtype", t_shared.dtype, "| default float dtype", torch.get_default_dtype(),
      "| torch.tensor([1.0]).dtype:", torch.tensor([1.0]).dtype, "| torch.arange(3).dtype:", torch.arange(3).dtype)
print("after a_np[0, 0] = 100: shared tensor", t_shared[0, 0].item(), "| copy", t_copy[0, 0].item())

A_np = np.random.default_rng(0).normal(size=(4, 3)); B_np = np.random.default_rng(1).normal(size=(3, 5))
prod64 = (torch.from_numpy(A_np) @ torch.from_numpy(B_np)).numpy()
prod32 = (torch.tensor(A_np, dtype=torch.float32) @ torch.tensor(B_np, dtype=torch.float32)).numpy()
print(f"matrix product against NumPy: float64 {np.abs(prod64 - A_np @ B_np).max():.1e}, float32 {np.abs(prod32 - A_np @ B_np).max():.1e}")
print(f"machine epsilon: float32 {torch.finfo(torch.float32).eps:.2e}, float64 {torch.finfo(torch.float64).eps:.2e}")

# %% [markdown]
# The array and the tensor made by `from_numpy` share their memory (the assignment to `a_np` changed `t_shared` and not `t_copy`), the default floating-point type of PyTorch is single precision, and the single-precision product differs from the NumPy one by $1.2\times10^{-7}$, the machine epsilon of `float32`, while the double-precision one is identical to it.
#
# ### 14.7.3 Automatic differentiation
#
# If a tensor is created with `requires_grad=True`, PyTorch records every operation that involves it, building a graph of the computation; calling `.backward()` on a scalar result traverses the graph from the output to the inputs, applying the chain rule at each node (the backward pass of Section 14.6, for any graph), and leaves the gradient in the attribute `.grad` of every input. We repeat Worked example 14.1 in this way, in double precision so that the comparison with the hand computation is exact to rounding.

# %%
x_t = torch.tensor(x_w)                                         # the data of Worked example 14.1, in float64
W1_t, b1_t, w2_t = (torch.tensor(a, requires_grad=True) for a in (W1_w, b1_w, w2_w))
b2_t = torch.tensor(b2_w, dtype=torch.float64, requires_grad=True)


def example_loss():
    h = torch.relu(W1_t @ x_t + b1_t)
    return 0.5 * (w2_t @ h + b2_t - y_w) ** 2


loss = example_loss()
loss.backward()
print(f"loss {loss.item()}  (hand computation 1.125), last operation of the graph: {loss.grad_fn.name()}")
for name, t in [("W1", W1_t), ("b1", b1_t), ("w2", w2_t), ("b2", b2_t)]:
    print(f"gradient of {name}: {(t.grad.numpy() + 0.0).round(4).tolist()}  (max difference from the hand computation {np.abs(t.grad.numpy() - grads_w[name]).max():.1e})")

# gradients accumulate: a second backward pass ADDS to .grad, so training loops call zero_grad() first
example_loss().backward()
print("after a second backward pass, grad of the second row of W1:", W1_t.grad.numpy()[1].tolist(), "(it was [0.75, 1.5])")
W1_t.grad.zero_()
with torch.no_grad():                                           # no graph is recorded: used for evaluation
    h_ng = torch.relu(W1_t @ x_t + b1_t)
print("inside torch.no_grad: requires_grad =", h_ng.requires_grad, "| detach() cuts a tensor from the graph:", example_loss().detach().requires_grad)

# %% [markdown]
# Autograd returns exactly the gradients of the hand computation (the difference is $0$), with the zeros of the dead unit in the first row of $\nabla_{\mathbf{W}_1}$, in $\nabla_{\mathbf{b}_1}$ and in $\nabla_{\mathbf{w}_2}$; the second backward pass *added* its gradient to the first, doubling the second row of $\nabla_{\mathbf{W}_1}$ from $(0.75,1.5)$ to $(1.5,3)$.
#
# Three habits follow from this. Gradients **accumulate** in `.grad` and must be reset before every step (`optimizer.zero_grad()`, or `.grad.zero_()`); an evaluation that needs no gradient runs under `torch.no_grad()`, which saves memory and time; and a tensor must be `detach()`-ed (and converted with `.numpy()`) before it is handed to NumPy or Matplotlib.
#
# The check that matters is the comparison on a real network: the loss of the $6$–$7$–$4$ network of Section 14.6.1 with the softmax cross-entropy, differentiated by autograd in double and in single precision, against our formulas (14.10).

# %%
def torch_grads(dtype):
    Ps = [torch.tensor(p, dtype=dtype, requires_grad=True) for p in P_g]
    Z = torch.tensor(Xg, dtype=dtype) @ Ps[0].T + Ps[1]
    logits = torch.tanh(Z) @ Ps[2].T + Ps[3]
    loss = F.cross_entropy(logits, torch.tensor(Yg))              # mean over the examples, as in loss_ce
    loss.backward()
    return loss.item(), [p.grad.numpy().astype(np.float64) for p in Ps]


G_hand = grad_ce(P_g, Xg, Yg, np.tanh, lambda z: 1 - np.tanh(z) ** 2)
loss_hand = loss_ce(P_g, Xg, Yg, np.tanh)
for dtype in (torch.float64, torch.float32):
    l_t, G_t = torch_grads(dtype)
    diffs = [np.abs(g1 - g2).max() for g1, g2 in zip(G_t, G_hand)]
    print(f"{str(dtype):14s} loss difference {abs(l_t - loss_hand):.1e}; largest difference of the gradients W1, b1, W2, b2: " + ", ".join(f"{d:.1e}" for d in diffs))

# %% [markdown]
# In double precision autograd and the formulas (14.10) agree to $8\times10^{-17}$ for the gradients and $2\times10^{-16}$ for the loss; in single precision to $3.4\times10^{-8}$ and $1.3\times10^{-7}$, the precision of the arithmetic. The gradients of the networks of this chapter need no longer be derived by hand.
#
# ### 14.7.4 Modules, parameters and the training loop
#
# PyTorch organizes a network as a **module**: a class that derives from `nn.Module`, creates its layers in `__init__` (each `nn.Linear(n_in, n_out)` holds a weight matrix of shape `(n_out, n_in)` and a bias, as in (14.4)) and describes the computation in `forward`. The parameters of all the layers are collected by `model.parameters()`, and `model.state_dict()` gives them by name. A network that is a simple chain of layers can be written with `nn.Sequential`. By default the weights of `nn.Linear` are drawn uniformly in $[-1/\sqrt{n_\mathrm{in}},\,1/\sqrt{n_\mathrm{in}}]$ (so the scale $1/\sqrt{\text{fan-in}}$ of Section 14.6.2) from the random generator of PyTorch, which is seeded with `torch.manual_seed`.

# %%
class TwoLayerNet(nn.Module):
    """The network (14.9): one hidden layer of `hidden` units with the activation `act`."""

    def __init__(self, d_in, hidden, d_out, act=nn.Tanh):
        super().__init__()
        self.hidden = nn.Linear(d_in, hidden)
        self.act = act()
        self.out = nn.Linear(hidden, d_out)

    def forward(self, x):
        return self.out(self.act(self.hidden(x)))


torch.manual_seed(SEED)
net = TwoLayerNet(6, 7, 4)
print(net)
print("number of parameters:", sum(p.numel() for p in net.parameters()), "| formula (14.5):", n_params([6, 7, 4]))
print("state_dict:", {k: tuple(v.shape) for k, v in net.state_dict().items()})
lin = nn.Linear(100, 50)
print(f"default initialization of nn.Linear(100, 50): largest |weight| {lin.weight.abs().max().item():.4f} and |bias| {lin.bias.abs().max().item():.4f}, bound 1/sqrt(100) = {1 / np.sqrt(100):.4f}")
torch.manual_seed(0); w_a = nn.Linear(3, 2).weight.clone()
torch.manual_seed(0); w_b = nn.Linear(3, 2).weight.clone()
print("the same seed gives the same initial weights:", torch.equal(w_a, w_b))

# the module computes our forward pass: load the NumPy weights into it
net = net.double()
with torch.no_grad():
    net.hidden.weight.copy_(torch.from_numpy(P_g[0])); net.hidden.bias.copy_(torch.from_numpy(P_g[1]))
    net.out.weight.copy_(torch.from_numpy(P_g[2])); net.out.bias.copy_(torch.from_numpy(P_g[3]))
out_torch = net(torch.from_numpy(Xg)).detach().numpy()
out_numpy = mlp_forward([(P_g[0], P_g[1]), (P_g[2], P_g[3])], Xg)
print(f"forward pass of the module against mlp_forward: max difference {np.abs(out_torch - out_numpy).max():.1e}")

# %% [markdown]
# The module has $81$ parameters, as (14.5) says ($6\cdot7+7$ in the first layer and $7\cdot4+4$ in the second, that is $49+32$), the default weights of `nn.Linear(100, 50)` lie in $[-0.1,0.1]$ (the bound $1/\sqrt{100}$), the same seed gives the same weights, and with the NumPy weights loaded the forward pass of the module agrees with `mlp_forward` to $2\times10^{-16}$.
#
# Training is then a loop with the same four steps in every project: compute the loss of a mini-batch, call `backward`, take a step of the **optimizer**, and reset the gradients. The optimizer, from `torch.optim`, holds a reference to the parameters and updates them in place with the gradients in `.grad`: `torch.optim.SGD` is the gradient descent of Chapter 7 (with optional momentum), `torch.optim.Adam` is Adam. As a first check that the loop *is* the algorithm of Section 14.6.2, we repeat the full-batch gradient descent of the NumPy network of that section in PyTorch, from the same initial weights and with the same step, in double precision.

# %%
net_gd = nn.Sequential(nn.Linear(30, 16), nn.Tanh(), nn.Linear(16, 1)).double()
with torch.no_grad():
    net_gd[0].weight.copy_(torch.from_numpy(P0_np[0])); net_gd[0].bias.copy_(torch.from_numpy(P0_np[1]))
    net_gd[2].weight.copy_(torch.from_numpy(P0_np[2][None, :])); net_gd[2].bias.copy_(torch.from_numpy(P0_np[3].reshape(1)))
opt = torch.optim.SGD(net_gd.parameters(), lr=LR)
loss_fn = nn.BCEWithLogitsLoss()
X_t, y_t = torch.from_numpy(Zb_tr), torch.from_numpy(yb_tr.astype(np.float64)).reshape(-1, 1)
loss_torch = []
for step in range(STEPS):
    opt.zero_grad()
    loss = loss_fn(net_gd(X_t), y_t)
    loss.backward()
    opt.step()
    loss_torch.append(loss.item())
print("loss after 0 / 50 / 100 / 200 steps (PyTorch): " + " / ".join(f"{loss_torch[i]:.4f}" for i in [0, 50, 100, 199]))
print(f"largest difference between the loss curves of NumPy and PyTorch over the {STEPS} steps: {np.max(np.abs(np.array(loss_torch) - np.array(loss_np))):.1e}")
print("largest difference of the final parameters: " + ", ".join(f"{name} {np.abs(a - b).max():.1e}" for name, a, b in [
    ("W1", net_gd[0].weight.detach().numpy(), P_np[0]), ("b1", net_gd[0].bias.detach().numpy(), P_np[1]),
    ("w2", net_gd[2].weight.detach().numpy()[0], P_np[2]), ("b2", net_gd[2].bias.detach().numpy()[0], float(P_np[3]))]))

# %% [markdown]
# The PyTorch loop reproduces the NumPy one: the losses at the four steps are the same ($0.6105$, $0.0648$, $0.0531$, $0.0409$), the two loss curves differ by at most $6\times10^{-17}$ over the $200$ steps and the final parameters by at most $4\times10^{-16}$. In this case autograd, the optimizer and the loss function are, to rounding, the algorithm of Section 14.6.2.
#
# In practice the loss is evaluated on **mini-batches**: the training set is wrapped in a `TensorDataset`, and a `DataLoader` yields the batches, reshuffling the examples at every epoch with a random generator that we seed for reproducibility. We also keep track of the loss on the validation examples after each epoch and remember the parameters of the epoch with the smallest validation loss; the test examples are used once, at the end, with these parameters. The function below does this for the three kinds of problem of Section 14.5, and it is the only training code of the chapter. It calls `model.train()` before the updates and `model.eval()` before the evaluation (this switches layers such as dropout, which Chapter 15 introduces; it has no effect on the layers of this chapter).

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

# %% [markdown]
# ## 14.8 First networks on real data
#
# We now train networks on the three data sets of Section 14.1, with one protocol for all of them. The inputs are those of the data cell (standardized for Breast Cancer and Diabetes, pixels divided by $16$ for Digits). Each network is trained with Adam (Chapter 7) on mini-batches of $32$ examples; after every epoch the loss on the validation examples is computed, and the parameters of the epoch with the smallest validation loss are kept (early stopping by selection, Section 7.7.2); the test examples are touched once per model, with those parameters. Each experiment is repeated with $5$ seeds, which change both the initial weights and the order of the mini-batches, and we report the mean and the standard deviation across seeds of the test score. As references we use the linear model and a kernel method of the earlier chapters, with their hyperparameter chosen on the same validation examples.

# %%
def sk_baseline(make, grid, Xtr, ytr, Xva, yva, Xte, yte, metric):
    """Fit one model per value of the hyperparameter, pick the best on validation, report its test score."""
    fits = [make(g).fit(Xtr, ytr) for g in grid]
    i = int(np.argmax([metric(m, Xva, yva) for m in fits]))
    return grid[i], metric(fits[i], Xte, yte)


acc_metric = lambda m, X, y: m.score(X, y)
neg_rmse = lambda m, X, y: -float(np.sqrt(np.mean((m.predict(X) - y) ** 2)))

# --- Breast Cancer: binary classification, network 30-16-1 with ReLU
data_b = make_data(Zb_tr, yb_tr, Zb_va, yb_va, Zb_te, yb_te, "binary")
mk_b = lambda: nn.Sequential(nn.Linear(30, 16), nn.ReLU(), nn.Linear(16, 1))
res_b = run_seeds(mk_b, "binary", data_b, epochs=100, lr=1e-3, batch_size=32)
C_lr, acc_lr = sk_baseline(lambda c: LogisticRegression(C=c, max_iter=5000), [0.01, 0.1, 1, 10, 100], Zb_tr, yb_tr, Zb_va, yb_va, Zb_te, yb_te, acc_metric)
C_sv, acc_sv = sk_baseline(lambda c: SVC(C=c), [0.1, 1, 10, 100], Zb_tr, yb_tr, Zb_va, yb_va, Zb_te, yb_te, acc_metric)
sb = summarize(res_b, n_test=len(yb_te))
print(f"Breast Cancer (test accuracy, {len(yb_te)} examples): network 30-16-1 {sb['test mean']:.4f} +- {sb['test sd']:.4f} "
      f"({sb['test errors (mean)']:.1f} errors on average); logistic regression (C={C_lr}) {acc_lr:.4f}; RBF SVM (C={C_sv}) {acc_sv:.4f}")
print(f"  best epoch (median over seeds) {sb['best epoch (median)']:.0f} of 100; training accuracy {sb['train score']:.4f}; per-seed test accuracy {[round(r['test'], 4) for r in res_b]}")

# --- Digits: 10 classes, network 64-64-10 with ReLU
data_d = make_data(Xd_tr, yd_tr, Xd_va, yd_va, Xd_te, yd_te, "multiclass")
mk_d = lambda: nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 10))
res_d = run_seeds(mk_d, "multiclass", data_d, epochs=100, lr=1e-3, batch_size=32)
C_lr, acc_lr = sk_baseline(lambda c: LogisticRegression(C=c, max_iter=5000), [0.01, 0.1, 1, 10, 100], Xd_tr, yd_tr, Xd_va, yd_va, Xd_te, yd_te, acc_metric)
C_sv, acc_sv = sk_baseline(lambda c: SVC(C=c), [1, 10, 100], Xd_tr, yd_tr, Xd_va, yd_va, Xd_te, yd_te, acc_metric)
sd_ = summarize(res_d, n_test=len(yd_te))
print(f"Digits (test accuracy, {len(yd_te)} examples): network 64-64-10 {sd_['test mean']:.4f} +- {sd_['test sd']:.4f} "
      f"({sd_['test errors (mean)']:.1f} errors on average); softmax regression (C={C_lr}) {acc_lr:.4f}; RBF SVM (C={C_sv}) {acc_sv:.4f}")
print(f"  best epoch (median over seeds) {sd_['best epoch (median)']:.0f} of 100; training accuracy {sd_['train score']:.4f}; per-seed test accuracy {[round(r['test'], 4) for r in res_d]}")

# --- Diabetes: regression, network 10-32-1 with ReLU; the target is standardized for training, the RMSE is reported in the original units
ys = lambda y: (y - y_mu) / y_sd
data_e = make_data(Ze_tr, ys(ye_tr), Ze_va, ys(ye_va), Ze_te, ys(ye_te), "regression")
mk_e = lambda: nn.Sequential(nn.Linear(10, 32), nn.ReLU(), nn.Linear(32, 1))
res_e = run_seeds(mk_e, "regression", data_e, epochs=200, lr=1e-3, batch_size=32, y_sd=y_sd)
lin = LinearRegression().fit(Ze_tr, ye_tr)
a_rd, r_rd = sk_baseline(lambda a: Ridge(alpha=a), [0.1, 1, 10, 100, 1000], Ze_tr, ye_tr, Ze_va, ye_va, Ze_te, ye_te, neg_rmse)
se = summarize(res_e)
print(f"Diabetes (test RMSE, {len(ye_te)} examples): network 10-32-1 {se['test mean']:.2f} +- {se['test sd']:.2f}; "
      f"least squares {np.sqrt(np.mean((lin.predict(Ze_te) - ye_te) ** 2)):.2f}; ridge (alpha={a_rd}) {-r_rd:.2f}; constant (training mean) {np.sqrt(np.mean((ye_te - ye_tr.mean()) ** 2)):.2f}")
print(f"  best epoch (median over seeds) {se['best epoch (median)']:.0f} of 200; training RMSE {se['train score']:.2f}; per-seed test RMSE {[round(r['test'], 2) for r in res_e]}")


def figure_14_5():
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.8))
    for ax, res, title, ylab in [(axes[0], res_b, "(a) Breast Cancer, 30-16-1", "binary cross-entropy"),
                                 (axes[1], res_d, "(b) Digits, 64-64-10", "cross-entropy"),
                                 (axes[2], res_e, "(c) Diabetes, 10-32-1", "mean squared error (standardized target)")]:
        r = res[0]
        ep = np.arange(1, len(r["hist"]["train"]) + 1)
        ax.plot(ep, r["hist"]["train"], color=BLUE, lw=2, label="training")
        ax.plot(ep, r["hist"]["val"], color=ORANGE, lw=2, ls="--", label="validation")
        ax.plot(r["epoch"], r["hist"]["val"][r["epoch"] - 1], "o", color=VERMILION, ms=8, label=f"selected epoch {r['epoch']}")
        ax.set_title(title); ax.set_xlabel("epoch"); ax.set_ylabel(ylab); ax.legend(frameon=False, fontsize=9)
    axes[0].set_yscale("log"); axes[1].set_yscale("log")
    plt.tight_layout(); plt.show()


figure_14_5()

# %% [markdown]
# **Figure 14.5** shows the losses of the first seed, and the numbers above give the scores.
#
# *Breast Cancer.* The network reaches a test accuracy of $0.9664\pm0.0031$ (on average $4.8$ errors among the $143$ test tumors), the logistic regression $0.9790$ (about $3$ errors) and the RBF support vector machine $0.9650$. The three scores are within one or two tumors of each other, which is the size of the uncertainty of a test set of $143$ examples (one tumor is $0.7$ points of accuracy): the network does **not** beat the linear model here. The selected epoch is the last one, $100$: the validation loss was still decreasing when the budget ended (Figure 14.5a), so this is the network after $100$ epochs at step $10^{-3}$, not a converged one. The validation loss lies below the training loss in panel (a): the $86$ validation tumors of this split happen to be easier for the network than the training ones, which says nothing about generalization.
#
# *Digits.* The network reaches $0.9756\pm0.0054$ ($11.0$ errors among $450$ images on average), the softmax regression $0.9600$ ($18$ errors) and the RBF support vector machine $0.9889$ ($5$ errors): the network removes about two fifths of the errors of the linear model and still makes about twice as many as the kernel machine. It fits the training examples completely (accuracy $1.0000$ at the selected epoch, training loss $10^{-2}$) while the validation loss flattens below $0.1$ (Figure 14.5b): the gap between the two curves is the overfitting that Chapter 15 will attack.
#
# *Diabetes.* The network reaches an RMSE of $53.22\pm0.60$, least squares $54.06$, ridge $53.44$, and the constant prediction (the training mean) $74.57$. The difference from ridge is smaller than the spread across seeds, so the network is as good as the linear model and no better. The selected epoch is $20$ out of $200$ (median over the seeds): after it the validation loss *rises* while the training loss keeps falling (Figure 14.5c), which is why the epoch is selected on the validation set and not fixed. With $264$ training patients and a noise level that makes even the best model explain about half of the variance (Chapter 6), there is nothing for a larger function class to find.
#
# The lesson is the same on the three data sets. On a problem with a few hundred or a thousand examples and a few tens of features, a small network is *competitive* with the classical methods of the earlier chapters, but it is not better than a well-tuned linear or kernel model, and the seed-to-seed spread ($0.3$ and $0.5$ points of accuracy) is as large as many of the differences between methods. Neither the architecture nor the step was tuned. What changes the picture is data with *structure* that a linear model or a kernel on the raw coordinates cannot use, and more of it: images and sequences, the subject of Chapters 16 to 19.
#
# ## 14.9 Random or learned first layer?
#
# Chapter 9 approximated a kernel with **random Fourier features**: a first layer with random weights that are never changed, followed by a linear model trained on the features. That is a network with one hidden layer in which only the *output* layer is learned; the question of this section is what is gained when the first layer is learned as well. On Digits we train networks with one hidden ReLU layer of width $h\in\{8,32,128,512\}$ in two ways: with **all the parameters** trained, and with the first layer **frozen** at its random initialization (`requires_grad_(False)`, so that the optimizer does not see it: this is why `fit` passes only the parameters with `requires_grad` to Adam). Both use the same initialization law, the same optimizer, step $3\cdot10^{-3}$ and $150$ epochs, and $3$ seeds.

# %%
def hidden_net(h, frozen):
    net = nn.Sequential(nn.Linear(64, h), nn.ReLU(), nn.Linear(h, 10))
    if frozen:
        net[0].weight.requires_grad_(False)
        net[0].bias.requires_grad_(False)
    return net


widths = [8, 32, 128, 512]
rf = {}
for frozen in (False, True):
    for h in widths:
        rf[(frozen, h)] = run_seeds(lambda: hidden_net(h, frozen), "multiclass", data_d, epochs=150, lr=3e-3, batch_size=32, seeds=range(3))
rows = []
for h in widths:
    for frozen in (False, True):
        r = rf[(frozen, h)]
        n_train = sum(p.numel() for p in hidden_net(h, frozen).parameters() if p.requires_grad)
        rows.append({"width": h, "first layer": "frozen (random)" if frozen else "learned", "trainable parameters": n_train,
                     "train accuracy": np.mean([x["train"] for x in r]), "validation accuracy": np.mean([x["val"] for x in r]),
                     "test mean": np.mean([x["test"] for x in r]), "test sd": np.std([x["test"] for x in r], ddof=1)})
print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:.4f}"))

# the frozen layer is really not changed by training
torch.manual_seed(0)
net_f = hidden_net(32, True)
w0, w2_before = net_f[0].weight.detach().clone(), net_f[2].weight.detach().clone()
fit(net_f, "multiclass", data_d, epochs=5, lr=3e-3, batch_size=32, seed=0)
print("frozen first layer unchanged after training:", torch.equal(w0, net_f[0].weight.detach()), "| output layer changed:", not torch.equal(w2_before, net_f[2].weight.detach()))


def figure_14_6():
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.9))
    for frozen, col, mk, ls, lab in [(False, BLUE, "o", "-", "first layer learned"), (True, ORANGE, "s", "--", "first layer frozen (random)")]:
        m = np.array([np.mean([x["test"] for x in rf[(frozen, h)]]) for h in widths])
        s = np.array([np.std([x["test"] for x in rf[(frozen, h)]], ddof=1) for h in widths])
        axes[0].errorbar(widths, m, yerr=s, color=col, marker=mk, ls=ls, lw=2, ms=7, capsize=3, label=lab)
        n_tr = [sum(p.numel() for p in hidden_net(h, frozen).parameters() if p.requires_grad) for h in widths]
        axes[1].plot(n_tr, m, color=col, marker=mk, ls=ls, lw=2, ms=7, label=lab)
    axes[0].set_xscale("log", base=2); axes[0].set_xticks(widths); axes[0].set_xticklabels(widths); axes[0].minorticks_off()
    axes[0].set_title("(a) test accuracy against width"); axes[0].set_xlabel("hidden units $h$"); axes[0].set_ylabel("test accuracy (3 seeds)"); axes[0].legend(frameon=False, fontsize=9, loc="lower right")
    axes[1].set_xscale("log"); axes[1].set_title("(b) test accuracy against trainable parameters"); axes[1].set_xlabel("number of trainable parameters"); axes[1].legend(frameon=False, fontsize=9, loc="lower right")
    plt.tight_layout(); plt.show()


figure_14_6()

# %% [markdown]
# The two ways of training differ strongly when the layer is narrow and not when it is wide. With $h=8$ hidden units the learned layer reaches a test accuracy of $0.953\pm0.010$ and the random one $0.543\pm0.089$: eight random ReLU features of a $64$-pixel image barely separate ten classes, and which features they are depends heavily on the seed. At $h=32$ the accuracies are $0.968$ and $0.875$, at $h=128$ $0.983$ and $0.974$, and at $h=512$, eight times the input dimension, $0.9859$ and $0.9844$, a difference of less than one test image and smaller than the spread across the seeds (Figure 14.6a). Counting only the *trainable* parameters (Figure 14.6b) the random-feature models are competitive from about $10^3$ of them on, but they pay for it in width: a frozen network with $512$ units computes $512$ features for every image, as the learned one does, and only its output layer is smaller.
#
# This is the message of Chapter 9 seen from the other side. A random first layer followed by a linear model approximates a kernel machine, and with enough random features it does as well as the learned network and close to the kernel machine itself ($0.9889$ for the RBF support vector machine of Section 14.8); what learning the first layer buys is *economy of width*: eight learned units ($0.953$) do better than thirty-two random ones ($0.875$). Whether that economy is worth the non-convex optimization depends on how much structure there is to learn, which is again the case for images with the convolutional networks of the next chapters. The caveats are those of a small experiment: three seeds, one data set, one step size for all the widths.
#
# ## 14.10 The scale of the inputs
#
# Chapter 13 stressed that the geometry of the inputs matters to every method that uses distances or gradients. A network is no exception, and the reason can be read in (14.10): the gradient of the first-layer weights is $\mathbf{D}_1^\top\mathbf{X}$, proportional to the inputs, and the pre-activations $\mathbf{W}_1\mathbf{x}$ are proportional to them too. The Breast Cancer features have very different scales (the area of a tumor is in the hundreds, its smoothness is a fraction). We train the same network $30$–$16$–$1$ on three versions of the inputs: the **raw** features, the **standardized** ones (the protocol of Section 14.8), and the standardized features multiplied by $10$.

# %%
variants = {"raw features": (Xb_tr, Xb_va, Xb_te), "standardized": (Zb_tr, Zb_va, Zb_te), "standardized x 10": (10 * Zb_tr, 10 * Zb_va, 10 * Zb_te)}
scale_res = {}
for name, (A, B, C) in variants.items():
    d = make_data(A, yb_tr, B, yb_va, C, yb_te, "binary")
    scale_res[name] = run_seeds(mk_b, "binary", d, epochs=100, lr=1e-3, batch_size=32)
rows = []
for name, r in scale_res.items():
    rows.append({"inputs": name, "largest |input|": float(np.abs(variants[name][0]).max()), "loss after epoch 1 (train)": np.mean([x["hist"]["train"][0] for x in r]),
                 "loss after epoch 100 (train)": np.mean([x["hist"]["train"][-1] for x in r]), "best epoch (median)": float(np.median([x["epoch"] for x in r])),
                 "validation loss at best epoch": np.mean([x["val_loss"] for x in r]), "test accuracy mean": np.mean([x["test"] for x in r]), "test sd": np.std([x["test"] for x in r], ddof=1)})
print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:.4f}"))


def figure_14_7():
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.9))
    styles = {"raw features": (VERMILION, "-"), "standardized": (BLUE, "--"), "standardized x 10": (GREEN, "-.")}
    for name, r in scale_res.items():
        col, ls = styles[name]
        ep = np.arange(1, len(r[0]["hist"]["train"]) + 1)
        axes[0].plot(ep, np.mean([x["hist"]["train"] for x in r], axis=0), color=col, ls=ls, lw=2, label=name)
        axes[1].plot(ep, np.mean([x["hist"]["val"] for x in r], axis=0), color=col, ls=ls, lw=2, label=name)
    for ax, t in [(axes[0], "(a) training loss (mean of 5 seeds)"), (axes[1], "(b) validation loss (mean of 5 seeds)")]:
        ax.set_yscale("log"); ax.set_title(t); ax.set_xlabel("epoch"); ax.set_ylabel("binary cross-entropy"); ax.legend(frameon=False, fontsize=9)
    plt.tight_layout(); plt.show()


figure_14_7()

# %% [markdown]
# The largest of the raw features is $3432$ (the areas of the tumors are the largest ones). The network that receives them has a training loss of $15.3$ after the first epoch (a network that always answers $\hat p=\tfrac12$ has $0.693$), its training loss is still $0.21$ at epoch $100$ against $0.039$ for the standardized inputs, its curves oscillate (Figure 14.7), and its test accuracy is $0.9329\pm0.0153$ against $0.9664\pm0.0031$: three points lower, about five tumors out of $143$, and five times more variable across seeds. The mechanism is visible in (14.10) and in the optimizer. Adam changes every weight by about the step size, $10^{-3}$, whatever the size of its gradient, so the change of a pre-activation $\mathbf{w}^\top\mathbf{x}$ in one step is of the order of the step times the input: about $3.4$ for a feature of size $3432$, against $0.001$ to $0.008$ for a standardized one (whose largest value is $7.7$). The raw network is training with a step that is far too large for its first layer.
#
# The same mechanism explains the third row. Multiplying the standardized inputs by $10$ makes the first layer move ten times faster: the loss after the first epoch is lower ($0.445$ against $0.610$) and the training loss at epoch $100$ is four times lower ($0.0099$ against $0.0391$). It does not generalize better: the validation loss at the selected epoch is $0.0312$ against $0.0295$ and the test accuracy $0.9678$ against $0.9664$, the same within the noise (the spread across seeds is larger, $0.0117$), and the validation curve flattens near $0.03$ while the training curve keeps falling (Figure 14.7b). The scale of the inputs acts, for the first layer, as a learning rate. The rule is the one of Chapter 13: **standardize** the inputs of a network (the whitening that Section 13.6.6 warned against is not needed), and keep the scale fixed when comparing hyperparameters.

# %% [markdown]
# ## 14.11 Summary
#
# - **The neuron (Section 14.2).** A neuron is a linear model followed by an activation, $a=\varphi(\mathbf{w}^\top\mathbf{x}+b)$, and the models of Chapters 6 and 8 are one-neuron networks. The sigmoid has a derivative of at most $0.25$ and the tanh of at most $1$, and both saturate ($\sigma'(10)=4.5\times10^{-5}$, $\tanh'(10)=8.2\times10^{-9}$); the ReLU has a derivative of $0$ or $1$ and can be dead. The perceptron makes at most $(R/\gamma)^2$ mistakes on separable data (Theorem 14.1; the bound is $494$ for the raw petal measurements of two Iris species and $14.6$ for the standardized ones, against at most $20$ and $2$ mistakes), and never stops on data that are not separable ($680$ mistakes in $200$ epochs on XOR). XOR is computed by a network with two hidden ReLU units.
# - **Layers (Section 14.3).** An MLP composes affine maps and activations (14.4) and has $\sum_ln_l(n_{l-1}+1)$ parameters ($4810$ for $64$–$64$–$10$). Without a nonlinearity it is a linear model of rank at most the smallest width (Proposition 14.2; rank $3$ for a product of four matrices with a layer of width $3$). Permuting the hidden units, or rescaling the weights of a ReLU unit, leaves the function unchanged: the loss is never convex in the parameters.
# - **What a network can represent (Section 14.4).** With $n$ hidden ReLU units the interpolant of a function on $[0,1]$ has an error of at most $\omega_f(1/n)$ (Theorem 14.3): $n^{-2}$ for a smooth function, $n^{-1}$ for a Lipschitz one, $n^{-1/2}$ for a Hölder one (fitted slopes $-1.99$, $-1.00$, $-0.52$). The universal approximation theorem (Theorem 14.4) says that one hidden layer is enough, not how wide it must be or how to find it. A deep network can be exponentially more economical: $2k$ units in $k$ layers give $2^k$ linear pieces, while a shallow one needs at least $2^k-1$ units (Proposition 14.5).
# - **Outputs and losses (Section 14.5).** Identity with the squared error, sigmoid with the binary cross-entropy and softmax with the cross-entropy are the maximum-likelihood models of Chapter 6; the gradient with respect to the logits is $\mathbf{p}-\mathbf{e}_y$ in the last two (Proposition 14.6). The loss functions of the libraries take **logits**: applying the softmax twice turns a loss of $0.0134$ into $0.56$.
# - **The gradient (Section 14.6).** For a network with one hidden layer the error at the output is multiplied by the transposed weights and by $\varphi'(\mathbf{Z})$ to give the error of the hidden layer (Proposition 14.7); the formulas agree with central differences to a relative error of $2\times10^{-9}$. A unit with $\varphi'=0$ on an example receives no gradient from it (Worked example 14.1). Equal initial weights give equal hidden units forever; random weights break the symmetry.
# - **PyTorch (Section 14.7).** `pip install torch` (Section 14.7.1), tensors in single precision by default, `requires_grad` and `backward()` reproduce the hand gradients exactly in double precision ($8\times10^{-17}$) and to $3\times10^{-8}$ in single; gradients accumulate and must be reset. An `nn.Module` with `Adam`, a `DataLoader` and the selection of the epoch with the smallest validation loss is the training loop of the book, and the same loop with plain gradient descent reproduces the NumPy network to $4\times10^{-16}$.
# - **First networks (Section 14.8).** On Breast Cancer the $30$–$16$–$1$ network ($0.9664$) does not beat logistic regression ($0.9790$); on Digits the $64$–$64$–$10$ network ($0.9756$) beats softmax regression ($0.9600$) and trails the RBF machine ($0.9889$); on Diabetes it ties ridge (RMSE $53.22$ against $53.44$) and stops improving after about $20$ epochs. On small tabular and image data a network is competitive, not superior.
# - **Learned against random features (Section 14.9).** With $8$ hidden units the learned first layer gives $0.953$ and the random one $0.543$; with $512$ they give $0.9859$ and $0.9844$. Learning the first layer buys economy of width, and with enough random features Chapter 9's construction is as good.
# - **The scale of the inputs (Section 14.10).** Raw Breast Cancer features (largest value $3432$) give $0.9329\pm0.0153$ against $0.9664\pm0.0031$ for standardized ones: the scale of the inputs sets the step of the first layer. Standardize, do not whiten.
#
# :::{admonition} A first network: what to do
# :class: tip
# | situation | start with | reason |
# |---|---|---|
# | inputs with different scales | standardize them with the training mean and standard deviation | the first-layer step is proportional to the input scale (Section 14.10) |
# | the output layer and the loss | identity with `MSELoss`; one logit with `BCEWithLogitsLoss`; $K$ logits with `CrossEntropyLoss` (class indices) | the library applies the sigmoid or softmax in the stable way; never add it to the network (Section 14.5) |
# | the regression target | standardize it for training, report the error in the original units | the loss is on a scale of order one |
# | the activation | ReLU; tanh or GELU if there is a reason | on Digits ReLU, tanh and GELU are within $0.4$ points (Exercise 14.8) |
# | the optimizer and the epochs | Adam at $10^{-3}$, mini-batches of $32$, the epoch with the smallest validation loss | the best epoch was $20$ of $200$ on Diabetes and the last of $100$ on Breast Cancer: do not fix it in advance |
# | the architecture | one hidden layer first, then widen | deeper networks overfit sooner on Digits ($0.9785$ with one hidden layer, $0.9556$ with four; Exercise 14.9) |
# | comparing models | five seeds, the mean and the spread of the test score | the spread across seeds is as large as many differences between methods |
# | reproducibility | `torch.manual_seed`, a seeded `torch.Generator` for the `DataLoader`, the versions printed | the initial weights and the order of the batches both depend on the seed |
# :::
#
# ### Data sources
#
# - *Iris*: R. A. Fisher, "The use of multiple measurements in taxonomic problems", *Annals of Eugenics* 7(2), 179–188 (1936). Bundled with scikit-learn; petal length and width of the $150$ flowers, for the perceptron of Section 14.2.3.
# - *Breast Cancer Wisconsin (Diagnostic)*: W. N. Street, W. H. Wolberg and O. L. Mangasarian, "Nuclear feature extraction for breast tumor diagnosis", *IS&T/SPIE 1993 International Symposium on Electronic Imaging: Science and Technology*, volume 1905, 861–870 (1993). Bundled with scikit-learn; $569$ tumors, $30$ features, malignant coded $1$; the stratified split $426/143$ of Chapters 11 and 13, with the $426$ training tumors divided again into $340$ for training and $86$ for validation.
# - *Digits*: E. Alpaydin and C. Kaynak, "Optical Recognition of Handwritten Digits", UCI Machine Learning Repository (1998). Bundled with scikit-learn; $1797$ images, pixels divided by $16$, the stratified $1347/450$ split of the earlier chapters with the $1347$ training images divided into $1077$ for training and $270$ for validation.
# - *Diabetes*: B. Efron, T. Hastie, I. Johnstone and R. Tibshirani, "Least angle regression", *Annals of Statistics* 32(2), 407–499 (2004). Bundled with scikit-learn; $442$ patients, $10$ features, the $331/111$ split of Chapter 6 with the $331$ training patients divided into $264$ and $67$.
# - *Constructed data* (flagged in the text): the four XOR points and the network of Section 14.2.4, the functions $\sin2\pi x$, $|x-\tfrac13|$ and $\sqrt{|x-\tfrac13|}$ and the tent map of Section 14.4, the logits of Section 14.5, the network and the example of Worked example 14.1, and the random matrices of Section 14.3; each is a feature of the experiment and not a property of any real data set.
#
# ### Further reading
#
# - F. Rosenblatt, "The perceptron: a probabilistic model for information storage and organization in the brain", *Psychological Review* 65(6), 386–408 (1958); A. B. J. Novikoff, "On convergence proofs on perceptrons", *Proceedings of the Symposium on the Mathematical Theory of Automata* 12, 615–622 (1962), Theorem 14.1; M. Minsky and S. Papert, *Perceptrons*, MIT Press, 1969, for the limits of a single layer (Section 14.2.4).
# - G. Cybenko, "Approximation by superpositions of a sigmoidal function", *Mathematics of Control, Signals and Systems* 2(4), 303–314 (1989); K. Hornik, M. Stinchcombe and H. White, "Multilayer feedforward networks are universal approximators", *Neural Networks* 2(5), 359–366 (1989); M. Leshno, V. Ya. Lin, A. Pinkus and S. Schocken, "Multilayer feedforward networks with a nonpolynomial activation function can approximate any function", *Neural Networks* 6(6), 861–867 (1993), Theorem 14.4; A. Pinkus, "Approximation theory of the MLP model in neural networks", *Acta Numerica* 8, 143–195 (1999), for the survey and the rates.
# - M. Telgarsky, "Benefits of depth in neural networks", *Proceedings of the 29th Conference on Learning Theory*, PMLR 49, 1517–1539 (2016), for the sawtooth construction of Proposition 14.5; G. Montúfar, R. Pascanu, K. Cho and Y. Bengio, "On the number of linear regions of deep neural networks", *Advances in Neural Information Processing Systems* 27 (2014).
# - D. E. Rumelhart, G. E. Hinton and R. J. Williams, "Learning representations by back-propagating errors", *Nature* 323, 533–536 (1986), the origin of the formulas of Section 14.6, which Chapter 15 develops. Y. LeCun, L. Bottou, G. B. Orr and K.-R. Müller, "Efficient BackProp", in *Neural Networks: Tricks of the Trade*, Springer, 1998, 9–50, for the standardization of the inputs (Section 14.10).
# - A. Paszke *et al.*, "PyTorch: an imperative style, high-performance deep learning library", *Advances in Neural Information Processing Systems* 32 (2019), and the documentation at pytorch.org, the installation selector in particular (Section 14.7.1).
# - D. Hendrycks and K. Gimpel, "Gaussian error linear units (GELUs)", arXiv:1606.08415 (2016), and S. Elfwing, E. Uchibe and K. Doya, "Sigmoid-weighted linear units for neural network function approximation in reinforcement learning", *Neural Networks* 107, 3–11 (2018), for the GELU and the SiLU of Section 14.2.2.
# - I. Goodfellow, Y. Bengio and A. Courville, *Deep Learning*, MIT Press, 2016 (free online), Chapter 6, and C. M. Bishop, *Pattern Recognition and Machine Learning*, Springer, 2006, Chapter 5, for the standard accounts of feed-forward networks.

# %% [markdown]
# ## 14.12 Exercises
#
# Difficulty: ★ warm-up, ★★ core, ★★★ challenge. Try each exercise before reading the hint; solutions and detailed outlines are in [Appendix C](../appendices/appendix_c_solutions.ipynb).
#
# ### Manual (analytical) exercises
#
# **Exercise 14.1 ★ — Derivatives of the activations.** (a) Show that $\sigma'(z)=\sigma(z)(1-\sigma(z))$, that $\tanh z=2\sigma(2z)-1$ and that $\tanh'(z)=1-\tanh^2z$. (b) Find the maximum of $\sigma'$ and of $\tanh'$. (c) A chain of $10$ single-unit layers $a_{l}=\sigma(w\,a_{l-1})$ with the same weight $w$ is differentiated with respect to its input: bound the product of the derivatives, and compute the bound for $w=1$. How large must $|w|$ be for the bound not to shrink? (d) Why does the same product not vanish for ReLU units, and what can go wrong instead?
#
# *Hint.* The derivative of the chain is $\prod_lw\,\sigma'(z_l)$, and each factor of $\sigma'$ is at most $\tfrac14$.
#
# **Exercise 14.2 ★★ — The perceptron by hand.** The three points $(1,0)$, $(0,1)$, $(-1,-1)$ have labels $+1$, $+1$, $-1$. Append a $1$ to each (so that the bias is the third weight), start from $\mathbf{w}=\mathbf{0}$, and run the perceptron on the points in this order, updating $\mathbf{w}\leftarrow\mathbf{w}+y\mathbf{x}$ whenever $y\,\mathbf{w}^\top\mathbf{x}\le0$. (a) List the updates until a full pass makes no mistake. (b) For the unit vector $\mathbf{w}^\ast=(1,1,0)/\sqrt2$ compute the margin $\gamma$, the radius $R$ and the bound $(R/\gamma)^2$ of Theorem 14.1, and compare it with the number of mistakes. (c) The three points are multiplied by $10$ before the $1$ is appended: what happens to the bound and to the mistakes? And if the appended $1$ is multiplied by $10$ too?
#
# *Hint.* Mistakes are counted with $\le0$, so the first point is a mistake on the first visit. The bound is for any separating $\mathbf{w}^\ast$ of unit norm, not only for the best one.
#
# **Exercise 14.3 ★★ — Building networks by hand.** (a) Write $|x|$ as a network with two hidden ReLU units. (b) Write $\max(x_1,x_2)$ as a network with one hidden layer of three ReLU units. (c) Count the parameters of a network $784$–$256$–$128$–$10$ and of the softmax regression $784$–$10$ on the same images.
#
# *Hint.* (a) $|x|=\max(0,x)+\max(0,-x)$. (b) $\max(a,b)=b+\max(0,a-b)$ and $b=\max(0,b)-\max(0,-b)$.
#
# **Exercise 14.4 ★★ — The ReLU interpolation of $x^2$.** Take $f(x)=x^2$ on $[0,1]$ and $n=4$. (a) Compute the slopes $s_k$ of the chords and the output weights $c_k$ of (14.6). (b) Show that $c_k=n\,(f(x_{k+1})-2f(x_k)+f(x_{k-1}))$ for $k\ge1$ and compute the error of $f_4$ at the midpoints of the cells and its maximum. Compare with the bound $\lVert f''\rVert_\infty/(8n^2)$ of Theorem 14.3. (c) How many hidden units guarantee an error of at most $10^{-4}$?
#
# *Hint.* The knots are $0,\tfrac14,\tfrac12,\tfrac34,1$ and $s_k=n(f(x_{k+1})-f(x_k))$. Inside a cell the interpolation error of $x^2$ is exactly $(x-x_k)(x_{k+1}-x)$, largest at the midpoint, where it equals $h^2/4$ with $h=1/n$.
#
# **Exercise 14.5 ★★ — The softmax cross-entropy by hand.** The logits are $\mathbf{z}=(2,0,-1)$ and the true class is the third. (a) Compute $\mathbf{p}$, the loss $\ln\sum_je^{z_j}-z_3$ and the gradient $\mathbf{p}-\mathbf{e}_3$. (b) Show that the loss and the gradient do not change when $10$ is added to the three logits. (c) The Hessian $\mathrm{diag}(\mathbf{p})-\mathbf{p}\mathbf{p}^\top$ has one eigenvalue equal to $0$: find the other two from the trace and the sum of the principal $2\times2$ minors, which equals $3p_1p_2p_3$.
#
# *Hint.* $e^2=7.389$ and $e^{-1}=0.368$. The sum of the principal $2\times2$ minors of $\mathrm{diag}(\mathbf{p})-\mathbf{p}\mathbf{p}^\top$ is $\sum_{i<j}p_ip_j(1-p_i-p_j)$, and for three classes $1-p_i-p_j=p_k$.
#
# ### Python (computational) exercises
#
# The Python exercises use the data, the network `mk_d` ($64$–$64$–$10$) and the function `fit` of Sections 14.7.4 and 14.8; each is trained with Adam at $10^{-3}$, mini-batches of $32$ and the selection of the epoch by the validation loss, for $100$ epochs.
#
# **Exercise 14.6 ★★ — Dead units.** Train the network $64$–$64$–$10$ on Digits with five seeds. For every hidden unit compute the fraction of the training images on which its pre-activation is positive, at initialization and at the selected epoch. (a) How many units are never active on the training set in each case? (b) Report the median fraction of active images. (c) What do the numbers say about the statement that about half of the units of a ReLU network are active on a typical input at initialization?
#
# *Hint.* Keep the model object, compute `net[0](X) > 0` under `torch.no_grad()` before and after calling `fit`, and average over the rows.
#
# **Exercise 14.7 ★★ — Weight decay.** Train the same network with the `weight_decay` of Adam equal to $0$, $10^{-4}$, $10^{-3}$ and $10^{-2}$ (three seeds). (a) Report the training and test accuracy, the validation loss and the Frobenius norm of the first-layer weights. (b) Choose the weight decay by the validation loss and report its test accuracy. (c) Adam's `weight_decay` adds $\lambda\mathbf{w}$ to the gradient of every parameter: which penalty is it, in the language of Chapter 6, and why does the norm decrease with $\lambda$?
#
# *Hint.* `net[0].weight.norm()` is the Frobenius norm. The penalty added to the loss is $\tfrac\lambda2\lVert\mathbf{w}\rVert^2$ on all the parameters, biases included.
#
# **Exercise 14.8 ★★ — Activation functions.** Repeat the training of $64$–$64$–$10$ with ReLU, tanh, sigmoid and GELU (three seeds). (a) Report the test accuracy, the validation loss, the selected epoch and the training loss after the first epoch. (b) Which differences are larger than the spread across seeds and than one test image ($1/450$)? (c) Use Section 14.2.2 to suggest why one of the activations trains more slowly.
#
# *Hint.* `nn.Tanh`, `nn.Sigmoid`, `nn.GELU`; the training loss after the first epoch is `hist["train"][0]`.
#
# **Exercise 14.9 ★★ — Depth.** Train networks with $1$, $2$, $3$ and $4$ hidden layers of $64$ ReLU units on Digits (three seeds). (a) Report the number of parameters, the training and test accuracy, the validation loss and the selected epoch. (b) Does depth help here? (c) Relate the selected epochs to the training curves of Figure 14.5.
#
# *Hint.* Build the list of layers in a loop and pass it to `nn.Sequential`.
#
# **Exercise 14.10 ★★ — The singular values of a first layer.** For five seeds, compute the singular values of the first-layer weight matrix $\mathbf{W}_1\in\mathbb{R}^{64\times64}$ of the network at initialization and at the selected epoch. (a) Report the largest and smallest singular values, the condition number, the stable rank $\lVert\mathbf{W}_1\rVert_F^2/\sigma_1^2$ and the number of components that carry $90\%$ of the squared Frobenius norm (Chapter 13). (b) Check the initial Frobenius norm against the law of the initial weights. (c) Which of these measures is stable across the seeds, and which is not?
#
# *Hint.* The default weights of `nn.Linear(64, 64)` are uniform on $[-\tfrac18,\tfrac18]$, with variance $\tfrac1{3\cdot64}$.

# %% [markdown]
# ## What comes next
#
# Chapter 14 gave the parts of a neural network and the tools to train one: the neuron and the layer, the loss at the output, the gradient of a network with one hidden layer, and PyTorch with its autograd, modules and training loop. The experiments also left questions open. The network overfitted the Digits training set completely while the validation loss stopped improving, and deeper networks overfitted sooner and did worse (Exercise 14.9); the weights of the first layer grew to several times their initial norm and concentrated on a few directions (Exercise 14.10); a unit can be dead, and the scale of the initial weights and of the inputs changed the result (Sections 14.6 and 14.10).
#
# Chapter 15 answers them. It derives **backpropagation** for any depth, the generalization of (14.10); studies how the initial weights must be scaled so that the signals and the gradients neither explode nor vanish (the saturation of Section 14.2.2 and the symmetry of Section 14.6.2 are the two sides of the problem); compares plain stochastic gradient descent, momentum and Adam on non-convex losses; and introduces the regularizers of deep learning: weight decay (and its decoupled form, which differs from the one of Exercise 14.7), early stopping, dropout and normalization layers. The conditioning that Chapter 7 tied to the singular values of the data will explain why those layers matter. Chapters 16 and 17 then give the networks a structure suited to images, the convolution, which the comparison of Section 14.9 and the results of Section 14.8 suggest is where networks start to win.
