# %% [markdown]
# # Chapter 15 — Training Deep Networks
#
# Chapter 14 built a network and trained it with the default recipe: Adam at $10^{-3}$, mini-batches of $32$, and the epoch with the smallest validation loss. The recipe worked for a network with one hidden layer, and it also showed its limits: the training loss of the $64$–$64$–$10$ network on Digits went to $10^{-2}$ while the validation loss stopped at $0.09$; deeper networks overfitted sooner and did worse; the scale of the inputs changed the result; and the gradient was derived by hand for two layers only. This chapter is about training: how the gradient is computed for any depth, why signals and gradients can vanish or explode and how the initial weights prevent it, which optimizer and which learning-rate schedule to use, how to control overfitting (weight decay, dropout, early stopping), what normalization layers and skip connections do, and what the practitioner checks when a network does not train.
#
# ## 15.1 Learning objectives and setup
#
# After studying this chapter you should be able to:
#
# 1. derive and implement **backpropagation** for a network of any depth, verify it by finite differences, and explain why the reverse mode of automatic differentiation computes the gradient of a scalar loss at a cost comparable to one forward pass;
# 2. explain the **vanishing and exploding** of signals and gradients through a product of layers, derive the variance recursions behind the **Glorot** and **He** initializations, and explain why the default initialization of `nn.Linear` is not a good one for deep ReLU networks;
# 3. state the update rules of SGD with momentum, RMSprop, Adam and **AdamW**, prove that the first Adam step has size equal to the learning rate in every coordinate, and show how **coupled** and **decoupled** weight decay differ;
# 4. describe the common **learning-rate schedules** (step, cosine, linear warm-up) and measure the sensitivity of each optimizer to the learning rate;
# 5. prove that **dropout** on a linear model is a data-dependent ridge penalty, and compare weight decay, dropout and early stopping on an overparameterized network;
# 6. derive the gradient of **batch normalization**, prove its invariance to the scale of the weights, and explain how a **residual connection** changes the Jacobian of a block;
# 7. reproduce the experiment in which a network fits **random labels**, and say what it implies for the explanation of generalization;
# 8. apply a checklist of **diagnostics** (the initial loss, overfitting one batch, gradient clipping, seeds, checkpoints) and use a **GPU** when it pays, with a fallback to the CPU.
#
# **Data.** All the experiments with networks use the *Digits* data set (the $8\times8$ handwritten digits of scikit-learn) with the splits of Chapter 14: $1077$ images for training, $270$ for validation and $450$ for testing, pixels divided by $16$. The validation set chooses the hyperparameters and the epoch; the test set is used once per model. The experiments that need no PyTorch use constructed inputs or the same images, as stated in each cell.
#
# :::{admonition} How to read this chapter
# :class: note
# Sections 15.2 and 15.3 are mostly NumPy: the theory of backpropagation and of the propagation of signals, with experiments on networks that are $30$ and $40$ layers deep (Section 15.2.4 compares our gradients with the automatic differentiation of PyTorch). Sections 15.4 to 15.9 train networks with PyTorch. The numerical experiments run on the CPU, so that every reader obtains the same numbers up to rounding; Section 15.9 measures what a GPU changes and how to use one.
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

# %% [markdown]
# ## 15.2 Backpropagation
#
# ### 15.2.1 The recursion
#
# The network of Section 14.3 has layers $\mathbf{Z}^{(l)}=\mathbf{A}^{(l-1)}\mathbf{W}^{(l)\top}+\mathbf{1}\mathbf{b}^{(l)\top}$ and $\mathbf{A}^{(l)}=\varphi_l(\mathbf{Z}^{(l)})$ for $l=1,\dots,L$, with $\mathbf{A}^{(0)}=\mathbf{X}$ the inputs of a mini-batch of $m$ examples, and the loss is the average $J=\frac1m\sum_i\ell(\mathbf{Z}^{(L)}_{i\cdot},y_i)$ of a function of the logits $\mathbf{Z}^{(L)}$ (the last layer has the identity as activation; the softmax or the sigmoid is part of the loss, Section 14.5). Define the **error signal** of layer $l$ as the matrix of the derivatives of the loss with respect to the pre-activations,
# $$
# \boldsymbol\Delta^{(l)}=\frac{\partial J}{\partial\mathbf{Z}^{(l)}}\in\mathbb{R}^{m\times n_l}.
# $$
#
# :::{admonition} Theorem 15.1 (backpropagation)
# :class: tip
# The error signals satisfy the backward recursion
# $$
# \boldsymbol\Delta^{(L)}=\frac1m\frac{\partial\ell}{\partial\mathbf{Z}^{(L)}},\qquad \boldsymbol\Delta^{(l)}=\big(\boldsymbol\Delta^{(l+1)}\mathbf{W}^{(l+1)}\big)\odot\varphi_l'\big(\mathbf{Z}^{(l)}\big)\quad(l=L-1,\dots,1),\tag{15.1}
# $$
# and the gradients of the loss with respect to the parameters are
# $$
# \nabla_{\mathbf{W}^{(l)}}J=\boldsymbol\Delta^{(l)\top}\mathbf{A}^{(l-1)},\qquad \nabla_{\mathbf{b}^{(l)}}J=\boldsymbol\Delta^{(l)\top}\mathbf{1},\qquad l=1,\dots,L.\tag{15.2}
# $$
# For the softmax cross-entropy, $\boldsymbol\Delta^{(L)}=(\mathbf{P}-\mathbf{Y})/m$ (Proposition 14.6); for the squared error $\tfrac12(\hat y-y)^2$ and the binary cross-entropy with a logit $z$ it is $(\hat y-y)/m$ and $(\sigma(z)-y)/m$.
# :::
#
# :::{admonition} Proof
# :class: dropdown
# The statement for $\boldsymbol\Delta^{(L)}$ is the definition. The pre-activation $\mathbf{Z}^{(l)}$ affects the loss only through $\mathbf{Z}^{(l+1)}=\varphi_l(\mathbf{Z}^{(l)})\mathbf{W}^{(l+1)\top}+\cdots$. By the chain rule applied to this affine map, $\partial J/\partial\mathbf{A}^{(l)}=\boldsymbol\Delta^{(l+1)}\mathbf{W}^{(l+1)}$ (the error sent back through the weights); the activation acts entrywise, so $\partial J/\partial\mathbf{Z}^{(l)}=(\partial J/\partial\mathbf{A}^{(l)})\odot\varphi_l'(\mathbf{Z}^{(l)})$, which is (15.1). Finally $\mathbf{Z}^{(l)}$ depends on $\mathbf{W}^{(l)}$ through $\mathbf{A}^{(l-1)}\mathbf{W}^{(l)\top}$, a linear layer whose "features" are $\mathbf{A}^{(l-1)}$, so $\nabla_{\mathbf{W}^{(l)}}J=\boldsymbol\Delta^{(l)\top}\mathbf{A}^{(l-1)}$ and $\nabla_{\mathbf{b}^{(l)}}J$ is the column sum of $\boldsymbol\Delta^{(l)}$. $\square$
# :::
#
# For $L=2$ these are the equations (14.10) of Chapter 14 (there $\mathbf{D}_2=\boldsymbol\Delta^{(2)}$ and $\mathbf{D}_1=\boldsymbol\Delta^{(1)}$). The algorithm is a **forward pass**, which computes and stores $\mathbf{Z}^{(l)}$ and $\mathbf{A}^{(l)}$ for all the layers, followed by a **backward pass**, which runs (15.1) from the output to the input and collects (15.2) on the way. The name *back*-propagation is the direction of this second pass; the idea of computing a gradient by running the chain rule backward through a composition is older than neural networks (Linnainmaa 1970), and Rumelhart, Hinton and Williams (1986) showed that it trains networks with hidden layers.
#
# ### 15.2.2 An implementation for any depth
#
# The code below implements the forward and the backward pass for a list of layers with any number of layers, for the three activations of Section 14.2.2 that are usual in deep networks (tanh, ReLU, sigmoid), and checks it against central differences on a $64$–$20$–$15$–$10$ network and $30$ digit images, for every activation.

# %%
ACT = {"tanh": (np.tanh, lambda z, a: 1 - a ** 2), "relu": (lambda z: np.maximum(z, 0), lambda z, a: (z > 0) * 1.0), "sigmoid": (expit, lambda z, a: a * (1 - a))}


def init_params(sizes, scheme, rng):
    """Weights N(0, s^2) with s^2 = 2/n_in (He), 1/n_in (LeCun), 2/(n_in+n_out) (Glorot), 1/(3 n_in) (the default of nn.Linear), 1 (unit variance)."""
    var = {"he": lambda a, b: 2 / a, "lecun": lambda a, b: 1 / a, "glorot": lambda a, b: 2 / (a + b), "torch": lambda a, b: 1 / (3 * a), "unit": lambda a, b: 1.0}[scheme]
    return [(rng.normal(size=(b, a)) * np.sqrt(var(a, b)), np.zeros(b)) for a, b in zip(sizes[:-1], sizes[1:])]


def forward_pass(P, X, act):
    f, _ = ACT[act]
    Z, A = [], [X]
    for i, (W, b) in enumerate(P):
        Z.append(A[-1] @ W.T + b)
        A.append(f(Z[-1]) if i < len(P) - 1 else Z[-1])
    return Z, A


def backprop(P, X, y, act):
    """Softmax cross-entropy loss and its gradients (15.1)-(15.2). Returns the loss and a list of (grad W, grad b), one per layer."""
    _, df = ACT[act]
    Z, A = forward_pass(P, X, act)
    logits, m = Z[-1], len(y)
    Delta = np.exp(logits - logsumexp(logits, axis=1, keepdims=True))
    Delta[np.arange(m), y] -= 1
    Delta /= m
    loss = np.mean(logsumexp(logits, axis=1) - logits[np.arange(m), y])
    grads = [None] * len(P)
    for l in range(len(P) - 1, -1, -1):
        grads[l] = (Delta.T @ A[l], Delta.sum(axis=0))
        if l > 0:
            Delta = (Delta @ P[l][0]) * df(Z[l - 1], A[l])
    return loss, grads


def fd_error(P, X, y, act, n_check=40):
    """Largest relative error of the gradient against central differences, on n_check entries of every parameter array."""
    _, grads = backprop(P, X, y, act)
    worst = 0.0
    for l in range(len(P)):
        for k in range(2):
            T, g = P[l][k], grads[l][k]
            for idx in list(np.ndindex(*T.shape))[:n_check]:
                T[idx] += 1e-6; lp = backprop(P, X, y, act)[0]
                T[idx] -= 2e-6; lm = backprop(P, X, y, act)[0]
                T[idx] += 1e-6
                worst = max(worst, abs((lp - lm) / 2e-6 - g[idx]) / (np.abs(g).max() + 1e-12))
    return worst


P3 = init_params([64, 20, 15, 10], "lecun", np.random.default_rng(0))
for act in ACT:
    print(f"{act:8s} 3 layers: largest relative error of backpropagation against central differences {fd_error(P3, Xd_tr[:30], yd_tr[:30], act):.1e}")

# %% [markdown]
# ### 15.2.3 What backpropagation costs
#
# Let $c_l=n_ln_{l-1}$ be the number of multiply–adds of layer $l$ for one example. The forward pass costs $\sum_lc_l$. The backward pass needs, for every layer, the product $\boldsymbol\Delta^{(l)\top}\mathbf{A}^{(l-1)}$ of (15.2) and, except for the first layer, the product $\boldsymbol\Delta^{(l)}\mathbf{W}^{(l)}$ of (15.1): in all
# $$
# \text{forward}=\sum_{l=1}^Lc_l,\qquad\text{backward}=2\sum_{l=1}^Lc_l-c_1\le2\ \text{forward},\tag{15.3}
# $$
# so that the gradient with respect to **all** the parameters costs less than three times one evaluation of the network, however many parameters there are. The price is memory: the activations of all the layers must be kept until the backward pass has used them, which is why the memory of a training run grows with the depth and the batch size, and why evaluation under `torch.no_grad()` needs much less.
#
# This is the property of **reverse-mode** automatic differentiation: one backward pass computes the derivative of *one scalar* (the loss) with respect to *all* the inputs. The opposite, **forward mode**, propagates a tangent vector along with the computation and gives the derivative of *all* the outputs along *one* direction in one pass; a gradient needs one pass for each of the $p$ parameters. A network has millions of parameters and one loss, so the reverse mode is the right one; for a function with few inputs and many outputs (the Jacobian of Section 14.4's network from $6$ inputs to $4$ outputs) forward mode would be cheaper. The numbers for the networks of Chapter 14:

# %%
def madds(sizes):
    c = [a * b for a, b in zip(sizes[:-1], sizes[1:])]
    p = sum(a * b + b for a, b in zip(sizes[:-1], sizes[1:]))
    return sum(c), 2 * sum(c) - c[0], p


rows = []
for name, sizes in [("64-64-10", [64, 64, 10]), ("64-64-64-64-10", [64, 64, 64, 64, 10]), ("784-256-128-10", [784, 256, 128, 10]), ("784-1024-1024-1024-10", [784, 1024, 1024, 1024, 10])]:
    fwd, bwd, p = madds(sizes)
    rows.append({"network": name, "parameters": p, "forward": fwd, "backward": bwd, "gradient / forward": (fwd + bwd) / fwd, "forward mode: at least": p * fwd, "reverse / forward mode": (fwd + bwd) / (p * fwd)})
print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:.3g}"))

# %% [markdown]
# ### 15.2.4 Automatic differentiation in PyTorch
#
# PyTorch builds the graph of the computation during the forward pass and runs the reverse mode on it. The call `loss.backward()` computes $\partial\,\text{loss}/\partial\theta$ for every leaf tensor with `requires_grad=True`; the function `torch.autograd.grad(outputs, inputs, grad_outputs=v)` is more general: it computes the **vector–Jacobian product** $\mathbf{v}^\top\mathbf{J}$ of the Jacobian $\mathbf{J}=\partial\,\text{outputs}/\partial\,\text{inputs}$, which is what one backward pass produces ($\mathbf{v}=1$ for a scalar loss). The next cell shows both. First, our backpropagation and autograd compute the same gradient for the deep network of the previous cell (in double precision). Second, the Jacobian of a function with $4$ outputs takes $4$ backward passes, one for each row, and equals the one computed by `torch.autograd.functional.jacobian`.

# %%
def torch_gradients(P, X, y, act):
    """The same network and loss as backprop(), differentiated by autograd in float64."""
    f = {"tanh": torch.tanh, "relu": torch.relu, "sigmoid": torch.sigmoid}[act]
    Ps = [(torch.tensor(W, requires_grad=True), torch.tensor(b, requires_grad=True)) for W, b in P]
    a = torch.tensor(X)
    for i, (W, b) in enumerate(Ps):
        a = a @ W.T + b
        if i < len(Ps) - 1:
            a = f(a)
    loss = F.cross_entropy(a, torch.tensor(y))
    loss.backward()
    return loss.item(), [(W.grad.numpy(), b.grad.numpy()) for W, b in Ps]


for act in ACT:
    l_np, g_np = backprop(P3, Xd_tr[:30], yd_tr[:30], act)
    l_t, g_t = torch_gradients(P3, Xd_tr[:30], yd_tr[:30], act)
    print(f"{act:8s} loss difference {abs(l_np - l_t):.1e}; largest difference of the gradients {max(np.abs(a - b).max() for (Wa, ba), (Wb, bb) in zip(g_np, g_t) for a, b in [(Wa, Wb), (ba, bb)]):.1e}")

# vector-Jacobian products: the Jacobian of a map R^6 -> R^4 one row (one backward pass) at a time
torch.manual_seed(0)
net_j = nn.Sequential(nn.Linear(6, 7), nn.Tanh(), nn.Linear(7, 4)).double()
x_j = torch.randn(6, dtype=torch.float64, requires_grad=True)
out_j = net_j(x_j)
rows_j = [torch.autograd.grad(out_j[i], x_j, retain_graph=True)[0] for i in range(4)]        # row i of J = e_i^T J: one backward pass each
J_rows = torch.stack(rows_j)
J_ref = torch.autograd.functional.jacobian(net_j, x_j.detach())
print("Jacobian of a 6 -> 4 network, built from 4 backward passes: shape", tuple(J_rows.shape), "| difference from autograd.functional.jacobian", f"{(J_rows - J_ref).abs().max().item():.1e}")
v_j = torch.tensor([0.5, -1.0, 2.0, 0.25], dtype=torch.float64)
vjp = torch.autograd.grad(out_j, x_j, grad_outputs=v_j)[0]
print("one backward pass with the vector v gives v^T J:", f"{(vjp - v_j @ J_ref).abs().max().item():.1e}", "difference")

# %% [markdown]
# The two implementations agree: in double precision the difference between the gradients is of the order of the rounding error. Autograd is therefore not a different algorithm from (15.1)–(15.2), but the same one applied to any graph of operations, which is why the layers of the next chapters (convolutions, attention) never need a hand-derived gradient.

# %% [markdown]
# ## 15.3 Vanishing and exploding signals
#
# ### 15.3.1 A product of layers
#
# Equation (15.1) says that the error signal of layer $l$ is obtained from that of layer $l+1$ by a multiplication with a weight matrix and with the diagonal matrix of the slopes of the activation. For one example, and writing $\mathbf{D}_l=\mathrm{diag}\,\varphi_l'(\mathbf{z}^{(l)})$ for that diagonal matrix, the error at the input of layer $l+1$ is
# $$
# \boldsymbol\delta^{(l)}=\mathbf{D}_l\,\mathbf{W}^{(l+1)\top}\mathbf{D}_{l+1}\mathbf{W}^{(l+2)\top}\cdots\mathbf{D}_{L-1}\mathbf{W}^{(L)\top}\boldsymbol\delta^{(L)}\tag{15.4}
# $$
# (the diagonal $\mathbf{D}_L$ is the identity for the logits). This is a product of $L-l$ matrices, and a product of many matrices is, in general, either very small or very large.
#
# :::{admonition} Proposition 15.2 (a bound on the backward signal)
# :class: tip
# If $|\varphi_k'|\le\gamma$ for all the layers, then $\lVert\boldsymbol\delta^{(l)}\rVert_2\le\big(\gamma\,s\big)^{L-l}\lVert\boldsymbol\delta^{(L)}\rVert_2$ whenever the spectral norms of the weight matrices satisfy $\lVert\mathbf{W}^{(k)}\rVert_2\le s$. In particular, for the sigmoid ($\gamma=\tfrac14$) the signal decays at least like $(s/4)^{L-l}$.
# :::
#
# *Proof.* The spectral norm is submultiplicative, $\lVert\mathbf{D}_k\rVert_2\le\gamma$ for a diagonal matrix with entries of absolute value at most $\gamma$, and $\lVert\mathbf{W}^\top\rVert_2=\lVert\mathbf{W}\rVert_2$. $\square$
#
# The bound is one-sided: a product with $\gamma s>1$ *may* explode, not *must*. But it explains the experiments of Section 15.3.3. A random $n\times n$ matrix with independent entries of variance $1/n$ has a spectral norm close to $2$ (the edge of the Marchenko–Pastur law of Section 13.4.2), so that a chain of sigmoid layers with such weights has a bound of $2^{-(L-l)}$ for the signal of the first layers: they receive no information from the loss and they cannot learn. The converse, exploding gradients, appears when the factor is larger than $1$ at every layer: the updates are enormous, the loss becomes `nan`, and training stops.
#
# ### 15.3.2 The variance of the signal: He and Glorot initialization
#
# The product (15.4) cannot be controlled for a *trained* network, but it can be at the beginning of the training, by choosing the **scale of the initial weights**. The argument tracks the second moment of the signal through the layers.
#
# :::{admonition} Proposition 15.3 (propagation of the second moment)
# :class: tip
# Consider a layer $z_j=\sum_{i=1}^{n_\mathrm{in}}w_{ji}a_i$ whose weights are independent, with mean $0$ and variance $\sigma_w^2$, and independent of the inputs $a_i$. Then $\mathbb{E}\,z_j^2=n_\mathrm{in}\,\sigma_w^2\,\mathbb{E}\,a^2$ if the $a_i$ have the common second moment $\mathbb{E}\,a^2$. If $\mathbf{a}=\mathrm{ReLU}(\mathbf{z}')$ with $z'$ symmetric about $0$, then $\mathbb{E}\,a^2=\tfrac12\mathbb{E}\,z'^2$, so that for a network of ReLU layers the mean square $q_l=\mathbb{E}\,z^{(l)2}$ of the pre-activations obeys
# $$
# q_{l+1}=\frac{n_l\,\sigma_w^2}{2}\,q_l .\tag{15.5}
# $$
# Symmetrically, the second moment of the backward signal $\boldsymbol\delta$ is multiplied by $\tfrac12n_\mathrm{out}\sigma_w^2$ at each layer (the factor $\tfrac12$ is now the probability that $\varphi'=1$).
# :::
#
# *Proof.* $\mathbb{E}\,z_j^2=\sum_{i,k}\mathbb{E}[w_{ji}w_{jk}]\mathbb{E}[a_ia_k]=\sum_i\sigma_w^2\,\mathbb{E}\,a_i^2$, because the weights are uncorrelated with mean $0$. For the ReLU, $a^2=z'^2\,\mathbb{I}\{z'>0\}$, whose expectation is half of $\mathbb{E}\,z'^2$ by symmetry. The backward statement is the same computation for $\mathbf{W}^\top\boldsymbol\delta$, summing over the $n_\mathrm{out}$ outputs, with $\varphi'\in\{0,1\}$ equal to $1$ with probability $\tfrac12$. $\square$
#
# Equation (15.5) multiplies $q$ by the same factor at every layer, so $q_L=\big(n\sigma_w^2/2\big)^{L-1}q_1$: it decays or explodes exponentially in the depth unless the factor equals $1$. The choice $\sigma_w^2=2/n_\mathrm{in}$ makes the forward signal constant; it is the **He** (or Kaiming) initialization (He et al. 2015). The choice $\sigma_w^2=2/n_\mathrm{out}$ would keep the backward signal constant; when the two widths differ, the compromise $\sigma_w^2=2/(n_\mathrm{in}+n_\mathrm{out})$, the **Glorot** (or Xavier) initialization (Glorot and Bengio 2010), keeps both within a factor of two. The Glorot argument was derived for activations that are linear near $0$ (tanh), for which $\mathbb{E}\,a^2\approx\mathbb{E}\,z'^2$ and the forward factor is $n_\mathrm{in}\sigma_w^2$ instead of $n_\mathrm{in}\sigma_w^2/2$, hence $2/(n_\mathrm{in}+n_\mathrm{out})$ rather than $4/(n_\mathrm{in}+n_\mathrm{out})$. The older **LeCun** choice is $\sigma_w^2=1/n_\mathrm{in}$ (LeCun et al. 1998). The biases start at zero.
#
# What does PyTorch do? The weights of `nn.Linear` are drawn uniformly in $[-1/\sqrt{n_\mathrm{in}},1/\sqrt{n_\mathrm{in}}]$ (Section 14.7.4), with variance $\sigma_w^2=1/(3n_\mathrm{in})$: this is `kaiming_uniform_` with the slope $a=\sqrt5$ of a leaky ReLU, whose gain gives $\sigma_w^2=2/((1+a^2)\,n_\mathrm{in})=1/(3n_\mathrm{in})$. For a ReLU network the factor of (15.5) is then $\tfrac13\cdot\tfrac12=\tfrac16$ per layer: after ten layers the mean square of the signal has been divided by $6^{10}\approx6\times10^7$. The default is adequate for the networks of one or two hidden layers of Chapter 14 and it is **not** adequate for deep ReLU networks, for which the He initialization must be requested (`nn.init.kaiming_normal_`).
#
# ### 15.3.3 Measuring the signal
#
# First the forward signal: a ReLU network and a tanh network with $40$ layers of width $512$, weights drawn with the variance $\sigma_w^2\cdot\frac1n$ for $\sigma_w^2\in\{\tfrac13,1,2,4\}$ and a Gaussian input; we record the mean square of the pre-activations at every layer and compare it with the prediction $q_1(\sigma_w^2/2)^{l-1}$ of (15.5).

# %%
def signal_ms(act, s2, layers=40, width=512, seed=0):
    """Mean square of the pre-activations at every layer of a random network (weights N(0, s2/width)) for a standard Gaussian input."""
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(256, width))
    out = []
    for _ in range(layers):
        Z = A @ (rng.normal(size=(width, width)) * np.sqrt(s2 / width))
        out.append(np.mean(Z ** 2))
        A = act(Z)
    return np.array(out)


relu_fn = lambda z: np.maximum(z, 0)
cases = [("ReLU", relu_fn, 2.0, "He, 2/n"), ("ReLU", relu_fn, 1.0, "LeCun, 1/n"), ("ReLU", relu_fn, 1 / 3, "PyTorch default, 1/(3n)"),
         ("tanh", np.tanh, 1.0, "LeCun, 1/n"), ("tanh", np.tanh, 2.0, "2/n"), ("tanh", np.tanh, 4.0, "4/n"), ("tanh", np.tanh, 1 / 3, "PyTorch default, 1/(3n)")]
sig = {(n_, k): signal_ms(f_, s2) for n_, f_, s2, k in cases}
tab = pd.DataFrame({f"{n_}, {k}": [sig[(n_, k)][i - 1] for i in (1, 5, 10, 20, 40)] for n_, f_, s2, k in cases}, index=pd.Index([1, 5, 10, 20, 40], name="layer")).T
print(tab.to_string(float_format=lambda v: f"{v:.3g}"))
pred = pd.DataFrame({"ReLU, 1/n: measured": [sig[("ReLU", "LeCun, 1/n")][l - 1] / sig[("ReLU", "LeCun, 1/n")][0] for l in (5, 10, 20)],
                     "predicted (1/2)^(l-1)": [0.5 ** (l - 1) for l in (5, 10, 20)],
                     "ReLU, default: measured": [sig[("ReLU", "PyTorch default, 1/(3n)")][l - 1] / sig[("ReLU", "PyTorch default, 1/(3n)")][0] for l in (5, 10, 20)],
                     "predicted (1/6)^(l-1)": [(1 / 6) ** (l - 1) for l in (5, 10, 20)]}, index=pd.Index([5, 10, 20], name="layer"))
print(pred.to_string(float_format=lambda v: f"{v:.2e}"))

# %% [markdown]
# Now the backward signal on real data: a network with $30$ layers of width $64$ on $256$ digit images, for the three activations and for the initializations of the previous section; the table gives the Frobenius norm of the gradient of the loss with respect to the weight matrix of the first, the middle and the last hidden layer. A gradient that is $10^{-15}$ times smaller in the first layer than in the last cannot be used by any optimizer in single precision.

# %%
L_DEEP = 30
sizes_deep = [64] * L_DEEP + [10]
rows = []
grad_norms = {}
for act in ["sigmoid", "tanh", "relu"]:
    for scheme in ["he", "glorot", "lecun", "torch", "unit"]:
        Pd = init_params(sizes_deep, scheme, np.random.default_rng(1))
        loss, G = backprop(Pd, Xd_tr[:256], yd_tr[:256], act)
        nr = np.array([np.linalg.norm(g[0]) for g in G])
        grad_norms[(act, scheme)] = nr
        rows.append({"activation": act, "initialization": scheme, "initial loss": loss, "grad norm, layer 1": nr[0], "layer 15": nr[14], "layer 30": nr[29]})
print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:.2e}"))


def figure_15_1():
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.0))
    ls = np.arange(1, 41)
    for (n_, k), col, mk, ls_, lab in [(("ReLU", "He, 2/n"), BLUE, "o", "-", "ReLU, He $2/n$"), (("ReLU", "LeCun, 1/n"), ORANGE, "s", "--", "ReLU, $1/n$"),
                                       (("ReLU", "PyTorch default, 1/(3n)"), VERMILION, "^", ":", "ReLU, default $1/(3n)$"), (("tanh", "LeCun, 1/n"), GREEN, "D", "-.", "tanh, $1/n$")]:
        axes[0].semilogy(ls, sig[(n_, k)], color=col, marker=mk, ls=ls_, lw=1.8, ms=4, markevery=4, label=lab)
    axes[0].set_xlabel("layer"); axes[0].set_ylabel("mean square of the pre-activations"); axes[0].set_title("(a) forward signal, 40 layers of width 512")
    axes[0].set_ylim(1e-14, 1e2); axes[0].legend(frameon=False, fontsize=9, loc="lower left")
    for (act, scheme), col, mk, ls_, lab in [(("relu", "he"), BLUE, "o", "-", "ReLU, He"), (("relu", "torch"), VERMILION, "^", ":", "ReLU, default"), (("tanh", "glorot"), GREEN, "D", "-.", "tanh, Glorot"),
                                             (("sigmoid", "he"), PURPLE, "s", "--", "sigmoid, He")]:
        axes[1].semilogy(np.arange(1, L_DEEP + 1), grad_norms[(act, scheme)], color=col, marker=mk, ls=ls_, lw=1.8, ms=4, markevery=4, label=lab)
    axes[1].set_xlabel("layer"); axes[1].set_ylabel("norm of the gradient of the weights"); axes[1].set_title("(b) backward signal, 30 layers of width 64")
    axes[1].legend(frameon=False, fontsize=9, loc="lower right")
    plt.tight_layout(); plt.show()


figure_15_1()

# %% [markdown]
# Both panels agree with the theory. In panel (a) the ReLU network with the variance $2/n$ keeps the mean square of its pre-activations between $1$ and $2.2$ over $40$ layers ($2.02$, $1.93$, $2.15$, $1.71$ and $0.96$ at layers $1$, $5$, $10$, $20$ and $40$), the same network with $1/n$ loses a factor of two per layer and the default of PyTorch a factor of six: the measured ratios in the table agree with $(1/2)^{l-1}$ and $(1/6)^{l-1}$ up to the sampling fluctuation, over thirty orders of magnitude. For tanh the picture is different because the activation is not positively homogeneous: with the variance $1/n$ the signal decays slowly (the second moment of $\tanh(z)$ is smaller than that of $z$) and then keeps decreasing; with $2/n$ and $4/n$ it settles at a *constant* level, $0.62$ and $2.1$, which is the fixed point of the map $q\mapsto\mathbb{E}\tanh(\sqrt{q}\,\sigma_w\,\xi)^2\cdot n\sigma_w^2$: the saturation of the activation stabilizes the signal where a ReLU would explode. Only the default $1/(3n)$ vanishes, as fast as it does for the ReLU.
#
# Panel (b) and the table are the backward signal. Two facts are worth stating. First, the **sigmoid** network vanishes at the first layer for every initialization of the table except the unit variance: the gradient of the first weight matrix is of the order $10^{-15}$ with He, $10^{-19}$ with LeCun and $10^{-25}$ with the PyTorch default, against $0.3$–$0.7$ at the last layer, which is Proposition 15.2 at work with $\gamma=\tfrac14$. The unit variance does not vanish, but it only moves the problem: $w_{ji}\sim N(0,1)$ saturates the sigmoids, the initial loss is $6.8$ instead of $\ln10=2.30$, and the tanh and ReLU networks with the unit variance *explode* (a first-layer gradient of $3\times10^{8}$ for tanh and an initial loss of $7\times10^{21}$ for ReLU). Second, tanh with Glorot and ReLU with He keep the gradient of all the layers within a factor of ten or less of each other, which is the property that makes a $30$-layer network trainable at all. Note the line of the ReLU network with the default initialization: its gradient is almost *flat* across the layers, at about $10^{-12}$. The gradient of $\mathbf{W}^{(l)}$ is $\boldsymbol\Delta^{(l)\top}\mathbf{A}^{(l-1)}$, a product of a backward and of a forward signal; when the forward signal shrinks with the depth and the backward signal shrinks in the opposite direction, their product is constant, but tiny. Every layer receives a gradient, and a vanishingly small one: for SGD this is a network that does not move, and the output of the network is $\approx0$ for every input, so that it cannot even leave the initial loss $\ln10$.
#
# :::{admonition} Pitfall: the default initialization is not neutral
# :class: warning
# `nn.Linear` is initialized for *shallow* networks. In a network with ten or more ReLU layers, request `nn.init.kaiming_normal_(w, nonlinearity="relu")` (He) and `nn.init.xavier_normal_(w)` (Glorot) for tanh. The initial loss is a quick test: for a classifier with $K$ classes it must be close to $\ln K$ (Section 15.8); a value much larger signals an exploding initialization, and a value of $\ln K$ that does not decrease for hundreds of steps signals a vanishing one.
# :::
#
# The two remedies of this section act on the initial point only. Normalization layers and skip connections (Section 15.6) act on the architecture and keep the signal in range during the whole training.

# %% [markdown]
# ## 15.4 Optimizers and learning-rate schedules
#
# ### 15.4.1 The update rules
#
# Let $\mathbf{g}_t=\nabla_\theta J_t(\theta_{t-1})$ be the gradient of the loss of the mini-batch at step $t$ and $\eta_t$ the learning rate. Plain **SGD** is $\theta_t=\theta_{t-1}-\eta_t\mathbf{g}_t$ (Section 7.6). The variants below keep a state, a moving average of gradients or of their squares.
#
# * **Momentum** (the heavy ball of Polyak, Section 7.5): $\mathbf{u}_t=\mu\mathbf{u}_{t-1}+\mathbf{g}_t$, $\ \theta_t=\theta_{t-1}-\eta\,\mathbf{u}_t$. With $\mu=0.9$ the step is the sum of the last $\approx10$ gradients: directions in which the gradient keeps its sign are accelerated, and directions in which it alternates (the narrow walls of a ravine) cancel. *Nesterov* momentum evaluates the gradient at the look-ahead point $\theta_{t-1}-\eta\mu\mathbf{u}_{t-1}$.
# * **RMSprop**: $\mathbf{s}_t=\rho\mathbf{s}_{t-1}+(1-\rho)\,\mathbf{g}_t^{2}$, $\ \theta_t=\theta_{t-1}-\eta\,\mathbf{g}_t/(\sqrt{\mathbf{s}_t}+\varepsilon)$, with all the operations entrywise. Each coordinate is divided by the running root mean square of its own gradient, a diagonal preconditioner that is a cheap, adaptive replacement of the curvature correction of Newton's method (Sections 7.4 and 7.8).
# * **Adam** (Kingma and Ba 2015) combines the two, with bias-corrected averages:
# $$
# \mathbf{m}_t=\beta_1\mathbf{m}_{t-1}+(1-\beta_1)\mathbf{g}_t,\quad \mathbf{v}_t=\beta_2\mathbf{v}_{t-1}+(1-\beta_2)\mathbf{g}_t^2,\quad \theta_t=\theta_{t-1}-\eta\,\frac{\mathbf{m}_t/(1-\beta_1^t)}{\sqrt{\mathbf{v}_t/(1-\beta_2^t)}+\varepsilon},\tag{15.6}
# $$
# with the defaults $\beta_1=0.9$, $\beta_2=0.999$, $\varepsilon=10^{-8}$. The division by $1-\beta^t$ corrects the bias of the averages initialized at zero.
#
# :::{admonition} Proposition 15.4 (the first step of Adam)
# :class: tip
# At $t=1$, whatever the gradient $\mathbf{g}_1$, the update of Adam is
# $$
# \theta_1-\theta_0=-\eta\,\frac{\mathbf{g}_1}{|\mathbf{g}_1|+\varepsilon}\quad\text{(entrywise)},\qquad\text{so that }\ |\theta_{1,j}-\theta_{0,j}|\le\eta\ \text{ and }\ \to\eta\ \text{ if }|g_{1,j}|\gg\varepsilon.
# $$
# Adam starts with a step of $\pm\eta$ in every coordinate, however small or large the gradient.
# :::
#
# *Proof.* At $t=1$, $\mathbf{m}_1=(1-\beta_1)\mathbf{g}_1$ and $\mathbf{v}_1=(1-\beta_2)\mathbf{g}_1^2$; after the bias correction $\hat{\mathbf{m}}_1=\mathbf{g}_1$ and $\hat{\mathbf{v}}_1=\mathbf{g}_1^2$, and the update is $\eta\,\mathbf{g}_1/(|\mathbf{g}_1|+\varepsilon)$. $\square$
#
# The proposition explains an observation of Chapter 14: Adam is almost insensitive to the *scale* of the gradient (a rescaled loss, or inputs multiplied by a constant, change $\mathbf{g}$ but not the step), whereas SGD is not. Its price is that the step does not shrink when the gradient is small: near a minimum with noisy gradients Adam keeps moving by $\approx\eta$ unless the learning rate is lowered by a schedule. The next cell checks the proposition numerically for gradients that differ by thirteen orders of magnitude.

# %%
def adam_step(theta, g, state, lr=1e-3, b1=0.9, b2=0.999, eps=1e-8, wd=0.0, l2=0.0):
    """One step of Adam (15.6). l2 adds l2*theta to the gradient (coupled); wd shrinks the weights after the step (decoupled, AdamW)."""
    g = g + l2 * theta
    state["t"] += 1
    state["m"] = b1 * state["m"] + (1 - b1) * g
    state["v"] = b2 * state["v"] + (1 - b2) * g * g
    mh, vh = state["m"] / (1 - b1 ** state["t"]), state["v"] / (1 - b2 ** state["t"])
    return theta - lr * mh / (np.sqrt(vh) + eps) - lr * wd * theta


g1 = np.array([1e-4, 3.0, -1e3, 1e-10])
st = {"t": 0, "m": np.zeros(4), "v": np.zeros(4)}
step1 = adam_step(np.zeros(4), g1, st, lr=0.01) / 0.01
print(pd.DataFrame({"gradient": g1, "first step / lr": step1, "-g/(|g|+eps)": -g1 / (np.abs(g1) + 1e-8)}).to_string(index=False, float_format=lambda v: f"{v:.8g}"))

# %% [markdown]
# ### 15.4.2 Conditioning: why momentum helps
#
# Chapter 7 showed that on a quadratic loss whose Hessian $\mathbf{H}$ has the extreme eigenvalues $\mu$ and $L$ and the condition number $\kappa=L/\mu$, gradient descent with the best constant step needs about $\frac\kappa2\ln\frac1\epsilon$ iterations to reduce the error by $\epsilon$ (Theorem 7.3), and that the heavy ball with $\eta=4/(\sqrt L+\sqrt\mu)^2$ and $\beta=\big(\frac{\sqrt\kappa-1}{\sqrt\kappa+1}\big)^2$ needs about $\frac{\sqrt\kappa}2\ln\frac1\epsilon$ (Theorem 7.8): the conditioning enters as $\kappa$ for one method and as $\sqrt\kappa$ for the other. The losses of this chapter live on the same kind of landscape. For a linear layer the curvature with respect to its weights contains the second-moment matrix of its inputs, $\mathbf{X}^\top\mathbf{X}/n$, whose eigenvalues are the squared singular values of the data (Chapter 13): the scale of an input multiplies the curvature in its direction, which is the effect measured in Section 14.10. The cell isolates it on the real Hessian of the Diabetes least-squares problem ($442$ patients and $10$ features, so that $\kappa=470$; Chapter 7 used the training split, $\kappa=418$) and on the same data with the first feature multiplied by $3$ and by $10$, which is what happens when a variable is measured in different units.

# %%
Xdb = load_diabetes().data


def steps_to_tol(ev, method, tol=1e-6, maxit=2_000_000):
    """Iterations needed to reduce the norm of the error by tol on a quadratic with Hessian eigenvalues ev (GD with the best step, or heavy ball with the best parameters)."""
    mu, L = ev.min(), ev.max()
    k = L / mu
    e, u = np.ones(len(ev)), np.zeros(len(ev))
    lr = 2 / (L + mu) if method == "GD" else 4 / (np.sqrt(L) + np.sqrt(mu)) ** 2
    b = ((np.sqrt(k) - 1) / (np.sqrt(k) + 1)) ** 2
    for it in range(1, maxit):
        if method == "GD":
            e = e - lr * ev * e
        else:
            u = b * u + ev * e
            e = e - lr * u
        if np.linalg.norm(e) < tol * np.sqrt(len(ev)):
            return it
    return np.nan


rows = []
for s in (1, 3, 10):
    Xs = Xdb.copy(); Xs[:, 0] *= s
    ev = np.linalg.eigvalsh(Xs.T @ Xs / len(Xs))
    kap = ev.max() / ev.min()
    rows.append({"scale of feature 1": s, "condition number kappa": kap, "GD: steps": steps_to_tol(ev, "GD"), "GD: (kappa/2) ln(1e6)": kap / 2 * np.log(1e6),
                 "heavy ball: steps": steps_to_tol(ev, "HB"), "heavy ball: (sqrt(kappa)/2) ln(1e6)": np.sqrt(kap) / 2 * np.log(1e6)})
print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:.4g}"))

# %% [markdown]
# The work of gradient descent grows like $\kappa$ and that of the heavy ball like $\sqrt\kappa$. Multiplying one column by $10$ multiplies $\kappa$ by $25$ (from $470$ to $11{,}740$); gradient descent then needs $25$ times more steps ($3059$ against $76{,}386$), the heavy ball $5.5$ times more ($202$ against $1103$), and the ratios track $\kappa$ and $\sqrt\kappa$ across the three rows. The measured counts are within a few percent of $\frac\kappa2\ln\frac1\epsilon$ for gradient descent and about $30$ to $50$ percent above $\frac{\sqrt\kappa}2\ln\frac1\epsilon$ for the heavy ball, whose rate is asymptotic (Theorem 7.8 carries a factor $k+1$). Momentum therefore reduces the price of a bad scale from $\kappa$ to $\sqrt\kappa$ but does not remove it: the first remedy remains to standardize the inputs (Sections 7.4 and 14.10), and the adaptive methods of Section 15.4.1 attack the same problem with a diagonal rescaling of the coordinates.
#
# ### 15.4.3 Optimizers on a non-convex valley
#
# Chapter 7 compared the methods on convex losses. The loss of a network is not convex, and the simplest model of its most common difficulty, a long curved narrow valley whose floor is almost flat, is the **Rosenbrock function** $f(x,y)=(1-x)^2+100\,(y-x^2)^2$, with the minimum $f=0$ at $(1,1)$ at the bottom of a parabolic valley. We start from $(-1.5,1.5)$ and give each method $3000$ steps and a grid of learning rates; the table reports the best learning rate of the grid for each method and the loss reached. This is one two-dimensional problem and a comparison of tuned *step sizes*, not a ranking of optimizers for networks (Section 15.4.7 compares them on a network).

# %%
def rosen(p):
    return (1 - p[0]) ** 2 + 100 * (p[1] - p[0] ** 2) ** 2


def rosen_grad(p):
    return np.array([-2 * (1 - p[0]) - 400 * p[0] * (p[1] - p[0] ** 2), 200 * (p[1] - p[0] ** 2)])


def run_rosen(method, lr, steps=3000, mu=0.9):
    p, u, s, m = np.array([-1.5, 1.5]), np.zeros(2), np.zeros(2), np.zeros(2)
    traj = [p.copy()]
    for t in range(1, steps + 1):
        if method == "SGD":
            p = p - lr * rosen_grad(p)
        elif method == "momentum":
            u = mu * u + rosen_grad(p); p = p - lr * u
        elif method == "Nesterov":
            u = mu * u + rosen_grad(p - lr * mu * u); p = p - lr * u
        elif method == "RMSprop":
            g = rosen_grad(p); s = 0.99 * s + 0.01 * g * g; p = p - lr * g / (np.sqrt(s) + 1e-8)
        elif method == "Adam":
            g = rosen_grad(p); m = 0.9 * m + 0.1 * g; s = 0.999 * s + 0.001 * g * g
            p = p - lr * (m / (1 - 0.9 ** t)) / (np.sqrt(s / (1 - 0.999 ** t)) + 1e-8)
        if not np.all(np.isfinite(p)) or np.abs(p).max() > 1e6:
            return None
        traj.append(p.copy())
    return np.array(traj)


GRID = {"SGD": [3e-4, 5e-4, 1e-3, 2e-3, 3e-3, 4e-3], "momentum": [1e-4, 2e-4, 5e-4, 1e-3, 2e-3, 3e-3, 4e-3], "Nesterov": [1e-4, 2e-4, 5e-4, 1e-3, 2e-3, 3e-3, 4e-3],
        "RMSprop": [1e-3, 3e-3, 1e-2, 3e-2, 1e-1], "Adam": [3e-3, 1e-2, 3e-2, 1e-1, 3e-1]}
best_rosen, rows = {}, []
for meth, lrs in GRID.items():
    res = [(lr, run_rosen(meth, lr)) for lr in lrs]
    ok = [(rosen(tr[-1]), lr, tr) for lr, tr in res if tr is not None]
    f, lr, tr = min(ok, key=lambda r: r[0])
    best_rosen[meth] = tr
    first = next((i for i, q in enumerate(tr) if rosen(q) < 1e-3), None)
    rows.append({"method": meth, "best lr in the grid": lr, "learning rates that diverge": sum(tr_ is None for _, tr_ in res), "f after 3000 steps": f, "first step with f < 1e-3": first if first is not None else "never"})
print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:.3g}"))


def figure_15_2():
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    xs, ys = np.meshgrid(np.linspace(-2, 2, 300), np.linspace(-0.5, 2.5, 300))
    axes[0].contour(xs, ys, (1 - xs) ** 2 + 100 * (ys - xs ** 2) ** 2, levels=np.logspace(-1, 3.3, 12), colors="0.75", linewidths=0.8)
    style = {"SGD": (BLUE, "-", "o"), "momentum": (ORANGE, "--", "s"), "Nesterov": (GREEN, "-.", "^"), "RMSprop": (VERMILION, ":", "D"), "Adam": (PURPLE, "-", "v")}
    for meth, (col, ls, mk) in style.items():
        tr = best_rosen[meth]
        axes[0].plot(tr[::4, 0], tr[::4, 1], color=col, ls=ls, marker=mk, ms=3.5, lw=1.4, markevery=25, label=meth)
        axes[1].semilogy(np.arange(len(tr)), [rosen(q) + 1e-16 for q in tr], color=col, ls=ls, lw=1.8, label=meth)
    axes[0].plot([1], [1], marker="*", color="k", ms=11, ls="none"); axes[0].plot([-1.5], [1.5], marker="X", color="k", ms=8, ls="none")
    axes[0].set_xlabel("$x$"); axes[0].set_ylabel("$y$"); axes[0].set_title("(a) paths (every 4th step)"); axes[0].legend(frameon=False, fontsize=9, loc="lower right")
    axes[1].set_xlabel("step"); axes[1].set_ylabel("$f(x,y)$"); axes[1].set_title("(b) loss, best learning rate of each method"); axes[1].set_ylim(1e-16, 1e3)
    plt.tight_layout(); plt.show()


figure_15_2()

# %% [markdown]
# Reading the table and Figure 15.2. Every method reaches the valley within a few hundred steps; the difference is in what happens along it. Gradient descent and RMSprop have not reached $f<10^{-3}$ after $3000$ steps at their best learning rate of the grid, while the heavy ball ($f=4\times10^{-24}$ at the best rate, $f<10^{-3}$ after $310$ steps) and Adam ($10^{-20}$, after $1076$ steps) converge to the rounding error, and Nesterov's method is in between ($1.5\times10^{-12}$, after $559$ steps). The price of the momentum methods is a narrow stable range: two of the seven learning rates tried for the heavy ball and three of the seven for Nesterov's method diverge, those just above the best one. RMSprop with a fixed learning rate stays at $f\approx3\times10^{-3}$: its step is normalized by the running root mean square of the gradient, so it does not shrink as the gradient does (Proposition 15.4 is the first instance of this), whereas Adam, whose second-moment average has the long memory $\beta_2=0.999$, keeps in the denominator the large gradients of the descent into the valley, and its steps do shrink near the minimum. The comparison is of step sizes tuned *with hindsight* on one deterministic function, as in Section 7.8; it says that the optimizers are different, not which one to prefer.
#
# ### 15.4.4 Weight decay, coupled and decoupled
#
# Exercise 14.7 added the penalty $\tfrac\lambda2\lVert\theta\rVert^2$ to the loss through the `weight_decay` argument of Adam: its gradient $\lambda\theta$ is added to $\mathbf{g}_t$ (**coupled**, or $\ell_2$ regularization). For SGD this is the same thing as shrinking the weights, $\theta_t=(1-\eta\lambda)\theta_{t-1}-\eta\mathbf{g}_t$ (**decoupled**, or weight decay with coefficient $\mathrm{wd}=\lambda$). With an adaptive method the two differ, and the difference is the reason for **AdamW** (Loshchilov and Hutter 2019).
#
# :::{admonition} Proposition 15.5 (coupled decay is rescaled by the adaptive step)
# :class: tip
# (a) For SGD, the update with the penalty gradient $\lambda\theta$ added to $\mathbf{g}$ and the update $\theta\leftarrow(1-\eta\lambda)\theta-\eta\mathbf{g}$ are identical.
# (b) For Adam with the penalty gradient added to $\mathbf{g}$, a coordinate whose loss gradient is negligible is shrunk at each step by $\eta\lambda\theta_j/(\sqrt{\hat v_j}+\varepsilon)$ with $\hat v_j\approx\lambda^2\theta_j^2$, i.e. by about $\eta\,\mathrm{sign}(\theta_j)$: the penalty is *normalized away*. A coordinate whose loss gradient has the root mean square $\sigma_j\gg\lambda|\theta_j|$ is shrunk by $\eta\lambda\theta_j/\sigma_j$: the larger the gradient of the loss, the *weaker* the decay. In AdamW the shrinkage $\eta\,\mathrm{wd}\,\theta_j$ is the same for all the coordinates, whatever their gradients.
# :::
#
# *Proof.* (a) is the expansion of the product. (b): in (15.6) the gradient is replaced by $\mathbf{g}+\lambda\theta$ and the penalty term of $\hat{\mathbf{m}}$ is divided by $\sqrt{\hat{\mathbf{v}}}\approx\sqrt{\sigma_j^2+\lambda^2\theta_j^2}$. $\square$
#
# The experiment below uses two weights that start at $1$, with loss gradients that alternate in sign (mean zero) with amplitudes $0.01$ and $10$, so that the loss exerts no net force on either. After $3000$ steps with $\eta=10^{-3}$ and a penalty $0.1$:

# %%
rows = []
for mode in ["coupled (L2 penalty 0.1 in the gradient)", "decoupled (AdamW, wd = 0.1)"]:
    th, st, amp = np.array([1.0, 1.0]), {"t": 0, "m": np.zeros(2), "v": np.zeros(2)}, np.array([0.01, 10.0])
    for t in range(3000):
        th = adam_step(th, amp * (-1) ** t, st, lr=1e-3, l2=0.1 if mode.startswith("coupled") else 0.0, wd=0.0 if mode.startswith("coupled") else 0.1)
    rows.append({"weight decay": mode, "weight with gradient amplitude 0.01": th[0], "weight with gradient amplitude 10": th[1]})
print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:.4f}"))
print("exp(-lr * wd * steps) =", f"{np.exp(-1e-3 * 0.1 * 3000):.4f}")

# the identity of Proposition 15.5(a) for SGD
th_a, th_b = np.array([1.0, -2.0]), np.array([1.0, -2.0])
for t in range(100):
    gt = np.array([0.3, 0.1]) * np.cos(t)
    th_a = th_a - 0.1 * (gt + 0.05 * th_a)
    th_b = (1 - 0.1 * 0.05) * th_b - 0.1 * gt
print("SGD, penalty in the gradient vs shrinkage of the weights: largest difference", f"{np.abs(th_a - th_b).max():.1e}")

# %% [markdown]
# For SGD the two forms agree to rounding ($1.6\times10^{-15}$). For Adam they do not. With the penalty in the gradient, the weight whose loss gradient is small (amplitude $0.01$) is shrunk to $0.0004$ in $3000$ steps, while the weight with large gradients (amplitude $10$) barely moves ($0.9688$): the penalty is divided by the same $\sqrt{\hat v}$ as the rest of the gradient, so that it is *strong where the loss is quiet and weak where the loss is loud*. With the decoupled decay both weights are multiplied by the same factor at every step and end at $0.7395$, close to $e^{-\eta\,\mathrm{wd}\,T}=0.7408$ and, above all, *equal* to each other. This is why the `weight_decay` of `torch.optim.Adam` used in Exercise 14.7 is not a ridge penalty, and why `torch.optim.AdamW` should be used when a decay is wanted; its decay is multiplied by the learning rate, so that a learning-rate schedule schedules the decay as well.

# %% [markdown]
# ### 15.4.5 Learning-rate schedules
#
# A constant learning rate is a compromise between a large rate, which is fast at the beginning, and a small one, which is necessary to settle in a minimum when the gradient is noisy. A **schedule** $\eta_t$ resolves it in time. The common ones, for $T$ steps:
#
# * **step decay**: $\eta_t=\eta_0\,\gamma^{\lfloor t/s\rfloor}$ (typically $\gamma=0.1$ every $s=T/3$ steps);
# * **cosine annealing**: $\eta_t=\eta_{\min}+\tfrac12(\eta_0-\eta_{\min})\big(1+\cos(\pi t/T)\big)$ (Loshchilov and Hutter 2017);
# * **linear warm-up** for the first $T_w$ steps, $\eta_t=\eta_0\,t/T_w$, followed by any of the above. Warm-up is useful when the first steps are dangerous: the statistics of Adam are estimated on a few gradients (the second moment is poor), and normalization layers or deep stacks are sensitive to a large first step.
#
# The shapes are drawn in Figure 15.3; their effect on the training of a network is measured in Exercise 15.8.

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


def figure_15_3():
    T = 1000
    fig, ax = plt.subplots(figsize=(6.8, 4.0))
    for (kind, wu), col, ls, lab in [(("constant", 0), BLUE, "-", "constant"), (("step", 0), ORANGE, "--", "step, $\\gamma=0.1$ every $T/3$"),
                                     (("cosine", 0), GREEN, "-.", "cosine"), (("cosine", 100), VERMILION, ":", "warm-up $T/10$ + cosine")]:
        ax.plot(np.arange(T), schedule(kind, T, warmup=wu), color=col, ls=ls, lw=2.0, label=lab)
    ax.set_xlabel("step $t$ ($T=1000$)"); ax.set_ylabel("$\\eta_t/\\eta_0$"); ax.set_title("Learning-rate schedules"); ax.legend(frameon=False, fontsize=9)
    plt.tight_layout(); plt.show()


figure_15_3()

# %% [markdown]
# ### 15.4.6 A training loop for the experiments of this chapter
#
# The experiments that follow compare many configurations, so they share one training function. It follows the protocol of Chapter 14 and is written so that it runs on any device: the model and the data are moved to the device once, the mini-batches are drawn by a seeded permutation (the same sampling as a `DataLoader` with `shuffle=True`, without the overhead of collating small tensors, which matters on a GPU), the epoch with the smallest validation loss is selected, and the test set is evaluated **once**, with the selected weights. The function returns the history of the three curves and the final numbers. All the experiments of Sections 15.4 to 15.8 call it with the CPU, so that they can be reproduced exactly (up to the last digits) on any machine; Section 15.9 repeats one of them on the GPU.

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


# a first check of the loop: the 64-64-10 network of Chapter 14, Adam 1e-3, five seeds
t0 = time.perf_counter()
res0 = run_seeds(lambda s: (lambda m: (m, torch.optim.Adam(m.parameters(), lr=1e-3)))(make_mlp([64, 64, 10], seed=s)), epochs=100)
sm = summarize(res0)
print(f"64-64-10, Adam 1e-3, 100 epochs, 5 seeds: validation accuracy {sm['val_acc'][0]:.4f}+-{sm['val_acc'][1]:.4f}, test accuracy {sm['test_acc'][0]:.4f}+-{sm['test_acc'][1]:.4f}, "
      f"selected epoch {sm['best_epoch'][0]:.0f}+-{sm['best_epoch'][1]:.0f}, final training loss {sm['final_train_loss'][0]:.4f}  [{time.perf_counter() - t0:.1f}s on the CPU]")

# %% [markdown]
# The five-seed average agrees with the single run of Chapter 14 (test accuracy $0.9742\pm0.0011$ against $0.9756$ for one seed). The selected epoch, $97\pm3$ of $100$, says that the validation loss was still decreasing at the end of the budget with the training loss at $0.014$: the number of epochs is part of the protocol, and the experiments below that need more of them say so.
#
# ### 15.4.7 How sensitive is each optimizer to its learning rate?
#
# The learning rate is the hyperparameter that matters most. We train the $64$–$128$–$64$–$10$ ReLU network (He initialization) for $60$ epochs with each optimizer on a logarithmic grid of learning rates, three seeds per point, and record the best validation loss reached during training. The curves in Figure 15.4 show how wide the "good" interval of each optimizer is. Plain SGD uses batches of $32$ and no momentum; "SGD+momentum" uses $\mu=0.9$; AdamW uses a decay of $0.01$.

# %%
LRS = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1]
OPTS = {"SGD": lambda p, lr: torch.optim.SGD(p, lr=lr), "SGD+momentum": lambda p, lr: torch.optim.SGD(p, lr=lr, momentum=0.9),
        "RMSprop": lambda p, lr: torch.optim.RMSprop(p, lr=lr), "Adam": lambda p, lr: torch.optim.Adam(p, lr=lr), "AdamW": lambda p, lr: torch.optim.AdamW(p, lr=lr, weight_decay=0.01)}
t0 = time.perf_counter()
sens = {}
for name, mk in OPTS.items():
    for lr in LRS:
        res = run_seeds(lambda s: (lambda m: (m, mk(m.parameters(), lr)))(make_mlp([64, 128, 64, 10], init="he", seed=s)), seeds=(0, 1, 2), epochs=60)
        sens[(name, lr)] = (np.mean([r["val_loss"] for r in res]), np.mean([r["val_acc"] for r in res]), np.mean([r["test_acc"] for r in res]), any(not np.isfinite(r["final_train_loss"]) for r in res))
tab = pd.DataFrame({name: [sens[(name, lr)][0] for lr in LRS] for name in OPTS}, index=pd.Index(LRS, name="learning rate"))
print("best validation loss (mean of 3 seeds); inf = training diverged")
print(tab.to_string(float_format=lambda v: f"{v:.3f}"))
best_lr = {name: min(LRS, key=lambda lr: sens[(name, lr)][0]) for name in OPTS}
print(pd.DataFrame({"best learning rate": best_lr, "validation loss": {n: sens[(n, best_lr[n])][0] for n in OPTS}, "validation accuracy": {n: sens[(n, best_lr[n])][1] for n in OPTS},
                    "test accuracy": {n: sens[(n, best_lr[n])][2] for n in OPTS}, "learning rates within 2x of the best loss": {n: sum(sens[(n, lr)][0] <= 2 * sens[(n, best_lr[n])][0] for lr in LRS) for n in OPTS}}).to_string(float_format=lambda v: f"{v:.4g}"))
print(f"[{time.perf_counter() - t0:.0f}s on the CPU]")


def figure_15_4():
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    style = {"SGD": (BLUE, "-", "o"), "SGD+momentum": (ORANGE, "--", "s"), "RMSprop": (VERMILION, ":", "D"), "Adam": (GREEN, "-.", "^"), "AdamW": (PURPLE, "-", "v")}
    for name, (col, ls, mk) in style.items():
        ax.semilogx(LRS, [min(sens[(name, lr)][0], 3.0) for lr in LRS], color=col, ls=ls, marker=mk, lw=1.8, ms=5, label=name)
    ax.set_xlabel("learning rate"); ax.set_ylabel("best validation loss (capped at 3)"); ax.set_title("Sensitivity to the learning rate, 64-128-64-10 network"); ax.legend(frameon=False, fontsize=9)
    plt.tight_layout(); plt.show()


figure_15_4()

# %% [markdown]
# Three facts stand out in Figure 15.4 and the table.
#
# * **The scale of the best learning rate depends on the method.** It is $10^{-3}$ for Adam and RMSprop, $10^{-2}$ for AdamW, $0.1$ for SGD with momentum and $0.3$, the largest value of the grid, for plain SGD, so that the best rate of SGD is not known (the loss is the same at $0.1$ and $0.3$). A learning rate cannot be moved from one optimizer to another: Proposition 15.4 says that for Adam $\eta$ is a length in parameter space, whereas for SGD it multiplies a gradient whose size depends on the loss and on the network.
# * **The adaptive methods are more forgiving.** RMSprop, Adam and AdamW have a validation loss of at most $0.19$ for every rate from $10^{-4}$ to $3\times10^{-2}$; the interval in which the loss is within a factor of two of the best contains five grid points for each of them, against four for SGD with momentum and three for SGD. At $10^{-4}$ and $60$ epochs SGD has hardly left the initial loss ($2.23$, against $\ln10=2.30$) and SGD with momentum is at $1.26$: not a failure of the method, a budget too short for a step that small.
# * **The top of the range is where they fail.** At $0.3$ the adaptive methods are above $1.7$ and SGD with momentum is at $0.81$; at $0.1$ RMSprop is already at $1.34$.
#
# When each method has been tuned, the best validation losses are all between $0.073$ and $0.090$, the validation accuracies between $0.973$ and $0.979$ and the test accuracies between $0.972$ and $0.984$, a spread of about five of the $450$ test images, with three seeds per point. The experiment does not rank the optimizers; it measures the effort of tuning them. For Adam the default $10^{-3}$ of Chapter 14 was the best value of the grid, which explains why it is a good default.
#
# ## 15.5 Regularization
#
# The 64–64–10 network of Chapter 14 reached a training loss near $10^{-2}$ while its validation loss stopped at $0.09$: it fitted the training set and then kept fitting its noise. Regularization is any change of the training procedure that reduces the gap between the two without reducing the training fit more than it must. Three mechanisms are in standard use: a penalty on the weights (weight decay, Section 15.4.4), random perturbation of the activations during training (**dropout**), and stopping the optimization before it has converged (**early stopping**, Section 7.7.2 for the linear case).
#
# ### 15.5.1 Dropout
#
# During training, **dropout** multiplies each activation by an independent Bernoulli variable that equals $0$ with probability $p$ and $1/(1-p)$ otherwise (the "inverted" form, in which the factor $1/(1-p)$ keeps the mean unchanged, so that the network at test time is used with no change at all). It was introduced by Srivastava et al. (2014) as a way of preventing units from co-adapting. For a linear model it has an exact interpretation.
#
# :::{admonition} Proposition 15.6 (dropout on a linear model is a ridge penalty)
# :class: tip
# Let $\hat y=\sum_jw_jx_j\xi_j$ with independent $\xi_j$, $\mathbb{E}\,\xi_j=1$ and $\mathrm{Var}\,\xi_j=p/(1-p)$ (inverted dropout on the inputs). Then for squared error
# $$
# \mathbb{E}_\xi\,(y-\hat y)^2=(y-\mathbf{w}^\top\mathbf{x})^2+\frac{p}{1-p}\sum_jw_j^2x_j^2 .\tag{15.7}
# $$
# Summed over a data set, dropout is the least-squares loss plus a ridge penalty $\frac{p}{1-p}\sum_jw_j^2\sum_ix_{ij}^2$ whose weight on each coefficient is *proportional to the energy of its own feature*, a ridge applied to the standardized features.
# :::
#
# *Proof.* The bias–variance decomposition of $\hat y$ around $y$: the mean of $\hat y$ is $\mathbf{w}^\top\mathbf{x}$ and its variance is $\sum_jw_j^2x_j^2\mathrm{Var}\,\xi_j$. $\square$
#
# The next cell verifies (15.7) in two ways: by enumerating all the $2^6$ masks of a model with six inputs (exact) and by Monte Carlo sampling.

# %%
rng = np.random.default_rng(3)
w6, x6, y6, p_drop = rng.normal(size=6), rng.normal(size=6), 0.7, 0.3
exact = 0.0
for mask in range(2 ** 6):
    keep = np.array([(mask >> j) & 1 for j in range(6)])
    prob = np.prod(np.where(keep == 1, 1 - p_drop, p_drop))
    exact += prob * (y6 - np.sum(w6 * x6 * keep / (1 - p_drop))) ** 2
formula = (y6 - w6 @ x6) ** 2 + p_drop / (1 - p_drop) * np.sum(w6 ** 2 * x6 ** 2)
xi = (rng.random((400_000, 6)) > p_drop) / (1 - p_drop)
mc = np.mean((y6 - (w6 * x6 * xi).sum(1)) ** 2)
print(f"E over all 64 masks {exact:.6f} | formula (15.7) {formula:.6f} | difference {abs(exact - formula):.1e} | Monte Carlo (400000 masks) {mc:.4f}")

# %% [markdown]
# For a network the identity is only approximate (the nonlinearities break it), but the picture survives: dropout penalizes the dependence of the output on any small group of units, which pushes the network to spread the information across many of them. A second reading is as **model averaging**: a network with $n$ droppable units contains $2^n$ sub-networks that share their weights, and the rescaled network at test time approximates the geometric mean of their predictions (Section 11.6.1 computed the variance of an average of predictors).
#
# ### 15.5.2 Comparing regularizers on an overparameterized network
#
# The $64$–$256$–$256$–$10$ network has $85{,}002$ parameters for $1077$ training images. We train it with AdamW ($10^{-3}$, $120$ epochs, five seeds) under different regularization, always with the epoch selected by the validation loss, and compare: no regularization; weight decay $\mathrm{wd}\in\{0.01,0.1,1\}$ (AdamW, decoupled); coupled $\ell_2$ with penalty $10^{-3}$ in the gradient of Adam, to compare with AdamW; an $\ell_1$ penalty on the weights ($10^{-5}$, Section 10.5); dropout $p\in\{0.2,0.5\}$; and dropout $0.2$ with weight decay $0.1$. The first row is also the early-stopping baseline: the regularizing effect of choosing an early epoch is measured by the difference between the "selected epoch" and the "last epoch" columns.

# %%
REG = [("none", dict()), ("weight decay 0.01", dict(wd=0.01)), ("weight decay 0.1", dict(wd=0.1)), ("weight decay 1", dict(wd=1.0)),
       ("coupled L2 1e-3 (Adam)", dict(l2=1e-3)), ("L1 1e-5", dict(l1=1e-5)), ("dropout 0.2", dict(p=0.2)), ("dropout 0.5", dict(p=0.5)), ("dropout 0.2 + wd 0.1", dict(p=0.2, wd=0.1))]


def build_reg(s, wd=0.0, l2=0.0, p=0.0):
    m = make_mlp([64, 256, 256, 10], init="he", dropout=p, seed=s)
    return m, (torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=wd) if l2 == 0 else torch.optim.Adam(m.parameters(), lr=1e-3, weight_decay=l2))


def run_reg(**kw):
    out = []
    for s in range(5):
        a = {k: v for k, v in kw.items() if k != "l1"}
        m, opt = build_reg(s, **a)
        r = fit(m, opt, epochs=120, seed=s, l1=kw.get("l1", 0.0), keep_best=True)
        r["last_val_loss"], r["last_val_acc"] = r["hist"]["val_loss"][-1], r["hist"]["val_acc"][-1]
        r["model"] = m
        r["ece"] = ece(m, *DATA["test"])
        out.append(r)
    return out


t0 = time.perf_counter()
n_params = sum(p.numel() for p in make_mlp([64, 256, 256, 10]).parameters())
reg_res = {name: run_reg(**kw) for name, kw in REG}
rows = []
for name, res in reg_res.items():
    rows.append({"regularization": name, "train loss, last epoch": np.mean([r["final_train_loss"] for r in res]), "val loss, selected": np.mean([r["val_loss"] for r in res]),
                 "val loss, last epoch": np.mean([r["last_val_loss"] for r in res]), "selected epoch": np.mean([r["best_epoch"] for r in res]),
                 "test accuracy": np.mean([r["test_acc"] for r in res]), "sd": np.std([r["test_acc"] for r in res]), "test NLL": np.mean([r["test_loss"] for r in res]), "ECE": np.mean([r["ece"] for r in res])})
print(f"parameters: {n_params}")
print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:.4f}"))
print(f"[{time.perf_counter() - t0:.0f}s on the CPU]")

# %% [markdown]
# The test accuracies of the nine rows lie between $0.980$ and $0.985$ with a standard deviation of $0.002$ to $0.003$ over five seeds, and one test image is $0.0022$: the test accuracy does not discriminate between the regularizers on this problem. The validation loss at the selected epoch, a smoother measure, does, and the table says four things.
#
# * **Early stopping is the cheapest regularizer, and it is in every row.** Without any other regularization the validation loss is $0.060$ at the selected epoch (the $18$th) and $0.080$ at the last one: choosing the epoch gains $0.020$, more than weight decay $0.01$ or $0.1$ do. The training loss of the unregularized network is $0.0000$ at epoch $120$: it has interpolated the training set.
# * **Weight decay of $0.01$ and $0.1$ in AdamW does almost nothing here**, because the shrinkage per step is $\eta\,\mathrm{wd}=10^{-5}$ and $10^{-4}$; it takes $\mathrm{wd}=1$ to change the training (a training loss of $0.016$ at the last epoch, a selected epoch of $114$ of $120$, which means that the validation loss was still falling when the budget ended). The coupled $\ell_2$ penalty of Adam ($10^{-3}$) is a different regularizer, not a weaker or stronger one: it also delays the selected epoch to $86$ and leaves a training loss of $0.011$, and, by Proposition 15.5, it acts hardest on the weights that the loss moves least.
# * **Dropout is the only regularizer with a clear effect on the validation loss:** $0.045$ for $p=0.2$ and $p=0.5$ against $0.060$, and $0.041$ together with a weight decay of $0.1$. The test loss moves in the same direction ($0.070$ without, $0.064$ to $0.067$ with dropout, $0.0635$ for the combination), by smaller amounts. Regularization postpones the overfitting: the selected epoch moves from $18$ to between $81$ and $87$. With $p=0.2$ the validation loss at the last epoch ($0.105$) is *worse* than without any regularization ($0.080$): a weak dropout delays the overfitting but does not prevent it, while $p=0.5$ ends at $0.069$.
# * **The calibration error (ECE, the weighted mean over ten confidence bins of $|$accuracy $-$ confidence$|$, Section 11.10) is $0.008$ to $0.015$ in every row.** With $450$ test images the sampling error of such a number is of the same order as the differences between the rows, and we make no ranking. All the networks are selected at the epoch of the smallest validation loss, which is a cross-entropy and therefore rewards calibrated probabilities; Exercise 15.9 removes the selection and shows how overconfident the last epoch is.
#
# The one result that is not in doubt is the first: for this network, on this data set, the choice of the epoch and some dropout matter more than the choice among the other regularizers.
#
# ### 15.5.3 Weight decay versus an $\ell_1$ penalty, and pruning
#
# Chapter 10 showed that the $\ell_1$ penalty produces exact zeros in a linear model (Section 10.5), whereas the $\ell_2$ penalty only shrinks, and that the subgradient method does not give exact zeros (Section 10.6.1). For the network trained with Adam the $\ell_1$ gradient $\lambda\,\mathrm{sign}(w)$ is normalized by $\sqrt{\hat v}$ like any other gradient (Proposition 15.5), and the weights oscillate around zero instead of reaching it: the trained weights have a tiny absolute value, not zero. Sparsity is then obtained *after* training by **magnitude pruning**: the fraction $q$ of weights of smallest absolute value is set to zero. The cell prunes (globally, without retraining) the networks of the previous cell and measures the test accuracy as a function of $q$.

# %%
def prune_global(model, q):
    """Set to zero the fraction q of the weights (matrices only) with the smallest absolute value, over all layers; returns a pruned copy."""
    pm = copy.deepcopy(model)
    W = [p for n, p in pm.named_parameters() if p.dim() == 2]
    thr = torch.quantile(torch.cat([p.detach().abs().flatten() for p in W]), q) if q > 0 else -1.0
    with torch.no_grad():
        for p in W:
            p.mul_((p.abs() > thr).float())
    return pm


QS = [0.0, 0.5, 0.8, 0.9, 0.95, 0.98]
prune_rows = []
for name in ["none", "weight decay 1", "L1 1e-5", "dropout 0.5"]:
    row = {"trained with": name}
    for q in QS:
        row[f"q={q}"] = np.mean([evaluate(prune_global(r["model"], q), *DATA["test"])[1] for r in reg_res[name]])
    prune_rows.append(row)
print("test accuracy after pruning a fraction q of the weights (no retraining)")
print(pd.DataFrame(prune_rows).to_string(index=False, float_format=lambda v: f"{v:.4f}"))

# %% [markdown]
# The network trained with the $\ell_1$ penalty is by far the easiest to prune: it keeps $0.969$ of accuracy with $80\%$ of the weights removed and $0.934$ with $90\%$ removed, against $0.901$ and $0.547$ for the network without regularization, $0.898$ and $0.645$ for weight decay $1$, and $0.962$ and $0.807$ for dropout $0.5$. All of them break down at $98\%$ (accuracies between $0.09$ and $0.19$, close to chance). Chapter 10's picture holds: the $\ell_1$ penalty concentrates the weights near zero where the $\ell_2$ penalty only shrinks them all, even if with Adam they do not reach zero exactly (Section 10.6.1 explains why), so that a threshold after training is needed. Half of the weights of the unregularized network ($q=0.5$, accuracy $0.977$) are nearly redundant. A pruned network is faster only if the library uses sparse kernels, and retraining after pruning, which we did not do, usually recovers part of the lost accuracy.

# %% [markdown]
# ## 15.6 Normalization and residual connections
#
# Sections 15.3–15.5 treated the symptoms of a deep network: a good initialization puts the signals in range at step $0$, and an adaptive optimizer rescales the steps. Two architectural devices keep the signals in range *throughout* the training, and together they made networks of hundreds of layers trainable.
#
# ### 15.6.1 Batch normalization
#
# **Batch normalization** (Ioffe and Szegedy 2015) normalizes the pre-activations of a layer *over the mini-batch*, feature by feature, and then restores a learnable scale and shift. For the batch $\mathbf{Z}\in\mathbb{R}^{m\times n}$ and the column $j$:
# $$
# \mu_j=\frac1m\sum_iZ_{ij},\quad \sigma_j^2=\frac1m\sum_i(Z_{ij}-\mu_j)^2,\quad \hat Z_{ij}=\frac{Z_{ij}-\mu_j}{\sqrt{\sigma_j^2+\varepsilon}},\quad Y_{ij}=\gamma_j\hat Z_{ij}+\beta_j,\tag{15.8}
# $$
# with $\varepsilon=10^{-5}$. At test time the batch statistics are replaced by running averages collected during training (`model.eval()`), so that the prediction for an example does not depend on the other examples. The output of every unit has, at the input of the activation, mean $\beta_j$ and standard deviation $\gamma_j$ whatever the scale of the weights below it: the forward signal cannot vanish or explode from layer to layer. **Layer normalization** (Ba et al. 2016) normalizes each *example* over its features instead, with no dependence on the batch, and is the standard choice for recurrent networks and transformers (Chapters 18 and 19).
#
# Because $\mu_j$ and $\sigma_j$ depend on every example of the batch, the backward pass of (15.8) is not the elementwise rule of Section 15.2:
#
# :::{admonition} Theorem 15.7 (backward pass of batch normalization)
# :class: tip
# Let $\mathbf{G}=\partial J/\partial\mathbf{Y}$. Then $\partial J/\partial\gamma_j=\sum_iG_{ij}\hat Z_{ij}$, $\ \partial J/\partial\beta_j=\sum_iG_{ij}$ and, with $\hat G_{ij}=\gamma_jG_{ij}$,
# $$
# \frac{\partial J}{\partial Z_{ij}}=\frac{1}{\sqrt{\sigma_j^2+\varepsilon}}\Big(\hat G_{ij}-\frac1m\sum_k\hat G_{kj}-\hat Z_{ij}\,\frac1m\sum_k\hat G_{kj}\hat Z_{kj}\Big).\tag{15.9}
# $$
# :::
#
# :::{admonition} Proof
# :class: dropdown
# Fix a column and drop the index $j$. Write $s=\sqrt{\sigma^2+\varepsilon}$. By the chain rule, $\partial J/\partial Z_i=\sum_k\hat G_k\,\partial\hat Z_k/\partial Z_i$. Now $\partial\hat Z_k/\partial Z_i=\frac1s\big(\delta_{ki}-\frac1m\big)-\frac{\hat Z_k}{s}\frac{\partial s}{\partial Z_i}\,$, and $\partial s/\partial Z_i=\frac{1}{2s}\partial\sigma^2/\partial Z_i=\frac{1}{2s}\cdot\frac2m(Z_i-\mu)=\frac{\hat Z_i}{m}$ (the term from $\partial\mu/\partial Z_i$ vanishes because $\sum_k(Z_k-\mu)=0$). Hence $\partial\hat Z_k/\partial Z_i=\frac1s\big(\delta_{ki}-\frac1m-\frac1m\hat Z_k\hat Z_i\big)$ and summing against $\hat G_k$ gives (15.9). $\square$
# :::
#
# The three terms of (15.9) have a meaning: the second removes from the incoming gradient its mean over the batch, the third removes its component along $\hat Z$. The gradient with respect to the pre-activations is therefore **orthogonal to the constant vector and to $\hat{\mathbf{Z}}$** in each column: the normalization cannot be influenced by the average level or the scale of the pre-activations, so the network does not try. The cell implements (15.9) and checks it by finite differences.

# %%
def bn_forward(Z, gamma, beta, eps=1e-5):
    mu, var = Z.mean(axis=0), Z.var(axis=0)
    Zh = (Z - mu) / np.sqrt(var + eps)
    return gamma * Zh + beta, (Zh, var)


def bn_backward(G, cache, gamma, eps=1e-5):
    Zh, var = cache
    Gh = G * gamma
    dZ = (Gh - Gh.mean(axis=0) - Zh * (Gh * Zh).mean(axis=0)) / np.sqrt(var + eps)
    return dZ, (G * Zh).sum(axis=0), G.sum(axis=0)


rng = np.random.default_rng(5)
Zb, gam, bet, C = rng.normal(size=(20, 5)) * 3 + 1, rng.normal(size=5) + 1, rng.normal(size=5), rng.normal(size=(20, 5))
loss_bn = lambda Z, g, b: np.sum(np.sin(bn_forward(Z, g, b)[0]) * C)
Y, cache = bn_forward(Zb, gam, bet)
dZ, dgam, dbet = bn_backward(np.cos(Y) * C, cache, gam)
num = np.zeros_like(Zb)
for i in np.ndindex(*Zb.shape):
    Zp, Zm = Zb.copy(), Zb.copy(); Zp[i] += 1e-6; Zm[i] -= 1e-6
    num[i] = (loss_bn(Zp, gam, bet) - loss_bn(Zm, gam, bet)) / 2e-6
numg = np.array([(loss_bn(Zb, gam + 1e-6 * np.eye(5)[j], bet) - loss_bn(Zb, gam - 1e-6 * np.eye(5)[j], bet)) / 2e-6 for j in range(5)])
print(f"batch normalization: gradient (15.9) vs finite differences {np.abs(dZ - num).max():.1e} | gamma {np.abs(dgam - numg).max():.1e}")
print("column means of the output gradient:", f"{np.abs(dZ.mean(axis=0)).max():.1e}", "| inner product with the normalized input:", f"{np.abs((dZ * cache[0]).sum(axis=0)).max():.1e}")

# %% [markdown]
# **Invariance to the scale of the weights.** A consequence is a property with no analogue in an ordinary network. If the pre-activation of a layer is $\mathbf{z}=\mathbf{W}\mathbf{x}$ and its output goes through (15.8), then multiplying $\mathbf{W}$ by $c>0$ multiplies $\mu_j$ and $\sigma_j$ by $c$ and leaves $\hat Z$ unchanged (up to $\varepsilon$).
#
# :::{admonition} Proposition 15.8 (scale invariance)
# :class: tip
# Let $J(\mathbf{W})$ be the loss of a network in which the weight matrix $\mathbf{W}$ is followed by batch normalization, with $\varepsilon\to0$. Then $J(c\mathbf{W})=J(\mathbf{W})$ for all $c>0$, hence $\langle\nabla J(\mathbf{W}),\mathbf{W}\rangle=0$ and $\nabla J(c\mathbf{W})=\frac1c\nabla J(\mathbf{W})$. Under a gradient step $\lVert\mathbf{W}-\eta\nabla J\rVert^2=\lVert\mathbf{W}\rVert^2+\eta^2\lVert\nabla J\rVert^2$: the norm of the weights can only grow with SGD.
# :::
#
# *Proof.* The first statement is the invariance just described. Differentiating $J(c\mathbf{W})=J(\mathbf{W})$ with respect to $c$ at $c=1$ gives the orthogonality; differentiating with respect to $\mathbf{W}$ gives $c\nabla J(c\mathbf{W})=\nabla J(\mathbf{W})$. The last identity is Pythagoras with the orthogonality. $\square$
#
# Two practical consequences follow. A weight decay on the weights of a layer that is followed by a normalization does not constrain what the layer computes (the function is the same at any norm); it changes the *effective learning rate* $\eta/\lVert\mathbf{W}\rVert^2$ of the direction of $\mathbf{W}$, which is why weight decay and learning rate interact in networks with normalization. And since the norm of the weights grows, the effective learning rate decays by itself during the training. The cell verifies the proposition on a network with one hidden layer, $64\to32\to10$, with ReLU and a batch normalization, on $128$ digit images.

# %%
def bn_net(W, V, X, y, eps=1e-5):
    """Loss and gradient with respect to W of: logits = ReLU(BN(X W^T)) V^T, softmax cross-entropy; gamma = 1, beta = 0."""
    Z = X @ W.T
    H, cache = bn_forward(Z, np.ones(W.shape[0]), np.zeros(W.shape[0]), eps)
    A = np.maximum(H, 0)
    logits = A @ V.T
    m = len(y)
    P = np.exp(logits - logsumexp(logits, axis=1, keepdims=True))
    loss = np.mean(logsumexp(logits, axis=1) - logits[np.arange(m), y])
    P[np.arange(m), y] -= 1
    dA = (P / m) @ V
    dZ, _, _ = bn_backward(dA * (H > 0), cache, np.ones(W.shape[0]), eps)
    return loss, dZ.T @ X


rng = np.random.default_rng(7)
W0, V0 = rng.normal(size=(32, 64)) * 0.2, rng.normal(size=(10, 32)) * 0.2
Xs, ys = Xd_tr[:128], yd_tr[:128]
rows = []
for c in (0.1, 1.0, 10.0, 100.0):
    loss, gW = bn_net(c * W0, V0, Xs, ys)
    rows.append({"scale c": c, "loss": loss, "norm of the gradient": np.linalg.norm(gW), "c * norm": c * np.linalg.norm(gW),
                 "cosine(gradient, W)": float(np.sum(gW * c * W0) / (np.linalg.norm(gW) * np.linalg.norm(c * W0)))})
print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:.6g}"))

# %% [markdown]
# Multiplying the weights by $c$ from $0.1$ to $100$ leaves the loss unchanged to $10^{-5}$ for $c\ge1$ ($2.32498$, $2.32499$, $2.32499$); the product $c\,\lVert\nabla J\rVert$ is constant ($0.7625$) and the cosine between the gradient and the weights is $3\times10^{-6}$, $3\times10^{-8}$ and $3\times10^{-10}$, which is zero up to the $\varepsilon$ of (15.8). That $\varepsilon$ is also what breaks the invariance when the weights are small: at $c=0.1$ the variance of the pre-activations is comparable to $\varepsilon$, the loss changes in the third decimal ($2.32399$) and the cosine is $3\times10^{-4}$; for larger $c$ the cosine falls like $c^{-2}$, as it should if it is proportional to $\varepsilon/(c^2\sigma^2)$.
#
# ### 15.6.2 Residual connections
#
# A **residual block** (He et al. 2016) adds its input to its output, $\mathbf{x}_{l+1}=\mathbf{x}_l+f_l(\mathbf{x}_l)$, where $f_l$ is a small network (here a linear layer preceded by a normalization and an activation). The identity is the *skip connection*. The block learns a correction to its input instead of a whole new representation.
#
# :::{admonition} Proposition 15.9 (gradient through residual blocks)
# :class: tip
# The Jacobian of a residual block is $\mathbf{I}+\mathbf{J}_l$, with $\mathbf{J}_l=\partial f_l/\partial\mathbf{x}_l$. For a stack of $L$ blocks, the backward signal from the output to block $l$ is multiplied by
# $$
# \prod_{k=l}^{L}(\mathbf{I}+\mathbf{J}_k)=\mathbf{I}+\sum_k\mathbf{J}_k+\sum_{k<k'}\mathbf{J}_{k'}\mathbf{J}_k+\cdots\tag{15.10}
# $$
# (with the factors in the order of the layers). The expansion contains the identity: the gradient of the loss with respect to the output of the stack reaches every block *unattenuated* as an additive component, whatever the other factors do. Conversely $\lVert\prod_k(\mathbf{I}+\mathbf{J}_k)\rVert\le\prod_k(1+\lVert\mathbf{J}_k\rVert)$, which may grow exponentially in the depth.
# :::
#
# The proof is the expansion of the product. The two sides of the proposition are both observed in practice. A plain stack is a product of matrices like (15.4) whose factors have to be kept near the identity in norm by the initialization; a residual stack starts *at* the identity and the initialization controls how far each block moves away from it. With a residual branch of the same scale as the plain layer, the variance of the signal *doubles* at each block (the branch adds a signal as large as the input), so that after $D$ blocks it is $2^D$ times larger: the remedies are to scale the branch ($\alpha=1/\sqrt D$, or zero at the beginning), or to normalize inside the branch. The next experiment compares the architectures on Digits as the depth grows, which answers the question of Exercise 14.9 (why was a deeper network *worse*?). All the hidden layers have width $64$ and the optimizer is Adam at $10^{-3}$ for $40$ epochs, three seeds.

# %%
def grad_profile(model, X, y):
    """Norms of the gradients of the weight matrices of the hidden blocks (first to last), initial loss and the initial output scale."""
    model.train()
    loss = F.cross_entropy(model(X), y)
    model.zero_grad()
    loss.backward()
    norms = [b.lin.weight.grad.norm().item() for b in model if hasattr(b, "lin")]
    return loss.item(), np.array(norms)


DEPTHS = [2, 4, 8, 16, 32]
ARCH = {"plain, default init": dict(init="default"), "plain, He": dict(init="he"), "plain + batch norm, He": dict(init="he", norm="batch"),
        "residual, He": dict(init="he", residual=True), "residual, branch x 1/sqrt(D)": dict(init="he", residual=True, residual_scale=None),
        "residual + batch norm, He": dict(init="he", residual=True, norm="batch")}


def build_arch(depth, name, seed):
    kw = dict(ARCH[name])
    if kw.get("residual_scale", 1.0) is None:
        kw["residual_scale"] = 1 / np.sqrt(depth)
    m = make_mlp([64] + [64] * depth + [10], seed=seed, **kw)
    return m, torch.optim.Adam(m.parameters(), lr=1e-3)


# (a) the gradient of every block at initialization, depth 32
prof = {name: grad_profile(build_arch(32, name, 0)[0], *DATA["train"]) for name in ARCH}
print(pd.DataFrame({"initial loss": {n: prof[n][0] for n in ARCH}, "grad norm, first block": {n: prof[n][1][0] for n in ARCH}, "last block": {n: prof[n][1][-1] for n in ARCH},
                    "first / last": {n: prof[n][1][0] / prof[n][1][-1] for n in ARCH}}).to_string(float_format=lambda v: f"{v:.3g}"))

# (b) training for increasing depth
t0 = time.perf_counter()
arch_res = {}
for name in ARCH:
    for D in DEPTHS:
        arch_res[(name, D)] = run_seeds(lambda s: build_arch(D, name, s), seeds=(0, 1, 2), epochs=40)
print(f"[{time.perf_counter() - t0:.0f}s on the CPU]")
print("test accuracy (mean of 3 seeds) by depth")
print(pd.DataFrame({name: [np.mean([r["test_acc"] for r in arch_res[(name, D)]]) for D in DEPTHS] for name in ARCH}, index=pd.Index(DEPTHS, name="hidden layers")).T.to_string(float_format=lambda v: f"{v:.4f}"))
print("selected epoch (mean of 3 seeds) by depth")
print(pd.DataFrame({name: [np.mean([r["best_epoch"] for r in arch_res[(name, D)]]) for D in DEPTHS] for name in ARCH}, index=pd.Index(DEPTHS, name="hidden layers")).T.to_string(float_format=lambda v: f"{v:.0f}"))


def figure_15_5():
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    style = {"plain, default init": (VERMILION, ":", "^"), "plain, He": (ORANGE, "--", "s"), "plain + batch norm, He": (GREEN, "-.", "D"),
             "residual, He": (SKY, "--", "o"), "residual, branch x 1/sqrt(D)": (BLUE, "-", "v"), "residual + batch norm, He": (PURPLE, "-", "P")}
    for name, (col, ls, mk) in style.items():
        m_ = [np.mean([r["test_acc"] for r in arch_res[(name, D)]]) for D in DEPTHS]
        s_ = [np.std([r["test_acc"] for r in arch_res[(name, D)]]) for D in DEPTHS]
        axes[0].errorbar(DEPTHS, m_, yerr=s_, color=col, ls=ls, marker=mk, lw=1.6, ms=5, capsize=2, label=name)
        axes[1].semilogy(np.arange(1, 33), prof[name][1], color=col, ls=ls, marker=mk, lw=1.4, ms=3.5, markevery=4, label=name)
    axes[0].set_xscale("log", base=2); axes[0].set_xticks(DEPTHS); axes[0].set_xticklabels(DEPTHS); axes[0].set_ylim(0.0, 1.0)
    axes[0].set_xlabel("hidden layers"); axes[0].set_ylabel("test accuracy"); axes[0].set_title("(a) accuracy against depth (mean $\\pm$ sd, 3 seeds)"); axes[0].legend(frameon=False, fontsize=8, loc="lower left")
    axes[1].set_xlabel("block (1 = closest to the input)"); axes[1].set_ylabel("gradient norm of the block weights"); axes[1].set_title("(b) gradients at initialization, 32 blocks")
    plt.tight_layout(); plt.show()


figure_15_5()

# %% [markdown]
# The gradient profile at initialization (panel (b) of Figure 15.5 and the first table) comes first, because it predicts what follows. In the plain network with the default initialization the gradient of the first block is $3\times10^{-13}$ and that of the last block $4\times10^{-3}$: the ratio of $6\times10^{-11}$ is Section 15.3 again, at depth $32$. With He the ratio is $0.8$. Batch normalization with He gives the opposite problem, a gradient that is $154$ times *larger* in the first block than in the last (the gradient *explodes* in the backward direction; Yang et al. 2019 analyze this explosion of the gradient at initialization in batch-normalized networks and show that it grows with the depth). The residual network with the branch of the same scale has an initial loss of $7\times10^{5}$ and gradients of order $10^{6}$ in every block: the variance doubles at each block, as predicted after Proposition 15.9. Scaling the branch by $1/\sqrt D$ brings the loss to $2.83$ and the first-to-last ratio to $0.88$; the residual network with batch normalization has a ratio of $4$.
#
# The accuracies follow the profile.
#
# * **The plain network with the default initialization degrades quickly** ($0.963$, $0.951$, $0.914$, $0.860$ for $2$, $4$, $8$, $16$ layers) and does not train at all at $32$ ($0.102$, chance). Adam is insensitive to the *scale* of the gradient only while it is larger than $\varepsilon$ (Proposition 15.4): a gradient of $3\times10^{-13}$ for a matrix of $4096$ entries is about $4\times10^{-15}$ per entry, far below $\varepsilon=10^{-8}$, so that the first layers hardly move. This is the answer to the question of Exercise 14.9, in part: a deeper network was worse because it was harder to optimize, and the initialization matters already at depth $4$ ($0.951$ against $0.970$ with He).
# * **With He the loss of accuracy is small and regular** ($0.973$ at depth $2$, $0.946$ at $32$) although the gradient profile is flat. The selected epoch of the deepest network is $37$ of $40$: it was still improving when the budget ended, so that part of the decline is a matter of training time, and we did not separate it from overfitting. What the table does show is that, when the gradients are healthy, no depth beats two layers on $1077$ images of $64$ pixels, which is the other part of the answer to Exercise 14.9.
# * **Batch normalization helps at small depth** ($0.985$ at depth $2$, the best value of the table) **and fails at depth $32$** ($0.268$), in agreement with its gradient profile.
# * **The residual network with an unscaled branch fails as depth grows** ($0.852$ at $16$, $0.614$ at $32$), because of the exploding initial signal, and **the one with the scaled branch is the only variant whose accuracy does not decline with the depth** ($0.974$, $0.976$, $0.973$, $0.974$, $0.964$). Its selected epoch falls from $39$ to $10$: a deeper network fits faster and overfits sooner, which Chapter 14 observed with one to four hidden layers.
# * **The residual network with batch normalization is stable** (between $0.956$ and $0.933$ at all depths) **but never reaches the other variants.** We did not isolate the reason; the point of the experiment is that stability is not accuracy.
#
# On this data set depth buys nothing, and the value of residual connections, normalization and a careful initialization is that they remove the *penalty* for depth. The tasks of Chapters 16 and 17 are the ones in which depth pays.

# %% [markdown]
# ## 15.7 Overparameterization: networks that fit random labels
#
# Chapter 3 bounded the generalization gap by the complexity of the hypothesis class, and the bounds there grow with the number of parameters. The networks of this chapter have *more parameters than training examples* ($85{,}002$ against $1077$ for the network of Section 15.5) and yet they generalize. Zhang et al. (2017) made the tension explicit with a simple experiment: **replace the labels of the training set by random ones** and train the same network with the same recipe. If the network can fit random labels, its capacity is large enough to memorize the training set, and a bound that depends only on the capacity cannot explain why it generalizes on the true labels.
#
# We train $64$–$w$–$w$–$10$ networks (ReLU, He initialization, Adam $10^{-3}$, batch $32$, $400$ epochs, no regularization and no early stopping: the weights of the last epoch are used) on the Digits training set in which a fraction $\rho$ of the labels is replaced by a uniformly random class, for $\rho=0$ (true labels), $0.25$, $0.5$ and $1$ (all random). The first part varies the width $w$ at $\rho=1$; the second varies $\rho$ at $w=512$ ($301{,}066$ parameters).

# %%
def corrupt(y, rho, seed):
    """Replace a fraction rho of the labels by a uniformly random class (which may coincide with the true one)."""
    g = np.random.default_rng(seed)
    y = y.copy()
    sel = g.random(len(y)) < rho
    y[sel] = g.integers(0, 10, size=sel.sum())
    return y


def fit_random(w, rho, seed, epochs=400):
    m = make_mlp([64, w, w, 10], init="he", seed=seed)
    labels = torch.tensor(corrupt(yd_tr, rho, 100 + seed), dtype=torch.long)
    r = fit(m, torch.optim.Adam(m.parameters(), lr=1e-3), epochs=epochs, seed=seed, labels=labels, keep_best=False)
    r["n_params"] = sum(p.numel() for p in m.parameters())
    return r


t0 = time.perf_counter()
WIDTHS = [8, 32, 128, 512]
rl_width = {w: [fit_random(w, 1.0, s) for s in (0, 1)] for w in WIDTHS}
rl_rho = {rho: [fit_random(512, rho, s) for s in (0, 1)] for rho in (0.0, 0.25, 0.5)}
rl_rho[1.0] = rl_width[512]                    # all labels random: the runs of the first part
print(f"[{time.perf_counter() - t0:.0f}s on the CPU]")
print("all labels random (rho = 1): the capacity needed to memorize 1077 random labels")
print(pd.DataFrame({"parameters": {w: rl_width[w][0]["n_params"] for w in WIDTHS}, "training accuracy (400 epochs)": {w: np.mean([r["final_train_acc"] for r in rl_width[w]]) for w in WIDTHS},
                    "training loss": {w: np.mean([r["final_train_loss"] for r in rl_width[w]]) for w in WIDTHS}, "test accuracy": {w: np.mean([r["test_acc"] for r in rl_width[w]]) for w in WIDTHS}},
                   index=pd.Index(WIDTHS, name="width w")).to_string(float_format=lambda v: f"{v:.4f}"))
print("width 512, a fraction rho of the training labels random")
print(pd.DataFrame({"training accuracy (on the corrupted labels)": {r_: np.mean([r["final_train_acc"] for r in rl_rho[r_]]) for r_ in rl_rho},
                    "first epoch with training accuracy 1": {r_: np.mean([next((i + 1 for i, a in enumerate(r["hist"]["train_acc"]) if a == 1.0), np.nan) for r in rl_rho[r_]]) for r_ in rl_rho},
                    "test accuracy": {r_: np.mean([r["test_acc"] for r in rl_rho[r_]]) for r_ in rl_rho}, "sd": {r_: np.std([r["test_acc"] for r in rl_rho[r_]]) for r_ in rl_rho}},
                   index=pd.Index(list(rl_rho), name="rho")).to_string(float_format=lambda v: f"{v:.4f}"))


def figure_15_6():
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    style = {8: (VERMILION, ":", "^"), 32: (ORANGE, "--", "s"), 128: (GREEN, "-.", "D"), 512: (BLUE, "-", "o")}
    for w, (col, ls, mk) in style.items():
        axes[0].plot(np.arange(1, 401), np.mean([r["hist"]["train_acc"] for r in rl_width[w]], axis=0), color=col, ls=ls, lw=1.8, label=f"$w={w}$ ({rl_width[w][0]['n_params']:,} parameters)")
    axes[0].axhline(0.1, color="0.5", lw=1); axes[0].set_xlabel("epoch"); axes[0].set_ylabel("training accuracy"); axes[0].set_title("(a) random labels: training accuracy against width"); axes[0].legend(frameon=False, fontsize=8.5, loc="center right")
    rhos = list(rl_rho)
    axes[1].plot(rhos, [np.mean([r["final_train_acc"] for r in rl_rho[r_]]) for r_ in rhos], color=BLUE, ls="-", marker="o", lw=1.8, label="training accuracy (corrupted labels)")
    axes[1].plot(rhos, [np.mean([r["test_acc"] for r in rl_rho[r_]]) for r_ in rhos], color=VERMILION, ls="--", marker="s", lw=1.8, label="test accuracy (true labels)")
    axes[1].set_xlabel("fraction of random training labels $\\rho$"); axes[1].set_ylabel("accuracy"); axes[1].set_title("(b) width 512: memorization costs test accuracy"); axes[1].legend(frameon=False, fontsize=9, loc="center left")
    plt.tight_layout(); plt.show()


figure_15_6()

# %% [markdown]
# The first table is the capacity experiment of Zhang et al. on a small scale. With $682$ parameters the network reaches only $0.27$ on random labels after $400$ epochs and with $3466$ parameters ($3.2$ times the number of examples) it is at $0.81$ and still rising (Figure 15.6a); from $26{,}122$ parameters up it memorizes all the $1077$ random labels, with a training loss of $10^{-3}$ or less. The test accuracy of every one of them is close to $0.10$, the accuracy of chance for ten balanced classes: random labels carry no information, and nothing was learned that transfers. (The occasional dips of the curves for $w=128$ and $w=512$ are instabilities of the optimization at a very small loss.)
#
# The second table varies the share $\rho$ of random labels at $w=512$. All the networks end with a training accuracy of $1$ on the corrupted labels, including those for which $25\%$ or $50\%$ of the labels are wrong, and the test accuracy falls with $\rho$: $0.986$, $0.841$, $0.637$, $0.103$ (Figure 15.6b). The network memorizes the noise, and memorizing the noise costs accuracy, in proportion to the amount of it. Two other numbers belong to the picture. The first epoch with a training accuracy of $1$ is the $6$th for the true labels and the $42$nd for random labels (averages over two seeds): the same network, optimizer and data take about seven times longer to fit the labels that have no structure. And at $\rho=0.25$ a network that has interpolated the noisy training set still classifies $84\%$ of the test images correctly, because the true pattern is learned along with the corrupted examples; the epoch is normally chosen on a validation set for this reason, and here the weights of the last epoch are used by design.
#
# What follows for the theory of Chapter 3? A bound that depends on the hypothesis class only (the VC dimension, the Rademacher complexity of the whole class, Sections 3.7 and 3.8) must hold for the labels in this experiment as well, and since the class contains functions that fit random labels, it cannot be small enough to explain a gap of $0.01$ on the real ones. The explanation must involve what the *algorithm* finds in the class and the *structure of the data*: gradient descent from a small random initialization reaches an interpolating solution for the real labels in a few epochs, and for the random ones in many more, which suggests that the structured solution is found first. This is the statement of Section 3.10.3 that the answer "involves the dynamics of the optimizer and the structure of real data". It is an observation that no bound of this book turns into a number, and explaining it is an active area of research; the experiment shows that the question is the right one.
#
# ## 15.8 Training in practice
#
# ### 15.8.1 Diagnostics: a bug zoo
#
# A network that does not learn gives very little information about what is wrong: the training loss is flat, or it oscillates, or it is `nan`. Four checks, ordered by cost, localize most of the problems.
#
# 1. **The initial loss.** For $K$ classes with an unbiased initial output it must be close to $\ln K$ ($=2.303$ for Digits). A much larger value points to an exploding initialization or to inputs on the wrong scale (Section 15.3); a value of exactly $\ln K$ that never decreases points to a vanishing one or to a learning rate that is too small.
# 2. **Overfit one batch.** Train on a single mini-batch of $32$ examples until the loss is near zero. Any network that is capable of learning at all must be able to memorize $32$ examples; if it cannot, the problem is in the code (the loss, the labels, the optimizer, the model) and not in the data or the capacity.
# 3. **The gradients.** Look at the norm of the gradient of each layer (as in Figure 15.1b): zeros, `nan`, or a ratio of several orders of magnitude between layers.
# 4. **One change at a time**, on a fixed seed.
#
# The cell runs the check on the $64$–$64$–$10$ network with four typical mistakes: the softmax applied *before* `CrossEntropyLoss` (which applies it again), the gradients not reset (`zero_grad` forgotten, so that they accumulate), an optimizer built on the parameters of *another* model (a copy-and-paste error that leaves the network untouched), and a learning rate that is too large. The test has a blind spot that the cell cannot show: labels that are misaligned with the inputs are memorized as easily as correct ones, so that a network which overfits a batch of mismatched pairs passes; the accuracy on a *validation* set, which must be far above that of the majority class, is the check that catches it.

# %%
def overfit_one_batch(variant, steps=300, seed=0):
    m = make_mlp([64, 64, 10], seed=seed)
    Xb, yb = DATA["train"][0][:32], DATA["train"][1][:32]
    if variant == "optimizer on another model":
        opt = torch.optim.Adam(make_mlp([64, 64, 10], seed=seed + 1).parameters(), lr=1e-2)
    elif variant == "learning rate 10 (too large)":
        opt = torch.optim.SGD(m.parameters(), lr=10.0)
    else:
        opt = torch.optim.Adam(m.parameters(), lr=1e-2)
    losses = []
    for _ in range(steps):
        out = m(Xb)
        if variant == "softmax before the loss":
            out = F.softmax(out, dim=1)
        loss = F.cross_entropy(out, yb)
        if variant != "gradients not reset":
            opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    return losses


zoo = ["correct", "softmax before the loss", "gradients not reset", "optimizer on another model", "learning rate 10 (too large)"]
zoo_res = {v: overfit_one_batch(v) for v in zoo}
print("one batch of 32 images, 300 steps; the first loss should be near ln(10) = 2.303")
print(pd.DataFrame({"first loss": {v: zoo_res[v][0] for v in zoo}, "loss after 50 steps": {v: zoo_res[v][49] for v in zoo}, "loss after 300 steps": {v: zoo_res[v][-1] for v in zoo},
                    "smallest loss": {v: np.nanmin(zoo_res[v]) for v in zoo}}).to_string(float_format=lambda v: f"{v:.4g}"))

# %% [markdown]
# The correct network goes from $2.301$ to $0.003$ in $50$ steps and to $3\times10^{-4}$ in $300$: the one-batch test passes. The four mistakes fail in four different ways, which is what makes the test a diagnostic.
#
# * **Softmax before the loss:** the loss stalls at $1.58$. The inputs of the second softmax are probabilities in $[0,1]$, so that the loss cannot fall below $\ln(1+9/e)=1.46$: it is bounded away from zero and the gradient is flattened by two softmaxes. (Chapter 14 measured the same mistake on a trained network: $0.0134$ becomes $0.56$.)
# * **Gradients not reset:** the loss falls to $0.42$ and then rises to $4.6$ at step $300$. The gradients of all the previous steps are summed, which amounts to a step that keeps growing; it is the characteristic *oscillation or growth*.
# * **Optimizer built on the parameters of another model:** the loss is *exactly* $2.301$ at every step. The network is never updated; nothing changes, not even in the last digit.
# * **Learning rate $10$:** the loss stays at $2.149$. That value is the entropy of the labels of the batch ($2.149$): it is what a network that ignores its input can reach, which is what a network whose hidden units have all died would reach, with only the output biases left to learn (Chapter 14 showed how a ReLU unit dies).
#
# A flat loss at $\ln K$ or at the entropy of the labels means *the network does not use its inputs*, whether from a vanishing gradient, an optimizer that is not connected to the model or a dead network; a loss that grows means a step that is too large or accumulated gradients.
#
# ### 15.8.2 Gradient clipping
#
# When the loss surface has cliffs (deep and recurrent networks, Chapter 18), a single mini-batch can produce a gradient that is orders of magnitude larger than usual, and the step throws the weights far away. **Gradient clipping** rescales the gradient when its norm exceeds a threshold $c$: $\mathbf{g}\leftarrow\mathbf{g}\min\{1,c/\lVert\mathbf{g}\rVert\}$ (`torch.nn.utils.clip_grad_norm_`). The direction is kept and only the length of the step is limited, so that the rare large gradient cannot do more damage than an ordinary step of size $\eta c$. The experiment trains a plain $64$–$[64]^{16}$–$10$ ReLU network with He initialization and SGD with momentum $0.9$ for $20$ epochs, with and without clipping at $c=1$, on a grid of learning rates, three seeds.

# %%
t0 = time.perf_counter()
clip_rows = []
for lr in [0.003, 0.01, 0.03, 0.1, 0.3]:
    for clip in (None, 1.0):
        res = run_seeds(lambda s: (lambda m: (m, torch.optim.SGD(m.parameters(), lr=lr, momentum=0.9)))(make_mlp([64] + [64] * 16 + [10], init="he", seed=s)), seeds=(0, 1, 2), epochs=20, clip=clip)
        clip_rows.append({"learning rate": lr, "clipping": "none" if clip is None else f"norm {clip}", "diverged runs (of 3)": sum(not np.isfinite(r["final_train_loss"]) or r["val_loss"] > 50 for r in res),
                          "best validation loss": np.mean([r["val_loss"] for r in res]), "largest mean gradient norm": np.max([max(r["hist"]["grad_norm"]) for r in res])})
print(pd.DataFrame(clip_rows).to_string(index=False, float_format=lambda v: f"{v:.4g}"))
print(f"[{time.perf_counter() - t0:.0f}s on the CPU]")

# %% [markdown]
# Without clipping the usable range of the learning rate is $0.003$ to $0.01$ (the loss is $0.88$ at $0.03$) and the best validation loss, $0.198$, is at the smallest rate of the grid ($0.003$): one of three runs diverged at $0.1$ (the mean validation loss of the three, $2.295$, is that of an untrained network, $\ln10=2.30$) and all three at $0.3$. With clipping at $c=1$ no run diverged, at any rate, and the range of useful rates widens upward: at $0.03$ the validation loss is $0.22$ against $0.88$ without clipping, and at $0.1$ it is $0.30$ where the unclipped runs diverge. At the rate $0.3$ clipping turns the divergence into a standstill ($2.225$, no learning). Clipping did not improve the best result of the table ($0.198$ unclipped at $0.003$; the best clipped value is $0.221$ at $0.03$) and it made the smallest rate worse ($0.46$ at $0.003$ against $0.20$).
#
# The last column explains this. The average norm of the gradient in the worst epoch of each configuration is between $8$ and $20$, so that the threshold $c=1$ lies *below* the typical gradient norm of this network and clipping is active at almost every step. Clipped SGD is then a *normalized* gradient descent with a step of fixed length $\eta c$, which is slower than SGD at small rates and cannot explode at large ones. A threshold meant as a protection against rare spikes must be placed above the typical norm, which is read from the history of the gradient norms that `fit` records (`hist["grad_norm"]`).
#
# ### 15.8.3 Which inputs does the network use? Permutation importance
#
# Section 11.8 defined the **permutation importance** of a feature as the decrease of a score when the values of that feature are shuffled across the examples of a held-out set, which breaks the link between the feature and the target and keeps its marginal distribution. It applies to any model, and for a network it is the cheapest way to see which inputs matter. We compute it for each of the $64$ pixels on the *validation* set (computing it on the training set would credit the features that the network has memorized, as in Section 11.8), for the network of Section 15.5 trained with dropout $0.2$ and weight decay $0.1$, with $20$ shuffles per pixel and the decrease of the validation accuracy as the score.

# %%
net_pi = reg_res["dropout 0.2 + wd 0.1"][0]["model"]
Xva_t, yva_t = DATA["val"]
base_acc = evaluate(net_pi, Xva_t, yva_t)[1]
rng_pi = np.random.default_rng(0)
imp = np.zeros(64)
for j in range(64):
    drops = []
    for _ in range(20):
        Xp = Xva_t.clone()
        Xp[:, j] = Xp[rng_pi.permutation(len(Xp)), j]
        drops.append(base_acc - evaluate(net_pi, Xp, yva_t)[1])
    imp[j] = np.mean(drops)
order = np.argsort(-imp)
print(f"validation accuracy of the network {base_acc:.4f}; largest decrease when one pixel is shuffled: {imp.max():.4f}; pixels whose shuffling changes the accuracy by less than 0.001: {(imp < 0.001).sum()} of 64")
print("the 8 most important pixels (row, column, decrease):", [(int(j // 8), int(j % 8), round(float(imp[j]), 4)) for j in order[:8]])
print(f"sum of the 64 decreases {imp.sum():.4f}; a decrease of the accuracy by shuffling all the pixels at once: "
      f"{base_acc - evaluate(net_pi, torch.stack([Xva_t[rng_pi.permutation(len(Xva_t)), j] for j in range(64)], 1), yva_t)[1]:.4f}")


def figure_15_7():
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.2))
    im0 = axes[0].imshow(imp.reshape(8, 8), cmap="viridis"); axes[0].set_title("(a) permutation importance of each pixel"); plt.colorbar(im0, ax=axes[0], fraction=0.046)
    im1 = axes[1].imshow(dg.images.mean(axis=0), cmap="gray_r"); axes[1].set_title("(b) mean image of the data set"); plt.colorbar(im1, ax=axes[1], fraction=0.046)
    for ax in axes:
        ax.grid(False); ax.set_xticks(range(8)); ax.set_yticks(range(8))
    plt.tight_layout(); plt.show()


figure_15_7()

# %% [markdown]
# The accuracy of this network on the validation set is $0.9815$. Shuffling a single pixel lowers it by $0.024$ at the most (the pixel in row $5$, column $3$), and for $50$ of the $64$ pixels by less than $0.001$, which is less than one validation image ($0.0037$). The four most important pixels are $(5,3)$, $(2,5)$, $(5,2)$ and $(2,4)$ (Figure 15.7a). The mean image (panel b) says why most pixels matter little: the pixels of the border carry almost no ink on any image, and for the others the neighbors carry nearly the same information. That second reason is the important one. The sum of the $64$ individual decreases is $0.045$, but shuffling *all* the pixels at once lowers the accuracy by $0.885$, to the level of chance: the importances are far from additive, because a network that loses one pixel recovers it from the correlated neighbors, exactly as the lasso arbitrarily keeps one of two twin features (Section 10.8.1) and as the correlated features of a forest share the credit (Section 11.7.2). A small permutation importance does not mean that the information in a pixel is useless, only that it is *redundant*; and the map describes this network, trained with this seed.
#
# ### 15.8.4 Learned features versus clusters
#
# Chapter 12 showed that the centroids of $k$-means can be used as a feature map ("triangle" encoding, Section 12.9.4: $f_k(\mathbf{x})=\max\{0,\bar d(\mathbf{x})-d_k(\mathbf{x})\}$, with $d_k$ the distance to the $k$-th centroid and $\bar d$ their mean), and a linear classifier trained on those features does better than the same classifier on the pixels. A neural network learns its features instead of building them from a clustering that never sees the labels. We compare four representations on Digits with the same linear classifier (multinomial logistic regression, the penalty $C$ chosen on the validation set): the $64$ pixels; the triangle encoding with $64$ centroids; the $256$ units of the second hidden layer of a network that was **not** trained (random features, as in the random Fourier features of Section 14.9); and the same layer in the network of Section 15.5 trained with dropout $0.2$ and weight decay $0.1$.

# %%
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression


def logistic_probe(Ftr, Fva, Fte, name):
    best = None
    for C in (0.01, 0.1, 1, 10, 100):
        clf = LogisticRegression(C=C, max_iter=3000).fit(Ftr, yd_tr)
        va = clf.score(Fva, yd_va)
        if best is None or va > best[0]:
            best = (va, C, clf.score(Fte, yd_te))
    return {"representation": name, "dimension": Ftr.shape[1], "validation accuracy": best[0], "C": best[1], "test accuracy": best[2]}


@torch.no_grad()
def hidden_features(model, X):
    model.eval()
    h = torch.as_tensor(X, dtype=torch.float32)
    for blk in list(model)[:-1]:
        h = blk(h)
    return h.numpy()


km = KMeans(64, n_init=10, random_state=SEED).fit(Xd_tr)
triangle = lambda X: np.maximum(0, (lambda d: d.mean(1, keepdims=True) - d)(km.transform(X)))
net_trained = reg_res["dropout 0.2 + wd 0.1"][0]["model"]
net_random = make_mlp([64, 256, 256, 10], init="he", dropout=0.2, seed=0)
probe = pd.DataFrame([logistic_probe(Xd_tr, Xd_va, Xd_te, "pixels"),
                      logistic_probe(triangle(Xd_tr), triangle(Xd_va), triangle(Xd_te), "k-means triangle features (k = 64)"),
                      logistic_probe(hidden_features(net_random, Xd_tr), hidden_features(net_random, Xd_va), hidden_features(net_random, Xd_te), "hidden layer, random weights"),
                      logistic_probe(hidden_features(net_trained, Xd_tr), hidden_features(net_trained, Xd_va), hidden_features(net_trained, Xd_te), "hidden layer, trained network")])
print(probe.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
print("accuracy of the trained network itself (its own last layer):", f"{evaluate(net_trained, *DATA['test'])[1]:.4f}")

# %% [markdown]
# The linear classifier on the pixels has a test accuracy of $0.960$; on the $64$ triangle features of $k$-means it has $0.982$; on the hidden layer of an untrained network $0.967$; on the hidden layer of the trained network $0.984$, the same as the network's own output layer, which is itself a linear classifier on that representation. The two representations built from the *unlabeled* images and from the *labeled* ones are therefore within one test image of each other ($0.9822$ against $0.9844$, a difference of $0.0022$ with $450$ images), and both are well above the pixels (the triangle features by $10$ images) and above random features (by $7$ images). On Digits, with $1077$ training images, the clustering of Chapter 12 finds nearly everything that the supervised training finds, and the promise of Chapter 12, that a layer *learns* the features instead of being given them, does not show a benefit of learning on this data set. The benefit appears when the structure to be learned is richer than a set of $64$ prototypes (convolutional features on larger images, Chapters 16 and 17), and the untrained network is a reminder that part of the gain of a hidden layer comes from the nonlinear expansion alone (Section 14.9).
#
# ### 15.8.5 Reproducibility
#
# Two runs of the same program should give the same numbers, and a run on a different machine should give nearly the same. In PyTorch three things must be controlled: the seed of the model initialization and of the dropout masks (`torch.manual_seed`), the seed of the order of the mini-batches (here the generator `g` of `fit`), and the algorithms themselves, some of which are non-deterministic on a GPU (`torch.use_deterministic_algorithms(True)` raises an error if an operation has no deterministic version). The cell trains the same configuration twice on the CPU with the same seed, and with two other seeds.

# %%
def one_run(seed):
    m = make_mlp([64, 256, 256, 10], init="he", dropout=0.2, seed=seed)
    return fit(m, torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=0.1), epochs=30, seed=seed)


r_a, r_b, r_c, r_d = one_run(0), one_run(0), one_run(1), one_run(2)
print("same seed twice: validation loss", r_a["val_loss"], r_b["val_loss"], "| identical:", r_a["val_loss"] == r_b["val_loss"] and r_a["test_acc"] == r_b["test_acc"] and r_a["best_epoch"] == r_b["best_epoch"])
print("other seeds: validation loss", f"{r_c['val_loss']:.4f} {r_d['val_loss']:.4f}", "| test accuracy", f"{r_a['test_acc']:.4f} {r_c['test_acc']:.4f} {r_d['test_acc']:.4f}")

# %% [markdown]
# The two runs with the seed $0$ are identical to the last digit of the validation loss ($0.0542957$ in both), the selected epoch and the test accuracy. The runs with the seeds $1$ and $2$ differ in the validation loss ($0.0415$ and $0.0484$) and yet have the same test accuracy as the first ($0.9867$, $444$ of the $450$ images): *the same accuracy does not mean the same model*, and an accuracy that is reported without a loss or a spread hides how much the runs differ. Identity holds on the same machine, library versions and device; across machines and devices the last digits change (Section 15.9).
#
# ## 15.9 Using a GPU
#
# A graphics processor (GPU) executes thousands of multiplications in parallel. A training step of a network is dominated by matrix products of the form (14.3), and for large enough matrices a GPU is several times faster than a CPU, and more for larger models. For small ones it is slower: every operation has a fixed cost (the launch of a kernel, the transfer of data between memory and device) that does not shrink with the size of the problem. The question is therefore not "GPU or CPU?" but "how large is the problem?", and the answer can be measured.
#
# Using a GPU takes three changes, all visible in the function `fit` of Section 15.4.6:
#
# * choose the device once, with a fallback: `DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")` (the cell of Section 15.1 also tries the Apple GPU, `"mps"`);
# * move the model and the data to it, `model.to(DEVICE)` and `X.to(DEVICE)`, **once** (a transfer at every step would cost more than the computation); the tensors that are combined by an operation must be on the same device, or PyTorch raises an error;
# * move back to the CPU only what is needed outside PyTorch: `t.cpu().numpy()`, and `.item()` for a scalar. GPU operations are asynchronous, so a correct timing calls `torch.cuda.synchronize()` before reading the clock.
#
# The cell times one training epoch (the $1077$ training images) of a network with three hidden layers of width $w$ on the CPU and on `DEVICE`, for increasing widths and for two batch sizes. If no GPU is present the two columns measure the same device. The accuracy of the same configuration, trained on both devices with the same seed, is also compared: the results are not identical, because the operations are executed in a different order and in a different arithmetic, and the difference between the devices is of the size of the difference between two seeds.

# %%
def sync(dev):
    if dev.type == "cuda":
        torch.cuda.synchronize()


def time_epoch(width, batch, dev, repeats=5):
    m = make_mlp([64, width, width, width, 10], init="he", seed=0).to(dev)
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    X, y = DATA["train"][0].to(dev), DATA["train"][1].to(dev)
    def epoch():
        perm = torch.randperm(len(X), device=dev)
        for i in range(0, len(X), batch):
            idx = perm[i:i + batch]
            loss = F.cross_entropy(m(X[idx]), y[idx])
            opt.zero_grad(); loss.backward(); opt.step()
        sync(dev)
    epoch()                                   # warm-up: the first call allocates memory and compiles kernels
    t0 = time.perf_counter()
    for _ in range(repeats):
        epoch()
    return (time.perf_counter() - t0) / repeats


rows = []
for w in (64, 256, 1024, 4096):
    for b in (32, 256):
        tc, tg = time_epoch(w, b, CPU), time_epoch(w, b, DEVICE)
        rows.append({"width": w, "batch": b, "CPU (s/epoch)": tc, f"{DEVICE.type} (s/epoch)": tg, "CPU / device": tc / tg})
print(f"device: {DEVICE}" + (f" ({torch.cuda.get_device_name(0)})" if DEVICE.type == "cuda" else ""))
print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:.4g}"))

gpu_runs = []
for s in range(3):
    m1 = make_mlp([64, 256, 256, 10], init="he", dropout=0.2, seed=s)
    m2 = make_mlp([64, 256, 256, 10], init="he", dropout=0.2, seed=s)
    a = fit(m1, torch.optim.AdamW(m1.parameters(), lr=1e-3, weight_decay=0.1), epochs=40, seed=s, device=CPU)
    b = fit(m2, torch.optim.AdamW(m2.parameters(), lr=1e-3, weight_decay=0.1), epochs=40, seed=s, device=DEVICE)
    gpu_runs.append({"seed": s, "val loss CPU": a["val_loss"], f"val loss {DEVICE.type}": b["val_loss"], "test acc CPU": a["test_acc"], f"test acc {DEVICE.type}": b["test_acc"], "selected epoch CPU": a["best_epoch"], f"selected epoch {DEVICE.type}": b["best_epoch"]})
print(pd.DataFrame(gpu_runs).to_string(index=False, float_format=lambda v: f"{v:.5g}"))

# %% [markdown]
# On the GPU used for the book (an NVIDIA RTX 4060 Ti, against a CPU with $28$ cores) the first table separates two regimes. For widths up to $256$ the GPU is *slower* than the CPU, at both batch sizes, and its time per epoch hardly changes between the widths $64$ and $1024$: the cost is the fixed overhead of every step, not the arithmetic. From width $1024$ the GPU is faster, and at $4096$ it is several times faster, more so with the larger batch, because a bigger batch gives it more work per step. The networks of Chapters 14 and 15 are in the first regime; the CPU was the right device for them, and the numbers of this chapter can be reproduced by a reader without a GPU. Chapters 16 and 17 train convolutional networks on images, where the matrices are large and the batches are bigger, and from there the code uses `DEVICE`.
#
# The second table shows that a run on another device is another run. With the same seed the validation losses differ in the second significant digit ($0.054$ against $0.049$, $0.041$ against $0.039$, $0.048$ against $0.054$) and so do the selected epochs, while the test accuracies are equal in two of the three runs; the differences are of the size of the differences between seeds in the previous section. They have nothing to do with a bug: the operations are executed in a different order, floating-point addition is not associative, and a training run amplifies a difference of the last digit. Two practical rules follow. Compare runs on the same device and report which one was used. And for mixed precision (`torch.autocast`), for compiling the model (`torch.compile`) and for the several GPUs of a larger machine, which this book does not need, the documentation of PyTorch is the reference.

# %% [markdown]
# ## 15.10 Summary
#
# - **Backpropagation (Section 15.2).** The error signals obey $\boldsymbol\Delta^{(l)}=(\boldsymbol\Delta^{(l+1)}\mathbf{W}^{(l+1)})\odot\varphi'(\mathbf{Z}^{(l)})$ and the gradients are $\boldsymbol\Delta^{(l)\top}\mathbf{A}^{(l-1)}$ (Theorem 15.1); the implementation agrees with central differences to $6\times10^{-8}$ for tanh, ReLU and sigmoid and with PyTorch's autograd to $4\times10^{-17}$ in double precision. The gradient with respect to all the parameters costs $2.1$ to $2.7$ times a forward pass; forward mode would need one pass per parameter (a ratio of $4\times10^{-4}$ for the $4810$ parameters of the $64$–$64$–$10$ network, $10^{-6}$ for $2.9$ million).
# - **Signals and initialization (Section 15.3).** A product of layers vanishes or explodes exponentially in the depth. For ReLU the second moment of the pre-activations is multiplied by $n\sigma_w^2/2$ per layer (Proposition 15.3): $\tfrac12$ for the variance $1/n$ and $\tfrac16$ for the default $1/(3n)$ of `nn.Linear`, as measured ($6\times10^{-2}$ and $7\times10^{-4}$ at the fifth layer against the predicted $6\times10^{-2}$ and $8\times10^{-4}$); He ($2/n$) keeps it between $1$ and $2.2$ over $40$ layers. In a $30$-layer sigmoid network the first-layer gradient is $3\times10^{-15}$ with He and $2\times10^{-25}$ with the default, against $0.3$ to $0.7$ at the last layer; tanh with Glorot and ReLU with He keep all the layers within one order of magnitude.
# - **Optimizers (Section 15.4).** Adam's first step is $\eta\,\mathbf{g}/(|\mathbf{g}|+\varepsilon)$, of length $\eta$ in every coordinate (Proposition 15.4). Momentum replaces $\kappa$ by $\sqrt\kappa$: multiplying one column of the Diabetes data by $10$ raises $\kappa$ from $470$ to $11{,}740$, gradient descent from $3059$ to $76{,}386$ steps and the heavy ball from $202$ to $1103$. On the Rosenbrock valley, within $3000$ steps the heavy ball ($4\times10^{-24}$), Adam ($10^{-20}$) and Nesterov ($10^{-12}$) reach the minimum to rounding error or close to it, while SGD and RMSprop stay at $2\times10^{-3}$ and $3\times10^{-3}$. Coupled weight decay in Adam shrinks a quiet weight to $0.0004$ and a loud one only to $0.969$; AdamW shrinks both to $0.7395$ (Proposition 15.5). The best learning rate is $10^{-3}$ for Adam, $10^{-2}$ for AdamW, $0.1$ for SGD with momentum and at least $0.3$ for SGD; tuned, the five optimizers are within $0.073$ to $0.090$ of validation loss.
# - **Regularization (Section 15.5).** Dropout on a linear model is the loss plus the ridge penalty $\frac p{1-p}\sum_jw_j^2x_j^2$ (Proposition 15.6; exact to $4\times10^{-14}$ over all $64$ masks). On the $85{,}002$-parameter network, test accuracies lie between $0.980$ and $0.985$ whatever the regularizer and cannot rank them; the validation loss is lowest with dropout ($0.045$, and $0.041$ with weight decay, against $0.060$) and choosing the epoch alone gains $0.020$. After training, the $\ell_1$ network keeps $0.934$ of accuracy with $90\%$ of its weights removed, against $0.547$ for the unregularized one.
# - **Normalization and skip connections (Section 15.6).** The gradient of batch normalization is (15.9) (checked to $3\times10^{-9}$); the loss is invariant to the scale of the weights in front of it, so the gradient is orthogonal to the weights (Proposition 15.8). A residual block has the Jacobian $\mathbf{I}+\mathbf{J}$ (Proposition 15.9). At $32$ layers the plain network with the default initialization is at chance ($0.102$, first-to-last gradient ratio $6\times10^{-11}$), with He it is at $0.946$, batch normalization fails ($0.268$, gradient ratio $154$), the unscaled residual network reaches $0.614$ and the residual network with the branch scaled by $1/\sqrt D$ keeps $0.964$ (against $0.974$ at two layers).
# - **Overparameterization (Section 15.7).** A $26{,}122$-parameter network fits $1077$ random labels perfectly and has a test accuracy of $0.11$; at width $512$ the training accuracy reaches $1$ in $6$ epochs with true labels and in $42$ with random ones. With a quarter of the labels random the network memorizes them and still has $0.841$ on the test set. Capacity alone does not explain generalization (Section 3.10.3).
# - **Practice (Sections 15.8 and 15.9).** The initial loss must be near $\ln K$; a network that cannot overfit one batch has a bug (four bugs give four different curves, and a flat loss at the entropy of the labels is a network that ignores its inputs). Clipping at a threshold below the typical gradient norm ($8$ to $20$ here) normalizes the steps instead of protecting from spikes. Single pixels have permutation importance below $0.001$ for $50$ of $64$ pixels, while shuffling all of them costs $0.885$: importance is not additive. A linear classifier on $k$-means features ($0.982$) is within one image of the same classifier on the learned hidden layer ($0.984$). The same seed gives identical results on the same machine and not across devices; a GPU (RTX 4060 Ti) was slower than a CPU with $28$ logical cores for widths up to $256$, $2$ to $3$ times faster at $1024$ and $4$ to $7$ times at $4096$.
#
# :::{admonition} Training a deep network: what to do
# :class: tip
# | situation | start with | reason |
# |---|---|---|
# | the weights | He (`kaiming_normal_`) for ReLU, Glorot (`xavier_normal_`) for tanh, zero biases; the default only for shallow networks | the default $1/(3n)$ divides the signal of a ReLU network by $6$ per layer (Section 15.3) |
# | the first check | the initial loss close to $\ln K$; overfit one batch of $32$ | the cheapest tests of the code and of the initialization (Section 15.8.1) |
# | the optimizer | Adam or AdamW at $10^{-3}$; SGD with momentum $0.9$ needs a search from $10^{-2}$ to $1$ | the best learning rate depends on the method by two orders of magnitude (Section 15.4.7) |
# | the learning rate | a constant rate first; a cosine decay if the peak rate is large | schedules changed little at $10^{-3}$; at $10^{-2}$ the cosine lowered the validation loss ($0.060$ against $0.071$) and the step decay did not (Exercise 15.8) |
# | weight decay | AdamW (decoupled), not `weight_decay` of Adam | the coupled penalty is normalized by the adaptive step (Section 15.4.4) |
# | overfitting | choose the epoch by the validation loss, then dropout $0.2$ to $0.5$ and a weight decay | dropout lowered the validation loss most; early stopping is free (Section 15.5.2) |
# | depth | batch norm or a scaled residual branch ($1/\sqrt D$); check the gradient of the first and the last layer | the unscaled variants failed at $16$ to $32$ layers (Section 15.6.2) |
# | a diverging loss | lower the rate; clip the gradient norm above its typical value | a threshold below the typical norm only slows the training (Section 15.8.2) |
# | the device | the CPU for small networks, `DEVICE` with a CPU fallback for large ones | a GPU lost to the CPU up to width $256$ (Section 15.9) |
# | comparing runs | five seeds, the same device, the mean and the spread of the test score and of the loss | equal accuracies can hide different models (Section 15.8.5) |
# :::
#
# ### Data sources
#
# - *Digits*: E. Alpaydin and C. Kaynak, "Optical Recognition of Handwritten Digits", UCI Machine Learning Repository (1998). Bundled with scikit-learn; $1797$ images, pixels divided by $16$, the stratified $1347/450$ split of the earlier chapters with the $1347$ training images divided into $1077$ for training and $270$ for validation. Used in Sections 15.2.2, 15.3.3 and 15.4 to 15.9.
# - *Diabetes*: B. Efron, T. Hastie, I. Johnstone and R. Tibshirani, "Least angle regression", *Annals of Statistics* 32(2), 407–499 (2004). Bundled with scikit-learn; the $442$ patients and $10$ features, for the Hessian of Section 15.4.2.
# - *Constructed data* (flagged in the text): the Gaussian inputs of the signal experiment of Section 15.3.3, the Rosenbrock function of Section 15.4.3, the gradients of Sections 15.4.1 and 15.4.4, the six-input model of Section 15.5.1, the random matrices of Section 15.6.1, the small network of Section 15.2.4 and the labels replaced by random ones in Section 15.7; each is a feature of the experiment and not a property of any real data set.
#
# ### Further reading
#
# - D. E. Rumelhart, G. E. Hinton and R. J. Williams, "Learning representations by back-propagating errors", *Nature* 323, 533–536 (1986), and S. Linnainmaa, *The representation of the cumulative rounding error of an algorithm as a Taylor expansion of the local rounding errors*, Master's thesis, University of Helsinki (1970), for the origin of Section 15.2; A. G. Baydin, B. A. Pearlmutter, A. A. Radul and J. M. Siskind, "Automatic differentiation in machine learning: a survey", *Journal of Machine Learning Research* 18(153), 1–43 (2018), for the forward and reverse modes of Section 15.2.3.
# - S. Hochreiter, *Untersuchungen zu dynamischen neuronalen Netzen*, diploma thesis, Technische Universität München (1991), and Y. Bengio, P. Simard and P. Frasconi, "Learning long-term dependencies with gradient descent is difficult", *IEEE Transactions on Neural Networks* 5(2), 157–166 (1994), for the vanishing gradient; R. Pascanu, T. Mikolov and Y. Bengio, "On the difficulty of training recurrent neural networks", *Proceedings of the 30th International Conference on Machine Learning* (2013), for the clipping of Section 15.8.2.
# - Y. LeCun, L. Bottou, G. B. Orr and K.-R. Müller, "Efficient BackProp", in *Neural Networks: Tricks of the Trade*, Springer, 1998, 9–50; X. Glorot and Y. Bengio, "Understanding the difficulty of training deep feedforward neural networks", *Proceedings of the 13th International Conference on Artificial Intelligence and Statistics* (2010), 249–256; K. He, X. Zhang, S. Ren and J. Sun, "Delving deep into rectifiers: surpassing human-level performance on ImageNet classification", *IEEE International Conference on Computer Vision* (2015), 1026–1034, for the initializations of Section 15.3.2.
# - B. T. Polyak, "Some methods of speeding up the convergence of iteration methods", *USSR Computational Mathematics and Mathematical Physics* 4(5), 1–17 (1964); I. Sutskever, J. Martens, G. Dahl and G. Hinton, "On the importance of initialization and momentum in deep learning", *Proceedings of the 30th International Conference on Machine Learning* (2013); D. P. Kingma and J. Ba, "Adam: a method for stochastic optimization", *International Conference on Learning Representations* (2015); I. Loshchilov and F. Hutter, "Decoupled weight decay regularization", *International Conference on Learning Representations* (2019), for Proposition 15.5; I. Loshchilov and F. Hutter, "SGDR: stochastic gradient descent with warm restarts", *International Conference on Learning Representations* (2017), for the cosine schedule.
# - N. Srivastava, G. Hinton, A. Krizhevsky, I. Sutskever and R. Salakhutdinov, "Dropout: a simple way to prevent neural networks from overfitting", *Journal of Machine Learning Research* 15, 1929–1958 (2014); S. Wager, S. Wang and P. Liang, "Dropout training as adaptive regularization", *Advances in Neural Information Processing Systems* 26 (2013), for the connection of Proposition 15.6 with an adaptive ridge penalty.
# - S. Ioffe and C. Szegedy, "Batch normalization: accelerating deep network training by reducing internal covariate shift", *Proceedings of the 32nd International Conference on Machine Learning* (2015), 448–456; J. L. Ba, J. R. Kiros and G. E. Hinton, "Layer normalization", arXiv:1607.06450 (2016); S. Santurkar, D. Tsipras, A. Ilyas and A. Madry, "How does batch normalization help optimization?", *Advances in Neural Information Processing Systems* 31 (2018), on why it helps; G. Yang, J. Pennington, V. Rao, J. Sohl-Dickstein and S. S. Schoenholz, "A mean field theory of batch normalization", *International Conference on Learning Representations* (2019), for the gradient explosion of Section 15.6.2; K. He, X. Zhang, S. Ren and J. Sun, "Deep residual learning for image recognition", *IEEE Conference on Computer Vision and Pattern Recognition* (2016), 770–778.
# - C. Zhang, S. Bengio, M. Hardt, B. Recht and O. Vinyals, "Understanding deep learning requires rethinking generalization", *International Conference on Learning Representations* (2017), for Section 15.7; C. Guo, G. Pleiss, Y. Sun and K. Q. Weinberger, "On calibration of modern neural networks", *Proceedings of the 34th International Conference on Machine Learning* (2017), for Exercise 15.9.
# - A. Karpathy, "A recipe for training neural networks" (2019, karpathy.github.io), for the checklist of Section 15.8.1; I. Goodfellow, Y. Bengio and A. Courville, *Deep Learning*, MIT Press, 2016 (free online), Chapters 8 and 11, for the standard account of the optimization and of the practical methodology.
#
# ## 15.11 Exercises
#
# Difficulty: ★ warm-up, ★★ core, ★★★ challenge. Try each exercise before reading the hint; solutions and detailed outlines are in [Appendix C](../appendices/appendix_c_solutions.ipynb).
#
# ### Manual (analytical) exercises
#
# **Exercise 15.1 ★ — Backpropagation by hand.** A network with two inputs, two ReLU hidden units and one linear output has $\mathbf{W}_1=\begin{pmatrix}1&-1\\0.5&1\end{pmatrix}$, $\mathbf{b}_1=(0,-1)^\top$, $\mathbf{w}_2=(2,-1)^\top$, $b_2=0.5$, and the loss $\tfrac12(\hat y-y)^2$ on the example $\mathbf{x}=(1,2)^\top$, $y=1$. (a) Compute the forward pass and the loss. (b) Compute the error signals and all the gradients with (15.1) and (15.2). (c) Take one gradient step with the learning rate $0.1$ and compute the new loss. (d) Which hidden unit receives no gradient from this example, and what does this say about a unit that is inactive on every training example?
#
# *Hint.* The slope of the ReLU is $1$ where $z>0$ and $0$ elsewhere; the output layer has no activation.
#
# **Exercise 15.2 ★★ — The variance of a leaky ReLU network.** The activation is $\varphi(z)=z$ for $z>0$ and $\varphi(z)=az$ for $z\le0$. (a) For a pre-activation $z$ symmetric about $0$ with $\mathbb{E}\,z^2=q$, show that $\mathbb{E}\,\varphi(z)^2=\tfrac{1+a^2}2q$. (b) Deduce the weight variance that keeps the second moment constant from layer to layer, in terms of $n_\mathrm{in}$ and $a$. (c) Show that the default initialization of `nn.Linear`, uniform on $[-1/\sqrt{n_\mathrm{in}},1/\sqrt{n_\mathrm{in}}]$, is this choice for $a=\sqrt5$, and compute the factor by which the second moment of a plain ReLU network ($a=0$) is multiplied per layer with that default. (d) Why is the backward signal multiplied by the same factor?
#
# *Hint.* (a) Split the expectation at $z=0$; each half has probability $\tfrac12$ by symmetry. (c) The variance of a uniform variable on $[-b,b]$ is $b^2/3$.
#
# **Exercise 15.3 ★★ — Two forms of momentum.** PyTorch's `SGD(lr=η, momentum=μ)` computes $\mathbf{u}_t=\mu\mathbf{u}_{t-1}+\mathbf{g}_t$ and $\theta_t=\theta_{t-1}-\eta\mathbf{u}_t$. The heavy ball of Chapter 7 is $\mathbf{v}_t=\beta\mathbf{v}_{t-1}-\eta\mathbf{g}_t$, $\theta_t=\theta_{t-1}+\mathbf{v}_t$. (a) Show that the two give the same sequence $\theta_t$ when the learning rate is constant, with $\beta=\mu$ and $\mathbf{v}_t=-\eta\mathbf{u}_t$. (b) The learning rate is divided by $10$ at step $T$. Show that the two forms then differ, say which one keeps the velocity it had accumulated and which one rescales it, and give the ratio of the first steps after $T$. (c) For the quadratic $\tfrac12\theta^\top\mathrm{diag}(1,10)\theta$ from $\theta_0=(1,1)$ with $\mu=0.9$, compare the two forms numerically for $50$ steps at $0.02$ followed by $50$ steps at $0.002$.
#
# *Hint.* In the PyTorch form the velocity $\mathbf{u}$ is in units of gradients, and $\eta$ multiplies the whole of it at every step.
#
# **Exercise 15.4 ★★ — Adam and the scale of the loss.** (a) Show that if the loss is multiplied by $c>0$, the updates of Adam change only through $\varepsilon$ (they are unchanged for $\varepsilon=0$), while those of SGD are multiplied by $c$. (b) Suppose the gradient of a coordinate is $g_t=m+s\,\xi_t$ with independent $\xi_t$ of mean $0$ and variance $1$. In the stationary regime $\hat m\approx m$ and $\hat v\approx m^2+s^2$: show that the step of Adam is $\approx\eta\,m/\sqrt{m^2+s^2}$, and compute it for $(m,s)=(1,0)$, $(1,1)$, $(1,10)$ and $(0.1,1)$. (c) What does the result say about the length of the steps of Adam near a minimum, where $m\to0$ and $s$ stays fixed?
#
# *Hint.* (b) $\mathbb{E}\,g^2=m^2+s^2$. For (c), recall the behavior of RMSprop on the Rosenbrock valley.
#
# **Exercise 15.5 ★★ — Dropout on one feature.** A model $\hat y=wx\xi$ with $\mathbb{P}(\xi=1/(1-p))=1-p$ and $\mathbb{P}(\xi=0)=p$ is trained on the data $x=(1,2,3)$, $y=(1.1,1.9,3.2)$. (a) Write the expected loss over the mask and minimize it in $w$ for a general $p$. (b) Compute the least-squares and the dropout solutions for $p=0.5$. (c) Express the result as a ridge regression with the penalty $\lambda$ and find $\lambda$. (d) Why is the factor $1/(1-p)$ used in training, and what must be done at test time if it is omitted?
#
# *Hint.* Use (15.7) summed over the three examples.
#
# **Exercise 15.6 ★★★ — Batch normalization on a batch of two.** (a) Let $m=2$ and $\varepsilon=0$. Show that $\hat Z=(\mathrm{sign}(Z_1-Z_2),\,-\mathrm{sign}(Z_1-Z_2))$, whatever the values. (b) Deduce the gradient of the loss with respect to $Z_1$ and $Z_2$, and verify it with (15.9). (c) For a general batch of size $m$ show from (15.9) that the gradient with respect to the column of pre-activations is orthogonal to $\mathbf{1}$ and to $\hat Z$, so that it lives in a space of dimension $m-2$; what does this say about batches of $2$, $3$ or $4$ examples?
#
# *Hint.* (a) $\mu=(Z_1+Z_2)/2$ and $\sigma=|Z_1-Z_2|/2$. (c) Multiply (15.9) by $\mathbf{1}^\top$ and by $\hat Z^\top$.
#
# ### Python (computational) exercises
#
# The Python exercises use the data, the function `make_mlp` and the functions `fit`, `run_seeds` and `summarize` of Section 15.4.6; each network is trained with the selection of the epoch by the validation loss, on the CPU.
#
# **Exercise 15.7 ★★ — The initialization of a 20-layer network.** Train networks with $20$ hidden layers of width $64$ with ReLU and with tanh, for each of the three initializations of `make_mlp` (`"default"`, `"he"`, `"glorot"`), Adam at $10^{-3}$, $30$ epochs and three seeds. (a) Report the initial loss and the ratio of the gradient norms of the first and the last weight matrix at initialization. (b) Report the validation loss and the test accuracy. (c) Which results follow from the variance recursions of Section 15.3.2, and which does the recursion not predict? For equal widths Glorot gives the variance $1/n$.
#
# *Hint.* Keep the model before training and call `loss.backward()` on one pass over the training set; the gradient of a block is `block.lin.weight.grad`.
#
# **Exercise 15.8 ★★ — Learning-rate schedules.** Train the $64$–$256$–$256$–$10$ network (He initialization) with AdamW (weight decay $0.01$), $60$ epochs and five seeds, with a constant rate, the step decay of Section 15.4.5, the cosine and a warm-up of $5$ epochs followed by the cosine, for the peak rates $10^{-3}$ and $10^{-2}$. (a) Report the validation loss at the selected epoch, the selected epoch and the test accuracy. (b) For which peak rate does the schedule matter? (c) Does the warm-up help?
#
# *Hint.* `fit` accepts a function `sched(opt, step)` that sets `opt.param_groups[i]["lr"]` before each step; the table of rates of `schedule` has one value per step, with $34$ steps per epoch.
#
# **Exercise 15.9 ★★ — Temperature scaling.** Train the $64$–$256$–$256$–$10$ network without regularization for $120$ epochs and keep the weights of the **last** epoch (`keep_best=False`), five seeds. (a) Find the temperature $T>0$ that minimizes the cross-entropy of the validation logits divided by $T$. (b) Report $T$, the test accuracy, the test cross-entropy and the ECE before and after the scaling. (c) Why does the accuracy not change, and what does $T>1$ say about the network?
#
# *Hint.* A grid of $400$ values of $T$ between $0.3$ and $20$, equally spaced on a logarithmic scale, is enough. The ECE uses ten bins of confidence.
#
# **Exercise 15.10 ★★★ — Batch size and normalization.** Train a plain network with $8$ hidden layers of width $64$ (He initialization), without normalization, with batch normalization and with layer normalization, for the batch sizes $4$, $16$, $32$ and $128$, Adam at $10^{-3}$, $40$ epochs and three seeds. (a) Report the validation loss, the selected epoch and the test accuracy. (b) At which batch size does batch normalization fail, and why does layer normalization not? (c) What is confounded with the batch size in this design, and how would you remove the confound?
#
# *Hint.* For (b) use the result of Exercise 15.6. For (c) count the number of updates per epoch.
#
# ## What comes next
#
# Chapter 15 answered the questions that Chapter 14 left open. It derived backpropagation for any depth and explained why signals and gradients vanish or explode and how the initialization prevents it; it compared the optimizers and their learning rates on a valley, a quadratic and a network; it separated the regularizers (weight decay, dropout, the choice of the epoch) and showed that coupled and decoupled decay differ; it gave normalization and skip connections their place, and it showed, with random labels, that the capacity of a network alone does not explain why it generalizes. It also set out the practice: the diagnostics, the gradient clipping, the reproducibility, and the use of a GPU, with the CPU as the fallback.
#
# The networks of Chapters 14 and 15 treat the $64$ pixels of a digit as $64$ unrelated numbers. A convolutional network gives them the structure of an image: the same small filter is applied at every position, so that a feature learned in one corner is available everywhere, and the number of weights does not grow with the size of the picture. Chapters 16 and 17 build such networks, train them on images that are large enough for the GPU to pay (the first experiment in which a network clearly beats the RBF machine of Chapter 9 on a real data set), and use the `DEVICE` of Section 15.1 in all their code with the CPU fallback. They will also need `torchvision`, whose installation is described in Chapter 16.
