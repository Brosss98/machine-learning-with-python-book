# %% [markdown]
# # Chapter 16 — Convolutional Networks I: Convolution and Architectures
#
# Chapters 14 and 15 treated the $64$ pixels of a digit as $64$ unrelated numbers. A network that reads a picture this way has to learn, separately for every position, what a stroke looks like, and it cannot use the fact that the pixel at row $3$ is the neighbor of the pixel at row $4$: shuffle the columns of the data matrix with a fixed permutation, and nothing changes for it. This chapter builds the layer that uses the structure of an image, the **convolution**, and it does so in the order of the book: first the mathematics (what the operation is, what it commutes with, how a gradient flows through it, what a stack of them can see), then the implementation in NumPy, checked against finite differences, then PyTorch, and finally experiments on two real data sets, the $8\times8$ Digits of the previous chapters and the $28\times28$ clothing images of Fashion-MNIST, with the usual protocol (five or three seeds, the epoch chosen on the validation loss, the test set used once per model). It is the first chapter whose experiments run on `DEVICE`: they use the GPU when there is one and fall back to the CPU otherwise.
#
# The chapter has a thread: *what does a convolutional network assume, and what does the assumption buy?* The assumption, listed in the table of Section 3.9, is that patterns are local and the same everywhere in the image. Section 16.2 shows that the methods of Chapters 4 to 15 do not make it; Section 16.4 shows that it follows from a symmetry, so that it is not an arbitrary design choice; and Sections 16.8 to 16.11 measure what it is worth, including where it is not worth much.
#
# ## 16.1 Objectives, installation and setup
#
# After this chapter you should be able to:
#
# 1. show that the classical methods and the multilayer perceptron are blind to the arrangement of the pixels, and say which two properties of images they ignore;
# 2. define the convolution of a multichannel image with a bank of filters, with padding, stride and dilation, give the size of the output and count the parameters and the multiply–adds of a layer;
# 3. derive the convolution from a symmetry: it is equivariant to translations, and every linear map that commutes with the translations of a periodic image is a convolution (Theorem 16.3);
# 4. compute the receptive field of a unit in a stack of layers and say what pooling and stride do to it;
# 5. derive the gradients of a convolution and of a max pooling, implement them in NumPy and check them against finite differences and against automatic differentiation;
# 6. build, train and compare convolutional networks and multilayer perceptrons with PyTorch on `DEVICE`, with the same protocol and a matched budget;
# 7. measure the effect of the ingredients of an architecture on Fashion-MNIST: pooling or stride, normalization, global average pooling, the size of the filters, the depth with and without skip connections, depthwise separable convolutions, and data augmentation;
# 8. time the same network on the CPU and on the GPU, and say what reproducibility means for convolutions.
#
# :::{admonition} How to read this chapter
# :class: note
# Sections 16.2 to 16.6 and the first part of 16.7 are NumPy, small and fast, on the $8\times8$ Digits; they contain the mathematics and the from-scratch code, and a reader who skips the proofs can still follow the experiments. From Section 16.7 on the code is PyTorch. The experiments of Sections 16.8 to 16.12 use Fashion-MNIST, which is downloaded once by `torchvision` ($\approx30$ MB) the first time the notebook runs, and they are the slowest of the book so far: the numbers printed in the text come from one execution on a machine with a GPU (an NVIDIA RTX 4060 Ti), which takes about $31$ minutes in all, and on a CPU the same cells take several times longer. A re-execution on a GPU changes the last digits of the tables (Section 16.12). Every training cell has the protocol and the number of epochs in its first lines, so that it can be shortened.
# :::
#
# ### 16.1.1 Installing torchvision
#
# `torchvision` is the companion package of PyTorch. It provides the standard image data sets (it downloads the ones used here), pre-defined models and image transformations. Its version has to match that of `torch`, and the safest way to ensure it is to install the two in one command, with the **same options** as in Section 14.7.1:
#
# ```bash
# # Windows and macOS: the default wheels (on Windows these are CPU builds; on macOS they can use the Apple GPU)
# pip install torch torchvision
#
# # Linux, CPU only
# pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
#
# # an NVIDIA GPU on Windows or Linux: the selector at pytorch.org prints the index of your CUDA version, for example
# pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
# ```
#
# If `torch` is already installed, give the same `--index-url` that was used for it: installing `torchvision` alone from the default index can pair a CPU build of one package with a CUDA build of the other. To check, import both and print their versions, as the next cell does. Only the data sets of `torchvision` are used in this chapter; its pre-trained models are introduced in Chapter 17.

# %%
import copy
import math
import platform
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from scipy import signal
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import torchvision
except ImportError:           # only the Fashion-MNIST sections need it
    torchvision = None

SEED = 42
BLUE, ORANGE, GREEN = "#0072B2", "#E69F00", "#009E73"
VERMILION, SKY, PURPLE = "#D55E00", "#56B4E9", "#CC79A7"
plt.rcParams.update({"figure.dpi": 110, "figure.figsize": (6.4, 4.0), "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25, "font.size": 11, "axes.titlesize": 12, "axes.labelsize": 11})
warnings.filterwarnings("ignore", category=UserWarning)

# From this chapter on, the training code runs on the GPU when there is one (NVIDIA, or Apple with `mps`) and on the CPU otherwise.
if torch.cuda.is_available():
    DEVICE = torch.device("cuda")
elif getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
else:
    DEVICE = torch.device("cpu")
CPU = torch.device("cpu")

print(f"Python {platform.python_version()}, NumPy {np.__version__}, PyTorch {torch.__version__}, torchvision {torchvision.__version__ if torchvision else 'not installed'}")
print("DEVICE:", DEVICE, "|", torch.cuda.get_device_name(0) if DEVICE.type == "cuda" else "no GPU used")
_ = torch.manual_seed(SEED)

# %% [markdown]
# The data of the first sections are the Digits of Chapters 4 to 15, with the same splits: $1347$ training images and $450$ test images (the split of Chapters 6 and 9), and the $1347$ training images divided into $1077$ for training and $270$ for validation (the split of Chapters 14 and 15). Each image is an array of $8\times8$ gray levels, divided by $16$ so that they lie in $[0,1]$. Up to now they were flattened to a vector of $64$ numbers; from here on we keep the two dimensions.

# %%
dg = load_digits()
Xd_trf, Xd_te, yd_trf, yd_te = train_test_split(dg.data / 16, dg.target, test_size=0.25, random_state=SEED, stratify=dg.target)
Xd_tr, Xd_va, yd_tr, yd_va = train_test_split(Xd_trf, yd_trf, test_size=0.2, random_state=SEED, stratify=yd_trf)
IM_tr, IM_va, IM_te = (a.reshape(-1, 8, 8) for a in (Xd_tr, Xd_va, Xd_te))     # the same numbers, with the two dimensions kept
print(pd.DataFrame({"Digits": [len(Xd_tr), len(Xd_va), len(Xd_te), IM_tr.shape[1:]]}, index=["train", "validation", "test", "image shape"]).T.to_string())

# %% [markdown]
# ## 16.2 What a dense layer does not know about images
#
# Every method of Chapters 4 to 15 receives an image as a vector $\mathbf{x}\in\mathbb{R}^{64}$, and the first operation of each of them is either a distance, an inner product or a linear map. All three are indifferent to the *order* in which the coordinates are listed, as the following statement makes precise.
#
# :::{admonition} Proposition 16.1 (blindness to a permutation of the pixels)
# :class: tip
# Let $\mathbf{Q}$ be a permutation matrix (more generally, an orthogonal matrix) and replace every input $\mathbf{x}$, in the training and in the test set, by $\mathbf{Q}\mathbf{x}$. Then:
#
# (a) the distances $\|\mathbf{Q}\mathbf{x}-\mathbf{Q}\mathbf{z}\|=\|\mathbf{x}-\mathbf{z}\|$ and the inner products $(\mathbf{Q}\mathbf{x})^\top(\mathbf{Q}\mathbf{z})=\mathbf{x}^\top\mathbf{z}$ do not change, so that $k$-nearest neighbors and every kernel machine with a Gaussian, Laplacian-in-$\ell_2$, linear or polynomial kernel (Chapter 9) make the same predictions;
#
# (b) for an $\ell_2$-regularized linear model, logistic regression or softmax regression, with the penalty $\lambda\|\mathbf{w}\|^2$, the minimizer on the permuted data is $\mathbf{Q}\mathbf{w}^\star$, and the predictions are unchanged;
#
# (c) a multilayer perceptron whose first layer is $\mathbf{W}_1\mathbf{x}+\mathbf{b}_1$ and whose initial weights are drawn independently with the same distribution has, on permuted inputs, the first-layer matrix $\mathbf{W}_1\mathbf{Q}^\top$; if the initial $\mathbf{W}_1$ has the same distribution as $\mathbf{W}_1\mathbf{Q}^\top$ (as for the independent entries of the default initialization), the distribution of the trained network, of its training curves and of its test accuracy is the same.
# :::
#
# *Proof.* (a) is the invariance of the Euclidean norm and of the inner product under an orthogonal map. (b) With the weight vector $\mathbf{w}'=\mathbf{Q}\mathbf{w}$ the scores are $\mathbf{w}'^\top\mathbf{Q}\mathbf{x}=\mathbf{w}^\top\mathbf{x}$ and the penalty is $\|\mathbf{Q}\mathbf{w}\|^2=\|\mathbf{w}\|^2$, so the objective on the permuted data at $\mathbf{Q}\mathbf{w}$ equals the original objective at $\mathbf{w}$; the minimizer, which is unique for a strictly convex objective, is mapped accordingly. (c) The pre-activations are $\mathbf{W}_1\mathbf{Q}^\top(\mathbf{Q}\mathbf{x})=\mathbf{W}_1\mathbf{x}$, the training set is seen as the same set of functions of $\mathbf{W}_1\mathbf{Q}^\top$, and gradient descent, Adam and weight decay act coordinate by coordinate or through norms, so that they commute with the permutation of the columns. $\square$
#
# In other words these methods *learn the geometry of the picture from the data, or never learn it*: nothing in them says that pixel $(3,4)$ is next to pixel $(3,5)$. For the methods of (a) and (b) the proposition predicts that a fixed random permutation of the $64$ pixels changes **no prediction at all**. We check it on the Digits split of Chapter 9, with a softmax regression, a $3$-nearest-neighbors classifier and the Gaussian-kernel SVM of Section 9.6 (the hyperparameters of those chapters).

# %%
perm = np.random.default_rng(SEED).permutation(64)          # one fixed random permutation of the 64 pixels
models = {"softmax regression (C=3.16)": lambda: LogisticRegression(C=3.16, max_iter=5000),
          "3-nearest neighbors": lambda: KNeighborsClassifier(n_neighbors=3),
          "RBF SVM (C=10, gamma=0.316)": lambda: SVC(C=10, gamma=0.316)}
rows = []
for name, make in models.items():
    p0 = make().fit(Xd_trf, yd_trf).predict(Xd_te)
    p1 = make().fit(Xd_trf[:, perm], yd_trf).predict(Xd_te[:, perm])
    rows.append({"method": name, "test accuracy": (p0 == yd_te).mean(), "after permuting the pixels": (p1 == yd_te).mean(), "predictions that differ": int((p0 != p1).sum())})
print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:.4f}"))

# %% [markdown]
# None of the three methods can tell the permuted pictures from the original ones: the test accuracies are the same to the last digit, $0.9711$, $0.9844$ and $0.9889$ (the last is the accuracy of Section 9.6.4), and **no** prediction changes among the $450$ test images, for any of them. The proposition is an exact statement, and the experiment confirms it.
#
# Part (c) is a statement about a distribution, and it is tested in Section 16.8 with a multilayer perceptron: its accuracy on permuted pixels is the same as on the original ones, while that of a convolutional network is not.
#
# ### 16.2.1 What the pictures have that the methods ignore
#
# Two properties of natural images are not used by the methods above.
#
# - **Locality.** The informative structures (a stroke, an edge, a corner) involve a few neighboring pixels, and the values of two pixels are related when they are close and almost unrelated when they are far apart. We measure it on Digits: the absolute correlation of two pixels, averaged over all the pairs at a given distance (the pixels that are always $0$ are left out).
# - **Stationarity (translation).** The same structure can appear anywhere in the picture, and what it is does not depend on where it is: a stroke is a stroke in the upper left and in the lower right. A dense layer has one weight vector per hidden unit, so that a detector of a stroke learned for the upper left corner is useless for the lower right one, and the network has to learn $64$ copies of it, or $784$ for a $28\times28$ picture.

# %%
pix = dg.data / 16
live = pix.std(axis=0) > 0
C = np.corrcoef(pix[:, live], rowvar=False)
rr, cc = np.divmod(np.flatnonzero(live), 8)
dist = np.hypot(rr[:, None] - rr[None, :], cc[:, None] - cc[None, :])
iu = np.triu_indices(live.sum(), k=1)
d_pairs, c_pairs = dist[iu], np.abs(C[iu])
bins = [(1, 1.01), (1.4, 1.5), (2, 2.01), (3, 3.01), (4, 4.5), (5, 6), (6, 10)]
print(pd.DataFrame({"distance (pixels)": [f"{a:g}-{b:g}" if b - a > 0.02 else f"{a:g}" for a, b in bins],
                    "pairs": [int(((d_pairs >= a) & (d_pairs < b)).sum()) for a, b in bins],
                    "mean |correlation|": [c_pairs[(d_pairs >= a) & (d_pairs < b)].mean() for a, b in bins]}).to_string(index=False, float_format=lambda v: f"{v:.3f}"))

# %% [markdown]
# The mean absolute correlation of two pixels $1$ pixel apart is $0.41$; it falls to $0.23$ at distance $1.4$ to $1.5$ (the diagonal neighbors), to $0.15$ at $2$ and to $0.11$ at $3$, and then stays at about $0.09$. Locality is therefore real, and it is concentrated in a neighborhood of two or three pixels. The floor of $0.09$ is not zero: part of what remains is the overall darkness shared by the pixels of one picture, and we do not separate it here.
#
# A dense layer between two images of the same size is also very expensive: a map from $n_\mathrm{in}$ to $n_\mathrm{out}$ values has $n_\mathrm{in}n_\mathrm{out}$ weights. The sizes below are those of a layer that turns an image into another of the same size (and the same number of channels), without the structure of the picture.

# %%
sizes = [("Digits", 1, 8, 8), ("Fashion-MNIST", 1, 28, 28), ("CIFAR-10", 3, 32, 32), ("a photograph (ImageNet size)", 3, 224, 224)]
print(pd.DataFrame([{"image": n, "values": c * h * w, "weights of a dense layer": (c * h * w) ** 2} for n, c, h, w in sizes]).to_string(index=False))

# %% [markdown]
# A dense layer that keeps the size of the image has $4096$ weights for a Digit, $614{,}656$ for a Fashion-MNIST picture, $9{,}437{,}184$ for a CIFAR-10 picture, and $22{,}658{,}678{,}784$ for a photograph of the usual size of $224\times224$ pixels with three channels: about $23$ billion numbers, $90$ GB in single precision, for one layer. The quadratic growth is why no network of the previous chapters could be applied to such a picture, and the structure of the picture is what removes it.
#
# The next section gives a layer with the two properties built in.
#
# ## 16.3 The convolution
#
# ### 16.3.1 Definition
#
# Let $\mathbf{x}\in\mathbb{R}^{H\times W}$ be an image and $\mathbf{w}\in\mathbb{R}^{k_h\times k_w}$ a **filter** (or kernel; this word has nothing to do with the kernels of Chapter 9). The **cross-correlation** of $\mathbf{x}$ with $\mathbf{w}$ at the position $(i,j)$ is the inner product of the filter with the patch of the image that it covers,
#
# $$
# (\mathbf{x}\star\mathbf{w})[i,j]=\sum_{a=0}^{k_h-1}\sum_{b=0}^{k_w-1}w[a,b]\;x[i+a,\;j+b].\tag{16.1}
# $$
#
# What deep learning libraries call a convolution is this operation. The mathematical convolution flips the filter, $\sum w[a,b]\,x[i-a,j-b]$; the two differ by the flip $w[a,b]\to w[k_h-1-a,k_w-1-b]$, which is a change of parameterization that does not matter for a filter that is learned, and we follow the libraries. Equation (16.1) is a *local* linear function of the image (it reads only $k_hk_w$ pixels) and the *same* function at every position (the weights do not depend on $(i,j)$): the two properties of Section 16.2.1.
#
# A layer has several input channels $c=1,\dots,C$ (the three colors of a photograph, or the feature maps of a previous layer) and several filters $o=1,\dots,O$, each with its own bias. With a zero padding of $p$ pixels on each side, a stride $s$ and a dilation $d$, the layer computes
#
# $$
# y[o,i,j]=b_o+\sum_{c=1}^{C}\sum_{a=0}^{k_h-1}\sum_{b=0}^{k_w-1}W[o,c,a,b]\;x[c,\;s\,i+d\,a-p,\;s\,j+d\,b-p],\tag{16.2}
# $$
#
# where $x$ is zero outside the image. The **stride** is the step between two consecutive positions of the filter, the **dilation** is the spacing between the pixels that the filter reads, and the **padding** adds a border. The array $\mathbf{W}$ has $O\,C\,k_hk_w$ weights.
#
# :::{admonition} Proposition 16.2 (size of the output)
# :class: tip
# For a side of length $n$ (the height or the width), a filter of size $k$, padding $p$, stride $s$ and dilation $d$, the output has the side
# $$
# n_\mathrm{out}=\Big\lfloor\frac{n+2p-d\,(k-1)-1}{s}\Big\rfloor+1,\tag{16.3}
# $$
# and the positions of the filter that fit entirely in the padded image are exactly those with $0\le i\le n_\mathrm{out}-1$. With $s=d=1$ and an odd $k$, the padding $p=(k-1)/2$ gives $n_\mathrm{out}=n$ (the convolution is then called "same"), and $p=0$ gives $n-k+1$ ("valid").
# :::
#
# *Proof.* The padded image has $n+2p$ pixels. A filter with dilation $d$ and size $k$ spans $d(k-1)+1$ pixels. Its first pixel can start at the positions $0,s,2s,\dots$, and the filter fits if $s\,i+d(k-1)\le n+2p-1$, that is $i\le(n+2p-d(k-1)-1)/s$; the number of integers $i\ge0$ satisfying this is the right side of (16.3). For $s=d=1$, $n_\mathrm{out}=n+2p-k+1$, which equals $n$ for $p=(k-1)/2$. $\square$
#
# ### 16.3.2 Implementation: from the definition to a matrix product
#
# The first implementation follows (16.2) with loops; it is slow and it is the reference. The fast one uses the **im2col** idea: copy the patch covered by the filter at every position into a column, so that the output is a single matrix product, $\mathbf{Y}=\mathbf{W}_\mathrm{mat}\mathbf{X}_\mathrm{col}$ with $\mathbf{W}_\mathrm{mat}$ of shape $O\times Ck_hk_w$ and $\mathbf{X}_\mathrm{col}$ of shape $Ck_hk_w\times H_\mathrm{out}W_\mathrm{out}$. This is how most libraries run a convolution on a CPU, and it is the reason why the cost of a convolutional layer is that of a dense one on patches. The array layout is `(N, C, H, W)`, as in PyTorch.

# %%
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


rng = np.random.default_rng(SEED)
x = rng.standard_normal((2, 3, 9, 8))
W = rng.standard_normal((4, 3, 3, 2))
b = rng.standard_normal(4)
errs = []
for p, s, d in [(0, 1, 1), (1, 1, 1), (2, 1, 1), (1, 2, 1), (0, 3, 1), (2, 2, 2), (3, 1, 2), (0, 1, 3)]:
    y1, y2 = conv2d_naive(x, W, b, p, s, d), conv2d(x, W, b, p, s, d)
    errs.append({"padding": p, "stride": s, "dilation": d, "output shape": y2.shape[1:],
                 "formula (16.3)": (out_size(9, 3, p, s, d), out_size(8, 2, p, s, d)), "max |loops - matrix product|": np.abs(y1 - y2).max()})
print(pd.DataFrame(errs).to_string(index=False, float_format=lambda v: f"{v:.1e}"))
ref = signal.correlate2d(x[0, 0], W[0, 0], mode="valid")
print("scipy.signal.correlate2d, one channel, valid:", np.abs(ref - conv2d(x[:, :1], W[:1, :1], np.zeros(1))[0, 0]).max())

# %% [markdown]
# For the eight combinations of padding, stride and dilation of the table (on a $9\times8$ image and a $3\times2$ filter, so that the two axes differ) the output has the size given by (16.3), and the product of the matrix of filters with the matrix of patches agrees with the loops to $5\times10^{-15}$ at worst, which is rounding. A one-channel `valid` correlation agrees with `scipy.signal.correlate2d` to $4\times10^{-16}$. From now on `conv2d` is the implementation that we use.
#
# ### 16.3.3 Filters
#
# A filter is a feature detector. The classical hand-made filters of image processing show what the operation does. The **Sobel** filters are responses to a vertical edge and to a horizontal edge (a derivative along one direction, smoothed along the other); their gradient magnitude $\sqrt{(\mathbf{x}\star\mathbf{w}_x)^2+(\mathbf{x}\star\mathbf{w}_y)^2}$ is an outline. A convolutional network does not use these filters; it learns its own, by gradient descent on the loss, as Section 16.7 shows. Figure 16.1 applies them, with a "same" padding, to a digit $8$ of the training set.

# %%
SOBEL_X = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=float)
SOBEL_Y = SOBEL_X.T
BOX = np.full((3, 3), 1 / 9)


def figure_16_1():
    img = IM_tr[np.flatnonzero(yd_tr == 8)[0]]
    fig, axes = plt.subplots(1, 5, figsize=(11.5, 2.6))
    gx = conv2d(img[None, None], SOBEL_X[None, None], np.zeros(1), p=1)[0, 0]
    gy = conv2d(img[None, None], SOBEL_Y[None, None], np.zeros(1), p=1)[0, 0]
    bx = conv2d(img[None, None], BOX[None, None], np.zeros(1), p=1)[0, 0]
    panels = [(img, "image $\\mathbf{x}$", "gray_r", None), (gx, "$\\mathbf{x}\\star\\mathbf{w}_x$ (Sobel, horizontal derivative)", "RdBu_r", "sym"),
              (gy, "$\\mathbf{x}\\star\\mathbf{w}_y$ (Sobel, vertical derivative)", "RdBu_r", "sym"), (np.hypot(gx, gy), "gradient magnitude", "gray_r", None),
              (bx, "$3\\times3$ box filter (average)", "gray_r", None)]
    for ax, (a, title, cmap, mode) in zip(axes, panels):
        lim = np.abs(a).max() if mode == "sym" else None
        ax.imshow(a, cmap=cmap, vmin=-lim if lim else None, vmax=lim)
        ax.set_title(title, fontsize=8.5); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    plt.tight_layout()
    plt.show()


figure_16_1()

# %% [markdown]
# Figure 16.1 applies three fixed filters of $9$ numbers each to a digit $8$. The two Sobel filters answer where the intensity changes from left to right and from top to bottom, with a sign (red and blue), so that the strokes appear as pairs of edges of opposite signs; the magnitude of the pair is an outline of the digit; the box filter averages and blurs it. These filters were designed by people. A convolutional network learns its filters from the data by the gradient of Section 16.6, and Figure 16.4 shows the filters that a small network learns for the same images.
#
# ### 16.3.4 What a convolutional layer costs
#
# The number of parameters of the layer (16.2) is $O\,(C\,k_hk_w+1)$ and does not depend on the size of the image: the weights are shared by all the positions. The number of **multiply–adds** (the usual measure of computation; a multiply–add is two floating-point operations) is $O\,C\,k_hk_w\,H_\mathrm{out}W_\mathrm{out}$, because the same $Ck_hk_w$ products are computed at each of the $H_\mathrm{out}W_\mathrm{out}$ positions of each of the $O$ filters. A dense layer with the same input and output shapes needs $(CHW)(O\,H_\mathrm{out}W_\mathrm{out})$ weights and as many multiply–adds. Parameters and computation therefore do not behave in the same way:
#
# $$
# \#\text{parameters}=O\,(C\,k_hk_w+1),\qquad \#\text{multiply–adds}=O\,C\,k_hk_w\,H_\mathrm{out}W_\mathrm{out}.\tag{16.4}
# $$

# %%
def layer_costs(name, C, O, k, H, W, p=0, s=1, d=1):
    Ho, Wo = out_size(H, k, p, s, d), out_size(W, k, p, s, d)
    params, macs = O * (C * k * k + 1), O * C * k * k * Ho * Wo
    dense = (C * H * W) * (O * Ho * Wo)
    return {"layer": name, "output": f"{O}x{Ho}x{Wo}", "conv parameters": params, "conv multiply-adds": macs, "dense weights (same shapes)": dense,
            "dense / conv parameters": dense / params, "dense / conv multiply-adds": dense / macs}


print(pd.DataFrame([layer_costs("Digits: 1 -> 8, 3x3, same", 1, 8, 3, 8, 8, p=1),
                    layer_costs("Fashion-MNIST: 1 -> 16, 3x3, same", 1, 16, 3, 28, 28, p=1),
                    layer_costs("Fashion-MNIST: 16 -> 32, 3x3, same", 16, 32, 3, 28, 28, p=1),
                    layer_costs("ResNet stem: 3 -> 64, 7x7, stride 2, pad 3", 3, 64, 7, 224, 224, p=3, s=2)]).to_string(index=False, float_format=lambda v: f"{v:,.1f}"))

# %% [markdown]
# The convolutional layers have $80$ parameters for the Digits, $160$ and $4640$ for the two layers of the Fashion-MNIST network, and $9472$ for the first layer of a ResNet. A dense layer with the same input and output shapes would have $410$, $61{,}466$, $67{,}824$ and $12{,}758{,}265$ times more weights. The ratio of the multiply–adds is smaller, and it does not depend on the number of channels or on the stride: it is $HW/(k_hk_w)$, the number of positions of the input over the size of the filter, that is $64/9=7.1$ for the Digits, $784/9=87.1$ for the two $28\times28$ layers and $224^2/7^2=1024$ for the ResNet stem. The reason is that the dense layer computes, at each of the $H_\mathrm{out}W_\mathrm{out}$ output positions, a product with *all* the input values, and the convolution only with the $k_hk_w$ values of the neighborhood. The convolution saves parameters because it shares them, and saves computation because it is local: these are two different savings.

# %% [markdown]
# ## 16.4 Where the convolution comes from: a symmetry
#
# The convolution was introduced as a local linear map with shared weights. This section shows that it is also *forced* by a symmetry: if a linear layer must treat all translations of a picture in the same way, it is a convolution.
#
# ### 16.4.1 Equivariance
#
# A map $f$ is **equivariant** to a transformation $T$ if transforming the input and then applying $f$ gives the same result as applying $f$ and then transforming the output, $f(T\mathbf{x})=T f(\mathbf{x})$. It is **invariant** if $f(T\mathbf{x})=f(\mathbf{x})$. Let $T_{u,v}$ be the circular translation of an $H\times W$ image by $u$ rows and $v$ columns, $(T_{u,v}\mathbf{x})[i,j]=x[(i-u)\bmod H,\,(j-v)\bmod W]$. Real images are not periodic, and the border needs a convention; we first take the periodic one, which is the exact version, and then say what the zero padding changes.
#
# :::{admonition} Theorem 16.3 (translation equivariance of the convolution)
# :class: tip
# Let $C_{\mathbf{w}}$ be the cross-correlation (16.1) with a periodic padding (indices taken modulo $H$ and $W$), stride $1$. Then $C_{\mathbf{w}}(T_{u,v}\mathbf{x})=T_{u,v}\,C_{\mathbf{w}}(\mathbf{x})$ for every image, every filter and every translation; the same holds for a multichannel layer (16.2) with stride $1$ and a bias, and for a composition of such layers and of pointwise nonlinearities. With zero padding, the identity holds exactly for the images whose translated version stays inside the frame with a margin of the size of the filter, and everywhere else except in a band along the border.
#
# **Corollary 16.4.** A convolutional layer with periodic padding followed by a global sum or a global maximum over the positions is **invariant** to circular translations of the image.
# :::
#
# *Proof.* With the notation $\mathbf{y}=C_{\mathbf{w}}(T_{u,v}\mathbf{x})$, $y[i,j]=\sum_{a,b}w[a,b]\,x[(i+a-u)\bmod H,\,(j+b-v)\bmod W]=(C_{\mathbf{w}}\mathbf{x})[i-u,\,j-v]=(T_{u,v}C_{\mathbf{w}}\mathbf{x})[i,j]$. The bias and the sum over channels do not depend on the position, and a pointwise nonlinearity $\varphi$ commutes with the relabelling of the positions, so the statement extends to layers and to compositions. For the corollary, $\sum_{i,j}$ and $\max_{i,j}$ are unchanged when the positions are relabelled. With the zero padding the translated image differs from the periodic one only in the rows and columns that wrap around; if they are zero, the two images coincide, and so do the outputs at the positions whose patches do not reach the border. $\square$
#
# With a stride $s>1$ the layer is equivariant only to the translations that are multiples of $s$: a translation by one pixel moves the sampling grid, and the output is not a translated copy of the original one. This loss of equivariance is the aliasing that Section 16.5 mentions and that Exercise 16.7 measures.

# %%
def circ_conv(x, W, b):
    """A 'same' convolution with a periodic padding (stride 1, odd filter)."""
    return conv2d(x, W, b, p=(W.shape[-1] - 1) // 2, pad_mode="wrap")


def shift(x, u, v):
    return np.roll(x, (u, v), axis=(-2, -1))


rng = np.random.default_rng(SEED)
x = rng.standard_normal((2, 3, 10, 12))
W = rng.standard_normal((4, 3, 3, 3))
b = rng.standard_normal(4)
x0 = np.zeros_like(x)
x0[..., 3:-3, 3:-3] = x[..., 3:-3, 3:-3]                    # an image with a margin of 3 zero pixels
rows = []
for label, xi, fn, (u, v) in [("periodic padding", x, circ_conv, (3, 5)), ("periodic padding", x, circ_conv, (-2, 7)),
                              ("zero padding, image with a zero margin of 3", x0, lambda z, W, b: conv2d(z, W, b, p=1), (2, -1)),
                              ("zero padding, image without margin", x, lambda z, W, b: conv2d(z, W, b, p=1), (2, -1))]:
    d = np.abs(fn(shift(xi, u, v), W, b) - shift(fn(xi, W, b), u, v))
    rows.append({"layer": label, "translation": (u, v), "max |f(Tx) - T f(x)|": d.max(), "positions that differ (of 120, per map)": int((d[0, 0] > 1e-12).sum())})
print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:.1e}"))
y = circ_conv(x, W, b)
print("global sum / global max of the feature maps, original vs translated image (periodic padding):",
      np.abs(y.sum(axis=(2, 3)) - circ_conv(shift(x, 4, 3), W, b).sum(axis=(2, 3))).max(), np.abs(y.max(axis=(2, 3)) - circ_conv(shift(x, 4, 3), W, b).max(axis=(2, 3))).max())

# stride 2: equivariant to even translations only
def conv_s2(z):
    return conv2d(z, W, b, p=1, s=2, pad_mode="wrap")
x12 = rng.standard_normal((1, 3, 12, 12))
y0 = conv_s2(x12)
e_even = np.abs(conv_s2(shift(x12, 2, 2)) - shift(y0, 1, 1)).max()
e_odd = min(np.abs(conv_s2(shift(x12, 1, 1)) - shift(y0, a, c)).max() for a in range(6) for c in range(6))
print(f"stride 2, translation by 2 pixels: error against the output translated by 1: {e_even:.1e}; translation by 1 pixel: smallest error over all output translations: {e_odd:.2f}")

# %% [markdown]
# With the periodic padding the equality $f(T\mathbf{x})=Tf(\mathbf{x})$ holds exactly (the difference is $0$) for the translations $(3,5)$ and $(-2,7)$, and the global sum and maximum of the feature maps are unchanged by a translation (the difference of the sums is $3\times10^{-14}$, rounding; that of the maxima is $0$). With the zero padding, which is what is used in practice, the equality holds exactly if the picture has a margin of zeros wider than the translation and than the radius of the filter (here $3$, against $2$ and $1$), and fails at $66$ of the $120$ positions of each map when the content of the image reaches the border and the translation moves it across, by an error of $11$. For the stride $2$ the equivariance is only for the even translations: a translation of the input by $2$ pixels is a translation of the output by $1$ (the error is $0$), but for a translation by one pixel *no* translation of the output matches, the smallest error over all of them being $15.95$. This is the reason for the care with the strides and the poolings of the next sections.
#
# ### 16.4.2 Linear maps that commute with translations
#
# Conversely, which linear layers are equivariant? The answer is short and it is the reason why the convolution is not an arbitrary choice.
#
# :::{admonition} Theorem 16.5 (the commutant of the translations)
# :class: tip
# Let $\mathbf{A}$ be a real $N\times N$ matrix acting on the images of $H\times W=N$ pixels, and let $\mathbf{S}_1,\mathbf{S}_2$ be the matrices of the circular translations by one row and by one column. Then $\mathbf{A}$ commutes with $\mathbf{S}_1$ and $\mathbf{S}_2$ **if and only if** it is a circular convolution: there is an image $\mathbf{a}$ such that
# $$
# A[(i,j),(i',j')]=a[(i-i')\bmod H,\;(j-j')\bmod W].\tag{16.5}
# $$
# Such matrices form a space of dimension $N$ (against $N^2$ for all matrices). All of them are diagonalized by the discrete Fourier transform: the vector $f_{k,l}[i,j]=e^{2\pi\mathrm{i}(ik/H+jl/W)}$ is an eigenvector of $\mathbf{A}$ with the eigenvalue $\hat a[k,l]=\sum_{m,n}a[m,n]\,e^{-2\pi\mathrm{i}(mk/H+nl/W)}$. In particular two convolutions commute, and the convolution of an image with $\mathbf{a}$ is the pointwise product of the Fourier transforms.
# :::
#
# *Proof.* Let $\mathbf{e}_{i',j'}$ be the basis image with a single $1$ at $(i',j')$; then $\mathbf{e}_{i',j'}=\mathbf{S}_1^{i'}\mathbf{S}_2^{j'}\mathbf{e}_{0,0}$. If $\mathbf{A}$ commutes with the translations, its column $(i',j')$ is $\mathbf{A}\mathbf{e}_{i',j'}=\mathbf{S}_1^{i'}\mathbf{S}_2^{j'}\mathbf{A}\mathbf{e}_{0,0}$, which is the column $\mathbf{a}=\mathbf{A}\mathbf{e}_{0,0}$ translated by $(i',j')$: this is (16.5). Conversely, a matrix of the form (16.5) commutes with $\mathbf{S}_1$ and $\mathbf{S}_2$ because translating the input moves the column and the row indices by the same amount. For the eigenvectors, $(\mathbf{A}f_{k,l})[i,j]=\sum_{i',j'}a[i-i',j-j']\,e^{2\pi\mathrm{i}(i'k/H+j'l/W)}=e^{2\pi\mathrm{i}(ik/H+jl/W)}\sum_{m,n}a[m,n]e^{-2\pi\mathrm{i}(mk/H+nl/W)}$ after the substitution $m=i-i'$, $n=j-j'$. $\square$
#
# With **locality** added (the weights $a[m,n]$ are zero outside a small window), the layer is a convolution with a $k_h\times k_w$ filter. Translation equivariance reduces the number of free parameters from $N^2$ to $N$, and locality from $N$ to $k_hk_w$. We check the dimension of the space of matrices that commute with the translations (the null space of a linear system), the structure (16.5) of its elements and the Fourier diagonalization.

# %%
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


rows = []
for H, Wd in [(1, 6), (1, 8), (3, 4), (4, 4), (5, 6)]:
    dim, viol = commutant(H, Wd)
    rows.append({"image": f"{H}x{Wd}", "pixels N": H * Wd, "all matrices N^2": (H * Wd) ** 2, "commuting with translations": dim, "violation of (16.5)": viol})
print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:.1e}"))

n = 12
a = np.random.default_rng(SEED).standard_normal(n)
Cm = np.array([[a[(i - j) % n] for j in range(n)] for i in range(n)])             # the circulant matrix of (16.5), one dimension
F_k = np.exp(2j * np.pi * np.outer(np.arange(n), np.arange(n)) / n) / np.sqrt(n)    # column k is the Fourier mode f_k
lam = np.fft.fft(a)
xx = np.random.default_rng(1).standard_normal(n)
print("circulant matrix: max |C f_k - fft(a)_k f_k| =", np.abs(Cm @ F_k - F_k * lam[None, :]).max(),
      "| convolution theorem: max |C x - ifft(fft(a) fft(x))| =", np.abs(Cm @ xx - np.fft.ifft(lam * np.fft.fft(xx)).real).max())
print("Digits, 8x8 images: general linear map", 64 ** 2, "weights | commuting with translations", 64, "| local, 3x3 window", 9)

# %% [markdown]
# For the five image sizes the dimension of the space of the matrices that commute with the two translations, computed numerically, is the number $N$ of pixels (against $N^2$ for all the matrices), and the matrix of such a space satisfies (16.5) with a violation of $4\times10^{-15}$ at most. The eigenvalue relation holds on the circulant matrix of size $12$ to $7\times10^{-15}$ and the convolution theorem to $7\times10^{-16}$. For the $8\times8$ Digits the counts are $4096$ weights for a general linear map, $64$ for the translation-equivariant ones and $9$ for a local one with a $3\times3$ window.
#
# Figure 16.2 shows the three kinds of layers on a one-dimensional "image" of $12$ pixels. A dense layer has $144$ independent weights. A **local** layer keeps only the entries within one pixel of the diagonal: $36$ weights, but each position has its own. A **convolution** has three weights, repeated along the diagonals; the first and last rows wrap around because the padding is periodic. The matrix of a convolution is a (banded) circulant matrix, and it is this structure, not an arbitrary choice, that the training of a convolutional network keeps.

# %%
def figure_16_2():
    n = 12
    rng = np.random.default_rng(SEED)
    dense = rng.uniform(0.15, 1.0, (n, n))
    local = np.zeros((n, n)); conv = np.zeros((n, n))
    w = np.array([0.35, 1.0, 0.65])
    for i in range(n):
        for a_, off in enumerate((-1, 0, 1)):
            local[i, (i + off) % n] = rng.uniform(0.15, 1.0)
            conv[i, (i + off) % n] = w[a_]
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.7))
    for ax, M, title in zip(axes, (dense, local, conv), (f"dense: ${n * n}$ weights", f"local, not shared: ${3 * n}$ weights", "convolution: $3$ weights")):
        ax.imshow(np.ma.masked_where(M == 0, M), cmap="Blues", vmin=0, vmax=1.15)
        ax.set_title(title); ax.set_xlabel("input pixel $j$"); ax.set_ylabel("output pixel $i$")
        ax.set_xticks(range(0, n, 3)); ax.set_yticks(range(0, n, 3)); ax.grid(False)
    plt.tight_layout()
    plt.show()


figure_16_2()

# %% [markdown]
# The first matrix has no structure. The second is banded, which is locality, but every row has its own weights. The third is a *circulant* band: all the rows are copies of one another shifted by one position, so that the three numbers of the filter are all there is. This is the matrix that Theorem 16.5 singles out, cut to a band.

# %% [markdown]
# ## 16.5 Pooling, stride and the receptive field
#
# ### 16.5.1 Pooling
#
# A **pooling** layer summarizes each small window of a feature map by one number, with no parameters: the maximum (**max pooling**) or the average (**average pooling**) of the window. With a window of size $k$ and a stride $k$ (the usual $2\times2$ pooling with stride $2$) it divides the height and the width by $k$. It is used for two reasons. The first is cost: the following layers work on a map with $k^2$ times fewer positions. The second is **local invariance**: the maximum of a window does not change if the strongest response moves inside it, so that a small translation of the input changes the pooled map less than it changes the unpooled one. A convolution of stride $s>1$ also reduces the resolution, and a pooling can be replaced by it (Section 16.9 compares the two); the price of both is the loss of exact equivariance noted after Theorem 16.3.
#
# ### 16.5.2 The receptive field
#
# The **receptive field** of a unit is the set of input pixels that can influence it. For a stack of layers along one axis, with kernel $k_l$, stride $s_l$ and dilation $d_l$, define the **jump** $j_l$ as the distance in input pixels between two neighboring units of layer $l$, and $r_l$ as the size of the receptive field of one unit of layer $l$, with $r_0=j_0=1$ for the input.
#
# :::{admonition} Proposition 16.6 (receptive field of a stack of layers)
# :class: tip
# $$
# r_l=r_{l-1}+d_l\,(k_l-1)\,j_{l-1},\qquad j_l=j_{l-1}\,s_l.\tag{16.6}
# $$
# In a stack of $L$ layers with $k\times k$ filters, stride $1$ and no dilation, $r_L=L(k-1)+1$ grows **linearly** with the depth; with strides or pooling the jump multiplies, and the receptive field grows faster; with dilations $d_l=2^{l-1}$ and $k=3$ it is $2^{L+1}-1$, exponential in $L$.
# :::
#
# *Proof.* A unit of layer $l$ reads $k_l$ units of layer $l-1$, spaced by $d_l$, so it spans $d_l(k_l-1)+1$ of them, and the units of layer $l-1$ are $j_{l-1}$ input pixels apart; the span of the receptive field is the one of a unit of layer $l-1$ plus the distance between the first and the last unit that it reads, $d_l(k_l-1)j_{l-1}$. The distance between two neighbors of layer $l$ is $s_l$ units of layer $l-1$, that is $s_lj_{l-1}$ pixels. For the dilated stack, $r_L=1+2\sum_{l=1}^L2^{l-1}=2^{L+1}-1$. $\square$
#
# The formula is exact for the *support* of the dependence. We verify it by building random one-dimensional linear stacks (with strictly positive weights, so that no cancellation can hide a dependence) and measuring the width of the set of input pixels that the central output unit depends on.

# %%
def receptive_field(layers):
    """layers: list of (kernel, stride, dilation). Returns [(r_l, j_l)] for l = 1..L, equation (16.6)."""
    r, j, out = 1, 1, []
    for k, s, d in layers:
        r = r + d * (k - 1) * j
        j = j * s
        out.append((r, j))
    return out


def support_width(layers, n_in=401, seed=0):
    """Width of the set of input pixels on which the central output of a random positive linear stack depends."""
    rng = np.random.default_rng(seed)
    M = np.eye(n_in)
    for k, s, d in layers:
        n = M.shape[0]
        n_out = out_size(n, k, 0, s, d)
        L = np.zeros((n_out, n))
        for i in range(n_out):
            for a in range(k):
                L[i, s * i + d * a] = rng.uniform(0.5, 1.5)
        M = L @ M
    nz = np.flatnonzero(M[M.shape[0] // 2])
    return nz.max() - nz.min() + 1


stacks = {"three 3x3 layers": [(3, 1, 1)] * 3,
          "LeNet-5 (5, pool 2, 5, pool 2, 5)": [(5, 1, 1), (2, 2, 1), (5, 1, 1), (2, 2, 1), (5, 1, 1)],
          "3, 3 stride 2, 3, 3 stride 2, 3": [(3, 1, 1), (3, 2, 1), (3, 1, 1), (3, 2, 1), (3, 1, 1)],
          "four 3x3 layers, dilation 1, 2, 4, 8": [(3, 1, 1), (3, 1, 2), (3, 1, 4), (3, 1, 8)],
          "7 stride 2, 3 stride 2, five 3x3": [(7, 2, 1), (3, 2, 1)] + [(3, 1, 1)] * 5}
print(pd.DataFrame([{"stack": n, "r (16.6)": receptive_field(L)[-1][0], "jump": receptive_field(L)[-1][1], "measured support": support_width(L)} for n, L in stacks.items()]).to_string(index=False))

# %% [markdown]
# The measured support, which does not use the recursion, equals $r_L$ of (16.6) for the five stacks: $7$ for three $3\times3$ layers, $32$ for the LeNet-5 pattern (the size of the $32\times32$ images that LeNet-5 reads), $21$, $31$ and $51$ for the others. The dilations $1,2,4,8$ give a receptive field of $31$ with four layers, where a stack of ordinary $3\times3$ convolutions needs $15$ (Exercise 16.2). The "jump" is the distance in the input between two neighboring units of the last layer, and it is the product of the strides: a unit of a deep layer sees a large window but there are few of them.
#
# The receptive field of the network of a standard architecture, along one axis, follows from the same recursion. The list for VGG-16 is thirteen $3\times3$ convolutions in five blocks, each block followed by a $2\times2$ pooling; that of ResNet-18 is the $7\times7$ convolution of stride $2$, a $3\times3$ max pooling of stride $2$ and four stages of four $3\times3$ convolutions, the first of the last three stages having stride $2$ (the shortcuts do not change the receptive field).

# %%
vgg16 = []
for n_conv in (2, 2, 3, 3, 3):
    vgg16 += [(3, 1, 1)] * n_conv + [(2, 2, 1)]
resnet18 = [(7, 2, 1), (3, 2, 1)] + [(3, 1, 1)] * 4
for _ in range(3):
    resnet18 += [(3, 2, 1)] + [(3, 1, 1)] * 3
digits_cnn = [(3, 1, 1), (2, 2, 1), (3, 1, 1), (2, 2, 1)]
fashion_cnn = [(3, 1, 1), (3, 1, 1), (2, 2, 1), (3, 1, 1), (3, 1, 1), (2, 2, 1)]
print(pd.DataFrame([{"network (convolutional part)": n, "layers": len(L), "receptive field (pixels)": receptive_field(L)[-1][0], "jump": receptive_field(L)[-1][1]}
                    for n, L in [("Digits CNN-M of Section 16.8.2 (conv, pool, conv, pool)", digits_cnn), ("Fashion-MNIST CNN of Section 16.8 (conv, conv, pool, conv, conv, pool)", fashion_cnn),
                                 ("VGG-16", vgg16), ("ResNet-18", resnet18)]]).to_string(index=False))

# %% [markdown]
# The convolutional part of the CNN-M of Section 16.8.2 sees $10$ pixels along each axis, more than the $8$ pixels of the image: each unit of its last layer sees all the picture. The network that Section 16.8.3 uses for the $28\times28$ clothing images sees $16$ pixels, a little more than half of the picture, before the global averaging. VGG-16 sees $212$ pixels and ResNet-18 $435$, more than the $224$ pixels of the input they were designed for. The numbers are an upper bound on what a unit uses, and the next section shows that the part that matters is smaller.
#
# ### 16.5.3 The effective receptive field
#
# The receptive field is the set of pixels that *can* influence a unit; it says nothing about *how much*. For a stack of layers that average (positive weights summing to one) the influence of the input pixels on a central unit is the repeated convolution of the filter with itself, which by the central limit theorem tends to a Gaussian whose width grows like $\sqrt{L}$ while the receptive field grows like $L$. For a one-dimensional filter with the weights $(\tfrac13,\tfrac13,\tfrac13)$, whose variance is $\sigma^2=\tfrac23$, $L$ layers give a distribution of standard deviation $\sqrt{2L/3}$ and a receptive field $r=2L+1$. Trained networks behave in the same way (Luo et al., 2016): the pixels at the edge of the theoretical receptive field have a negligible weight, which is one reason why deep networks need so many layers to use large contexts. Figure 16.3 shows the influence of the input pixels on the central output for $L=1,4,16$.

# %%
def influence(L, n_in=121):
    """|Jacobian| row of the central output of L layers of the filter (1/3, 1/3, 1/3), normalized to sum 1."""
    M = np.eye(n_in)
    for _ in range(L):
        n = M.shape[0]
        A = np.zeros((n - 2, n))
        for i in range(n - 2):
            A[i, i:i + 3] = 1 / 3
        M = A @ M
    row = M[M.shape[0] // 2]
    pos = np.arange(len(row)) - len(row) // 2
    return pos, row / row.sum()


rows = []
for L in (1, 2, 4, 8, 16, 32):
    pos, w = influence(L)
    sd = np.sqrt((w * pos ** 2).sum())
    rows.append({"layers L": L, "receptive field 2L+1": 2 * L + 1, "std of the influence": sd, "sqrt(2L/3)": np.sqrt(2 * L / 3), "pixels holding 95% of the influence": int(2 * np.ceil(1.96 * sd) + 1)})
print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:.2f}"))


def figure_16_3():
    fig, ax = plt.subplots(figsize=(6.8, 3.9))
    for L, col, ls in [(1, BLUE, "-"), (4, ORANGE, "--"), (16, GREEN, "-.")]:
        pos, w = influence(L)
        ax.plot(pos, w, color=col, ls=ls, lw=2.0, label=f"$L={L}$, receptive field ${2 * L + 1}$")
        ax.axvline(L, color=col, lw=0.8, alpha=0.5); ax.axvline(-L, color=col, lw=0.8, alpha=0.5)
    ax.set_xlim(-20, 20); ax.set_xlabel("input pixel, relative to the central unit"); ax.set_ylabel("share of the influence")
    ax.set_title("Influence of the input on the central output (vertical lines: the receptive field)"); ax.legend(frameon=False)
    plt.tight_layout()
    plt.show()


figure_16_3()

# %% [markdown]
# The standard deviation of the influence is $\sqrt{2L/3}$ in the six cases, to the two digits printed ($0.82$, $1.15$, $1.63$, $2.31$, $3.27$, $4.62$): every layer adds the variance $2/3$ of a uniform variable on $\{-1,0,1\}$, and the variances of independent sums add. The shape is a box for $L=1$ and a bell, close to a Gaussian, from a few layers on, so that most of the influence is in a window much narrower than the receptive field: about $21$ of the $65$ pixels for $L=32$ (the last column uses the Gaussian approximation, and it is not meant for $L=1$, where it gives $5$ for a window that has only $3$). The *effective* receptive field grows like $\sqrt L$ while the nominal one grows like $L$ (Luo et al. 2016). Training changes the weights and with them the shape, but this is the reason for not reading the nominal field as the region that a network uses.
#
# ## 16.6 Backpropagation through a convolution
#
# Chapter 15 derived the gradient of a network as a recursion over layers, $\boldsymbol\Delta^{(l)}=(\boldsymbol\Delta^{(l+1)}\mathbf{W}^{(l+1)})\odot\varphi'$. A convolutional layer is a linear layer whose matrix has the structure of Figure 16.2, so the same recursion applies; the point is to write it without ever forming the matrix.
#
# :::{admonition} Proposition 16.7 (gradients of a convolutional layer)
# :class: tip
# Let $y$ be the output (16.2) of a layer and let $G[n,o,i,j]=\partial J/\partial y[n,o,i,j]$ be the gradient of the cost with respect to it, for a mini-batch indexed by $n$. Then
# $$
# \frac{\partial J}{\partial b_o}=\sum_{n,i,j}G[n,o,i,j],\qquad
# \frac{\partial J}{\partial W[o,c,a,b]}=\sum_{n,i,j}G[n,o,i,j]\;x_\mathrm{pad}[n,c,\,si+da,\,sj+db],\tag{16.7}
# $$
# $$
# \frac{\partial J}{\partial x_\mathrm{pad}[n,c,r,t]}=\sum_{o}\sum_{\substack{i,j,a,b:\\ si+da=r,\ sj+db=t}}G[n,o,i,j]\,W[o,c,a,b],\tag{16.8}
# $$
# and the gradient with respect to $x$ is that of $x_\mathrm{pad}$ without the padding. The gradient (16.7) with respect to the weights is a cross-correlation of the input with $G$; for $s=d=1$ the gradient (16.8) with respect to the input is the **full** correlation of $G$ with the filter flipped in both directions (a "transposed convolution"). In matrix form, with $\mathbf{X}_\mathrm{col}$ the matrix of patches of Section 16.3.2, $\mathbf{G}_n$ the $O\times H_\mathrm{out}W_\mathrm{out}$ matrix of the gradient of image $n$ and $\mathbf{W}_\mathrm{mat}$ the $O\times Ck_hk_w$ matrix of weights,
# $$
# \nabla_{\mathbf{W}_\mathrm{mat}}J=\sum_n\mathbf{G}_n\,\mathbf{X}_{\mathrm{col},n}^\top,\qquad \nabla_{\mathbf{X}_{\mathrm{col},n}}J=\mathbf{W}_\mathrm{mat}^\top\mathbf{G}_n,\tag{16.9}
# $$
# and the second matrix is added back to the image positions it came from (the inverse operation of the copy of im2col, `col2im`, which sums the overlapping patches).
# :::
#
# *Proof.* The output (16.2) is linear in $\mathbf{W}$ and in $\mathbf{x}$, and the chain rule gives $\partial J/\partial W[o,c,a,b]=\sum G[n,o,i,j]\,\partial y[n,o,i,j]/\partial W[o,c,a,b]$ with $\partial y[n,o,i,j]/\partial W[o,c,a,b]=x_\mathrm{pad}[n,c,si+da,sj+db]$, which is (16.7); the same argument for $x_\mathrm{pad}[n,c,r,t]$ collects the terms of $y$ in which that pixel appears, which are the ones with $si+da=r$, $sj+db=t$, with the coefficient $W[o,c,a,b]$: (16.8). For $s=d=1$ the condition fixes $a=r-i$, $b=t-j$ and the sum over $(i,j)$ is a sum of products of $G[i,j]$ with $W[r-i,t-j]$, a convolution (flipped filter) of $G$ padded with zeros ("full"). In matrix form, $\mathbf{Y}_n=\mathbf{W}_\mathrm{mat}\mathbf{X}_{\mathrm{col},n}+\mathbf{b}\mathbf{1}^\top$ and the rules of the gradient of a matrix product give (16.9). $\square$
#
# **Pooling.** Max pooling selects, in each window, one input: it is a piecewise linear map whose derivative is $1$ for the pixel that achieves the maximum and $0$ for the others, so the gradient of the pooled map is routed to that pixel (to the first one in case of a tie, which is what PyTorch does), and the others receive $0$. Average pooling spreads the gradient uniformly, $G/k^2$ to each pixel of the window. Neither has a parameter to update.
#
# The implementation below follows (16.9), and the checks compare it with central differences, with a direct computation of the full correlation, and later (Section 16.7) with automatic differentiation.

# %%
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


rng = np.random.default_rng(SEED)
rows = []
for p, s, d in [(0, 1, 1), (1, 1, 1), (1, 2, 1), (2, 1, 2), (2, 2, 2)]:
    x = rng.standard_normal((2, 2, 7, 6)); W = rng.standard_normal((3, 2, 3, 2)); b = rng.standard_normal(3)
    y, cache = conv_forward(x, W, b, p, s, d)
    R = rng.standard_normal(y.shape)                                    # J = sum(R * y), so that G = R
    dx, dW, db = conv_backward(R, cache)
    J = lambda: float((conv_forward(x, W, b, p, s, d)[0] * R).sum())
    rows.append({"padding": p, "stride": s, "dilation": d, "input": np.abs(dx - num_grad(J, x)).max(), "weights": np.abs(dW - num_grad(J, W)).max(), "bias": np.abs(db - num_grad(J, b)).max()})
print("convolution: largest error of the gradients against central differences")
print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:.1e}"))

x = rng.standard_normal((2, 2, 6, 8)); R = rng.standard_normal((2, 2, 3, 4))
out, cache = maxpool_forward(x)
dx = maxpool_backward(R, cache)
print("max pooling: gradient error", np.abs(dx - num_grad(lambda: float((maxpool_forward(x)[0] * R).sum()), x)).max(),
      "| output shape", out.shape, "| nonzeros in dx:", int((dx != 0).sum()), "of", R.size)

# stride 1: the gradient with respect to the input is the full correlation of G with the flipped filter (one channel, no padding)
x1 = rng.standard_normal((1, 1, 8, 8)); w1 = rng.standard_normal((1, 1, 3, 3))
y1, c1 = conv_forward(x1, w1, np.zeros(1))
G1 = rng.standard_normal(y1.shape)
print("full convolution of G with the filter vs backward pass:", np.abs(conv_backward(G1, c1)[0][0, 0] - signal.convolve2d(G1[0, 0], w1[0, 0], mode="full")).max())

# %% [markdown]
# The gradients of the convolution with respect to the input, the weights and the bias agree with central differences to $1.6\times10^{-8}$ at worst, for the five combinations of padding, stride and dilation (the finite difference with a step of $10^{-6}$ is accurate to about this order). For the max pooling the error is $4\times10^{-10}$ and the gradient has exactly one nonzero value for each of the $48$ windows. For a single channel, stride $1$ and no padding the gradient with respect to the input is the *full convolution* of the incoming gradient with the filter, as the proposition says, and the difference is $0$.

# %% [markdown]
# ## 16.7 A convolutional network, from scratch and in PyTorch
#
# ### 16.7.1 In NumPy
#
# We now assemble the pieces of Sections 16.3 to 16.6 into the smallest convolutional network that deserves the name: one convolutional layer with $8$ filters of size $3\times3$ and a "same" padding, a ReLU, a $2\times2$ max pooling, and a linear layer from the $8\times4\times4=128$ pooled values to the $10$ logits, trained with the softmax cross-entropy. Its parameters number $8\,(1\cdot9+1)+(128\cdot10+10)=1370$, against $4810$ for the $64$–$64$–$10$ perceptron of Chapter 14. The gradient with respect to the logits is $\mathbf{p}-\mathbf{e}_y$ (Proposition 14.6, divided by the batch size), and the rest is Proposition 16.7: the linear layer, the max pooling, the ReLU and the convolution, in this order, backwards.

# %%
def init_cnn(seed, c1=8):
    rng = np.random.default_rng(seed)
    return {"W1": rng.standard_normal((c1, 1, 3, 3)) * np.sqrt(2 / 9), "b1": np.zeros(c1),                            # He initialization (Section 15.3)
            "W2": rng.standard_normal((10, c1 * 16)) * np.sqrt(1 / (c1 * 16)), "b2": np.zeros(10)}


def cnn_forward(P, x):
    z1, cache1 = conv_forward(x, P["W1"], P["b1"], p=1)
    a1 = np.maximum(z1, 0)
    h, cache2 = maxpool_forward(a1)
    flat = h.reshape(len(x), -1)
    return flat @ P["W2"].T + P["b2"], (cache1, z1, cache2, h.shape, flat)


def softmax_ce(logits, y):
    z = logits - logits.max(axis=1, keepdims=True)
    lse = np.log(np.exp(z).sum(axis=1))
    loss = (lse - z[np.arange(len(y)), y]).mean()
    p = np.exp(z - lse[:, None])
    p[np.arange(len(y)), y] -= 1                                  # p - e_y
    return loss, p / len(y)


def cnn_loss_grad(P, x, y):
    logits, (cache1, z1, cache2, hshape, flat) = cnn_forward(P, x)
    loss, dlogits = softmax_ce(logits, y)
    g = {"W2": dlogits.T @ flat, "b2": dlogits.sum(axis=0)}
    da1 = maxpool_backward((dlogits @ P["W2"]).reshape(hshape), cache2)
    _, g["W1"], g["b1"] = conv_backward(da1 * (z1 > 0), cache1)
    return loss, g


def cnn_eval(P, X, y):
    loss, _ = softmax_ce(cnn_forward(P, X)[0], y)
    return loss, (cnn_forward(P, X)[0].argmax(axis=1) == y).mean()


# the gradient of the whole network against central differences
P0 = init_cnn(0)
P0["b1"] = np.random.default_rng(1).normal(0, 0.1, 8)             # a bias of zero puts the pre-activations of the empty border exactly on the kink of the ReLU, where central differences are not valid
xb, yb = IM_tr[:6, None], yd_tr[:6]
loss0, g0 = cnn_loss_grad(P0, xb, yb)
print("parameters:", sum(v.size for v in P0.values()), "| initial loss on 6 images:", round(loss0, 4), "(ln 10 = 2.3026)")
print("gradient error against central differences:", {k: float(f"{np.abs(g0[k] - num_grad(lambda: cnn_loss_grad(P0, xb, yb)[0], P0[k])).max():.1e}") for k in P0})

# %% [markdown]
# The gradients of the four parameter arrays of the whole network, with the convolution, the ReLU, the max pooling and the linear layer in a row, agree with central differences to $7\times10^{-10}$ or better ($6.7\times10^{-10}$, $2.9\times10^{-10}$, $6.8\times10^{-10}$, $4.4\times10^{-10}$ for $\mathbf{W}_1$, $\mathbf{b}_1$, $\mathbf{W}_2$, $\mathbf{b}_2$). The initial loss on the six images, $2.80$, is above $\ln10$ because the initial logits are not zero. (The biases of the convolution were given small random values for this check: with a zero bias the pre-activations of the empty margin of a digit are exactly $0$, which is where the ReLU is not differentiable, and a central difference there is a wrong reference for a reason that has nothing to do with the code.)
#
# The network is trained by mini-batch gradient descent with momentum $0.9$ (the form of Chapter 7), batches of $32$ and $40$ epochs, and the epoch with the smallest validation loss is kept, as in the protocol of Chapters 14 and 15. The learning rate is chosen on the validation loss, from a grid of four values with three seeds; the test set is used once, for the chosen rate and five new seeds.

# %%
def train_cnn_np(seed, lr, epochs=40, batch=32, mom=0.9):
    P = init_cnn(seed)
    V = {k: np.zeros_like(v) for k, v in P.items()}
    rng = np.random.default_rng(seed)
    X, y = IM_tr[:, None], yd_tr
    hist, best = [], (np.inf, 0, None)
    for ep in range(1, epochs + 1):
        order, tot = rng.permutation(len(X)), 0.0
        for i in range(0, len(X), batch):
            idx = order[i:i + batch]
            loss, g = cnn_loss_grad(P, X[idx], y[idx])
            tot += loss * len(idx)
            for k in P:
                V[k] = mom * V[k] - lr * g[k]
                P[k] = P[k] + V[k]
        vl, va = cnn_eval(P, IM_va[:, None], yd_va)
        hist.append((tot / len(X), vl, va))
        if vl < best[0]:
            best = (vl, ep, {k: v.copy() for k, v in P.items()})
    return hist, best


t0 = time.perf_counter()
grid = {lr: [train_cnn_np(s, lr)[1][0] for s in range(3)] for lr in (0.01, 0.03, 0.1, 0.3)}
print("validation loss of the best epoch (mean of 3 seeds), by learning rate:", {lr: round(float(np.mean(v)), 4) for lr, v in grid.items()})
LR_NP = min(grid, key=lambda lr: np.mean(grid[lr]))
runs = [train_cnn_np(s, LR_NP) for s in range(10, 15)]
tests = [cnn_eval(b[2], IM_te[:, None], yd_te)[1] for h, b in runs]
print(f"chosen learning rate {LR_NP}; five new seeds: validation loss {np.mean([b[0] for h, b in runs]):.4f}, validation accuracy {np.mean([h[b[1] - 1][2] for h, b in runs]):.4f}, "
      f"test accuracy {np.mean(tests):.4f} +- {np.std(tests):.4f}, selected epoch {np.mean([b[1] for h, b in runs]):.0f} of 40  [{time.perf_counter() - t0:.0f} s]")

# %% [markdown]
# The learning rate $0.1$ has the smallest validation loss ($0.069$, against $0.118$ for $0.01$, $0.082$ for $0.03$ and $0.358$ for $0.3$), and it is inside the grid, not at an edge. With it, five new seeds give a validation accuracy of $0.9852$ and a test accuracy of $0.9791\pm0.0044$ (the best epoch is the twentieth of $40$ on average). The whole computation, the $12$ runs of the grid and the $5$ of the final protocol, takes $14$ seconds. A network of $1370$ parameters, written with the code of this section, is at the level of the $64$–$64$–$10$ perceptron of Section 14.8 ($0.9756$, $4810$ parameters); Section 16.8.2 compares them with the same training procedure.
#
# Figure 16.4 shows the learning curves of the first of these runs, the eight $3\times3$ filters that it learned, and what they do to one image: the pooled feature maps. A learned filter is a $9$-pixel template: a positive weight is a pixel that should be bright in the image for the unit to fire and a negative weight one that should be dark, and a pooled feature map shows where in the image the template matches.

# %%
def montage(tiles, rows, cols, gap=1):
    """Tiles of equal size on a white background, in one array (the gaps are NaN)."""
    h, w = tiles[0].shape
    out = np.full((rows * h + (rows - 1) * gap, cols * w + (cols - 1) * gap), np.nan)
    for i, t in enumerate(tiles):
        r, c = divmod(i, cols)
        out[r * (h + gap):r * (h + gap) + h, c * (w + gap):c * (w + gap) + w] = t
    return out


def figure_16_4():
    hist, (bl, be, Pb) = runs[0]
    fig, axes = plt.subplots(1, 4, figsize=(12.5, 3.2), gridspec_kw={"width_ratios": [3.4, 2.0, 1.0, 2.0], "wspace": 0.18})
    ax = axes[0]
    ax.plot(range(1, len(hist) + 1), [h[0] for h in hist], color=BLUE, lw=2, label="training (running mean)")
    ax.plot(range(1, len(hist) + 1), [h[1] for h in hist], color=ORANGE, lw=2, ls="--", label="validation")
    ax.axvline(be, color="gray", lw=0.8); ax.set_yscale("log")
    ax.set_xlabel("epoch"); ax.set_ylabel("cross-entropy"); ax.set_title("NumPy CNN, 1370 parameters", fontsize=10); ax.legend(frameon=False, fontsize=9)
    W1 = Pb["W1"][:, 0]
    lim = np.abs(W1).max()
    cmap = plt.get_cmap("RdBu_r").copy(); cmap.set_bad("0.88")
    axes[1].imshow(montage(list(W1), 2, 4), cmap=cmap, vmin=-lim, vmax=lim); axes[1].set_title("the 8 learned $3\\times3$ filters", fontsize=10)
    img = IM_te[0:1, None]
    pooled = maxpool_forward(np.maximum(conv_forward(img, Pb["W1"], Pb["b1"], p=1)[0], 0))[0][0]
    axes[2].imshow(IM_te[0], cmap="gray_r"); axes[2].set_title(f"test image (a {yd_te[0]})", fontsize=10)
    cmap2 = plt.get_cmap("gray_r").copy(); cmap2.set_bad("0.88")
    axes[3].imshow(montage(list(pooled), 2, 4), cmap=cmap2); axes[3].set_title("its 8 pooled feature maps", fontsize=10)
    for a in axes[1:]:
        a.set_xticks([]); a.set_yticks([]); a.grid(False)
        for sp in a.spines.values():
            sp.set_visible(False)
    plt.show()


figure_16_4()

# %% [markdown]
# Figure 16.4 shows the first of the five runs. The training loss decreases to $1.6\times10^{-3}$ at the end of the $40$ epochs while the validation loss stops improving after about twenty and stays near $0.07$; the epoch that is kept is the $36$th, marked by the vertical line, and the network has far more than enough capacity to memorize the $1077$ training images, as every network of this book. The eight filters are not designed and are not all alike: several are oriented contrasts (the top row against the bottom row, or one diagonal against the other), a few have small weights, and each feature map is large where the corresponding template is found on a stroke of the image. For this image of a $1$ some maps are empty (the ReLU is off everywhere), which means that the corresponding filter finds nothing in it.
#
# ### 16.7.2 The same network in PyTorch
#
# PyTorch provides the layers as modules: `nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, dilation, groups)`, `nn.MaxPool2d`, `nn.AvgPool2d`, `nn.BatchNorm2d`, `nn.AdaptiveAvgPool2d`, and the same `nn.Linear`, `nn.ReLU` and `nn.Flatten` as before. The weight of a convolution has the shape `(out_channels, in_channels / groups, k_h, k_w)`, which is that of `W` above, and the image tensors have the layout `(N, C, H, W)`. We check the NumPy network against PyTorch, in double precision: the same weights, the same images, the forward pass, the gradients obtained by automatic differentiation, and $100$ steps of full-batch gradient descent.

# %%
def torch_cnn_small(P):
    net = nn.Sequential(nn.Conv2d(1, 8, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2), nn.Flatten(), nn.Linear(128, 10)).double()
    with torch.no_grad():
        for layer, (w, b) in [(net[0], ("W1", "b1")), (net[4], ("W2", "b2"))]:
            layer.weight.copy_(torch.from_numpy(P[w])); layer.bias.copy_(torch.from_numpy(P[b]))
    return net


net = torch_cnn_small(P0)
xt, yt = torch.from_numpy(xb), torch.from_numpy(yb).long()
logits_t = net(xt)
F.cross_entropy(logits_t, yt).backward()
loss_np, g_np = cnn_loss_grad(P0, xb, yb)
print(f"forward pass: largest difference of the logits {np.abs(logits_t.detach().numpy() - cnn_forward(P0, xb)[0]).max():.1e}; loss {abs(F.cross_entropy(logits_t, yt).item() - loss_np):.1e}")
print("gradients, NumPy (16.9) against autograd:", {k: float(f"{np.abs(p.grad.numpy() - g_np[name]).max():.1e}")
                                                    for p, k, name in [(net[0].weight, "conv W", "W1"), (net[0].bias, "conv b", "b1"), (net[4].weight, "linear W", "W2"), (net[4].bias, "linear b", "b2")]})

Xs, ys = IM_tr[:256, None], yd_tr[:256]
Pn = init_cnn(0)
for _ in range(100):
    _, g = cnn_loss_grad(Pn, Xs, ys)
    Pn = {k: Pn[k] - 0.1 * g[k] for k in Pn}
net = torch_cnn_small(init_cnn(0))
opt = torch.optim.SGD(net.parameters(), lr=0.1)
for _ in range(100):
    opt.zero_grad(); F.cross_entropy(net(torch.from_numpy(Xs)), torch.from_numpy(ys).long()).backward(); opt.step()
print(f"100 steps of full-batch gradient descent: loss NumPy {cnn_loss_grad(Pn, Xs, ys)[0]:.10f}, PyTorch {F.cross_entropy(net(torch.from_numpy(Xs)), torch.from_numpy(ys).long()).item():.10f}; "
      f"largest difference of the conv weights {np.abs(net[0].weight.detach().numpy() - Pn['W1']).max():.1e}")
h = torch.zeros(1, 1, 8, 8, dtype=torch.float64)
for layer in net:
    h = layer(h)
    print(f"  {type(layer).__name__:<10} -> {tuple(h.shape)}")
print("parameters of the PyTorch model:", sum(p.numel() for p in net.parameters()), "| formula (16.4) + linear layer:", 8 * (1 * 9 + 1) + (128 * 10 + 10))

# %% [markdown]
# In double precision the two implementations are the same function: the logits differ by $7\times10^{-16}$ and the loss by $0$, the gradients of NumPy (16.9) and of automatic differentiation by $2\times10^{-16}$ at most, and after $100$ steps of full-batch gradient descent the two losses agree to ten digits ($0.3799786368$) and the weights of the convolution differ by $7\times10^{-16}$. PyTorch's `nn.Conv2d` is a cross-correlation, like (16.1), with no flip of the filter. The shapes follow (16.3): the convolution with the padding $1$ keeps $8\times8$, the pooling gives $4\times4$, the flattening $128$ values, and the model has $1370$ parameters, the number given by (16.4) and the linear layer. From here on we use PyTorch for the convolutional layers and keep the NumPy code for what it was written for, to show every step.
#
# ### 16.7.3 Describing an architecture by a list of layers
#
# The experiments of the next sections compare many architectures, and we need, for each, the number of parameters, the number of multiply–adds and the receptive field. These follow from (16.3), (16.4) and (16.6) layer by layer, so we describe an architecture by a **list of layers** and compute everything from the list without any library; a second function builds the PyTorch model from the same list, so that the numbers in the tables and the model that is trained cannot disagree (the next cell checks it against `sum(p.numel())` and against a forward pass).

# %%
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


class Normalize(nn.Module):
    """Standardizes the input with fixed statistics (they are part of the model, so that the data stay in [0, 1])."""
    def __init__(self, mean, std):
        super().__init__()
        self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32).view(1, -1, 1, 1))
        self.register_buffer("std", torch.tensor(std, dtype=torch.float32).view(1, -1, 1, 1))

    def forward(self, x):
        return (x - self.mean) / self.std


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


# a check of the three descriptions against each other: the list, the PyTorch model and a forward pass
checks = []
for name, kw, size in [("Digits CNN of 16.7.1", dict(widths=(8,), per_block=1, norm=False, head="flatten", size=8), 8),
                       ("reference CNN, Fashion-MNIST", dict(size=28, stats=([0.286], [0.353])), 28),
                       ("stride-2 convolutions", dict(down="stride", size=28), 28), ("flatten head", dict(head="flatten", size=28), 28),
                       ("depthwise separable", dict(depthwise=True, size=28), 28)]:
    spec = cnn_spec(**kw)
    rows, tot = analyze(spec, 1, size, size)
    net = build_cnn(spec)
    out = net(torch.zeros(2, 1, size, size))
    checks.append({"architecture": name, "layers": len(spec), "parameters (list)": tot["params"], "parameters (PyTorch)": sum(p.numel() for p in net.parameters()),
                   "output (list)": tot["output"][0], "output (PyTorch)": out.shape[1], "multiply-adds": tot["macs"], "receptive field": tot["receptive field"]})
print(pd.DataFrame(checks).to_string(index=False, float_format=lambda v: f"{v:,.0f}"))

# %% [markdown]
# The three descriptions agree on the five architectures: the number of parameters computed from the list is the one that `sum(p.numel())` gives for the PyTorch model, and the output has ten values. The table also shows what the list is for. The stride-2 variant has the same parameters as the reference ($66{,}026$) and $41\%$ of the multiply–adds ($7.45$ million against $18.29$ million), the flatten head has $96{,}746$ parameters (the linear layer of $64\cdot49\cdot10+10=31{,}370$ weights replaces the one of $650$), and the depthwise separable network has $9962$ parameters, $15\%$ of the reference, and $2.63$ million multiply–adds, $14\%$. The receptive fields ($16$, $13$, $16$, $16$ pixels) are those of Proposition 16.6.

# %% [markdown]
# ## 16.8 Convolutional networks against the rest, on real images
#
# ### 16.8.1 The training code of this chapter
#
# The experiments of the rest of the chapter share one training function. It is the loop of Chapter 15 with the choices that were made there: AdamW (with no weight decay unless said, which is Adam), mini-batches drawn from a seeded permutation, the epoch of the smallest validation loss kept, the test set used once per model. Three things are new. The data are tensors that live on `DEVICE` for the whole run, so that no batch is copied from the host during training. The images are kept in $[0,1]$ and the standardization is the first layer of the model (the `Normalize` module above), so that transformations of the images (translation, augmentation) act on the raw pictures. And the function records the time of every epoch, with a synchronization before and after it, since GPU kernels run asynchronously and an unsynchronized clock measures nothing.

# %%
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


def build_mlp(sizes, seed=0, stats=None):
    """Perceptron with ReLU, He initialization; `stats` = (mean, std) of the pixels, applied to the image before it is flattened."""
    torch.manual_seed(seed)
    layers = [Normalize(*stats)] if stats else []
    layers.append(nn.Flatten())
    for a, b in zip(sizes[:-2], sizes[1:-1]):
        layers += [nn.Linear(a, b), nn.ReLU()]
    layers.append(nn.Linear(sizes[-2], sizes[-1]))
    net = nn.Sequential(*layers)
    for m in net.modules():
        if isinstance(m, nn.Linear):
            nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
            nn.init.zeros_(m.bias)
    return net


def to_tensors(X, y):
    return torch.tensor(X, dtype=torch.float32, device=DEVICE), torch.tensor(y, dtype=torch.long, device=DEVICE)


DIG = {"train": to_tensors(IM_tr[:, None], yd_tr), "val": to_tensors(IM_va[:, None], yd_va), "test": to_tensors(IM_te[:, None], yd_te)}

# %% [markdown]
# ### 16.8.2 Digits: too small to tell
#
# First the data that we know. The $8\times8$ Digits are small and centered, and a single-layer convolutional network of Section 16.7.1 has $1370$ parameters. We train it in PyTorch with Adam at $10^{-3}$ and batches of $32$ for $100$ epochs, which is the protocol of the first check of Chapter 15 (the perceptron $64$–$64$–$10$ is re-trained here with it, with the He initialization), and two larger convolutional networks, with $16$ and $32$ filters in two blocks, without and with batch normalization. Five seeds each. The Gaussian-kernel SVM of Chapter 9, which has no seeds, has the test accuracy $0.9889$ on this split (five errors).

# %%
digit_models = {"MLP 64-64-10": lambda s: build_mlp([64, 64, 10], s),
                "CNN-S: 8 filters (Section 16.7.1)": lambda s: build_cnn(cnn_spec(widths=(8,), per_block=1, norm=False, head="flatten", size=8), s),
                "CNN-M: 16 and 32 filters": lambda s: build_cnn(cnn_spec(widths=(16, 32), per_block=1, norm=False, head="flatten", size=8), s),
                "CNN-M with batch normalization": lambda s: build_cnn(cnn_spec(widths=(16, 32), per_block=1, norm=True, head="flatten", size=8), s)}
t0 = time.perf_counter()
RES_DIG = {name: run_seeds(mk, DIG, seeds=range(5), epochs=100, lr=1e-3, batch=32) for name, mk in digit_models.items()}
print(pd.DataFrame([table_row(n, r) for n, r in RES_DIG.items()]).to_string(index=False, float_format=lambda v: f"{v:.4f}"))
print(f"[{time.perf_counter() - t0:.0f} s on {DEVICE}]")

# %% [markdown]
# On the $8\times8$ Digits the convolutions give no clear gain. The perceptron has $0.9796\pm0.0029$ and the network of Section 16.7.1, with $3.5$ times fewer parameters, $0.9782\pm0.0043$; the networks with two blocks have $0.9831\pm0.0039$ and, with batch normalization, $0.9853\pm0.0023$, and the Gaussian-kernel SVM, which has no seed, $0.9889$. The test set has $450$ images, so that one image is $0.0022$ of accuracy: the largest difference among the four networks, $0.0071$, is about three images and less than two standard deviations over the seeds; we can say that the four are within $0.0071$ of each other and that the SVM is at least as good as all of them, and not more. The validation loss is the more sensitive measure: it is lowest for the network with batch normalization ($0.049$) and highest for the smallest convolutional network ($0.080$), with the perceptron at $0.069$, but it is measured on $270$ images. All the runs reach a training accuracy of $1.00$ or very nearly, and the selected epochs ($89$ to $99$ of $100$ on average) show that it was the budget of $100$ epochs, not overfitting, that ended them. Digits are too small, and too well centered, to reward the convolution; the rest of the chapter uses images for which it matters.
#
# ### 16.8.3 Fashion-MNIST
#
# Digits is too small to show what convolutions are for. **Fashion-MNIST** (Xiao, Rasul and Vollgraf, 2017) has $70{,}000$ gray-scale pictures of $28\times28$ pixels of articles of clothing from ten classes, split by its authors into $60{,}000$ training and $10{,}000$ test images. It was designed as a harder replacement for the handwritten digits of MNIST, which a perceptron already solves almost perfectly, and it is small enough to run on a laptop. It is not in scikit-learn; `torchvision` downloads it to the folder `data/` (about $30$ MB, once). We take $5000$ of the training images, stratified, as the validation set, and keep the $10{,}000$ test images for the end. The pixels are divided by $255$; the mean and the standard deviation of the training pixels are computed once and passed to the models.

# %%
CLASSES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat", "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]


def load_fashion(root="data"):
    if torchvision is None:
        raise RuntimeError("torchvision is needed for Fashion-MNIST: see Section 16.1.1")
    tr = torchvision.datasets.FashionMNIST(root, train=True, download=True)
    te = torchvision.datasets.FashionMNIST(root, train=False, download=True)
    return tr.data.numpy(), tr.targets.numpy(), te.data.numpy(), te.targets.numpy()


def img_tensors(X, y):
    return torch.tensor(X, dtype=torch.float32, device=DEVICE).unsqueeze(1) / 255.0, torch.tensor(y, dtype=torch.long, device=DEVICE)


Xf_all, yf_all, Xf_te, yf_te = load_fashion()
idx_tr, idx_va = train_test_split(np.arange(len(yf_all)), test_size=5000, random_state=SEED, stratify=yf_all)
FM = {"train": img_tensors(Xf_all[idx_tr], yf_all[idx_tr]), "val": img_tensors(Xf_all[idx_va], yf_all[idx_va]), "test": img_tensors(Xf_te, yf_te)}
FM_STATS = ([float(FM["train"][0].mean())], [float(FM["train"][0].std())])
counts = np.bincount(yf_all[idx_tr])
print(pd.DataFrame({"images": [len(idx_tr), len(idx_va), len(yf_te)], "shape": [tuple(FM[k][0].shape[1:]) for k in ("train", "val", "test")]}, index=["train", "validation", "test"]).T.to_string())
print(f"pixel mean {FM_STATS[0][0]:.4f}, standard deviation {FM_STATS[1][0]:.4f} (training set) | images per class in the training set: {counts.min()} to {counts.max()}")


def figure_16_5():
    fig, axes = plt.subplots(3, 10, figsize=(11.5, 3.9))
    for c in range(10):
        ids = np.flatnonzero(yf_all[idx_tr] == c)[:3]
        for r, i in enumerate(ids):
            axes[r, c].imshow(Xf_all[idx_tr][i], cmap="gray_r"); axes[r, c].set_xticks([]); axes[r, c].set_yticks([]); axes[r, c].grid(False)
        axes[0, c].set_title(CLASSES[c], fontsize=8)
    plt.tight_layout()
    plt.show()


figure_16_5()

# %% [markdown]
# Figure 16.5 shows three training images of each class. Trousers, bags and the three kinds of footwear are easy to tell apart; the four classes of garments with sleeves (T-shirt/top, pullover, coat, shirt) have similar silhouettes, and the errors should concentrate among them; the per-class accuracies of Exercise 16.9 show it, with the shirt the lowest of the ten ($0.65$). The training set has $55{,}000$ images with exactly $5500$ in each class, the pixels have mean $0.2862$ and standard deviation $0.3531$, and these two numbers are the statistics of the `Normalize` layer in every model of the chapter.
#
# Two models start the comparison: a perceptron $784$–$256$–$128$–$10$ ($235{,}146$ parameters, the size of the first network of Section 14.3) and the **reference convolutional network** of the rest of the chapter, which the list of layers describes: two blocks of two $3\times3$ convolutions with $32$ and $64$ filters, each convolution followed by batch normalization and a ReLU, a $2\times2$ max pooling after each block, a global average pooling over the $7\times7$ positions that remain, and a linear layer from the $64$ averages to the $10$ logits. The next cell prints the table of the layers with the formulas of Section 16.3.4.

# %%
REF_SPEC = cnn_spec(widths=(32, 64), per_block=2, k=3, norm=True, down="max", head="gap", size=28, stats=FM_STATS)
rows, tot = analyze(REF_SPEC, 1, 28, 28)
print(pd.DataFrame([{"layer": r["op"], "output (C, H, W)": r["output"], "parameters": r["params"], "multiply-adds": r["macs"]} for r in rows if r["op"] not in ("relu", "normalize")]).to_string(index=False, float_format=lambda v: f"{v:,.0f}"))
print(f"total: {tot['params']:,} parameters, {tot['macs']:,} multiply-adds per image, receptive field {tot['receptive field']} pixels (before the global pooling)")
mlp_rows, mlp_tot = analyze([{"op": "flatten"}, {"op": "linear", "nin": 784, "nout": 256}, {"op": "linear", "nin": 256, "nout": 128}, {"op": "linear", "nin": 128, "nout": 10}], 1, 28, 28)
print(f"MLP 784-256-128-10: {mlp_tot['params']:,} parameters, {mlp_tot['macs']:,} multiply-adds per image")

# %% [markdown]
# The reference network has $66{,}026$ parameters and needs $18{,}289{,}792$ multiply–adds per image, $78$ times more than the perceptron of $235{,}146$ parameters, which has $234{,}752$: the convolution has $3.6$ times fewer parameters and much more computation, because each weight is used at many positions. The cost is spread over the layers in a pattern that is worth noticing: the two $3\times3$ convolutions that keep the number of filters have the *same* cost, $7{,}225{,}344$, at $28\times28$ with $32$ filters and at $14\times14$ with $64$, because halving the resolution divides the number of positions by four and doubling the number of filters multiplies the number of weights of such a layer by four. This is the reason why most architectures double the number of channels each time they halve the resolution. The linear layer at the end, after the global average, has $650$ parameters, $1\%$ of the total.
#
# ### 16.8.4 How much data does the convolution replace?
#
# The assumption that patterns are local and the same everywhere is useful only if it is *true*, and it is most useful when there are few examples to learn the structure from. We therefore train the two networks on training sets of increasing size, $n=500$ to $55{,}000$ (random subsets of the training set, the same for both models), with three seeds. To keep the comparison fair the number of *updates* is kept roughly the same for the small sets (the number of epochs is chosen so that every run makes about $3000$ updates, with at least $20$ and at most $200$ epochs: the largest sets reach the floor of $20$ epochs and the smallest one the cap of $200$, see the table), because the number of updates per epoch grows with $n$, a confound of the kind that Exercise 15.10 asks about for the batch size. As a reference the Gaussian-kernel SVM is trained on the subsets up to $n=5000$, with $C\in\{1,10\}$ and $\gamma\in\{0.01,0.03\}$ chosen on the validation set (larger sets take too long for this method, which is the point of Section 9.7). The cell takes about six minutes on the GPU used for the book.

# %%
def subset_idx(n, seed=SEED, total=55000):
    return torch.randperm(total, generator=torch.Generator().manual_seed(seed))[:n]


def subset(data, n):
    if n >= len(data["train"][1]):
        return data
    idx = subset_idx(n).to(DEVICE)
    return {"train": (data["train"][0][idx], data["train"][1][idx]), "val": data["val"], "test": data["test"]}


def epochs_for(n, target_updates=3000, batch=128):
    return int(np.clip(round(target_updates / math.ceil(n / batch)), 20, 200))


SIZES = (500, 2000, 5000, 20000, 55000)
LC_MODELS = {"MLP": lambda s: build_mlp([784, 256, 128, 10], s, stats=FM_STATS), "CNN": lambda s: build_cnn(REF_SPEC, s)}
t0 = time.perf_counter()
RES_LC, rows = {}, []
for n in SIZES:
    d, ep = subset(FM, n), epochs_for(n)
    for name, mk in LC_MODELS.items():
        RES_LC[(name, n)] = run_seeds(mk, d, seeds=(0, 1, 2), epochs=ep, lr=1e-3, batch=128)
        rows.append({"n": n, "epochs": ep, **table_row(name, RES_LC[(name, n)])})
        print(f"  n={n}, {name} done [{time.perf_counter() - t0:.0f} s]", flush=True)
print(pd.DataFrame(rows).drop(columns=["val loss"]).to_string(index=False, float_format=lambda v: f"{v:.4f}"))

SVM_RES = {}
Xv_np, yv_np = FM["val"][0].reshape(5000, -1).cpu().numpy(), FM["val"][1].cpu().numpy()
Xt_np, yt_np = FM["test"][0].reshape(10000, -1).cpu().numpy(), FM["test"][1].cpu().numpy()
for n in SIZES[:3]:
    idx = subset_idx(n).to(DEVICE)
    Xs, ys = FM["train"][0][idx].reshape(n, -1).cpu().numpy(), FM["train"][1][idx].cpu().numpy()
    fits = [(SVC(C=C, gamma=g).fit(Xs, ys), C, g) for C in (1, 10) for g in (0.01, 0.03)]
    clf, C, g = max(fits, key=lambda f: f[0].score(Xv_np, yv_np))
    SVM_RES[n] = (C, g, clf.score(Xt_np, yt_np))
print("RBF SVM (C, gamma chosen on the validation set; test accuracy):", {n: (C, g, round(a, 4)) for n, (C, g, a) in SVM_RES.items()}, f"[{time.perf_counter() - t0:.0f} s in all]")

# %% [markdown]
# The convolutional network is better than the perceptron at every size of the training set, with the gap between $0.015$ ($n=500$) and $0.036$ ($n=5000$) in accuracy, where the standard deviation over the three seeds is at most $0.006$. A more direct way to see the value of the structure is that **the CNN trained on $5000$ images ($0.8750$) is better than the perceptron trained on $20{,}000$ ($0.8679$)**: the perceptron needs more than four times the data. The Gaussian-kernel SVM is between the two for $n=500$ ($0.7915$, level with the CNN, $0.7937$), $2000$ ($0.8324$ against $0.8186$ and $0.8470$) and $5000$ ($0.8573$ against $0.8386$ and $0.8750$), and the CNN is ahead of it by $0.015$ at $n=2000$ and $0.018$ at $n=5000$, the first real data set of this book on which a network passes the kernel machine of Chapter 9 by more than the spread of the runs. The grid of the SVM is small, and the selected values ($C=10$, $\gamma=0.01$) are at its edge for all three sizes, so that the SVM may be a little under-tuned, and its gap with the CNN should be read with that caveat.
#
# One caution about the right half of the curve. At $n=20{,}000$ and $55{,}000$ the rule of the minimum of $20$ epochs gives $3140$ and $8600$ updates, against about $3000$ for $n=2000$ and $5000$, and the *selected epoch* of the CNN is $14$ and $16.3$ of $20$: it was stopped by the budget, not by the validation loss, while the perceptron selected the epoch $6.7$ and $8$ and overfits early. The step in the CNN curve between $20{,}000$ and $55{,}000$ ($0.8847$ to $0.9128$) therefore mixes more data and more updates, and the small gain between $5000$ and $20{,}000$ ($0.8750$ to $0.8847$) is understated: with $40$ epochs instead of $20$, the same network on $20{,}000$ images has $0.8945$ (Section 16.11). The ordering of the models does not depend on this, and the slopes of the curves do.

# %%
def figure_16_6():
    fig, ax = plt.subplots(figsize=(6.9, 4.3))
    for name, col, mk in [("MLP", ORANGE, "s"), ("CNN", BLUE, "o")]:
        acc = np.array([[r["test_acc"] for r in RES_LC[(name, n)]] for n in SIZES])
        ax.errorbar(SIZES, 1 - acc.mean(axis=1), yerr=acc.std(axis=1), color=col, marker=mk, lw=2, capsize=3, label=name)
    ax.plot(list(SVM_RES), [1 - a for (_, _, a) in SVM_RES.values()], color=GREEN, marker="^", ls="--", lw=2, label="RBF SVM")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xticks(SIZES); ax.set_xticklabels([f"{n:,}" for n in SIZES]); ax.minorticks_off()
    ax.set_yticks([0.08, 0.1, 0.15, 0.2, 0.3]); ax.set_yticklabels(["0.08", "0.1", "0.15", "0.2", "0.3"])
    ax.set_xlabel("training images $n$"); ax.set_ylabel("test error"); ax.set_title("Fashion-MNIST: test error against the size of the training set")
    ax.legend(frameon=False)
    plt.tight_layout()
    plt.show()


figure_16_6()

# %% [markdown]
# Figure 16.6 plots the test errors. On its logarithmic axes the CNN is below the perceptron at every size, and the ratio of its error to that of the perceptron is $0.93$ at $n=500$, $0.84$, $0.77$ and $0.87$ at the three next sizes, and $0.76$ at $55{,}000$ (errors $0.0872$ against $0.1155$). The curves are not straight, and with a different number of epochs per point we do not fit exponents to them.
#
# ### 16.8.5 Two invariances: pixel order and translation
#
# Proposition 16.1 said that a perceptron cannot tell the pixels of a picture from the pixels of the same picture after a fixed shuffle. The convolution is the opposite: it is defined by the neighborhood structure, so a shuffle destroys what it uses. We repeat the training on $20{,}000$ images after a fixed random permutation of the $784$ pixel positions (the same permutation for the training, the validation and the test images), for the perceptron and for the convolutional network, and compare with the results of the previous experiment at the same $n$.

# %%
PERM = torch.randperm(784, generator=torch.Generator().manual_seed(SEED)).to(DEVICE)


def permute_pixels(data):
    f = lambda X: X.reshape(len(X), 784)[:, PERM].reshape(len(X), 1, 28, 28)
    return {k: (f(v[0]), v[1]) for k, v in data.items()}


n = 20000
d_perm = permute_pixels(subset(FM, n))
rows = []
for name, mk in LC_MODELS.items():
    res_p = run_seeds(mk, d_perm, seeds=(0, 1, 2), epochs=epochs_for(n), lr=1e-3, batch=128)
    for label, res in [("original pixels", RES_LC[(name, n)]), ("permuted pixels", res_p)]:
        rows.append({"model": name, "images": label, **{k: v for k, v in table_row(name, res).items() if k in ("val loss", "test acc", "sd")}})
print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:.4f}"))

# %% [markdown]
# The perceptron does not notice the permutation: $0.8679\pm0.0040$ on the original pixels and $0.8674\pm0.0025$ on the permuted ones, with validation losses $0.320$ and $0.324$, which is part (c) of Proposition 16.1 observed. The convolutional network loses $9$ points ($0.8847$ to $0.7947$) and its validation loss doubles ($0.286$ to $0.563$); on permuted pictures it is *worse than the perceptron* by $7$ points, because the assumption that it makes about the data is false for them. The structure of the picture is a property of the data, not of the learning algorithm, and the convolution is useful exactly to the extent that the data have it.
#
# Translation is the other symmetry. The images of the training set are centered, and a convolutional network is equivariant, not invariant, to translations (Theorem 16.3 and Corollary 16.4): the pooling gives the invariance of what it pools, and a global average at the end gives that of the whole map, up to the effect of the borders, the stride and the nonlinearities. We measure the effect on the models trained on the $55{,}000$ images: the test images are shifted by $k$ columns to the right, the empty columns being filled with black. The perceptron has no reason to be robust to this (its weights are tied to positions); the convolutional network was never trained on shifted images either.

# %%
def translate(x, dx, dy=0):
    """Shift images by dx columns to the right and dy rows down, filling with zeros (the black background)."""
    out = torch.zeros_like(x)
    H, W = x.shape[-2:]
    out[..., max(dy, 0):H + min(dy, 0), max(dx, 0):W + min(dx, 0)] = x[..., max(-dy, 0):H - max(dy, 0), max(-dx, 0):W - max(dx, 0)]
    return out


SHIFTS = (0, 1, 2, 3, 4, 6, 8)
Xte_f, yte_f = FM["test"]
shift_acc = {name: np.array([[evaluate(r["model"], translate(Xte_f, k), yte_f)[1] for k in SHIFTS] for r in RES_LC[(name, 55000)]]) for name in LC_MODELS}
print(pd.DataFrame({"shift (pixels)": SHIFTS, **{f"{name} test accuracy": a.mean(axis=0) for name, a in shift_acc.items()}}).to_string(index=False, float_format=lambda v: f"{v:.4f}"))


def figure_16_7():
    fig, ax = plt.subplots(figsize=(6.6, 4.0))
    for name, col, mk in [("MLP", ORANGE, "s"), ("CNN", BLUE, "o")]:
        a = shift_acc[name]
        ax.plot(SHIFTS, a.mean(axis=0), color=col, marker=mk, lw=2, label=name)
        ax.fill_between(SHIFTS, a.min(axis=0), a.max(axis=0), color=col, alpha=0.2)
    ax.set_xlabel("shift of the test images (pixels to the right)"); ax.set_ylabel("test accuracy"); ax.set_title("Robustness to a translation (models trained on centered images)")
    ax.legend(frameon=False)
    plt.tight_layout()
    plt.show()


figure_16_7()

# %% [markdown]
# A shift of two pixels takes the perceptron from $0.8845$ to $0.5692$, $31$ points, and the CNN from $0.9128$ to $0.8679$, $4.5$ points; at three pixels the perceptron has $0.35$ and the CNN $0.85$. The perceptron had to learn each position separately and the convolutional network shares what it learned, but the CNN is *not invariant*: it loses accuracy at every shift, and the seeds differ widely at six and eight pixels (the band of Figure 16.7 is about $0.2$ wide), because at those shifts a quarter of the picture has left the frame and the models are extrapolating. The invariance that the translation equivariance suggests (Corollary 16.4) is only approximate, as the stride, the pooling and the borders predict (Section 16.4.1). The next sections give the network more of it, by data and by design.

# %% [markdown]
# ## 16.9 What each ingredient is worth: ablations
#
# A convolutional network is a recipe with several ingredients (batch normalization, a pooling, a global average at the end, the kernel size, the depth), and each is defended in the literature by an argument. We measure them, one at a time, starting from the reference network of Section 16.8.3. Before the measurements, the counting that explains two of the variants.
#
# :::{admonition} Proposition 16.8 (parameters, cost and receptive field of the variants)
# :class: tip
# Let a layer have $C$ input channels, $O$ output channels, kernels of size $k\times k$ and an output of $H'\times W'$ positions.
#
# 1. A **standard** convolution has $O\,(Ck^2+1)$ parameters and $O\,Ck^2H'W'$ multiply–adds (equation 16.4).
# 2. A **depthwise separable** convolution, a $k\times k$ convolution applied to each channel separately (`groups=C`) followed by a $1\times1$ convolution that mixes the channels, has $C\,(k^2+1)+O\,(C+1)$ parameters and $(Ck^2+OC)\,H'W'$ multiply–adds, a fraction $\frac1O+\frac1{k^2}$ of the multiply–adds of the standard one.
# 3. A **$1\times1$ convolution** has $O\,(C+1)$ parameters. It is a dense layer $\mathbb{R}^C\to\mathbb{R}^O$ applied, with the same weights, at every position: it mixes channels and does not look at any neighbor.
# 4. Two stacked $k\times k$ convolutions of stride $1$ have the receptive field $2k-1$ of a single $(2k-1)\times(2k-1)$ convolution; with $C$ channels in and out and no bias they have $2k^2C^2$ weights against $(2k-1)^2C^2$. For $k=3$: $18C^2$ against $25C^2$, and one more nonlinearity in between.
# :::
#
# *Proof.* Items 1 and 3 are (16.4), item 3 with $k=1$. For item 2, the depthwise stage has one $k\times k$ filter and one bias per channel, $C(k^2+1)$ parameters, and $Ck^2H'W'$ multiply–adds; the $1\times1$ stage has the cost of item 3 at every position, $OC\,H'W'$. The ratio to item 1 is $(Ck^2+OC)/(OCk^2)=1/O+1/k^2$. For item 4, the recursion (16.6) with two layers of kernel $k$ and stride $1$ gives $r_2=1+(k-1)+(k-1)=2k-1$. $\square$
#
# The next cell checks the counts of the proposition on layers of `torch.nn`, and extends the check to a whole architecture: the sum of the formulas over the layers of `torchvision.models.resnet18()` is compared with the number of parameters that PyTorch reports for it. (The model is created without pre-trained weights, so nothing is downloaded.)

# %%
def formula_params(model):
    """Parameters of a model from the formulas of Section 16.3 (convolution, batch normalization, linear layer), module by module."""
    tot = 0
    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            tot += m.out_channels * (m.in_channels // m.groups * m.kernel_size[0] * m.kernel_size[1] + (m.bias is not None))
        elif isinstance(m, nn.BatchNorm2d):
            tot += 2 * m.num_features
        elif isinstance(m, nn.Linear):
            tot += m.out_features * (m.in_features + 1)
    return tot


C_, O_, k_ = 64, 128, 3
std = nn.Conv2d(C_, O_, k_, padding=1)
sep = nn.Sequential(nn.Conv2d(C_, C_, k_, padding=1, groups=C_), nn.Conv2d(C_, O_, 1))
one = nn.Conv2d(C_, O_, 1)
Hp = 14
macs_std, macs_sep = O_ * C_ * k_ ** 2 * Hp ** 2, (C_ * k_ ** 2 + O_ * C_) * Hp ** 2
print(pd.DataFrame([{"layer": "standard 3x3", "parameters (PyTorch)": sum(p.numel() for p in std.parameters()), "formula": O_ * (C_ * 9 + 1), "multiply-adds at 14x14": macs_std},
                    {"layer": "depthwise 3x3 + 1x1", "parameters (PyTorch)": sum(p.numel() for p in sep.parameters()), "formula": C_ * (9 + 1) + O_ * (C_ + 1), "multiply-adds at 14x14": macs_sep},
                    {"layer": "1x1", "parameters (PyTorch)": sum(p.numel() for p in one.parameters()), "formula": O_ * (C_ + 1), "multiply-adds at 14x14": O_ * C_ * Hp ** 2}]).to_string(index=False, float_format=lambda v: f"{v:,.0f}"))
print(f"multiply-add ratio, separable / standard: {macs_sep / macs_std:.4f} = 1/{O_} + 1/{k_ ** 2} = {1 / O_ + 1 / k_ ** 2:.4f}")
two3 = [nn.Conv2d(C_, C_, 3, bias=False), nn.Conv2d(C_, C_, 3, bias=False)]
five = nn.Conv2d(C_, C_, 5, bias=False)
print(f"two 3x3 convolutions: {sum(m.weight.numel() for m in two3):,} weights, receptive field {receptive_field([(3, 1, 1), (3, 1, 1)])[-1][0]} | one 5x5: {five.weight.numel():,} weights, receptive field {receptive_field([(5, 1, 1)])[-1][0]}")
if torchvision is not None:
    r18 = torchvision.models.resnet18()
    print(f"ResNet-18 of torchvision: {sum(p.numel() for p in r18.parameters()):,} parameters, formulas of Section 16.3 summed over its modules: {formula_params(r18):,}")

# %% [markdown]
# The counts of the proposition are those of PyTorch: $73{,}856$ parameters for the standard $3\times3$ layer from $64$ to $128$ channels, $8960$ for the depthwise separable one and $8320$ for the $1\times1$ layer, and the ratio of the multiply–adds, $0.1189$, is $1/128+1/9$. Almost all of the separable layer is the $1\times1$ part: $93\%$ of its parameters and of its multiply–adds. Two $3\times3$ layers have $73{,}728$ weights against $102{,}400$ for one $5\times5$ ($18/25=0.72$) and the same receptive field of $5$. The sum of the formulas of Section 16.3 over the modules of `torchvision.models.resnet18()` is $11{,}689{,}512$, the number of parameters of the model, with its shortcuts, its batch normalizations and its linear layer.
#
# The ablations use a training set of $20{,}000$ images, $20$ epochs ($3140$ updates), three seeds, and the protocol of the previous section. (Every convolution of the reference network has a bias and is followed by batch normalization, which subtracts the mean of each channel and so cancels it: $192$ of its parameters are redundant, see Exercise 16.5. We keep them, as `nn.Conv2d` does by default, since they change nothing but the count.) The table lists, besides the accuracy, the quantities that the list of layers computes without training: parameters, multiply–adds per image and receptive field.

# %%
ABL_BASE = dict(widths=(32, 64), per_block=2, k=3, norm=True, down="max", head="gap", depthwise=False, size=28, stats=FM_STATS)
ABLATIONS = {"reference": {}, "no batch normalization": dict(norm=False), "average pooling": dict(down="avg"), "stride-2 convolutions instead of pooling": dict(down="stride"),
             "flatten instead of global average": dict(head="flatten"), "5x5 kernels": dict(k=5), "1x1 kernels": dict(k=1), "depthwise separable": dict(depthwise=True),
             "one convolution per block": dict(per_block=1), "three convolutions per block": dict(per_block=3)}
d20 = subset(FM, 20000)
t0 = time.perf_counter()
RES_ABL, rows = {}, []
for name, kw in ABLATIONS.items():
    spec = cnn_spec(**{**ABL_BASE, **kw})
    _, tot = analyze(spec, 1, 28, 28)
    RES_ABL[name] = run_seeds(lambda s, spec=spec: build_cnn(spec, s), d20, seeds=(0, 1, 2), epochs=20, lr=1e-3, batch=128)
    rows.append({**table_row(name, RES_ABL[name]), "multiply-adds": tot["macs"], "receptive field": tot["receptive field"]})
tab = pd.DataFrame(rows)
print(tab[["model", "parameters", "multiply-adds", "receptive field", "val loss", "train acc", "test acc", "sd", "s/epoch"]].to_string(index=False, float_format=lambda v: f"{v:,.4f}" if abs(v) < 10 else f"{v:,.0f}"))
print(f"[{time.perf_counter() - t0:.0f} s on {DEVICE}]")

# %% [markdown]
# The standard deviation over the seeds is between $0.001$ and $0.014$ ($0.001$ to $0.007$ for all but one row), and with three seeds a difference of $0.005$ cannot be told from the noise. With that in mind the table says four things.
#
# 1. **Batch normalization, the kind of pooling and the kernel size do not matter here.** Without batch normalization ($0.8902$), with average pooling ($0.8884$) or with stride-2 convolutions ($0.8864$) the accuracy is that of the reference ($0.8847$), and so it is with $5\times5$ kernels ($0.8838$), which have $2.7$ times more parameters, $2.8$ times more multiply–adds and take $55\%$ more time per epoch. The stride-2 version is the interesting one: the same accuracy with $41\%$ of the multiply–adds and $61\%$ of the time per epoch. Batch normalization is not useless, but its effect is on the range of learning rates and not on the best accuracy at a good one (Exercise 16.8).
# 2. **The receptive field matters, and depth is how it grows.** One convolution per block (receptive field $10$) loses $4.8$ points, and three per block (receptive field $22$, $112{,}394$ parameters) gains $1.4$, with the lowest validation loss of the table ($0.256$). The $1\times1$ kernels are the extreme case: the convolutions look at one pixel at a time and the only spatial context comes from the two poolings, a receptive field of $4$, and the accuracy falls to $0.539$. The network is then a bag of $4\times4$ patches, averaged over the positions, which is not enough to tell the garments apart.
# 3. **The head.** The flatten head ($96{,}746$ parameters, $+30{,}720$) gives $0.8962$ against $0.8847$, with a lower validation loss ($0.260$ against $0.286$) and a higher training accuracy ($0.964$ against $0.920$): it knows where, and it can fit more. The gain is $1.15$ points, about $1.8$ times the larger of the two standard deviations, which makes it suggestive and not established; the global average has the practical advantage of not depending on the size of the image.
# 4. **Efficiency has a price, and the multiply–adds do not give the time.** The depthwise separable network has $15\%$ of the parameters and $14\%$ of the multiply–adds and loses $1.7$ points ($0.8681$), a trade, not a free gain; and its epoch is only $23\%$ shorter ($0.43$ s against $0.56$ s) on this GPU, presumably because a depthwise convolution does little arithmetic per value read from memory (we did not profile it). The multiply–adds count the work, not the time.
#
# All the runs have $20$ epochs, and Section 16.11 shows that $40$ epochs give $+1.0$ point to the reference: the comparison is at a fixed and short budget, and a variant that trains faster has an advantage in it.

# %%
def figure_16_8():
    order = tab.sort_values("test acc")
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    y = np.arange(len(order))
    ref = float(tab.loc[tab["model"] == "reference", "test acc"].iloc[0])
    ax.axvline(ref, color="gray", lw=0.9, ls=":")
    ax.errorbar(order["test acc"], y, xerr=order["sd"], fmt="o", color=BLUE, capsize=3, ms=6)
    for yi, (_, r) in zip(y, order.iterrows()):
        ax.text(r["test acc"] + r["sd"] + 0.004, yi, f"{r['parameters'] / 1e3:,.0f}k parameters", va="center", fontsize=8, color="#444")
    ax.set_yticks(y); ax.set_yticklabels(order["model"])
    ax.set_xlabel("test accuracy (mean and standard deviation over 3 seeds)"); ax.set_title("Fashion-MNIST, 20,000 training images: one change at a time")
    ax.set_xlim(order["test acc"].min() - 0.01, order["test acc"].max() + 0.035)
    plt.tight_layout()
    plt.show()


figure_16_8()

# %% [markdown]
# Figure 16.8 shows the table. Seven of the ten variants are in a cluster of $1.5$ points, between $0.8838$ and $0.8990$, and the three that are not (depthwise separable, one convolution per block, $1\times1$ kernels) are those that reduce the capacity or the receptive field. The horizontal scale of the figure, which has to include the $1\times1$ network, compresses the cluster; the table above has the numbers.
#
# ## 16.10 Depth, and why the skip connection helps
#
# Stacking $3\times3$ convolutions enlarges the receptive field linearly in the depth (Proposition 16.6), and the networks that won the ImageNet competitions after 2012 were deeper and deeper. Plain stacks, however, become *harder to train*, not only easier to overfit, past a certain depth: He, Zhang, Ren and Sun (2016) observed that a deeper plain network could have a larger **training** error than a shallower one, which an optimizer that works should not allow, since the deep network can in principle copy the shallow one and set the extra layers to the identity. The **residual block** makes the identity the default: the block computes $\mathbf{x}+F(\mathbf{x})$, and with $F\approx0$ it is the identity (Section 15.6.2 and Proposition 15.9 gave the gradient argument for fully connected networks; it carries over unchanged, with $F$ a pair of convolutions).
#
# We test it with the cleanest design we can: a stem (a $3\times3$ convolution with $32$ filters, batch normalization, ReLU, a $2\times2$ max pooling to $14\times14$), then $d$ further convolutions of $32$ filters with batch normalization, in blocks of two, then global average pooling and a linear layer. In the plain version a block is conv–BN–ReLU–conv–BN–ReLU; in the residual one it is the same with the input added before the last ReLU, ReLU$(\mathbf{x}+\text{BN}(\text{conv}(\text{ReLU}(\text{BN}(\text{conv}(\mathbf{x}))))))$. Both have exactly the same parameters, and both use batch normalization, which is the ingredient that already made plain networks trainable at moderate depth in Chapter 15. The depths are $d\in\{2,4,8,16,32\}$; training set of $20{,}000$ images, $15$ epochs, three seeds.

# %%
class ConvStack(nn.Module):
    """Stem + d convolutions of the same width in blocks of two (plain or residual) + global average pooling + linear layer."""
    def __init__(self, depth, width=32, residual=True, stats=None, in_ch=1, n_classes=10):
        super().__init__()
        self.residual = residual
        self.stem = nn.Sequential(Normalize(*stats), nn.Conv2d(in_ch, width, 3, padding=1), nn.BatchNorm2d(width), nn.ReLU(), nn.MaxPool2d(2))
        self.blocks = nn.ModuleList([nn.ModuleList([nn.Conv2d(width, width, 3, padding=1), nn.BatchNorm2d(width), nn.Conv2d(width, width, 3, padding=1), nn.BatchNorm2d(width)])
                                     for _ in range(depth // 2)])
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(width, n_classes))

    def forward(self, x):
        x = self.stem(x)
        for c1, b1, c2, b2 in self.blocks:
            h = b2(c2(F.relu(b1(c1(x)))))
            x = F.relu(x + h) if self.residual else F.relu(h)
        return self.head(x)


def build_stack(depth, residual, seed=0):
    torch.manual_seed(seed)
    net = ConvStack(depth, residual=residual, stats=FM_STATS)
    for m in net.modules():
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
            nn.init.zeros_(m.bias)
    return net


DEPTHS = (2, 4, 8, 16, 32)
t0 = time.perf_counter()
RES_DEPTH, rows = {}, []
for residual in (False, True):
    for dpt in DEPTHS:
        RES_DEPTH[(residual, dpt)] = run_seeds(lambda s: build_stack(dpt, residual, s), d20, seeds=(0, 1, 2), epochs=15, lr=1e-3, batch=128)
        r = table_row("", RES_DEPTH[(residual, dpt)])
        rows.append({"blocks": "residual" if residual else "plain", "depth d": dpt, "parameters": r["parameters"], "train loss": np.mean([min(x["hist"]["train_loss"]) for x in RES_DEPTH[(residual, dpt)]]),
                     "train acc": r["train acc"], "val loss": r["val loss"], "test acc": r["test acc"], "sd": r["sd"], "s/epoch": r["s/epoch"]})
print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:,.4f}" if abs(v) < 10 else f"{v:,.0f}"))
print(f"[{time.perf_counter() - t0:.0f} s on {DEVICE}]")

# %% [markdown]
# Two things happen. The plain network reaches its smallest training loss at $d=8$ ($0.139$), and *more* layers give a worse training loss: $0.151$ at $16$ and $0.221$ at $32$, with batch normalization, the right initialization and the same $15$ epochs for all. A deeper network that cannot fit the training set as well as a shallower one is the **degradation problem** of He et al., and it is an optimization problem, not overfitting. The residual network has a training loss that decreases at every depth, $0.387$, $0.267$, $0.175$, $0.124$ and $0.101$, and at $d=32$ it is less than half of that of the plain one.
#
# The second thing is that the test accuracy does not follow. The best test accuracy of both families is at $d=8$ ($0.8930$ plain, $0.8916$ residual, indistinguishable), and from $d=8$ to $d=32$ the residual network's training loss falls by $43\%$ while its test accuracy does not move ($0.8916$ to $0.8908$). At $d=32$ the residual network is ahead of the plain one by $1.3$ points ($0.8908$ against $0.8779$, standard deviations $0.002$ and $0.004$) and at the smaller depths the two are within a standard deviation or so of each other, the plain one slightly ahead at $d=2$ and $4$ (by $0.7$ points; we looked for no explanation). With $20{,}000$ images and $15$ epochs the limit of these networks is what they generalize, not what they can fit: the skip connection makes depth *trainable*, which is necessary and not sufficient for making it *useful*, and for the second the tools are the data, the augmentation of the next section and the regularizers of Chapter 15.

# %%
def figure_16_9():
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.0))
    for residual, col, mk, lab in [(False, ORANGE, "s", "plain"), (True, BLUE, "o", "residual")]:
        tr = np.array([[min(x["hist"]["train_loss"]) for x in RES_DEPTH[(residual, d)]] for d in DEPTHS])
        te = np.array([[x["test_acc"] for x in RES_DEPTH[(residual, d)]] for d in DEPTHS])
        axes[0].errorbar(DEPTHS, tr.mean(axis=1), yerr=tr.std(axis=1), color=col, marker=mk, lw=2, capsize=3, label=lab)
        axes[1].errorbar(DEPTHS, 1 - te.mean(axis=1), yerr=te.std(axis=1), color=col, marker=mk, lw=2, capsize=3, label=lab)
    for a, t, yl, ticks in [(axes[0], "smallest training loss reached", "cross-entropy (training)", [0.1, 0.15, 0.2, 0.3, 0.4]), (axes[1], "test error", "test error", [0.105, 0.11, 0.12, 0.14, 0.17])]:
        a.set_xscale("log", base=2); a.set_xticks(DEPTHS); a.set_xticklabels(DEPTHS); a.set_yscale("log"); a.minorticks_off()
        a.set_yticks(ticks); a.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        a.set_xlabel("depth $d$ (convolutions after the stem)"); a.set_ylabel(yl); a.set_title(t); a.legend(frameon=False)
    plt.tight_layout()
    plt.show()


figure_16_9()

# %% [markdown]
# Figure 16.9 shows the two measures against the depth. In the left panel the plain network turns up after $d=8$ while the residual one keeps going down; in the right panel the two test errors follow each other and have the same minimum at $d=8$. The error bars of the residual network at $d=16$ are the widest of the figure: the seeds differ most there (a standard deviation of $0.0094$ in the accuracy).
#
# ## 16.11 Augmentation: building the symmetry into the data
#
# The convolution makes a model *equivariant* to translations by construction, but the classifier as a whole is not *invariant* to them (Section 16.8.5), and it is not invariant to any other transformation. The other way to teach a symmetry is **data augmentation**: apply the transformation to the training images, at random, in every epoch, so that the model sees a different version each time, and the label stays. For clothing, a shift of a couple of pixels and a left–right mirror image do not change the class. (They would for digits, where a mirror image of a 2 is not a 2; whether a transformation preserves the label is a fact about the *task*, not about the data, which no experiment on the data can certify.)
#
# The augmentation is carried out on the device, on the whole batch at once, with `affine_grid` and `grid_sample` (nearest-neighbor interpolation, so that a shift by whole pixels is exact, with zeros, i.e. black, entering from the border). The first cell checks that a shift by two pixels is the same operation as the `translate` of Section 16.8.5, and draws what the transformation does.

# %%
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


xs = FM["test"][0][:8]
ones = torch.full((8,), 2, device=DEVICE)
print("shift by 2 equals translate(x, -2):", bool(torch.equal(affine_shift(xs, ones), translate(xs, -2))),
      "| mirror equals torch.flip:", bool(torch.equal(affine_shift(xs, torch.zeros(8, device=DEVICE), None, torch.ones(8, dtype=torch.bool, device=DEVICE)), torch.flip(xs, dims=[-1]))))


def figure_16_10():
    torch.manual_seed(SEED)
    aug = make_augment(2, flip=True)
    fig, axes = plt.subplots(3, 8, figsize=(10.5, 4.1))
    for c, i in enumerate(range(8)):
        img = FM["train"][0][i:i + 1]
        axes[0, c].imshow(img[0, 0].cpu(), cmap="gray_r"); axes[0, c].set_title(CLASSES[int(FM["train"][1][i])], fontsize=7)
        for r in (1, 2):
            axes[r, c].imshow(aug(img)[0, 0].cpu(), cmap="gray_r")
    for a in axes.ravel():
        a.set_xticks([]); a.set_yticks([]); a.grid(False)
    axes[0, 0].set_ylabel("original", fontsize=8); axes[1, 0].set_ylabel("augmented", fontsize=8); axes[2, 0].set_ylabel("augmented", fontsize=8)
    plt.tight_layout()
    plt.show()


figure_16_10()

# %% [markdown]
# Figure 16.10 shows the augmentation. The first row has eight training images and the next two have two random draws each of the augmentation: shifts of up to two pixels (the border is filled with black), and a mirror image with probability one half. The first check printed above is exact: the shift by `affine_grid` is the same operation as `translate`, and the mirror image is `torch.flip`.
#
# We train the reference network with no augmentation, with random shifts of up to two pixels in both directions, and with shifts and mirror images, on $5000$ and on $20{,}000$ training images. Augmentation needs more epochs, because each is a weaker lesson: all runs get twice the epochs of the rule of Section 16.8.4 (so the same number of updates for all three variants of a given size). We report the accuracy on the test set as it is and on the test set shifted by three pixels.

# %%
AUGS = {"none": None, "shifts up to 2 px": make_augment(2), "shifts and mirror images": make_augment(2, flip=True)}
t0 = time.perf_counter()
RES_AUG, rows = {}, []
for n in (5000, 20000):
    d = subset(FM, n)
    for name, aug in AUGS.items():
        RES_AUG[(name, n)] = run_seeds(lambda s: build_cnn(REF_SPEC, s), d, seeds=(0, 1, 2), epochs=2 * epochs_for(n), lr=1e-3, batch=128, augment=aug)
        acc_shift = [evaluate(r["model"], translate(FM["test"][0], 3), FM["test"][1])[1] for r in RES_AUG[(name, n)]]
        r = table_row(name, RES_AUG[(name, n)])
        rows.append({"n": n, "augmentation": name, "epochs": 2 * epochs_for(n), "train acc": r["train acc"], "val loss": r["val loss"], "test acc": r["test acc"], "sd": r["sd"],
                     "test acc, shifted by 3": np.mean(acc_shift)})
print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:.4f}"))
print(f"[{time.perf_counter() - t0:.0f} s on {DEVICE}]")

# %% [markdown]
# Three observations. First, on the test set as it is, augmentation changes the accuracy little: $+0.003$ and $+0.009$ at $n=5000$ with shifts and with shifts and mirror images, $+0.0025$ and $+0.003$ at $n=20{,}000$, with standard deviations of $0.002$ to $0.008$, so that only the largest of them, $+0.009$, is perhaps visible, and the mirror image adds to the shifts at most a little. Second, on the shifted test set the gain is $5.9$ and $6.4$ points at $n=5000$ ($0.8050$ to $0.8644$ and $0.8694$) and $5.9$ and $5.7$ at $n=20{,}000$ ($0.8250$ to $0.8841$ and $0.8817$): the model that was trained on shifted images is robust to shifts and the one that was not, is not (Section 16.8.5), even though both are convolutional. Third, the training accuracy decreases ($0.991$ to $0.945$ at $n=5000$, $0.960$ to $0.918$ at $n=20{,}000$) and the gap between the training and the test accuracy shrinks from $0.118$ to $0.063$ and from $0.066$ to $0.021$: augmentation is a regularizer, the model fits the training images less well and overfits less, and it needs more epochs to get there. The row of $n=20{,}000$ without augmentation, at $40$ epochs, has $0.8945$, a point above the $0.8847$ of the same network at $20$ epochs in Section 16.8.4.
#
# ## 16.12 Speed and reproducibility on a GPU
#
# Chapter 15 ended with the arithmetic of a GPU: a convolution is a large matrix product (Section 16.3.3), the operation for which it is built, and the networks of this chapter are the first of the book for which a GPU makes a visible difference. We measure the throughput, in training images per second, of the reference network on `CPU` and on `DEVICE` with three batch sizes. The first epoch is discarded (it contains the initialization of the libraries and, on a GPU, the selection of the convolution algorithms), and the clock is synchronized before and after every epoch, as in the training function.

# %%
def throughput(device, batch, n=5000, epochs=3):
    r = fit(build_cnn(REF_SPEC, 0), subset(FM, n), epochs=epochs, batch=batch, seed=0, device=device)
    return n / float(np.median(r["hist"]["seconds"][1:]))


print(f"CPU threads: {torch.get_num_threads()} | DEVICE: {DEVICE}")
rows = []
for b in (64, 256, 1024):
    cpu_ips = throughput(CPU, b)
    dev_ips = throughput(DEVICE, b) if DEVICE.type != "cpu" else cpu_ips
    rows.append({"batch size": b, "CPU (images/s)": cpu_ips, f"{DEVICE.type} (images/s)": dev_ips, "speed-up": dev_ips / cpu_ips})
print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:,.1f}"))

# %% [markdown]
# The reference network trains $6.6$ to $7.2$ times faster on the GPU than on the CPU of the machine ($20$ threads of $28$ logical cores), $30{,}000$ images per second against $4000$. That is a visible gain, and a modest one: the network is small and so are its images, and the throughput does not grow with the batch size (it falls, to $25{,}000$ images per second, at $1024$), which suggests that the batch of $64$ already keeps this GPU busy. On the same machine the perceptron of Chapter 15 was *slower* on the GPU for widths up to $256$ (Section 15.9). The convolution is the first operation of the book for which a GPU pays, and the larger the images and the networks, the more it pays; we did not use mixed precision or the memory layout `channels_last`, which help on large networks and are left out. For the whole chapter, the cells on the GPU take about $31$ minutes.
#
# **Reproducibility.** Section 15.8.5 established that a seed fixes the result only if every operation is deterministic, and that on a GPU some are not. The convolution is one of the cases: `cuDNN`, the library that implements it, chooses among several algorithms, and some of them add the partial results in an order that is not fixed. We train the same model twice with the same seed, for three epochs, and compare the weights, on the CPU, on the GPU with the default settings, and on the GPU with `torch.backends.cudnn.deterministic = True`.

# %%
def flat_weights(model):
    return torch.cat([p.detach().flatten().cpu() for p in model.parameters()])


old = (torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark)
rows = []
d5k = subset(FM, 5000)
configs = [("CPU", CPU, False)] + ([("GPU, default settings", DEVICE, False), ("GPU, cudnn.deterministic = True", DEVICE, True)] if DEVICE.type == "cuda" else
                                   ([(f"{DEVICE.type}, default settings", DEVICE, False)] if DEVICE.type != "cpu" else []))
for label, dev, det in configs:
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = det, False
    runs2 = [fit(build_cnn(REF_SPEC, 0), d5k, epochs=3, batch=128, seed=0, device=dev) for _ in range(2)]
    w1, w2 = flat_weights(runs2[0]["model"]), flat_weights(runs2[1]["model"])
    rows.append({"setting": label, "identical weights": bool(torch.equal(w1, w2)), "largest weight difference": float((w1 - w2).abs().max()),
                 "validation loss, run 1": runs2[0]["val_loss"], "validation loss, run 2": runs2[1]["val_loss"], "test accuracy, run 1": runs2[0]["test_acc"], "test accuracy, run 2": runs2[1]["test_acc"]})
torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = old
print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:.3e}" if v < 1e-3 and v > 0 else f"{v:.4f}"))

# %% [markdown]
# On the CPU the two runs are identical to the last bit. On the GPU with the default settings they are *not*: after three epochs the largest difference between the weights of the two runs is $0.016$, the validation losses are $0.7806$ and $0.7798$ and the test accuracies $0.7354$ and $0.7355$ (one image of $10{,}000$). The differences presumably start at the level of rounding, and training amplifies them. With `cudnn.deterministic = True` the two runs are identical, for this network and on this machine. It is not a general guarantee: other operations have no deterministic implementation on a GPU, and `torch.use_deterministic_algorithms(True)` is the switch that reports them (Section 15.8.5); we did not measure what the deterministic algorithms cost in time. The practical rule is that of the tables of this chapter: report the mean and the spread over seeds ($0.002$ to $0.008$ in accuracy here), which are much larger than the nondeterminism of the device (one image in $10{,}000$ here), and expect a re-execution on a GPU to change the last digits of every table, not the conclusions.

# %% [markdown]
# ## 16.13 Summary
#
# - **What a dense layer ignores (Section 16.2).** Distances, inner products and the first layer of a perceptron are invariant to a fixed permutation of the pixels (Proposition 16.1): softmax regression, $3$-nearest neighbors and the Gaussian SVM make *the same* $450$ predictions on shuffled Digits, and a perceptron on $20{,}000$ shuffled Fashion-MNIST images has $0.8674$ against $0.8679$. Neighboring pixels are related (a mean absolute correlation of $0.41$ at one pixel, $0.09$ beyond four), and a dense layer that keeps the size of a $224\times224$ photograph would have $2.3\times10^{10}$ weights.
# - **The convolution (Section 16.3).** A layer with $O\,(Ck_hk_w+1)$ parameters, whatever the size of the image, and $O\,Ck_hk_wH_\mathrm{out}W_\mathrm{out}$ multiply–adds (16.4); the output has the size (16.3). The loops and the matrix product of patches agree to $5\times10^{-15}$. A dense layer of the same shape has $HW/(k_hk_w)$ times more multiply–adds ($87$ for the $28\times28$ layers) and tens of thousands of times more weights.
# - **Symmetry (Section 16.4).** A convolution commutes with translations (exactly with periodic padding, with zero padding away from the border, only with the even translations for a stride of $2$), and the *only* linear maps that commute with all the translations are the circular convolutions (Theorem 16.5), a space of dimension $N$ against $N^2$, diagonalized by the Fourier transform ($7\times10^{-15}$). A global pooling gives an invariance (Corollary 16.4).
# - **Receptive field (Section 16.5).** It grows by $d(k-1)j$ per layer (16.6), equal to the measured support for five stacks; $212$ for VGG-16 and $435$ for ResNet-18. The *effective* field has a standard deviation $\sqrt{2L/3}$ and grows like $\sqrt L$: $21$ of $65$ pixels hold $95\%$ of the influence for $L=32$.
# - **Backpropagation (Sections 16.6 and 16.7).** The gradients of the convolution (16.7–16.9) agree with central differences to $1.6\times10^{-8}$, and the whole NumPy network of $1370$ parameters with PyTorch's autograd to $2\times10^{-16}$ in double precision, including $100$ steps of gradient descent ($7\times10^{-16}$ on the weights). On Digits it has $0.9791\pm0.0044$.
# - **Convolutions against the rest (Section 16.8).** On Digits the perceptron ($0.9796$), the small CNNs ($0.9782$ to $0.9853$) and the SVM ($0.9889$) cannot be separated. On Fashion-MNIST the CNN ($66{,}026$ parameters) is ahead of the perceptron ($235{,}146$) at every size, $0.9128$ against $0.8845$ at $55{,}000$ images, and the CNN trained on $5000$ images ($0.8750$) beats the perceptron trained on $20{,}000$ ($0.8679$) and the SVM ($0.8573$). On shuffled pixels the CNN loses $9$ points and ends $7$ below the perceptron; on test images shifted by two pixels the perceptron loses $31$ points and the CNN $4.5$.
# - **Ablations (Section 16.9).** Batch normalization, the kind of pooling and the kernel size make no difference at the precision of three seeds; the stride-2 convolution has the same accuracy with $41\%$ of the multiply–adds. What matters is the receptive field (one convolution per block: $-4.8$ points; $1\times1$ kernels: $0.539$) and the capacity. The depthwise separable network has $15\%$ of the parameters and loses $1.7$ points, and its epoch is only $23\%$ shorter.
# - **Depth and skip connections (Section 16.10).** A plain network with batch normalization has a *worse training loss* at $d=32$ than at $d=8$ ($0.221$ against $0.139$); the residual one improves down to $0.101$. The test accuracy peaks at $d=8$ for both ($0.893$, $0.892$): the skip connection makes depth trainable and does not make it useful at this data size.
# - **Augmentation (Section 16.11).** Random shifts and mirror images change the clean test accuracy by $+0.003$ to $+0.009$, and the accuracy on images shifted by three pixels by $+5.7$ to $+6.4$ points; they halve to a third of the gap between training and test accuracy.
# - **GPU and reproducibility (Section 16.12).** The reference network trains $6.6$ to $7.2$ times faster on the GPU than on the CPU. Two GPU runs with the same seed differ (the weights by $0.016$ after three epochs) unless `cudnn.deterministic = True`; the CPU runs are identical.
#
# :::{admonition} What to do with an image classifier
# :class: note
# | situation | do | because |
# |---|---|---|
# | images with local structure, more than a few hundred examples | a convolutional network, not a perceptron | it uses locality and sharing: $5000$ images do more than $20{,}000$ (Section 16.8.4) |
# | tiny, centered images ($8\times8$ digits) | do not expect a gain; compare with a Gaussian SVM | all the models are within noise (Section 16.8.2) |
# | the pixels have no spatial order (tabular data, shuffled features) | not a convolution | on shuffled pixels it is $7$ points below a perceptron (Section 16.8.5) |
# | the test images may be shifted | augment with shifts | $+6$ points at three pixels; the equivariance of the layers is not an invariance (Sections 16.4 and 16.11) |
# | choosing the depth | grow it until the receptive field covers the objects, then use skip connections | one convolution per block loses $4.8$ points; plain stacks get a worse training loss at $d=32$ (Sections 16.9 and 16.10) |
# | downsampling | a stride-2 convolution is a cheap alternative to pooling | same accuracy at $41\%$ of the multiply–adds (Section 16.9) |
# | comparing architectures | compute the parameters and multiply–adds from the list of layers, *and* time them | the two are not proportional: the depthwise network has $14\%$ of the work and $77\%$ of the time (Sections 16.9 and 16.12) |
# | a learning rate that is hard to guess | batch normalization | it widens the range of rates that work (Exercise 16.8); it does not raise the best accuracy |
# | reproducing a number from a GPU | `cudnn.deterministic = True` for convolutions, and report the mean and the spread of several seeds | the device alone changes the weights in the second digit (Section 16.12) |
# :::
#
# ### Data sources
#
# - *Digits*: E. Alpaydin and C. Kaynak, "Optical Recognition of Handwritten Digits", UCI Machine Learning Repository (1998). Bundled with scikit-learn; $1797$ images of $8\times8$ pixels divided by $16$, with the stratified $1347/450$ split of the earlier chapters and the $1077/270$ division of the training part into training and validation (Chapter 14).
# - *Fashion-MNIST*: H. Xiao, K. Rasul and R. Vollgraf, "Fashion-MNIST: a novel image dataset for benchmarking machine learning algorithms", arXiv:1708.07747 (2017). MIT license. $70{,}000$ images of $28\times28$ pixels, in ten classes, downloaded by `torchvision` to the folder `data/` the first time; the $60{,}000$ training images are divided here into $55{,}000$ for training and $5000$ for validation (stratified, seed $42$), and the $10{,}000$ test images are used once per model.
# - *Constructed data* (flagged in the text): the random images and filters of Sections 16.3, 16.4 and 16.6, the random positive stacks of Section 16.5 and the random tensors of Section 16.9.
#
# ### Further reading
#
# - K. Fukushima, "Neocognitron: a self-organizing neural network model for a mechanism of pattern recognition unaffected by shift in position", *Biological Cybernetics* 36, 193–202 (1980), the architecture with local, shared feature detectors; Y. LeCun, B. Boser, J. S. Denker, D. Henderson, R. E. Howard, W. Hubbard and L. D. Jackel, "Backpropagation applied to handwritten zip code recognition", *Neural Computation* 1(4), 541–551 (1989), and Y. LeCun, L. Bottou, Y. Bengio and P. Haffner, "Gradient-based learning applied to document recognition", *Proceedings of the IEEE* 86(11), 2278–2324 (1998), the training of such a network by backpropagation (LeNet-5, Section 16.5).
# - A. Krizhevsky, I. Sutskever and G. E. Hinton, "ImageNet classification with deep convolutional neural networks", *Advances in Neural Information Processing Systems* 25 (2012), the network that made the GPU the standard device; K. Simonyan and A. Zisserman, "Very deep convolutional networks for large-scale image recognition", *International Conference on Learning Representations* (2015), VGG-16 of Section 16.5.
# - K. He, X. Zhang, S. Ren and J. Sun, "Deep residual learning for image recognition", *IEEE Conference on Computer Vision and Pattern Recognition* (2016), for Section 16.10 and the degradation problem.
# - W. Luo, Y. Li, R. Urtasun and R. Zemel, "Understanding the effective receptive field in deep convolutional neural networks", *Advances in Neural Information Processing Systems* 29 (2016), for Section 16.5.3; V. Dumoulin and F. Visin, "A guide to convolution arithmetic for deep learning", arXiv:1603.07285 (2016), for the sizes (16.3) with padding, stride and dilation, and for the transposed convolution.
# - A. G. Howard et al., "MobileNets: efficient convolutional neural networks for mobile vision applications", arXiv:1704.04861 (2017), for the depthwise separable convolution of Section 16.9; J. T. Springenberg, A. Dosovitskiy, T. Brox and M. Riedmiller, "Striving for simplicity: the all convolutional net", *ICLR Workshop* (2015), for the replacement of pooling by strides; M. Lin, Q. Chen and S. Yan, "Network in network", *International Conference on Learning Representations* (2014), for the $1\times1$ convolution and the global average pooling.
# - R. Zhang, "Making convolutional networks shift-invariant again", *International Conference on Machine Learning* (2019), for the aliasing of the strides and poolings that Section 16.4.1 measures; I. Goodfellow, Y. Bengio and A. Courville, *Deep Learning*, MIT Press, 2016 (free online), Chapter 9, for the standard account.
#
# ## 16.14 Exercises
#
# Difficulty: ★ warm-up, ★★ core, ★★★ challenge. Try each exercise before reading the hint; solutions and detailed outlines are in [Appendix C](../appendices/appendix_c_solutions.ipynb).
#
# ### Manual (analytical) exercises
#
# **Exercise 16.1 ★ — Arithmetic of a stack.** The input is a $3\times32\times32$ image. The layers are: a $5\times5$ convolution with $16$ filters and padding $2$; a $2\times2$ max pooling; a $3\times3$ convolution with $64$ filters, stride $2$ and padding $1$; a $3\times3$ convolution with $64$ filters, dilation $2$ and padding $2$; a global average pooling; a linear layer to $10$ outputs. For each layer give the shape of the output, the number of parameters, the number of multiply–adds, the receptive field and the jump. What are the totals?
#
# *Hint.* Use (16.3) for the sizes, (16.4) for the costs and (16.6) for the receptive field, with $d$ in the kernel term, $r_l=r_{l-1}+d(k-1)j_{l-1}$; the pooling has $k=2$ and the stride $2$.
#
# **Exercise 16.2 ★★ — Dilation.** (a) Show that a $3\times3$ convolution with dilation $2$ is the same as a $5\times5$ convolution whose filter has zeros between the nine weights. (b) What is the receptive field of $L$ layers of $3\times3$ filters with the dilations $1,2,4,\dots,2^{L-1}$? How many ordinary $3\times3$ layers have the same field? (c) For $L=4$ and $C=32$ channels in and out, without biases, compare the number of weights of the dilated stack with that of the ordinary stack of the same receptive field and with that of one convolution with a filter of that size.
#
# *Hint.* (b) Apply (16.6) and sum the geometric series. (c) $9C^2$ weights per $3\times3$ layer, $k^2C^2$ for a $k\times k$ filter.
#
# **Exercise 16.3 ★★ — Two more backward passes.** (a) Derive the gradient of the loss with respect to the input of a $2\times2$ average pooling with stride $2$, given the gradient with respect to its output. (b) Derive the three gradients of a depthwise $3\times3$ convolution (one filter per channel, `groups=C`). (c) Check both against central differences, as in Section 16.6, on a small random tensor.
#
# *Hint.* (a) Each input of a window contributes to one output with the weight $1/4$. (b) The channels are independent: it is the formulas of Proposition 16.7 for each channel with $C=O=1$.
#
# **Exercise 16.4 ★★★ — Commuting with translations and with the mirror image.** On images of $H\times W$ pixels with periodic translations, let $\mathbf{M}$ be the mirror image $x[i,j]\mapsto x[i,-j \bmod W]$. (a) Show that a circular convolution $\mathbf{A}$ with the kernel $a$ commutes with $\mathbf{M}$ if and only if $a[i,j]=a[i,-j\bmod W]$. (b) What is the dimension of the space of the linear maps that commute with the translations *and* with $\mathbf{M}$? Check it for $H=W=6$. (c) What does it say about a convolutional layer with a $3\times3$ filter that should treat an image and its mirror image alike?
#
# *Hint.* (a) Compute $\mathbf{M}\mathbf{A}\mathbf{M}^{-1}$ on a basis image: it is the circular convolution with the mirrored kernel, and the commutant of the translations is determined by the kernel (Theorem 16.5). (b) Count the free values of a kernel with this symmetry: $-j\bmod W$ pairs the columns, except for $j=0$ and, if $W$ is even, $j=W/2$.
#
# **Exercise 16.5 ★★ — A bias before a batch normalization.** A convolution with the bias $b_o$ in channel $o$ is followed by batch normalization (the mean and the variance over the batch and the positions, per channel). (a) Show that the output does not depend on $\mathbf{b}$ and that the gradient of the loss with respect to $\mathbf{b}$ is zero. (b) How many parameters of the reference network of Section 16.8.3 are redundant? (c) Is the statement still true at evaluation, with the running statistics?
#
# *Hint.* (a) The bias is a constant added to all the positions of a channel, and the mean subtracts it. (c) The running mean has the same bias in it.
#
# **Exercise 16.6 ★★ — Convolutions that are dense layers.** (a) Show that a $1\times1$ convolution from $C$ to $O$ channels is the dense layer $\mathbb{R}^C\to\mathbb{R}^O$ applied, with the same weights, at every position. (b) Show that a convolution whose filter has the size of the image, without padding, is a dense layer on the flattened image. (c) Count the parameters of a $1\times1$ convolution from $5$ to $7$ channels and of the dense layer from the $5\times6\times6$ values of an image to $7$ outputs.
#
# *Hint.* In (b) the output has one position, and (16.2) is an inner product of the filter with the whole image.
#
# ### Python (computational) exercises
#
# The Python exercises use the Fashion-MNIST data `FM`, the list of layers `cnn_spec` with `REF_SPEC` and `ABL_BASE`, `build_cnn`, `fit`, `run_seeds`, `subset`, `epochs_for`, `translate` and `make_augment` of Sections 16.7 to 16.11; each network is trained with the selection of the epoch by the validation loss on `DEVICE` (it takes a few minutes; shorten the number of epochs if there is no GPU).
#
# **Exercise 16.7 ★★ — Test-time augmentation.** Train the reference network on $20{,}000$ images with the shifts and mirror images of Section 16.11, three seeds. At test time average the predicted *probabilities* over several versions of each test image: the original and its mirror image; the original and four shifts by one pixel; all six. Report the test accuracy of each choice. Does it help, and how does it compare with the standard deviation over the seeds?
#
# *Hint.* Use `F.softmax` on the outputs of the model for each version and average before the `argmax`; `translate(x, dx, dy)` shifts a batch. Compare the versions *within* each model.
#
# **Exercise 16.8 ★★ — Batch normalization and the learning rate.** Train the reference network, with and without batch normalization (`norm=True` or `False` in `cnn_spec`), for the learning rates $10^{-4}$, $3\cdot10^{-4}$, $10^{-3}$, $3\cdot10^{-3}$, $10^{-2}$ and $3\cdot10^{-2}$, on $20{,}000$ images, $10$ epochs, three seeds. Report the validation loss and the test accuracy. Which learning rates work with each, and what is the best accuracy of each? How does a run that does not work look?
#
# *Hint.* A run that has failed need not produce a `nan`: look at the training loss in relation to $\ln10$.
#
# **Exercise 16.9 ★★ — A transformation that changes the label.** Repeat the experiment of Section 16.11 with an augmentation by *vertical* flips (a mirror image up–down, with probability one half), on $20{,}000$ images and $40$ epochs, three seeds. Predict first: should it help? Then report the test accuracy overall and **by class**, with and without it.
#
# *Hint.* Whether a transformation keeps the label is a fact about the task. The overall accuracy is an average over ten classes; print the accuracy of each, `(pred[y == c] == c).float().mean()`, averaged over the seeds.
#
# **Exercise 16.10 ★★ — The width of the network.** Train the reference network with the widths $(8,16)$, $(16,32)$, $(32,64)$, $(64,128)$ and $(128,256)$ (the `widths` argument of `cnn_spec`) on $20{,}000$ images, $20$ epochs, three seeds. Report the number of parameters, the validation loss, the training and test accuracy and the time per epoch. Fit the slope of $\log(\text{test error})$ against $\log(\text{parameters})$. Is the line a good description of the points?
#
# *Hint.* `np.polyfit(np.log(params), np.log(1 - acc), 1)[0]`. Look at the time per epoch for the two narrowest networks.
#
# ## What comes next
#
# Chapter 16 gave the convolution its mathematics (what it is, what it commutes with, how a gradient goes through it, what a stack of them can see), implemented it twice, in NumPy and checked against PyTorch to rounding, and measured what it is worth: for clothing images, a network with three times fewer parameters than a perceptron is better at every size of the training set, and the perceptron needs more than four times the data to catch up, and it also found where the gain is not: eight-pixel digits, shuffled pixels, a convolution with one-pixel kernels. It measured the translation robustness that the structure gives and the one that augmentation adds, what the skip connections do and do not do for depth, and what a GPU does for the speed and for the reproducibility.
#
# The networks of this chapter were trained from scratch on $55{,}000$ small gray-scale images. Chapter 17 turns to the applications: images that are large and in color, for which one does not train from scratch but starts from a network trained on another task (transfer learning, with the models of `torchvision`, of which Section 16.9 only counted the parameters of ResNet-18); the same convolution in one dimension, on text and on audio; and the question of what a trained network looks at, with Grad-CAM, the companion of the permutation importance of Section 15.8.3.
