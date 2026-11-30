# Notation and Conventions

This page collects the notation used throughout the book. Do not try to memorize it: each symbol is introduced again where it first appears, and you can return here whenever you need.

## Numbers, vectors, and matrices

| Symbol | Meaning |
|---|---|
| $a,\ x,\ \lambda$ | Scalars (italic lowercase letters) |
| $\mathbf{x},\ \mathbf{w}$ | Column vectors (bold lowercase letters) |
| $\mathbf{A},\ \mathbf{X}$ | Matrices (bold uppercase letters) |
| $\mathbf{A}^\top,\ \mathbf{A}^{-1}$ | Transpose and inverse of a matrix |
| $\mathbf{I}$ | Identity matrix |
| $\mathbb{R},\ \mathbb{R}^d,\ \mathbb{R}^{n\times d}$ | Real numbers, real vectors of length $d$, real matrices with $n$ rows and $d$ columns |
| $\mathbf{x}^\top\mathbf{y}$ | Dot product of two vectors |
| $\lVert\mathbf{x}\rVert_2,\ \lVert\mathbf{x}\rVert_1$ | Euclidean norm and $\ell_1$ norm |
| $\lVert\mathbf{A}\rVert_F$ | Frobenius norm of a matrix |

## Data

| Symbol | Meaning |
|---|---|
| $n$ | Number of samples (examples) |
| $d$ | Number of features (input dimension) |
| $K$ | Number of classes or clusters |
| $\mathbf{x}_i\in\mathbb{R}^d$ | The $i$-th input vector |
| $y_i$ | The label or target of the $i$-th example |
| $\mathbf{X}\in\mathbb{R}^{n\times d}$ | Data matrix: its $i$-th row is $\mathbf{x}_i^\top$ |
| $\mathbf{y}\in\mathbb{R}^{n}$ | Vector of all targets |
| $S=\{(\mathbf{x}_i,y_i)\}_{i=1}^{n}$ | Training set |

In code, the data matrix is an array `X` of shape `(n, d)`, with one sample per row, which is the convention of scikit-learn.

## Learning

| Symbol | Meaning |
|---|---|
| $f$ | A prediction function; $\hat{y}=f(\mathbf{x})$ is the prediction for $\mathbf{x}$ |
| $\mathcal{H}$ | Hypothesis space: the set of functions a method can choose from |
| $\mathbf{w},\ b$ | Weights and bias of a model |
| $\boldsymbol{\theta}$ | Generic vector of parameters |
| $\ell(y,\hat{y})$ | Loss on a single example |
| $R(f)$ | Expected risk of $f$ |
| $\hat{R}_S(f)$ | Empirical risk of $f$ on the training set $S$ |
| $\lambda$ | Regularization strength |
| $\eta$ | Learning rate |
| $\nabla_{\mathbf{w}} L$ | Gradient of the function $L$ with respect to $\mathbf{w}$ |
| $\operatorname{argmin}_{\mathbf{w}}\, L(\mathbf{w})$ | The value of $\mathbf{w}$ that minimizes $L$ |

## Statistical learning theory (Chapter 3)

| Symbol | Meaning |
|---|---|
| $f^\ast,\ R^\ast$ | Bayes predictor and Bayes risk: the smallest risk of any function |
| $\eta(\mathbf{x})$ | Regression function $\mathbb{E}[y \mid \mathbf{x}]$ (for $y\in\{0,1\}$ it is $\mathbb{P}(y=1\mid\mathbf{x})$); not the learning rate |
| $\hat f_S$ | The function chosen by empirical risk minimization on the training set $S$ |
| $f_{\mathcal{H}}$ | The best function in $\mathcal{H}$, that is, the one with the smallest expected risk |
| $\varepsilon,\ \delta$ | Accuracy and failure probability of a guarantee: "with probability at least $1-\delta$, the error is at most $\varepsilon$" |
| $\Pi_{\mathcal{H}}(n)$ | Growth function: the largest number of labelings of $n$ points that $\mathcal{H}$ can produce |
| $d_{\mathrm{VC}}$ | Vapnik–Chervonenkis dimension: the size of the largest set of points that $\mathcal{H}$ can label in all possible ways |
| $\hat{\mathfrak{R}}_S(\mathcal{F}),\ \mathfrak{R}_n(\mathcal{F})$ | Empirical and expected Rademacher complexity of a class $\mathcal{F}$ |

## Local methods and bias–variance (Chapter 4)

| Symbol | Meaning |
|---|---|
| $N_k(\mathbf{x})$ | The set of the $k$ training points nearest to $\mathbf{x}$ (its $k$ nearest neighbors) |
| $\hat f_k(\mathbf{x})$ | The prediction of the $k$-nearest-neighbor method at $\mathbf{x}$ |
| $f$ | The true regression function, $f(\mathbf{x}) = \mathbb{E}[y\mid\mathbf{x}]$ (the function called $\eta$ in Chapter 3) |
| $\sigma^2$ | Variance of the noise, $y = f(\mathbf{x}) + \varepsilon$ |
| $\text{bias}^2,\ \text{variance}$ | Squared systematic error and sensitivity to the training set of a prediction $\hat f_S(\mathbf{x}_0)$: $\mathbb{E}[(y_0-\hat f_S(\mathbf{x}_0))^2]=\sigma^2+\text{bias}^2+\text{variance}$ |

## Model evaluation (Chapter 5)

| Symbol | Meaning |
|---|---|
| $K,\ \kappa(i)$ | Number of folds of cross-validation; the index of the fold that contains example $i$ |
| $\mathrm{CV}_K$ | The $K$-fold cross-validation estimate of the error: the average loss of each example under the model fitted without its fold |
| $n_{\mathrm{val}},\ m$ | Size of a validation set; number of candidate models or configurations among which the best is selected |
| $\mathrm{TP},\ \mathrm{FP},\ \mathrm{FN},\ \mathrm{TN}$ | Entries of the confusion matrix: true positives, false positives, false negatives, true negatives |
| $\text{TPR}(t),\ \text{FPR}(t)$ | True-positive rate (recall) and false-positive rate of the rule "predict positive if the score is at least $t$" |
| $S^+,\ S^-$ | Score of a randomly chosen positive and of a randomly chosen negative example |
| $\text{AUC},\ \text{AP}$ | Area under the ROC curve; average precision (area under the precision–recall curve) |
| $F_\beta$ | Weighted harmonic mean of precision and recall; $\beta > 1$ gives more weight to recall |
| $\pi$ | Prevalence: the fraction of positive examples in the population |
| $c_{FP},\ c_{FN},\ t^\ast$ | Costs of a false positive and of a false negative; the cost-optimal threshold $t^\ast = c_{FP}/(c_{FP}+c_{FN})$ for calibrated probabilities |
| $h_{ii}$ | Leverage of example $i$ in linear regression (diagonal of the hat matrix); the leave-one-out residual is $e_i/(1-h_{ii})$ |

## Linear models and regularization (Chapter 6)

| Symbol | Meaning |
|---|---|
| $\lambda,\ \hat{\mathbf{w}}_\lambda$ | Strength of the $\ell_2$ penalty and the ridge estimator, which minimizes $\lVert\mathbf{y}-\mathbf{X}\mathbf{w}\rVert^2+\lambda\lVert\mathbf{w}\rVert^2$ (`alpha` in scikit-learn's `Ridge`); for logistic regression the objective is the mean loss plus $\tfrac\lambda2\lVert\mathbf{w}\rVert^2$. The intercept is never penalized |
| $\sigma_j,\ \mathbf{u}_j,\ \mathbf{v}_j,\ f_j(\lambda)$ | Singular values and left and right singular vectors of the centered feature matrix; shrinkage factors $f_j(\lambda)=\sigma_j^2/(\sigma_j^2+\lambda)$ of ridge. (Do not confuse $\sigma_j$ with $\sigma^2$, the noise variance, nor with $\sigma(\cdot)$, the sigmoid) |
| $\mathbf{H}_\lambda,\ \mathrm{df}(\lambda)$ | Smoother (hat) matrix of ridge, $\hat{\mathbf{y}}=\mathbf{H}_\lambda\mathbf{y}$, and effective degrees of freedom $\mathrm{df}(\lambda)=\operatorname{tr}\mathbf{H}_\lambda=\sum_jf_j(\lambda)$ (plus 1 for the intercept) |
| $\mathrm{VIF}_j$ | Variance inflation factor of feature $j$, $1/(1-R_j^2)$ with $R_j^2$ the $R^2$ of regressing feature $j$ on the others |
| $\sigma(z)$ | Logistic function (sigmoid) $1/(1+e^{-z})$; the log-odds $\log\frac{\eta}{1-\eta}$ are linear in the features |
| $\tilde{\mathbf{X}},\ \boldsymbol\theta$ | Design matrix with a column of ones in front, and the parameter vector $(b,\mathbf{w})$ that includes the intercept |
| $p_i,\ \mathbf{S}$ | Predicted probability of class 1 for example $i$; the diagonal matrix $\mathbf{S}=\mathrm{diag}\big(p_i(1-p_i)\big)$ of the Newton weights. (Elsewhere in the chapter $p$ is the number of parameters) |
| $m_i,\ L,\ J_\lambda$ | Signed score $m_i=(2y_i-1)z_i$; negative log-likelihood (log-loss, cross-entropy) $L=\sum_i\log(1+e^{-m_i})$; penalized objective $J_\lambda$ |
| $C$ | Inverse regularization strength of scikit-learn: $C$ multiplies the sum of the losses, so $\lambda=1/(Cn)$ |
| $K,\ p_k(\mathbf{x}),\ \mathbf{w}_k,\ b_k$ | In softmax regression, $K$ is the number of classes (in Chapter 5 it is the number of folds), the probability of class $k$ and the weights and intercept of its score |
| $\boldsymbol\varphi(\mathbf{x})$ | Feature map: a fixed function from $\mathbb{R}^d$ to $\mathbb{R}^p$ (for example all monomials up to a given degree); models linear in $\boldsymbol\varphi$ are nonlinear in $\mathbf{x}$ |

## Optimization (Chapter 7)

| Symbol | Meaning |
|---|---|
| $f,\ f^\ast,\ \mathbf{w}^\ast$ | The objective to be minimized, its minimum value and a minimizer; the suboptimality is $f(\mathbf{w}_k)-f^\ast$ |
| $\nabla f,\ \nabla^2 f$ | Gradient (the vector of partial derivatives) and Hessian (the matrix of second derivatives) of $f$ |
| $\eta,\ \eta_k$ | Step size (learning rate) of gradient descent, constant or at iteration $k$. (In Chapter 3, $\eta(\mathbf{x})$ is the regression function.) |
| $L$ | Smoothness constant: $\nabla^2 f\preceq L\mathbf{I}$, the largest curvature. (In Chapter 6, $L$ is the log-loss.) $L_{\text{glob}}$ and $L_{\text{loc}}$ are the global bound and the largest curvature at the minimizer |
| $\mu$ | Strong-convexity constant: $\nabla^2 f\succeq\mu\mathbf{I}$, the smallest curvature. (Elsewhere $\mu$ is a mean.) |
| $\kappa=L/\mu$ | Condition number of the problem. (In Chapter 5, $\kappa(i)$ is the fold of example $i$.) |
| $\rho$ | Rate of linear convergence: the error is multiplied by at most $\rho<1$ per iteration |
| $\beta$ | Momentum parameter of the heavy-ball and Nesterov methods. (In Theorem 7.12, $\beta$ and $\gamma$ are the constants of the step $\eta_k=\beta/(\gamma+k)$.) |
| $B,\ \mathbf{g}_k,\ \sigma^2$ | Mini-batch size; stochastic gradient at iteration $k$, unbiased for $\nabla f(\mathbf{w}_k)$; bound on its variance, which for a mini-batch is $\sigma^2/B$ |
| epoch | One pass over the training set: $n/B$ updates, the cost of one full gradient |
| $\mathbf{M},\ \mathbf{D}$ | Preconditioner $\mathbf{M}=\mathbf{D}\mathbf{D}^\top$ and the change of variables $\mathbf{w}=\mathbf{D}\mathbf{v}$ it comes from (Proposition 7.7) |
| $\varphi_j(k)$ | Filter factor of the $j$-th eigendirection after $k$ gradient steps, $1-(1-\eta h_j)^k$, to compare with ridge's $h_j/(h_j+\lambda)$ (Proposition 7.13) |

## Support vector machines (Chapter 8)

| Symbol | Meaning |
|---|---|
| $y_i\in\{-1,+1\}$ | Class labels in this chapter and in Section 3.8.4 (Chapter 6 used $\{0, 1\}$ for the logistic regression and $\{-1, +1\}$ only for the signed score $m_i$) |
| $f(\mathbf{x})=\mathbf{w}^\top\mathbf{x}+b$ | Score (decision function), with the intercept $b$ kept apart from $\mathbf{w}$ and not penalized; the prediction is $\operatorname{sign} f(\mathbf{x})$ |
| $m_i=y_if(\mathbf{x}_i)$ | Margin of example $i$ (the signed score of Chapter 6): positive if correct, large if confidently correct. The **geometric margin** of a hyperplane is $\gamma=1/\lVert\mathbf{w}\rVert$ when the closest points have $m_i=1$ |
| $\xi_i$ | Slack variable of example $i$, $\xi_i=\max\{0,1-m_i\}$ at the optimum |
| $\ell_{\text{hinge}}(m)$ | Hinge loss $\max\{0,1-m\}$; $\ell_\varepsilon(r)=\max\{0,\lvert r\rvert-\varepsilon\}$ is the $\varepsilon$-insensitive loss of support vector regression |
| $C,\ \lambda$ | Price of a margin violation, and the penalty $\lambda=1/(Cn)$ of the equivalent regularized hinge-loss problem, as in Section 6.5 |
| $\alpha_i$ | Dual variable (Lagrange multiplier) of the constraint of example $i$; $\mathbf{w}=\sum_i\alpha_iy_i\mathbf{x}_i$. The **support vectors** are the examples with $\alpha_i>0$; those with $\alpha_i=C$ are *bounded*, those with $0<\alpha_i<C$ *free* |
| $\mathbf{K},\ k(\mathbf{x},\mathbf{z})$ | Gram matrix $K_{ij}=\mathbf{x}_i^\top\mathbf{x}_j$ and its generalization, a kernel $k(\mathbf{x}_i,\mathbf{x}_j)=\boldsymbol\phi(\mathbf{x}_i)^\top\boldsymbol\phi(\mathbf{x}_j)$ (Chapter 9). (In Chapter 5, $K$ is the number of folds; in Chapter 6, the number of classes.) |
| $e_t,\ I_{\text{up}},\ I_{\text{low}}$ | In SMO: $e_t=y_t-\sum_s\alpha_sy_sK_{st}$ and the index sets of the multipliers that can still move up or down (Proposition 8.7) |
| $G$ | Bound on the norm of the subgradients in Theorem 8.6. (Not to be confused with the gradient $G$ of the dual used in the code of SMO.) |

## Kernels (Chapter 9)

| Symbol | Meaning |
|---|---|
| $k(\mathbf{x},\mathbf{z})$ | Kernel: an inner product in a feature space, $k(\mathbf{x},\mathbf{z})=\langle\boldsymbol\phi(\mathbf{x}),\boldsymbol\phi(\mathbf{z})\rangle$; equivalently a symmetric function whose Gram matrices are positive semidefinite (Theorem 9.1) |
| $\mathbf{K}$ | Gram (kernel) matrix of the sample, $K_{ij}=k(\mathbf{x}_i,\mathbf{x}_j)$; $\mathbf{K}_{nm}$, $\mathbf{K}_{mm}$ are the blocks between the sample and $m$ landmarks, and among the landmarks (Nyström). (In Chapter 5, $K$ is the number of folds; in Chapter 6, the number of classes.) |
| $\gamma$ | Bandwidth parameter of the Gaussian and Laplacian kernels, $\exp(-\gamma\lVert\mathbf{x}-\mathbf{z}\rVert^2)$; $1/\sqrt\gamma$ is the length scale. In the polynomial kernel $(\gamma\,\mathbf{x}^\top\mathbf{z}+c)^p$, $\gamma$ is a scale and $c$ the offset |
| $\mathcal{H}_k,\ \lVert f\rVert_{\mathcal{H}}$ | Reproducing kernel Hilbert space of $k$ and the norm in it; $f(\mathbf{x})=\langle f,k(\cdot,\mathbf{x})\rangle$ (reproducing property); $\lVert f\rVert^2_{\mathcal{H}}=\boldsymbol\alpha^\top\mathbf{K}\boldsymbol\alpha$ for $f=\sum_i\alpha_ik(\cdot,\mathbf{x}_i)$ |
| $\boldsymbol\alpha$ | Coefficients of the representer theorem, $f=\sum_i\alpha_ik(\cdot,\mathbf{x}_i)$; for the SVM they are $\alpha_iy_i$ with the multipliers $\alpha_i$ of Chapter 8, for kernel ridge regression $(\mathbf{K}+\lambda\mathbf{I})^{-1}\mathbf{y}$ |
| $\mathbf{H}_\lambda,\ \mu_j$ | Smoother $\mathbf{K}(\mathbf{K}+\lambda\mathbf{I})^{-1}$ of kernel ridge regression (as in Chapter 6) and the eigenvalues of $\mathbf{K}$, with $\operatorname{df}(\lambda)=\sum_j\mu_j/(\mu_j+\lambda)$ |
| $\mathbf{z}(\mathbf{x}),\ D$ | Random Fourier feature map into $\mathbb{R}^D$ (Theorem 9.7). (Not to be confused with the point $\mathbf{z}$ at which a kernel is evaluated.) |

## Sparsity and feature selection (Chapter 10)

| Symbol | Meaning |
|---|---|
| $\lVert\mathbf{w}\rVert_0,\ s$ | Number of non-zero weights, and the size of a sparse model (Definition 10.1); $\mathbf{w}^\ast$ with $s$ non-zeros is the true weight vector in Sections 10.4 and 10.7 |
| $S,\ S^\ast,\ A$ | A subset of features (a *support*), the true support, and the active set (the non-zero weights) of the lasso; $\mathbf{X}_S$ is the matrix of the columns in $S$. (In Chapter 5, $S^+,S^-$ are scores; in Chapter 6, $\mathbf{S}=\operatorname{diag}(p_i(1-p_i))$; $S_t$ below is a function.) |
| $\mathrm{RSS}$, $C_p$, $\mathrm{BIC}$ | Residual sum of squares of a fit, and the criteria of Section 10.3.2 for choosing the size of a subset: $C_p(S)=\mathrm{RSS}(S)/n+2\hat\sigma^2(\lvert S\rvert+1)/n$ and $\mathrm{BIC}(S)=n\ln(\mathrm{RSS}(S)/n)+(\ln n)(\lvert S\rvert+1)$ |
| $\mathbf{P}_S,\ \mathbf{r},\ \tilde{\mathbf{x}}_j$ | Orthogonal projection on the span of the columns in $S$, the current residual, and the part of the feature $\mathbf{x}_j$ orthogonal to that span (Lemma 10.3) |
| $\mu$ | **Mutual coherence** of unit-norm features, $\max_{i\ne j}\lvert\mathbf{x}_i^\top\mathbf{x}_j\rvert$ (Corollary 10.5). (In Chapter 7, $\mu$ is the strong-convexity constant; in Chapter 9, $\mu_j$ are eigenvalues of the Gram matrix.) |
| $\lambda,\ F_\lambda,\ \lambda_{\max}$ | Lasso penalty in the convention $F_\lambda(\mathbf{w})=\frac1{2n}\lVert\mathbf{y}-\mathbf{X}\mathbf{w}\rVert^2+\lambda\lVert\mathbf{w}\rVert_1$ (the `alpha` of scikit-learn), the objective, and the smallest $\lambda$ for which $\hat{\mathbf{w}}=\mathbf{0}$, $\frac1n\lVert\mathbf{X}^\top\mathbf{y}\rVert_\infty$ (Theorem 10.7). For $\ell_1$ logistic regression $\lambda=1/(nC)$ (Section 10.9) |
| $S_t(a)$ | Soft-thresholding operator, $\operatorname{sign}(a)\max(\lvert a\rvert-t,0)$ (Proposition 10.6); also the proximal operator of $t\lVert\cdot\rVert_1$ (Proposition 10.9) |
| $\lambda_1,\ \lambda_2$ | Weights of the $\ell_1$ and the squared $\ell_2$ penalties of the elastic net, $\text{alpha}\cdot\text{l1\_ratio}$ and $\text{alpha}\,(1-\text{l1\_ratio})$ in scikit-learn (Definition 10.3) |
| $\rho_{ij}$ | Correlation of two standardized features, $\frac1n\mathbf{z}_i^\top\mathbf{z}_j$ (Theorem 10.14) |
| $\kappa_S$ | Condition number of the Hessian of the data term restricted to the support of the solution (Section 10.6.4); explains the linear rate of ISTA after the support is identified |
| $\mathbf{s}_A,\ \boldsymbol\theta,\ \mathbf{u}$ | Signs of the active weights, and the vectors of Exercise 10.5, with $\hat{\mathbf{w}}_A(\lambda)=\boldsymbol\theta-\lambda\mathbf{u}$ on a segment of the path |

## Decision trees and ensembles (Chapter 11)

| Symbol | Meaning |
|---|---|
| $R_j,\ T,\ \lvert T\rvert$ | The $j$-th box (leaf region) of the partition defined by a tree, the tree itself, and its number of leaves (Definition 11.1); the tree predicts $\hat y=c_j$ for $\mathbf{x}\in R_j$, with $c_j$ the mean of the targets in $R_j$ (Proposition 11.1) |
| $n_L,\ n_R$ | Numbers of training examples sent to the left and right child by a split; the gain of a split is $\frac{n_Ln_R}{n}(\bar y_L-\bar y_R)^2$ (Proposition 11.2) |
| $G(\hat{\mathbf{p}})$ | Gini index of a node with class proportions $\hat{\mathbf{p}}$, $1-\sum_k\hat p_k^2$ (Definition 11.2); equal to the mean squared error of the one-hot targets (Proposition 11.5) |
| $R(t),\ R(T_t),\ g(t)$ | Training error (a sum, not a mean) of node $t$ taken as a leaf, total error of the leaves of the subtree $T_t$ rooted at $t$, and the weakest-link value $g(t)=\frac{R(t)-R(T_t)}{\lvert T_t\rvert-1}$ (Section 11.4.2). $\alpha$ is the price per leaf of the cost-complexity criterion $R(T)+\alpha\lvert T\rvert$. (In Chapter 8, $\alpha_i$ are the dual variables.) |
| $B,\ m_{\text{try}}$ | Number of trees of a bagged ensemble or a forest, and the number of features examined at each split ($m_{\text{try}}=p$ is bagging) |
| $\sigma^2,\ \rho$ | Variance of the prediction of one tree and correlation between two trees, over the training set and the randomization (Proposition 11.8): $\operatorname{Var}(\bar Z)=\rho\sigma^2+\frac{1-\rho}{B}\sigma^2$. (In Chapter 10, $\rho_{ij}$ is the correlation of two features.) |
| OOB, MDI | Out-of-bag: the examples missing from a bootstrap sample (about $36.8\%$, Proposition 11.9); mean decrease in impurity, the importance computed from the training data (Section 11.7.1) |
| $F_m,\ \nu$ | The boosted model after $m$ rounds, $F_m=F_{m-1}+\nu f_m$, and the learning rate (shrinkage) |
| $h_m,\ \varepsilon_m,\ \gamma_m,\ \alpha_m,\ Z_m$ | AdaBoost: the weak classifier of round $m$ with values in $\{-1,+1\}$, its weighted error, its edge $\frac12-\varepsilon_m$, its vote $\frac12\ln\frac{1-\varepsilon_m}{\varepsilon_m}$ and the normalizer of the weights (Theorem 11.12). The weights are $w_i^{(m)}$. |
| $r_i,\ g_i,\ q_i$ | Pseudo-residual $-\partial\ell/\partial F$ of the $i$-th example, and the gradient and curvature $\partial\ell/\partial F$, $\partial^2\ell/\partial F^2$ of the loss at the current model (Propositions 11.13 and 11.14) |
| $G_j,\ Q_j,\ w_j^\ast,\ \gamma$ | Sums of $g_i$ and $q_i$ over the leaf $R_j$, the Newton leaf value $-G_j/(Q_j+\lambda)$ and the price per leaf of the regularized objective of Proposition 11.14. (Not to be confused with the edge $\gamma_m$ of AdaBoost.) |

## Clustering (Chapter 12)

| Symbol | Meaning |
|---|---|
| $k,\ C_j,\ n_j,\ \boldsymbol\mu_j$ | Number of clusters (not the number of neighbors of Chapter 4), the $j$-th cluster, its size and its centroid (Definition 12.1). $S(n,k)$ is the number of partitions of $n$ examples into $k$ clusters, the Stirling number of the second kind |
| $\mathrm{SS}_W,\ \mathrm{SS}_B,\ \mathrm{SS}_T$ | Within-cluster, between-cluster and total scatter, $\mathrm{SS}_T=\mathrm{SS}_W+\mathrm{SS}_B$ (Definition 12.2, Proposition 12.2). $J$ is the $k$-means objective (12.3), a sum and not a mean, equal to $\mathrm{SS}_W$ when the centers are the cluster means; $J^\ast(k)$ is its best value found over the starts |
| $D(\mathbf{x})^2$ | Squared distance of $\mathbf{x}$ to the nearest of the centers already chosen by $k$-means++ (Theorem 12.6). (Not the depth of a tree of Chapter 11; $\mathbf{D}$ in bold is the degree matrix below.) |
| $a(i),\ b(i),\ s(i)$ | Mean distance of the example $i$ to its own cluster, smallest mean distance to another cluster, and the silhouette $\frac{b(i)-a(i)}{\max\{a(i),b(i)\}}$ (Definition 12.3) |
| $n_{ij},\ a_i,\ b_j,\ \mathrm{ARI}$ | Contingency table of two partitions, its row and column sums (no argument, unlike the silhouette quantities $a(i)$ and $b(i)$), and the adjusted Rand index (Definition 12.4) |
| $\pi_j,\ \boldsymbol\Sigma_j,\ r_{ij}$ | Mixing weight and covariance matrix of the component $j$ of a Gaussian mixture, and the responsibility of the component $j$ for the example $i$ (Section 12.7.1); $\mathrm{BIC}=-2\ell(\hat\theta)+d\ln n$ with $d$ parameters (smaller is better) |
| $\mathbf{W},\ w_{ij},\ d_i,\ \mathbf{D}$ | Weighted adjacency (similarity) matrix of a graph on the examples (not the weights of a model, as in Chapters 6 to 11), its entries, the degrees $d_i=\sum_jw_{ij}$ and the diagonal matrix of the degrees |
| $\mathbf{L},\ \mathbf{L}_{\mathrm{sym}},\ \mathbf{L}_{\mathrm{rw}}$ | The graph Laplacians $\mathbf{D}-\mathbf{W}$, $\mathbf{I}-\mathbf{D}^{-1/2}\mathbf{W}\mathbf{D}^{-1/2}$ and $\mathbf{I}-\mathbf{D}^{-1}\mathbf{W}$ (Definition 12.5). Here $\mathbf{L}$ is not a loss or a smoothness constant, as in Chapter 7; the eigenvalues $\lambda_1\le\lambda_2\le\cdots$ are those of the Laplacian in question |
| $\mathrm{cut},\ \mathrm{vol},\ \mathrm{RatioCut},\ \mathrm{Ncut}$ | $\mathrm{cut}(A,\bar A)=\sum_{i\in A,j\in\bar A}w_{ij}$, the volume $\mathrm{vol}(A)=\sum_{i\in A}d_i$, and the two normalized cut criteria whose relaxations lead to the eigenvectors of $\mathbf{L}$ and $\mathbf{L}_{\mathrm{sym}}$ (Section 12.8.2, Proposition 12.16) |
| $\mathbf{f},\ \mathbf{f}_l,\ \mathbf{f}_u$ | Function on the vertices of the graph, its values on the labeled and on the unlabeled vertices; the harmonic solution is $\mathbf{f}_u=\mathbf{L}_{uu}^{-1}\mathbf{W}_{ul}\mathbf{f}_l$ (equation (12.6), Proposition 12.17) |

## Dimensionality reduction (Chapter 13)

| Symbol | Meaning |
|---|---|
| $\mathbf{X}_c,\ \boldsymbol\mu$ | The data matrix with the mean $\boldsymbol\mu$ of the columns subtracted (centered), $n\times p$ |
| $\sigma_j,\ \mathbf{u}_j,\ \mathbf{v}_j,\ r$ | Singular values in decreasing order, left and right singular vectors and rank of a matrix (Theorem 13.1); $\mathbf{X}_k=\sum_{j\le k}\sigma_j\mathbf{u}_j\mathbf{v}_j^\top$ is the truncated SVD, the best rank-$k$ approximation (Theorem 13.3). (The $\sigma$ without index is the noise standard deviation of Sections 13.4 and 13.6.7.) |
| $\mathbf{A}^{+},\ \kappa(\mathbf{A})$ | Pseudo-inverse $\mathbf{V}\boldsymbol\Sigma^{+}\mathbf{U}^\top$ and condition number $\sigma_1/\sigma_r$ (Section 13.2.4) |
| $\mathbf{S},\ \lambda_j,\ \mathbf{V}_k$ | Sample covariance matrix $\frac1{n-1}\mathbf{X}_c^\top\mathbf{X}_c$, its eigenvalues $\lambda_j=\sigma_j^2/(n-1)$ (the variances of the principal components) and the matrix of the first $k$ principal axes (Theorem 13.5) |
| $z_j,\ \mathbf{z}$ | Score of an example on the $j$-th principal axis, $z_j=\mathbf{v}_j^\top(\mathbf{x}-\boldsymbol\mu)$, and the vector of the first $k$ scores. (Not the normalizer $Z_m$ of AdaBoost.) |
| $\mathbf{W},\ \sigma^2$ | Loading matrix and isotropic noise variance of probabilistic PCA, $\mathbf{x}=\boldsymbol\mu+\mathbf{W}\mathbf{z}+\boldsymbol\varepsilon$ (Theorem 13.6). ($\mathbf{W}$ is not the adjacency matrix of Chapter 12.) |
| $\gamma=p/n,\ \theta$ | Aspect ratio of the Marchenko–Pastur law (Theorem 13.7) and strength of a spike in the covariance $\mathbf{I}+\theta\mathbf{v}\mathbf{v}^\top$ (Section 13.4.3). ($\gamma$ is also the bandwidth of the Gaussian kernel, as in Chapter 9 and in Section 13.9: the two uses never meet.) |
| $f_j$ | Filter factor of the $j$-th singular direction: $\sigma_j^2/(\sigma_j^2+\lambda)$ for ridge, $1$ or $0$ for PCR (Proposition 13.8) |
| $\Theta,\ \rho,\ q$ | Principal angles between two subspaces (Davis–Kahan, Theorem 13.9); oversampling and number of power iterations of the randomized SVD (Section 13.8) |
| $\mathbf{H},\ \tilde{\mathbf{K}},\ \mu_j,\ \mathbf{a}_j$ | Centering matrix $\mathbf{I}-\frac1n\mathbf{1}\mathbf{1}^\top$, centered Gram matrix $\mathbf{H}\mathbf{K}\mathbf{H}$ and its eigenvalues and unit eigenvectors (Theorem 13.10); $\mu_j/n$ is the variance of the $j$-th kernel principal component |
| PRESS | Predictive residual sum of squares of the entry-wise cross-validation of the number of components (Section 13.5.2) |

## Neural networks (Chapter 14)

| Symbol | Meaning |
|---|---|
| $\varphi,\ \sigma,\ \tanh$ | Activation function (applied entrywise), the sigmoid $1/(1+e^{-z})$ and the hyperbolic tangent; ReLU is $\max(0,z)$ (Section 14.2.2) |
| $\mathbf{W}^{(l)},\ \mathbf{b}^{(l)},\ n_l,\ L$ | Weight matrix $n_l\times n_{l-1}$ and bias vector of layer $l$, its width, and the number of layers; $\mathbf{W}_1,\mathbf{W}_2$ for a network with one hidden layer (Section 14.3). (Not the loading matrix of PPCA, Chapter 13) |
| $\mathbf{z}^{(l)},\ \mathbf{a}^{(l)},\ \mathbf{Z},\ \mathbf{H},\ \mathbf{L}$ | Pre-activation and activation of layer $l$ (14.4); for a mini-batch, the matrices of pre-activations, hidden activations and logits (14.9). (The score $z_j$ of Chapter 13 and the logits are different objects) |
| $h$ | Number of hidden units (width of a hidden layer) |
| $\mathbf{p},\ \mathbf{e}_y$ | Softmax probabilities of the logits and the $y$-th unit vector; the gradient of the cross-entropy with respect to the logits is $\mathbf{p}-\mathbf{e}_y$ (Proposition 14.6) |
| $\mathbf{D}_1,\ \mathbf{D}_2$ | Error signals (gradients of the loss with respect to the pre-activations of the hidden layer and of the output, divided by the batch size), (14.10) |
| $R,\ \gamma$ | Radius of the data and margin of a separating hyperplane in the perceptron bound $(R/\gamma)^2$ (Theorem 14.1; the margin of Chapter 8 with unit-norm $\mathbf{w}$) |
| $\omega_f(\delta)$ | Modulus of continuity $\sup_{|x-y|\le\delta}|f(x)-f(y)|$ (Theorem 14.3) |
| $g^{\circ k}$ | The $k$-fold composition of the tent map $g$ (Proposition 14.5) |

## Training deep networks (Chapter 15)

| Symbol | Meaning |
|---|---|
| $\boldsymbol\Delta^{(l)}$ | Error signal of layer $l$: the gradient of the cost with respect to the pre-activations $\mathbf{Z}^{(l)}$ of the mini-batch, including the factor $1/m$; the recursion (15.1) and the gradients (15.2) (Theorem 15.1). Generalizes $\mathbf{D}_1,\mathbf{D}_2$ of Chapter 14 |
| $\sigma_w^2,\ q_l$ | Variance of the weights of a layer and second moment of its pre-activations; for ReLU, $q_{l+1}=\tfrac12n_l\sigma_w^2\,q_l$ (15.5) (Proposition 15.3). (Not the sigmoid $\sigma$) |
| $\mathbf{m}_t,\ \mathbf{v}_t,\ \beta_1,\ \beta_2,\ \varepsilon$ | Moving averages of the gradient and of its square in Adam, their decay rates ($0.9$, $0.999$) and the constant in the denominator ($10^{-8}$), (15.6). (Not the batch size $m$) |
| $\eta_t$ | Learning rate at step $t$ of a schedule (Section 15.4.5) |
| $\lambda$ | Weight-decay coefficient; coupled (added to the gradient) or decoupled (AdamW), Proposition 15.5 |
| $p,\ \boldsymbol\xi$ | Dropout probability and the random mask with $\mathbb{P}(\xi_j=0)=p$ and the values $0$ and $1/(1-p)$, (15.7) (Proposition 15.6) |
| $\mu_j,\ \sigma_j^2,\ \hat Z_{ij},\ \gamma_j,\ \beta_j$ | Batch mean and variance of a pre-activation, the normalized value and the learned scale and shift of batch normalization (15.8); $\hat G=\gamma G$ in (15.9). ($\beta_j$ is not the Adam constant $\beta_1$) |
| $\mathbf{J}_k$ | Jacobian of the branch of the $k$-th residual block; the block has the Jacobian $\mathbf{I}+\mathbf{J}_k$ (15.10) (Proposition 15.9) |
| $T$ | Temperature of the softmax in Exercise 15.9 (the number of steps in Section 15.4.5 is also written $T$) |
| `DEVICE`, `CPU` | The device on which a model runs (`cuda`, `mps` or `cpu`) and the CPU (Section 15.1) |

## Convolutional networks (Chapter 16)

| Symbol | Meaning |
|---|---|
| $\star$ | Cross-correlation of an image with a filter, $(\mathbf{x}\star\mathbf{w})[i,j]=\sum_{a,b}w[a,b]\,x[i+a,j+b]$ (16.1); what deep-learning libraries call a convolution (the true convolution flips the filter) |
| $C,\ O,\ k_h,\ k_w$ | Input channels, output channels (filters) and size of the filter of a convolutional layer; the weight tensor $\mathbf{W}$ has the shape $(O,C,k_h,k_w)$ (16.2) |
| $p,\ s,\ d$ | Padding, stride and dilation of a convolution (16.2, 16.3). (Not the dropout probability $p$ of Chapter 15) |
| $H,\ W,\ H_\mathrm{out},\ W_\mathrm{out}$ | Height and width of an image and of the output of a layer; $n_\mathrm{out}=\lfloor(n+2p-d(k-1)-1)/s\rfloor+1$ (16.3) (Proposition 16.2). ($W$ with no index is the image width; the weights of a layer are $\mathbf{W}$ in bold or $W[o,c,a,b]$) |
| $\mathbf{S}_1,\ \mathbf{S}_2$ | Circular translations of an image by one row and by one column (Section 16.4); a linear map commutes with both if and only if it is a circular convolution (16.5) (Theorem 16.5) |
| $r_l,\ j_l$ | Receptive field and jump (distance in the input between neighboring units) of layer $l$, $r_l=r_{l-1}+d_l(k_l-1)j_{l-1}$ and $j_l=j_{l-1}s_l$ (16.6) (Proposition 16.6) |
| $\mathbf{G}$ | Gradient of the loss with respect to the output of a convolutional layer, in the backward pass (16.7–16.9) (Proposition 16.7) |
| $\mathbf{M}$ | Mirror image of an image, $x[i,j]\mapsto x[i,-j\bmod W]$ (Exercise 16.4) |
| `Normalize`, `cnn_spec`, `build_cnn`, `fit` | The standardization layer, the list of layers of a CNN, the function that builds the PyTorch model from it and the training function of Sections 16.7 and 16.8 |

## Probability

| Symbol | Meaning |
|---|---|
| $\mathcal{D}$ | The unknown distribution that generates the data |
| $\mathbb{P}(A)$ | Probability of the event $A$ |
| $\mathbb{E}[X],\ \operatorname{Var}(X)$ | Expectation and variance of a random variable |
| $\mathcal{N}(\mu,\sigma^2)$ | Gaussian distribution with mean $\mu$ and variance $\sigma^2$ |
| $\mathbb{I}[\cdot]$ | Indicator function: equal to 1 if the condition holds and 0 otherwise |

## Conventions to keep in mind

- **Vectors are columns.** A vector $\mathbf{x}\in\mathbb{R}^d$ is a $d\times 1$ column, and $\mathbf{x}^\top$ is a row.
- **Indices start at 1 in the mathematics and at 0 in Python.** The first sample is $\mathbf{x}_1$ in the formulas and `X[0]` in the code. This is a frequent source of off-by-one mistakes.
- **Code is written in `monospace`.** Names such as `X`, `y`, and `w` match the symbols in the text whenever possible.
- **Local notation.** A chapter may introduce extra symbols for its own purposes. They are defined where they are first used.
