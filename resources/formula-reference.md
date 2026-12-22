# Formula reference

[Course home](../README.md) · [Glossary](glossary.md) · [Cheat sheet](algorithm-cheatsheet.md)

One page to revise from. Each formula has a small example. The weekly notes explain the reasons.

**Symbols used everywhere:** $n$ rows, $d$ features, $x$ features, $y$ true value, $\hat{y}$ prediction, $w$ weights, $b$ intercept or bias, $\bar{x}$ mean, $\sum$ add up.

## Describing data (Weeks 1 and 2)

| Formula | Meaning | Example |
|---|---|---|
| $\bar{x} = \frac{1}{n}\sum x_i$ | Mean | 2, 4, 9 gives 5 |
| $s = \sqrt{\frac{1}{n-1}\sum(x_i-\bar{x})^2}$ | Standard deviation | 2, 4, 9: $\sqrt{26/2} = 3.61$ |
| $z = \frac{x-\bar{x}}{s}$ | Standardized value | $x=9$: $4/3.61 = 1.11$ |
| $x' = \frac{x-\min}{\max-\min}$ | Min-max scaling, 0 to 1 | $x=4$: $2/7 = 0.29$ |
| $IQR = Q_3 - Q_1$ | Middle half. Outlier if beyond $1.5 \times IQR$ | $Q_1=10, Q_3=18$: limits $-2$ and $30$ |

## Regression (Week 3)

| Formula | Meaning | Example |
|---|---|---|
| $\hat{y} = b + w_1x_1 + \dots + w_dx_d$ | Linear model | $b=5, w=2, x=3$ gives 11 |
| $w = \frac{\sum(x_i-\bar{x})(y_i-\bar{y})}{\sum(x_i-\bar{x})^2}$, $b=\bar{y}-w\bar{x}$ | Least squares, one feature | (1, 2), (2, 4), (3, 6): $w=2$, $b=0$ |
| $J = \frac{1}{n}\sum(\hat{y}_i-y_i)^2$ | Mean squared error cost | Errors 1, -2: $5/2 = 2.5$ |
| $w \leftarrow w - \eta \frac{\partial J}{\partial w}$ | Gradient descent step, rate $\eta$ | $w=1$, slope 4, $\eta=0.1$: 0.6 |
| $\sigma(z) = \frac{1}{1+e^{-z}}$ | Sigmoid: score to probability | $z=1$: 0.731 |
| $\ln\frac{p}{1-p} = b + w \cdot x$ | Log-odds are linear | $p=0.8$: $\ln 4 = 1.386$ |
| $L = -[y\ln p + (1-y)\ln(1-p)]$ | Log loss for one row | $y=1, p=0.8$: 0.223 |
| $p_k = \frac{e^{z_k}}{\sum_j e^{z_j}}$ | Softmax for several classes | scores 2, 1, 0: 0.665, 0.245, 0.090 |

## Neural networks (Weeks 4 and 10)

| Formula | Meaning | Example |
|---|---|---|
| $a = f(w \cdot x + b)$ | One neuron | $w=(1,-1), x=(3,1), b=0$, ReLU: 2 |
| $\text{ReLU}(z) = \max(0, z)$ | Common activation | $-3$ gives 0 |
| $\frac{\partial L}{\partial w} = \frac{\partial L}{\partial a}\frac{\partial a}{\partial z}\frac{\partial z}{\partial w}$ | Chain rule, the heart of backpropagation | $2 \times 0.5 \times 3 = 3$ |
| $(m+1)\,k$ | Parameters of a dense layer, $m$ inputs, $k$ neurons | $m=4, k=3$: 15 |
| $\lfloor\frac{n + 2p - f}{s}\rfloor + 1$ | Output width of a convolution: input $n$, padding $p$, filter $f$, stride $s$ | 28, 0, 3, 1: 26 |
| $(f \cdot f \cdot c + 1)\,k$ | Parameters of a convolution, $c$ channels, $k$ filters | 3, 1, 32: 320 |
| $h_t = \tanh(W_x x_t + W_h h_{t-1} + b)$ | One recurrent step | $W_x=1, x=0.5, W_h=0$: 0.462 |

## Trees and ensembles (Week 5)

| Formula | Meaning | Example |
|---|---|---|
| $H = -\sum p_k \log_2 p_k$ | Entropy, 0 is pure | 9 yes, 5 no: 0.940 |
| $G = 1 - \sum p_k^2$ | Gini impurity | 9 yes, 5 no: 0.459 |
| $IG = H_{parent} - \sum \frac{n_j}{n}H_j$ | Information gain | $1 - 0.5(0) - 0.5(0) = 1$ |
| $\alpha = \frac{1}{2}\ln\frac{1-\varepsilon}{\varepsilon}$ | AdaBoost vote for error $\varepsilon$ | $\varepsilon=0.2$: 0.693 |
| $F_m = F_{m-1} + \eta h_m$ | Boosting update | $10 + 0.1 \times 5 = 10.5$ |

## Clustering (Week 6)

| Formula | Meaning | Example |
|---|---|---|
| $\sqrt{\sum(p_i-q_i)^2}$ | Euclidean distance | (0, 0) to (3, 4): 5 |
| $\sum\lvert p_i-q_i\rvert$ | Manhattan distance | (0, 0) to (3, 4): 7 |
| $\sum_k\sum_{x \in C_k}\lVert x-\mu_k\rVert^2$ | Inertia: total squared distance to centroids | 1, 3 with centre 2: 2 |
| $s = \frac{b-a}{\max(a,b)}$ | Silhouette: $a$ own cluster, $b$ nearest other | $a=2, b=5$: 0.6 |

## Association rules (Week 7)

| Formula | Meaning | Example: 100 receipts, A on 20, C on 25, both on 10 |
|---|---|---|
| $\frac{\text{count}(A \cup C)}{n}$ | Support | 0.10 |
| $\frac{\text{support}(A \cup C)}{\text{support}(A)}$ | Confidence | 0.50 |
| $\frac{\text{confidence}(A \Rightarrow C)}{\text{support}(C)}$ | Lift. 1 means no relationship | 2.0 |

## Evaluation (Week 8)

Example: TP = 40, FP = 10, FN = 20, TN = 130.

| Formula | Meaning | Example |
|---|---|---|
| $\frac{TP+TN}{\text{all}}$ | Accuracy | 0.85 |
| $\frac{TP}{TP+FP}$ | Precision: how many alarms were right | 0.80 |
| $\frac{TP}{TP+FN}$ | Recall: how many cases were found | 0.667 |
| $\frac{TN}{TN+FP}$ | Specificity | 0.929 |
| $\frac{2PR}{P+R}$ | F1 | 0.727 |
| $\frac{1}{n}\sum\lvert y-\hat{y}\rvert$ | MAE | Errors 1, -2, 3: 2 |
| $\sqrt{\frac{1}{n}\sum(y-\hat{y})^2}$ | RMSE | Errors 1, -2, 3: 2.16 |
| $1 - \frac{\sum(y-\hat{y})^2}{\sum(y-\bar{y})^2}$ | R-squared | $1 - 14/70 = 0.8$ |
| $J + \lambda\sum w_j^2$ | L2 (ridge) | Shrinks all weights |
| $J + \lambda\sum\lvert w_j\rvert$ | L1 (lasso) | Sets some weights to zero |

## Dimensionality reduction (Week 9)

| Formula | Meaning | Example |
|---|---|---|
| $\text{cov}(x,y) = \frac{1}{n-1}\sum(x_i-\bar{x})(y_i-\bar{y})$ | Covariance | (1, 2), (2, 4), (3, 6): 2 |
| $Cv = \lambda v$ | $v$ is a direction, $\lambda$ its variance | $C$ with rows (2, 0), (0, 1): $\lambda = 2, 1$ |
| $\frac{\lambda_k}{\sum_j \lambda_j}$ | Share of variance explained | $2/3 = 67\%$ |
| $\text{tf} \times \ln\frac{N}{\text{df}}$ | TF-IDF, basic form | 3 uses, in 10 of 1,000 texts: 13.8 |
