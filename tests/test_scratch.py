"""The from-scratch algorithms must agree with the established libraries."""

import numpy as np
import pytest
from mlxtend.frequent_patterns import apriori as mlx_apriori
from mlxtend.preprocessing import TransactionEncoder
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from sklearn.datasets import load_iris, make_blobs, make_moons
from sklearn.decomposition import PCA
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from dmml import scratch as s
from dmml.datasets import baskets

RNG = np.random.default_rng(0)


def test_linear_regression_matches_sklearn():
    X = RNG.normal(size=(200, 3))
    y = X @ [2, -1, 0.5] + 4 + RNG.normal(0, 0.1, 200)
    ours, theirs = s.LinearRegressionGD(0.1, 2000).fit(X, y), LinearRegression().fit(X, y)
    np.testing.assert_allclose(ours.coef_, theirs.coef_, atol=1e-6)
    assert ours.intercept_ == pytest.approx(theirs.intercept_, abs=1e-6)
    assert ours.history_[-1] < ours.history_[0]
    assert s.LinearRegressionGD(5.0, 2000).fit(X, y).diverged_


def test_logistic_regression_matches_sklearn():
    X = RNG.normal(size=(400, 2))
    y = (RNG.random(400) < s.sigmoid(X @ [1.5, -1] + 0.3)).astype(int)
    ours = s.LogisticRegressionGD(1.0, 5000).fit(X, y)
    theirs = LogisticRegression(C=1e9, tol=1e-10, max_iter=5000).fit(X, y)
    np.testing.assert_allclose(ours.coef_, theirs.coef_[0], atol=1e-3)


def test_softmax_regression_learns_iris():
    X, y = load_iris(return_X_y=True)
    model = s.SoftmaxRegressionGD().fit(StandardScaler().fit_transform(X), y)
    assert (model.predict(StandardScaler().fit_transform(X)) == y).mean() > 0.95


def test_perceptron_learns_and_but_not_xor():
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    assert (s.Perceptron().fit(X, [0, 0, 0, 1]).predict(X) == [0, 0, 0, 1]).all()
    assert (s.Perceptron(epochs=200).fit(X, [0, 1, 1, 0]).predict(X) != [0, 1, 1, 0]).any()


@pytest.mark.parametrize("activation", ["relu", "tanh", "sigmoid"])
def test_backpropagation_matches_numerical_gradient(activation):
    X, y = RNG.normal(size=(12, 4)), RNG.integers(0, 3, 12)
    net = s.MLP((5, 4), activation)
    net.initialise(4, 3)
    dW, db = net.gradients(X, y)
    for params, grads in ((net.W, dW), (net.b, db)):
        for p, g in zip(params, grads):
            index = tuple(RNG.integers(0, d) for d in p.shape)
            keep, h = p[index], 1e-6
            p[index] = keep + h
            up = net.loss(X, y)
            p[index] = keep - h
            down = net.loss(X, y)
            p[index] = keep
            assert g[index] == pytest.approx((up - down) / (2 * h), abs=1e-6)


@pytest.mark.parametrize(("optimizer", "rate"), [("sgd", 0.3), ("momentum", 0.05), ("adam", 0.01)])
def test_mlp_solves_moons(optimizer, rate):
    X, y = make_moons(300, noise=0.15, random_state=0)
    assert (s.MLP((16,), "relu", rate, 150, optimizer=optimizer).fit(X, y).predict(X) == y).mean() > 0.95


def test_impurity_by_hand():
    y = ["yes"] * 9 + ["no"] * 5
    assert s.entropy(y) == pytest.approx(0.9403, abs=1e-4)
    assert s.gini(y) == pytest.approx(0.4592, abs=1e-4)
    assert s.information_gain([0, 0, 1, 1], [[0, 0], [1, 1]]) == 1


@pytest.mark.parametrize("criterion", ["gini", "entropy"])
def test_tree_accuracy_matches_sklearn(criterion):
    X, y = load_iris(return_X_y=True)
    ours = s.DecisionTreeScratch(3, criterion=criterion).fit(X, y)
    theirs = DecisionTreeClassifier(max_depth=3, criterion=criterion, random_state=0).fit(X, y)
    assert abs((ours.predict(X) == y).mean() - theirs.score(X, y)) < 0.02


def test_ensembles_beat_a_stump():
    X, y = make_moons(300, noise=0.25, random_state=1)
    stump = (s.DecisionTreeScratch(1).fit(X, y).predict(X) == y).mean()
    assert (s.BaggingScratch(10).fit(X, y).predict(X) == y).mean() > stump
    assert (s.AdaBoostStumps(30).fit(X, y).predict(X) == y).mean() > stump


def test_gradient_boosting_matches_sklearn():
    X = RNG.uniform(-3, 3, (150, 2))
    y = np.sin(X[:, 0]) + 0.3 * X[:, 1]
    ours = s.GradientBoostingScratch(20, 0.2, 2).fit(X, y).predict(X)
    theirs = (
        GradientBoostingRegressor(n_estimators=20, learning_rate=0.2, max_depth=2, criterion="squared_error", random_state=0)
        .fit(X, y)
        .predict(X)
    )
    np.testing.assert_allclose(ours, theirs, atol=1e-6)


def test_kmeans_matches_sklearn():
    X, _ = make_blobs(300, centers=4, cluster_std=0.7, random_state=3)
    ours, theirs = s.KMeansScratch(4).fit(X), KMeans(4, n_init=10, random_state=0).fit(X)
    assert adjusted_rand_score(ours.labels_, theirs.labels_) == 1
    assert ours.inertia_ == pytest.approx(theirs.inertia_, rel=1e-6)


@pytest.mark.parametrize("linkage", ["single", "complete", "average"])
def test_agglomerative_matches_sklearn(linkage):
    X = RNG.normal(size=(40, 2))
    ours, _ = s.agglomerative(X, 4, linkage)
    assert adjusted_rand_score(ours, AgglomerativeClustering(4, linkage=linkage).fit_predict(X)) == 1


@pytest.mark.parametrize("metric", ["euclidean", "manhattan"])
def test_dbscan_matches_sklearn(metric):
    X, _ = make_moons(250, noise=0.07, random_state=2)
    ours = s.DBSCANScratch(0.18, 5, metric).fit(X).labels_
    theirs = DBSCAN(eps=0.18, min_samples=5, metric=metric).fit_predict(X)
    assert adjusted_rand_score(ours, theirs) > 0.99
    assert ((ours == -1) == (theirs == -1)).all()


@pytest.mark.parametrize("support", [0.02, 0.05])
def test_apriori_and_fpgrowth_match_mlxtend(support):
    data = baskets()
    encoder = TransactionEncoder()
    import pandas as pd

    table = pd.DataFrame(encoder.fit_transform(data), columns=encoder.columns_)
    theirs = {frozenset(r.itemsets): r.support for r in mlx_apriori(table, support, use_colnames=True).itertuples()}
    for ours in (s.apriori(data, support), s.fp_growth(data, support)):
        assert ours.keys() == theirs.keys()
        assert all(ours[k] == pytest.approx(theirs[k]) for k in ours)


def test_rule_measures_by_hand():
    data = [["a", "b"], ["a", "b"], ["a"], ["b"], ["c"]]
    rules = s.association_rules(s.apriori(data, 0.2), 0.6).set_index("if")
    assert rules.loc["a", "support"] == pytest.approx(0.4)
    assert rules.loc["a", "confidence"] == pytest.approx(2 / 3)
    assert rules.loc["a", "lift"] == pytest.approx((2 / 3) / 0.6)


def test_pca_matches_sklearn():
    X = load_iris().data
    ours, theirs = s.PCAScratch(3).fit(X), PCA(3).fit(X)
    np.testing.assert_allclose(ours.explained_variance_ratio_, theirs.explained_variance_ratio_)
    np.testing.assert_allclose(np.abs(ours.transform(X)), np.abs(theirs.transform(X)), atol=1e-8)
