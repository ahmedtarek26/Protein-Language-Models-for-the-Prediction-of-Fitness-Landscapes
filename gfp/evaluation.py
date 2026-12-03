"""Metrics and regressors for the avGFP evaluation."""

import numpy as np
from scipy import sparse
from scipy.stats import pearsonr, spearmanr
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import Ridge
from sklearn.metrics import ndcg_score
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .structure import pair_distance


def metrics(y, pred):
    error = pred - y
    gains = y - y.min()
    has_ranks = len(y) >= 2 and np.ptp(y) > 0 and np.ptp(pred) > 0
    return {
        "n": len(y),
        "spearman": spearmanr(y, pred).statistic if has_ranks else np.nan,
        "pearson": pearsonr(y, pred).statistic if has_ranks else np.nan,
        "mae": np.abs(error).mean(),
        "rmse": np.sqrt(np.square(error).mean()),
        "ndcg_at_10pct": (
            ndcg_score(gains[None, :], pred[None, :], k=max(1, int(0.1 * len(y))))
            if len(y) >= 2 and np.ptp(gains) > 0 else np.nan
        ),
    }


def ridge_candidates(dense=False):
    for alpha in (0.1, 1.0, 10.0, 100.0):
        model = Ridge(alpha=alpha)
        yield make_pipeline(StandardScaler(), model) if dense else model


def select_model(candidates, x_train, y_train, x_val, y_val):
    """Fit only on training rows and select by validation MAE."""
    best_model, best_mae = None, float("inf")
    for model in candidates:
        model.fit(x_train, y_train)
        error = np.abs(model.predict(x_val) - y_val).mean()
        if error < best_mae:
            best_model, best_mae = model, error
    if best_model is None:
        raise ValueError("No model produced finite validation predictions")
    return best_model


def baseline_predictions(frame, split, backbone, by_pair):
    y = frame.score.to_numpy()
    train, val = split.train, split.validation
    indices = np.r_[val, split.test]
    yield "Mean", np.full(len(indices), y[train].mean())

    # A position-independent substitution baseline can score unseen residue sites.
    amino_acids = []
    for tokens in frame.substitutions:
        changes = {}
        for token in tokens:
            change = f"{token[0]}>{token[-1]}"
            changes[change] = changes.get(change, 0) + 1
        amino_acids.append(changes)
    amino_encoder = DictVectorizer().fit([amino_acids[index] for index in train])
    amino_features = amino_encoder.transform(amino_acids)
    model = select_model(ridge_candidates(), amino_features[train], y[train], amino_features[val], y[val])
    yield "Amino-acid Ridge", model.predict(amino_features[indices])

    substitutions = [{token: 1.0 for token in tokens} for tokens in frame.substitutions]
    encoder = DictVectorizer().fit([substitutions[index] for index in train])
    features = encoder.transform(substitutions)
    model = select_model(ridge_candidates(), features[train], y[train], features[val], y[val])
    yield "Additive Ridge", model.predict(features[indices])

    if by_pair:
        used = np.r_[train, indices]
        distances = np.array([pair_distance(frame.at[i, "positions"], backbone) for i in used])
        assert np.isfinite(distances).all()
        pair_features = sparse.hstack(
            [features[used], sparse.csr_matrix(np.exp(-distances[:, None] / 8.0))], format="csr"
        )
        n_train, n_val = len(train), len(val)
        model = select_model(
            ridge_candidates(), pair_features[:n_train], y[train],
            pair_features[n_train : n_train + n_val], y[val],
        )
        yield "Additive + distance Ridge", model.predict(pair_features[n_train:])



def distance_residual_predictions(frame, split, backbone, prior):
    """Test a low-capacity distance correction around the calibrated prediction."""
    n_train = len(split.train)
    n_val = len(split.validation)
    validation = slice(n_train, n_train + n_val)
    rows = np.r_[split.train, split.validation, split.test]
    distances = np.asarray([pair_distance(frame.at[i, "positions"], backbone) for i in rows])
    features = np.exp(-distances[:, None] / 8.0)
    train_error = frame.loc[split.train, "score"].to_numpy() - prior.calibrated[:n_train]
    val_error = frame.loc[split.validation, "score"].to_numpy() - prior.calibrated[validation]
    model = Ridge(alpha=1.0, fit_intercept=False).fit(features[:n_train], train_error)
    correction = model.predict(features[n_train:])
    weights = np.linspace(0.0, 1.0, 5)
    errors = np.abs(correction[:n_val, None] * weights - val_error[:, None]).mean(axis=0)
    return prior.calibrated[n_train:] + correction * weights[errors.argmin()]


def plm_predictions(pooled, split, y, seed):
    train, val = split.train, split.validation
    indices = np.r_[val, split.test]
    models = {
        "Ridge": ridge_candidates(dense=True),
        "MLP": (
            make_pipeline(
                StandardScaler(),
                MLPRegressor(
                    hidden_layer_sizes=(128, 64), max_iter=160, random_state=seed,
                    alpha=alpha, learning_rate_init=0.001,
                ),
            )
            for alpha in (0.001, 0.1)
        ),
        "Extra Trees": (
            ExtraTreesRegressor(
                n_estimators=100, max_features="sqrt",
                min_samples_leaf=leaf_size, n_jobs=4, random_state=seed,
            )
            for leaf_size in (1, 3)
        ),
    }
    for name, candidates in models.items():
        model = select_model(candidates, pooled[train], y[train], pooled[val], y[val])
        yield name, model.predict(pooled[indices])


def prediction_tables(frame, split, split_name, name, predictions):
    if predictions.shape != (len(split.validation) + len(split.test),) or not np.isfinite(predictions).all():
        raise ValueError(f"{name} produced missing or invalid predictions on {split_name}")
    records = []
    summaries = []
    for partition, ids, values in (
        ("validation", split.validation, predictions[:len(split.validation)]),
        ("test", split.test, predictions[len(split.validation):]),
    ):
        result = frame.loc[ids, ["variant_id", "depth", "score"]].assign(
            split=split_name, model=name, partition=partition, predicted=values,
        )
        records.append(result)
        summaries.append({
            "split": split_name, "model": name, "partition": partition, "depth": "all",
            **metrics(result.score.to_numpy(), result.predicted.to_numpy()),
        })
        if split_name == "mutation_depth" and partition == "test":
            for label, selection in (("2", result.depth == 2), ("3", result.depth == 3), ("4+", result.depth >= 4)):
                group = result[selection]
                if not group.empty:
                    summaries.append({
                        "split": split_name, "model": name, "partition": partition, "depth": label,
                        **metrics(group.score.to_numpy(), group.predicted.to_numpy()),
                    })
    return records, summaries
