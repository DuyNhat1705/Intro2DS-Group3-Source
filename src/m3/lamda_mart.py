import numpy as np
from m3.regression_tree import RegressionTree
def lambda_gradients(y, scores, groups, k=5, sigma=1.):
    lam = np.zeros(len(y), dtype=float)
    h = np.zeros(len(y), dtype=float)

    # groups mean arxiv-citation groups in dataset
    for ix in groups:
        local_y = y[ix]
        pos = np.flatnonzero(local_y == 1)
        if len(pos) > 1:
            raise ValueError('This implementation requires <= 1 positive/query')
        if not len(pos) or len(ix) < 2:
            continue

        order = np.argsort(-scores[ix], kind='stable')
        ranks = np.empty(len(ix), dtype=int)
        ranks[order] = np.arange(1, len(ix) + 1)
        d = 1. / np.log2(ranks + 1.)
        if k is not None:
            d[ranks > k] = 0

        a = pos[0]
        b = np.flatnonzero(local_y == 0)
        i, j = ix[a], ix[b]
        delta = np.abs(d[a] - d[b])

        z = sigma * (scores[i] - scores[j])
        p = np.exp(-np.logaddexp(0., z))
        push = sigma * p * delta
        curvature = sigma**2 * p * (1. - p) * delta
        lam[i] += push.sum()
        lam[j] -= push
        h[i] += curvature.sum()
        h[j] += curvature
    return lam, h
       
def rank_metrics(y, scores, groups, k=5):
    if not groups:
        raise ValueError('Cannot evaluate an emtpy query set')

    rr, ndcg = [],[]
    discount = 1/np.log2(np.arange(2, k+2))

    for ix in groups:
        order = np.argsort(-scores[ix], kind='stable')[:k]
        labels = y[ix][order]
        hits = np.flatnonzero(labels > 0)
        rr.append(1/(hits[0] + 1) if len(hits) else 0.)
        ndcg.append(float(labels @ discount[:len(labels)]))

    return {f'mrr@{k}': float(np.mean(rr)),
            f'ndcg@{k}': float(np.mean(ndcg))}

class LambdaMART:
    def __init__(self, n_estimators=100, learning_rate=.05, max_leaves=7,
                 max_depth=3, min_samples_leaf=20, ndcg_at=5,
                 l2_leaf=0, early_stopping_rounds=15):

        if n_estimators < 1 or learning_rate <= 0:
            raise ValueError('n_estimators and learning_rate must be positive')
        if ndcg_at is not None and ndcg_at < 1:
            raise ValueError('ndcg_at must be positive or None')
        if early_stopping_rounds < 1:
            raise ValueError('early_stopping_rounds must be positive')

        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.ndcg_at = ndcg_at
        self.early_stopping_rounds = early_stopping_rounds
        self.tree_params = dict(max_leaves=max_leaves, max_depth=max_depth,
                                min_samples_leaf=min_samples_leaf,
                                l2_leaf=l2_leaf)

    def fit(self, X, y, groups, X_valid, y_valid, valid_groups, verbose=10):
        X = np.asarray(X, dtype=float)
        X_valid = np.asarray(X_valid, dtype=float)
        y, y_valid = np.asarray(y, dtype=float), np.asarray(y_valid, dtype=float)

        # validate train set and valid set
        if (X.ndim != 2 or X_valid.ndim != 2 or
            X.shape[1] != X_valid.shape[1] or X.shape[1] == 0 or
            len(X) != len(y) or len(X_valid) != len(y_valid)):
            raise ValueError('Feature/label shapes do not agree')

        if not np.isfinite(X).all() or not np.isfinite(X_valid).all():
            raise ValueError('Impute missing values using training statistics first')

        for labels, collection in [(y, groups), (y_valid, valid_groups)]:
            if not np.isin(labels, [0,1]).all() or not collection:
                raise ValueError('Expected binary labels and nonempty queries')

            covered = np.concatenate(collection)
            if not np.array_equal(np.sort(covered), np.arange(len(labels))):
                raise ValueError('Groups must partition row positions exactly once')

            if any(labels[ix].sum() > 1 for ix in collection):
                raise ValueError('Expected at most one positive per query')

        if not any(0 < y[ix].sum() < len(ix) for ix in groups):
            raise ValueError('No train query contains a positive/negative pair')

        # initialization
        self.n_features_in_ = X.shape[1]
        self.trees_, self.history_ = [], []
        train_scores = np.zeros(len(y))
        valid_scores = np.zeros(len(y_valid))
        self.initial_valid_mrr_ = rank_metrics(y_valid, valid_scores, valid_groups)['mrr@5']
        best_mrr, best_count, stale = -np.inf, 0, 0
        # train loop
        for iteration in range(1, self.n_estimators + 1):
            lam, h = lambda_gradients(y, train_scores, groups, k=self.ndcg_at)
            if not np.any(h > 0):
                break

            tree = RegressionTree(**self.tree_params).fit(X, lam, h)
            train_scores += self.learning_rate * tree.predict(X)
            valid_scores += self.learning_rate * tree.predict(X_valid)

            self.trees_.append(tree)
            if not (np.isfinite(train_scores).all() and np.isfinite(valid_scores).all()):
                raise FloatingPointError('Non-finite scores: reduce step size or regularize leaves')

            metrics = rank_metrics(y_valid, valid_scores, valid_groups, k=5)
            mrr = metrics['mrr@5']
            ndcg = metrics['ndcg@5']
            self.history_.append(dict(iteration=iteration, **metrics))
            if mrr > best_mrr + 1e-12:
                best_mrr, best_count, stale = mrr, iteration, 0
            else:
                stale += 1
            if verbose and (iteration == 1 or iteration % verbose == 0):
                print(f'iter={iteration:3d} valid_MRR@{self.ndcg_at}={mrr:.6f} '
                      f'valid_NDCG@{self.ndcg_at}={ndcg:.6f}')

            if stale >= self.early_stopping_rounds:
                break

        if not self.trees_:
            raise ValueError('No tree could be fitted')
        self.best_iteration_, self.best_valid_mrr_ = best_count, best_mrr
        self.trees_ = self.trees_[:best_count]
        return self

    def predict(self, X):
        if not hasattr(self, 'trees_'):
            raise ValueError('Call fit before predict')
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[1] != self.n_features_in_ or not np.isfinite(X).all():
            raise ValueError('Wrong feature shape or non-finite feature values')
        scores = np.zeros(len(X))
        for tree in self.trees_:
            scores += self.learning_rate*tree.predict(X)
        return scores