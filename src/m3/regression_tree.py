import numpy as np
import heapq
class RegressionTree:

    def __init__(self, max_leaves=7, max_depth=3, min_samples_leaf=20,
                 l2_leaf=0, min_hessian=1e-12):
        if max_leaves < 1 or max_depth < 0 or min_samples_leaf < 1:
            raise ValueError('Invalid tree sizes.')
        if l2_leaf < 0 or min_hessian <= 0:
            raise ValueError('Invalid leaf regularization')

        self.max_leaves = max_leaves
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.l2_leaf = l2_leaf
        self.min_hessian = min_hessian

    def _best_split(self, X, target, ix):
        n = len(ix)
        m = self.min_samples_leaf
        if n < 2 * m:
            return None

        total = target[ix].sum()
        best_gain, result = 0., None
        for f in range(X.shape[1]):
            sorted_ix = ix[np.argsort(X[ix,f], kind='stable')]
            values = X[sorted_ix, f]

            # Position t means left contains rows 0..t, inclusive.
            positions = np.arange(m - 1, n - m)
            positions = positions[values[positions] < values[positions + 1]]
            if not len(positions):
                continue

            prefix = np.cumsum(target[sorted_ix])
            left_sum = prefix[positions]
            left_n = positions + 1

            gains = (left_sum**2 / left_n
                     + (total - left_sum)**2 / (n - left_n)
                     - total**2 / n)

            # The higher gain is, the bigger the lambda loss decreases
            p = int(np.argmax(gains))
            gain = float(gains[p])
            if gain > best_gain + 1e-12:
                cut = int(positions[p])

                threshold = float(values[cut])
                best_gain = gain
                result = (gain, f, threshold, sorted_ix[:cut + 1], sorted_ix[cut + 1:])

        return result

    def fit(self, X, lam, h):
        self.nodes_ = [{'value': 0.}] 
        leaves = {0: np.arange(len(X))}
        queue = []

        def enqueue(node, ix, depth):
            if depth < self.max_depth:
                split = self._best_split(X, lam, ix)
                if split is not None:
                    heapq.heappush(queue, (-split[0], node, depth, split))

        if self.max_leaves > 1:
            enqueue(0, leaves[0], 0)

        while queue and len(leaves) < self.max_leaves:
            _, node, depth, split = heapq.heappop(queue)
            gain, feature, threshold, left_ix, right_ix = split
            left, right = len(self.nodes_), len(self.nodes_) + 1
            self.nodes_.extend([{'value': 0}, {'value': 0}])
            self.nodes_[node] = dict(feature=feature, threshold=threshold,
                                     left=left, right=right, gain=gain)

            del leaves[node]
            leaves[left], leaves[right] = left_ix, right_ix
            if len(leaves) < self.max_leaves:
                enqueue(left, left_ix, depth + 1)
                enqueue(right, right_ix, depth + 1)
        
        for node, ix in leaves.items():
            curvature = h[ix].sum()
            self.nodes_[node]['value'] = (
                float(lam[ix].sum() / (curvature + self.l2_leaf)) 
                if curvature >= self.min_hessian else 0.)

        return self

    def predict(self, X):
        out = np.empty(len(X), dtype=float)
        stack = [(0, np.arange(len(X)))]
        while stack:
            node, ix = stack.pop()
            if not len(ix):
                continue
            data = self.nodes_[node]
            if 'value' in data:
                out[ix] = data['value']
            else:
                mask = X[ix, data['feature']] <= data['threshold']
                stack.extend([(data['left'], ix[mask]),
                              (data['right'], ix[~mask])])

        return out
        