"""DIRECT whole-subset selection with reusable, budget-independent preprocessing."""

import math
import operator
import warnings

import numpy as np
import torch


class DirectSelector:
    """Cache the existing DIRECT PCA geometry and select complete budgeted sets.

    Changing the budget still refits BIRCH, as required by DIRECT. It does not
    refit scaling or PCA. This class does not evaluate residuals or decide when
    to stop, and its outputs are not advertised as nested prefixes.
    """

    def __init__(self, matrix, n_train=0, *, n_clusters=None, k=1, threshold=0.5,
                 weighting_pcs=True, selection_criteria="center", random_state=None,
                 max_threshold_adjustments=20):
        if not hasattr(matrix, "mat"):
            raise ValueError("DIRECT requires a FeatureKernelMatrix with stored features.")
        from sklearn.decomposition import PCA
        from sklearn.preprocessing import StandardScaler

        self.n_pool = matrix.get_number_of_columns() - operator.index(n_train)
        if not 0 <= self.n_pool <= matrix.get_number_of_columns():
            raise ValueError("n_train is outside the available kernel columns.")
        self.k = operator.index(k)
        if self.k <= 0 or not math.isfinite(threshold) or threshold <= 0:
            raise ValueError("k and threshold must be positive and finite.")
        if selection_criteria not in {"center", "random"}:
            raise ValueError("selection_criteria must be 'center' or 'random'.")
        self.n_clusters = n_clusters
        self.threshold = float(threshold)
        self.selection_criteria = selection_criteria
        self.random_state = random_state
        self.max_threshold_adjustments = max(operator.index(max_threshold_adjustments), 1)
        self.device = matrix.mat.device
        self.pca_features = None
        if self.n_pool > 1:
            features = matrix.mat[:, :self.n_pool].detach().permute(1, 0, 2)
            features = features.reshape(self.n_pool, -1).cpu().numpy()
            if not np.isfinite(features).all():
                raise ValueError("DIRECT features must be finite.")
            features = StandardScaler().fit_transform(features)
            pca = PCA()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                transformed = pca.fit_transform(features)
            n_pcs = max(1, min(int(np.sum(pca.explained_variance_ > 1.0)), transformed.shape[1]))
            self.pca_features = transformed[:, :n_pcs]
            if weighting_pcs:
                weights = np.nan_to_num(pca.explained_variance_ratio_[:n_pcs], nan=0.0)
                self.pca_features = self.pca_features * weights

    def select(self, batch_size):
        from sklearn.cluster import Birch
        from sklearn.exceptions import ConvergenceWarning

        batch_size = operator.index(batch_size)
        if batch_size < 0:
            raise ValueError("batch_size must be nonnegative.")
        if batch_size == 0 or self.n_pool == 0:
            return torch.empty(0, dtype=torch.long, device=self.device)
        if batch_size >= self.n_pool:
            return torch.arange(self.n_pool, device=self.device)
        target = int(self.n_clusters) if self.n_clusters is not None else math.ceil(batch_size / self.k)
        target = max(1, min(target, self.n_pool))
        threshold = self.threshold
        for _ in range(self.max_threshold_adjustments):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                model = Birch(n_clusters=target, threshold=threshold).fit(self.pca_features)
            n_subclusters = len(set(model.subcluster_labels_))
            if n_subclusters >= target:
                break
            threshold *= max(n_subclusters, 1) / target
        labels = model.predict(self.pca_features)
        centers = {int(label): center for label, center in
                   zip(model.subcluster_labels_, model.subcluster_centers_)}
        rng = np.random.default_rng(self.random_state)
        selected = []
        for label in sorted(np.unique(labels)):
            members = np.where(labels == label)[0]
            if self.selection_criteria == "random":
                chosen = rng.choice(members, size=min(self.k, len(members)), replace=False)
            else:
                center = centers.get(int(label), self.pca_features[members].mean(axis=0))
                distance = np.linalg.norm(self.pca_features[members] - center, axis=1)
                ranked = members[np.argsort(distance)]
                if self.k >= len(members):
                    chosen = ranked
                else:
                    chosen = ranked[np.linspace(0, len(members) - 1, self.k).astype(int)]
            selected.extend(int(index) for index in chosen)
            if len(selected) >= batch_size:
                break
        # Preserve the native algorithm's actual cardinality, including a short
        # set if BIRCH cannot form the requested number of distinct clusters.
        return torch.tensor(selected[:batch_size], dtype=torch.long, device=self.device)
