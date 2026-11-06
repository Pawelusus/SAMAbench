"""k-nearest neighbours as surrogate (regressor by default, optionally classifier).

``task="regression"`` (default) wraps ``KNeighborsRegressor`` and predicts fitness.
``task="classification"`` wraps ``KNeighborsClassifier`` and predicts the
probability that a point is "good" (fitness within the best ``good_quantile`` of
the training set); usable for ranking (pre-selection).
"""
