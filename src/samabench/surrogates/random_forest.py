"""Random forest as surrogate (regressor by default, optionally classifier).

``task="regression"`` (default) wraps ``RandomForestRegressor`` and predicts fitness;
uncertainty is the spread of per-tree predictions.
``task="classification"`` wraps ``RandomForestClassifier`` and predicts the
probability that a point is "good" (fitness within the best ``good_quantile`` of
the training set); usable for ranking (pre-selection).
"""
