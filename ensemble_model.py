"""Small sklearn-compatible weighted regressor for saved ensemble artifacts."""
from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.utils.validation import check_is_fitted


class FixedWeightedRegressor(RegressorMixin, BaseEstimator):
    """Fit named regressors and average their predictions using fixed weights.

    Parameters
    ----------
    estimators : sequence of (name, estimator)
        Estimators may be sklearn Pipelines and are cloned when fit is called.
    weights : sequence of float
        Nonnegative weights, normalized to sum to one during fit.
    """
    def __init__(self, estimators, weights):
        self.estimators = estimators
        self.weights = weights

    def fit(self, X, y):
        weights=np.asarray(self.weights,dtype=float)
        if len(weights)!=len(self.estimators) or np.any(weights<0) or weights.sum()<=0:
            raise ValueError("weights must be nonnegative, match estimators, and sum to a positive value")
        self.normalized_weights_=weights/weights.sum()
        self.estimators_=[]
        for name,estimator in self.estimators:
            fitted=clone(estimator).fit(X,y)
            self.estimators_.append((name,fitted))
        self.n_features_in_=getattr(self.estimators_[0][1],"n_features_in_",None)
        return self

    @classmethod
    def from_fitted(cls, estimators, weights):
        """Wrap already-fitted estimators without training them again."""
        instance=cls(estimators,weights)
        weight_array=np.asarray(weights,dtype=float)
        if len(weight_array)!=len(estimators) or np.any(weight_array<0) or weight_array.sum()<=0:
            raise ValueError("weights must be nonnegative, match estimators, and sum to a positive value")
        instance.normalized_weights_=weight_array/weight_array.sum()
        instance.estimators_=list(estimators)
        instance.n_features_in_=getattr(instance.estimators_[0][1],"n_features_in_",None)
        return instance

    def predict(self, X):
        check_is_fitted(self,"estimators_")
        predictions=np.column_stack([est.predict(X) for _,est in self.estimators_])
        return predictions @ self.normalized_weights_

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self,"estimators_")
        return self.estimators_[0][1].get_feature_names_out(input_features)
