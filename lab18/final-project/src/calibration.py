"""Probability calibration fitted only on the dedicated chronological window."""
import numpy as np
from sklearn.isotonic import IsotonicRegression

class IsotonicProbabilityCalibrator:
    def __init__(self, estimator):
        self.estimator=estimator
        self.calibrator=IsotonicRegression(out_of_bounds='clip',y_min=0.0,y_max=1.0)
    def fit(self,X,y):
        raw=self.estimator.predict_proba(X)[:,1]
        self.calibrator.fit(raw,np.asarray(y,dtype=int))
        return self
    def predict_proba(self,X):
        p=self.calibrator.predict(self.estimator.predict_proba(X)[:,1])
        return np.column_stack((1-p,p))
