"""Train, save, and restore the phishing CART pipeline for raw feature frames."""

import pickle
from pathlib import Path
from tempfile import NamedTemporaryFile

from .dtl import DecisionTreeScratch
from .preprocessing.prep_klasifikasi import make_preprocessor


class PhishingCARTPipeline:
    """Bundle the fitted tree preprocessor and classifier in one artifact."""

    def __init__(self, **tree_params):
        self.tree_params = dict(tree_params)

    def fit(self, X, y):
        preprocessing = make_preprocessor("dtl")
        features = preprocessing.fit_transform(X, as_numpy=True)
        model = DecisionTreeScratch(**self.tree_params).fit(features, y)
        self.preprocessing_ = preprocessing
        self.model_ = model
        return self

    @property
    def classes_(self):
        return self._fitted_model().classes_

    def _fitted_model(self):
        if not hasattr(self, "model_"):
            raise RuntimeError("Call fit before predicting or saving")
        return self.model_

    def predict(self, X):
        model = self._fitted_model()
        return model.predict(self.preprocessing_.transform(X, as_numpy=True))

    def predict_proba(self, X):
        model = self._fitted_model()
        return model.predict_proba(self.preprocessing_.transform(X, as_numpy=True))

    def save(self, path):
        """Save to an existing directory, replacing the destination atomically."""
        self._fitted_model()
        path = Path(path)
        temporary_path = None
        try:
            with NamedTemporaryFile(dir=path.parent, delete=False) as output:
                temporary_path = Path(output.name)
                pickle.dump(self, output, protocol=pickle.HIGHEST_PROTOCOL)
            temporary_path.replace(path)
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)

    @classmethod
    def load(cls, path):
        """Restore a fitted pipeline. Only load pickle files you trust."""
        with Path(path).open("rb") as source:
            pipeline = pickle.load(source)
        if not isinstance(pipeline, cls):
            raise ValueError("Artifact is not a PhishingCARTPipeline")
        pipeline._fitted_model()
        return pipeline
