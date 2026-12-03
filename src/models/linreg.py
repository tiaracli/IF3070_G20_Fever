import json
import numpy as np


class LinearRegression:

    def __init__(self, lr=0.01, n_iter=1000, batch_size=None, penalty=None, alpha=0.0, seed=42):
        self.lr = lr
        self.n_iter = n_iter
        self.batch_size = batch_size
        self.penalty = penalty
        self.alpha = alpha
        self.seed = seed
        self.w = None
        self.b = 0.0
        self.loss_history_ = []

    def hitung_loss(self, X, y):
        error = X @ self.w + self.b - y
        loss = np.mean(error ** 2) / 2
        if self.penalty == "l2":
            loss += self.alpha / 2 * np.sum(self.w ** 2)
        elif self.penalty == "l1":
            loss += self.alpha * np.sum(np.abs(self.w))
        return loss

    def hitung_gradien(self, X, y):
        m = len(y)
        error = X @ self.w + self.b - y
        dw = X.T @ error / m
        db = np.sum(error) / m
        if self.penalty == "l2":
            dw += self.alpha * self.w
        elif self.penalty == "l1":
            dw += self.alpha * np.sign(self.w)
        return dw, db

    def fit(self, X, y):
        X = np.array(X, dtype=float)
        y = np.array(y, dtype=float)
        m, n = X.shape
        self.w = np.zeros(n)
        self.b = 0.0
        self.loss_history_ = []
        rng = np.random.default_rng(self.seed)

        for i in range(self.n_iter):
            if self.batch_size is None:
                dw, db = self.hitung_gradien(X, y)
                self.w -= self.lr * dw
                self.b -= self.lr * db
            else:
                acak = rng.permutation(m)
                for awal in range(0, m, self.batch_size):
                    idx = acak[awal:awal + self.batch_size]
                    dw, db = self.hitung_gradien(X[idx], y[idx])
                    self.w -= self.lr * dw
                    self.b -= self.lr * db
            self.loss_history_.append(self.hitung_loss(X, y))
        return self

    def predict(self, X):
        return np.array(X, dtype=float) @ self.w + self.b

    def fit_normal_equation (self, X, y):
        X = np.array(X, dtype=float)
        X1 = np.hstack([np.ones((len(X), 1)), X])
        theta = np.linalg.lstsq(X1, np.array(y, dtype=float), rcond=None)[0]
        self.b = theta[0]
        self.w = theta[1:]
        return self

    def save(self, path):
        param = {"lr": self.lr, "n_iter": self.n_iter, "batch_size": self.batch_size,
                 "penalty": self.penalty, "alpha": self.alpha, "seed": self.seed}
        np.savez(path, w=self.w, b=self.b, param=json.dumps(param))

    @classmethod
    def load(cls, path):
        data = np.load(path)
        model = cls(**json.loads(str(data["param"])))
        model.w = data["w"]
        model.b = float(data["b"])
        return model