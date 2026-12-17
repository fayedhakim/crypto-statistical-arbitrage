from .process_data import Dataset
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression
import os

class PortfolioScorer(Dataset):
    """Estimate rolling factors, fit token residuals and keep labeled hourly results."""
    def __init__(self, M=240, filter_threshold=0.8):
        super().__init__(M, filter_threshold)
        self.window_scaled = None
        self.window_reduced = None
        self.pca = None
        self.eigenvectors = None
        self.eigenvalues = None
        self.volatility = None
        self.factor_returns = None
        self.a = None
        self.b = None
        self.eta = None
        self.kappa = None
        self.m = None
        self.sigma = None
        self.sigma_eq = None
        self.eigenvector_1_history = []
        self.eigenvector_2_history = []
        self.save_folder = Path(os.getenv("OUTPUT_FOLDER", Path(__file__).resolve().parents[1] / "data" / "outputs"))
        self.scores = {}
        self.weights = {}
        self.previous_vectors = None

    def scaler(self):
        self.volatility = self.window.std(ddof=1)
        self.window_scaled = (
            (self.window - self.window.mean()) / self.volatility
        )
        

    def compute_pca(self):
        self.scaler()
        self.pca = PCA(n_components=2)
        self.window_reduced = self.pca.fit_transform(self.window_scaled)

        self.eigenvectors = self.pca.components_
        # Keep the market component positive and align PC2 on shared tickers.
        if self.eigenvectors[0].sum() < 0:
            self.eigenvectors[0] *= -1
            self.window_reduced[:, 0] *= -1
        labels = self.window.columns
        if self.previous_vectors is not None:
            previous = self.previous_vectors.reindex(labels, fill_value=0)
            if previous.to_numpy() @ self.eigenvectors[1] < 0:
                self.eigenvectors[1] *= -1
                self.window_reduced[:, 1] *= -1
        self.previous_vectors = pd.Series(self.eigenvectors[1].copy(), index=labels)
        self.eigenvalues = self.pca.explained_variance_


    def compute_factor_returns(self):
        self.Q = self.eigenvectors / self.volatility.to_numpy()
        self.factor_returns = self.window @ self.Q.T


    def compute_residuals(self):
        model = LinearRegression()

        X = self.factor_returns
        Y = self.window

        model.fit(X, Y)

        self.beta = model.coef_
        self.intercept = model.intercept_
        self.predicted_returns = model.predict(X)
        self.residuals = Y - self.predicted_returns

    def compute_ar1(self):
        cumulative = self.residuals.cumsum(axis=0)
        X = cumulative.iloc[:-1].reset_index(drop=True)
        Y = cumulative.iloc[1:].reset_index(drop=True)
        X_mean = X.mean(axis=0)
        Y_mean = Y.mean(axis=0)

        self.b = (
            ((X - X_mean) * (Y - Y_mean)).sum(axis=0)
            / ((X - X_mean) ** 2).sum(axis=0)
        )

        self.a = Y_mean - self.b * X_mean

        self.eta = Y - (self.a + self.b * X)

    def compute_parameters(self):
        delta_t = 1/8760
        b = self.b.where((self.b > 0) & (self.b < 1))

        self.kappa = -np.log(b)/delta_t
        self.m = self.a/(1-b)

        var_eta = self.eta.var(axis = 0, ddof = 1)

        denom = 1-b**2
        self.sigma = np.sqrt(2*self.kappa*var_eta/denom)
        self.sigma_eq = np.sqrt(var_eta/denom)

    def compute_s_scores(self):
        self.s_scores = -self.m / self.sigma_eq.where(
            self.sigma_eq > 0
        )
    
    def store_eigenvectors(self, timestamp):
        self.eigenvector_1_history.append(
            pd.Series(
                self.eigenvectors[0],
                index=self.window.columns,
                name=timestamp
            )
        )

        self.eigenvector_2_history.append(
            pd.Series(
                self.eigenvectors[1],
                index=self.window.columns,
                name=timestamp
            )
        )

    def save_csv(self):
        folder = Path(self.save_folder)
        folder.mkdir(parents=True, exist_ok=True)

        for i, history in enumerate([
            self.eigenvector_1_history,
            self.eigenvector_2_history
        ], start=1):

            df = pd.DataFrame(history)
            df.index.name = 'timestamp'

            df.to_csv(folder / f'task1a_{i}.csv')

    def update(self, timestamp):
        self.df_filter(timestamp)
        self.compute_pca()
        self.compute_factor_returns()
        self.compute_residuals()
        self.compute_ar1()
        self.compute_parameters()
        self.compute_s_scores()
        self.store_eigenvectors(timestamp)
        self.scores[timestamp] = self.s_scores.copy()
        self.weights[timestamp] = pd.DataFrame(self.Q, columns=self.window.columns)
