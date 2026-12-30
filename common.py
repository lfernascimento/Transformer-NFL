import sys
import numpy as np, pandas as pd
from math import erf, sqrt
from sklearn.linear_model import Ridge

D = pd.read_pickle('data.pkl')
P = pd.read_pickle(sys.argv[1] if len(sys.argv) > 1 else 'pred.pkl')
g = D['g']; s = g.season.values; y = g.margin.values.astype(float)
tr = (s >= 2017) & (s <= 2022); va = s == 2023
scale = D['adj'][tr].std(0) + 1e-9
fit = lambda a: Ridge(a, fit_intercept=False).fit(D['adj'][tr] / scale, y[tr])
alpha = min([0.1, 1, 3, 10, 30, 100, 300], key=lambda a: np.abs(fit(a).predict(D['adj'][va] / scale) - y[va]).mean())
model = fit(alpha)
ridgeSpread = np.std(model.predict(D['adj'][va] / scale) - y[va])

def ridge(adj):
    return model.predict(adj / scale)

def net(mu, sd, rho):
    margin = mu[:, 0] - mu[:, 1]
    spread = np.sqrt(sd[:, 0]**2 + sd[:, 1]**2 - 2 * rho * sd[:, 0] * sd[:, 1])
    return margin, spread

def prob(margin, spread):
    return np.array([0.5 * (1 + erf(m / d / sqrt(2))) for m, d in zip(margin, np.broadcast_to(spread, np.shape(margin)))])