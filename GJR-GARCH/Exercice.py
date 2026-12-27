import numpy as np
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"


seed = 22

days_per_year = 252
S0 = 100
K = 100

T = 63
nsteps = T
npaths = 500000

alpha_garch = 0.11
gamma = 0.20
beta = 0.78

omega = 0.000001
r = 0.0266
r_daily = r/252
q = 0.0177
q_daily = q/252
mu = 0.0006
B=100

def basis(S, sig, K):
    x1, x2 = S / K, sig * np.sqrt(252)
    return np.stack([np.ones_like(x1), x1, x2, x1**2, x2**2, x1 * x2, x1**3], axis=1)

def fit_lsm(S, sig, K, r_daily):
    """S : (n+1, N) prix sous Q ; sig : (n, N) avec sig[t] = sigma_{t+1} connu à la date t."""
    n = S.shape[0] - 1
    disc = np.exp(-r_daily)
    value = np.maximum(S[-1] - K, 0.0)            # cash-flow à l'échéance
    coefs = {}
    for t in range(n - 1, 0, -1):
        value = value * disc                       # ramené à la date t
        intrinsic = np.maximum(S[t] - K, 0.0)
        itm = intrinsic > 0
        X = basis(S[t][itm], sig[t][itm], K)
        coefs[t] = np.linalg.lstsq(X, value[itm], rcond=None)[0]
        cont = np.zeros_like(value)
        cont[itm] = X @ coefs[t]
        ex = itm & (intrinsic > cont)
        value[ex] = intrinsic[ex]
    C0_american = (value * disc).mean()            # pas d'exercice à la date 0
    return coefs, C0_american

def apply_policy(S, sig, coefs, K):
    n, N = S.shape[0] - 1, S.shape[1]
    tau = np.full(N, n)
    alive = np.ones(N, dtype=bool)
    for t in range(1, n):
        intrinsic = np.maximum(S[t] - K, 0.0)
        cont = basis(S[t], sig[t], K) @ coefs[t]
        ex = alive & (intrinsic > 0) & (intrinsic > cont)
        tau[ex] = t
        alive &= ~ex
    return tau
