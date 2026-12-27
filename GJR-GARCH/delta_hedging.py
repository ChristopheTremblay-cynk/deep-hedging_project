import numpy as np
from tqdm import tqdm
from deep_hedging import C0
import math
from scipy.stats import norm

seed = 22

days_per_year = 252
S0 = 100
K = 100

T = 63
nsteps = T
npaths = 500000
n_train = 400000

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
n_grid = 30                            # points de la grille de volatilités
M = 20000   
cash_constraint = True
initial_variance = omega / (1 - alpha_garch - beta - gamma / 2)

max_variance = 25*initial_variance          # borne supérieure sur la variance conditionnelle (pour éviter les trajectoires extrêmes)
alpha_cvar = 0.95

# ------------------------------------------------------------------ outils
def cvar_np(x, alpha=0.95):
    """CVaR empirique, même définition que dans l'article (statistique d'ordre ceil(alpha*n))."""
    x = np.asarray(x, dtype=np.float64)
    n = x.size
    k = min(max(math.ceil(round(alpha * n, 10)), 1), n)
    var = np.sort(x)[k - 1]
    return var + np.maximum(x - var, 0.0).sum() / ((1.0 - alpha) * n)

def simulate_G_Q(h1, tau_max, M, seed):
    """
    M trajectoires sous Q à partir de la variance h1 = sigma_{t+1}^2.
    Retourne G_tau (rendement brut S_{t+tau}/S_t) pour tau = 1..tau_max : (tau_max, M).
    Même mécanique que gjr_garch_simulation_neutral_measure.
    """
    rng = np.random.default_rng(seed)          # même graine pour tous les points de la grille
    h = np.full(M, h1, dtype=np.float64)
    logG = np.zeros(M)
    out = np.empty((tau_max, M))
    for k in range(tau_max):
        nabla = (mu - r_daily + q_daily + h / 2) / np.sqrt(h)
        resid = np.sqrt(h) * (rng.standard_normal(M) - nabla)
        logG += mu + resid
        out[k] = np.exp(logG)
        h = omega + (alpha_garch + gamma * (resid < 0)) * resid ** 2 + beta * h
        if max_variance is not None:
            h = np.minimum(h, max_variance)
    return out

def delta_from_Q(S, sigma):
    """
    S     : (n_steps+1, n_paths) prix
    sigma : (n_steps, n_paths), sigma[t] = sigma_{t+1} (volatilité journalière connue à la date t)
    Retourne delta : (n_steps, n_paths)
    """
    n_steps, n_paths = sigma.shape
    grid = np.linspace(np.quantile(sigma, 0.001), np.quantile(sigma, 0.999), n_grid)

    pos = np.interp(sigma, grid, np.arange(n_grid))        # indice fractionnaire dans la grille
    lo = np.minimum(np.floor(pos).astype(int), n_grid - 2)
    w_hi = pos - lo                                        # poids du point lo+1

    delta = np.zeros((n_steps, n_paths))
    for j in range(n_grid):
        print(f"Grille de volatilité {j + 1}/{n_grid}")
        G = simulate_G_Q(grid[j] ** 2, n_steps, M, seed=123)
        for t in range(n_steps):
            tau = n_steps - t
            Gs = np.sort(G[tau - 1])
            suffix = np.concatenate([np.cumsum(Gs[::-1])[::-1], [0.0]])   # suffix[i] = somme des Gs[k], k >= i
            disc = math.exp(-r_daily * tau)

            for part, wt in ((lo[t] == j, 1.0 - w_hi[t]), (lo[t] + 1 == j, w_hi[t])):
                if not part.any():
                    continue
                m = K / S[t, part]                                         # seuil K / S_t
                idx = np.searchsorted(Gs, m, side="right")                # nombre de G <= m
                delta[t, part] += wt[part] * disc * suffix[idx] / M
    return delta

def delta_hedge_error(S, delta, V0):
    """
    Même dynamique de portefeuille que le DeepAgent (tc = 0), avec la contrainte de cash
    cash_t = V_t - delta_t * S_t >= -B, soit delta_t <= (V_t + B) / S_t.
    La borne dépend de V_t sur la trajectoire, donc elle est appliquée pas à pas.
    """
    n_steps = S.shape[0] - 1
    V = np.full(S.shape[1], V0, dtype=np.float64)
    n_bound = 0
    for t in range(n_steps):
        d = delta[t]
        if cash_constraint:
            upper = (V + B) / S[t]
            n_bound += np.sum(d > upper)
            d = np.minimum(d, upper)
        V = (V - d * S[t]) * math.exp(r_daily) + d * S[t + 1] * math.exp(q_daily)
    if cash_constraint:
        print(f"Contrainte de cash active sur {n_bound / (n_steps * S.shape[1]):.4%} des (trajectoire, date)")
    return np.maximum(S[-1] - K, 0.0) - V


S_all = np.load("S_all.npy")         # (n_steps+1, n_paths)
sigma_all = np.load("sigma_all.npy")

S_test = S_all[:, n_train:npaths]
sigma_test = sigma_all[:, n_train:npaths]

delta = delta_from_Q(S_test, sigma_test)
print(f"Delta moyen à t=0 : {delta[0].mean():.4f} (attendu environ 0.5 à 0.6 pour S0 = K)")
print(f"Delta min/max     : {delta.min():.4f} / {delta.max():.4f}")
np.save("delta_test.npy", delta.astype(np.float32))


xi_delta = delta_hedge_error(S_test, delta, C0)
cvar = cvar_np(xi_delta, alpha_cvar)

print(f"Erreur de couverture (delta hedging) : moyenne {xi_delta.mean():.4f} | écart-type {xi_delta.std():.4f}")
print(f"CVaR {alpha_cvar:.0%} (delta hedging) : {cvar:.4f}")

np.savetxt("hedging_error_delta.txt", xi_delta, fmt="%.8f",header=f"Delta hedging error, {xi_delta.size} test paths, V0=C0={C0:.6f}, CVaR{alpha_cvar:.0%}={cvar:.6f}")
print("Sauvegardé : hedging_error_delta.txt")
sig_ann = np.sqrt(initial_variance * 252)                 # volatilité inconditionnelle annualisée (~0.159)
tau = (np.arange(63, 0, -1) / 252)[:, None]               # temps restant pour t = 0..62, shape (63, 1)

d1 = (np.log(S_test[:-1] / K) + (r - q + sig_ann ** 2 / 2) * tau) / (sig_ann * np.sqrt(tau))
delta_bs = np.exp(-q * tau) * norm.cdf(d1)                # (63, n_paths)

xi_bs = delta_hedge_error(S_test, delta_bs, C0)           # version (n_steps+1, n_paths) de delta_hedging.py
print("CVaR95 delta BS    :", cvar_np(xi_bs, 0.95))
print("CVaR95 delta GARCH :", cvar_np(xi_delta, 0.95))