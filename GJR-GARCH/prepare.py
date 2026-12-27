import argparse, os, json
import numpy as np
from deep_hedging import gjr_garch_simulation_neutral_measure, find_C0
from Exercice import fit_lsm, apply_policy

# ... bloc de paramètres (S0, K, mu, omega, alpha_garch, beta, gamma, r_daily, npaths, nsteps, seed) ...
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


parser = argparse.ArgumentParser()
parser.add_argument("--q", type=float, required=True)
args = parser.parse_args()
q = args.q
q_daily = q / 252

initial_variance = omega / (1 - alpha_garch - beta - gamma / 2)
max_var = 25 * initial_variance

# 1. Prix européen pour ce q
C0_eu = find_C0(S0, K, mu, omega, alpha_garch, beta, gamma, r_daily, q_daily, npaths, nsteps, seed)

# 2. LSM sous Q, sur des trajectoires indépendantes (autre graine)
S_Q, var_Q = gjr_garch_simulation_neutral_measure(S0, mu, omega, alpha_garch, beta, gamma, r_daily, q_daily,initial_variance, 200_000, nsteps, 999, max_variance=max_var, return_variance=True)
S_Q = S_Q.T.copy()                               # (n_steps+1, N)
sig_Q = np.sqrt(var_Q[:, 1:]).T.copy()           # (n_steps, N), même convention que sigma_all
coefs, C0_am = fit_lsm(S_Q, sig_Q, K, r_daily)

# 3. Règle appliquée aux trajectoires P
S_all = np.load("S_all.npy")
sigma_all = np.load("sigma_all.npy")
tau_all = apply_policy(S_all, sigma_all, coefs, K)

#for opt, c0 in (("european", C0_eu), ("american", C0_am)):
#    d = f"{opt}/q_{q:g}"
#    os.makedirs(d, exist_ok=True)
#    json.dump({"C0": float(c0), "q": q}, open(f"{d}/C0.json", "w"))
# np.save(f"american/q_{q:g}/tau_all.npy", tau_all)

opt, c0 = ("american", C0_am)

d= f"{opt}/q_{q:g}"
os.makedirs(d,exist_ok = True)
json.dump({"C0:":float(c0),"q": q},open(f"{d}/C0.json","w"))
np.save(f"american/q_{q:g}/tau_all.npy", tau_all)


print(f"q={q:g} | C0 européen {C0_eu:.4f} | C0 américain {C0_am:.4f} | "f"prime d'exercice anticipé {C0_am - C0_eu:.4f} | "f"exercice avant l'échéance : {(tau_all < nsteps).mean():.2%}")