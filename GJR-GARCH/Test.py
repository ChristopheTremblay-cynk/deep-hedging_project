import argparse, json, math
import numpy as np
import torch
from scipy.stats import spearmanr
from deep_hedging import DeepAgent

npaths = 500000
n_train = 400000
Q_REF = 0.0177           

parser = argparse.ArgumentParser()
parser.add_argument("--option", choices=["european", "american"], required=True)
parser.add_argument("--alpha", type=float, required=True)
parser.add_argument("--q", type=float, required=True)
args = parser.parse_args()

base = f"{args.option}/q_{args.q:g}"
out = f"{base}/alpha_{args.alpha:g}"

cfg = json.load(open(f"{out}/config.json"))
agent = DeepAgent(**cfg)
agent.model.load_state_dict(torch.load(f"{out}/best_model.pt", map_location=agent.device))
agent.model.eval()
dev = agent.device

S_all = torch.from_numpy(np.load("S_all.npy"))
sigma_all = torch.from_numpy(np.load("sigma_all.npy"))
S_test = S_all[:, n_train:npaths]
sigma_test = sigma_all[:, n_train:npaths]


if args.option == "american":
    tau_all = torch.from_numpy(np.load(f"{base}/tau_all.npy")).long()
else:
    tau_all = torch.full((S_all.shape[1],), S_all.shape[0] - 1, dtype=torch.long)
tau_test = tau_all[n_train:npaths]

# ---------------- erreur de couverture, VaR, CVaR ----------------
xi = agent.evaluate(S_test, sigma_test, tau_test)
xi_np = xi.detach().cpu().numpy()
np.save(f"{out}/xi_test.npy", xi_np)

saved = np.load(f"{out}/xi_test.npy")

print("Dossier :", out)
print("Fichier identique :", np.array_equal(xi_np, saved))
print("Hash :", hash(saved.tobytes()))
print("Moyenne :", saved.mean())
print("Écart-type :", saved.std())



alpha = cfg["alpha"]
n = len(xi_np)
k = min(max(math.ceil(round(alpha * n, 10)), 1), n)
var = np.sort(xi_np)[k - 1]
cvar = var + np.maximum(xi_np - var, 0).sum() / ((1 - alpha) * n)
print(f"CVaR {alpha:g} : {cvar:.4f} | VaR : {var:.4f} | moyenne : {xi_np.mean():.4f} | écart-type : {xi_np.std():.4f}")


metrics = {
    "option": args.option, "q": args.q, "alpha": alpha, "n_test": n,
    "var": float(var), "cvar": float(cvar),
    "mean_xi": float(xi_np.mean()), "std_xi": float(xi_np.std()),
    "spearman": None, "r2": None,
}

# ---------------- comparaison avec le delta de référence ----------------
if math.isclose(args.q, Q_REF):
    delta = np.load("delta_test.npy")                       # (63, n_test)

    deep_pos = []
    with torch.no_grad():
        for i in range(0, S_test.shape[1], 20000):
            _, d = agent.simulate_hedge(S_test[:, i:i + 20000].to(dev),
                                        sigma_test[:, i:i + 20000].to(dev))
            deep_pos.append(d.cpu())
    deep_pos = torch.cat(deep_pos, dim=1).numpy()           # (63, n_test)

    if delta.shape == deep_pos.shape[::-1]:
        delta = delta.T
    assert delta.shape == deep_pos.shape, (delta.shape, deep_pos.shape)

    # on ne garde que les dates où la position est tenue avant l'exercice (t < tau)
    valid = np.arange(deep_pos.shape[0])[:, None] < tau_test.numpy()[None, :]
    a, b = delta[valid], deep_pos[valid]

    sel = np.random.default_rng(0).choice(len(a), min(500_000, len(a)), replace=False)
    a, b = a[sel], b[sel]

    rho = spearmanr(a, b).correlation
    r2 = np.corrcoef(a, b)[0, 1] ** 2
    metrics["spearman"], metrics["r2"] = float(rho), float(r2)
    print(f"Spearman {rho:.3f} | R² {r2:.3f}   (article : 0.969 / 0.808)")
else:
    print(f"q = {args.q:g} ≠ {Q_REF:g} : Spearman ignoré (delta_test.npy est calculé pour q = {Q_REF:g}).")

json.dump(metrics, open(f"{out}/test_metrics.json", "w"), indent=2)


