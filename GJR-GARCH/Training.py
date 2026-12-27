import numpy as np
from deep_hedging import DeepAgent
import torch, json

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

import argparse, os, json
import numpy as np
import torch
from deep_hedging import DeepAgent

parser = argparse.ArgumentParser()
parser.add_argument("--option", choices=["european", "american"], required=True)
parser.add_argument("--alpha", type=float, required=True)
parser.add_argument("--q", type=float, default=0.0177)
args = parser.parse_args()

base = f"{args.option}/q_{args.q:g}"
out = f"{base}/alpha_{args.alpha:g}"
os.makedirs(out, exist_ok=True)

V0 = json.load(open(f"{base}/C0.json"))["C0:"]

S_all = torch.from_numpy(np.load("S_all.npy"))
sigma_all = torch.from_numpy(np.load("sigma_all.npy"))
if args.option == "american":
    tau_all = torch.from_numpy(np.load(f"{base}/tau_all.npy")).long()
else:                                   # européen : exercice à l'échéance pour tous
    tau_all = torch.full((S_all.shape[1],), S_all.shape[0] - 1, dtype=torch.long)

S_train, S_val = S_all[:, :380000], S_all[:, 380000:400000]
sigma_train, sigma_val = sigma_all[:, :380000], sigma_all[:, 380000:400000]
tau_train, tau_val = tau_all[:380000], tau_all[380000:400000]

agent = DeepAgent(alpha=args.alpha, V0=V0, div=args.q, option_type=args.option)
history = agent.fit(S_train, sigma_train, tau_train, S_val, sigma_val, tau_val)

# diagnostics
agent.model.eval()
dev = agent.device
with torch.no_grad():
    _, d = agent.simulate_hedge(S_val[:, :20000].to(dev), sigma_val[:, :20000].to(dev))
print("delta moyen par date :", d.mean(1)[::10])
print("écart-type par date  :", d.std(1)[::10])
xi = agent.evaluate(S_val, sigma_val, tau_val)
print("xi moyenne / écart-type :", xi.mean().item(), xi.std().item())

torch.save(agent.model.state_dict(), f"{out}/best_model.pt")
json.dump({
    "strike": agent.strike, "S0": agent.S0, "V0": agent.V0, "T": agent.T,
    "r": agent.r, "div": agent.div, "tc": agent.tc,
    "cash_constraint": agent.cash_constraint, "constraint_max": -agent.cash_floor,
    "hidden_size": 56, "num_layers": 4, "use_prev_delta": agent.use_prev_delta,
    "alpha": agent.alpha, "option_type": args.option,
}, open(f"{out}/config.json", "w"))
json.dump(history, open(f"{out}/history.json", "w"))