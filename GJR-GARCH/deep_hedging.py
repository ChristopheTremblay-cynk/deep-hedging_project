import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import numpy as np
import torch 
import torch.nn as nn
import math
import json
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

def gjr_garch_simulation_neutral_measure( S, mu,omega,alpha_garch,beta,gamma,r_daily,q_daily,initial_variance, num_paths, num_steps,seed,max_variance=None, return_variance = False):

        """Function that simulates market dynamics based on one of the two econometric models  

        Parameters
        ----------
        S: initial underlying asset price
        initial_variance : single value - Last fitted conditional variance
        num_paths : single value - Number of paths to be simulated
        num_steps : single value - Number of time-steps for the simulation 

        Returns
        -------
        returns : numpy array - simulated paths of the return based on the econometric model
        conditional_variance : numpy array - simulated paths of the conditional variance based on the econometric model

        """
        np.random.seed(seed)
        conditional_variance = np.zeros((num_paths, num_steps+1))
        returns = np.zeros((num_paths, num_steps))

        #Initialize
        conditional_variance[:, 0] = initial_variance

        #New residual - risk free measure
        nabla_t = (mu-r_daily+q_daily+initial_variance/2)/np.sqrt(initial_variance)
        #generate modify shocks considering the risk netural measure
        z_t = np.random.normal(0, 1, num_paths)-nabla_t
        #residual 
        last_residual = np.sqrt(initial_variance) * z_t
        n_capped = 0
        
        for t in range(1, num_steps+1):
            # Calculate indicator function
            indicator =  (last_residual < 0)*1
            # Calculate conditional variance
            var_t = omega + (alpha_garch + gamma* indicator) * (last_residual**2) + beta * conditional_variance[:, t-1]
            
            if max_variance is not None:                      # borne supérieure
                n_capped += np.sum(var_t > max_variance)
                var_t = np.minimum(var_t, max_variance)
            conditional_variance[:, t] = var_t 
        
            # Generate standardized random shocks
            nabla_t = (mu-r_daily+q_daily+conditional_variance[:, t]/2)/np.sqrt(conditional_variance[:, t])
            z_t = np.random.normal(0, 1, num_paths)-nabla_t
            # Noise 
            last_residual = np.sqrt(conditional_variance[:, t]) * z_t
            # Generate returns
            returns[:, t-1] = mu + last_residual
            
        # Simulated paths 
        S_0 = S
        Stock_paths = S_0*np.cumprod(np.exp(returns),axis=1)
        Stock_paths = np.insert(Stock_paths,0,S_0,axis=1)
        if return_variance: 
            return Stock_paths, conditional_variance
        return Stock_paths

def option_price(S,Strike,r_daily):

    """Function that compute the option price based on Monte-Carlo simulation 

    Parameters
    ----------
    S: numpy array - Simulated paths of the underlying asset

    Returns
    -------
    option_price : single value
    """
    t = S.shape[1]-1
    option_price = (np.maximum(S[:,-1]-Strike,0)*np.exp(-r_daily*t)).mean()
    return option_price

def find_C0(S0, K, mu, omega, alpha_garch, beta, gamma, r_daily, q_daily,npaths, nsteps, seed):
    initial_variance = omega/(1-alpha_garch-beta-gamma/2)
    Stockpaths_neutral = gjr_garch_simulation_neutral_measure(S0, mu, omega, alpha_garch, beta, gamma, r_daily, q_daily, initial_variance, npaths, nsteps, seed,max_variance= 25 * initial_variance)
    C0 = option_price(Stockpaths_neutral, K, r_daily)
    return C0

_C0_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "C0.json")
if os.path.exists(_C0_FILE):
    C0 = json.load(open(_C0_FILE))["C0"]
else:
    C0 = find_C0(S0, K, mu, omega, alpha_garch, beta, gamma, r_daily, q_daily, npaths, nsteps, seed)
    json.dump({"C0": C0}, open(_C0_FILE, "w"))

def cvar_loss(errors, alpha):
    """
    Estimation empirique de la CVaR sur un batch (article, MSGD) :
    VaR_hat = ξ_[⌈α·N_batch⌉]   (statistique d'ordre, tri croissant, indexation à partir de 1)
    C_hat   = VaR_hat + 1/((1−α)·N_batch) · Σ max(ξ_i − VaR_hat, 0)
    """
    n = errors.numel()
    k = math.ceil(round(alpha * n, 10))   # round pour éviter les erreurs flottantes (ex. 0.95*100)
    k = min(max(k, 1), n)

    # k-ième plus petite valeur (1-indexé) ; le gradient passe par l'élément sélectionné
    var = torch.kthvalue(errors, k).values

    excess = torch.clamp(errors - var, min=0.0)
    return var + excess.sum() / ((1.0 - alpha) * n)



class FFNN(nn.Module):

    def __init__(self, in_features=4, num_layers=4, hidden_size=56):
        super().__init__()

        self.linear1 = nn.Linear(in_features, hidden_size)

        self.linears = nn.ModuleList([nn.Linear(hidden_size, hidden_size)for _ in range(num_layers - 1)])
        self.final_linear = nn.Linear(hidden_size, 1)
        self.relu = nn.ReLU()
        self._init_weights()

    def _init_weights(self):
        nn.init.kaiming_uniform_(self.linear1.weight, nonlinearity="relu")
        nn.init.zeros_(self.linear1.bias)

        for layer in self.linears:
            nn.init.kaiming_uniform_(layer.weight, nonlinearity="relu")
            nn.init.zeros_(layer.bias)

        nn.init.xavier_uniform_(self.final_linear.weight, gain=0.1)
        nn.init.zeros_(self.final_linear.bias)

    def forward(self, x):
        x = self.relu(self.linear1(x))

        for layer in self.linears:
            x = self.relu(layer(x))

        return self.final_linear(x)
    
class DeepAgent():

    def __init__(self, strike=K, S0=S0, V0=C0, tc=0, T=0.25, r=r, div=q,cash_constraint=True, constraint_max=B,
epochs=60, batch_size=2500, hidden_size=56, num_layers=4,lr=5e-4, alpha=0.95, use_prev_delta=False, option_type= "european"):
        self.tc, self.r, self.div, self.alpha, self.T = tc, r, div, alpha, T
        self.S0, self.V0 = S0, V0
        self.cash_constraint = cash_constraint
        self.cash_floor = -constraint_max
        self.batch_size, self.strike, self.epochs, self.lr = batch_size, strike, epochs, lr
        self.use_prev_delta = use_prev_delta
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.sigma_scale = math.sqrt(252)  
        self.option_type = option_type
        
        in_features = 4 + int(use_prev_delta)          # S_t, t, V_t,sigma_t+1 (+ delta_prev)
        self.model = FFNN(in_features=in_features, num_layers=num_layers,hidden_size=hidden_size).to(self.device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr)

    def simulate_hedge(self, S, sigma):
        n_steps, batch = S.shape[0] - 1, S.shape[1]
        dt = self.T / n_steps
        growth = math.exp(self.r * dt)
        div_factor = math.exp(self.div * dt)
        tc, cm = self.tc, self.cash_floor

        V = torch.full((batch,), float(self.V0), device=S.device)
        V_path = [V]   
        delta_prev = torch.zeros(batch, device=S.device)
        deltas = []

        for t in range(n_steps):
            feats = [V / self.S0,torch.log(S[t] / self.S0), sigma[t] * self.sigma_scale,torch.full((batch,), (n_steps - t) / n_steps, device=S.device)]
            if self.use_prev_delta:
                feats.append(delta_prev)
            x = torch.stack(feats, dim=1)

            delta = self.model(x).squeeze(-1)

            if self.cash_constraint:
                if t == 0:
                    upper = (V - cm) / (S[t] * (1 + tc))
                else:
                    adj = tc * torch.abs(delta_prev * S[t])
                    c1 = (V - cm + adj) / (S[t] * (1 + tc))
                    c2 = (V - cm - adj) / (S[t] * (1 - tc))
                    upper = torch.where(delta >= delta_prev, c1, c2)
                delta = torch.minimum(delta, upper)

            cost = tc * torch.abs(S[t] * (delta - delta_prev))
            cash = V - delta * S[t] - cost
            V = cash * growth + delta * S[t + 1] * div_factor
            V_path.append(V)
            delta_prev = delta
            deltas.append(delta)

        return torch.stack(V_path), torch.stack(deltas)          # return hors de la boucle

    def hedging_error(self, S,sigma,tau=None):
        V_path, _ = self.simulate_hedge(S,sigma)
        #print(V_path.shape)
        n_steps, batch = S.shape[0] - 1, S.shape[1]
        
        if self.option_type == "european" or tau is None:
            tau = torch.full((batch,), n_steps, dtype=torch.long, device=S.device)

        ar = torch.arange(batch, device=S.device)
        payoff = torch.clamp(S[tau, ar] - self.strike, min=0.0)
        return payoff - V_path[tau, ar]
    
    @torch.no_grad()
    def evaluate(self, S,sigma,tau, chunk=20000):
        """Hedging error sur un grand échantillon, par morceaux pour la mémoire."""
        self.model.eval()
        S, sigma, tau = S.to(self.device), sigma.to(self.device), tau.to(self.device)
        errs = [self.hedging_error(S[:, i:i + chunk], sigma[:, i:i + chunk],tau[i:i+chunk]) for i in range(0, S.shape[1], chunk)]
        return torch.cat(errs)

    def fit(self, S_train, sig_train, tau_train, S_val, sig_val, tau_val):
        S_train = S_train.to(self.device)
        sig_train = sig_train.to(self.device)
        tau_train = tau_train.to(self.device)
        n_paths = S_train.shape[1]
        history = {"train": [], "val": []}
        best_val, best_state = float("inf"), None

        for epoch in range(self.epochs):
            self.model.train()
            perm = torch.randperm(n_paths, device=self.device)
            losses = []
            for i in range(0, n_paths - self.batch_size + 1, self.batch_size):
                idx = perm[i:i + self.batch_size]
                S_batch = S_train[:, idx]
                sig_batch = sig_train[:, idx]                       # mêmes trajectoires que S_batch
                tau_batch = tau_train[idx]
                loss = cvar_loss(self.hedging_error(S_batch, sig_batch, tau_batch), self.alpha)
                
                
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
                losses.append(loss.item())

            val = cvar_loss(self.evaluate(S_val, sig_val, tau_val), self.alpha).item()
            history["train"].append(sum(losses) / len(losses))
            history["val"].append(val)
            if val < best_val:
                best_val = val
                best_state = {k: v.clone() for k, v in self.model.state_dict().items()}
            print(f"epoch {epoch+1:3d} | train CVaR {history['train'][-1]:.4f} | val CVaR {val:.4f}")

        self.model.load_state_dict(best_state)    # modèle optimal
        return history