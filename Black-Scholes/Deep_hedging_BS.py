import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"


import numpy as np
import matplotlib.pyplot as plt
import torch 
import torch.nn as nn
import seaborn as sns
from scipy.stats import norm
import math

S=100
Strike=100
r=0.02
TT=0.5
mu=0.1
sigma=0.25
npaths=100000
theseed=20

sizestepdaily = 1/252
sizestepweekly = 1/52
sizestepmonthly = 1/12
nstepsdaily = int(TT/ sizestepdaily)
nstepsweekly = int(TT/ sizestepweekly)
nstepsmonthly = int(TT/ sizestepmonthly)

def BSOptionprice (S,Strike,r,TT,sigma,isput):
    d1 = (np.log(S/Strike) + (r + 0.5*sigma**2)*TT)/(sigma*np.sqrt(TT))
    d2 = d1 - sigma*np.sqrt(TT)
    if isput:
        price = Strike*np.exp(-r*TT)*norm.cdf(-d2) - S*norm.cdf(-d1)
    else:
        price = S*norm.cdf(d1) - Strike*np.exp(-r*TT)*norm.cdf(d2)
    return price   

def simulateStockPaths(S0, mu, r, sigma, nsteps, sizestep,  npaths, theseed ):
    np.random.seed(theseed)
    dt = sizestep
    nudt = (mu - 0.5*sigma**2)*dt
    sigsdt = sigma*np.sqrt(dt)
    rgaus = np.random.normal(0, 1, (npaths, nsteps))
    increments = nudt + sigsdt*rgaus
    logpaths = np.cumsum(increments, axis=1)
    logpaths = np.column_stack((np.zeros(npaths), logpaths))
    return S0 * np.exp(logpaths) 

Dailypaths=simulateStockPaths( S, mu, r, sigma, nstepsdaily, sizestepdaily,  npaths, theseed)
Weeklypaths=simulateStockPaths(  S, mu, r, sigma, nstepsweekly, sizestepweekly,  npaths, theseed )
Monthlypaths=simulateStockPaths(  S, mu, r, sigma, nstepsmonthly, sizestepmonthly,  npaths, theseed)


class FFNN(nn.Module):

    def __init__(self, in_features=2, num_layers=2, hidden_size=64):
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
    
class DeepAgent:

    def __init__(self, strike, epochs= 60, batch_size= 2500, hidden_size=64, num_layers=2, lr=1e-3):
        self.batch_size = batch_size
        self.strike = strike
        self.epochs = epochs
        self.lr = lr
        self.num_layers = num_layers
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = FFNN( in_features=2,num_layers=num_layers,hidden_size=hidden_size).to(self.device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr)

def DeltaHedgeError(Stockpaths, agent, InitCapital):
    Stockpaths = torch.as_tensor(Stockpaths, dtype=torch.float32, device=agent.device)

    npaths, ncols = Stockpaths.shape
    nsteps = ncols - 1
    dt = TT / nsteps
    grow = math.exp(r * dt)

    tgrid = dt * torch.arange(nsteps, dtype=Stockpaths.dtype, device=agent.device)
    tmat = tgrid.unsqueeze(0).expand(npaths, -1)

    S = Stockpaths[:, :-1]
    x = torch.stack( [torch.log(S / Strike),tmat / TT],dim=-1)

    # FFNN prédit une position par trajectoire et par date
    delta = agent.model(x).squeeze(-1)

    V = torch.full((npaths,), InitCapital,dtype=Stockpaths.dtype, device=agent.device)

    for k in range(nsteps):
        cash = V - delta[:, k] * Stockpaths[:, k]
        V = delta[:, k] * Stockpaths[:, k + 1] + cash * grow
    payoff = torch.relu(Stockpaths[:, -1] - agent.strike)
    return payoff - V

def train(Stockpaths, InitCapital):
    paths_tensor = torch.as_tensor(Stockpaths, dtype=torch.float32)

    agent = DeepAgent(strike = Strike)
    batch = agent.batch_size
    paths_tensor = paths_tensor.to(agent.device)

    for ep in range(agent.epochs):
        perm = torch.randperm(paths_tensor.shape[0])
        for i in range(0, paths_tensor.shape[0], batch):
            idx = perm[i:i + batch]
            batch_paths = paths_tensor[idx]
            agent.optimizer.zero_grad()
            errors = DeltaHedgeError(batch_paths, agent, InitCapital)
            loss = errors.square().mean()
            loss.backward()
            agent.optimizer.step()
    return agent

InitCapital = BSOptionprice(S, Strike, r, TT, sigma, False)   # call

model_daily = train(Dailypaths, InitCapital)
model_weekly = train(Weeklypaths, InitCapital)
model_monthly = train(Monthlypaths, InitCapital)

seed = 22
npaths_test = 10000
daily_test_paths = simulateStockPaths(S, mu, r, sigma, nstepsdaily, sizestepdaily,  npaths_test, seed)
monthly_test_paths = simulateStockPaths(S, mu, r, sigma, nstepsmonthly, sizestepmonthly,  npaths_test, seed)
weekly_test_paths = simulateStockPaths(S, mu, r, sigma, nstepsweekly, sizestepweekly,  npaths_test, seed)


with torch.no_grad():
    test1 = torch.tensor(daily_test_paths, dtype=torch.float32)  
    DailyNNHedgeError = DeltaHedgeError(test1, model_daily, InitCapital).numpy()
    test2 = torch.tensor(weekly_test_paths, dtype=torch.float32)
    WeeklyNNHedgeError = DeltaHedgeError(test2, model_weekly, InitCapital).numpy()
    test3 = torch.tensor(monthly_test_paths, dtype=torch.float32)
    MonthlyNNHedgeError = DeltaHedgeError(test3, model_monthly, InitCapital).numpy()

rmse_daily = np.sqrt(np.mean(DailyNNHedgeError**2))
rmse_weekly = np.sqrt(np.mean(WeeklyNNHedgeError**2))   
rmse_monthly = np.sqrt(np.mean(MonthlyNNHedgeError**2))
print(f"RMSE Daily Hedge Error: {rmse_daily:.4f}")      
print(f"RMSE Weekly Hedge Error: {rmse_weekly:.4f}")
print(f"RMSE Monthly Hedge Error: {rmse_monthly:.4f}")

sns.kdeplot(DailyNNHedgeError, label='Daily Hedge Error', color='blue')
sns.kdeplot(WeeklyNNHedgeError, label='Weekly Hedge Error', color='orange')
sns.kdeplot(MonthlyNNHedgeError, label='Monthly Hedge Error', color='green')
plt.xlabel('Erreur de couverture',fontsize=14)
plt.ylabel('Densité',fontsize=14)
plt.legend()
plt.savefig('DeepHedging.png', dpi=300, bbox_inches='tight')
plt.show()