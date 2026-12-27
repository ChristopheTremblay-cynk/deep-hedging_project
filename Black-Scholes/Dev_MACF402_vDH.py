import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import numpy as np
import matplotlib.pyplot as plt
import torch 
import torch.nn as nn
import seaborn as sns
from scipy.stats import norm


S=100
Strike=100
r=0.02
TT=0.5
mu=0.1
sigma=0.25
npaths=10000
theseed=22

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


class HedgeNet(nn.Module):
    def __init__(self, strike, T, hidden=64):  #Initialise la structure du réseau de neurones 
        super().__init__()
        self.strike, self.T = strike, T
        self.hidden = nn.Linear(2, hidden)      
        self.out = nn.Linear(hidden, 1)  
        #self.act = nn.Tanh()
        self.act = nn.ReLU()
        self._init_weights()
        
    def _init_weights(self): #Fonction de poids et biais 
        #nn.init.xavier_uniform_(self.hidden.weight,gain=nn.init.calculate_gain('tanh'))
        #nn.init.zeros_(self.hidden.bias)
        # nn.init.xavier_uniform_(self.out.weight, gain = 0.1)
        #nn.init.zeros_(self.out.bias)
        nn.init.kaiming_uniform_(self.hidden.weight, nonlinearity='relu')
        nn.init.zeros_(self.hidden.bias)

        # Initialisation de la couche de sortie
        nn.init.xavier_uniform_(self.out.weight, gain=0.1)
        nn.init.zeros_(self.out.bias)
        
        
    def forward(self, S, t): #Initialise le sigmoid de chaque neurone
        #x = torch.stack([torch.log(S / self.strike), t / self.T], dim=-1)
        #h = self.act(self.hidden(x))
        #return torch.sigmoid(self.out(h)).squeeze(-1)
        x = torch.stack([torch.log(S / self.strike), t / self.T], dim=-1)

        h = self.act(self.hidden(x))
        return self.out(h).squeeze(-1)
    
    
def DeltaHedgeError(Stockpaths, model, Strike, r, sizestep, InitCapital): #Rebalancement et calcul d'erreur de recouvrement
    Stockpaths = torch.as_tensor(Stockpaths, dtype=torch.float32)
    
    npaths, ncols = Stockpaths.shape
    nsteps = ncols - 1
    
    grow = np.e**(r * sizestep)
    tgrid = sizestep * torch.arange(nsteps, dtype=Stockpaths.dtype)          
    tmat = tgrid.expand(npaths, nsteps)               
    delta = model(Stockpaths[:, :-1], tmat)    #delta = pi_theta (S_t,t)
    V = torch.full((npaths,), InitCapital,dtype=Stockpaths.dtype)
    for k in range(nsteps):
        cash = V - delta[:, k] * Stockpaths[:, k]
        V = delta[:, k] * Stockpaths[:, k + 1] + cash * grow  #Rebalancement du portefeuille avec V = delta_t * S_t+1 +(delta_t * S_t + cash_t) * e^(r*dt)

    payoff = torch.relu(Stockpaths[:, -1] - Strike)  #payoff pour chaque chemin 
    return payoff - V             # Erreur de hedging pour chaque chemin 

def train (Stockpaths, Strike, r, sizestep, InitCapital, epochs = 150, batch = 500,lr = 1e-3):#Entrainement du réseau
    paths_tensor = torch.as_tensor(Stockpaths, dtype=torch.float32)
    batch  = int(batch)
    model = HedgeNet(Strike, sizestep * (Stockpaths.shape[1] - 1))   #delta  = pi_theta (S_t,t)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    
    
    for ep in range(int(epochs)): # Simulation Monte Carlo
        perm = torch.randperm(paths_tensor.shape[0])#permute chaque chemin de manière aléatoire
        for i in range(0, int(paths_tensor.shape[0]), batch):
            idx = perm[i:i+batch] #Sélectionne seulement les chemins du batch
            loss = DeltaHedgeError(paths_tensor[idx], model, Strike, r, sizestep, InitCapital).pow(2).mean()#Calcul de la fonction perte pour pour chaque épisode
            opt.zero_grad()
            loss.backward()
            opt.step()   
    return model

InitCapital = BSOptionprice(S, Strike, r, TT, sigma, False)   # call

model_daily = train(Dailypaths, Strike, r, sigma, sizestepdaily, InitCapital)
model_weekly = train(Weeklypaths, Strike, r, sigma, sizestepweekly, InitCapital)
model_monthly = train(Monthlypaths, Strike, r, sigma, sizestepmonthly, InitCapital)

with torch.no_grad():
    test1 = torch.tensor(Dailypaths, dtype=torch.float32)  
    DailyNNHedgeError = DeltaHedgeError(test1, model_daily, Strike, r, sizestepdaily, InitCapital).numpy()
    test2 = torch.tensor(Weeklypaths, dtype=torch.float32)
    WeeklyNNHedgeError = DeltaHedgeError(test2, model_weekly, Strike, r, sizestepweekly, InitCapital).numpy()
    test3 = torch.tensor(Monthlypaths, dtype=torch.float32)
    MonthlyNNHedgeError = DeltaHedgeError(test3, model_monthly, Strike, r, sizestepmonthly, InitCapital).numpy()

rmse_daily = np.sqrt(np.mean(DailyNNHedgeError**2))
rmse_weekly = np.sqrt(np.mean(WeeklyNNHedgeError**2))   
rmse_monthly = np.sqrt(np.mean(MonthlyNNHedgeError**2))
print(f"RMSE Daily Hedge Error: {rmse_daily:.4f}")      
print(f"RMSE Weekly Hedge Error: {rmse_weekly:.4f}")
print(f"RMSE Monthly Hedge Error: {rmse_monthly:.4f}")

sns.kdeplot(DailyNNHedgeError, label='Daily Hedge Error', color='blue')
sns.kdeplot(WeeklyNNHedgeError, label='Weekly Hedge Error', color='orange')
sns.kdeplot(MonthlyNNHedgeError, label='Monthly Hedge Error', color='green')
plt.xlabel('Hedging Error')
plt.title('Deep Hedging')
plt.legend()
plt.show()