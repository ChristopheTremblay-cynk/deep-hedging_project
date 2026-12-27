import numpy as np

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

def gjr_garch_simulation( mu, omega, alpha_1, beta_1, gamma_1, initial_return, initial_variance, last_residual, num_paths, num_steps,seed):

        """Function that simulates market dynamics based on one of the two econometric models  

        Parameters
        ----------
        [mu, omega, alpha_1, beta_1, gamma_1] : single values - parameters of the econometric model
        initial_return : single value - Last fitted return
        initial_variance : single value - Last fitted conditional variance
        last_residual : single value - Last fitted residual
        num_paths : single value - Number of paths to be simulated
        num_steps : single value - Number of time-steps for the simulation 

        Returns
        -------
        returns : numpy array - simulated paths of the return based on the econometric model
        conditional_variance : numpy array - simulated paths of the conditional variance based on the econometric model

        """
        np.random.seed(seed)
        returns = np.zeros((num_paths, num_steps+1))
        conditional_variance = np.zeros((num_paths, num_steps+1))

        #Initialize
        returns[:, 0] = initial_return
        conditional_variance[:, 0] = initial_variance

        for t in range(1, num_steps+1):
            # Calculate indicator function
            indicator =  (last_residual < 0)*1
            # Calculate conditional variance
            conditional_variance[:, t] = omega + (alpha_1 + gamma_1 * indicator) * (last_residual**2) + beta_1 * conditional_variance[:, t-1]
            # Generate standardized random shocks
            z = np.random.normal(0, 1, num_paths)
            # Noise 
            last_residual = np.sqrt(conditional_variance[:, t]) * z
            # Generate returns
            returns[:, t] = mu + last_residual
        return returns[:,1:], conditional_variance
    
initial_variance = omega/(1-alpha_garch-beta-gamma/2)

np.random.seed(seed)
z = np.random.normal(0, 1, npaths)
last_residual = np.sqrt(initial_variance) * z
returns, conditional_variance = gjr_garch_simulation(mu, omega, alpha_garch, beta, gamma, 0, initial_variance, last_residual, npaths, nsteps, seed)

Stock_paths = S0*np.cumprod(np.exp(returns),axis=1)
Stock_paths = np.insert(Stock_paths,0,S0,axis=1)
assert conditional_variance.shape == (npaths, nsteps + 1)
sigma_all = np.sqrt(conditional_variance[:, 1:]).T.copy()
S_all = Stock_paths.T.copy()   

np.save("S_all.npy", S_all.astype(np.float32))
np.save("sigma_all.npy", sigma_all.astype(np.float32))
print("Simulated paths shape:", S_all.shape)    
print("Simulated conditional volatility shape:", sigma_all.shape)
