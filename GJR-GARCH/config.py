# =========================
# Simulation parameters
# =========================

seed = 22

days_per_year = 252

S0 = 100
K = 100

T = 63
nsteps = T
npaths = 500000

# =========================
# GJR-GARCH parameters
# =========================

alpha_garch = 0.11
gamma = 0.20
beta = 0.78

omega = 0.000001

# =========================
# Market parameters
# =========================

r = 0.0266
r_daily = r / days_per_year

q = 0.0177
q_daily = q / days_per_year

mu = 0.0006

# =========================
# Hedging constraints
# =========================

B = 100