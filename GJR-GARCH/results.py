import numpy as np
import matplotlib.pyplot as plt

groups = {
    "petits_alphas": [0.1, 0.5, 0.75],
    "grands_alphas": [0.85, 0.9, 0.95],
}

qs = [0.0177, 0.03, 0.05]

xlim = (-6, 6)
bins = 80

fig, axes = plt.subplots(2, 1, figsize=(9, 10), sharex=True)

# Premier histogramme : petits et grands alphas
for name, alphas in groups.items():
    ax = axes[0] if name == "petits_alphas" else axes[1]

    for a in alphas:
        xi = np.load(f"european/q_0.0177/alpha_{a:g}/xi_test.npy")
        ax.hist(
            xi, bins=bins, range=xlim, density=True,
            alpha=0.4, histtype="stepfilled",
            label=f"Deep hedging, α = {a:g}"
        )

    ax.set_ylabel("Densité", fontsize=16)
    ax.legend()
    ax.set_xlim(*xlim)

# Deuxième figure : comparaison des options américaines selon q
# (remplace ici le premier histogramme du haut si tu préfères)

axes[0].set_title("Petits alphas", fontsize=16)
axes[1].set_title("Grands alphas", fontsize=16)

axes[1].set_xlabel("Erreur de couverture", fontsize=16)

plt.tight_layout()
plt.savefig("comparaison_alphas.png", dpi=200)
plt.close(fig)