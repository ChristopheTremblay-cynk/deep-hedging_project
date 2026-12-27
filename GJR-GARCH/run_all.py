
import subprocess, sys, os



qs_am = [0.0177, 0.03, 0.05]
alphas_am = [0.95]

qs_euro = [0.0177]
alphas_euro = [0.1, 0.5, 0.75, 0.85, 0.9, 0.95]
#alphas_euro = [ 0.9]
def sh(script, *args):
    subprocess.run([sys.executable, script, *map(str, args)], check=True)

def prepared(option, q):
    base = f"{option}/q_{q:g}"
    needed = ["C0.json"] + (["tau_all.npy"] if option == "american" else [])
    return all(os.path.exists(f"{base}/{f}") for f in needed)

def run(option, qs, alphas):
    for q in qs:
        if not prepared(option, q):
            sh("Prepare.py", "--q", q)
        for a in alphas:
            d = f"{option}/q_{q:g}/alpha_{a:g}"
            if not os.path.exists(f"{d}/best_model.pt"):
                sh("Training.py", "--option", option, "--alpha", a, "--q", q)
            #if not os.path.exists(f"{d}/xi_test.npy"):
        sh("Test.py", "--option", option, "--alpha", a, "--q", q)

if __name__ == "__main__":
    run("american", qs_am, alphas_am)
    #run("european", qs_euro, alphas_euro)   # décommente quand tu veux l'européen