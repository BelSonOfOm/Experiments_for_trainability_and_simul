"""Known-answer check of Mhiri et al. (Quantum 9, 1847, 2025), Theorem 5 / Eq. (B1), L = 1.
Model f(x) = <0|W1^+ S(x)^+ W2^+ O W2 S(x) W1|0>, S(x) = exp(-ixH), H = diag(lam),
W1, W2 independent Haar-random (exact 2-designs). Compares the sampled mean and variance of
each Fourier coefficient c_w with Eq. (B1) as extracted from the paper and with the fit
(d|O|_2^2 - Tr O^2)(|R(w)| - delta_w0) / (d^2 (d+1)(d^2-1)). Run 23 Nov 2026."""
import numpy as np
from scipy.stats import unitary_group
rng = np.random.default_rng(0)
def run(lam, O, S=40000):
    d = len(lam); lam = np.array(lam, float)
    diff = np.round(lam[:, None] - lam[None, :], 9); oms = np.unique(diff)
    vals = {w: [] for w in oms}
    for _ in range(S):
        W1 = unitary_group.rvs(d, random_state=rng); W2 = unitary_group.rvs(d, random_state=rng)
        psi = W1[:, 0]; A = W2.conj().T @ O @ W2
        M = np.conj(psi)[:, None] * psi[None, :] * A
        for w in oms: vals[w].append(M[diff == w].sum())
    tr = np.trace(O).real; hs = np.trace(O.conj().T @ O).real
    for w in oms:
        v = np.array(vals[w]); R = (diff == w).sum(); var = np.mean(np.abs(v - v.mean())**2)
        B1 = (d*hs - tr**2)/(d*(d*d-1))*R/(d*(d+1)) + (tr**2 - d*hs)/(d*d*(d*d-1))*(w == 0)
        fit = (d*hs - tr**2)*(R - (w == 0))/(d*d*(d+1)*(d*d-1))
        print(f"d={d} w={w:+.2f} R={R} mean={v.mean().real:+.4f} pred={tr/d*(w==0):+.4f} "
              f"var={var:.5f} B1={B1:.5f} fit={fit:.5f}")
Z = np.diag([1, -1.]); I = np.eye(2); X = np.array([[0, 1], [1, 0.]])
run([0, 1, 1, 2], np.kron(Z, Z))
run([0, 1, 1, 2], np.kron(Z, I) + 0.5*np.eye(4) + np.kron(X, X))
run([0, 1, 3], np.diag([1, 2, 0.]))
