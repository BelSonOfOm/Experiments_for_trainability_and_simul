"""pipeline.py — the general pieces of the circuit dataset, for the four problem types (first version).

WHAT THIS FILE DOES (plan approved by Charbel, 19 Nov 2026, 09:25-10:35; see LAYER0/LOG.md)
Today's code (layer0_build, expA_circuits, layer1_build, presheaf_build) handles the periodic TFIM only. These are the
same constructions written for any problem of data_final; whatever already existed and is general is imported unchanged.
  1. load_problem      any problem: TRAIN/TEST split, labels, M(x) of every input and the task operator M̄, as Pauli sums;
  2. to_pauli          a matrix operator (LAPLACIAN, PRECISION) as a Pauli sum: one Z_i Z_j term per nonzero off-diagonal
                       entry, with that entry as coefficient (the lift, docs/CONSTRUCTION.md §1.9); Pauli operators unchanged;
  3. encode            the input states. QUANTUM: the stored ground state. GRAPH, COVARIANCE, DIAGONAL: e^{-i GAMMA M(x)}|+>^n
                       (R4: the instance equation is the encoding, docs/DECISIONS.md §9b; docs/SUBFAMILIES.md point 4), a phase
                       on each amplitude since M(x) is diagonal there; GAMMA = pi/4, the value of the encoding spec
                       (docs/DATA_STRUCTURE.md §4.5);
  4. content           each qubit's content (Charbel, 1 Nov 23:08; 2 Nov 17:36-17:39): its local state (Bloch vector,
                       layer0_build.qubit_states) and its term vector, one coefficient sum per term type of the terms of M(x)
                       acting on it. Term type: on spin chains, the Pauli pattern up to sliding along the chain (cyclically
                       on periodic chains); elsewhere, the multiset of letters (the harvest's own rule for sites without
                       identity, harvest/task_operator.py). On the periodic TFIM this is exactly experiment A's |h - h'|;
  5. wiring_distance   distance between two qubits of an input = steps along the wiring of M(x) (two qubits are joined when
                       a term of M(x) acts on both); generalises "steps along the chain" (2 Nov 17:53). Qubits that the
                       wiring does not join get 10 x the input's largest finite distance, at least one step (19 Nov 12:32,
                       Vayer et al.'s FGW code); connected wirings unchanged;
  6. FGW, Čech         layer0_build.fgw and layer0_build.intrinsic_cech, unchanged; optimal_radius / radius_of: r* by the
                       8 Nov rule with option A (19 Nov 12:11: the births at 0 are not events);
  7. generators        one generator per term type of M̄, summed over every place the type occurs, unit coefficients
                       (Hamiltonian variational ansatz: Wecker et al. 2015; Larocca et al. 2023, Fig. 7a for open chains), in
                       the order the types first appear in M̄; for GRAPH, COVARIANCE, DIAGONAL the X mixer on every site is
                       added last (lift D2, docs/CONSTRUCTION.md §1.9). No twirl: the type sums are already invariant under
                       the automorphisms of M̄ (docs/DECISIONS.md §5d defines the symmetries as those automorphisms);
  8. Circuit           exact statevector of every training input at once (array 2^n x N); a gate e^{-i theta G} is a product
                       of single-term exponentials when the terms of G commute, otherwise G is diagonalised once (up to 2^10
                       amplitudes; above, the exponential is applied directly, to keep memory low); outputs,
                       mean-squared-error loss and exact gradients by the adjoint method (Jones & Gacon 2020), as in
                       expA_circuits.loss_and_grad. Observables: experiment A's four kinds written for any generators (each
                       generator divided by its number of terms, their equal combination, their trained combination);
  9. qfim_rank,        the depth rule "as deep as necessary" (Charbel, 19 Nov 09:22): the QFIM rank at random angles, depth
     qfim_saturation   doubled until doubling adds no rank (Larocca et al. 2023, Defs. 3-4: overparametrisation = the QFIM
                       ranks saturate at the dimension of the orbit of each training state); L* = ceil(R_max / k);
 10. krylov_dim        dimension of the smallest subspace holding the input states and invariant under the generators (the
                       Krylov span of the generators acting on the states; Margeta-Cacace 2026); 2 d - 2 bounds the rank;
 11. lie_basis         basis of the dynamical Lie algebra by closure in Pauli strings (expA_circuits.lie_closure's algorithm,
                       returning the basis), with a time limit;
 12. purities          g-purities of the input states and of the observables (Ragone et al. 2024): P(H) = sum_j |Tr(B_j H)|^2
                       over an orthonormal basis B_j of g (added at Charbel's request, 19 Nov 10:35);
 13. action_C          C = ||[G, M(x_i)]|| for every generator and input (layer1_build.commutator_norm, unchanged);
 14. commutant_sbd_g   layer1_build.commutant_sbd for any list of generators; clustering tolerance 1e-10 and up to five
                       random draws when the Wedderburn check fails (19 Nov 12:32);
 15. layer1_connections the connections of layer 1 with the encoding as an occurrence on each {x_i} for the encoded types
                       (PERLA: the term the code writes; added 19 Nov 10:35);
 16. presheaf_kernels  K_sigma(i, j) = Tr(rho_i|sigma rho_j|sigma), sigma = single qubits and the supports of the terms of M̄,
                       every size (19 Nov 12:32: overlap_kernel uses ||M_i^dag M_j||^2 for blocks over half the qubits);
 17. connectome_weights the readings of 9 Nov for any number of generators (multiplicity, and one C reading per generator).
Convention everywhere: qubit k = letter k of a Pauli string = axis k of state.reshape([2]*n) = bit n-1-k of the basis index
(harvest/pauli.py). KNOWN-ANSWER CHECKS: checks() below; tolerance 1e-9 (Charbel, 1 Nov 21:46) unless stated.
"""
from __future__ import annotations

import itertools
import json
import math
import pickle
import sqlite3
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import scipy.sparse.csgraph  # noqa: F401  (sp.csgraph.connected_components)
import scipy.sparse.linalg as spla

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]                                   # DALAS/
DATA = ROOT / "COURSEWORK" / "TME4" / "data_final"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "code"))                   # the harvest package: the pickles hold harvest.records objects

from layer0_build import qubit_states, bures_angle, fgw, intrinsic_cech, BETA          # noqa: E402  (unchanged)
from expA_circuits import pauli_mul, commutator as pauli_commutator, STEPS            # noqa: E402  (unchanged)
from layer1_build import pauli_sparse, commutator_norm, zhou_laplacian, _cluster       # noqa: E402  (unchanged)
from connectome_build import layer0_at_radius, sigma_knn                               # noqa: E402  (unchanged)

GAMMA = math.pi / 4          # encoding strength (docs/DATA_STRUCTURE.md §4.5, "gamma": 0.785398)
TOLERANCE = 1e-9
DENSE_MAX = 1024             # a non-commuting generator is diagonalised once up to 2^10 amplitudes, above that its
                             # exponential is applied directly (scipy expm_multiply): a stored 2^12 matrix is 268 MB
SCALE_ZERO = 1e-12          # a rescaling divisor below this is 0
ENCODED = ("GRAPH", "COVARIANCE", "DIAGONAL")            # types whose inputs are encoded, and get the X mixer (lift D2)
NO_PATH_FACTOR = 10.0        # qubits the wiring does not join (Vayer et al.'s FGW code, maxvaluemulti=10; 19 Nov 12:32)
CODE = {"I": 0, "X": 1, "Y": 2, "Z": 3}


# ================================================================ 1-2. data
def to_pauli(op, n: int) -> dict:
    """WHAT: the operator as a Pauli sum {string: real coefficient}.
    HOW: Pauli operators are copied (coefficients must be real); a matrix M becomes sum_{i<j, M_ij != 0} M_ij Z_i Z_j
    (one term per nonzero off-diagonal entry, docs/CONSTRUCTION.md §1.9; the diagonal is not lifted)."""
    if getattr(op, "pauli", None) is not None:
        out = {}
        for s, c in op.pauli.items():
            c = complex(c)
            if abs(c.imag) > 1e-12:
                raise ValueError(f"complex coefficient {c} on {s}")
            out[s] = c.real
        return out
    M = np.asarray(op.matrix, float)
    out = {}
    for i in range(n):
        for j in range(i + 1, n):
            if abs(M[i, j]) > 1e-14:
                w = ["I"] * n
                w[i] = w[j] = "Z"
                out["".join(w)] = float(M[i, j])
    return out


def chain_of(task_id: str):
    """WHAT: "periodic" or "open" for the spin chains (spin-generator sources), None otherwise."""
    if not task_id.startswith("spin-generator"):
        return None
    model = task_id.split(":")[1]
    return "periodic" if model.endswith("-periodic") else "open" if model.endswith("-open") else None


def load_problem(task_id: str) -> dict:
    """WHAT: one problem of data_final, everything the pipeline needs.
    HOW: its row of harvest.sqlite; instances.pkl, operators.pkl (operators and task_operator), split.json.
    RETURNS: type, n, group, chain, y, split, paulis (M(x) of every input, as Pauli sums), Mbar (M̄ as a Pauli sum),
    support (the Pauli strings of M̄'s support), states (QUANTUM only), energies (QUANTUM only)."""
    db = sqlite3.connect(DATA / "harvest.sqlite")
    try:
        row = db.execute("SELECT problem_type, n_qubits, group_id, problem_dir FROM task WHERE task_id = ?",
                         (task_id,)).fetchone()
    finally:
        db.close()
    if row is None:
        raise KeyError(task_id)
    ptype, n, group, pdir = row
    n = int(n)
    folder = DATA / pdir
    with open(folder / "instances.pkl", "rb") as f:
        instances = pickle.load(f)
    with open(folder / "operators.pkl", "rb") as f:
        ops = pickle.load(f)
    split = np.array(json.loads((folder / "split.json").read_text()))
    tbar = ops["task_operator"]
    Mbar = to_pauli(tbar, n)
    if getattr(tbar, "pauli", None) is not None:
        support = [s for s in Mbar if s in set(tbar.support)]                     # M̄'s order, support only
    else:
        support = [s for s in Mbar if tuple(i for i, ch in enumerate(s) if ch != "I") in set(map(tuple, tbar.support))]
    d = {"task_id": task_id, "type": ptype, "n": n, "group": group, "chain": chain_of(task_id),
         "y": np.array([inst.y for inst in instances], float), "split": split,
         "paulis": [to_pauli(op, n) for op in ops["operators"]], "Mbar": Mbar, "support": support}
    if ptype == "QUANTUM":
        d["states"] = np.array([np.asarray(inst.x["state"], complex) for inst in instances])
        d["energies"] = np.array([float(inst.x["energy"]) for inst in instances])
    if ptype == "COVARIANCE" and RESCALE_COVARIANCE:
        d["coef_scale"] = covariance_scale(d)
        c = d["coef_scale"]
        d["paulis"] = [{s: c * v for s, v in p.items()} for p in d["paulis"]]
        d["Mbar"] = {s: c * v for s, v in d["Mbar"].items()}
    return d


# 18 Dec 2026 (audit, Charbel's decision): the COVARIANCE coefficients are the entries of a precision matrix, unbounded
# (up to 32 on the stored problems), and e^{-i GAMMA M(x)} spread their phases over a median of 84 rad per input (up to
# 1 279): a bandwidth far too large, which makes the encoded state an erratic function of the input (Shaydulin & Wild,
# Phys. Rev. A 106, 042407, 2022; Canatar et al., TMLR 2023). Fixed rule: every coefficient of the problem is multiplied
# by one factor c, chosen on the TRAIN inputs only, so that the largest phase spread of a TRAIN input,
# GAMMA * (max - min of the diagonal of M(x)), equals pi; then no two basis states of a TRAIN input receive phases a
# full period apart, with a margin of a further half period for TEST inputs. GRAPH and DIAGONAL keep their coefficients:
# their spectra are integers, so their phases are periodic and no information is folded away. The scaling leaves
# kernel ridge unchanged (it standardises its inputs) and the generators unchanged (they come from M̄'s support).
RESCALE_COVARIANCE = True


def covariance_scale(d: dict) -> float:
    """WHAT: the factor c = pi / (GAMMA * max over TRAIN inputs of (max - min) of diag M(x)) (1 if that spread is 0)."""
    n = d["n"]
    Z = zsigns(n)
    spread = 0.0
    for i in np.flatnonzero(d["split"] == "TRAIN"):
        dg = diagonal_of(d["paulis"][i], n, Z)
        spread = max(spread, float(dg.max() - dg.min()))
    return math.pi / (GAMMA * spread) if spread > 0 else 1.0


# ================================================================ Pauli strings on state vectors
def zsigns(n: int) -> np.ndarray:
    """WHAT: (2^n, n) array of z_k(b) = +1 / -1 for qubit k in basis state b (qubit k = bit n-1-k)."""
    b = np.arange(2 ** n)
    return 1 - 2 * ((b[:, None] >> (n - 1 - np.arange(n))) & 1)


def pauli_action(s: str):
    """WHAT: (idx, ph) with (P psi)[c] = ph[c] * psi[idx[c]] for the Pauli string s.
    HOW: X|b> = |b^1>, Z|b> = (-1)^b|b>, Y|b> = i(-1)^b|b^1>; so P|b> = phase(b)|b ^ x> with x the X/Y bits and
    phase(b) = i^{#Y} (-1)^{popcount(b & z)}, z the Y/Z bits; hence (P psi)[c] = phase(c ^ x) psi[c ^ x]."""
    n = len(s)
    x = sum(1 << (n - 1 - k) for k, ch in enumerate(s) if ch in "XY")
    z = sum(1 << (n - 1 - k) for k, ch in enumerate(s) if ch in "YZ")
    ny = s.count("Y")
    c = np.arange(2 ** n)
    src = c ^ x
    par = np.zeros(2 ** n, dtype=np.int64)
    v = src & z
    while np.any(v):
        par ^= v & 1
        v = v >> 1
    ph = (1j ** ny) * (1 - 2 * par)
    return src, ph.astype(complex)


def commute(s: str, t: str) -> bool:
    """WHAT: whether two Pauli strings commute (an even number of positions with different non-identity letters)."""
    return sum(1 for a, b in zip(s, t) if a != "I" and b != "I" and a != b) % 2 == 0


def expectations(psi: np.ndarray, strings: list) -> np.ndarray:
    """WHAT: <P> for each string P and each column of psi (dim, B): array (len(strings), B), real."""
    out = np.empty((len(strings), psi.shape[1]))
    for r, s in enumerate(strings):
        idx, ph = pauli_action(s)
        out[r] = np.real(np.sum(np.conj(psi) * (ph[:, None] * psi[idx, :]), axis=0))
    return out


# ================================================================ 3. encoding
def diagonal_of(pauli: dict, n: int, Z: np.ndarray | None = None) -> np.ndarray:
    """WHAT: the diagonal of a Pauli sum made of I/Z letters only, as a vector of length 2^n."""
    Z = zsigns(n) if Z is None else Z
    out = np.zeros(2 ** n)
    for s, c in pauli.items():
        if set(s) - {"I", "Z"}:
            raise ValueError(f"{s} is not diagonal")
        cols = [k for k, ch in enumerate(s) if ch == "Z"]
        out += c * (np.prod(Z[:, cols], axis=1) if cols else 1.0)
    return out


def encode(d: dict, idx: np.ndarray) -> np.ndarray:
    """WHAT: the input states of the inputs idx, as columns of an array (2^n, len(idx)).
    QUANTUM: the stored ground states. Encoded types: e^{-i GAMMA M(x)} |+>^n = exp(-i GAMMA diag M(x)) / sqrt(2^n)."""
    n = d["n"]
    if d["type"] == "QUANTUM":
        return d["states"][idx].T.copy()
    Z = zsigns(n)
    cols = [np.exp(-1j * GAMMA * diagonal_of(d["paulis"][i], n, Z)) / math.sqrt(2 ** n) for i in idx]
    return np.array(cols).T


# ================================================================ 4-5. content and wiring
def term_type(s: str, chain) -> str:
    """WHAT: the type of a Pauli string. Spin chains: the pattern up to sliding along the chain (open: the string with its
    outer identities removed; periodic: the smallest of its cyclic rotations). Otherwise: the sorted non-identity letters."""
    if chain == "open":
        return s.strip("I")
    if chain == "periodic":
        return min(s[r:] + s[:r] for r in range(len(s)))
    return "".join(sorted(ch for ch in s if ch != "I"))


def support_of(s: str) -> list:
    return [k for k, ch in enumerate(s) if ch != "I"]


def term_vectors(paulis: list, n: int, chain, types: list | None = None) -> tuple:
    """WHAT: (V, types): V[i, k, t] = sum of the coefficients of the type-t terms of M(x_i) whose support contains qubit k.
    The identity string carries no type and acts on no qubit."""
    if types is None:
        seen = {}
        for pa in paulis:
            for s in pa:
                if set(s) != {"I"}:
                    seen.setdefault(term_type(s, chain), None)
        types = list(seen)
    pos = {t: j for j, t in enumerate(types)}
    V = np.zeros((len(paulis), n, len(types)))
    for i, pa in enumerate(paulis):
        for s, c in pa.items():
            if set(s) == {"I"}:
                continue
            j = pos[term_type(s, chain)]
            for k in support_of(s):
                V[i, k, j] += c
    return V, types


def content(d: dict, idx: np.ndarray, states: np.ndarray) -> dict:
    """WHAT: Bloch vectors (N, n, 3) and term vectors (N, n, T) of the inputs idx; states are the columns (2^n, N)."""
    n = d["n"]
    blochs = np.array([qubit_states(states[:, j], n) for j in range(states.shape[1])])
    V, types = term_vectors([d["paulis"][i] for i in idx], n, d["chain"])
    return {"blochs": blochs, "V": V, "types": types}


def content_scales(blochs: np.ndarray, V: np.ndarray, chunk: int = 256) -> tuple:
    """WHAT: (scale_B, scale_V): average Bures angle and average ||v - v'|| over all ordered pairs of qubits of the
    training inputs, self-pairs included (as layer0_build.content_scales, ESL §14.3.3), computed exactly in chunks."""
    R = blochs.reshape(-1, 3)
    W = V.reshape(len(R), -1)
    sB = sV = 0.0
    for a in range(0, len(R), chunk):
        sB += float(np.sum(bures_angle(R[a:a + chunk, None, :], R[None, :, :])))
        sV += float(np.sum(np.linalg.norm(W[a:a + chunk, None, :] - W[None, :, :], axis=-1)))
    return sB / len(R) ** 2, sV / len(R) ** 2


def content_cost(bA, vA, bB, vB, scales) -> np.ndarray:
    """WHAT: M(k, l) = BETA Bures(rho_k, rho_l)/scale_B + (1 - BETA) ||v_k - v_l||/scale_V between qubit k of input A and
    qubit l of input B. A part whose scale is 0 (below SCALE_ZERO: identical on every qubit of every training input, e.g.
    the local states of graph states, all maximally mixed) is 0 for every pair: dividing by rounding noise would amplify it."""
    sB, sV = scales
    out = np.zeros((len(bA), len(bB)))
    if sB > SCALE_ZERO:
        out += BETA * bures_angle(bA[:, None, :], bB[None, :, :]) / sB
    if sV > SCALE_ZERO:
        out += (1 - BETA) * np.linalg.norm(vA[:, None, :] - vB[None, :, :], axis=-1) / sV
    return out


def wiring_distance(pauli: dict, n: int) -> np.ndarray:
    """WHAT: steps between qubits k and l along the wiring of M(x) (k, l joined when a term acts on both).
    Pairs the wiring joins by no path: NO_PATH_FACTOR x the largest finite distance of this input, that distance taken
    as at least one step (Charbel, 19 Nov 12:11 and 12:32: Vayer et al.'s FGW code, github.com/tvayer/FGW,
    lib/graph.py, distance_matrix, changeInf=True, maxvaluemulti=10; an input with no joined pair gets 10).
    Connected wirings are unchanged. Any constant >= half the largest finite distance keeps the triangle inequality,
    so FGW with q = 1 stays a metric (Vayer et al.)."""
    adj = [set() for _ in range(n)]
    for s in pauli:
        sup = support_of(s)
        for a in sup:
            adj[a].update(b for b in sup if b != a)
    D = np.full((n, n), np.inf)
    for src in range(n):
        D[src, src] = 0.0
        frontier, dist = [src], 0
        seen = {src}
        while frontier:
            dist += 1
            nxt = []
            for v in frontier:
                for w in adj[v]:
                    if w not in seen:
                        seen.add(w)
                        D[src, w] = dist
                        nxt.append(w)
            frontier = nxt
    unjoined = ~np.isfinite(D)
    if unjoined.any():
        D[unjoined] = NO_PATH_FACTOR * max(float(D[~unjoined].max()), 1.0)
    return D


def optimal_radius(iv0, iv1) -> tuple:
    """WHAT: the optimal radius r* of layer 0 (Charbel, 8 Nov 18:31: the smallest radius of the longest finite interval
    of the barcode on which the homology does not change), with option A (Charbel, 19 Nov 12:11): the births of the
    vertices at radius 0 are not events, so the stretch before the first merge is never chosen, as the infinite tail
    after the last event is not (single-linkage dendrograms are cut in the largest gap between consecutive merges).
    HOW: events = distinct finite values among the deaths in dimension 0 and the births and deaths in dimension 1 (bars
    of length 0 are not part of a barcode, and gudhi does not report them); r* = left end of the longest gap.
    RETURNS (r*, end of the interval, its length, length of the next longest; 0.0 if there is none).
    connectome_build.optimal_radius (the 8 Nov rule, events including the births at 0) is left unchanged."""
    ev = sorted({float(d) for _, d in iv0 if math.isfinite(d)}
                | {float(v) for b, d in iv1 for v in (b, d) if math.isfinite(v)})
    if len(ev) < 2:
        raise ValueError(f"the barcode has {len(ev)} finite event(s) besides the births at 0: no finite interval")
    gaps = sorted(((ev[i + 1] - ev[i], ev[i], ev[i + 1]) for i in range(len(ev) - 1)), reverse=True)
    return gaps[0][1], gaps[0][2], gaps[0][0], (gaps[1][0] if len(gaps) > 1 else 0.0)


def radius_of(stree) -> tuple:
    """WHAT: optimal_radius from a computed gudhi simplex tree."""
    return optimal_radius(stree.persistence_intervals_in_dimension(0), stree.persistence_intervals_in_dimension(1))


def fgw_pair(c: dict, wir: list, i: int, j: int, scales: tuple) -> float:
    """WHAT: FGW (q = 1, alpha = 1/2, layer0_build.fgw unchanged) between training inputs i and j (positions in c)."""
    M = content_cost(c["blochs"][i], c["V"][i], c["blochs"][j], c["V"][j], scales)
    return fgw(M, wir[i], wir[j])


def distance_matrix(c: dict, wir: list, scales: tuple) -> np.ndarray:
    N = len(wir)
    D = np.zeros((N, N))
    for i in range(N):
        for j in range(i + 1, N):
            D[i, j] = D[j, i] = fgw_pair(c, wir, i, j, scales)
    return D


# ================================================================ 7. generators
def generators(d: dict) -> list:
    """WHAT: [(name, {string: 1.0})]: one generator per term type of M̄'s support, summed over every place it occurs,
    in the order the types first appear in M̄; then the X mixer on every site for the encoded types (lift D2).
    COVARIANCE (24 Nov 2026, Charbel's go at 20:37; LOG.md 23 Nov evening): the label has no relabelling symmetry, so
    under the rule of 2 Nov (each term summed over the task's symmetries) every term is its own orbit: one generator
    per term of the support, Z_iZ_j, then one per mixer term X_j, each with its own angle (the per-term form is the
    multi-angle QAOA, Herrman et al., Sci. Rep. 12, 6781, 2022). Names: letters and qubits, e.g. ZZ_0_3, X_5."""
    n, chain = d["n"], d["chain"]
    if d["type"] == "COVARIANCE":
        gens = []
        for s in d["support"]:
            if set(s) == {"I"}:
                continue
            gens.append(("".join(ch for ch in s if ch != "I") + "_" + "_".join(map(str, support_of(s))), {s: 1.0}))
        gens += [(f"X_{j}", {"".join("X" if k == j else "I" for k in range(n)): 1.0}) for j in range(n)]
        return gens
    groups = {}
    for s in d["support"]:
        if set(s) == {"I"}:
            continue
        groups.setdefault(term_type(s, chain), {})[s] = 1.0
    gens = [(t.strip("I") if chain else t, g) for t, g in groups.items()]
    if d["type"] in ENCODED:
        gens.append(("mixX", {"".join("X" if k == j else "I" for k in range(n)): 1.0 for j in range(n)}))
    return gens


# ================================================================ 8. circuit
class Gate:
    """One generator G = sum_s c_s P_s as an operator: e^{-i theta G} and G on arrays of columns (2^n, B)."""

    def __init__(self, pauli: dict, n: int):
        self.n, self.pauli = n, dict(pauli)
        self.strings = list(self.pauli)
        self.coef = np.array([self.pauli[s] for s in self.strings], float)
        self.m = len(self.strings)
        if all(set(s) <= {"I", "Z"} for s in self.strings):
            self.kind, self.diag = "diag", diagonal_of(self.pauli, n)
            return
        self.acts = [pauli_action(s) for s in self.strings]
        # fast form of each term: the qubits it flips (X or Y) and its phase vector, so that P psi = ph * flip(psi)
        self.flips = [tuple(k for k, ch in enumerate(s) if ch in "XY") for s in self.strings]
        self.phs = [ph[:, None] for _, ph in self.acts]
        if all(commute(a, b) for a, b in itertools.combinations(self.strings, 2)):
            self.kind = "commuting"
        elif 2 ** n <= DENSE_MAX:
            self.kind = "dense"
            self.w, self.V = np.linalg.eigh(pauli_sparse(self.pauli, n).toarray())
        else:                                   # no stored 2^n x 2^n matrix (memory): action of the exponential
            self.kind = "sparse"
            self.H = pauli_sparse(self.pauli, n)

    def apply(self, psi: np.ndarray, theta: float) -> np.ndarray:
        """e^{-i theta G} psi."""
        if self.kind == "diag":
            return np.exp(-1j * theta * self.diag)[:, None] * psi
        if self.kind == "commuting":
            psi = np.array(psi, dtype=complex)                      # a copy: the caller's array is never changed
            for c, axes, ph in zip(self.coef, self.flips, self.phs):
                tmp = self._flip(psi, axes)
                tmp *= ph * (-1j * math.sin(theta * c))
                psi *= math.cos(theta * c)
                psi += tmp
            return psi
        if self.kind == "sparse":
            return spla.expm_multiply(-1j * theta * self.H, psi)
        return self.V @ (np.exp(-1j * theta * self.w)[:, None] * (self.V.conj().T @ psi))

    def _flip(self, psi: np.ndarray, axes: tuple) -> np.ndarray:
        """psi with the bits of the given qubits flipped: (flip psi)[c] = psi[c ^ x] (a strided copy, no index gather)."""
        if not axes:
            return psi.copy()
        B = psi.shape[1]
        return np.flip(psi.reshape((2,) * self.n + (B,)), axis=axes).reshape(psi.shape)

    def matvec(self, psi: np.ndarray) -> np.ndarray:
        """G psi."""
        if self.kind == "diag":
            return self.diag[:, None] * psi
        out = np.zeros(psi.shape, dtype=complex)
        for c, axes, ph in zip(self.coef, self.flips, self.phs):
            tmp = self._flip(psi, axes)
            tmp *= ph * c
            out += tmp
        return out


class Circuit:
    """L rounds; round l applies e^{-i angles[l, a] G_a} for a = 0..k-1 in the generators' order (later gates on the left)."""

    def __init__(self, gens: list, n: int):
        self.names = [g[0] for g in gens]
        self.gates = [Gate(g[1], n) for g in gens]
        self.k, self.n = len(gens), n

    def run(self, psi: np.ndarray, angles: np.ndarray) -> np.ndarray:
        for row in angles:
            for g, th in zip(self.gates, row):
                psi = g.apply(psi, th)
        return psi

    def obs_apply(self, psi, w):
        """O psi with O = sum_a w_a G_a / m_a."""
        out = np.zeros_like(psi)
        for g, wa in zip(self.gates, w):
            if wa:
                out += (wa / g.m) * g.matvec(psi)
        return out

    def outputs(self, psi):
        """(k, B): <G_a>/m_a for every generator and column."""
        return np.array([np.real(np.sum(np.conj(psi) * g.matvec(psi), axis=0)) / g.m for g in self.gates])

    def loss_and_grad(self, psi0, y, angles, w):
        """L = mean (f - y)^2, f = sum_a w_a <G_a>/m_a; returns L, dL/dangles (L, k), dL/dw (k,), f.
        Adjoint method (Jones & Gacon 2020), as expA_circuits.loss_and_grad: lambda = r O phi with r = 2 (f - y)/N,
        propagated backwards; for a gate e^{-i alpha G}, dL/dalpha = 2 Im <lambda|G|phi> at that gate."""
        phi = self.run(psi0, angles)
        outs = self.outputs(phi)
        f = w @ outs
        N = len(y)
        r = 2.0 * (f - y) / N
        loss = float(np.mean((f - y) ** 2))
        lam = r[None, :] * self.obs_apply(phi, w)
        g_w = outs @ r
        grad = np.zeros_like(angles, dtype=float)
        for l in range(len(angles) - 1, -1, -1):
            for a in range(self.k - 1, -1, -1):
                g = self.gates[a]
                grad[l, a] = 2.0 * np.imag(np.sum(np.conj(lam) * g.matvec(phi)))
                phi = g.apply(phi, -angles[l, a])
                lam = g.apply(lam, -angles[l, a])
        return loss, grad, g_w, f


def observables(k: int) -> dict:
    """WHAT: experiment A's four kinds of observable for k generators: each generator alone, the equal combination, the
    trained combination (None: trainable weights)."""
    obs = {f"G{a}": np.eye(k)[a] for a in range(k)}
    obs["fixed"] = np.full(k, 1.0 / k)
    obs["trained"] = None
    return obs


# ================================================================ 9-10. depth
class Timeout(Exception):
    """Raised when a computation passes its deadline."""


def jacobian(circ: Circuit, psi0: np.ndarray, angles: np.ndarray, deadline: float = math.inf) -> tuple:
    """WHAT: (J, psi_out): J[:, p] = d psi_out / d angle_p for the gates in order (round by round), psi0 of shape (dim,).
    HOW: forward accumulation: after gate p the new column -i G_p psi is appended, and every later gate is applied to all
    columns already there (U_{>p} (-i G_p) U_{<=p} psi0)."""
    P = angles.size
    cols = np.zeros((psi0.shape[0], P), complex)
    psi = psi0.reshape(-1, 1).astype(complex)
    p = 0
    for row in angles:
        for g, th in zip(circ.gates, row):
            psi = g.apply(psi, th)
            if p:
                cols[:, :p] = g.apply(cols[:, :p], th)
            cols[:, p] = -1j * g.matvec(psi)[:, 0]
            p += 1
            if time.time() > deadline:
                raise Timeout
    return cols, psi[:, 0]


def qfim_rank(circ: Circuit, psi0: np.ndarray, L: int, rng, deadline: float = math.inf) -> int:
    """WHAT: rank of the QFIM F = 4 Re(J'^dag J') at random angles (uniform in [0, 2 pi)), J' = J minus its component
    along the output state; computed as the rank of the real matrix [Re J'; Im J'] (F = 4 R^T R), numpy's default
    tolerance."""
    J, out = jacobian(circ, psi0, rng.uniform(0, 2 * math.pi, size=(L, circ.k)), deadline)
    J = J - np.outer(out, out.conj() @ J)
    return int(np.linalg.matrix_rank(np.vstack([J.real, J.imag])))


def qfim_saturation(circ: Circuit, psi0: np.ndarray, rng, deadline: float = math.inf, bound: int | None = None) -> dict:
    """WHAT: the saturated QFIM rank of one input state: L = 1, 2, 4, ... until the rank reaches the bound (dim g, or
    2 d - 2 with d the Krylov dimension: the orbit lies in that subspace) or two doublings in a row add no rank.
    RETURNS rank, L (the smallest depth seen with that rank), finished (False if the deadline came first), how."""
    L, r, still = 1, qfim_rank(circ, psi0, 1, rng), 0
    best_L = 1
    while time.time() < deadline:
        if bound is not None and r >= bound:
            return {"rank": r, "L": best_L, "finished": True, "how": "bound reached"}
        L *= 2
        try:
            r2 = qfim_rank(circ, psi0, L, rng, deadline)
        except Timeout:
            break
        if r2 > r:
            r, best_L, still = r2, L, 0
        else:
            still += 1
            if still == 2:
                return {"rank": r, "L": best_L, "finished": True, "how": "two doublings without growth"}
    return {"rank": r, "L": best_L, "finished": False, "how": "deadline"}


def depths_from_rank(R: int, k: int) -> dict:
    """WHAT: below, at, above the threshold L* = ceil(R / k) (k parameters per round), half and double as in experiment A."""
    L = max(1, math.ceil(R / k))
    return {"below": max(1, math.ceil(L / 2)), "at": L, "above": 2 * L}


def krylov_dim(circ: Circuit, psis: np.ndarray, deadline: float = math.inf, tol: float = 1e-10) -> dict:
    """WHAT: dimension of span{G_{a1} ... G_{am} psi} over all words in the generators and all given states (columns),
    i.e. the smallest subspace holding the states and invariant under the generators. Gram-Schmidt, twice per vector."""
    Q = np.zeros((psis.shape[0], 0), complex)

    def add(vs):
        nonlocal Q
        kept = []
        for v in vs.T:
            if time.time() > deadline:
                raise Timeout
            for _ in range(2):
                v = v - Q @ (Q.conj().T @ v)
            nv = np.linalg.norm(v)
            if nv > tol:
                v = v / nv
                Q = np.hstack([Q, v[:, None]])
                kept.append(v)
        return np.array(kept).T if kept else np.zeros((psis.shape[0], 0), complex)

    try:
        frontier = add(psis)
        while frontier.shape[1]:
            frontier = add(np.hstack([g.matvec(frontier) for g in circ.gates]))
    except Timeout:
        return {"dim": Q.shape[1], "finished": False}
    return {"dim": Q.shape[1], "finished": True}


# ================================================================ 11-12. Lie algebra and purities
def to_codes(s: str) -> tuple:
    return tuple(CODE[ch] for ch in s)


def lie_basis(gens: list, deadline: float = math.inf, cap: int = 20000) -> dict:
    """WHAT: an orthonormal basis (in Pauli-string coordinates) of the real Lie algebra spanned by the generators and their
    nested commutators; the algorithm of expA_circuits.lie_closure, returning the basis, stopped at the deadline or cap."""
    basis = []

    def add(v):
        v = dict(v)
        for b in basis:
            dd = sum(v.get(key, 0.0) * x for key, x in b.items())
            if dd:
                for key, x in b.items():
                    v[key] = v.get(key, 0.0) - dd * x
        nrm = math.sqrt(sum(x * x for x in v.values()))
        if nrm > 1e-9:
            basis.append({key: x / nrm for key, x in v.items() if abs(x / nrm) > 1e-13})

    for _, g in gens:
        add({to_codes(s): c for s, c in g.items()})
    i = 0
    while i < len(basis):
        if time.time() > deadline or len(basis) > cap:
            return {"basis": None, "dim": len(basis), "finished": False}
        for j in range(i):
            cm = pauli_commutator(basis[i], basis[j])
            if cm:
                add(cm)
            if time.time() > deadline:
                return {"basis": None, "dim": len(basis), "finished": False}
        i += 1
    return {"basis": basis, "dim": len(basis), "finished": True}


def purities(basis: list, n: int, psis: np.ndarray, obs_paulis: list) -> dict:
    """WHAT: g-purities (Ragone et al. 2024): with B_j = sum_P c_jP P / sqrt(2^n) (Hilbert-Schmidt orthonormal),
    P(rho) = sum_j (sum_P c_jP <P>)^2 / 2^n for each state column, P(O) = 2^n sum_j (sum_P c_jP o_P)^2 for each O."""
    strings = sorted({key for b in basis for key in b})
    names = ["".join("IXYZ"[c] for c in key) for key in strings]
    pos = {key: r for r, key in enumerate(strings)}
    C = np.zeros((len(basis), len(strings)))
    for j, b in enumerate(basis):
        for key, x in b.items():
            C[j, pos[key]] = x
    E = expectations(psis, names)
    p_states = np.sum((C @ E) ** 2, axis=0) / 2 ** n
    p_obs = []
    for O in obs_paulis:
        o = np.zeros(len(strings))
        for s, c in O.items():
            key = to_codes(s)
            if key in pos:
                o[pos[key]] = c
        p_obs.append(float(2 ** n * np.sum((C @ o) ** 2)))
    return {"states": p_states, "observables": np.array(p_obs)}


def observable_pauli(gens: list, w) -> dict:
    """WHAT: O = sum_a w_a G_a / m_a as a Pauli sum."""
    O = defaultdict(float)
    for (_, g), wa in zip(gens, w):
        for s, c in g.items():
            O[s] += wa * c / len(g)
    return dict(O)


# ================================================================ 13-15. layer 1
def action_C(d: dict, idx: np.ndarray, gens: list) -> np.ndarray:
    """WHAT: (N, k) array C[i, a] = ||[G_a, M(x_i)]|| (layer1_build.commutator_norm, unchanged)."""
    n = d["n"]
    G = [pauli_sparse(g, n) for _, g in gens]
    out = np.zeros((len(idx), len(gens)))
    for r, i in enumerate(idx):
        M = pauli_sparse(d["paulis"][i], n)
        for a, (_, g) in enumerate(gens):
            if all(commute(s, t) for s in g for t in d["paulis"][i]):
                out[r, a] = 0.0                                  # [G, M] = 0 exactly (eigsh cannot start from 0)
            else:
                out[r, a] = commutator_norm(G[a], M)
    return out


CLUSTER_REL = 1e-10     # eigenvalues of the random element closer than this x its largest |eigenvalue| are one eigenspace
                        # (19 Nov 12:32: was 1e-8, which glued eigenvalues of different blocks on J1J2-open n=12; LAPACK's
                        # error on the eigenvalues of a Hermitian matrix is about machine precision x its norm, LAPACK
                        # Users' Guide sec. 4.7, so 1e-10 stays far above it)
COMMUTANT_DRAWS = 5     # new random elements tried when the Wedderburn check fails (19 Nov 12:32)


def commutant_sbd_g(gens: list, n: int, rng) -> dict:
    """WHAT: layer1_build.commutant_sbd (Moudgalya & Motrunich 2023, Sec. III) for any list of generators.
    B = the generators, i[G_a, G_b] and {G_a, G_b} for a < b (elements of the algebra; the caveat for free fermions).
    CHECK: by Wedderburn's structure theorem the algebra is a direct sum of blocks M_d (x) I_m, so inside one block every
    eigenspace of a random element has the same dimension m; a block that breaks this means two eigenvalues of different
    blocks fell within the tolerance (seen on J1J2-open n=12, seeds 1 and 2; seed 3 passed with 8 blocks). Then a new
    random element is drawn, up to COMMUTANT_DRAWS; RETURNS also "draws" (how many were needed)."""
    G = [pauli_sparse(g, n) for _, g in gens]
    B = list(G)
    for a, b in itertools.combinations(range(len(G)), 2):
        B += [1j * (G[a] @ G[b] - G[b] @ G[a]), G[a] @ G[b] + G[b] @ G[a]]
    last = None
    for draw in range(1, COMMUTANT_DRAWS + 1):
        try:
            out = _sbd_once(B, rng)
            out["draws"] = draw
            return out
        except RuntimeError as e:
            last = e
    raise RuntimeError(f"Wedderburn check failed on {COMMUTANT_DRAWS} draws: {last}")


def _sbd_once(B: list, rng) -> dict:
    """WHAT: one random draw of commutant_sbd_g."""
    c1, c2 = rng.normal(size=len(B)), rng.normal(size=len(B))
    H1 = sum(c * b for c, b in zip(c1, B)).toarray()
    H2 = sum(c * b for c, b in zip(c2, B)).tocsr()
    w, V = np.linalg.eigh(H1)
    del H1
    scale = max(1.0, float(np.max(np.abs(w))))
    groups = _cluster(w, CLUSTER_REL * scale)
    for gr in groups:
        if len(gr) > 1:
            Zr = rng.normal(size=(len(gr), len(gr))) + 1j * rng.normal(size=(len(gr), len(gr)))
            Q, _ = np.linalg.qr(Zr)
            V[:, gr] = V[:, gr] @ Q
    H2p = V.conj().T @ (H2 @ V)
    del V
    tol = 1e-8 * max(1.0, float(np.linalg.norm(H2p)))
    label = np.empty(len(w), dtype=int)
    for k, gr in enumerate(groups):
        label[gr] = k
    ind = sp.csr_matrix((np.ones(len(w)), (np.arange(len(w)), label)), shape=(len(w), len(groups)))
    S = np.asarray(ind.T @ ((np.abs(H2p) ** 2) @ ind))
    del H2p
    n_comp, comp_of = sp.csgraph.connected_components(sp.csr_matrix(S > tol ** 2), directed=False)
    blocks = []
    for c in range(n_comp):
        members = np.flatnonzero(comp_of == c)
        ds = {len(groups[k]) for k in members}
        if len(ds) != 1:
            raise RuntimeError(f"eigenspaces of one block have different degeneracies {ds}")
        blocks.append((len(members), ds.pop()))
    return {"dim_C": sum(dd * dd for _, dd in blocks), "dim_A": sum(D * D for D, _ in blocks),
            "n_blocks": len(blocks), "sum_Dd": sum(D * dd for D, dd in blocks)}


def layer1_connections(N: int, L: int, gens: list, encoded: bool, C: np.ndarray, obs_label: str) -> list:
    """WHAT: the connections of R (PERLA_continued, vertex-set rule), counted from the schedule as layer1_build.build_R:
    one connection {x_i} per input with the generators' occurrences (L per generator per iteration, STEPS iterations) and,
    for the encoded types, the encoding e^{-i gamma M(x_i)} once per iteration; its qualities C_a(x_i); one connection on
    all inputs for the loss and the update (STEPS each), the loss's type carrying the observable."""
    conns = []
    for i in range(N):
        types = {name: L * STEPS for name, _ in gens}
        if encoded:
            types["encode: exp(-i gamma M(x))"] = STEPS
        conns.append({"vertices": (i,), "multiplicity": sum(types.values()), "types": types,
                      **{f"C_{name}": C[i, a] for a, (name, _) in enumerate(gens)}})
    conns.append({"vertices": tuple(range(N)), "multiplicity": 2 * STEPS,
                  "types": {f"loss: mean (<O_{obs_label}> - y)^2": STEPS, "update: Adam, rate 0.001": STEPS}})
    return conns


def zhou_laplacian_sparse(N: int, conns: list, weights: np.ndarray) -> np.ndarray:
    """WHAT: the same matrix as layer1_build.zhou_laplacian, I - Dv^-1/2 H W De^-1 H^T Dv^-1/2, with the incidence matrix H
    stored sparse (one column per hyperedge, |e| nonzeros) instead of dense: a problem with 874 inputs and 96 million
    layer-0 triangles needed 627 GB dense (23 Nov 2026, TS-archive LSST class 65). Known answer: equal to zhou_laplacian
    on random weighted hypergraphs (dataset_run.py checks)."""
    import itertools
    import scipy.sparse as sp
    sizes = np.fromiter((len(c["vertices"]) for c in conns), dtype=np.int64, count=len(conns))
    indptr = np.concatenate([[0], np.cumsum(sizes)])
    idx = np.fromiter(itertools.chain.from_iterable(c["vertices"] for c in conns), dtype=np.int64, count=int(indptr[-1]))
    H = sp.csc_matrix((np.ones(len(idx)), idx, indptr), shape=(N, len(conns)))
    w = np.asarray(weights, float)
    dv = H @ w
    A = (H @ sp.diags(w / sizes) @ H.T).toarray()
    s = 1.0 / np.sqrt(dv)
    return np.eye(N) - s[:, None] * A * s[None, :]


def connectome_weights(D: np.ndarray, l0: dict, conns1: list, gens: list) -> tuple:
    """WHAT: the Connectome's connections (layer 0 edges and triangles at r*, then layer 1) and its readings (9 Nov), for
    any number of generators: multiplicity (layer 0: 1); one C reading per generator (layer 0: exp(-d^2/sigma^2), von
    Luxburg 2007; layer 1: C_a on {x_i}, the median of C_a on the loss connection); each layer divided by its own median.
    A reading whose layer-1 median is 0 (the generator commutes with every M(x)) is left out (weights must be positive)."""
    sigma = sigma_knn(D)
    e_list, t_list = sorted(l0["edges"]), sorted(l0["triangles"])
    conns = [{"vertices": e} for e in e_list] + [{"vertices": t} for t in t_list] + conns1
    gauss = np.array([math.exp(-D[a, b] ** 2 / sigma ** 2) for a, b in e_list]
                     + [math.exp(-l0["triangles"][t] ** 2 / sigma ** 2) for t in t_list])
    n0 = len(e_list) + len(t_list)
    single = conns1[:-1]
    readings = {"multiplicity": (np.ones(n0), np.array([c["multiplicity"] for c in conns1], float))}
    for name, _ in gens:
        ca = np.array([c[f"C_{name}"] for c in single])
        readings[f"C_{name}"] = (gauss, np.append(ca, np.median(ca)))
    weights, skipped = {}, []
    for key, (w0, w1) in readings.items():
        m0 = np.median(w0) if len(w0) else 1.0
        m1 = np.median(w1)
        if m1 <= 0 or (len(w0) and m0 <= 0):
            skipped.append(key)
            continue
        weights[key] = np.concatenate([w0 / m0, w1 / m1])
    return conns, weights, skipped


# ================================================================ 16. presheaf
def reduced_states(psi: np.ndarray, n: int, sigma: tuple) -> np.ndarray:
    """WHAT: (B, 2^|sigma|, 2^|sigma|) density matrices of the qubits sigma for each column of psi (2^n, B).
    HOW: qubit k = axis k of reshape([2]*n); sigma's axes moved to the front, the rest traced out."""
    B = psi.shape[1]
    x = psi.T.reshape((B,) + (2,) * n)
    axes = [1 + k for k in sigma]
    rest = [a for a in range(1, n + 1) if a not in axes]
    x = np.transpose(x, [0] + axes + rest).reshape(B, 2 ** len(sigma), -1)
    return np.einsum("iar,ibr->iab", x, np.conj(x))


def overlap_kernel(psi: np.ndarray, n: int, sigma: tuple) -> np.ndarray:
    """WHAT: K(i, j) = Tr(rho_i|sigma rho_j|sigma) for the columns of psi (2^n, B), rho|sigma the reduced state on sigma.
    HOW: write psi_i as a matrix M_i (2^|sigma| x 2^(n-|sigma|)), sigma's qubits as rows; rho_i|sigma = M_i M_i^dag, so
    Tr(rho_i rho_j) = ||M_i^dag M_j||_F^2. When |sigma| <= n/2 the reduced states are formed (4^|sigma| entries each);
    otherwise the products M_i^dag M_j (4^(n-|sigma|) entries) are used, one row of K at a time, so a block of every
    qubit costs |<psi_i|psi_j>|^2 (19 Nov 12:32: the presheaf in complete form, every block of M̄'s terms)."""
    Bn = psi.shape[1]
    s = len(sigma)
    if s <= n - s:
        R = reduced_states(psi, n, sigma).reshape(Bn, -1)
        return np.real(R @ np.conj(R).T)
    x = psi.T.reshape((Bn,) + (2,) * n)
    axes = [1 + q for q in sigma]
    rest = [a for a in range(1, n + 1) if a not in axes]
    M = np.transpose(x, [0] + axes + rest).reshape(Bn, 2 ** s, 2 ** (n - s))
    K = np.empty((Bn, Bn))
    for i in range(Bn):
        T = np.einsum("ab,jac->jbc", np.conj(M[i]), M)          # M_i^dag M_j for every j
        K[i] = np.sum(np.abs(T) ** 2, axis=(1, 2))
    return K


def sigmas(d: dict) -> dict:
    """WHAT: the single qubits, and the supports of the terms of M̄ with 2 or more qubits as blocks: the generalisation
    of "the supports of the ZZ terms that wire the circuit" (17 Nov 10:22); every block, whatever its size (19 Nov 12:32)."""
    blocks = sorted({tuple(support_of(s)) for s in d["support"] if len(support_of(s)) >= 2})
    return {"single": [(k,) for k in range(d["n"])], "block": blocks}


def presheaf_kernels(psi_out: np.ndarray, d: dict) -> dict:
    """WHAT: for each kind of sigma, the mean over the sigmas of K_sigma(i, j) = Tr(rho_i|sigma rho_j|sigma)."""
    res = {}
    for kind, sig in sigmas(d).items():
        if not sig:
            continue
        acc = None
        for s in sig:
            K = overlap_kernel(psi_out, d["n"], s)
            acc = K if acc is None else acc + K
        res[kind] = acc / len(sig)
    return res


# ================================================================ checks
def problem_id(pattern: str) -> str:
    db = sqlite3.connect(DATA / "harvest.sqlite")
    try:
        return db.execute("SELECT task_id FROM task WHERE task_id LIKE ? ORDER BY task_id", (pattern,)).fetchone()[0]
    finally:
        db.close()


def checks(log=print, long: bool = False) -> list:
    """The known-answer checks of the plan of 19 Nov. Returns a list of {check, worst, pass}; raises nothing.
    long=True adds the commutant of J1J2-open n=12 (a few minutes)."""
    import layer0_build as L0
    import expA_circuits as E
    import layer1_build as L1
    from scipy.linalg import expm
    res = []
    rng = np.random.default_rng(20261119)

    def add(name, worst, ok=None):
        ok = (worst <= TOLERANCE) if ok is None else ok
        res.append({"check": name, "worst": float(worst), "pass": bool(ok)})
        log(f"{'PASS' if ok else 'FAIL'}  {name}  (worst {worst:.2e})")

    # -- data convention: <psi|M(x)|psi> = stored energy, on a chain without mirror symmetry (disordered couplings)
    d = load_problem("spin-generator-2:DISORDERED-open:n=6:H:near")
    worst = 0.0
    for i in range(20):
        M = pauli_sparse(d["paulis"][i], d["n"])
        psi = d["states"][i]
        worst = max(worst, abs(np.real(np.vdot(psi, M @ psi)) - d["energies"][i]))
    add("convention: <psi|M(x)|psi> = stored energy (DISORDERED-open n=6, 20 inputs)", worst)

    # -- Pauli action against the sparse matrices of the harvest convention
    worst = 0.0
    for s in ("XIZY", "YYZI", "IZXX", "ZIIY"):
        v = rng.normal(size=16) + 1j * rng.normal(size=16)
        idx, ph = pauli_action(s)
        worst = max(worst, np.max(np.abs(ph * v[idx] - pauli_sparse({s: 1.0}, 4) @ v)))
    add("Pauli action = Kronecker matrix (4 strings, n=4)", worst)

    # -- encoding: <X_k> = prod_j cos(2 gamma c_kj) for ZZ-only Pauli sums (GRAPH and COVARIANCE)
    for pid in ("real-networks:collins_yeast:n=8:perfect_matching", "MOABB:BNCI2014_001:n=4:subject 1 session 0train"):
        d = load_problem(pid)
        idx = np.arange(10)
        st = encode(d, idx)
        worst = 0.0
        for j, i in enumerate(idx):
            bl = qubit_states(st[:, j], d["n"])
            for k in range(d["n"]):
                prod = 1.0
                for s, c in d["paulis"][i].items():
                    if k in support_of(s):
                        prod *= math.cos(2 * GAMMA * c)
                worst = max(worst, abs(bl[k, 0] - prod), abs(bl[k, 1]), abs(bl[k, 2]))
        add(f"encoding: <X_k> = prod cos(2 gamma c), <Y> = <Z> = 0 ({d['type']}, 10 inputs)", worst)
    # -- lift: one term per nonzero off-diagonal entry, coefficient = entry
    import pickle as _p
    folder = DATA / "problems" / "real-networks_collins_yeast_n=8_perfect_matching"
    ops = _p.load(open(folder / "operators.pkl", "rb"))["operators"]
    worst, ok = 0.0, True
    for op in ops[:20]:
        pa = to_pauli(op, 8)
        nz = [(i, j) for i in range(8) for j in range(i + 1, 8) if abs(op.matrix[i, j]) > 1e-14]
        ok &= len(pa) == len(nz)
        for i, j in nz:
            s = "".join("Z" if q in (i, j) else "I" for q in range(8))
            worst = max(worst, abs(pa[s] - op.matrix[i, j]))
    add("lift: one ZZ term per nonzero off-diagonal entry, coefficient = entry (GRAPH, 20 inputs)", worst, ok and worst <= TOLERANCE)
    # -- encoding of a DIAGONAL input = dense matrix exponential
    d = load_problem("sat-generator-2:2-SAT:n=4:satisfiable")
    st = encode(d, np.arange(5))
    worst = 0.0
    for j in range(5):
        H = pauli_sparse(d["paulis"][j], 4).toarray()
        ref = expm(-1j * GAMMA * H) @ np.full(16, 0.25)
        worst = max(worst, np.max(np.abs(st[:, j] - ref)))
    add("encoding: DIAGONAL = expm(-i gamma M) |+> (n=4, 5 inputs)", worst)

    # -- periodic TFIM n=4: content, wiring, FGW closed form, generators, circuit, Lie algebra, C ratio, commutant
    d = load_problem("spin-generator-2:TFIM-periodic:n=4:h:far")
    n = d["n"]
    tr = np.flatnonzero(d["split"] == "TRAIN")
    st = encode(d, tr)
    c = content(d, tr, st)
    h = -c["V"][:, 0, c["types"].index(term_type("XIII", "periodic"))]
    sB_old, sh_old = L0.content_scales(list(c["blochs"]), h)
    scales = content_scales(c["blochs"], c["V"])
    add("content scales = experiment A's (periodic TFIM n=4)", max(abs(scales[0] - sB_old), abs(scales[1] - sh_old)))
    worst = 0.0
    for i, j in [(0, 1), (3, 50), (10, 111), (60, 61)]:
        new = content_cost(c["blochs"][i], c["V"][i], c["blochs"][j], c["V"][j], scales)
        old = L0.content_cost(c["blochs"][i], h[i], c["blochs"][j], h[j], (sB_old, sh_old))
        worst = max(worst, float(np.max(np.abs(new - old))))
    add("content cost = experiment A's (periodic TFIM n=4, 4 pairs)", worst)
    wir = [wiring_distance(d["paulis"][i], n) for i in tr]
    add("wiring distance = ring steps (periodic TFIM n=4)", max(float(np.max(np.abs(w - L0.structure_matrix(n)))) for w in wir))
    D = distance_matrix(c, wir, scales)
    cf = L0.closed_form_matrix({"blochs": c["blochs"], "scales": (sB_old, sh_old), "h": h})
    add("FGW = closed form on every pair (periodic TFIM n=4)", float(np.max(np.abs(D - cf))))
    gens = generators(d)
    want = E.tfim_generators(n)
    got = [{to_codes(s): v for s, v in g.items()} for _, g in gens]
    add("generators = experiment A's sum ZZ (ring), sum X, in that order", 0.0, got == want)
    circ = Circuit(gens, n)
    full = E.FullSpace(n)
    y = d["y"][tr][:20]
    ang = rng.uniform(0, 2 * math.pi, size=(3, 2))
    ab = rng.uniform(-1, 1, size=2)
    A = E.loss_and_grad(full.embed(d["states"][tr][:20]), y, ang, ab, full)
    B = circ.loss_and_grad(st[:, :20], y, ang, np.array([ab[1], ab[0]]))
    worst = max(abs(A[0] - B[0]), float(np.max(np.abs(A[1] - B[1]))), float(np.max(np.abs(A[2] - B[2][::-1]))),
                float(np.max(np.abs(A[3] - B[3]))))
    add("loss, gradients, outputs = expA_circuits (periodic TFIM n=4, 3 rounds)", worst)
    for nn in (4, 6):
        dd = load_problem(f"spin-generator-2:TFIM-periodic:n={nn}:h:far")
        lb = lie_basis(generators(dd))
        add(f"dim g = expA_circuits.dla_dimension (n={nn}: {lb['dim']})", float(abs(lb["dim"] - E.dla_dimension(nn))))
        cm = commutant_sbd_g(generators(dd), nn, np.random.default_rng(1))
        old = L1.commutant_sbd(nn, np.random.default_rng(1))
        add(f"commutant = layer1_build.commutant_sbd (n={nn}: {cm['dim_C']})", float(abs(cm["dim_C"] - old["dim_C"])),
            cm["dim_C"] == old["dim_C"] and cm["sum_Dd"] == 2 ** nn)
    C = action_C(d, tr[:10], gens)
    add("C_ZZ / C_X = h (periodic TFIM n=4, 10 inputs)", float(np.max(np.abs(C[:, 0] / C[:, 1] - h[:10]))))
    lb = lie_basis(gens)
    add("QFIM rank <= dim g at L = 2 dim g (periodic TFIM n=4)", 0.0,
        qfim_rank(circ, st[:, 0], 2 * lb["dim"], rng) <= lb["dim"])

    # -- gradient against central finite differences, a non-commuting generator (dense path) and a trained observable
    gens_x = [("XZ", {"XZII": 1.0, "IXZI": 1.0, "IIXZ": 1.0}), ("Y", {"YIII": 1.0, "IYII": 1.0, "IIYI": 1.0, "IIIY": 1.0})]
    cx = Circuit(gens_x, 4)
    add("a generator with anticommuting terms takes the dense path", 0.0, cx.gates[0].kind == "dense")
    psi = rng.normal(size=(16, 6)) + 1j * rng.normal(size=(16, 6))
    psi /= np.linalg.norm(psi, axis=0)
    yy = rng.choice([-1.0, 1.0], size=6)
    ang = rng.uniform(0, 2 * math.pi, size=(2, 2))
    w = rng.uniform(-1, 1, size=2)
    _, g, gw, _ = cx.loss_and_grad(psi, yy, ang, w)
    hstep, worst = 1e-5, 0.0
    for ij in np.ndindex(ang.shape):
        e = np.zeros_like(ang); e[ij] = hstep
        fd = (cx.loss_and_grad(psi, yy, ang + e, w)[0] - cx.loss_and_grad(psi, yy, ang - e, w)[0]) / (2 * hstep)
        worst = max(worst, abs(fd - g[ij]))
    for a in range(2):
        e = np.zeros(2); e[a] = hstep
        fd = (cx.loss_and_grad(psi, yy, ang, w + e)[0] - cx.loss_and_grad(psi, yy, ang, w - e)[0]) / (2 * hstep)
        worst = max(worst, abs(fd - gw[a]))
    add("adjoint gradient = central finite differences (tolerance 1e-6)", worst, worst <= 1e-6)
    worst = 0.0
    for gi, (_, g) in enumerate(gens_x):
        H = pauli_sparse(g, 4).toarray()
        th = 0.37
        worst = max(worst, float(np.max(np.abs(cx.gates[gi].apply(psi, th) - expm(-1j * th * H) @ psi))))
    gc = Gate({"XXII": 0.7, "IIZZ": -0.3, "YYII": 1.1}, 4)
    worst = max(worst, float(np.max(np.abs(gc.apply(psi, 0.81) - expm(-0.81j * pauli_sparse(gc.pauli, 4).toarray()) @ psi))))
    gs = Gate(gens_x[0][1], 4)
    gs.kind, gs.H = "sparse", pauli_sparse(gs.pauli, 4)
    worst = max(worst, float(np.max(np.abs(gs.apply(psi, 0.53) - cx.gates[0].apply(psi, 0.53)))))
    add("gates = dense matrix exponential (dense, sparse and commuting paths, n=4)", worst)

    # -- QFIM of one gate = 4 Var(G) (Braunstein & Caves 1994)
    g1 = Circuit([("X", {"XIII": 1.0, "IXII": 1.0, "IZZI": 1.0})], 4)
    p0 = psi[:, 0]
    J, out = jacobian(g1, p0, np.array([[0.4]]))
    Jp = J - np.outer(out, out.conj() @ J)
    F = 4 * np.real(Jp.conj().T @ Jp)[0, 0]
    Gv = g1.gates[0].matvec(out.reshape(-1, 1))[:, 0]
    var = np.real(np.vdot(Gv, Gv)) - np.real(np.vdot(out, Gv)) ** 2
    add("QFIM of one gate = 4 Var(G)", abs(F - 4 * var))

    # -- Krylov: |0000> under sum X spans the n+1 symmetric states
    e0 = np.zeros((16, 1), complex); e0[0, 0] = 1
    kd = krylov_dim(Circuit([("X", {"XIII": 1.0, "IXII": 1.0, "IIXI": 1.0, "IIIX": 1.0})], 4), e0)
    add("Krylov dimension of |0000> under sum X = 5", float(abs(kd["dim"] - 5)))

    # -- purities: g = su(4) gives P(rho) = Tr rho^2 - 1/4; a generator has P(G) = Tr G^2
    g4 = [("a", {"XI": 1.0}), ("b", {"ZI": 1.0}), ("c", {"IX": 1.0}), ("d", {"IZ": 1.0}), ("e", {"ZZ": 1.0})]
    lb4 = lie_basis(g4)
    v = rng.normal(size=(4, 3)) + 1j * rng.normal(size=(4, 3))
    v /= np.linalg.norm(v, axis=0)
    pu = purities(lb4["basis"], 2, v, [{"XI": 1.0}, {"XX": 0.5, "ZY": -0.2}])
    worst = max(float(np.max(np.abs(pu["states"] - 0.75))), abs(pu["observables"][0] - 4.0),
                abs(pu["observables"][1] - 4 * (0.25 + 0.04)))
    add(f"purities: su(4) (dim {lb4['dim']}) gives P(psi) = 3/4 and P(O) = Tr O^2", worst, lb4["dim"] == 15 and worst <= TOLERANCE)
    pt = purities(lb["basis"], n, st[:, :3], [g for _, g in gens])
    add("purity of each generator = Tr G^2 = 2^n m (periodic TFIM n=4)",
        float(np.max(np.abs(pt["observables"] - 2 ** n * np.array([len(g) for _, g in gens])))))

    # -- presheaf: sigma = all qubits gives |<psi_i|psi_j>|^2; one qubit gives (1 + r_i.r_j)/2
    out = circ.run(st[:, :8], rng.uniform(0, 2 * math.pi, size=(2, 2)))
    K = np.real((lambda R: R @ np.conj(R).T)(reduced_states(out, n, tuple(range(n))).reshape(8, -1)))
    worst = float(np.max(np.abs(K - np.abs(out.conj().T @ out) ** 2)))
    bl = np.array([qubit_states(out[:, j], n) for j in range(8)])
    R1 = reduced_states(out, n, (2,)).reshape(8, -1)
    worst = max(worst, float(np.max(np.abs(np.real(R1 @ np.conj(R1).T) - (1 + bl[:, 2] @ bl[:, 2].T) / 2))))
    add("presheaf: all qubits = |<psi_i|psi_j>|^2, one qubit = (1 + r_i.r_j)/2", worst)

    # -- open chains: the generator rule gives the HVA of Larocca et al. 2023 (Fig. 7a): sum X and the n-1 bonds
    d = load_problem("spin-generator-2:TFIM-open:n=6:h:far")
    gens_o = generators(d)
    zz = {"".join("Z" if q in (i, i + 1) else "I" for q in range(6)) for i in range(5)}
    xs = {"".join("X" if q == i else "I" for q in range(6)) for i in range(6)}
    add("open chain: generators = sum over the n-1 bonds of ZZ, and sum X (HVA)", 0.0,
        len(gens_o) == 2 and set(gens_o[0][1]) == zz and set(gens_o[1][1]) == xs)
    # -- 24 Nov: COVARIANCE generators, one per term (the label has no symmetry); other types unchanged
    from check_equivariance import automorphisms
    fake = {"n": 3, "chain": None, "support": ["ZZI", "IZZ"]}
    gc = generators(dict(fake, type="COVARIANCE"))
    gg = generators(dict(fake, type="GRAPH"))
    want_c = [("ZZ_0_1", {"ZZI": 1.0}), ("ZZ_1_2", {"IZZ": 1.0}), ("X_0", {"XII": 1.0}), ("X_1", {"IXI": 1.0}),
              ("X_2", {"IIX": 1.0})]
    aut_c, aut_g = automorphisms(gc, 3), automorphisms(gg, 3)
    add("COVARIANCE: one generator per term, ZZ then X_j; |Aut| = 1 (the label's group); GRAPH unchanged, |Aut| = 2",
        0.0, gc == want_c and len(aut_c) == 1 and len(gg) == 2 and set(gg[0][1]) == {"ZZI", "IZZ"} and len(aut_g) == 2)
    dc = load_problem("MOABB:BNCI2014_001:n=4:subject 1 session 0train")
    gr = generators(dc)
    nzz = sum(1 for s in dc["support"] if set(s) != {"I"})
    add(f"COVARIANCE problem: {nzz} ZZ generators + 4 X generators, one string each, |Aut| = 1",
        0.0, len(gr) == nzz + 4 and all(len(g) == 1 for _, g in gr) and len(automorphisms(gr, 4)) == 1)
    # -- 19 Nov 12:32: qubits the wiring does not join get 10 x the input's largest finite distance (at least one step)
    two_pairs = wiring_distance({"ZZII": 1.0, "IIZZ": 1.0}, 4)
    want = np.array([[0, 1, 10, 10], [1, 0, 10, 10], [10, 10, 0, 1], [10, 10, 1, 0]], float)
    lone = wiring_distance({"ZIII": 1.0, "IXII": 0.5}, 4)
    add("wiring: two separate pairs give 10 between them; no joined pair gives 10 everywhere",
        max(float(np.max(np.abs(two_pairs - want))), float(np.max(np.abs(lone - 10 * (1 - np.eye(4)))))))
    d2 = load_problem("sat-generator-2:2-SAT:n=4:satisfiable")
    vals = {}
    for i in np.flatnonzero(d2["split"] == "TRAIN"):
        w = wiring_distance(d2["paulis"][i], 4)
        if np.max(w) > 3:
            vals[float(np.max(w))] = vals.get(float(np.max(w)), 0) + 1
    add(f"wiring: 2-SAT n=4 unjoined pairs = 20 on 22 inputs and 10 on 8 inputs ({vals})", 0.0, vals == {20.0: 22, 10.0: 8})
    tri = wiring_distance({"ZZII": 1.0, "IZZI": 1.0, "IIZZ": 1.0, "ZIIZ": 1.0}, 4)
    add("wiring: a connected wiring is unchanged (ring of 4)", float(np.max(np.abs(tri - L0.structure_matrix(4)))))
    for z in (two_pairs, lone):
        ok = all(z[a, c] <= z[a, b] + z[b, c] + 1e-12 for a in range(4) for b in range(4) for c in range(4))
        add("wiring: the matrix with unjoined pairs still satisfies the triangle inequality", 0.0, ok)

    # -- option A for r* (19 Nov 12:11): the births at 0 are not events
    inf = float("inf")
    r1 = optimal_radius([(0, 1.0), (0, 3.0), (0, inf)], [])
    r2 = optimal_radius([(0, 5.0), (0, 6.0), (0, inf)], [])
    import connectome_build as CB
    old2 = CB.optimal_radius([(0, 5.0), (0, 6.0), (0, inf)])[0]
    add("r* (A): events 1, 3 give r* = 1; events 5, 6 give r* = 5 where the 8 Nov rule gives 0",
        max(abs(r1[0] - 1.0), abs(r2[0] - 5.0)), abs(old2) < 1e-15 and abs(r1[0] - 1) < 1e-15 and abs(r2[0] - 5) < 1e-15)
    D4 = distance_matrix(c, wir, scales)
    st4 = intrinsic_cech(D4)
    rA = radius_of(st4)[0]
    r8 = CB.optimal_radius([iv for dim in (0, 1) for iv in st4.persistence_intervals_in_dimension(dim)])[0]
    add(f"r* (A) = r* (8 Nov) where the 8 Nov rule did not give 0 (periodic TFIM n=4: {rA:.6f})", abs(rA - r8))
    add("r* (A): layer 0 at r* has at least one edge (periodic TFIM n=4)", 0.0, len(layer0_at_radius(st4, rA)["edges"]) >= 1)

    # -- the presheaf in complete form: overlap_kernel = Tr(rho_i rho_j) from the reduced states, every block size
    psi6 = rng.normal(size=(64, 5)) + 1j * rng.normal(size=(64, 5))
    psi6 /= np.linalg.norm(psi6, axis=0)
    worst = 0.0
    for sig in [(1,), (0, 3), (2, 4, 5), (0, 1, 3, 5), (0, 1, 2, 4, 5), tuple(range(6))]:
        Rr = reduced_states(psi6, 6, sig).reshape(5, -1)
        worst = max(worst, float(np.max(np.abs(overlap_kernel(psi6, 6, sig) - np.real(Rr @ np.conj(Rr).T)))))
    worst = max(worst, float(np.max(np.abs(overlap_kernel(psi6, 6, tuple(range(6))) - np.abs(psi6.conj().T @ psi6) ** 2))))
    add("presheaf: overlap_kernel = Tr(rho_i|s rho_j|s) for blocks of 1 to 6 qubits (n=6)", worst)

    if long:
        # -- the commutant with the new tolerance and draws, on the problem where the old version failed
        dj = load_problem("spin-generator-2:J1J2-open:n=12:dimerisation:near")
        cm = commutant_sbd_g(generators(dj), 12, np.random.default_rng(1))
        add(f"commutant: J1J2-open n=12 passes the Wedderburn check ({cm['n_blocks']} blocks, {cm['draws']} draw(s))",
            0.0, cm["n_blocks"] == 8 and cm["sum_Dd"] == 2 ** 12)
    passed = sum(r["pass"] for r in res)
    log(f"known-answer checks: {passed} / {len(res)} pass")
    return res


if __name__ == "__main__":
    checks()
