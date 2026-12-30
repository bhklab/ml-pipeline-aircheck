import numpy as np
from scipy.signal import convolve2d
from scipy.special import comb
from scipy.stats import hypergeom
from functools import reduce
from itertools import combinations

class HyperGeomHits:
    def __init__(self, n, N, kmax=None):
        """
        n          number of hits
        N          total population
        """
        self.n = n
        self.N = N
        self.kmax = n if kmax is None else min(kmax, n)

    def distribution(self, M):
        """P(K=k | M) for k = 0..kmax (hypergeometric)."""
        return hypergeom.pmf(np.arange(self.kmax + 1), self.N, self.n, M)

class HyperGeomClusters:
    def __init__(self, n, T, N, kmax=None, path=None, recompute=False, verbose=False):
        """
        n          dict color -> number of single-color balls of that color
        T          list of multicolor balls, each a set of colors
        N          total number of balls (black + colored)
        kmax       largest k kept in the Step 2 table (default: R)
        path       .npy file for the Step 2 table (default: step2_<fingerprint>.npy;
                   a path you give is used as is, without checking it matches n and T)
        recompute  ignore any saved table and recalculate it
        """
        self.n = dict(n)
        self.T = [frozenset(b) for b in T]
        self.N = N
        self.R = sum(self.n.values()) + len(self.T)
        if self.R > N:
            raise ValueError("more colored balls than balls in total")
        self.kmax = self.R if kmax is None else min(kmax, self.R)
        self.path = path
        self.recompute = recompute
        self.verbose = verbose
        self._step2 = None

    # ---------- identification / caching ----------

    @property
    def key(self):
        """Fingerprint of the colored balls, so a saved table is only reused for the same urn."""
        desc = repr((sorted(self.n.items()),
                     sorted(tuple(sorted(b)) for b in self.T),
                     self.kmax))
        return hashlib.sha1(desc.encode()).hexdigest()[:12]

    @property
    def step2(self):
        """table[k, c] = P(C=c | K=k): loaded from self.path if present, else computed and saved."""
        if self._step2 is None:
            if self.path is None:
                self._step2 = self._compute_step2()
                self._log(f"computed Step 2 table")
            elif self.recompute and os.path.exists(self.path):
                self._step2 = np.load(self.path)
                self._log(f"loaded Step 2 table from {self.path}")
            else:
                self._step2 = self._compute_step2()
                np.save(self.path, self._step2)
                self._log(f"computed Step 2 table saved it to {self.path}")

        return self._step2

    # ---------- the two steps ----------

    def step1(self, M):
        """P(K=k | M) for k = 0..kmax (hypergeometric)."""
        return hypergeom.pmf(np.arange(self.kmax + 1), self.N, self.R, M)

    def distribution(self, M):
        """P(C=c | M) for c = 0, 1, ..."""
        return self.step1(M) @ self.step2

    def mean(self, M):
        """E[C | M]."""
        p = self.distribution(M)
        return np.arange(len(p)) @ p

    # ---------- internals ----------

    @staticmethod
    def e(D, F):
        """Fewest colors hitting every ball of D that F does not hit (brute force; D is small)."""
        left = [b for b in D if not (b & F)]
        if not left:
            return 0
        colors = sorted(set().union(*left))
        for size in range(1, len(left) + 1):
            for S in combinations(colors, size):
                if all(b.intersection(S) for b in left):
                    return size
        return len(left)

    def _compute_step2(self):
        kmax, T = self.kmax, self.T
        n_colors = len(set(self.n) | set().union(*T))    # c can never exceed this
        count = np.zeros((kmax + 1, n_colors + 1))        # count[k, c]

        # (1+z)^n_j - 1 for each color, truncated at z^kmax
        poly = {}
        for j, nj in self.n.items():
            p = comb(nj, np.arange(min(nj, kmax) + 1))
            p[0] = 0.0
            poly[j] = p

        outside_cache = {}
        for size in range(min(len(T), kmax) + 1):
            for D in combinations(T, size):
                U = frozenset().union(*D)

                # outside part: prod over colors not in U of (1 + w[(1+z)^n_j - 1])
                if U not in outside_cache:
                    A = np.ones((1, 1))
                    for j, p in poly.items():
                        if j in U:
                            continue
                        kernel = np.zeros((len(p), 2))
                        kernel[0, 0] = 1.0                # color absent
                        kernel[1:, 1] = p[1:]             # color present: w * C(n_j, x) z^x
                        A = convolve2d(A, kernel)[:kmax + 1]
                    outside_cache[U] = A
                A = outside_cache[U]

                # inside part: enumerate F ∩ U, grouping subsets by their color shift
                # |F ∩ U| + e(D, F) (convolution is linear, so same-shift subsets are summed first)
                inside = [j for j in U if j in poly]
                rows = kmax + 1 - size
                B_by_shift = {}
                for r in range(len(inside) + 1):
                    for S in combinations(inside, r):
                        B = reduce(np.convolve, (poly[j] for j in S), np.ones(1))[:rows]
                        c0 = r + self.e(D, frozenset(S))
                        acc = B_by_shift.setdefault(c0, np.zeros(rows))
                        acc[:len(B)] += B
                for c0, B in B_by_shift.items():
                    block = convolve2d(A, B[:, None])[:rows]
                    count[size:size + block.shape[0], c0:c0 + block.shape[1]] += block

        return count / comb(self.R, np.arange(kmax + 1))[:, None]

    def _log(self, msg):
        if self.verbose:
            print(msg)

    def __repr__(self):
        return (f"HypergeometricDistirbutionWithOverlappingClusters(N={self.N}, R={self.R}, colors={len(self.n)}, "
                f"multicolor={len(self.T)}, kmax={self.kmax})")