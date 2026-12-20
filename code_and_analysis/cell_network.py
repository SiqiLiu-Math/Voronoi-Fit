"""
Generalized-Voronoi (limited-radius circumcircle) tessellation model for
epithelial-like cell packings, with an inference routine that recovers
cell-center positions from (possibly noisy) tricellular-vertex positions.

Each cell is modeled as a disk of fixed interaction radius `r`. A vertex
of the tessellation is a point equidistant (within `r`) from three cell
centers, such that no other cell center is closer than that distance
(so it is a genuine "empty circle" vertex, analogous to a Delaunay/
Voronoi construction but with a finite interaction radius).
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from scipy.spatial import Delaunay
from scipy.optimize import least_squares
from scipy.sparse import coo_matrix


class CellNetwork:
    def __init__(self, para=None, r=2.0):
        self.r = r
        self.para = None       # cell-center positions, (cell_num, 2)
        self.v_list = None     # tessellation vertex positions, (vertex_num, 2)
        self.adjacency = None  # cell_num x cell_num, entry = vertex index or -1

        if para is not None:
            self.set_centers(para)

    # ------------------------------------------------------------------
    # construction
    # ------------------------------------------------------------------
    @classmethod
    def regular(cls, N, M, irregular=0.001, r=2.0):
        """N rows x M columns of cell centers on a near-triangular lattice."""
        para = cls._regular_cell_net(N, M, irregular)
        return cls(para, r=r)

    @staticmethod
    def _regular_cell_net(N, M, irregular=0.001):
        cell_num = N * M
        para = np.zeros((cell_num, 2))
        counter = 0
        for i in range(N):
            y = i * np.sqrt(3)
            x = i
            for j in range(M):
                x = x + 2.0
                para[counter, 0] = x + np.random.normal(0, irregular)
                para[counter, 1] = y + np.random.normal(0, irregular)
                counter += 1
        return para

    def set_centers(self, para):
        """Set cell centers and (re)build the tessellation from them."""
        self.para = np.asarray(para, dtype=float)
        self.v_list, self.adjacency = self.tessellate(self.para)
        return self

    # ------------------------------------------------------------------
    # geometry primitives
    # ------------------------------------------------------------------
    @staticmethod
    def _circumcircle(qi, qj, qk):
        M = np.vstack([qj - qi, qk - qi])
        rhs = 0.5 * np.array([
            np.dot(qj, qj) - np.dot(qi, qi),
            np.dot(qk, qk) - np.dot(qi, qi),
        ])
        circumcenter = np.linalg.solve(M, rhs)
        circumradius = np.linalg.norm(circumcenter - qi)
        return circumcenter, circumradius

    def _circle_intersection(self, qi, qj):
        r = self.r
        d = np.linalg.norm(qj - qi)
        if d > 2 * r:
            return None, None
        h = np.sqrt(r ** 2 - d ** 2 / 4)
        e1 = (qj - qi) / d
        e2 = np.array([-e1[1], e1[0]])
        p1 = qi + e1 * d / 2 + e2 * h
        p2 = qi + e1 * d / 2 - e2 * h
        return p1, p2

    # ------------------------------------------------------------------
    # tessellation: pure function of cell centers -> (v_list, adjacency)
    # ------------------------------------------------------------------
    def tessellate_slow(self, para):
        """Original O(n^4) reference implementation (kept for testing)."""
        para = np.asarray(para)
        cell_num = len(para)
        adjacency = -np.ones((cell_num, cell_num)).astype(int)
        counter = 0
        v_list = []

        for i in range(cell_num):
            for j in range(i + 1, cell_num):
                for k in range(j + 1, cell_num):
                    qi, qj, qk = para[i], para[j], para[k]
                    v, rad = self._circumcircle(qi, qj, qk)
                    if rad > self.r:
                        continue
                    distance = np.sum((v - para) ** 2, axis=1)
                    distance = np.delete(distance, [i, j, k])
                    if np.min(distance) < rad ** 2:
                        continue
                    v_list.append(v)
                    cross = (qj[0] - qi[0]) * (qk[1] - qi[1]) - (qj[1] - qi[1]) * (qk[0] - qi[0])
                    if cross > 0:
                        adjacency[j, i] = counter
                        adjacency[k, j] = counter
                        adjacency[i, k] = counter
                    elif cross < 0:
                        adjacency[i, j] = counter
                        adjacency[j, k] = counter
                        adjacency[k, i] = counter
                    counter += 1

        # boundary cells: fill in the missing vertex on one side of an edge
        for i in range(cell_num):
            for j in range(i + 1, cell_num):
                if adjacency[i, j] == -1 and adjacency[j, i] > -1:
                    v1, v2 = self._circle_intersection(para[i], para[j])
                    v_list.append(v2)
                    adjacency[i, j] = counter
                    counter += 1
                elif adjacency[i, j] > -1 and adjacency[j, i] == -1:
                    v1, v2 = self._circle_intersection(para[i], para[j])
                    v_list.append(v1)
                    adjacency[j, i] = counter
                    counter += 1

        return np.asarray(v_list), adjacency

    def tessellate(self, para):
        """Fast version: empty-circle triangles are exactly the Delaunay
        triangles, so take scipy's Delaunay and keep circumradius <= r.
        Vertex ordering/orientation conventions match `tessellate_slow`."""
        para = np.asarray(para, dtype=float)
        n = len(para)
        adjacency = -np.ones((n, n), dtype=int)
        tri = Delaunay(para).simplices
        tri = np.sort(tri, axis=1)                       # i<j<k
        tri = tri[np.lexsort((tri[:, 2], tri[:, 1], tri[:, 0]))]
        qi, qj, qk = para[tri[:, 0]], para[tri[:, 1]], para[tri[:, 2]]
        ax, ay = qj[:, 0] - qi[:, 0], qj[:, 1] - qi[:, 1]
        bx, by = qk[:, 0] - qi[:, 0], qk[:, 1] - qi[:, 1]
        cross = ax * by - ay * bx
        with np.errstate(divide="ignore", invalid="ignore"):
            a2 = ax * ax + ay * ay
            b2 = bx * bx + by * by
            ux = (by * a2 - ay * b2) / (2 * cross)
            uy = (ax * b2 - bx * a2) / (2 * cross)
        rad = np.hypot(ux, uy)
        keep = (rad <= self.r) & (cross != 0)
        tri, cross = tri[keep], cross[keep]
        v_list = qi[keep] + np.column_stack([ux[keep], uy[keep]])
        i, j, k = tri[:, 0], tri[:, 1], tri[:, 2]
        idx = np.arange(len(tri))
        pos = cross > 0
        adjacency[j[pos], i[pos]] = idx[pos]
        adjacency[k[pos], j[pos]] = idx[pos]
        adjacency[i[pos], k[pos]] = idx[pos]
        neg = ~pos
        adjacency[i[neg], j[neg]] = idx[neg]
        adjacency[j[neg], k[neg]] = idx[neg]
        adjacency[k[neg], i[neg]] = idx[neg]
        counter = len(tri)

        # boundary: edges with a vertex on only one side (row-major order, i<j)
        iu, ju = np.triu_indices(n, 1)
        a_ij, a_ji = adjacency[iu, ju], adjacency[ju, iu]
        extra = []
        m1 = (a_ij == -1) & (a_ji > -1)      # add v2 at adjacency[i,j]
        m2 = (a_ij > -1) & (a_ji == -1)      # add v1 at adjacency[j,i]
        sel = np.nonzero(m1 | m2)[0]
        if len(sel):
            I, J = iu[sel], ju[sel]
            d = np.linalg.norm(para[J] - para[I], axis=1)
            h = np.sqrt(self.r ** 2 - d ** 2 / 4)
            e1 = (para[J] - para[I]) / d[:, None]
            e2 = np.column_stack([-e1[:, 1], e1[:, 0]])
            mid = para[I] + e1 * (d / 2)[:, None]
            p1 = mid + e2 * h[:, None]
            p2 = mid - e2 * h[:, None]
            first = m1[sel]
            newv = np.where(first[:, None], p2, p1)
            ids = counter + np.arange(len(sel))
            adjacency[I[first], J[first]] = ids[first]
            adjacency[J[~first], I[~first]] = ids[~first]
            v_list = np.vstack([v_list, newv])
        return np.asarray(v_list), adjacency

    # ------------------------------------------------------------------
    # objective: error between straight cell-cell chords and the
    # observed vertex-pair edges, plus its analytic gradient wrt centers
    # ------------------------------------------------------------------
    @staticmethod
    def _edge_data(v_list, adjacency):
        """Edges (a<b) having a vertex on both sides: indices and endpoints."""
        adjacency = np.asarray(adjacency)
        a, b = np.nonzero(np.triu((adjacency != -1) & (adjacency.T != -1), 1))
        v_list = np.asarray(v_list)
        return a, b, v_list[adjacency[a, b]], v_list[adjacency[b, a]]

    @classmethod
    def error_and_gradient(cls, para, v_list, adjacency, exact=False):
        """Vectorised error and gradient wrt cell centres.

        exact=False reproduces the ORIGINAL code's gradient, which is NOT the
        true gradient of the error: for the first cell of each edge it is 4x
        dE/dq, and for the second cell it is -(4x dE/dq_a) instead of the true
        derivative (the error is not translation invariant, so dE/dq_b !=
        -dE/dq_a). exact=True returns the true gradient (checked by finite
        differences in test_fit.py).
        """
        a, b, v1, v2 = cls._edge_data(v_list, adjacency)
        qa, qb = para[a], para[b]
        d = v1 - v2
        s = qa - qb
        A = np.einsum("ij,ij->i", d, s)
        B = np.einsum("ij,ij->i", v2 - 0.5 * (qa + qb), s)
        Error = np.sum(A ** 2 / 3 + A * B + B ** 2)
        cA, cB = (2 * A / 3 + B)[:, None], (A + 2 * B)[:, None]
        if exact:
            ga = cA * d + cB * (v2 - qa)
            gb = -(cA * d + cB * (v2 - qb))
        else:
            ga = 4 * (cA * d + cB * (v2 - qa))
            gb = -ga
        grad = np.zeros((len(adjacency), 2))
        np.add.at(grad, a, ga)
        np.add.at(grad, b, gb)
        return Error, grad

    @staticmethod
    def error_and_gradient_slow(para, v_list, adjacency):
        """Original loop implementation (kept for testing)."""
        Error = 0.0
        cell_num = len(adjacency)
        grad = np.zeros((cell_num, 2))

        for alpha in range(cell_num):
            for beta in range(alpha + 1, cell_num):
                if adjacency[alpha, beta] == -1 or adjacency[beta, alpha] == -1:
                    continue
                v1 = v_list[int(adjacency[alpha, beta])]
                v2 = v_list[int(adjacency[beta, alpha])]
                q_alpha = para[alpha]
                q_beta = para[beta]

                d = v1 - v2
                s = q_alpha - q_beta
                A = np.dot(d, s)
                B = np.dot(v2 - 0.5 * (q_alpha + q_beta), s)
                Error += A ** 2 / 3 + A * B + B ** 2

                dEdqax = 4 * ((2 * A / 3) * d[0] + B * d[0] + A * (v2[0] - q_alpha[0]) + 2 * B * (v2[0] - q_alpha[0]))
                dEdqay = 4 * (((2 * A / 3) + B) * d[1] + (A + 2 * B) * (v2[1] - q_alpha[1]))

                grad[alpha, 0] += dEdqax
                grad[alpha, 1] += dEdqay
                grad[beta, 0] -= dEdqax
                grad[beta, 1] -= dEdqay

        return Error, grad

    # ------------------------------------------------------------------
    # inference: recover cell centers from observed vertices + topology
    # ------------------------------------------------------------------
    def fit(self, v_target, adjacency_target, q_init, delta=0.05, max_iter=1000,
            tolerance=1e-10, verbose=False, fixed_target=False, exact_grad=False):
        """Gradient descent on cell centers `q`, starting from `q_init`,
        against the fixed observed vertices `v_target`/`adjacency_target`.

        Note: after the first step, the tessellation used inside the loop
        is recomputed from the current estimate `q` (matching the original
        notebook's `grad_descent`), not the observed `v_target` again.
        With fixed_target=True the observed vertices/topology are used in
        every iteration (the objective of the paper, Eq. 14).
        exact_grad=True uses the true gradient (see error_and_gradient).
        """
        v_target = np.asarray(v_target)
        q = np.asarray(q_init, dtype=float).copy()

        Error_old, grad = self.error_and_gradient(q, v_target, adjacency_target, exact_grad)
        v_list, adjacency = v_target, adjacency_target
        E = 1.0
        count = 0

        while E > tolerance and count < max_iter:
            q = q - delta * grad
            if not fixed_target:
                v_list, adjacency = self.tessellate(q)
            Error_new, grad = self.error_and_gradient(q, v_list, adjacency, exact_grad)
            E = np.abs(Error_new - Error_old)
            Error_old = Error_new
            count += 1

        if verbose and count == max_iter:
            print("max iteration reached")

        if fixed_target:   # report the tessellation implied by the fitted centres
            v_list, adjacency = self.tessellate(q)
        self.para, self.v_list, self.adjacency = q, v_list, adjacency
        return q

    def fit_lsq(self, v_target, adjacency_target, q_init, method="trf",
                max_nfev=200, tol=1e-12, verbose=False):
        """Non-gradient-descent fit: Gauss-Newton / trust-region least squares.

        Per edge, E_e = A^2/3 + A*B + B^2 is a PSD quadratic form in (A, B),
        so E_e = r1^2 + r2^2 with r1 = A/sqrt(3) + (sqrt(3)/2) B, r2 = B/2.
        We minimise sum_e (r1^2 + r2^2) over q with scipy.optimize.least_squares
        using the analytic sparse Jacobian. The observed vertices and topology
        are held fixed. Translation is a null direction; trf/lm handle it.
        """
        V = np.asarray(v_target)
        adj = np.asarray(adjacency_target)
        a, b, v1, v2 = self._edge_data(V, adj)
        n, m = len(adj), len(a)
        d = v1 - v2
        c1, c2, c3 = 1 / np.sqrt(3), np.sqrt(3) / 2, 0.5
        rows = np.repeat(np.arange(m), 2)           # edge e -> two coords
        cols_a = np.column_stack([2 * a, 2 * a + 1]).ravel()
        cols_b = np.column_stack([2 * b, 2 * b + 1]).ravel()

        def AB(x):
            q = x.reshape(-1, 2)
            qa, qb = q[a], q[b]
            s = qa - qb
            A = np.einsum("ij,ij->i", d, s)
            B = np.einsum("ij,ij->i", v2 - 0.5 * (qa + qb), s)
            return q, qa, s, A, B

        def res(x):
            _, _, _, A, B = AB(x)
            return np.concatenate([c1 * A + c2 * B, c3 * B])

        def jac(x):
            q, qa, s, A, B = AB(x)
            dA_a = d
            dB_a = v2 - qa                      # dB/dq_a ; dB/dq_b = -(v2 - q_b)
            dB_b = -(v2 - q[b])
            vals = []
            for (kA, kB, off) in ((c1, c2, 0), (0.0, c3, m)):
                va = (kA * dA_a + kB * dB_a).ravel()
                vb = (-kA * dA_a + kB * dB_b).ravel()
                vals.append((rows + off, cols_a, va))
                vals.append((rows + off, cols_b, vb))
            R = np.concatenate([v[0] for v in vals])
            C = np.concatenate([v[1] for v in vals])
            Vv = np.concatenate([v[2] for v in vals])
            return coo_matrix((Vv, (R, C)), shape=(2 * m, 2 * n)).tocsr()

        x0 = np.asarray(q_init, dtype=float).ravel()
        if method == "lm":           # lm needs a dense Jacobian
            jac_s = jac
            jac = lambda x: jac_s(x).toarray()
        sol = least_squares(res, x0, jac=jac, method=method, xtol=tol,
                            ftol=tol, gtol=tol, max_nfev=max_nfev)
        if verbose:
            print(f"fit_lsq: nfev={sol.nfev} cost={sol.cost:.3e} {sol.message}")
        q = sol.x.reshape(-1, 2)
        self.para = q
        self.v_list, self.adjacency = self.tessellate(q)
        self.lsq_result = sol
        return q

    # ------------------------------------------------------------------
    # diagnostics
    # ------------------------------------------------------------------
    def edge_lengths(self, v_list=None, adjacency=None):
        if v_list is None:
            v_list = self.v_list
        if adjacency is None:
            adjacency = self.adjacency
        cell_num = len(adjacency)
        lengths = []
        for alpha in range(cell_num):
            for beta in range(alpha + 1, cell_num):
                if adjacency[alpha, beta] != -1 and adjacency[beta, alpha] != -1:
                    v1 = v_list[int(adjacency[alpha, beta])]
                    v2 = v_list[int(adjacency[beta, alpha])]
                    lengths.append(np.linalg.norm(v1 - v2))
        return np.array(lengths)

    @staticmethod
    def binary_adjacency(adjacency):
        """Collapse an adjacency matrix (vertex indices) to a 0/1 topology matrix."""
        A = adjacency.copy()
        A[A != -1] = 1
        A[A == -1] = 0
        return A

    def topology_matches(self, other_adjacency):
        return np.array_equal(self.binary_adjacency(self.adjacency),
                               self.binary_adjacency(other_adjacency))
    
    def position_mse(self, other_para):
        if self.para.shape != other_para.shape:
            return np.nan
        return np.mean((self.para - other_para) ** 2)


    # ------------------------------------------------------------------
    # plotting
    # ------------------------------------------------------------------
    @staticmethod
    def _segments(v_list, adjacency):
        v_list = np.asarray(v_list)
        rows, cols = (adjacency != -1).nonzero()
        mask = rows < cols
        i_idx, j_idx = rows[mask], cols[mask]
        v1 = adjacency[i_idx, j_idx]
        v2 = adjacency[j_idx, i_idx]
        return v_list[np.column_stack([v1, v2])].reshape(-1, 2, 2)

    def plot(self, 
             ax=None, 
             show_centers=True, 
             figsize=(8, 6), 
             linewidth=2, 
             linecolor='black',
             centercolor='red',
             centersize=15
             ):
        if ax is None:
            fig, ax = plt.subplots(figsize=figsize)
        lc = LineCollection(self._segments(self.v_list, self.adjacency),
                             colors=linecolor, linewidths=linewidth, zorder=1)
        ax.add_collection(lc)
        if show_centers:
            ax.scatter(self.para[:, 0], self.para[:, 1], color=centercolor, zorder=1, s=centersize)
        ax.autoscale()
        ax.set_axis_off()
        return ax

    def plot_comparison(self, 
                        other: "CellNetwork", 
                        ax=None, 
                        figsize=(8, 6), 
                        linewidth=[1,1],
                        linecolor=['blue', 'red'],
                        ):
        """Overlay this network (blue) against another CellNetwork (red)."""
        if ax is None:
            fig, ax = plt.subplots(figsize=(8, 6))
        lc1 = LineCollection(self._segments(self.v_list, self.adjacency),
                              colors=linecolor[0], linewidths=linewidth[0], zorder=1)
        lc2 = LineCollection(self._segments(other.v_list, other.adjacency),
                              colors=linecolor[1], linewidths=linewidth[1], zorder=1)
        ax.add_collection(lc1)
        ax.add_collection(lc2)
        ax.autoscale()
        ax.set_axis_off()
        return ax

    # ------------------------------------------------------------------
    # noise and perturbation
    # ------------------------------------------------------------------
    def add_noise(self, sigma=0.1):
        """Add Gaussian noise to the vertex positions."""
        noise = np.random.normal(0, sigma, size=self.v_list.shape)
        v_noised = self.v_list + noise
        return v_noised


if __name__ == "__main__":
    # Example usage, mirroring the notebook: build a network, observe its
    # vertices with noise, and try to recover the cell centers.
    net = CellNetwork.regular(10, 10, irregular=0.3)
    q_true = net.para.copy()

    v_noised = net.add_noise(sigma=0.3)

    fit_net = CellNetwork(r=net.r)
    q_inf = fit_net.fit(v_noised, net.adjacency, q_true, tolerance=1e-5)

    print("position MSE:", fit_net.position_mse(q_true))
    print("topology recovered:", fit_net.topology_matches(net.adjacency))

    net.plot_comparison(fit_net)
    plt.show()
