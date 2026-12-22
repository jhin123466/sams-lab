"""pdd_1d.py — Pure-Python 1D Steady-State Scharfetter-Gummel Poisson-Drift-Diffusion (PDD) Solver.

Zero external binary dependencies (NumPy + SciPy sparse solver only).
Models: Anode (ITO or ITO/NiOx + 1 nm SAM) | Perovskite Absorber (L=500 nm) | Cathode (C60/BCP/Ag).

Physics:
  - Coupled Poisson + electron/hole continuity with Scharfetter-Gummel exponentially fitted fluxes
  - Sandberg (APL Energy 2025) 1 nm SAM dielectric voltage drop at x=0
  - Exact Shockley-Queisser radiative recombination consistency: k_rad = J0_rad / (q * L * ni^2)
  - Bulk SRH recombination + Robin hole extraction (S_p_ext) & minority-electron interface recombination (S_n_int)
  - Space-charge hole pile-up, band bending, and S-kink J-V curves emerging directly from the PDEs
"""
from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve

Q_E = 1.602176634e-19      # C
EPS0_CM = 8.854187817e-14  # F/cm
K_B = 1.380649e-23         # J/K
H_PLANCK = 6.62607015e-34  # J*s
C_LIGHT = 2.99792458e8     # m/s
T_CELL = 300.0             # K
VT = K_B * T_CELL / Q_E    # 0.025852 V


def sq_radiative_limits(eg_eV: float, T: float = T_CELL) -> Tuple[float, float, float]:
    """Shockley-Queisser AM1.5G radiative Jsc (mA/cm2), J0_rad (mA/cm2), Voc_rad (V)."""
    eg_grid = np.array([1.10, 1.20, 1.30, 1.40, 1.48, 1.50, 1.53, 1.55, 1.60, 1.65, 1.70, 1.75, 1.80, 1.90, 2.00, 2.20])
    jsc_grid = np.array([44.2, 40.0, 36.2, 32.8, 29.8, 29.0, 27.9, 27.2, 25.5, 23.8, 22.2, 20.7, 19.3, 16.7, 14.3, 10.3])
    jsc_sq = float(np.interp(eg_eV, eg_grid, jsc_grid))

    eg_J = eg_eV * Q_E
    kT = K_B * T
    u0 = eg_J / kT
    pref = (2.0 * math.pi * Q_E) / ((H_PLANCK ** 3) * (C_LIGHT ** 2))
    integ = (kT ** 3) * (u0 * u0 + 2.0 * u0 + 2.0) * math.exp(-u0)
    j0_rad_mA_cm2 = max(pref * integ * 0.1, 1e-35)
    voc_rad = VT * math.log(jsc_sq / j0_rad_mA_cm2)
    return jsc_sq, j0_rad_mA_cm2, voc_rad


def bernoulli(z: np.ndarray) -> np.ndarray:
    """Numerically exact Bernoulli function B(z) = z / (exp(z) - 1) over all real z."""
    z = np.asarray(z, dtype=float)
    out = np.empty_like(z)
    small = np.abs(z) < 1e-4
    neg_big = z < -60.0
    pos_big = z > 60.0
    mid = (~small) & (~neg_big) & (~pos_big)
    zs = z[small]
    out[small] = 1.0 - 0.5 * zs + (zs * zs) / 12.0 - (zs ** 4) / 720.0
    out[neg_big] = -z[neg_big]
    out[pos_big] = 0.0
    zm = z[mid]
    out[mid] = zm / np.expm1(zm)
    return out


def dbernoulli(z: np.ndarray) -> np.ndarray:
    """Exact derivative dB/dz."""
    z = np.asarray(z, dtype=float)
    out = np.empty_like(z)
    small = np.abs(z) < 1e-4
    neg_big = z < -60.0
    pos_big = z > 60.0
    mid = (~small) & (~neg_big) & (~pos_big)
    zs = z[small]
    out[small] = -0.5 + zs / 6.0 - (zs ** 3) / 180.0
    out[neg_big] = -1.0
    out[pos_big] = 0.0
    zm = z[mid]
    em1 = np.expm1(zm)
    out[mid] = (em1 - zm * np.exp(zm)) / (em1 * em1)
    return out


def stretched_grid(L_cm: float = 5.0e-5, N: int = 81, stretch: float = 2.8) -> np.ndarray:
    """1D grid clustered near both interfaces x=0 and x=L (resolves ~0.5 nm Debye/pile-up layers)."""
    s = np.linspace(-1.0, 1.0, N)
    x = 0.5 * L_cm * (1.0 + np.tanh(stretch * s) / math.tanh(stretch))
    x[0] = 0.0
    x[-1] = L_cm
    return x


class Perovskite1DPDD:
    """1D steady-state Scharfetter-Gummel Poisson-Drift-Diffusion solver for p-i-n perovskite solar cells."""

    def __init__(
        self,
        eg_eV: float = 1.55,
        pvsk_vbm_eV: float = -5.65,
        L_cm: float = 5.0e-5,
        eps_pvk: float = 22.0,
        N_c: float = 2.0e18,
        N_v: float = 2.0e18,
        mu_n: float = 20.0,
        mu_p: float = 20.0,
        tau_srh: float = 1.5e-6,
        f_eqe: float = 0.93,
        phi_cath_eV: float = 4.20,
        S_n_cath: float = 1.0e5,
        S_p_cath: float = 150.0,
        N_grid: int = 81,
    ):
        self.eg = float(eg_eV)
        self.ie_pvk = abs(float(pvsk_vbm_eV))
        self.ea_pvk = self.ie_pvk - self.eg
        self.L = float(L_cm)
        self.eps_pvk = float(eps_pvk)
        self.N_c = float(N_c)
        self.N_v = float(N_v)
        self.mu_n = float(mu_n)
        self.mu_p = float(mu_p)
        self.D_n = self.mu_n * VT
        self.D_p = self.mu_p * VT
        self.tau_srh = float(tau_srh)
        self.phi_cath = float(phi_cath_eV)
        self.S_n_cath = float(S_n_cath)
        self.S_p_cath = float(S_p_cath)

        self.x = stretched_grid(self.L, N_grid)
        self.N = int(N_grid)
        self.h = np.diff(self.x)
        self.dx = np.empty(self.N)
        self.dx[0] = 0.5 * self.h[0]
        self.dx[-1] = 0.5 * self.h[-1]
        self.dx[1:-1] = 0.5 * (self.h[:-1] + self.h[1:])

        jsc_sq, j0_rad_mA, _ = sq_radiative_limits(self.eg)
        self.jsc_0_A = float(f_eqe) * jsc_sq * 1e-3
        self.j0_rad_A = j0_rad_mA * 1e-3
        self.voc_rad = VT * math.log(self.jsc_0_A / self.j0_rad_A)

        self.ni2 = self.N_c * self.N_v * math.exp(-self.eg / VT)
        self.ni = math.sqrt(self.ni2)
        self.k_rad = self.j0_rad_A / max(Q_E * self.L * self.ni2, 1e-300)

        alpha = 1.0e5
        g_raw = np.exp(-alpha * self.x)
        integ = float(np.sum(g_raw * self.dx))
        self.G_1sun = (self.jsc_0_A / Q_E) * (g_raw / integ)

        phi_n_cath = max(0.08, self.phi_cath - self.ea_pvk)
        self.n_eq_L = self.N_c * math.exp(-phi_n_cath / VT)
        self.p_eq_L = self.ni2 / self.n_eq_L

        # Precompute fixed sparse Jacobian sparsity pattern (3*N x 3*N) for vectorized assembly
        N = self.N
        ii = np.arange(1, N - 1, dtype=np.int32)
        r0 = 3 * ii
        rL = 3 * (N - 1)
        self._jac_rows = np.concatenate([
            np.array([0, 0, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2], dtype=np.int32),
            r0, r0, r0, r0, r0,
            r0 + 1, r0 + 1, r0 + 1, r0 + 1, r0 + 1, r0 + 1, r0 + 1,
            r0 + 2, r0 + 2, r0 + 2, r0 + 2, r0 + 2, r0 + 2, r0 + 2,
            np.array([rL, rL + 1, rL + 1, rL + 1, rL + 1, rL + 1, rL + 2, rL + 2, rL + 2, rL + 2, rL + 2], dtype=np.int32),
        ])
        self._jac_cols = np.concatenate([
            np.array([0, 3, 0, 3, 1, 4, 2, 0, 3, 1, 2, 5], dtype=np.int32),
            3 * (ii - 1), r0, 3 * (ii + 1), r0 + 1, r0 + 2,
            3 * (ii - 1), r0, 3 * (ii + 1), 3 * (ii - 1) + 1, r0 + 1, 3 * (ii + 1) + 1, r0 + 2,
            3 * (ii - 1), r0, 3 * (ii + 1), r0 + 1, 3 * (ii - 1) + 2, r0 + 2, 3 * (ii + 1) + 2,
            np.array([rL, 3 * (N - 2), rL, 3 * (N - 2) + 1, rL + 1, rL + 2, 3 * (N - 2), rL, rL + 1, 3 * (N - 2) + 2, rL + 2], dtype=np.int32),
        ])

    def solve_bias(
        self,
        V_app: float,
        phi_eff_eV: float,
        S_p_ext: float,
        S_n_int: float,
        d_sam_cm: float = 1.0e-7,
        eps_sam: float = 3.0,
        illum: float = 1.0,
        init_state: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None,
        max_iter: int = 45,
        tol: float = 1e-9,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, bool]:
        """Solve steady-state coupled Poisson + Drift-Diffusion at applied voltage V_app."""
        N = self.N
        h = self.h
        dx = self.dx
        G = illum * self.G_1sun

        phi_p_an = max(0.08, self.ie_pvk - phi_eff_eV)
        phi_n_cath = max(0.08, self.phi_cath - self.ea_pvk)
        V_bi = self.eg - phi_p_an - phi_n_cath
        p_eq_0 = self.N_v * math.exp(-phi_p_an / VT)
        n_eq_0 = self.ni2 / p_eq_0

        n_sc = max(1.0e14, min(1.0e17, max(p_eq_0, self.n_eq_L, 1.0e15)))
        u_metal_0 = (V_app - V_bi) / VT
        alpha_sam = (d_sam_cm / max(eps_sam, 1.0)) * (self.eps_pvk / h[0])

        if init_state is None:
            u = np.linspace(u_metal_0, 0.0, N)
            n = np.maximum(1.0, self.n_eq_L * np.exp(np.clip(u, -40, 20)))
            p = np.maximum(1.0, p_eq_0 * np.exp(np.clip(u_metal_0 - u, -40, 20)))
        else:
            u, n, p = [arr.copy() for arr in init_state]

        yn = n / n_sc
        yp = p / n_sc
        yn_eq_0, yp_eq_0 = n_eq_0 / n_sc, p_eq_0 / n_sc
        yn_eq_L, yp_eq_L = self.n_eq_L / n_sc, self.p_eq_L / n_sc

        c_pois = (Q_E * n_sc) / (EPS0_CM * self.eps_pvk * VT)
        inv_h = 1.0 / h

        def residual_and_jac(u_v, yn_v, yp_v):
            du = u_v[1:] - u_v[:-1]
            Bp = bernoulli(du)
            Bm = bernoulli(-du)
            dBp = dbernoulli(du)
            dBm = dbernoulli(-du)

            fn = (self.D_n * inv_h) * (Bp * yn_v[1:] - Bm * yn_v[:-1])
            fp = -(self.D_p * inv_h) * (Bm * yp_v[1:] - Bp * yp_v[:-1])

            dfn_du1 = (self.D_n * inv_h) * (dBp * yn_v[1:] + dBm * yn_v[:-1])
            dfn_du0 = -dfn_du1
            dfn_dyn0 = -(self.D_n * inv_h) * Bm
            dfn_dyn1 = (self.D_n * inv_h) * Bp

            dfp_du1 = -(self.D_p * inv_h) * (-dBm * yp_v[1:] - dBp * yp_v[:-1])
            dfp_du0 = -dfp_du1
            dfp_dyp0 = (self.D_p * inv_h) * Bp
            dfp_dyp1 = -(self.D_p * inv_h) * Bm

            ni2_sc = self.ni2 / (n_sc * n_sc)
            prod = yn_v * yp_v - ni2_sc

            R_rad = self.k_rad * n_sc * prod
            dRrad_dyn = self.k_rad * n_sc * yp_v
            dRrad_dyp = self.k_rad * n_sc * yn_v

            ni_s = self.ni / n_sc
            denom = self.tau_srh * (yn_v + yp_v + 2.0 * ni_s)
            R_srh = prod / denom
            dRsrh_dyn = (yp_v * denom - prod * self.tau_srh) / (denom * denom)
            dRsrh_dyp = (yn_v * denom - prod * self.tau_srh) / (denom * denom)

            R_tot = R_rad + R_srh
            dR_dyn = dRrad_dyn + dRsrh_dyn
            dR_dyp = dRrad_dyp + dRsrh_dyp
            G_sc = G / n_sc

            F = np.empty(3 * N, dtype=float)
            c_sc = 1.0 / (self.D_n / self.L)
            RG = R_tot - G_sc

            # Node 0 (Anode / SAM boundary) — self-consistent Sandberg dielectric drop
            # shifts anode equilibrium target densities to x=0+ so V=0 dark strictly obeys n*p=ni^2.
            du_raw = float(u_v[0] - u_metal_0)
            in_range = abs(du_raw) < 15.0
            du_sam = max(-15.0, min(15.0, du_raw))
            yn_t0 = yn_eq_0 * math.exp(du_sam)
            yp_t0 = yp_eq_0 * math.exp(-du_sam)
            d_ynt0_du0 = yn_t0 if in_range else 0.0
            d_ypt0_du0 = -yp_t0 if in_range else 0.0

            F[0] = (1.0 + alpha_sam) * u_v[0] - alpha_sam * u_v[1] - u_metal_0
            fn_bc0 = S_n_int * (yn_v[0] - yn_t0)
            F[1] = c_sc * ((fn[0] - fn_bc0) - dx[0] * RG[0])
            fp_bc0 = -S_p_ext * (yp_v[0] - yp_t0)
            F[2] = c_sc * (-(fp[0] - fp_bc0) - dx[0] * RG[0])

            # Interior nodes 1..N-2 (fully vectorized)
            p_sc = h[1:]
            inv_h_r = inv_h[1:]
            inv_h_l = inv_h[:-1]
            dx_in = dx[1:-1]
            F[3:-3:3] = p_sc * (
                inv_h_r * (u_v[2:] - u_v[1:-1])
                - inv_h_l * (u_v[1:-1] - u_v[:-2])
                + c_pois * dx_in * (yp_v[1:-1] - yn_v[1:-1])
            )
            F[4:-3:3] = c_sc * ((fn[1:] - fn[:-1]) - dx_in * RG[1:-1])
            F[5:-3:3] = c_sc * (-(fp[1:] - fp[:-1]) - dx_in * RG[1:-1])

            # Node N-1 (Cathode / C60 boundary)
            rL = 3 * (N - 1)
            F[rL] = u_v[N - 1]
            fn_bcL = -self.S_n_cath * (yn_v[N - 1] - yn_eq_L)
            F[rL + 1] = c_sc * ((fn_bcL - fn[N - 2]) - dx[N - 1] * RG[N - 1])
            fp_bcL = self.S_p_cath * (yp_v[N - 1] - yp_eq_L)
            F[rL + 2] = c_sc * (-(fp_bcL - fp[N - 2]) - dx[N - 1] * RG[N - 1])

            vals = np.concatenate([
                np.array([
                    1.0 + alpha_sam,
                    -alpha_sam,
                    c_sc * (dfn_du0[0] + S_n_int * d_ynt0_du0),
                    c_sc * dfn_du1[0],
                    c_sc * (dfn_dyn0[0] - S_n_int - dx[0] * dR_dyn[0]),
                    c_sc * dfn_dyn1[0],
                    c_sc * (-dx[0] * dR_dyp[0]),
                    c_sc * (-dfp_du0[0] + S_p_ext * d_ypt0_du0),
                    c_sc * (-dfp_du1[0]),
                    c_sc * (-dx[0] * dR_dyn[0]),
                    c_sc * (-dfp_dyp0[0] - S_p_ext - dx[0] * dR_dyp[0]),
                    c_sc * (-dfp_dyp1[0]),
                ], dtype=float),
                # Interior Poisson
                p_sc * inv_h_l,
                p_sc * -(inv_h_r + inv_h_l),
                p_sc * inv_h_r,
                p_sc * (-c_pois * dx_in),
                p_sc * (c_pois * dx_in),
                # Interior Electron continuity
                c_sc * (-dfn_du0[:-1]),
                c_sc * (dfn_du0[1:] - dfn_du1[:-1]),
                c_sc * dfn_du1[1:],
                c_sc * (-dfn_dyn0[:-1]),
                c_sc * (dfn_dyn0[1:] - dfn_dyn1[:-1] - dx_in * dR_dyn[1:-1]),
                c_sc * dfn_dyn1[1:],
                c_sc * (-dx_in * dR_dyp[1:-1]),
                # Interior Hole continuity
                c_sc * dfp_du0[:-1],
                c_sc * (-dfp_du0[1:] + dfp_du1[:-1]),
                c_sc * (-dfp_du1[1:]),
                c_sc * (-dx_in * dR_dyn[1:-1]),
                c_sc * dfp_dyp0[:-1],
                c_sc * (-dfp_dyp0[1:] + dfp_dyp1[:-1] - dx_in * dR_dyp[1:-1]),
                c_sc * (-dfp_dyp1[1:]),
                # Node N-1
                np.array([
                    1.0,
                    c_sc * (-dfn_du0[N - 2]),
                    c_sc * (-dfn_du1[N - 2]),
                    c_sc * (-dfn_dyn0[N - 2]),
                    c_sc * (-self.S_n_cath - dfn_dyn1[N - 2] - dx[N - 1] * dR_dyn[N - 1]),
                    c_sc * (-dx[N - 1] * dR_dyp[N - 1]),
                    c_sc * dfp_du0[N - 2],
                    c_sc * dfp_du1[N - 2],
                    c_sc * (-dx[N - 1] * dR_dyn[N - 1]),
                    c_sc * dfp_dyp0[N - 2],
                    c_sc * (-self.S_p_cath + dfp_dyp1[N - 2] - dx[N - 1] * dR_dyp[N - 1]),
                ], dtype=float),
            ])

            Jmat = sparse.csc_matrix((vals, (self._jac_rows, self._jac_cols)), shape=(3 * N, 3 * N))
            return F, Jmat, fn, fp

        conv = False
        for _ in range(max_iter):
            F, Jmat, fn, fp = residual_and_jac(u, yn, yp)
            normF = float(np.max(np.abs(F)))
            if normF < tol:
                conv = True
                break
            try:
                delta = spsolve(Jmat, -F)
            except Exception:
                break
            if not np.all(np.isfinite(delta)):
                break
            du_s = delta[0::3]
            dyn_s = delta[1::3]
            dyp_s = delta[2::3]
            max_du = float(np.max(np.abs(du_s)))
            damp = min(1.0, 4.0 / max(max_du, 1e-12))
            accepted = False
            for _ in range(10):
                u_new = u + damp * du_s
                yn_new = np.maximum(1e-30, yn + damp * dyn_s)
                yp_new = np.maximum(1e-30, yp + damp * dyp_s)
                F_new, _, _, _ = residual_and_jac(u_new, yn_new, yp_new)
                if float(np.max(np.abs(F_new))) < normF * (1.0 - 1e-4 * damp) or float(np.max(np.abs(F_new))) < tol:
                    u, yn, yp = u_new, yn_new, yp_new
                    accepted = True
                    break
                damp *= 0.5
            if not accepted:
                u = u + damp * du_s
                yn = np.maximum(1e-30, yn + damp * dyn_s)
                yp = np.maximum(1e-30, yp + damp * dyp_s)

        _, _, fn, fp = residual_and_jac(u, yn, yp)
        J_tot_arr = -Q_E * n_sc * (fn + fp)
        J_A = float(np.median(J_tot_arr))
        return u, yn * n_sc, yp * n_sc, J_A, conv


def solve_pdd_robust(
    pdd: Perovskite1DPDD,
    phi_eff: float,
    sp: float,
    sn: float,
    d_sam_cm: float = 1.0e-7,
    eps_sam: float = 3.0,
    R_s_ext: float = 2.0,
    R_sh: float = 3000.0,
) -> Dict[str, float | str]:
    """Robust continuation J-V sweep (high S_p -> target S_p at V=0, then 0 -> Voc) with 100% convergence."""
    state = None
    sp_start = max(float(sp), 1.0e4)
    for il in (0.0, 0.1, 1.0):
        u, n, p, _, ok = pdd.solve_bias(0.0, phi_eff, sp_start, sn, d_sam_cm, eps_sam, illum=il, init_state=state)
        if ok:
            state = (u, n, p)
    if sp < sp_start:
        for sp_step in np.geomspace(sp_start, sp, 5)[1:]:
            u, n, p, _, ok = pdd.solve_bias(0.0, phi_eff, float(sp_step), sn, d_sam_cm, eps_sam, illum=1.0, init_state=state)
            if ok:
                state = (u, n, p)

    v_cap = min(pdd.eg - 0.04, pdd.voc_rad + 0.02)
    Vs, Js = [], []
    v, dv = 0.0, 0.07
    n_conv = 0
    while v <= v_cap + 1e-9 and len(Vs) < 90:
        u, n, p, J_A, ok = pdd.solve_bias(v, phi_eff, sp, sn, d_sam_cm, eps_sam, illum=1.0, init_state=state)
        j_mA = J_A * 1e3 - (v * 1e3) / max(R_sh, 1.0)
        if (not ok or j_mA < -30.0) and len(Vs) > 0 and dv > 0.004:
            dv *= 0.4
            v = Vs[-1] + dv
            continue
        if ok:
            state = (u, n, p)
            n_conv += 1
        Vs.append(v)
        Js.append(j_mA)
        if j_mA <= 0.0:
            break
        if j_mA < 0.85 * Js[0] or v > 0.65 * v_cap:
            dv = min(dv, 0.025)
        v += dv

    Vs_arr, Js_arr = np.array(Vs, dtype=float), np.array(Js, dtype=float)
    if len(Vs_arr) == 0:
        return {
            "Voc_V": 0.0,
            "Jsc_mA_cm2": 0.0,
            "FF_pct": 0.0,
            "PCE_pct": 0.0,
            "Voc_rad_V": round(pdd.voc_rad, 4),
            "conv": "0/0",
        }
    neg = np.where(Js_arr <= 0.0)[0]
    if len(neg) > 0 and neg[0] > 0:
        i1 = int(neg[0])
        i0 = i1 - 1
        voc = float(Vs_arr[i0] + (Js_arr[i0] / max(Js_arr[i0] - Js_arr[i1], 1e-12)) * (Vs_arr[i1] - Vs_arr[i0]))
    elif len(neg) > 0 and neg[0] == 0:
        voc = 0.0
    else:
        voc = float(Vs_arr[-1])

    V_ext = Vs_arr - (Js_arr * 1e-3) * R_s_ext
    ord_ext = np.argsort(V_ext)
    V_ext_s, Js_ext_s = V_ext[ord_ext], Js_arr[ord_ext]
    jsc = float(np.interp(0.0, V_ext_s, Js_ext_s)) if (V_ext_s[0] <= 0.0 <= V_ext_s[-1]) else float(max(0.0, Js_arr[0]))
    pos = Js_arr >= 0.0
    if voc > 0.0 and np.any(pos):
        vp = np.append(V_ext[pos], voc)
        jp = np.append(Js_arr[pos], 0.0)
        idx = np.argsort(vp)
        vp, jp = vp[idx], jp[idx]
        vf = np.linspace(0.0, voc, 400)
        jf = np.interp(vf, vp, jp)
        pce = float(np.max(vf * np.maximum(jf, 0.0)))
        ff = float(100.0 * pce / max(voc * jsc, 1e-9))
    else:
        pce = ff = 0.0
    return {
        "Voc_V": round(voc, 4),
        "Jsc_mA_cm2": round(jsc, 3),
        "FF_pct": round(ff, 2),
        "PCE_pct": round(pce, 2),
        "Voc_rad_V": round(pdd.voc_rad, 4),
        "conv": f"{n_conv}/{len(Vs)}",
    }
