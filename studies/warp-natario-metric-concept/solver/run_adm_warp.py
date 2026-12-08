"""3+1 ADM Numerical Relativity Solver for Study: warp-natario-metric-concept.

Computes exact 4th-order central finite-difference ADM 3+1 quantities (alpha=1,
flat spatial slices gamma_ij=delta_ij, shift beta^i=-X^i, K_ij, expansion theta=div(X),
Eulerian energy density T_00 = (K^2 - K_ij K^ij)/(16*pi)) on 3 axisymmetric grids
(L1 120x60, L2 200x100, L3 280x140) and revolves production fields to 3D VTU meshes.

Models solved (R = 100 m, baseline Delta = 10 m -> sigma*R = 10):
  1. Alcubierre warp metric (v_s = 1.0 c, 1.5 c, 0.5 c + Pfenning-Ford Delta sweep)
  2. Natario divergence-free warp metric (div(X) = 0, pure shear, same R, Delta, v_s)
  3. Causality & apparent event horizon analysis (v_s = 0.5 c vs 1.5 c)
  4. Bobrick-Martire (2021) subluminal positive-energy thick shell (WEC >= 0)
  5. Lagrangian streamline & vertical-slice chevron transport (warp_grid_chevrons.json)
"""
import json
import math
import os
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
import vtk
from vtk.util import numpy_support

STUDY_ROOT = r"."
RES_DIR = os.path.join(STUDY_ROOT, "solver", "results")
os.makedirs(RES_DIR, exist_ok=True)

# Physical constants for geometric -> SI conversion (G = c = 1 in meters)
G_SI = 6.67430e-11          # m^3 kg^-1 s^-2
C_SI = 299792458.0          # m s^-1
M_SUN_KG = 1.98847e30       # kg
M_JUP_KG = 1.89813e27       # kg
R_G_SUN_M = G_SI * M_SUN_KG / (C_SI ** 2)  # 1476.625038 m = 1 M_sun in geometric meters
J_PER_M_GEOM = (C_SI ** 4) / G_SI          # Joules per geometric meter of energy

R_BUBBLE = 100.0            # m
DELTA_BASE = 10.0           # m (sigma = 1/Delta = 0.1 m^-1 -> sigma*R = 10)
DOMAIN_HALF = 240.0         # m (x in [-240, 240], rho in [0, 240])


def f_alcubierre(r, R=R_BUBBLE, delta=DELTA_BASE):
    sig = 1.0 / delta
    denom = 2.0 * np.tanh(sig * R)
    return (np.tanh(sig * (r + R)) - np.tanh(sig * (r - R))) / denom


def df_alcubierre_dr(r, R=R_BUBBLE, delta=DELTA_BASE):
    sig = 1.0 / delta
    denom = 2.0 * np.tanh(sig * R)
    s1 = 1.0 / np.cosh(np.clip(sig * (r + R), -50.0, 50.0)) ** 2
    s2 = 1.0 / np.cosh(np.clip(sig * (r - R), -50.0, 50.0)) ** 2
    return sig * (s1 - s2) / denom


def shift_alcubierre(x, rho, v_s=1.0, R=R_BUBBLE, delta=DELTA_BASE):
    r = np.sqrt(x ** 2 + rho ** 2)
    Xx = v_s * f_alcubierre(r, R, delta)
    Xrho = np.zeros_like(Xx)
    return Xx, Xrho


def shift_natario(x, rho, v_s=1.0, R=R_BUBBLE, delta=DELTA_BASE):
    """Exact Natario (2002) axisymmetric divergence-free shift vector:
       n(r) = 0.5 * f(r)
       X_x   = v_s * [2*n(r) + r * n'(r) * (rho^2 / r^2)]
       X_rho = -v_s * r * n'(r) * (x * rho / r^2)
    """
    r2 = x ** 2 + rho ** 2
    r = np.sqrt(r2)
    safe_r2 = np.where(r2 > 1e-18, r2, 1.0)
    n = 0.5 * f_alcubierre(r, R, delta)
    dn = 0.5 * df_alcubierre_dr(r, R, delta)
    r_dn = np.where(r > 1e-12, r * dn, 0.0)
    Xx = v_s * (2.0 * n + r_dn * (rho ** 2 / safe_r2))
    Xrho = -v_s * r_dn * (x * rho / safe_r2)
    return Xx, Xrho


def d4_axis(arr, h, axis):
    """4th-order central finite difference (with 4th-order one-sided at boundaries)."""
    out = np.empty_like(arr)
    if axis == 0:
        out[2:-2, :] = (-arr[4:, :] + 8.0 * arr[3:-1, :] - 8.0 * arr[1:-3, :] + arr[:-4, :]) / (12.0 * h)
        out[0, :] = (-25.0 * arr[0, :] + 48.0 * arr[1, :] - 36.0 * arr[2, :] + 16.0 * arr[3, :] - 3.0 * arr[4, :]) / (12.0 * h)
        out[1, :] = (-3.0 * arr[0, :] - 10.0 * arr[1, :] + 18.0 * arr[2, :] - 6.0 * arr[3, :] + arr[4, :]) / (12.0 * h)
        out[-2, :] = (-arr[-5, :] + 6.0 * arr[-4, :] - 18.0 * arr[-3, :] + 10.0 * arr[-2, :] + 3.0 * arr[-1, :]) / (12.0 * h)
        out[-1, :] = (3.0 * arr[-5, :] - 16.0 * arr[-4, :] + 36.0 * arr[-3, :] - 48.0 * arr[-2, :] + 25.0 * arr[-1, :]) / (12.0 * h)
    else:
        out[:, 2:-2] = (-arr[:, 4:] + 8.0 * arr[:, 3:-1] - 8.0 * arr[:, 1:-3] + arr[:, :-4]) / (12.0 * h)
        out[:, 0] = (-25.0 * arr[:, 0] + 48.0 * arr[:, 1] - 36.0 * arr[:, 2] + 16.0 * arr[:, 3] - 3.0 * arr[:, 4]) / (12.0 * h)
        out[:, 1] = (-3.0 * arr[:, 0] - 10.0 * arr[:, 1] + 18.0 * arr[:, 2] - 6.0 * arr[:, 3] + arr[:, 4]) / (12.0 * h)
        out[:, -2] = (-arr[:, -5] + 6.0 * arr[:, -4] - 18.0 * arr[:, -3] + 10.0 * arr[:, -2] + 3.0 * arr[:, -1]) / (12.0 * h)
        out[:, -1] = (3.0 * arr[:, -5] - 16.0 * arr[:, -4] + 36.0 * arr[:, -3] - 48.0 * arr[:, -2] + 25.0 * arr[:, -1]) / (12.0 * h)
    return out


def compute_adm_fields(nx, nrho, shift_fn, v_s=1.0, R=R_BUBBLE, delta=DELTA_BASE):
    x1d = np.linspace(-DOMAIN_HALF, DOMAIN_HALF, nx)
    rho1d = np.linspace(0.0, DOMAIN_HALF, nrho)
    dx = x1d[1] - x1d[0]
    drho = rho1d[1] - rho1d[0]
    X, RHO = np.meshgrid(x1d, rho1d, indexing="ij")

    Xx, Xrho = shift_fn(X, RHO, v_s=v_s, R=R, delta=delta)

    dXx_dx = d4_axis(Xx, dx, axis=0)
    dXx_drho = d4_axis(Xx, drho, axis=1)
    dXrho_dx = d4_axis(Xrho, dx, axis=0)
    dXrho_drho = d4_axis(Xrho, drho, axis=1)

    # K_phiphi = -X_rho / rho (at rho=0, lim X_rho/rho = dX_rho/drho)
    Xrho_over_rho = np.empty_like(Xrho)
    Xrho_over_rho[:, 1:] = Xrho[:, 1:] / RHO[:, 1:]
    Xrho_over_rho[:, 0] = dXrho_drho[:, 0]

    K_xx = -dXx_dx
    K_rr = -dXrho_drho
    K_pp = -Xrho_over_rho
    K_xr = -0.5 * (dXx_drho + dXrho_dx)

    K_trace = K_xx + K_rr + K_pp
    theta = -K_trace  # div(X)
    K_sq = K_xx ** 2 + K_rr ** 2 + K_pp ** 2 + 2.0 * (K_xr ** 2)
    K_norm = np.sqrt(K_sq)
    T_00 = (K_trace ** 2 - K_sq) / (16.0 * np.pi)

    # 3D cylindrical volume integral: int T_00 * 2*pi*rho drho dx (trapezoidal / Simpson)
    integrand = T_00 * (2.0 * np.pi * RHO)
    E_geom = float(np.trapezoid(np.trapezoid(integrand, rho1d, axis=1), x1d, axis=0))

    return {
        "x1d": x1d, "rho1d": rho1d, "X": X, "RHO": RHO,
        "Xx": Xx, "Xrho": Xrho,
        "theta": theta, "K_norm": K_norm, "T_00": T_00,
        "E_geom_m": E_geom,
        "E_M_sun": E_geom / R_G_SUN_M,
        "E_J": E_geom * J_PER_M_GEOM,
        "T00_min": float(np.min(T_00)),
        "T00_max": float(np.max(T_00)),
        "theta_abs_max": float(np.max(np.abs(theta))),
        "K_norm_max": float(np.max(K_norm)),
    }


def compute_bobrick_martire_shell(nx, nrho, v_s=0.5, R_in=90.0, R_out=110.0, M_shell_geom=27.78):
    """Bobrick-Martire (2021) subluminal positive-energy thick spherical shell:
       Positive rest-mass density rho_0(r) >= 0 inside [R_in, R_out] (smooth raised cosine),
       flat Minkowski cabin inside r < R_in, WEC/NEC satisfied everywhere (T_00 >= 0),
       total energy E(v_s) = gamma(v_s) * M_shell.
    """
    x1d = np.linspace(-DOMAIN_HALF, DOMAIN_HALF, nx)
    rho1d = np.linspace(0.0, DOMAIN_HALF, nrho)
    X, RHO = np.meshgrid(x1d, rho1d, indexing="ij")
    r = np.sqrt(X ** 2 + RHO ** 2)

    # Smooth C^2 positive density profile inside [R_in, R_out]
    s = np.clip((r - R_in) / (R_out - R_in), 0.0, 1.0)
    raw = np.where((r > R_in) & (r < R_out), np.sin(np.pi * s) ** 2, 0.0)
    # Normalize exact 3D volume integral to M_shell_geom
    vol_int = float(np.trapezoid(np.trapezoid(raw * 2.0 * np.pi * RHO, rho1d, axis=1), x1d, axis=0))
    gamma = 1.0 / math.sqrt(1.0 - v_s ** 2)
    T_00 = (gamma * M_shell_geom / vol_int) * raw
    E_geom = float(np.trapezoid(np.trapezoid(T_00 * 2.0 * np.pi * RHO, rho1d, axis=1), x1d, axis=0))

    # Inner cabin lapse alpha_in = 1 - M_shell / R_eff (weak-field exact interior potential)
    R_eff = 0.5 * (R_in + R_out)
    alpha_in = 1.0 - M_shell_geom / R_eff

    return {
        "x1d": x1d, "rho1d": rho1d, "X": X, "RHO": RHO,
        "T_00": T_00,
        "E_geom_m": E_geom,
        "E_M_sun": E_geom / R_G_SUN_M,
        "E_J": E_geom * J_PER_M_GEOM,
        "T00_min": float(np.min(T_00)),
        "T00_max": float(np.max(T_00)),
        "gamma": gamma,
        "alpha_in": alpha_in,
    }


def export_revolved_vtu(path, x1d, rho1d, fields_2d, n_phi=48):
    """Revolve axisymmetric (x, rho) grid cleanly around the x-axis into a 3D structured->unstructured VTU."""
    # Use a compact radial/axial window [-180, 180] x [0, 180] for crisp, fast 3D VTU
    ix = np.where((x1d >= -180.0) & (x1d <= 180.0))[0][::4]
    ir = np.where((rho1d >= 0.0) & (rho1d <= 180.0))[0][::4]
    xs = x1d[ix]
    rs = rho1d[ir]
    phis = np.linspace(0.0, 2.0 * np.pi, n_phi + 1)

    nx, nr, np_ = len(xs), len(rs), len(phis)
    # Build StructuredGrid (nx, nr, np_) then convert to UnstructuredGrid via AppendFilter or StructuredGrid->VTU
    sg = vtk.vtkStructuredGrid()
    sg.SetDimensions(nx, nr, np_)

    # Vectorized coordinates (Fortran order for VTK StructuredGrid: i varies fastest, then j, then k)
    X3, R3, P3 = np.meshgrid(xs, rs, phis, indexing="ij")
    Y3 = R3 * np.cos(P3)
    Z3 = R3 * np.sin(P3)
    coords = np.column_stack([X3.ravel(order="F"), Y3.ravel(order="F"), Z3.ravel(order="F")]).astype(np.float32)

    pts = vtk.vtkPoints()
    pts.SetData(numpy_support.numpy_to_vtk(coords, deep=True))
    sg.SetPoints(pts)

    for name, arr2d in fields_2d.items():
        sub = arr2d[np.ix_(ix, ir)]
        arr3 = np.repeat(sub[:, :, None], np_, axis=2).ravel(order="F").astype(np.float32)
        v_arr = numpy_support.numpy_to_vtk(arr3, deep=True)
        v_arr.SetName(name)
        sg.GetPointData().AddArray(v_arr)

    # Convert to UnstructuredGrid for standard .vtu export
    app = vtk.vtkAppendFilter()
    app.AddInputData(sg)
    app.MergePointsOn()
    app.Update()

    w = vtk.vtkXMLUnstructuredGridWriter()
    w.SetFileName(path)
    w.SetInputConnection(app.GetOutputPort())
    w.SetDataModeToBinary()
    w.Write()
    ug = app.GetOutput()
    return {"path": path, "points": int(ug.GetNumberOfPoints()), "cells": int(ug.GetNumberOfCells()),
            "bounds_m": [round(float(b), 3) for b in ug.GetBounds()]}


def integrate_chevrons_and_streamlines():
    """Integrate Lagrangian horizontal streamlines and vertical spacetime slice chevrons
    in the ship comoving frame (v_s = 1.0 c) for both Alcubierre and Natario."""
    v_s = 1.0

    def ship_vel(fn, x, rho):
        Xx, Xrho = fn(np.asarray(x), np.asarray(rho), v_s=v_s, R=R_BUBBLE, delta=DELTA_BASE)
        return float(Xx - v_s), float(Xrho)

    out = {"R_m": R_BUBBLE, "Delta_m": DELTA_BASE, "v_s_c": v_s, "alcubierre": {}, "natario": {}}

    for name, fn in [("alcubierre", shift_alcubierre), ("natario", shift_natario)]:
        # 1. Horizontal streamlines seeded at x = +220 m across rho in [-170, 170] m
        streamlines = []
        y_seeds = np.linspace(-165.0, 165.0, 19)
        for y0 in y_seeds:
            sgn = 1.0 if y0 >= 0.0 else -1.0
            r0 = abs(y0)

            def rhs(t, state):
                vx, vr = ship_vel(fn, state[0], abs(state[1]))
                return [vx, sgn * vr if abs(state[1]) > 1e-6 else 0.0]

            sol = solve_ivp(rhs, [0.0, 440.0], [220.0, y0], max_step=2.5, rtol=1e-6, atol=1e-7)
            # Clip to x >= -220 m
            m = sol.y[0] >= -225.0
            streamlines.append({
                "y0_m": round(float(y0), 2),
                "x_m": [round(float(v), 3) for v in sol.y[0][m]],
                "y_m": [round(float(v), 3) for v in sol.y[1][m]],
            })

        # 2. Vertical spacetime slices (chevrons) released at x_start = +220 m, evolved over t_snaps
        # 60 vertical points per slice, 40 time frames from t=0 to t=420 m/c
        y_grid = np.linspace(-175.0, 175.0, 61)
        t_eval = np.linspace(0.0, 420.0, 43)
        slices_x = np.zeros((len(t_eval), len(y_grid)))
        slices_y = np.zeros((len(t_eval), len(y_grid)))
        for j, y0 in enumerate(y_grid):
            sgn = 1.0 if y0 >= 0.0 else -1.0

            def rhs_s(t, state):
                vx, vr = ship_vel(fn, state[0], abs(state[1]))
                return [vx, sgn * vr if abs(state[1]) > 1e-6 else 0.0]

            sol = solve_ivp(rhs_s, [0.0, 420.0], [220.0, y0], t_eval=t_eval, max_step=2.5, rtol=1e-6, atol=1e-7)
            slices_x[:, j] = sol.y[0]
            slices_y[:, j] = sol.y[1]

        out[name] = {
            "streamlines": streamlines,
            "chevron_t_m": [round(float(t), 2) for t in t_eval],
            "chevron_x_m": [[round(float(v), 3) for v in row] for row in slices_x],
            "chevron_y_m": [[round(float(v), 3) for v in row] for row in slices_y],
        }
    return out


def main():
    print("Running 3-grid 3+1 ADM solver (L1 180x90 -> L2 360x180 -> L3 480x240)...")
    grids = [("L1", 180, 90), ("L2", 360, 180), ("L3", 480, 240)]
    conv = []
    prod_alc = prod_nat = None

    for lvl, nx, nr in grids:
        alc = compute_adm_fields(nx, nr, shift_alcubierre, v_s=1.0)
        nat = compute_adm_fields(nx, nr, shift_natario, v_s=1.0)
        if lvl == "L2":
            prod_alc, prod_nat = alc, nat
        rec = {
            "level": lvl, "nx": nx, "nrho": nr, "n_grid_2d": nx * nr,
            "E_alcubierre_geom_m": round(alc["E_geom_m"], 6),
            "E_alcubierre_M_sun": round(alc["E_M_sun"], 6),
            "E_natario_geom_m": round(nat["E_geom_m"], 6),
            "E_natario_M_sun": round(nat["E_M_sun"], 6),
            "E_ratio_natario_over_alcubierre": round(nat["E_geom_m"] / alc["E_geom_m"], 5),
            "T00_min_alcubierre": round(alc["T00_min"], 8),
            "T00_min_natario": round(nat["T00_min"], 8),
            "theta_max_alcubierre": round(alc["theta_abs_max"], 8),
            "theta_max_natario": round(nat["theta_abs_max"], 10),
            "div_ratio_nat_over_alc": float(nat["theta_abs_max"] / alc["theta_abs_max"]),
        }
        conv.append(rec)
        print(f"  {lvl} ({nx}x{nr}): E_alc={alc['E_geom_m']:.4f} m ({alc['E_M_sun']:.5f} M_sun), "
              f"E_nat={nat['E_geom_m']:.4f} m ({nat['E_M_sun']:.5f} M_sun), "
              f"div_ratio={rec['div_ratio_nat_over_alc']:.2e}")

    # Analytical Alcubierre theta check on L2
    X, RHO = prod_alc["X"], prod_alc["RHO"]
    r_grid = np.sqrt(X ** 2 + RHO ** 2)
    theta_alc_exact = np.where(r_grid > 1e-12, (X / np.where(r_grid > 1e-12, r_grid, 1.0)) * df_alcubierre_dr(r_grid), 0.0)
    theta_alc_err_pct = float(np.max(np.abs(prod_alc["theta"] - theta_alc_exact)) / np.max(np.abs(theta_alc_exact)) * 100.0)

    # Pfenning-Ford wall thickness sweep Delta = 2..40 m on L2 (plus fine 280x140 for thin Delta=2..5 m)
    print("Running Pfenning-Ford wall-thickness sweep...")
    deltas = [2.0, 3.0, 5.0, 7.0, 10.0, 15.0, 20.0, 30.0, 40.0]
    pf_sweep = []
    for d in deltas:
        nx_s, nr_s = (520, 260) if d <= 5.0 else (360, 180)
        a = compute_adm_fields(nx_s, nr_s, shift_alcubierre, v_s=1.0, R=R_BUBBLE, delta=d)
        n = compute_adm_fields(nx_s, nr_s, shift_natario, v_s=1.0, R=R_BUBBLE, delta=d)
        # Exact smooth-tanh thin-wall formula: E_thin = -(1/36) * v_s^2 * R^2 / Delta
        e_thin = -(1.0 / 36.0) * (1.0 ** 2) * (R_BUBBLE ** 2) / d
        # Pfenning-Ford piecewise-linear formula: E_PF = -(1/12) * v_s^2 * R^2 / Delta
        e_pf_linear = -(1.0 / 12.0) * (1.0 ** 2) * (R_BUBBLE ** 2) / d
        pf_sweep.append({
            "Delta_m": d, "sigma_R": round(R_BUBBLE / d, 3),
            "E_alcubierre_geom_m": round(a["E_geom_m"], 6),
            "E_alcubierre_M_sun": round(a["E_M_sun"], 6),
            "E_natario_geom_m": round(n["E_geom_m"], 6),
            "E_natario_M_sun": round(n["E_M_sun"], 6),
            "E_thin_tanh_geom_m": round(e_thin, 6),
            "E_thin_tanh_M_sun": round(e_thin / R_G_SUN_M, 6),
            "E_pf_linear_geom_m": round(e_pf_linear, 6),
            "diff_vs_thin_tanh_pct": round(abs(a["E_geom_m"] - e_thin) / abs(e_thin) * 100.0, 4),
        })

    # Causality / Apparent Horizon analysis at v_s = 0.5 c and v_s = 1.5 c
    print("Running causality & apparent horizon analysis...")
    x_axis = np.linspace(-200.0, 200.0, 801)
    f_ax = f_alcubierre(np.abs(x_axis), R_BUBBLE, DELTA_BASE)
    horizon_data = {}
    for vs_lbl, vs in [("subluminal_0p5c", 0.5), ("luminal_1p0c", 1.0), ("superluminal_1p5c", 1.5)]:
        v_plus = vs * (f_ax - 1.0) + 1.0   # forward null ray in ship frame
        v_minus = vs * (f_ax - 1.0) - 1.0  # backward null ray in ship frame
        # Find root of v_plus = 0 on x > 0 (front wall)
        has_horizon = bool(np.min(v_plus) <= 0.0)
        r_h_num = None
        r_h_exact = None
        if has_horizon and vs > 1.0:
            # Numerical zero crossing on x_axis >= 0
            pos_mask = x_axis >= 0.0
            xp = x_axis[pos_mask]
            vp = v_plus[pos_mask]
            idx_c = int(np.where(vp <= 0.0)[0][0])
            # Linear interp between idx_c-1 and idx_c
            x0, x1 = xp[idx_c - 1], xp[idx_c]
            y0, y1 = vp[idx_c - 1], vp[idx_c]
            r_h_num = float(x0 - y0 * (x1 - x0) / (y1 - y0))
            # Exact root of f(r) = 1 - 1/vs
            r_h_exact = float(brentq(lambda r: f_alcubierre(r, R_BUBBLE, DELTA_BASE) - (1.0 - 1.0 / vs), 0.0, 200.0))
        horizon_data[vs_lbl] = {
            "v_s_c": vs,
            "has_apparent_horizon": has_horizon,
            "r_horizon_num_m": round(r_h_num, 5) if r_h_num is not None else None,
            "r_horizon_exact_m": round(r_h_exact, 5) if r_h_exact is not None else None,
            "r_horizon_err_pct": round(abs(r_h_num - r_h_exact) / r_h_exact * 100.0, 5) if r_h_num is not None else 0.0,
            "min_v_plus_c": round(float(np.min(v_plus)), 5),
        }

    # Save axial lightcone profile for chart 3
    np.savez_compressed(
        os.path.join(RES_DIR, "lightcone_profiles.npz"),
        x_m=x_axis,
        v_plus_0p5c=0.5 * (f_ax - 1.0) + 1.0,
        v_minus_0p5c=0.5 * (f_ax - 1.0) - 1.0,
        v_plus_1p5c=1.5 * (f_ax - 1.0) + 1.0,
        v_minus_1p5c=1.5 * (f_ax - 1.0) - 1.0,
    )

    # Bobrick-Martire (2021) positive-energy subluminal shell (same rest-mass magnitude as |E_Alcubierre| at v_s=1c)
    print("Running Bobrick-Martire positive-energy shell & velocity sweep...")
    M_bm_rest_geom = abs(prod_alc["E_geom_m"])  # 27.78 m (~0.0188 M_sun) for direct apples-to-apples scale
    bm_0p1 = compute_bobrick_martire_shell(360, 180, v_s=0.1, M_shell_geom=M_bm_rest_geom)
    bm_0p5 = compute_bobrick_martire_shell(360, 180, v_s=0.5, M_shell_geom=M_bm_rest_geom)

    vel_sweep = []
    for vs in [0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0, 1.5, 2.0]:
        e_alc_v = prod_alc["E_geom_m"] * (vs ** 2)
        e_nat_v = prod_nat["E_geom_m"] * (vs ** 2)
        e_bm_v = (M_bm_rest_geom / math.sqrt(1.0 - vs ** 2)) if vs < 1.0 else None
        vel_sweep.append({
            "v_s_c": vs,
            "E_alcubierre_M_sun": round(e_alc_v / R_G_SUN_M, 6),
            "E_natario_M_sun": round(e_nat_v / R_G_SUN_M, 6),
            "E_bobrick_martire_M_sun": round(e_bm_v / R_G_SUN_M, 6) if e_bm_v is not None else None,
        })

    # Save axial/wall theta & shear profiles for Chart 1
    # Profile along x-axis (rho=0) and along radial line at 45 deg (where both theta and shear peak!)
    r_line = np.linspace(-180.0, 180.0, 361)
    ix_mid = np.argmin(np.abs(prod_alc["rho1d"] - 0.0))
    # 45 deg ray: x = s/sqrt(2), rho = |s|/sqrt(2)
    from scipy.interpolate import RegularGridInterpolator
    interp_a_th = RegularGridInterpolator((prod_alc["x1d"], prod_alc["rho1d"]), prod_alc["theta"])
    interp_a_k = RegularGridInterpolator((prod_alc["x1d"], prod_alc["rho1d"]), prod_alc["K_norm"])
    interp_n_th = RegularGridInterpolator((prod_nat["x1d"], prod_nat["rho1d"]), prod_nat["theta"])
    interp_n_k = RegularGridInterpolator((prod_nat["x1d"], prod_nat["rho1d"]), prod_nat["K_norm"])
    pts_45 = np.column_stack([r_line / math.sqrt(2.0), np.abs(r_line) / math.sqrt(2.0)])
    np.savez_compressed(
        os.path.join(RES_DIR, "wall_profiles.npz"),
        x_axis_m=prod_alc["x1d"],
        theta_alc_axis=prod_alc["theta"][:, ix_mid],
        theta_nat_axis=prod_nat["theta"][:, ix_mid],
        K_alc_axis=prod_alc["K_norm"][:, ix_mid],
        K_nat_axis=prod_nat["K_norm"][:, ix_mid],
        s_45_m=r_line,
        theta_alc_45=interp_a_th(pts_45),
        theta_nat_45=interp_n_th(pts_45),
        K_alc_45=interp_a_k(pts_45),
        K_nat_45=interp_n_k(pts_45),
    )

    # Export 3D revolved VTUs
    print("Exporting 3D revolved VTU meshes...")
    vtu_alc = export_revolved_vtu(
        os.path.join(RES_DIR, "alcubierre_3d.vtu"),
        prod_alc["x1d"], prod_alc["rho1d"],
        {"theta": prod_alc["theta"], "K_norm": prod_alc["K_norm"], "T_00": prod_alc["T_00"]},
    )
    vtu_nat = export_revolved_vtu(
        os.path.join(RES_DIR, "natario_3d.vtu"),
        prod_nat["x1d"], prod_nat["rho1d"],
        {"theta": prod_nat["theta"], "K_norm": prod_nat["K_norm"], "T_00": prod_nat["T_00"]},
    )
    vtu_bm = export_revolved_vtu(
        os.path.join(RES_DIR, "bobrick_martire_3d.vtu"),
        bm_0p5["x1d"], bm_0p5["rho1d"],
        {"T_00": bm_0p5["T_00"]},
    )

    # Export Lagrangian streamlines & chevrons for Blender Agent
    print("Integrating Lagrangian streamlines & spacetime slice chevrons...")
    chevrons = integrate_chevrons_and_streamlines()
    chev_path = os.path.join(RES_DIR, "warp_grid_chevrons.json")
    with open(chev_path, "w") as f:
        json.dump(chevrons, f)
    print(f"Wrote {chev_path} ({os.path.getsize(chev_path)/1024:.1f} KB)")

    # Write cases.json
    c_l1, c_l2, c_l3 = conv[0], conv[1], conv[2]
    cases_payload = {
        "study": "warp-natario-metric-concept",
        "solver": "3+1 ADM Axisymmetric 4th-Order Finite-Difference Numerical Relativity (NumPy/SciPy)",
        "units": "Geometric units G = c = 1 (meters), with SI solar-mass M_sun (R_g_sun = 1476.625 m) and Joules",
        "baseline_parameters": {
            "R_m": R_BUBBLE,
            "Delta_m": DELTA_BASE,
            "sigma_R": R_BUBBLE / DELTA_BASE,
            "v_s_c": 1.0,
            "domain_m": [-DOMAIN_HALF, DOMAIN_HALF],
        },
        "baseline_L2_comparison": {
            "alcubierre": {
                "E_geom_m": c_l2["E_alcubierre_geom_m"],
                "E_M_sun": c_l2["E_alcubierre_M_sun"],
                "E_M_jupiter": round(c_l2["E_alcubierre_M_sun"] * (M_SUN_KG / M_JUP_KG), 3),
                "E_J": prod_alc["E_J"],
                "T00_min": c_l2["T00_min_alcubierre"],
                "theta_abs_max": c_l2["theta_max_alcubierre"],
                "theta_vs_exact_err_pct": round(theta_alc_err_pct, 5),
                "WEC_satisfied": prod_alc["T00_min"] >= -1e-12,
            },
            "natario": {
                "E_geom_m": c_l2["E_natario_geom_m"],
                "E_M_sun": c_l2["E_natario_M_sun"],
                "E_M_jupiter": round(c_l2["E_natario_M_sun"] * (M_SUN_KG / M_JUP_KG), 3),
                "E_J": prod_nat["E_J"],
                "E_ratio_vs_alcubierre": c_l2["E_ratio_natario_over_alcubierre"],
                "T00_min": c_l2["T00_min_natario"],
                "theta_abs_max": c_l2["theta_max_natario"],
                "div_ratio_vs_alcubierre": c_l2["div_ratio_nat_over_alc"],
                "K_norm_max": round(prod_nat["K_norm_max"], 6),
                "WEC_satisfied": prod_nat["T00_min"] >= -1e-12,
            },
            "bobrick_martire_0p5c": {
                "R_in_m": 90.0,
                "R_out_m": 110.0,
                "v_s_c": 0.5,
                "gamma": round(bm_0p5["gamma"], 6),
                "alpha_in": round(bm_0p5["alpha_in"], 6),
                "E_geom_m": round(bm_0p5["E_geom_m"], 6),
                "E_M_sun": round(bm_0p5["E_M_sun"], 6),
                "E_J": bm_0p5["E_J"],
                "T00_min": round(bm_0p5["T00_min"], 8),
                "T00_max": round(bm_0p5["T00_max"], 8),
                "WEC_satisfied": bm_0p5["T00_min"] >= 0.0,
            },
            "bobrick_martire_0p1c": {
                "v_s_c": 0.1,
                "gamma": round(bm_0p1["gamma"], 6),
                "E_M_sun": round(bm_0p1["E_M_sun"], 6),
                "WEC_satisfied": bm_0p1["T00_min"] >= 0.0,
            },
        },
        "grid_convergence": {
            "levels": conv,
            "shift_E_alcubierre_L2_to_L3_pct": round(abs(c_l3["E_alcubierre_geom_m"] - c_l2["E_alcubierre_geom_m"]) / abs(c_l3["E_alcubierre_geom_m"]) * 100.0, 5),
            "shift_E_natario_L2_to_L3_pct": round(abs(c_l3["E_natario_geom_m"] - c_l2["E_natario_geom_m"]) / abs(c_l3["E_natario_geom_m"]) * 100.0, 5),
            "shift_T00_max_alcubierre_L2_to_L3_pct": round(abs(c_l3["T00_min_alcubierre"] - c_l2["T00_min_alcubierre"]) / abs(c_l3["T00_min_alcubierre"]) * 100.0, 5),
            "shift_T00_max_natario_L2_to_L3_pct": round(abs(c_l3["T00_min_natario"] - c_l2["T00_min_natario"]) / abs(c_l3["T00_min_natario"]) * 100.0, 5),
        },
        "pfenning_ford_wall_sweep": pf_sweep,
        "velocity_sweep": vel_sweep,
        "causality_horizons": horizon_data,
        "vtu_exports": {
            "alcubierre_3d": vtu_alc,
            "natario_3d": vtu_nat,
            "bobrick_martire_3d": vtu_bm,
        },
        "chevrons_json": chev_path,
    }
    cases_path = os.path.join(RES_DIR, "cases.json")
    with open(cases_path, "w") as f:
        json.dump(cases_payload, f, indent=2)
    print("Wrote", cases_path)


if __name__ == "__main__":
    main()
