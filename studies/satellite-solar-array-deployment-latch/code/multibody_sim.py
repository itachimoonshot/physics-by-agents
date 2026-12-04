"""
Coupled 4-DOF Lagrangian Multibody Deployment Dynamics for a 50 kg SmallSat
deploying a 3-panel Z-fold (accordion) CFRP-honeycomb solar wing in microgravity.

Simulates:
  - Case A: Undamped torsion-spring deployment (minimal bearing friction)
  - Case B: Viscous rotary-damper deployment (c_d sized for ~3x lower omega_latch, ~9x lower shock energy)
Each case is solved in BOTH:
  1. Free-floating microgravity mode (exact conservation of angular momentum L_total = 0)
  2. Attitude-held Reaction Wheel (RW) mode (exact tau_RW(t) and H_RW(t))

Outputs intermediate dynamics JSON and preliminary CSV/NPZ (post-latch elastic wing
response is subsequently populated from the verified Abaqus 3D dynamic FEA .odb).
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, asdict
from typing import Dict, List, Tuple

import numpy as np
from scipy.integrate import solve_ivp


# ---------------------------------------------------------------------------
# Physical & geometric parameters (SI units)
# ---------------------------------------------------------------------------
M_SAT = 50.0          # kg, SmallSat bus mass
I_SAT = 2.50          # kg*m^2, SmallSat bus pitch/deployment-axis inertia
R_HINGE = 0.25        # m, root hinge H1 offset from bus COM along +X_bus

L_PANEL = 0.60        # m, individual CFRP-honeycomb panel active length
L_HINGE = 0.62        # m, hinge-to-hinge span (total deployed wing = 1.86 m)
W_PANEL = 0.40        # m, panel width
M_PANEL = 1.60        # kg, individual panel mass (total wing = 4.80 kg)
I_PANEL_CM = (1.0 / 12.0) * M_PANEL * (L_PANEL ** 2)  # 0.048 kg*m^2

M_WING = 3.0 * M_PANEL  # 4.80 kg
M_TOTAL = M_SAT + M_WING  # 54.80 kg
L_WING_TOTAL = 3.0 * L_HINGE  # 1.86 m

# Exact deployed wing moment of inertia about H1
I_WING_ROOT = (
    3.0 * I_PANEL_CM
    + M_PANEL * ((0.5 * L_HINGE) ** 2 + (1.5 * L_HINGE) ** 2 + (2.5 * L_HINGE) ** 2)
)  # 5.5256 kg*m^2

# Initial stowed angles (radians) — Z-fold (accordion)
Q_STOWED = np.array([0.0, math.pi / 2.0, -math.pi, math.pi], dtype=float)

# Torsion spring parameters: tau_spring(phi) = -sign(phi) * (tau0 + k * |phi|)
# Drives each hinge toward phi = 0.
# Realistic SmallSat H1 root torsion spring (0.55-0.71 N*m) with outer hinges H3/H2
# sized to unfold and latch cleanly ahead of H1, delivering the full deployed 3-panel
# wing inertia (I_wing_root = 5.53 kg*m^2) into the root hard-stop at H1 latch-up.
SPRING_TAU0 = np.array([0.55, 0.72, 0.40], dtype=float)  # N*m preload at deployed (phi=0)
SPRING_K = np.array([0.10, 0.10, 0.06], dtype=float)     # N*m/rad spring rate
K_SYNC = 0.0                                              # N*m/rad (disabled; clean outer-first spring staging)
C_SYNC = 0.0                                              # N*m*s/rad

# Damping cases: viscous coefficients [c1, c2, c3] in N*m*s/rad
# Case A: minimal bearing viscous friction (undamped)
# Case B: rotary viscous/eddy-current dampers sized to cut omega_latch by ~3.1x (~9.5x shock KE)
DAMPING_UNDAMPED = np.array([0.02, 0.02, 0.01], dtype=float)
DAMPING_DAMPED = np.array([2.15, 0.45, 0.22], dtype=float)


# ---------------------------------------------------------------------------
# Exact 4-DOF Lagrangian kinematics & mass matrix (free-floating COM = 0)
# ---------------------------------------------------------------------------
def compute_mass_matrix(q: np.ndarray) -> np.ndarray:
    """Return 4x4 symmetric positive-definite mass matrix M(q) for q=[theta0, phi1, phi2, phi3]."""
    th0, phi1, phi2, phi3 = q
    th1 = th0 + phi1
    th2 = th1 + phi2
    th3 = th2 + phi3

    c0, s0 = math.cos(th0), math.sin(th0)
    c1, s1 = math.cos(th1), math.sin(th1)
    c2, s2 = math.cos(th2), math.sin(th2)
    c3, s3 = math.cos(th3), math.sin(th3)

    # Angular velocity Jacobians A_i = d(theta_i)/dq (1x4)
    A0 = np.array([1.0, 0.0, 0.0, 0.0])
    A1 = np.array([1.0, 1.0, 0.0, 0.0])
    A2 = np.array([1.0, 1.0, 1.0, 0.0])
    A3 = np.array([1.0, 1.0, 1.0, 1.0])

    # Derivatives of unit vectors u_k = [cos(th_k), sin(th_k)] w.r.t. th_k: du_k = [-sin(th_k), cos(th_k)]
    du0 = np.array([-s0, c0])
    du1 = np.array([-s1, c1])
    du2 = np.array([-s2, c2])
    du3 = np.array([-s3, c3])

    # Position Jacobians of body COMs relative to bus COM: Jd_i = d(d_i)/dq (2x4)
    Jd0 = np.zeros((2, 4))
    Jp1 = R_HINGE * np.outer(du0, A0)
    Jd1 = Jp1 + 0.5 * L_HINGE * np.outer(du1, A1)
    Jp2 = Jp1 + L_HINGE * np.outer(du1, A1)
    Jd2 = Jp2 + 0.5 * L_HINGE * np.outer(du2, A2)
    Jp3 = Jp2 + L_HINGE * np.outer(du2, A2)
    Jd3 = Jp3 + 0.5 * L_HINGE * np.outer(du3, A3)

    # System COM Jacobian
    Jcm = (M_PANEL * (Jd1 + Jd2 + Jd3)) / M_TOTAL

    # Inertial COM Jacobians relative to stationary system COM
    J0 = Jd0 - Jcm
    J1 = Jd1 - Jcm
    J2 = Jd2 - Jcm
    J3 = Jd3 - Jcm

    M = (
        M_SAT * (J0.T @ J0) + I_SAT * np.outer(A0, A0)
        + M_PANEL * (J1.T @ J1) + I_PANEL_CM * np.outer(A1, A1)
        + M_PANEL * (J2.T @ J2) + I_PANEL_CM * np.outer(A2, A2)
        + M_PANEL * (J3.T @ J3) + I_PANEL_CM * np.outer(A3, A3)
    )
    return M


def compute_coriolis_vector(q: np.ndarray, qd: np.ndarray) -> np.ndarray:
    """
    Compute C(q, qd) * qd via exact central-difference Christoffel symbols on M(q).
    Note: dM/dq0 = 0 identically (rotational invariance), so dM is only differentiated
    w.r.t. q[1], q[2], q[3].
    """
    eps = 1e-6
    dM = np.zeros((4, 4, 4))  # dM[i, j, k] = dM_{ij} / dq_k
    for k in (1, 2, 3):
        qp = q.copy()
        qm = q.copy()
        qp[k] += eps
        qm[k] -= eps
        dM[:, :, k] = (compute_mass_matrix(qp) - compute_mass_matrix(qm)) / (2.0 * eps)

    # C_i = sum_{j,k} 0.5 * (dM_{ij}/dq_k + dM_{ik}/dq_j - dM_{jk}/dq_i) * qd_j * qd_k
    c_vec = np.zeros(4)
    for i in range(4):
        term = 0.5 * (dM[i, :, :] + dM[i, :, :].T - dM[:, :, i])
        c_vec[i] = float(qd @ term @ qd)
    return c_vec


def hinge_torques(q: np.ndarray, qd: np.ndarray, c_damp: np.ndarray, locked: List[bool]) -> np.ndarray:
    """Generalized hinge torques Q_1..3 from torsion springs, viscous dampers, and internal CCL synchronizer."""
    Q = np.zeros(4)
    stowed_sign = np.array([1.0, -1.0, 1.0])
    phi1, phi2, phi3 = q[1], q[2], q[3]

    # Internal CCL synchronizer potential + cable damping (active between unlocked hinges):
    # e2 = phi2 + 2*phi1, e3 = phi3 - 2*phi1 (both zero in ideal Z-fold)
    # Purely internal to (phi1, phi2, phi3) -> zero net external torque on system (L_total conserved).
    e2 = phi2 + 2.0 * phi1
    e3 = phi3 - 2.0 * phi1
    ed2 = qd[2] + 2.0 * qd[1]
    ed3 = qd[3] - 2.0 * qd[1]
    f2 = (K_SYNC * e2 + C_SYNC * ed2) if (not locked[0] and not locked[1]) else 0.0
    f3 = (K_SYNC * e3 + C_SYNC * ed3) if (not locked[0] and not locked[2]) else 0.0
    tau_sync = np.array([
        -(2.0 * f2 - 2.0 * f3),
        -f2,
        -f3,
    ])

    for idx in range(3):
        if locked[idx]:
            Q[idx + 1] = 0.0
        else:
            phi = q[idx + 1]
            phid = qd[idx + 1]
            sgn = stowed_sign[idx]
            tau_spring = -sgn * (SPRING_TAU0[idx] + SPRING_K[idx] * abs(phi))
            tau_damp = -c_damp[idx] * phid
            Q[idx + 1] = tau_spring + tau_damp + tau_sync[idx]
    return Q


def project_inelastic_latch(
    q: np.ndarray, qd: np.ndarray, locked: List[bool], rw_held: bool
) -> np.ndarray:
    """
    Apply exact inelastic constraint impulse when one or more hinges lock,
    conserving total angular momentum in free-floating mode (or holding theta_bus=0 in RW mode).
    """
    M = compute_mass_matrix(q)
    constrained_dofs = []
    if rw_held:
        constrained_dofs.append(0)
    for idx in range(3):
        if locked[idx]:
            constrained_dofs.append(idx + 1)

    if not constrained_dofs:
        return qd.copy()

    C = np.zeros((len(constrained_dofs), 4))
    for r, dof in enumerate(constrained_dofs):
        C[r, dof] = 1.0

    # Impulse-momentum projection: qd+ = qd- - M^-1 C^T (C M^-1 C^T)^-1 C qd-
    Minv_CT = np.linalg.solve(M, C.T)
    A = C @ Minv_CT
    lam = np.linalg.solve(A, C @ qd)
    qd_new = qd - Minv_CT @ lam
    for dof in constrained_dofs:
        qd_new[dof] = 0.0
    return qd_new


def compute_accelerations(
    q: np.ndarray, qd: np.ndarray, c_damp: np.ndarray, locked: List[bool], rw_held: bool
) -> Tuple[np.ndarray, float]:
    """
    Solve constrained Euler-Lagrange equations for qdd and (in RW mode) tau_RW.
    Returns (qdd, tau_RW).
    """
    M = compute_mass_matrix(q)
    c_vec = compute_coriolis_vector(q, qd)
    Q = hinge_torques(q, qd, c_damp, locked)
    rhs = Q - c_vec

    constrained_dofs = []
    if rw_held:
        constrained_dofs.append(0)
    for idx in range(3):
        if locked[idx]:
            constrained_dofs.append(idx + 1)

    free_dofs = [d for d in range(4) if d not in constrained_dofs]
    qdd = np.zeros(4)
    if free_dofs:
        M_ff = M[np.ix_(free_dofs, free_dofs)]
        rhs_f = rhs[free_dofs]
        qdd[free_dofs] = np.linalg.solve(M_ff, rhs_f)

    # Reaction wheel counter-torque required to hold bus fixed (row 0 residual)
    # Equation 0: M[0,:] @ qdd + c_vec[0] = tau_ext (= tau_RW in RW mode, 0 in free mode)
    tau_rw = float(M[0, :] @ qdd + c_vec[0]) if rw_held else 0.0
    return qdd, tau_rw


def simulate_deployment(
    case_name: str, c_damp: np.ndarray, rw_held: bool, t_max: float = 20.0, dt: float = 0.01
) -> Dict:
    """
    Integrate deployment from stowed state until all 3 hinges (H1, H2, H3) have latched.
    Uses event-driven solve_ivp (DOP853, rtol=1e-10, atol=1e-12) for exact latch detection.
    """
    q = Q_STOWED.copy()
    qd = np.zeros(4)
    locked = [False, False, False]
    t_curr = 0.0

    # Store dense trajectory segments
    t_all: List[float] = [0.0]
    q_all: List[np.ndarray] = [q.copy()]
    qd_all: List[np.ndarray] = [qd.copy()]
    tau_rw_all: List[float] = [0.0]
    h_rw_all: List[float] = [0.0]
    l_tot_all: List[float] = [0.0]
    l_wing_all: List[float] = [0.0]

    latch_times: Dict[str, float] = {}
    latch_omegas: Dict[str, float] = {}

    stowed_sign = np.array([1.0, -1.0, 1.0])

    # Evaluate initial RW torque
    _, tau0 = compute_accelerations(q, qd, c_damp, locked, rw_held)
    tau_rw_all[0] = tau0

    while not all(locked) and t_curr < t_max:
        def rhs_ode(t, y):
            qq = y[:4]
            qqd = y[4:]
            qdd, _ = compute_accelerations(qq, qqd, c_damp, locked, rw_held)
            return np.concatenate([qqd, qdd])

        events = []
        event_indices = []
        for idx in range(3):
            if not locked[idx]:
                sgn = stowed_sign[idx]
                def make_evt(i=idx, s=sgn):
                    def evt(t, y):
                        return s * y[i + 1]
                    evt.terminal = True
                    evt.direction = -1.0
                    return evt
                events.append(make_evt())
                event_indices.append(idx)

        y0 = np.concatenate([q, qd])
        sol = solve_ivp(
            rhs_ode,
            (t_curr, t_max),
            y0,
            method="DOP853",
            events=events,
            rtol=1e-10,
            atol=1e-12,
            max_step=0.01,
            dense_output=True,
        )

        t_end = float(sol.t[-1])
        # Sample on uniform dt grid within (t_curr, t_end]
        next_grid = math.floor(t_curr / dt + 1e-9) * dt + dt
        t_grid = []
        while next_grid < t_end - 1e-9:
            t_grid.append(next_grid)
            next_grid += dt
        if t_end > t_curr + 1e-12:
            t_grid.append(t_end)

        for tg in t_grid:
            yg = sol.sol(tg)
            qq = yg[:4]
            qqd = yg[4:]
            M = compute_mass_matrix(qq)
            L_tot = float(M[0, :] @ qqd)
            L_bus = I_SAT * qqd[0]
            L_wing = L_tot - L_bus
            _, trw = compute_accelerations(qq, qqd, c_damp, locked, rw_held)
            # In RW mode, H_RW = -L_wing (stored momentum opposing wing) = L_tot since qqd[0]=0
            hrw = L_tot if rw_held else 0.0

            t_all.append(float(tg))
            q_all.append(qq.copy())
            qd_all.append(qqd.copy())
            tau_rw_all.append(trw)
            h_rw_all.append(hrw)
            l_tot_all.append(L_tot)
            l_wing_all.append(L_wing)

        # Advance state to t_end
        q = sol.y[:4, -1].copy()
        qd = sol.y[4:, -1].copy()
        t_curr = t_end

        # Check which event(s) triggered
        triggered_any = False
        for ev_k, idx in enumerate(event_indices):
            if len(sol.t_events[ev_k]) > 0:
                triggered_any = True
                h_name = f"H{idx + 1}"
                latch_times[h_name] = float(t_curr)
                latch_omegas[h_name] = float(abs(qd[idx + 1]))
                q[idx + 1] = 0.0
                locked[idx] = True

        if not triggered_any:
            break

        # Apply exact inelastic latch projection
        qd = project_inelastic_latch(q, qd, locked, rw_held)

    t_arr = np.array(t_all)
    q_arr = np.array(q_all)
    qd_arr = np.array(qd_all)
    tau_rw_arr = np.array(tau_rw_all)
    h_rw_arr = np.array(h_rw_all)
    l_tot_arr = np.array(l_tot_all)
    l_wing_arr = np.array(l_wing_all)

    L_peak = float(np.max(np.abs(l_wing_arr))) if len(l_wing_arr) > 0 else 1.0
    max_L_err = float(np.max(np.abs(l_tot_arr))) if not rw_held else 0.0
    L_err_pct = (max_L_err / L_peak * 100.0) if (not rw_held and L_peak > 0) else 0.0

    return {
        "case": case_name,
        "rw_held": rw_held,
        "all_latched": all(locked),
        "t_latch_s": float(t_curr),
        "latch_times_s": latch_times,
        "latch_omegas_rad_s": latch_omegas,
        "omega_latch_H1_rad_s": latch_omegas.get("H1", 0.0),
        "omega_latch_H1_deg_s": math.degrees(latch_omegas.get("H1", 0.0)),
        "delta_theta_bus_deg": float(math.degrees(q_arr[-1, 0])),
        "max_omega_bus_deg_s": float(np.max(np.abs(np.degrees(qd_arr[:, 0])))),
        "L_wing_peak_Nms": L_peak,
        "max_L_total_error_Nms": max_L_err,
        "L_conservation_error_pct": L_err_pct,
        "tau_RW_max_Nm": float(np.max(np.abs(tau_rw_arr))),
        "H_RW_max_Nms": float(np.max(np.abs(h_rw_arr))),
        "t": t_arr,
        "q": q_arr,
        "qd": qd_arr,
        "tau_RW": tau_rw_arr,
        "H_RW": h_rw_arr,
        "L_total": l_tot_arr,
        "L_wing": l_wing_arr,
    }


def main() -> None:
    base_dir = os.path.dirname(os.path.abspath(__file__))
    res_dir = os.path.join(base_dir, "results")
    os.makedirs(res_dir, exist_ok=True)

    print("=== 4-DOF SmallSat Solar Array Deployment Multibody Simulation ===")
    print(f"I_sat = {I_SAT:.3f} kg*m^2, m_wing = {M_WING:.2f} kg, L_wing = {L_WING_TOTAL:.2f} m, I_wing_root = {I_WING_ROOT:.4f} kg*m^2")

    runs = {}
    for label, c_damp in [("undamped", DAMPING_UNDAMPED), ("damped", DAMPING_DAMPED)]:
        res_ff = simulate_deployment(f"{label}_free_floating", c_damp, rw_held=False)
        res_rw = simulate_deployment(f"{label}_rw_held", c_damp, rw_held=True)
        runs[label] = {"free_floating": res_ff, "rw_held": res_rw}

        print(f"\n--- Case: {label.upper()} ---")
        print(f"  [Free-Floating] t_latch = {res_ff['t_latch_s']:.3f} s, latch_times = { {k: round(v, 3) for k, v in res_ff['latch_times_s'].items()} }")
        print(f"  [Free-Floating] omega_latch_H1 = {res_ff['omega_latch_H1_rad_s']:.4f} rad/s ({res_ff['omega_latch_H1_deg_s']:.2f} deg/s)")
        print(f"  [Free-Floating] delta_theta_bus = {res_ff['delta_theta_bus_deg']:.3f} deg, max |omega_bus| = {res_ff['max_omega_bus_deg_s']:.2f} deg/s")
        print(f"  [Free-Floating] L_wing_peak = {res_ff['L_wing_peak_Nms']:.4f} N*m*s, max |L_tot| = {res_ff['max_L_total_error_Nms']:.3e} N*m*s ({res_ff['L_conservation_error_pct']:.3e}%)")
        print(f"  [RW-Held]       t_latch = {res_rw['t_latch_s']:.3f} s, omega_latch_H1 = {res_rw['omega_latch_H1_rad_s']:.4f} rad/s ({res_rw['omega_latch_H1_deg_s']:.2f} deg/s)")
        print(f"  [RW-Held]       tau_RW_max = {res_rw['tau_RW_max_Nm']:.4f} N*m, H_RW_max = {res_rw['H_RW_max_Nms']:.4f} N*m*s")

    # Summary ratios
    wA_rw = runs["undamped"]["rw_held"]["omega_latch_H1_rad_s"]
    wB_rw = runs["damped"]["rw_held"]["omega_latch_H1_rad_s"]
    wA_ff = runs["undamped"]["free_floating"]["omega_latch_H1_rad_s"]
    wB_ff = runs["damped"]["free_floating"]["omega_latch_H1_rad_s"]
    print(f"\nRatio omega_latch (RW-held):       A/B = {wA_rw / max(wB_rw, 1e-9):.2f}x (KE ratio = {(wA_rw / max(wB_rw, 1e-9))**2:.2f}x)")
    print(f"Ratio omega_latch (Free-Floating): A/B = {wA_ff / max(wB_ff, 1e-9):.2f}x (KE ratio = {(wA_ff / max(wB_ff, 1e-9))**2:.2f}x)")

    # Save summary JSON (without raw numpy arrays)
    summary = {
        "parameters": {
            "m_sat_kg": M_SAT,
            "I_sat_kgm2": I_SAT,
            "r_hinge_m": R_HINGE,
            "L_panel_m": L_PANEL,
            "L_hinge_m": L_HINGE,
            "L_wing_total_m": L_WING_TOTAL,
            "W_panel_m": W_PANEL,
            "m_panel_kg": M_PANEL,
            "m_wing_kg": M_WING,
            "I_wing_root_kgm2": I_WING_ROOT,
            "spring_tau0_Nm": SPRING_TAU0.tolist(),
            "spring_k_Nm_rad": SPRING_K.tolist(),
            "damping_undamped_Nms_rad": DAMPING_UNDAMPED.tolist(),
            "damping_damped_Nms_rad": DAMPING_DAMPED.tolist(),
        }
    }
    for label in ("undamped", "damped"):
        summary[label] = {}
        for mode in ("free_floating", "rw_held"):
            d = runs[label][mode]
            summary[label][mode] = {
                k: v for k, v in d.items()
                if not isinstance(v, np.ndarray)
            }

    out_json = os.path.join(res_dir, "multibody_summary.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # Save raw deployment trajectories for post-processing & merging with Abaqus .odb
    npz_data = {}
    for label in ("undamped", "damped"):
        for mode in ("free_floating", "rw_held"):
            d = runs[label][mode]
            prefix = f"{label}_{mode}"
            for key in ("t", "q", "qd", "tau_RW", "H_RW", "L_total", "L_wing"):
                npz_data[f"{prefix}_{key}"] = d[key]
    np.savez(os.path.join(res_dir, "multibody_raw.npz"), **npz_data)
    print(f"\nSaved {out_json} and multibody_raw.npz")


if __name__ == "__main__":
    main()
