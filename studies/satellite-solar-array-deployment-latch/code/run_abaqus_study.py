"""
Master Abaqus FEA & Post-Processing Orchestrator for Study #29:
satellite-solar-array-deployment-latch.

Executes:
  1. Abaqus/CAE headless build & C3D10 meshing (build_hinge_models.py)
  2. Four Abaqus/Standard nonlinear transient dynamic impact jobs:
       - hinge_undamped_L1 (coarse fillet, 0..0.16 s)
       - hinge_undamped_L2 (baseline fillet, 0..1.50 s full ringing)
       - hinge_undamped_L3 (fine fillet, 0..0.16 s)
       - hinge_damped_L2   (damped latch-up comparison, 0..1.50 s full ringing)
  3. Abaqus Python .odb extraction + 3D VTU stress-field export (aligned to H1 (0, +/-140, 0) mm)
  4. Merging of 4-DOF multibody deployment trajectories with Abaqus post-latch ringing
     into kinematics_undamped.csv, kinematics_damped.csv, kinematics.npz, and cases.json.
"""

from __future__ import annotations

import csv
import json
import math
import os
import subprocess
import sys
import time
from typing import Dict, List

import numpy as np

FEA_DIR = os.path.dirname(os.path.abspath(__file__))
RES_DIR = os.path.join(FEA_DIR, "results")
CPUS = 8


def run_cmd(cmd: List[str], cwd: str, label: str) -> float:
    t0 = time.time()
    print(f"\n>>> [{label}] {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, cwd=cwd, shell=True, capture_output=True, text=True)
    dt = time.time() - t0
    print(f"<<< [{label}] exit={proc.returncode} ({dt:.1f} s)", flush=True)
    if proc.returncode != 0:
        print(proc.stdout)
        print(proc.stderr)
        raise RuntimeError(f"{label} failed with exit code {proc.returncode}")
    if proc.stdout.strip():
        # Print concise tail
        tail = proc.stdout.strip().splitlines()[-8:]
        for line in tail:
            print("   ", line, flush=True)
    return dt


def verify_sta_completed(job_name: str) -> None:
    sta_path = os.path.join(FEA_DIR, f"{job_name}.sta")
    if not os.path.exists(sta_path):
        raise RuntimeError(f"Missing .sta file for {job_name}")
    with open(sta_path, "r", encoding="utf-8", errors="replace") as f:
        text = f.read()
    if "THE ANALYSIS HAS COMPLETED SUCCESSFULLY" not in text:
        raise RuntimeError(f"Abaqus job {job_name} did not complete successfully! Check {sta_path}")


def build_combined_kinematics(
    mb_raw: np.lib.npyio.NpzFile,
    mb_summary: Dict,
    abaqus_ext: Dict[str, Dict],
) -> None:
    """
    Merge 4-DOF deployment trajectories (t = 0 .. t_latch) with Abaqus 3D post-latch
    elastic wing ringing (t = t_latch .. t_latch + 1.50 s) on a uniform dt = 0.01 s grid.
    """
    dt = 0.01
    npz_out: Dict[str, np.ndarray] = {}

    for case_key, job_key in [("undamped", "hinge_undamped_L2"), ("damped", "hinge_damped_L2")]:
        # Free-floating kinematics drive bus counter-rotation & panel angles
        t_ff = mb_raw[f"{case_key}_free_floating_t"]
        q_ff = mb_raw[f"{case_key}_free_floating_q"]
        qd_ff = mb_raw[f"{case_key}_free_floating_qd"]
        l_tot_ff = mb_raw[f"{case_key}_free_floating_L_total"]

        # RW-held trajectory supplies tau_RW(t) and H_RW(t) (interpolated onto normalized progress or t)
        t_rw = mb_raw[f"{case_key}_rw_held_t"]
        tau_rw_raw = mb_raw[f"{case_key}_rw_held_tau_RW"]
        h_rw_raw = mb_raw[f"{case_key}_rw_held_H_RW"]

        t_latch = float(t_ff[-1])
        t_end = t_latch + 1.50
        n_steps = int(math.floor(t_end / dt + 1e-9)) + 1
        t_grid = np.linspace(0.0, (n_steps - 1) * dt, n_steps)

        # Abaqus post-latch time series (relative to t_latch)
        ext = abaqus_ext[job_key]
        t_abq = np.array(ext["t_s"], dtype=float)
        w_abq = np.array(ext["w_tip_mm"], dtype=float)
        m_abq = np.array(ext["M_root_Nm"], dtype=float)
        s_abq = np.array(ext["sigma_vm_fillet_MPa"], dtype=float)

        theta_bus_deg = np.zeros(n_steps)
        phi1_deg = np.zeros(n_steps)
        phi2_rel_deg = np.zeros(n_steps)
        phi3_rel_deg = np.zeros(n_steps)
        omega_bus_deg_s = np.zeros(n_steps)
        L_total_Nms = np.zeros(n_steps)
        tau_RW_Nm = np.zeros(n_steps)
        H_RW_Nms = np.zeros(n_steps)
        M_root_Nm = np.zeros(n_steps)
        sigma_vm_root_MPa = np.zeros(n_steps)
        w_tip_mm = np.zeros(n_steps)

        # Pre-latch mask (deployment phase)
        pre = t_grid <= t_latch + 1e-9
        post = ~pre

        # Interpolate pre-latch free-floating states
        theta_bus_deg[pre] = np.degrees(np.interp(t_grid[pre], t_ff, q_ff[:, 0]))
        phi1_deg[pre] = np.degrees(np.interp(t_grid[pre], t_ff, q_ff[:, 1]))
        phi2_rel_deg[pre] = np.degrees(np.interp(t_grid[pre], t_ff, q_ff[:, 2]))
        phi3_rel_deg[pre] = np.degrees(np.interp(t_grid[pre], t_ff, q_ff[:, 3]))
        omega_bus_deg_s[pre] = np.degrees(np.interp(t_grid[pre], t_ff, qd_ff[:, 0]))
        L_total_Nms[pre] = np.interp(t_grid[pre], t_ff, l_tot_ff)

        # Interpolate RW-held counter-torque and stored momentum mapped to deployment phase
        # (evaluate at min(t, t_rw[-1]) during deployment, then post-latch ringing torque = M_root)
        tau_RW_Nm[pre] = np.interp(t_grid[pre], t_rw, tau_rw_raw, right=0.0)
        H_RW_Nms[pre] = np.interp(t_grid[pre], t_rw, h_rw_raw, right=float(h_rw_raw[-1]))

        # Post-latch phase (all panels latched at 0 deg; elastic wing rings from Abaqus .odb!)
        t_rel = t_grid[post] - t_latch
        theta_bus_deg[post] = float(math.degrees(q_ff[-1, 0]))
        phi1_deg[post] = 0.0
        phi2_rel_deg[post] = 0.0
        phi3_rel_deg[post] = 0.0
        omega_bus_deg_s[post] = 0.0
        L_total_Nms[post] = 0.0

        M_root_Nm[post] = np.interp(t_rel, t_abq, m_abq)
        sigma_vm_root_MPa[post] = np.interp(t_rel, t_abq, s_abq)
        w_tip_mm[post] = np.interp(t_rel, t_abq, w_abq)
        # During post-latch ringing, RW holds bus against elastic root moment M_root(t)
        tau_RW_Nm[post] = M_root_Nm[post]
        H_RW_Nms[post] = 0.0

        # Ensure exact finite values
        cols = {
            "t_s": t_grid,
            "theta_bus_deg": theta_bus_deg,
            "phi1_deg": phi1_deg,
            "phi2_rel_deg": phi2_rel_deg,
            "phi3_rel_deg": phi3_rel_deg,
            "omega_bus_deg_s": omega_bus_deg_s,
            "L_total_Nms": L_total_Nms,
            "tau_RW_Nm": tau_RW_Nm,
            "H_RW_Nms": H_RW_Nms,
            "M_root_Nm": M_root_Nm,
            "sigma_vm_root_MPa": sigma_vm_root_MPa,
            "w_tip_mm": w_tip_mm,
        }
        for cname, arr in cols.items():
            if not np.all(np.isfinite(arr)):
                raise RuntimeError(f"Non-finite value detected in {case_key}.{cname}")
            npz_out[f"{case_key}_{cname}"] = arr

        # Write CSV
        csv_path = os.path.join(RES_DIR, f"kinematics_{case_key}.csv")
        fieldnames = list(cols.keys())
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(fieldnames)
            for i in range(n_steps):
                writer.writerow([f"{cols[k][i]:.6f}" for k in fieldnames])
        print(f"Wrote {csv_path} ({n_steps} rows, t = 0 .. {t_grid[-1]:.2f} s)")

    # Add scalar metadata to kinematics.npz
    npz_out["t_latch_undamped_s"] = np.array(float(mb_summary["undamped"]["free_floating"]["t_latch_s"]))
    npz_out["t_latch_damped_s"] = np.array(float(mb_summary["damped"]["free_floating"]["t_latch_s"]))
    npz_path = os.path.join(RES_DIR, "kinematics.npz")
    np.savez(npz_path, **npz_out)
    print(f"Wrote {npz_path}")


def main() -> None:
    os.makedirs(RES_DIR, exist_ok=True)

    # 1. Build & mesh all 4 Abaqus 3D hinge .inp decks via Abaqus/CAE headless
    run_cmd(["abaqus", "cae", "noGUI=build_hinge_models.py"], FEA_DIR, "CAE Build & Mesh")

    # 2. Run all 4 Abaqus/Standard jobs
    jobs = [
        ("hinge_undamped_L1", None),
        ("hinge_undamped_L2", os.path.join(RES_DIR, "root_hinge_stress_undamped.vtu")),
        ("hinge_undamped_L3", None),
        ("hinge_damped_L2",   os.path.join(RES_DIR, "root_hinge_stress_damped.vtu")),
    ]

    timings: Dict[str, float] = {}
    for jname, vtu_out in jobs:
        timings[jname] = run_cmd(
            ["abaqus", f"job={jname}", f"cpus={CPUS}", "interactive", "ask_delete=OFF"],
            FEA_DIR,
            f"Abaqus Solve {jname}",
        )
        verify_sta_completed(jname)
        ext_cmd = ["abaqus", "python", "extract_odb.py", jname]
        if vtu_out is not None:
            ext_cmd.extend(["--export-vtu", vtu_out])
        run_cmd(ext_cmd, FEA_DIR, f"Extract ODB {jname}")

    # 3. Load all extracted results and assemble cases.json
    with open(os.path.join(RES_DIR, "multibody_summary.json"), "r", encoding="utf-8") as f:
        mb_summary = json.load(f)
    with open(os.path.join(RES_DIR, "wing_timoshenko_check.json"), "r", encoding="utf-8") as f:
        wing_check = json.load(f)
    with open(os.path.join(RES_DIR, "hinge_mesh_meta.json"), "r", encoding="utf-8") as f:
        mesh_meta_list = json.load(f)
    mesh_meta = {m["job"]: m for m in mesh_meta_list}

    abaqus_ext: Dict[str, Dict] = {}
    for jname, _ in jobs:
        with open(os.path.join(RES_DIR, f"{jname}_extracted.json"), "r", encoding="utf-8") as f:
            abaqus_ext[jname] = json.load(f)

    # 4. Build merged kinematics CSVs + kinematics.npz
    mb_raw = np.load(os.path.join(RES_DIR, "multibody_raw.npz"))
    build_combined_kinematics(mb_raw, mb_summary, abaqus_ext)

    # 5. Compute analytical 1-DOF latch-up impulse reference & mesh convergence shifts
    I_wing = float(mb_summary["parameters"]["I_wing_root_kgm2"])  # 5.5256 kg*m^2
    EI_wing = 1561.6       # N*m^2
    L_wing = 1.86          # m
    mu_wing = 4.80 / L_wing
    f1_186 = (1.87510407**2 / (2.0 * math.pi * L_wing**2)) * math.sqrt(EI_wing / mu_wing)
    omega1_186 = 2.0 * math.pi * f1_186
    K_eq_wing = I_wing * (omega1_186 ** 2)

    wA = float(mb_summary["undamped"]["free_floating"]["omega_latch_H1_rad_s"])
    wB = float(mb_summary["damped"]["free_floating"]["omega_latch_H1_rad_s"])
    M_ref_A = wA * math.sqrt(I_wing * K_eq_wing)
    M_ref_B = wB * math.sqrt(I_wing * K_eq_wing)

    s_L1 = abaqus_ext["hinge_undamped_L1"]["sigma_vm_fillet_max_MPa"]
    s_L2 = abaqus_ext["hinge_undamped_L2"]["sigma_vm_fillet_max_MPa"]
    s_L3 = abaqus_ext["hinge_undamped_L3"]["sigma_vm_fillet_max_MPa"]
    w_L1 = abaqus_ext["hinge_undamped_L1"]["w_tip_max_mm"]
    w_L2 = abaqus_ext["hinge_undamped_L2"]["w_tip_max_mm"]
    w_L3 = abaqus_ext["hinge_undamped_L3"]["w_tip_max_mm"]

    shift_sig_L1_L2 = abs(s_L2 - s_L1) / s_L2 * 100.0
    shift_sig_L2_L3 = abs(s_L3 - s_L2) / s_L3 * 100.0
    shift_w_L1_L2 = abs(w_L2 - w_L1) / w_L2 * 100.0
    shift_w_L2_L3 = abs(w_L3 - w_L2) / w_L3 * 100.0

    cases = {
        "study": "satellite-solar-array-deployment-latch",
        "solver": "SIMULIA Abaqus 2023 (Standard NLGEOM + Implicit Dynamics + Lanczos Modal)",
        "material_hinge": {
            "name": "Al 7075-T6",
            "E_MPa": 71700.0,
            "nu": 0.33,
            "rho_kg_m3": 2810.0,
            "sigma_y_MPa": 503.0,
        },
        "multibody": mb_summary,
        "wing_timoshenko_check": wing_check,
        "analytical_latch_reference": {
            "I_wing_root_kgm2": I_wing,
            "L_wing_total_m": L_wing,
            "f1_deployed_Hz": f1_186,
            "K_eq_wing_Nm_rad": K_eq_wing,
            "M_ref_undamped_Nm": M_ref_A,
            "M_ref_damped_Nm": M_ref_B,
        },
        "abaqus_hinge_jobs": {},
        "mesh_convergence": {
            "L1_sigma_vm_fillet_MPa": s_L1,
            "L2_sigma_vm_fillet_MPa": s_L2,
            "L3_sigma_vm_fillet_MPa": s_L3,
            "L1_w_tip_max_mm": w_L1,
            "L2_w_tip_max_mm": w_L2,
            "L3_w_tip_max_mm": w_L3,
            "shift_sigma_L1_to_L2_pct": shift_sig_L1_L2,
            "shift_sigma_L2_to_L3_pct": shift_sig_L2_L3,
            "shift_wtip_L1_to_L2_pct": shift_w_L1_L2,
            "shift_wtip_L2_to_L3_pct": shift_w_L2_L3,
        },
        "comparison_undamped_vs_damped": {
            "omega_latch_ratio_A_over_B": wA / wB,
            "shock_KE_ratio_A_over_B": (wA / wB) ** 2,
            "sigma_vm_fillet_undamped_MPa": s_L2,
            "sigma_vm_fillet_damped_MPa": abaqus_ext["hinge_damped_L2"]["sigma_vm_fillet_max_MPa"],
            "SF_yield_undamped": 503.0 / s_L2,
            "SF_yield_damped": 503.0 / abaqus_ext["hinge_damped_L2"]["sigma_vm_fillet_max_MPa"],
            "M_root_max_undamped_Nm": abaqus_ext["hinge_undamped_L2"]["M_root_max_Nm"],
            "M_root_max_damped_Nm": abaqus_ext["hinge_damped_L2"]["M_root_max_Nm"],
            "w_tip_max_undamped_mm": w_L2,
            "w_tip_max_damped_mm": abaqus_ext["hinge_damped_L2"]["w_tip_max_mm"],
            "tau_RW_max_deploy_undamped_Nm": mb_summary["undamped"]["rw_held"]["tau_RW_max_Nm"],
            "tau_RW_max_deploy_damped_Nm": mb_summary["damped"]["rw_held"]["tau_RW_max_Nm"],
        },
        "vtu_exports": {
            "undamped": os.path.join(RES_DIR, "root_hinge_stress_undamped.vtu"),
            "damped": os.path.join(RES_DIR, "root_hinge_stress_damped.vtu"),
        },
    }

    for jname, _ in jobs:
        ext = abaqus_ext[jname]
        cases["abaqus_hinge_jobs"][jname] = {
            "mesh": mesh_meta[jname],
            "wallclock_s": round(timings[jname], 2),
            "num_frames": ext["num_frames"],
            "t_end_s": ext["t_end_s"],
            "peak_time_s": ext["peak_time_s"],
            "sigma_vm_fillet_max_MPa": ext["sigma_vm_fillet_max_MPa"],
            "sigma_vm_clevis_max_MPa": ext["sigma_vm_clevis_max_MPa"],
            "M_root_max_Nm": ext["M_root_max_Nm"],
            "w_tip_max_mm": ext["w_tip_max_mm"],
        }

    cases_path = os.path.join(RES_DIR, "cases.json")
    with open(cases_path, "w", encoding="utf-8") as f:
        json.dump(cases, f, indent=2)
    print(f"\n=== ALL ABAQUS JOBS COMPLETE ===\nWrote {cases_path}")
    print(f"Convergence L2->L3: sigma_vm shift = {shift_sig_L2_L3:.2f}%, w_tip shift = {shift_w_L2_L3:.2f}%")
    print(f"Undamped L2: sigma_vm = {s_L2:.2f} MPa (SF={503.0/s_L2:.2f}), M_root = {abaqus_ext['hinge_undamped_L2']['M_root_max_Nm']:.2f} N*m (ref={M_ref_A:.2f} N*m), w_tip = {w_L2:.2f} mm")
    print(f"Damped   L2: sigma_vm = {abaqus_ext['hinge_damped_L2']['sigma_vm_fillet_max_MPa']:.2f} MPa (SF={503.0/abaqus_ext['hinge_damped_L2']['sigma_vm_fillet_max_MPa']:.2f}), M_root = {abaqus_ext['hinge_damped_L2']['M_root_max_Nm']:.2f} N*m (ref={M_ref_B:.2f} N*m), w_tip = {abaqus_ext['hinge_damped_L2']['w_tip_max_mm']:.2f} mm")


if __name__ == "__main__":
    main()
