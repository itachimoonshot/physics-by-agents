"""
Assemble Study #18 flexspline_theta_profile.csv and cases.json from already-solved
Abaqus .odb extractions (without re-running any Abaqus solver).
"""

from __future__ import annotations

import csv
import json
import math
import os
from typing import Dict

SOLVER_DIR = os.path.dirname(os.path.abspath(__file__))
RES_DIR = os.path.join(SOLVER_DIR, "results")


def peterson_shoulder_fillet_kt(rf: float, t_wall: float, t_diaph: float) -> float:
    return 1.0 + 0.42 * ((t_wall / rf) ** 0.65)


def main() -> None:
    with open(os.path.join(RES_DIR, "link_cantilever_check.json"), "r", encoding="utf-8") as f:
        link_res = json.load(f)
    with open(os.path.join(RES_DIR, "flexspline_mesh_meta.json"), "r", encoding="utf-8") as f:
        mesh_meta_list = json.load(f)
    mesh_meta = {m["job"]: m for m in mesh_meta_list}

    all_jobs = ["flexspline_rf1p5_L1", "flexspline_rf1p5_L2", "flexspline_rf1p5_L3", "flexspline_rf3p5_L2"]
    ext_map: Dict[str, Dict] = {}
    for j in all_jobs:
        with open(os.path.join(RES_DIR, f"{j}_extracted.json"), "r", encoding="utf-8") as f:
            ext_map[j] = json.load(f)

    # Write flexspline_theta_profile.csv combining rf1p5_L2 and rf3p5_L2
    prof_15 = {p["theta_deg"]: p for p in ext_map["flexspline_rf1p5_L2"]["theta_profile"]}
    prof_35 = {p["theta_deg"]: p for p in ext_map["flexspline_rf3p5_L2"]["theta_profile"]}
    csv_path = os.path.join(RES_DIR, "flexspline_theta_profile.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "theta_deg",
            "u_r_mm",
            "sigma_rim_MPa",
            "sigma_fillet_rf1p5_MPa",
            "sigma_fillet_rf3p5_MPa",
            "cpress_MPa",
        ])
        for th in sorted(prof_15.keys()):
            p15 = prof_15[th]
            p35 = prof_35.get(th, p15)
            writer.writerow([
                f"{th:.2f}",
                f"{p15['u_r_mm']:.6f}",
                f"{p15['sigma_rim_vm_MPa']:.4f}",
                f"{p15['sigma_fillet_loaded_MPa']:.4f}",
                f"{p35['sigma_fillet_loaded_MPa']:.4f}",
                f"{p15['cpress_MPa']:.4f}",
            ])
    print(f"Wrote {csv_path} ({len(prof_15)} angular stations)")

    E_steel = 205000.0
    nu_steel = 0.29
    t_wall = 0.65
    t_diaph = 4.5
    R_mean = 30.0
    u0 = 0.35
    sigma_e = 420.0
    sigma_y = 835.0
    sigma_uts = 1050.0
    T_out_Nm = 63.0
    L_link_mm = 350.0

    sigma_ring_anal = (3.0 * E_steel * t_wall * u0) / (2.0 * (1.0 - nu_steel**2) * (R_mean**2))
    sigma_ring_6etu = (6.0 * E_steel * t_wall * u0) / (R_mean**2)

    s_L1 = ext_map["flexspline_rf1p5_L1"]["step2_loaded_63Nm"]["sigma_vm_fillet_max_MPa"]
    s_L2 = ext_map["flexspline_rf1p5_L2"]["step2_loaded_63Nm"]["sigma_vm_fillet_max_MPa"]
    s_L3 = ext_map["flexspline_rf1p5_L3"]["step2_loaded_63Nm"]["sigma_vm_fillet_max_MPa"]
    ur_L1 = ext_map["flexspline_rf1p5_L1"]["step1_preload"]["u_r_max_mm"]
    ur_L2 = ext_map["flexspline_rf1p5_L2"]["step1_preload"]["u_r_max_mm"]
    ur_L3 = ext_map["flexspline_rf1p5_L3"]["step1_preload"]["u_r_max_mm"]
    rim_L1 = ext_map["flexspline_rf1p5_L1"]["step1_preload"]["sigma_rim_bending_max_MPa"]
    rim_L2 = ext_map["flexspline_rf1p5_L2"]["step1_preload"]["sigma_rim_bending_max_MPa"]
    rim_L3 = ext_map["flexspline_rf1p5_L3"]["step1_preload"]["sigma_rim_bending_max_MPa"]

    shift_sig_L2_L3 = abs(s_L3 - s_L2) / s_L3 * 100.0
    shift_ur_L2_L3 = abs(ur_L3 - ur_L2) / ur_L3 * 100.0
    shift_rim_L2_L3 = abs(rim_L3 - rim_L2) / rim_L3 * 100.0

    s_pre_15 = ext_map["flexspline_rf1p5_L2"]["step1_preload"]["sigma_vm_fillet_max_MPa"]
    s_load_15 = ext_map["flexspline_rf1p5_L2"]["step2_loaded_63Nm"]["sigma_vm_fillet_max_MPa"]
    s_pre_35 = ext_map["flexspline_rf3p5_L2"]["step1_preload"]["sigma_vm_fillet_max_MPa"]
    s_load_35 = ext_map["flexspline_rf3p5_L2"]["step2_loaded_63Nm"]["sigma_vm_fillet_max_MPa"]

    def goodman_sf(sig_alt: float, sig_loaded: float) -> Dict[str, float]:
        sig_mean = math.sqrt(max(0.0, sig_loaded**2 - sig_alt**2))
        inv_sf = (sig_alt / sigma_e) + (sig_mean / sigma_uts)
        return {
            "sigma_alt_MPa": round(sig_alt, 3),
            "sigma_mean_MPa": round(sig_mean, 3),
            "SF_goodman": round(1.0 / inv_sf, 3) if inv_sf > 0 else 99.0,
            "SF_yield": round(sigma_y / sig_loaded, 3),
        }

    kt_peterson_15 = peterson_shoulder_fillet_kt(1.5, t_wall, t_diaph)
    kt_peterson_35 = peterson_shoulder_fillet_kt(3.5, t_wall, t_diaph)
    kt_ratio_peterson = kt_peterson_15 / kt_peterson_35
    kt_ratio_abaqus_loaded = s_load_15 / s_load_35
    kt_ratio_abaqus_preload = s_pre_15 / s_pre_35

    delta_link_mm = float(link_res["abaqus"]["delta_link_mm"])
    k_flex_15 = float(ext_map["flexspline_rf1p5_L2"]["step2_loaded_63Nm"]["k_flex_Nm_rad"])
    k_flex_35 = float(ext_map["flexspline_rf3p5_L2"]["step2_loaded_63Nm"]["k_flex_Nm_rad"])
    delta_flex_15_mm = (T_out_Nm / k_flex_15) * L_link_mm
    delta_flex_35_mm = (T_out_Nm / k_flex_35) * L_link_mm
    delta_tot_15_mm = delta_link_mm + delta_flex_15_mm
    delta_tot_35_mm = delta_link_mm + delta_flex_35_mm

    cases = {
        "study": "robot-actuator-flexspline-link-stiffness",
        "solver": "SIMULIA Abaqus 2023 (Standard NLGEOM Surface-to-Surface Contact + C3D8I)",
        "materials": {
            "flexspline_4340_steel": {
                "E_MPa": E_steel,
                "nu": nu_steel,
                "sigma_y_MPa": sigma_y,
                "sigma_uts_MPa": sigma_uts,
                "sigma_endurance_MPa": sigma_e,
            },
            "arm_link_Al7075_T6": {
                "E_MPa": 71700.0,
                "nu": 0.33,
            },
        },
        "link_cantilever_check": link_res,
        "analytical_flexspline": {
            "sigma_ring_thin_shell_MPa": round(sigma_ring_anal, 3),
            "sigma_ring_6etu_R2_MPa": round(sigma_ring_6etu, 3),
            "Kt_peterson_rf1p5": round(kt_peterson_15, 4),
            "Kt_peterson_rf3p5": round(kt_peterson_35, 4),
            "Kt_ratio_peterson_1p5_over_3p5": round(kt_ratio_peterson, 4),
        },
        "abaqus_flexspline_jobs": {},
        "mesh_convergence_rf1p5": {
            "L1_sigma_vm_fillet_loaded_MPa": round(s_L1, 3),
            "L2_sigma_vm_fillet_loaded_MPa": round(s_L2, 3),
            "L3_sigma_vm_fillet_loaded_MPa": round(s_L3, 3),
            "shift_sigma_fillet_L2_to_L3_pct": round(shift_sig_L2_L3, 3),
            "L1_u_r_max_mm": round(ur_L1, 5),
            "L2_u_r_max_mm": round(ur_L2, 5),
            "L3_u_r_max_mm": round(ur_L3, 5),
            "shift_ur_L2_to_L3_pct": round(shift_ur_L2_L3, 3),
            "L1_sigma_rim_bending_MPa": round(rim_L1, 3),
            "L2_sigma_rim_bending_MPa": round(rim_L2, 3),
            "L3_sigma_rim_bending_MPa": round(rim_L3, 3),
            "shift_rim_bending_L2_to_L3_pct": round(shift_rim_L2_L3, 3),
        },
        "design_trade_rf1p5_vs_rf3p5": {
            "rf1p5_preload_fillet_MPa": round(s_pre_15, 3),
            "rf1p5_loaded_fillet_MPa": round(s_load_15, 3),
            "rf3p5_preload_fillet_MPa": round(s_pre_35, 3),
            "rf3p5_loaded_fillet_MPa": round(s_load_35, 3),
            "fillet_stress_change_pct": round((s_load_35 - s_load_15) / s_load_15 * 100.0, 3),
            "Kt_ratio_abaqus_loaded_1p5_over_3p5": round(kt_ratio_abaqus_loaded, 4),
            "Kt_ratio_abaqus_preload_1p5_over_3p5": round(kt_ratio_abaqus_preload, 4),
            "fatigue_rf1p5": goodman_sf(s_pre_15, s_load_15),
            "fatigue_rf3p5": goodman_sf(s_pre_35, s_load_35),
            "k_flex_rf1p5_Nm_rad": round(k_flex_15, 1),
            "k_flex_rf3p5_Nm_rad": round(k_flex_35, 1),
            "tooth_root_notch_note": "Smooth equivalent cup rim (t=0.65 mm); real external gear teeth add a tooth-root Kt_tooth ~ 1.6-2.0 at the rim (bringing rim alternating stress near/above 420 MPa endurance limit if tooth-root fillet is sharp).",
        },
        "end_effector_deflection_breakdown": {
            "P_tip_N": 180.0,
            "T_out_Nm": T_out_Nm,
            "L_link_mm": L_link_mm,
            "delta_link_bending_mm": round(delta_link_mm, 4),
            "delta_flexspline_rf1p5_mm": round(delta_flex_15_mm, 4),
            "delta_flexspline_rf3p5_mm": round(delta_flex_35_mm, 4),
            "delta_total_rf1p5_mm": round(delta_tot_15_mm, 4),
            "delta_total_rf3p5_mm": round(delta_tot_35_mm, 4),
            "link_share_pct_rf1p5": round(delta_link_mm / delta_tot_15_mm * 100.0, 2),
            "flexspline_share_pct_rf1p5": round(delta_flex_15_mm / delta_tot_15_mm * 100.0, 2),
        },
        "vtu_exports": {
            "rf1p5_preload": os.path.join(RES_DIR, "flexspline_rf1p5_preload.vtu"),
            "rf1p5_loaded": os.path.join(RES_DIR, "flexspline_rf1p5_loaded.vtu"),
            "rf3p5_loaded": os.path.join(RES_DIR, "flexspline_rf3p5_loaded.vtu"),
        },
        "theta_profile_csv": csv_path,
    }

    for j in all_jobs:
        cases["abaqus_flexspline_jobs"][j] = {
            "mesh": mesh_meta[j],
            "step1_preload": ext_map[j]["step1_preload"],
            "step2_loaded_63Nm": ext_map[j]["step2_loaded_63Nm"],
        }

    cases_path = os.path.join(RES_DIR, "cases.json")
    with open(cases_path, "w", encoding="utf-8") as f:
        json.dump(cases, f, indent=2)
    print(f"Wrote {cases_path}")


if __name__ == "__main__":
    main()
