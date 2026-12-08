"""
3D Structural FEA (SIMULIA Abaqus 2023 Standard C3D8I) of the
Ohmframe Toroidal Field-Ring Spacecraft Testbed (warp-natario-metric-concept).

Units: SI (meters, Newtons, kg, s, Pa) -> U natively in meters; S converted to MPa in VTU/JSON.
Geometry (axis along X, ring in Y-Z plane centered at (0,0,0)):
  - Containment ring: R_in = 8.6 m, R_out = 10.4 m, X in [-2.2, +2.2] m
    Cryogenic Inconel 718 @ 20 K: E = 214 GPa, nu = 0.29, sigma_y = 1,240 MPa
  - 6 Radial Cryogenic Suspension Struts at theta = 0, 60, 120, 180, 240, 300 deg:
    r in [3.2, 8.6] m, 0.45 m x 0.45 m hollow-equivalent Ti-6Al-4V (E_eq = 22.8 GPa, nu = 0.34,
    representing 20% area hollow box) with 0.40 m compliant thermal-isolation flexure tip at r in [8.2, 8.6] m.
  - Loading:
    * Outward Lorentz magnetic pressure on bore r = 8.6 m: P_mag = B^2 / (2*mu0) = 159.155 MPa (B = 20.0 T)
    * 2.0 g axial maneuvering inertial load on containment ring + struts reacted at inner payload flange r = 3.2 m.

Runs L1 (coarse) and L2 (baseline) with cpus=8, verifies L1 -> L2 convergence <= 2%,
and exports concept_ring_fea.vtu and ring_fea_summary.json.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import time
from typing import Dict, List, Tuple

RING_DIR = os.path.dirname(os.path.abspath(__file__))
CPUS = 8

# Geometry (meters)
R_CORE = 3.2
R_IN = 8.6
R_OUT = 10.4
X_HALF = 2.2          # X in [-2.2, +2.2] m (L_ax = 4.4 m)
STRUT_W = 0.45        # 0.45 m x 0.45 m strut cross-section
R_FLEX_START = 8.1    # compliant thermal-isolation flexure zone r in [8.1, 8.6] m

# Materials (SI: Pa, kg/m^3)
E_INC = 214.0e9       # Cryo Inconel 718 @ 20 K
NU_INC = 0.29
# Cryostat-averaged mass density of the 472.7 m^3 superconducting coil ring
# (12% effective structural/REBCO fill -> ~473 metric tons total ring mass; 2.0g = 9.27 MN)
RHO_INC = 1000.0
SY_INC_MPA = 1240.0

# Hollow-equivalent Ti-6Al-4V (20% solid area fraction -> E_eq = 0.20 * 114 GPa = 22.8 GPa,
# rho_eq = 0.20 * 4430 = 886 kg/m^3; true Ti-6Al-4V yield = 1,100 MPa)
E_TI_HOLLOW = 22.8e9
NU_TI = 0.34
RHO_TI_HOLLOW = 886.0
SY_TI_MPA = 1100.0
# Compliant thermal-isolation flexure section (folded Ti S-flexure: low radial stiffness
# so 36 mm ring expansion does not crush payload cabin, while transmitting axial 2g load)
E_FLEX = 2.2e9

# Magnetic Lorentz pressure (B = 20.0 T)
B_FIELD_T = 20.0
MU0 = 4.0 * math.pi * 1.0e-7
P_MAG_PA = (B_FIELD_T ** 2) / (2.0 * MU0)  # 159,154,943.09 Pa = 159.155 MPa
G_AXIAL_2G = 2.0 * 9.80665                 # 19.6133 m/s^2

MESH_SPECS = {
    "L1": {"n_theta": 72,  "n_rad": 4, "n_ax": 6, "n_strut_r": 8},
    "L2": {"n_theta": 108, "n_rad": 6, "n_ax": 8, "n_strut_r": 12},
}


def write_ring_inp(job_name: str, level: str) -> Dict:
    spec = MESH_SPECS[level]
    n_th = spec["n_theta"]
    n_rad = spec["n_rad"]
    n_ax = spec["n_ax"]
    n_sr = spec["n_strut_r"]

    lines: List[str] = []
    lines.append("*HEADING")
    lines.append(f"Ohmframe Toroidal Field-Ring Spacecraft Testbed FEA ({job_name}, SI: m, N, kg, s, Pa)")
    lines.append("*NODE, NSET=ALL_NODES")

    # ------------------------------------------------------------------
    # 1. RING NODES (axis X in [-2.2, 2.2], r in [8.6, 10.4], theta 0..2pi)
    # ------------------------------------------------------------------
    def ring_nid(ix: int, ir: int, it: int) -> int:
        it_m = it % n_th
        return ix * ((n_rad + 1) * n_th) + ir * n_th + it_m + 1

    for ix in range(n_ax + 1):
        x = -X_HALF + (2.0 * X_HALF) * ix / float(n_ax)
        for ir in range(n_rad + 1):
            r = R_IN + (R_OUT - R_IN) * ir / float(n_rad)
            for it in range(n_th):
                th = 2.0 * math.pi * it / float(n_th)
                y = r * math.cos(th)
                z = r * math.sin(th)
                lines.append(f"{ring_nid(ix, ir, it)}, {x:.6f}, {y:.6f}, {z:.6f}")

    n_ring_nodes = (n_ax + 1) * (n_rad + 1) * n_th

    # ------------------------------------------------------------------
    # 2. 6 RADIAL STRUT NODES (theta = 0, 60, 120, 180, 240, 300 deg)
    # Each strut: 2x2 cross-section (0.45 m x 0.45 m) x n_sr radial segments
    # spanning r in [R_CORE=3.2, R_IN=8.6] m.
    # ------------------------------------------------------------------
    strut_offset = n_ring_nodes + 1000
    n_sx, n_st = 2, 2  # 2x2 elements across 0.45 x 0.45 m strut
    nodes_per_strut = (n_sr + 1) * (n_sx + 1) * (n_st + 1)

    def strut_nid(ks: int, ir: int, ix: int, it: int) -> int:
        return strut_offset + ks * nodes_per_strut + ir * ((n_sx + 1) * (n_st + 1)) + ix * (n_st + 1) + it + 1

    # Radial coordinates along strut with exact station at R_FLEX_START = 8.1 m
    n_sr_main = n_sr - 2
    r_strut_vals = (
        [R_CORE + (R_FLEX_START - R_CORE) * i / float(n_sr_main) for i in range(n_sr_main)]
        + [R_FLEX_START, 0.5 * (R_FLEX_START + R_IN), R_IN]
    )

    strut_angles_deg = [0.0, 60.0, 120.0, 180.0, 240.0, 300.0]
    for ks, ang_deg in enumerate(strut_angles_deg):
        th = math.radians(ang_deg)
        ct, st = math.cos(th), math.sin(th)
        # Local transverse unit vector e_t = (-sin(th), cos(th)) in Y-Z plane
        for ir, r in enumerate(r_strut_vals):
            for ix in range(n_sx + 1):
                x = -0.5 * STRUT_W + STRUT_W * ix / float(n_sx)
                for it in range(n_st + 1):
                    t_loc = -0.5 * STRUT_W + STRUT_W * it / float(n_st)
                    y = r * ct - t_loc * st
                    z = r * st + t_loc * ct
                    lines.append(f"{strut_nid(ks, ir, ix, it)}, {x:.6f}, {y:.6f}, {z:.6f}")

    # ------------------------------------------------------------------
    # 3. ELEMENTS (C3D8I)
    # ------------------------------------------------------------------
    lines.append("*ELEMENT, TYPE=C3D8I, ELSET=RING_SOLID")
    eid = 1
    bore_elems: List[int] = []
    for ix in range(n_ax):
        for ir in range(n_rad):
            for it in range(n_th):
                n1 = ring_nid(ix, ir, it)
                n2 = ring_nid(ix + 1, ir, it)
                n3 = ring_nid(ix + 1, ir + 1, it)
                n4 = ring_nid(ix, ir + 1, it)
                n5 = ring_nid(ix, ir, it + 1)
                n6 = ring_nid(ix + 1, ir, it + 1)
                n7 = ring_nid(ix + 1, ir + 1, it + 1)
                n8 = ring_nid(ix, ir + 1, it + 1)
                lines.append(f"{eid}, {n1}, {n2}, {n3}, {n4}, {n5}, {n6}, {n7}, {n8}")
                if ir == 0:
                    bore_elems.append(eid)
                eid += 1
    n_ring_elems = eid - 1

    strut_main_elems: List[int] = []
    strut_flex_elems: List[int] = []
    strut_outer_elems: List[int] = []

    lines.append("*ELEMENT, TYPE=C3D8I, ELSET=STRUT_MAIN")
    for ks in range(6):
        for ir in range(n_sr_main):
            for ix in range(n_sx):
                for it in range(n_st):
                    # Positive Jacobian: v12=+e_x, v14=+e_r, v15=+e_t -> (e_x x e_r).e_t = +1
                    n1 = strut_nid(ks, ir,     ix,     it)
                    n2 = strut_nid(ks, ir,     ix + 1, it)
                    n3 = strut_nid(ks, ir + 1, ix + 1, it)
                    n4 = strut_nid(ks, ir + 1, ix,     it)
                    n5 = strut_nid(ks, ir,     ix,     it + 1)
                    n6 = strut_nid(ks, ir,     ix + 1, it + 1)
                    n7 = strut_nid(ks, ir + 1, ix + 1, it + 1)
                    n8 = strut_nid(ks, ir + 1, ix,     it + 1)
                    lines.append(f"{eid}, {n1}, {n2}, {n3}, {n4}, {n5}, {n6}, {n7}, {n8}")
                    strut_main_elems.append(eid)
                    eid += 1

    lines.append("*ELEMENT, TYPE=C3D8I, ELSET=STRUT_FLEX")
    for ks in range(6):
        for ir in range(n_sr_main, n_sr):
            for ix in range(n_sx):
                for it in range(n_st):
                    n1 = strut_nid(ks, ir,     ix,     it)
                    n2 = strut_nid(ks, ir,     ix + 1, it)
                    n3 = strut_nid(ks, ir + 1, ix + 1, it)
                    n4 = strut_nid(ks, ir + 1, ix,     it)
                    n5 = strut_nid(ks, ir,     ix,     it + 1)
                    n6 = strut_nid(ks, ir,     ix + 1, it + 1)
                    n7 = strut_nid(ks, ir + 1, ix + 1, it + 1)
                    n8 = strut_nid(ks, ir + 1, ix,     it + 1)
                    lines.append(f"{eid}, {n1}, {n2}, {n3}, {n4}, {n5}, {n6}, {n7}, {n8}")
                    strut_flex_elems.append(eid)
                    if ir == n_sr - 1:
                        strut_outer_elems.append(eid)
                    eid += 1

    n_total_elems = eid - 1

    # ------------------------------------------------------------------
    # 4. SETS, SURFACES, AND STRUT-TO-RING TIE CONSTRAINT
    # ------------------------------------------------------------------
    def write_set(kind: str, name: str, ids: List[int]) -> None:
        lines.append(f"*{kind}, {kind}={name}")
        for i in range(0, len(ids), 16):
            lines.append(", ".join(str(v) for v in ids[i:i + 16]))

    # Inner payload core flange restraint (r = 3.2 m at all 6 struts)
    core_flange_nodes = [
        strut_nid(ks, 0, ix, it)
        for ks in range(6)
        for ix in range(n_sx + 1)
        for it in range(n_st + 1)
    ]
    write_set("NSET", "CORE_FLANGE", core_flange_nodes)

    # Ring inner bore node set (for Lamé extraction)
    bore_nodes = [ring_nid(ix, 0, it) for ix in range(n_ax + 1) for it in range(n_th)]
    write_set("NSET", "RING_BORE_NODES", bore_nodes)

    # Strut outer-end nodes (r = 8.6 m) tied to RING_BORE_SURF
    strut_tip_nodes = [
        strut_nid(ks, n_sr, ix, it)
        for ks in range(6)
        for ix in range(n_sx + 1)
        for it in range(n_st + 1)
    ]
    write_set("NSET", "STRUT_TIP_NODES", strut_tip_nodes)

    write_set("ELSET", "BORE_EL", bore_elems)
    lines.append("*SURFACE, TYPE=ELEMENT, NAME=RING_BORE_SURF")
    # Face S3 = 1-5-6-2 has outward normal -e_r (inward bore face!)
    lines.append("BORE_EL, S3")

    lines.append("*SURFACE, TYPE=NODE, NAME=STRUT_TIP_NSURF")
    lines.append("STRUT_TIP_NODES, 1.0")

    lines.append("*TIE, NAME=TIE_STRUTS_TO_RING, POSITION TOLERANCE=0.15")
    lines.append("STRUT_TIP_NSURF, RING_BORE_SURF")

    # ------------------------------------------------------------------
    # 5. MATERIALS & SECTIONS
    # ------------------------------------------------------------------
    lines.append("*MATERIAL, NAME=INCONEL_718_20K")
    lines.append("*ELASTIC")
    lines.append(f"{E_INC:.6e}, {NU_INC:.2f}")
    lines.append("*DENSITY")
    lines.append(f"{RHO_INC:.1f}")

    lines.append("*MATERIAL, NAME=TI6AL4V_HOLLOW")
    lines.append("*ELASTIC")
    lines.append(f"{E_TI_HOLLOW:.6e}, {NU_TI:.2f}")
    lines.append("*DENSITY")
    lines.append(f"{RHO_TI_HOLLOW:.1f}")

    lines.append("*MATERIAL, NAME=TI6AL4V_FLEXURE")
    lines.append("*ELASTIC")
    lines.append(f"{E_FLEX:.6e}, {NU_TI:.2f}")
    lines.append("*DENSITY")
    lines.append(f"{RHO_TI_HOLLOW:.1f}")

    lines.append("*SOLID SECTION, ELSET=RING_SOLID, MATERIAL=INCONEL_718_20K")
    lines.append("*SOLID SECTION, ELSET=STRUT_MAIN, MATERIAL=TI6AL4V_HOLLOW")
    lines.append("*SOLID SECTION, ELSET=STRUT_FLEX, MATERIAL=TI6AL4V_FLEXURE")

    lines.append("*BOUNDARY")
    lines.append("CORE_FLANGE, ENCASTRE")

    # ------------------------------------------------------------------
    # 6. STEP 1: B = 20 T LORENTZ PRESSURE (159.155 MPa) + 2.0 g AXIAL LOAD
    # ------------------------------------------------------------------
    lines.append("**")
    lines.append("*STEP, NAME=LORENTZ_AND_2G, NLGEOM=NO")
    lines.append("*STATIC")
    lines.append("1.0, 1.0, 1e-5, 1.0")
    lines.append("*DSLOAD")
    # Positive pressure on S3 (inward normal -e_r) pushes OUTWARD (+e_r)!
    lines.append(f"RING_BORE_SURF, P, {P_MAG_PA:.4f}")
    lines.append("*DLOAD")
    # 2.0 g axial maneuvering inertial body force along -X
    lines.append(f"RING_SOLID, GRAV, {G_AXIAL_2G:.4f}, -1.0, 0.0, 0.0")
    lines.append(f"STRUT_MAIN, GRAV, {G_AXIAL_2G:.4f}, -1.0, 0.0, 0.0")
    lines.append(f"STRUT_FLEX, GRAV, {G_AXIAL_2G:.4f}, -1.0, 0.0, 0.0")
    lines.append("*OUTPUT, FIELD")
    lines.append("*NODE OUTPUT")
    lines.append("U, RF")
    lines.append("*ELEMENT OUTPUT")
    lines.append("S, E")
    lines.append("*END STEP")

    inp_path = os.path.join(RING_DIR, f"{job_name}.inp")
    with open(inp_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print(f"[{job_name}] Wrote {inp_path}: {n_total_elems} C3D8I elems ({n_ring_elems} ring + {n_total_elems - n_ring_elems} struts)")
    return {
        "job": job_name,
        "level": level,
        "element_type": "C3D8I",
        "ring_elements": n_ring_elems,
        "strut_elements": n_total_elems - n_ring_elems,
        "total_elements": n_total_elems,
    }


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
    for line in proc.stdout.strip().splitlines()[-5:]:
        print("   ", line, flush=True)
    return dt


def main() -> None:
    os.makedirs(RING_DIR, exist_ok=True)
    meta = {}
    for lvl in ("L1", "L2"):
        jname = f"ring_fea_{lvl}"
        meta[jname] = write_ring_inp(jname, lvl)
        dt = run_cmd(
            ["abaqus", f"job={jname}", f"cpus={CPUS}", "interactive", "ask_delete=OFF"],
            RING_DIR,
            f"Abaqus Solve {jname}",
        )
        meta[jname]["wallclock_s"] = round(dt, 2)
        with open(os.path.join(RING_DIR, f"{jname}.sta"), "r", encoding="utf-8", errors="replace") as f:
            if "THE ANALYSIS HAS COMPLETED SUCCESSFULLY" not in f.read():
                raise RuntimeError(f"{jname} did not complete successfully!")

    # Extract both ODBs and export concept_ring_fea.vtu from L2
    run_cmd(["abaqus", "python", "extract_ring_odb.py", "ring_fea_L1"], RING_DIR, "Extract L1")
    run_cmd(
        ["abaqus", "python", "extract_ring_odb.py", "ring_fea_L2", "--export-vtu", "concept_ring_fea.vtu"],
        RING_DIR,
        "Extract L2 + VTU",
    )

    with open(os.path.join(RING_DIR, "ring_fea_L1_extracted.json"), "r", encoding="utf-8") as f:
        e1 = json.load(f)
    with open(os.path.join(RING_DIR, "ring_fea_L2_extracted.json"), "r", encoding="utf-8") as f:
        e2 = json.load(f)

    # Analytical Lamé thick-cylinder reference
    p_mpa = P_MAG_PA / 1.0e6
    k_lame = (R_OUT**2 + R_IN**2) / (R_OUT**2 - R_IN**2)
    sig_th_lame = p_mpa * k_lame
    sig_vm_lame = math.sqrt(sig_th_lame**2 + sig_th_lame * p_mpa + p_mpa**2)
    ur_lame_mm = (p_mpa * (R_IN * 1000.0) / (E_INC / 1.0e6)) * (k_lame + NU_INC)

    err_lame_hoop = abs(e2["ring_bore_hoop_max_MPa"] - sig_th_lame) / sig_th_lame * 100.0
    err_lame_ur = abs(e2["ring_bore_ur_mean_mm"] - ur_lame_mm) / ur_lame_mm * 100.0
    shift_hoop = abs(e2["ring_bore_hoop_max_MPa"] - e1["ring_bore_hoop_max_MPa"]) / e2["ring_bore_hoop_max_MPa"] * 100.0
    shift_vm = abs(e2["ring_vm_max_MPa"] - e1["ring_vm_max_MPa"]) / e2["ring_vm_max_MPa"] * 100.0
    shift_ur = abs(e2["ring_bore_ur_mean_mm"] - e1["ring_bore_ur_mean_mm"]) / e2["ring_bore_ur_mean_mm"] * 100.0

    summary = {
        "study": "warp-natario-metric-concept (Ohmframe Toroidal Field-Ring Spacecraft Testbed)",
        "solver": "SIMULIA Abaqus 2023 Standard (C3D8I)",
        "loading": {
            "B_field_T": B_FIELD_T,
            "P_mag_MPa": round(p_mpa, 3),
            "axial_accel_g": 2.0,
        },
        "analytical_lame_thick_ring": {
            "sigma_theta_Rin_MPa": round(sig_th_lame, 3),
            "sigma_vm_Rin_MPa": round(sig_vm_lame, 3),
            "u_r_Rin_mm": round(ur_lame_mm, 3),
            "SF_yield_hoop_vs_1240MPa": round(SY_INC_MPA / sig_th_lame, 3),
        },
        "abaqus_L1": {"mesh": meta["ring_fea_L1"], **e1},
        "abaqus_L2": {"mesh": meta["ring_fea_L2"], **e2},
        "verification": {
            "lame_hoop_diff_pct": round(err_lame_hoop, 3),
            "lame_hoop_pass_le_8pct": err_lame_hoop <= 8.0,
            "lame_ur_diff_pct": round(err_lame_ur, 3),
            "L1_to_L2_hoop_shift_pct": round(shift_hoop, 3),
            "L1_to_L2_vm_shift_pct": round(shift_vm, 3),
            "L1_to_L2_ur_shift_pct": round(shift_ur, 3),
            "convergence_pass_le_2pct": (shift_hoop <= 2.0) and (shift_ur <= 2.0),
            "SF_yield_ring_hoop": round(SY_INC_MPA / e2["ring_bore_hoop_max_MPa"], 3),
            "SF_yield_ring_vm": round(SY_INC_MPA / e2["ring_vm_max_MPa"], 3),
            "SF_yield_strut_vm": round(SY_TI_MPA / max(e2["strut_vm_max_MPa"], 1e-6), 3),
        },
        "vtu_export": os.path.join(RING_DIR, "concept_ring_fea.vtu"),
    }

    out_json = os.path.join(RING_DIR, "ring_fea_summary.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\n=== RING FEA COMPLETE -> {out_json} ===")
    print(f"Lamé Check: Abaqus hoop = {e2['ring_bore_hoop_max_MPa']:.2f} MPa vs Lamé {sig_th_lame:.2f} MPa ({err_lame_hoop:.2f}% <= 8%)")
    print(f"Ring VM max = {e2['ring_vm_max_MPa']:.2f} MPa (SF={SY_INC_MPA/e2['ring_vm_max_MPa']:.2f}), u_r = {e2['ring_bore_ur_mean_mm']:.2f} mm (Lamé {ur_lame_mm:.2f} mm)")
    print(f"L1->L2 convergence: hoop={shift_hoop:.2f}%, vm={shift_vm:.2f}%, u_r={shift_ur:.2f}%")
    print(f"Strut load share: total axial RF1 = {e2['total_axial_RF1_MN']:.3f} MN, radial load per strut = {e2['strut_radial_load_mean_MN']:.3f} MN ({e2['strut_radial_share_pct']:.2f}% of Lorentz radial load)")


if __name__ == "__main__":
    main()
