"""
Model 2: Abaqus/Standard Cantilevered 3-Panel CFRP-Honeycomb Wing
Timoshenko Static Bending & Modal Frequency Verification (wing_timoshenko_check).

Generates wing_timoshenko_check.inp (SI units: m, N, kg, s, Pa), runs Abaqus/Standard
headlessly, extracts 1st bending frequency f_1 and static tip deflection w_tip under
F = 10.0 N tip load, and compares against closed-form Timoshenko beam theory.
"""

from __future__ import annotations

import json
import math
import os
import re
import subprocess
import sys

L = 1.80          # m, active wing length
W = 0.40          # m, wing width
H = 0.016         # m, total sandwich thickness (0.5 mm + 15.0 mm + 0.5 mm)
T_FACE = 0.0005   # m
T_CORE = 0.0150   # m
EI_TARGET = 1561.6       # N*m^2
KGA_TARGET = 1.116e6     # N
MASS_TARGET = 4.80       # kg
F_TIP = 10.0             # N

NX = 36
NY = 8


def write_wing_inp(inp_path: str) -> None:
    lines = []
    lines.append("*HEADING")
    lines.append("3-Panel CFRP-Honeycomb Solar Wing - Timoshenko Bending & Modal Check (SI: m, N, kg, s)")
    lines.append("**")
    lines.append("*NODE, NSET=ALL_NODES")

    # Grid: i in 0..NX (x), j in 0..NY (y)
    # Node ID = i * (NY + 1) + j + 1
    def nid(i: int, j: int) -> int:
        return i * (NY + 1) + j + 1

    for i in range(NX + 1):
        x = L * i / NX
        for j in range(NY + 1):
            y = -0.5 * W + W * j / NY
            lines.append(f"{nid(i, j)}, {x:.6f}, {y:.6f}, 0.0")

    lines.append("*ELEMENT, TYPE=S4R, ELSET=WING_SHELL")
    eid = 1
    for i in range(NX):
        for j in range(NY):
            n1 = nid(i, j)
            n2 = nid(i + 1, j)
            n3 = nid(i + 1, j + 1)
            n4 = nid(i, j + 1)
            lines.append(f"{eid}, {n1}, {n2}, {n3}, {n4}")
            eid += 1

    # Node sets: ROOT (x=0), TIP (x=L), TIP_CENTER (x=L, y=0)
    root_nodes = [nid(0, j) for j in range(NY + 1)]
    tip_nodes = [nid(NX, j) for j in range(NY + 1)]
    tip_center = nid(NX, NY // 2)

    lines.append("*NSET, NSET=ROOT_NODES")
    lines.append(", ".join(str(n) for n in root_nodes))
    lines.append("*NSET, NSET=TIP_NODES")
    lines.append(", ".join(str(n) for n in tip_nodes))
    lines.append("*NSET, NSET=TIP_CENTER")
    lines.append(str(tip_center))

    # Materials (SI: Pa, kg/m^3)
    # CFRP facesheet: E = 65.0 GPa, nu = 0.28, rho = 1600 kg/m^3
    # Core: E = 1.0 MPa, nu = 0.30, rho = 337.777778 kg/m^3 -> total mass = 4.800 kg
    lines.append("*MATERIAL, NAME=CFRP_FACE")
    lines.append("*ELASTIC")
    lines.append("6.50e10, 0.28")
    lines.append("*DENSITY")
    lines.append("1600.0")
    lines.append("*MATERIAL, NAME=AL_HONEYCOMB_CORE")
    lines.append("*ELASTIC")
    lines.append("1.0e6, 0.30")
    lines.append("*DENSITY")
    lines.append("337.777778")

    # Composite shell section + exact transverse shear stiffness kGA/W = 2.790e6 N/m
    lines.append("*SHELL SECTION, ELSET=WING_SHELL, COMPOSITE")
    lines.append(f"{T_FACE:.6f}, 3, CFRP_FACE, 0.0")
    lines.append(f"{T_CORE:.6f}, 3, AL_HONEYCOMB_CORE, 0.0")
    lines.append(f"{T_FACE:.6f}, 3, CFRP_FACE, 0.0")
    lines.append("*TRANSVERSE SHEAR STIFFNESS")
    lines.append(f"{KGA_TARGET / W:.6e}, {KGA_TARGET / W:.6e}, 0.0")

    # Clamped root BC
    lines.append("*BOUNDARY")
    lines.append("ROOT_NODES, ENCASTRE")

    # Step 1: Unstressed Modal Frequency Analysis (Lanczos, first 6 modes)
    lines.append("**")
    lines.append("*STEP, NAME=MODAL_CHECK")
    lines.append("*FREQUENCY, EIGENSOLVER=LANCZOS")
    lines.append("6, , , , ,")
    lines.append("*OUTPUT, FIELD, VARIABLE=PRESELECT")
    lines.append("*END STEP")

    # Step 2: Static Timoshenko Cantilever Bending (F_tip = 10.0 N in +Z)
    lines.append("**")
    lines.append("*STEP, NAME=STATIC_BENDING")
    lines.append("*STATIC")
    lines.append("1.0, 1.0, 1e-5, 1.0")
    lines.append("*CLOAD")
    # Uniformly distributed across tip width: corner nodes get 0.5*df, interior get df
    df = F_TIP / NY
    for j in range(NY + 1):
        w_j = 0.5 * df if (j == 0 or j == NY) else df
        lines.append(f"{nid(NX, j)}, 3, {w_j:.8f}")
    lines.append("*NODE PRINT, NSET=TIP_CENTER")
    lines.append("U")
    lines.append("*NODE PRINT, NSET=ROOT_NODES, TOTALS=YES")
    lines.append("RF")
    lines.append("*OUTPUT, FIELD, VARIABLE=PRESELECT")
    lines.append("*END STEP")

    with open(inp_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def parse_dat(dat_path: str) -> dict:
    with open(dat_path, "r", encoding="utf-8", errors="replace") as f:
        text = f.read()

    # Parse eigenfrequencies from EIGENVALUE OUTPUT table
    freqs_hz = []
    in_eig = False
    for line in text.splitlines():
        if "MODE NO" in line and "EIGENVALUE" in line:
            in_eig = True
            continue
        if in_eig:
            m = re.match(r"^\s*(\d+)\s+[\d.E+-]+\s+[\d.E+-]+\s+([\d.E+-]+)\s+", line)
            if m:
                freqs_hz.append(float(m.group(2)))
            elif freqs_hz and line.strip() == "":
                in_eig = False

    # Parse TIP_CENTER U3
    w_tip_m = None
    m_u = re.search(
        r"THE FOLLOWING TABLE IS PRINTED FOR NODES BELONGING TO NODE SET TIP_CENTER.*?\n\s*NODE FOOT-\s+U1\s+U2\s+U3.*?\n\s*\d+\s+([\d.E+-]+)\s+([\d.E+-]+)\s+([\d.E+-]+)",
        text,
        re.S,
    )
    if m_u:
        w_tip_m = float(m_u.group(3))

    # Parse total reaction force RF3 at ROOT_NODES
    rf3_total = None
    m_rf = re.search(
        r"THE FOLLOWING TABLE IS PRINTED FOR NODES BELONGING TO NODE SET ROOT_NODES.*?TOTAL\s+([\d.E+-]+)\s+([\d.E+-]+)\s+([\d.E+-]+)",
        text,
        re.S,
    )
    if m_rf:
        rf3_total = float(m_rf.group(3))

    return {
        "frequencies_Hz": freqs_hz,
        "f1_Hz": freqs_hz[0] if freqs_hz else None,
        "w_tip_m": w_tip_m,
        "w_tip_mm": w_tip_m * 1000.0 if w_tip_m is not None else None,
        "RF3_total_N": rf3_total,
    }


def main() -> None:
    fea_dir = os.path.dirname(os.path.abspath(__file__))
    job_name = "wing_timoshenko_check"
    inp_path = os.path.join(fea_dir, f"{job_name}.inp")
    write_wing_inp(inp_path)
    print(f"Wrote {inp_path}")

    cmd = ["abaqus", f"job={job_name}", "interactive", "ask_delete=OFF"]
    proc = subprocess.run(cmd, cwd=fea_dir, shell=True, capture_output=True, text=True)
    print("Abaqus exit code:", proc.returncode)
    if proc.returncode != 0:
        print(proc.stdout)
        print(proc.stderr)
        sys.exit(proc.returncode)

    dat_path = os.path.join(fea_dir, f"{job_name}.dat")
    parsed = parse_dat(dat_path)

    # Analytical Timoshenko cantilever formulas
    mu = MASS_TARGET / L
    w_bend_m = (F_TIP * L**3) / (3.0 * EI_TARGET)
    w_shear_m = (F_TIP * L) / KGA_TARGET
    w_anal_mm = (w_bend_m + w_shear_m) * 1000.0
    f1_anal_Hz = (1.87510407**2 / (2.0 * math.pi * L**2)) * math.sqrt(EI_TARGET / mu)

    w_err_pct = abs(parsed["w_tip_mm"] - w_anal_mm) / w_anal_mm * 100.0
    f1_err_pct = abs(parsed["f1_Hz"] - f1_anal_Hz) / f1_anal_Hz * 100.0

    result = {
        "job": job_name,
        "element_type": "S4R",
        "num_elements": NX * NY,
        "num_nodes": (NX + 1) * (NY + 1),
        "F_tip_N": F_TIP,
        "analytical": {
            "w_tip_mm": w_anal_mm,
            "w_bend_mm": w_bend_m * 1000.0,
            "w_shear_mm": w_shear_m * 1000.0,
            "f1_Hz": f1_anal_Hz,
        },
        "abaqus": parsed,
        "errors_pct": {
            "w_tip_pct": w_err_pct,
            "f1_pct": f1_err_pct,
            "RF3_equilibrium_pct": abs(parsed["RF3_total_N"] + F_TIP) / F_TIP * 100.0 if parsed["RF3_total_N"] is not None else None,
        },
    }

    res_dir = os.path.join(fea_dir, "results")
    os.makedirs(res_dir, exist_ok=True)
    out_json = os.path.join(res_dir, "wing_timoshenko_check.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    print(f"Analytical: w_tip = {w_anal_mm:.4f} mm, f1 = {f1_anal_Hz:.4f} Hz")
    print(f"Abaqus S4R: w_tip = {parsed['w_tip_mm']:.4f} mm ({w_err_pct:.2f}%), f1 = {parsed['f1_Hz']:.4f} Hz ({f1_err_pct:.2f}%)")
    print(f"RF3 total = {parsed['RF3_total_N']:.6f} N (applied = +{F_TIP:.1f} N)")
    print(f"Modes (Hz): {[round(x, 3) for x in parsed['frequencies_Hz']]}")


if __name__ == "__main__":
    main()
