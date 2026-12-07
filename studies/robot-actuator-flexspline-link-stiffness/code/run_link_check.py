"""
Model 1: Abaqus/Standard 3D Hollow Robotic Arm Link Cantilever Stiffness Check
(link_cantilever_check).

Geometry: Al 7075-T6 hollow circular tube, L = 350.0 mm, OD = 46.0 mm, ID = 38.0 mm (t = 4.0 mm)
Material: E = 71,700 MPa, nu = 0.33, rho = 2.81e-9 tonne/mm^3
Load:     Tip payload P = 180.0 N in -Z (M_root = 63.0 N*m = 63,000 N*mm)
Mesh:     Structured 3D C3D8I (incompatible-mode 8-node hex, 32 circ x 2 rad x 35 axial = 2,240 elems)

Verifies Abaqus tip deflection against analytical Timoshenko cantilever formula.
"""

from __future__ import annotations

import json
import math
import os
import re
import subprocess
import sys

L_LINK = 350.0    # mm
R_OUT = 23.0      # mm (OD = 46.0 mm)
R_IN = 19.0       # mm (ID = 38.0 mm)
E_AL = 71700.0    # MPa
NU_AL = 0.33
RHO_AL = 2.81e-9  # tonne/mm^3
P_TIP = 180.0     # N

N_THETA = 32
N_RAD = 2
N_AXIAL = 35


def write_link_inp(inp_path: str) -> None:
    lines = []
    lines.append("*HEADING")
    lines.append("Hollow Al 7075-T6 Robotic Arm Link Cantilever Stiffness Check (mm-N-tonne-s-MPa)")
    lines.append("**")
    lines.append("*NODE, NSET=ALL_NODES")

    def nid(ix: int, ir: int, it: int) -> int:
        it_mod = it % N_THETA
        return ix * ((N_RAD + 1) * N_THETA) + ir * N_THETA + it_mod + 1

    for ix in range(N_AXIAL + 1):
        x = L_LINK * ix / N_AXIAL
        for ir in range(N_RAD + 1):
            r = R_IN + (R_OUT - R_IN) * ir / N_RAD
            for it in range(N_THETA):
                th = 2.0 * math.pi * it / N_THETA
                y = r * math.cos(th)
                z = r * math.sin(th)
                lines.append(f"{nid(ix, ir, it)}, {x:.6f}, {y:.6f}, {z:.6f}")

    # Reference node at tip center (X = 350, Y = 0, Z = 0)
    rp_tip = (N_AXIAL + 1) * (N_RAD + 1) * N_THETA + 1
    lines.append(f"{rp_tip}, {L_LINK:.6f}, 0.0, 0.0")

    lines.append("*ELEMENT, TYPE=C3D8I, ELSET=LINK_SOLID")
    eid = 1
    for ix in range(N_AXIAL):
        for ir in range(N_RAD):
            for it in range(N_THETA):
                n1 = nid(ix, ir, it)
                n2 = nid(ix + 1, ir, it)
                n3 = nid(ix + 1, ir + 1, it)
                n4 = nid(ix, ir + 1, it)
                n5 = nid(ix, ir, it + 1)
                n6 = nid(ix + 1, ir, it + 1)
                n7 = nid(ix + 1, ir + 1, it + 1)
                n8 = nid(ix, ir + 1, it + 1)
                lines.append(f"{eid}, {n1}, {n2}, {n3}, {n4}, {n5}, {n6}, {n7}, {n8}")
                eid += 1

    # Node sets
    root_nodes = [nid(0, ir, it) for ir in range(N_RAD + 1) for it in range(N_THETA)]
    tip_nodes = [nid(N_AXIAL, ir, it) for ir in range(N_RAD + 1) for it in range(N_THETA)]

    def write_nset(name: str, nodes: list[int]) -> None:
        lines.append(f"*NSET, NSET={name}")
        for i in range(0, len(nodes), 16):
            lines.append(", ".join(str(n) for n in nodes[i:i + 16]))

    write_nset("ROOT_NODES", root_nodes)
    write_nset("TIP_NODES", tip_nodes)
    lines.append("*NSET, NSET=RP_TIP")
    lines.append(str(rp_tip))

    # Tip face surface for distributing coupling (element face S4 is ix+1? Let's use node-based surface!)
    lines.append("*SURFACE, TYPE=NODE, NAME=TIP_NSURF")
    lines.append("TIP_NODES, 1.0")
    lines.append("*COUPLING, CONSTRAINT NAME=TIP_CPL, REF NODE=RP_TIP, SURFACE=TIP_NSURF")
    lines.append("*DISTRIBUTING")
    lines.append("1, 3")

    lines.append("*MATERIAL, NAME=AL7075_T6")
    lines.append("*ELASTIC")
    lines.append(f"{E_AL:.1f}, {NU_AL:.2f}")
    lines.append("*DENSITY")
    lines.append(f"{RHO_AL:.4e}")
    lines.append("*SOLID SECTION, ELSET=LINK_SOLID, MATERIAL=AL7075_T6")

    lines.append("*BOUNDARY")
    lines.append("ROOT_NODES, ENCASTRE")

    lines.append("**")
    lines.append("*STEP, NAME=TIP_LOAD, NLGEOM=NO")
    lines.append("*STATIC")
    lines.append("1.0, 1.0, 1e-5, 1.0")
    lines.append("*CLOAD")
    lines.append(f"RP_TIP, 3, {-P_TIP:.6f}")
    lines.append("*NODE PRINT, NSET=RP_TIP")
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

    u3_tip = None
    m_u = re.search(
        r"THE FOLLOWING TABLE IS PRINTED FOR NODES BELONGING TO NODE SET RP_TIP.*?\n\s*NODE FOOT-\s+U1\s+U2\s+U3.*?\n\s*\d+\s+([\d.E+-]+)\s+([\d.E+-]+)\s+([\d.E+-]+)",
        text,
        re.S,
    )
    if m_u:
        u3_tip = float(m_u.group(3))

    rf3_tot = None
    m_rf = re.search(
        r"THE FOLLOWING TABLE IS PRINTED FOR NODES BELONGING TO NODE SET ROOT_NODES.*?TOTAL\s+([\d.E+-]+)\s+([\d.E+-]+)\s+([\d.E+-]+)",
        text,
        re.S,
    )
    if m_rf:
        rf3_tot = float(m_rf.group(3))

    return {
        "u3_tip_mm": u3_tip,
        "delta_link_mm": abs(u3_tip) if u3_tip is not None else None,
        "RF3_total_N": rf3_tot,
    }


def main() -> None:
    solver_dir = os.path.dirname(os.path.abspath(__file__))
    res_dir = os.path.join(solver_dir, "results")
    os.makedirs(res_dir, exist_ok=True)

    job_name = "link_cantilever_check"
    inp_path = os.path.join(solver_dir, f"{job_name}.inp")
    write_link_inp(inp_path)
    print(f"Wrote {inp_path}")

    cmd = ["abaqus", f"job={job_name}", "cpus=4", "interactive", "ask_delete=OFF"]
    proc = subprocess.run(cmd, cwd=solver_dir, shell=True, capture_output=True, text=True)
    print("Abaqus exit code:", proc.returncode)
    if proc.returncode != 0:
        print(proc.stdout)
        print(proc.stderr)
        sys.exit(proc.returncode)

    parsed = parse_dat(os.path.join(solver_dir, f"{job_name}.dat"))

    # Analytical Timoshenko cantilever for hollow circular tube (Cowper 1966 kappa)
    G_al = E_AL / (2.0 * (1.0 + NU_AL))
    A = math.pi * (R_OUT**2 - R_IN**2)
    I = (math.pi / 4.0) * (R_OUT**4 - R_IN**4)
    m = R_IN / R_OUT
    m2 = m * m
    kappa = (6.0 * (1.0 + NU_AL) * (1.0 + m2) ** 2) / (
        (7.0 + 6.0 * NU_AL) * (1.0 + m2) ** 2 + (20.0 + 12.0 * NU_AL) * m2
    )
    delta_bend = (P_TIP * L_LINK**3) / (3.0 * E_AL * I)
    delta_shear = (P_TIP * L_LINK) / (kappa * G_al * A)
    delta_anal = delta_bend + delta_shear
    err_pct = abs(parsed["delta_link_mm"] - delta_anal) / delta_anal * 100.0
    rf_err_pct = abs(parsed["RF3_total_N"] - P_TIP) / P_TIP * 100.0

    out = {
        "job": job_name,
        "element_type": "C3D8I",
        "num_elements": N_THETA * N_RAD * N_AXIAL,
        "num_nodes": (N_AXIAL + 1) * (N_RAD + 1) * N_THETA + 1,
        "P_tip_N": P_TIP,
        "M_root_Nm": P_TIP * L_LINK / 1000.0,
        "section": {
            "L_mm": L_LINK,
            "OD_mm": 2.0 * R_OUT,
            "ID_mm": 2.0 * R_IN,
            "A_mm2": A,
            "I_mm4": I,
            "G_MPa": G_al,
            "kappa_cowper": kappa,
        },
        "analytical": {
            "delta_bend_mm": delta_bend,
            "delta_shear_mm": delta_shear,
            "delta_total_mm": delta_anal,
        },
        "abaqus": parsed,
        "errors_pct": {
            "delta_link_pct": err_pct,
            "RF3_equilibrium_pct": rf_err_pct,
        },
    }

    out_path = os.path.join(res_dir, "link_cantilever_check.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    print(f"Analytical Timoshenko: delta = {delta_anal:.4f} mm (bend={delta_bend:.4f}, shear={delta_shear:.4f}, kappa={kappa:.4f})")
    print(f"Abaqus 3D C3D8I:       delta = {parsed['delta_link_mm']:.4f} mm (err = {err_pct:.2f}%), RF3 = {parsed['RF3_total_N']:.4f} N")


if __name__ == "__main__":
    main()
