"""
Structured 3D C3D8I Hex Mesh & Abaqus/Standard NLGEOM Surface-to-Surface Contact
Deck Generator for Study #18 (robot-actuator-flexspline-link-stiffness).

Generates 4 full-360-degree flexspline + elliptical wave-generator contact decks
in mm-N-tonne-s-MPa units (axis along +X, diaphragm X in [-4.5, 0], cup X in [0, 36]):
  - flexspline_rf1p5_L1.inp (r_f = 1.5 mm, coarse)
  - flexspline_rf1p5_L2.inp (r_f = 1.5 mm, baseline)
  - flexspline_rf1p5_L3.inp (r_f = 1.5 mm, fine)
  - flexspline_rf3p5_L2.inp (r_f = 3.5 mm, baseline relief fillet)
"""

from __future__ import annotations

import json
import math
import os
from typing import Dict, List, Tuple

SOLVER_DIR = os.path.dirname(os.path.abspath(__file__))
RES_DIR = os.path.join(SOLVER_DIR, "results")

# Locked generic geometry & materials (mm, N, tonne, s, MPa)
E_STEEL = 205000.0
NU_STEEL = 0.29
RHO_STEEL = 7.85e-9

R_MEAN = 30.0
T_WALL = 0.65
R_IN = R_MEAN - 0.5 * T_WALL    # 29.675 mm
R_OUT = R_MEAN + 0.5 * T_WALL   # 30.325 mm
L_CUP = 36.0                    # mm (X in [0, 36.0])
T_DIAPH = 4.5                   # mm (X in [-4.5, 0.0])
R_BORE = 12.0                   # mm (inner boss bore)
R_CLAMP = 17.0                  # mm (clamped inner boss radius)

U0_OVAL = 0.35                  # mm, radial ovalization amplitude r_cam(th) = R_in + u0*cos(2*th)
X_CAM_START = 24.0              # mm, wave-generator contact band start
X_CAM_END = 36.0                # mm, wave-generator contact band end
MU_CONTACT = 0.05               # rolling bearing friction coefficient

X_TORQUE_START = 26.0           # mm, outer rim torque application band
T_OUT_NMM = 63000.0             # 63.0 N*m = 63,000 N*mm rated actuator torque

MESH_SPECS = {
    "L1": {"n_theta": 64,  "n_wall": 2, "n_diaph": 6,  "n_fillet": 6,  "n_cup_low": 8,  "n_cup_cam": 8},
    "L2": {"n_theta": 96,  "n_wall": 3, "n_diaph": 8,  "n_fillet": 10, "n_cup_low": 12, "n_cup_cam": 12},
    "L3": {"n_theta": 128, "n_wall": 4, "n_diaph": 10, "n_fillet": 16, "n_cup_low": 16, "n_cup_cam": 16},
}


def build_2d_strip(rf: float, spec: Dict[str, int]) -> Tuple[List[List[Tuple[float, float]]], Dict[str, int]]:
    """
    Build a continuous 2D (X, r) structured grid strip [s_idx][ir_idx] from:
      - Inner boss bore (r = R_BORE = 12.0) across diaphragm to r = R_IN - rf
      - 90-deg circular root fillet of radius rf around (X_c = rf, r_c = R_IN - rf)
      - Thin cup wall from X = rf to X = 24.0 (n_cup_low) and X = 24.0 to X = 36.0 (n_cup_cam)
    ir = 0 is the inner/front surface (X=0 diaphragm front -> fillet arc -> r=R_IN cup bore).
    ir = n_wall is the outer/back surface (X=-4.5 diaphragm back -> outer corner -> r=R_OUT).
    """
    n_wall = spec["n_wall"]
    n_diaph = spec["n_diaph"]
    n_fillet = spec["n_fillet"]
    n_cup_low = spec["n_cup_low"]
    n_cup_cam = spec["n_cup_cam"]

    r_fillet_start = R_IN - rf
    # Ensure clamped radius R_CLAMP = 17.0 is an exact grid station in the diaphragm
    n_clamp = max(2, n_diaph // 3)
    n_web = n_diaph - n_clamp

    strip: List[List[Tuple[float, float]]] = []
    markers: Dict[str, int] = {}

    def add_station(x_in: float, r_in: float, x_out: float, r_out: float) -> None:
        row = []
        for ir in range(n_wall + 1):
            xi = ir / float(n_wall)
            x = x_in + xi * (x_out - x_in)
            r = r_in + xi * (r_out - r_in)
            row.append((x, r))
        strip.append(row)

    # 1. Clamped boss: r in [R_BORE, R_CLAMP]
    for i in range(n_clamp):
        f = i / float(n_clamp)
        r = R_BORE + f * (R_CLAMP - R_BORE)
        add_station(0.0, r, -T_DIAPH, r)
    markers["s_clamp_end"] = len(strip)  # station at r = R_CLAMP

    # 2. Diaphragm web: r in [R_CLAMP, R_IN - rf] (gently graded toward fillet)
    for i in range(n_web):
        f = i / float(n_web)
        r = R_CLAMP + f * (r_fillet_start - R_CLAMP)
        add_station(0.0, r, -T_DIAPH, r)
    markers["s_fillet_start"] = len(strip)

    # 3. 90-deg circular root fillet block: alpha in [0, pi/2]
    # Outer boundary smoothly traces (-4.5, R_IN-rf) -> (-4.5, R_OUT) -> (rf, R_OUT)
    # with a rounded outer corner (radius 0.8 mm) so every quad has well-conditioned angles!
    xc_in, rc_in = rf, R_IN - rf
    # Piecewise arc-length parameterization of outer L-corner with R_ext = 0.8 mm blend
    r_ext = 0.8
    len1 = max(0.2, (R_OUT - r_ext) - r_fillet_start)
    len2 = 0.5 * math.pi * r_ext
    len3 = max(0.2, (rf + T_DIAPH) - r_ext)
    len_tot = len1 + len2 + len3

    def outer_corner_pt(u: float) -> Tuple[float, float]:
        s_len = u * len_tot
        if s_len <= len1:
            return (-T_DIAPH, r_fillet_start + s_len)
        elif s_len <= len1 + len2:
            ang = (s_len - len1) / r_ext  # 0 .. pi/2
            x = (-T_DIAPH + r_ext) - r_ext * math.cos(ang)
            r = (R_OUT - r_ext) + r_ext * math.sin(ang)
            return (x, r)
        else:
            rem = s_len - len1 - len2
            return (-T_DIAPH + r_ext + rem, R_OUT)

    for k in range(n_fillet):
        u = k / float(n_fillet)
        alpha = 0.5 * math.pi * u
        x_in = xc_in - rf * math.cos(alpha)
        r_in = rc_in + rf * math.sin(alpha)
        x_out, r_out = outer_corner_pt(u)
        add_station(x_in, r_in, x_out, r_out)
    markers["s_fillet_end"] = len(strip)  # station at X = rf, r = R_IN..R_OUT

    # 4. Lower cup wall: X in [rf, X_CAM_START = 24.0] (slightly graded finer near fillet)
    for i in range(n_cup_low):
        u = i / float(n_cup_low)
        # Gentle grading u_g = 0.65*u + 0.35*u^2 gives finer elements leaving the fillet
        ug = 0.65 * u + 0.35 * (u * u)
        x = rf + ug * (X_CAM_START - rf)
        add_station(x, R_IN, x, R_OUT)
    markers["s_cam_start"] = len(strip)

    # 5. Upper cup wall (cam contact band): X in [X_CAM_START = 24.0, L_CUP = 36.0]
    for i in range(n_cup_cam + 1):
        u = i / float(n_cup_cam)
        x = X_CAM_START + u * (L_CUP - X_CAM_START)
        add_station(x, R_IN, x, R_OUT)
    markers["s_rim_end"] = len(strip) - 1

    return strip, markers


def write_flexspline_inp(job_name: str, rf: float, mesh_level: str) -> Dict:
    spec = MESH_SPECS[mesh_level]
    n_theta = spec["n_theta"]
    n_wall = spec["n_wall"]

    strip, markers = build_2d_strip(rf, spec)
    n_s = len(strip)  # number of stations along strip (0 .. n_s - 1)

    lines: List[str] = []
    lines.append("*HEADING")
    lines.append(f"Flexspline Cup 3D NLGEOM Elliptical Contact + 63 Nm Torque (rf={rf:.1f}mm, {mesh_level})")
    lines.append("** Units: mm, N, tonne, s, MPa")
    lines.append("**")

    # ------------------------------------------------------------------
    # 1. NODES: Flexspline solid (Part 1) + Wave-Generator Cam shell (Part 2)
    # ------------------------------------------------------------------
    lines.append("*NODE, NSET=ALL_NODES")

    def flex_nid(s: int, ir: int, it: int) -> int:
        it_m = it % n_theta
        return s * ((n_wall + 1) * n_theta) + ir * n_theta + it_m + 1

    for s in range(n_s):
        for ir in range(n_wall + 1):
            x, r = strip[s][ir]
            for it in range(n_theta):
                th = 2.0 * math.pi * it / n_theta
                y = r * math.cos(th)
                z = r * math.sin(th)
                lines.append(f"{flex_nid(s, ir, it)}, {x:.6f}, {y:.6f}, {z:.6f}")

    n_flex_nodes = n_s * (n_wall + 1) * n_theta

    # Wave-generator cam nodes: X in [23.5, 36.5] mm (slightly wider than 24..36 contact band)
    n_cam_x = spec["n_cup_cam"] + 2
    cam_x_vals = [23.5 + (36.5 - 23.5) * i / float(n_cam_x) for i in range(n_cam_x + 1)]
    cam_node_offset = n_flex_nodes + 1000

    def cam_nid(ix: int, it: int) -> int:
        it_m = it % n_theta
        return cam_node_offset + ix * n_theta + it_m + 1

    for ix, x in enumerate(cam_x_vals):
        for it in range(n_theta):
            th = 2.0 * math.pi * it / n_theta
            y = R_IN * math.cos(th)
            z = R_IN * math.sin(th)
            lines.append(f"{cam_nid(ix, it)}, {x:.6f}, {y:.6f}, {z:.6f}")

    # ------------------------------------------------------------------
    # 2. ELEMENTS: Flexspline C3D8I + Cam S4R
    # ------------------------------------------------------------------
    lines.append("*ELEMENT, TYPE=C3D8I, ELSET=FLEX_SOLID")
    eid = 1
    inner_contact_elems: List[int] = []
    # Include 2 axial rows below X_CAM_START so slave surface smoothly covers cam lead-in
    s_slave_start = max(markers["s_fillet_end"] + 1, markers["s_cam_start"] - 2)

    for s in range(n_s - 1):
        for ir in range(n_wall):
            for it in range(n_theta):
                n1 = flex_nid(s, ir, it)
                n2 = flex_nid(s + 1, ir, it)
                n3 = flex_nid(s + 1, ir + 1, it)
                n4 = flex_nid(s, ir + 1, it)
                n5 = flex_nid(s, ir, it + 1)
                n6 = flex_nid(s + 1, ir, it + 1)
                n7 = flex_nid(s + 1, ir + 1, it + 1)
                n8 = flex_nid(s, ir + 1, it + 1)
                lines.append(f"{eid}, {n1}, {n2}, {n3}, {n4}, {n5}, {n6}, {n7}, {n8}")
                if ir == 0 and s >= s_slave_start:
                    inner_contact_elems.append(eid)
                eid += 1

    n_flex_elems = eid - 1

    # Cam S4R elements: node order (ix, it), (ix, it+1), (ix+1, it+1), (ix+1, it) -> SPOS normal = +e_r!
    cam_elem_offset = n_flex_elems + 1000
    lines.append("*ELEMENT, TYPE=S4R, ELSET=CAM_SHELL")
    cam_eid = cam_elem_offset + 1
    for ix in range(n_cam_x):
        for it in range(n_theta):
            c1 = cam_nid(ix, it)
            c2 = cam_nid(ix, it + 1)
            c3 = cam_nid(ix + 1, it + 1)
            c4 = cam_nid(ix + 1, it)
            lines.append(f"{cam_eid}, {c1}, {c2}, {c3}, {c4}")
            cam_eid += 1

    # ------------------------------------------------------------------
    # 3. NODE SETS, ELEMENT SETS, AND CONTACT SURFACES
    # ------------------------------------------------------------------
    def write_set(kind: str, name: str, ids: List[int]) -> None:
        lines.append(f"*{kind}, {kind}={name}")
        for i in range(0, len(ids), 16):
            lines.append(", ".join(str(v) for v in ids[i:i + 16]))

    # Clamped inner boss: all nodes with s <= s_clamp_end on back face (ir=n_wall) and bore (s=0)
    clamp_nodes = []
    for s in range(markers["s_clamp_end"] + 1):
        for ir in range(n_wall + 1):
            if s == 0 or ir == n_wall or ir == 0:
                for it in range(n_theta):
                    clamp_nodes.append(flex_nid(s, ir, it))
    clamp_nodes = sorted(set(clamp_nodes))
    write_set("NSET", "CLAMP_BOSS", clamp_nodes)

    # Fillet surface nodes (inner arc ir = 0, s in [s_fillet_start, s_fillet_end])
    fillet_nodes = [
        flex_nid(s, 0, it)
        for s in range(markers["s_fillet_start"], markers["s_fillet_end"] + 1)
        for it in range(n_theta)
    ]
    write_set("NSET", "FILLET_NODES", fillet_nodes)

    # Open rim nodes (X = 36.0 mm, all radial layers)
    rim_nodes = [
        flex_nid(markers["s_rim_end"], ir, it)
        for ir in range(n_wall + 1)
        for it in range(n_theta)
    ]
    write_set("NSET", "OPEN_RIM_NODES", rim_nodes)

    # Cam nodes
    cam_nodes = [cam_nid(ix, it) for ix in range(n_cam_x + 1) for it in range(n_theta)]
    write_set("NSET", "CAM_NODES", cam_nodes)

    # Contact element sets & surfaces
    write_set("ELSET", "FLEX_INNER_EL", inner_contact_elems)
    lines.append("*SURFACE, TYPE=ELEMENT, NAME=FLEX_INNER_SURF")
    lines.append("FLEX_INNER_EL, S3")
    lines.append("*SURFACE, TYPE=ELEMENT, NAME=CAM_OUTER_SURF")
    lines.append("CAM_SHELL, SPOS")

    # ------------------------------------------------------------------
    # 4. MATERIALS, SECTIONS, AND CONTACT INTERACTION
    # ------------------------------------------------------------------
    lines.append("*MATERIAL, NAME=STEEL_4340")
    lines.append("*ELASTIC")
    lines.append(f"{E_STEEL:.1f}, {NU_STEEL:.2f}")
    lines.append("*DENSITY")
    lines.append(f"{RHO_STEEL:.4e}")
    lines.append("*SOLID SECTION, ELSET=FLEX_SOLID, MATERIAL=STEEL_4340")

    lines.append("*MATERIAL, NAME=CAM_RIGID_LIKE")
    lines.append("*ELASTIC")
    lines.append("2.0e7, 0.30")
    lines.append("*SHELL SECTION, ELSET=CAM_SHELL, MATERIAL=CAM_RIGID_LIKE")
    lines.append("1.0, 3")

    lines.append("*SURFACE INTERACTION, NAME=WG_CONTACT")
    lines.append("*FRICTION")
    lines.append(f"{MU_CONTACT:.3f}")
    lines.append("*SURFACE BEHAVIOR, PRESSURE-OVERCLOSURE=HARD")
    lines.append("*CONTACT PAIR, INTERACTION=WG_CONTACT, TYPE=SURFACE TO SURFACE, NO THICKNESS")
    lines.append("FLEX_INNER_SURF, CAM_OUTER_SURF")

    # ------------------------------------------------------------------
    # 5. INITIAL BOUNDARY CONDITIONS
    # ------------------------------------------------------------------
    lines.append("*BOUNDARY")
    lines.append("CLAMP_BOSS, ENCASTRE")
    # Fix cam rotations so S4R shells have zero unconstrained rotational DOFs
    lines.append("CAM_NODES, 4, 6, 0.0")

    # ------------------------------------------------------------------
    # 6. STEP 1: PRELOAD_OVALIZE (NLGEOM=YES, Surface-to-Surface Contact)
    # Morph wave-generator cam from circular R_in to ellipse R_in + u0*cos(2*theta)
    # with smooth 0.06 mm axial lead-in crown over X in [23.5, 24.8] mm.
    # ------------------------------------------------------------------
    lines.append("**")
    lines.append("*STEP, NAME=PRELOAD_OVALIZE, NLGEOM=YES, INC=100")
    lines.append("*STATIC")
    lines.append("0.1, 1.0, 1e-5, 0.2")
    lines.append("*CONTACT CONTROLS, STABILIZE=0.002")
    lines.append("*BOUNDARY")
    for ix, x in enumerate(cam_x_vals):
        # Conical-generator crowned wave-generator profile matching flexspline cup deflection
        # u_r(X, th) = (X / L_CUP) * u0 * cos(2*th) over X in [24, 36] mm, with smooth lead-in
        x_eff = min(x, L_CUP)
        if x < 24.8:
            xi_c = (24.8 - x) / (24.8 - 23.5)
            crown = 0.04 * (xi_c ** 2)
        else:
            crown = 0.0
        for it in range(n_theta):
            th = 2.0 * math.pi * it / n_theta
            ur = (x_eff / L_CUP) * U0_OVAL * math.cos(2.0 * th) - crown
            uy = ur * math.cos(th)
            uz = ur * math.sin(th)
            nid_c = cam_nid(ix, it)
            lines.append(f"{nid_c}, 1, 1, 0.0")
            lines.append(f"{nid_c}, 2, 2, {uy:.8e}")
            lines.append(f"{nid_c}, 3, 3, {uz:.8e}")

    lines.append("*OUTPUT, FIELD")
    lines.append("*NODE OUTPUT")
    lines.append("U, RF")
    lines.append("*ELEMENT OUTPUT, ELSET=FLEX_SOLID")
    lines.append("S, E")
    lines.append("*CONTACT OUTPUT")
    lines.append("CSTRESS, CDISP")
    lines.append("*END STEP")

    # ------------------------------------------------------------------
    # 7. STEP 2: RATED_TORQUE (NLGEOM=YES, T_out = 63.0 N*m = 63,000 N*mm)
    # Maintain elliptical cam contact; apply uniform tangential shear traction
    # on outer rim nodes (X in [26.0, 36.0], ir = n_wall) with ZERO radial constraint.
    # ------------------------------------------------------------------
    lines.append("**")
    lines.append("*STEP, NAME=RATED_TORQUE, NLGEOM=YES, INC=100")
    lines.append("*STATIC")
    lines.append("0.2, 1.0, 1e-5, 0.25")

    # Collect outer-rim torque band stations (X >= X_TORQUE_START)
    torque_stations = [s for s in range(n_s) if strip[s][n_wall][0] >= X_TORQUE_START - 1e-6]
    # Trapezoidal axial weights so traction is uniform per unit length
    s_weights: Dict[int, float] = {}
    for idx_t, s in enumerate(torque_stations):
        w = 0.5 if (idx_t == 0 or idx_t == len(torque_stations) - 1) else 1.0
        s_weights[s] = w
    total_w = sum(s_weights.values()) * n_theta
    # Each weighted unit carries tangential force f_unit such that sum(r_out * f_theta) = T_OUT_NMM
    f_unit = T_OUT_NMM / (R_OUT * total_w)

    lines.append("*CLOAD")
    for s, w in s_weights.items():
        f_th = f_unit * w
        for it in range(n_theta):
            th = 2.0 * math.pi * it / n_theta
            fy = -f_th * math.sin(th)
            fz = f_th * math.cos(th)
            nid_f = flex_nid(s, n_wall, it)
            lines.append(f"{nid_f}, 2, {fy:.8e}")
            lines.append(f"{nid_f}, 3, {fz:.8e}")

    lines.append("*OUTPUT, FIELD")
    lines.append("*NODE OUTPUT")
    lines.append("U, RF")
    lines.append("*ELEMENT OUTPUT, ELSET=FLEX_SOLID")
    lines.append("S, E")
    lines.append("*CONTACT OUTPUT")
    lines.append("CSTRESS, CDISP")
    lines.append("*END STEP")

    inp_path = os.path.join(SOLVER_DIR, f"{job_name}.inp")
    with open(inp_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    meta = {
        "job": job_name,
        "rf_mm": rf,
        "mesh_level": mesh_level,
        "element_type": "C3D8I",
        "n_theta": n_theta,
        "n_wall": n_wall,
        "n_fillet_arc": spec["n_fillet"],
        "flex_elements_C3D8I": n_flex_elems,
        "flex_nodes": n_flex_nodes,
        "cam_elements_S4R": n_cam_x * n_theta,
        "markers": markers,
    }
    print(f"[{job_name}] Wrote {inp_path}: {n_flex_elems} C3D8I elems, {n_flex_nodes} nodes (rf={rf:.1f} mm, {mesh_level})")
    return meta


def main() -> None:
    os.makedirs(RES_DIR, exist_ok=True)
    jobs = [
        ("flexspline_rf1p5_L1", 1.5, "L1"),
        ("flexspline_rf1p5_L2", 1.5, "L2"),
        ("flexspline_rf1p5_L3", 1.5, "L3"),
        ("flexspline_rf3p5_L2", 3.5, "L2"),
    ]
    all_meta = [write_flexspline_inp(j, rf, lvl) for j, rf, lvl in jobs]
    out_meta = os.path.join(RES_DIR, "flexspline_mesh_meta.json")
    with open(out_meta, "w", encoding="utf-8") as f:
        json.dump(all_meta, f, indent=2)
    print(f"Saved {out_meta}")


if __name__ == "__main__":
    main()
