#!/usr/bin/env python3
"""Parametric OpenFOAM 13 steady laminar CHT case generator for Study #14:
datacenter-coldplate-jet-vs-microchannel (2 kW cold plate, 100 channels vs 22x22 jets).

Generates pure blockMesh multi-region cases (fluid + solid) using OpenFOAM 13
foamMultiRun (fluid + solid regionSolvers, coupledTemperature, externalTemperature).
"""
import argparse
import math
import os
from pathlib import Path

# ==============================================================================
# Physical constants & geometry (PLAN.md Sections 2-5, verified against verify.py)
# ==============================================================================
WATER = {
    30: {"rho": 995.65, "mu": 0.79722e-3, "cp": 4180.1, "k": 0.61450, "Pr_ref": 5.43},
    40: {"rho": 992.22, "mu": 0.65272e-3, "cp": 4179.6, "k": 0.62856, "Pr_ref": 4.340},
}
COPPER = {"rho": 8940.0, "cp": 385.0, "k": 390.0}

L_PLATE = 45.0e-3       # m, x in [0, 0.045]
DIE = 28.3e-3           # m, centered in x
X_DIE_0 = 0.5 * (L_PLATE - DIE)   # 0.00835 m
X_DIE_1 = 0.5 * (L_PLATE + DIE)   # 0.03665 m
Q_TOTAL = 2000.0        # W
T_BASE = 3.0e-3         # m, copper base z in [0, 3] mm

# Microchannel strip (100 channels across 45 mm)
N_CH = 100
PITCH_CH = L_PLATE / N_CH         # 0.45 mm
W_CH = 0.25e-3                    # 0.25 mm
H_CH = 2.0e-3                     # 2.00 mm (z in [3, 5] mm)
T_LID = 1.0e-3                    # 1.00 mm (z in [5, 6] mm)
T_FIN_HALF = 0.5 * (PITCH_CH - W_CH)  # 0.10 mm each side

# Jet-impingement strip (22 x 22 array across 45 mm)
N_JET = 22
PITCH_JET = L_PLATE / N_JET       # 2.0454545 mm
D_JET = 0.30e-3                   # 0.30 mm nominal round nozzle
C_ORIFICE = math.sqrt(math.pi * D_JET ** 2 / 4.0)  # 0.265868 mm square-equivalent side
H_CAVITY = 0.75e-3                # z in [3.0, 3.75] mm
T_ORIFICE = 1.0e-3                # z in [3.75, 4.75] mm
H_PLENUM = 2.0e-3                 # z in [4.75, 6.75] mm

# Mesh levels
CHANNEL_MESH = {
    "L1": {"nx": (42, 140, 42), "ny": (3, 8, 3),  "nz": (8, 16, 4)},
    "L2": {"nx": (56, 188, 56), "ny": (3, 10, 3), "nz": (12, 24, 6)},
    "L3": {"nx": (75, 250, 75), "ny": (4, 14, 4), "nz": (15, 32, 7)},
}

JET_MESH = {
    "L1": {"n_gap": 4, "n_orf": 3, "nz_base": 6,  "nz_cav": 10, "nz_orf": 6,  "nz_plen": 6},
    "L2": {"n_gap": 5, "n_orf": 4, "nz_base": 10, "nz_cav": 14, "nz_orf": 10, "nz_plen": 8},
    "L3": {"n_gap": 7, "n_orf": 6, "nz_base": 12, "nz_cav": 20, "nz_orf": 14, "nz_plen": 10},
}

CASES = {
    "M1": ("channel", 4.0, 30, "L1"),
    "M2": ("channel", 4.0, 30, "L2"),
    "M3": ("channel", 4.0, 30, "L3"),
    "M4": ("channel", 3.0, 30, "L2"),
    "M5": ("channel", 6.0, 30, "L2"),
    "M6": ("channel", 4.0, 40, "L2"),
    "J1": ("jet",     4.0, 30, "L1"),
    "J2": ("jet",     4.0, 30, "L2"),
    "J3": ("jet",     4.0, 30, "L3"),
    "J4": ("jet",     3.0, 30, "L2"),
    "J5": ("jet",     6.0, 30, "L2"),
    "J6": ("jet",     4.0, 40, "L2"),
}


def foam_header(cls, obj, loc=None):
    loc_line = f'    location    "{loc}";\n' if loc else ""
    return (
        "/*--------------------------------*- C++ -*----------------------------------*\\\n"
        "  =========                 |\n"
        "  \\\\      /  F ield         | OpenFOAM: The Open Source CFD Toolbox\n"
        "   \\\\    /   O peration     | Website:  https://openfoam.org\n"
        "    \\\\  /    A nd           | Version:  13\n"
        "     \\\\/     M anipulation  |\n"
        "\\*---------------------------------------------------------------------------*/\n"
        "FoamFile\n"
        "{\n"
        "    format      ascii;\n"
        f"    class       {cls};\n"
        f"{loc_line}"
        f"    object      {obj};\n"
        "}\n"
        "// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //\n\n"
    )


def write_text(path: Path, content: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8", newline="\n")


def build_channel_blockmesh(mesh_level: str) -> str:
    cfg = CHANNEL_MESH[mesh_level]
    xs = [0.0, X_DIE_0, X_DIE_1, L_PLATE]
    ys = [0.0, T_FIN_HALF, T_FIN_HALF + W_CH, PITCH_CH]
    zs = [0.0, T_BASE, T_BASE + H_CH, T_BASE + H_CH + T_LID]

    nx, ny, nz = cfg["nx"], cfg["ny"], cfg["nz"]

    # Vertex indexing: v(ix, iy, iz)
    def vid(ix, iy, iz):
        return (iz * 4 + iy) * 4 + ix

    verts = []
    for iz, z in enumerate(zs):
        for iy, y in enumerate(ys):
            for ix, x in enumerate(xs):
                verts.append(f"    ({x:.9g} {y:.9g} {z:.9g})")

    blocks = []
    # Grading: grade z in base toward z=T_BASE (ratio 0.25), channel symmetric in y and z toward walls
    for iz in range(3):
        for iy in range(3):
            for ix in range(3):
                v0 = vid(ix, iy, iz)
                v1 = vid(ix + 1, iy, iz)
                v2 = vid(ix + 1, iy + 1, iz)
                v3 = vid(ix, iy + 1, iz)
                v4 = vid(ix, iy, iz + 1)
                v5 = vid(ix + 1, iy, iz + 1)
                v6 = vid(ix + 1, iy + 1, iz + 1)
                v7 = vid(ix, iy + 1, iz + 1)

                zone = "fluid" if (iz == 1 and iy == 1) else "solid"
                gx = "1"
                if iy == 1:
                    # Symmetric grading in channel y toward fin walls
                    gy = "((0.5 0.5 2.5) (0.5 0.5 0.4))"
                elif iy == 0:
                    gy = "0.5"
                else:
                    gy = "2.0"

                if iz == 0:
                    gz = "0.25"  # finer near fluid interface z=3mm
                elif iz == 1:
                    # Symmetric grading in channel z toward base and lid (wall cell <= 0.03 mm in L2)
                    gz = "((0.5 0.5 4.0) (0.5 0.5 0.25))"
                else:
                    gz = "2.0"

                blocks.append(
                    f"    hex ({v0} {v1} {v2} {v3} {v4} {v5} {v6} {v7}) {zone} "
                    f"({nx[ix]} {ny[iy]} {nz[iz]}) simpleGrading ({gx} {gy} {gz})"
                )

    def face_x0(iy, iz):
        return f"        ({vid(0, iy, iz)} {vid(0, iy, iz+1)} {vid(0, iy+1, iz+1)} {vid(0, iy+1, iz)})"

    def face_x1(iy, iz):
        return f"        ({vid(3, iy, iz)} {vid(3, iy+1, iz)} {vid(3, iy+1, iz+1)} {vid(3, iy, iz+1)})"

    def face_y0(ix, iz):
        return f"        ({vid(ix, 0, iz)} {vid(ix+1, 0, iz)} {vid(ix+1, 0, iz+1)} {vid(ix, 0, iz+1)})"

    def face_y1(ix, iz):
        return f"        ({vid(ix, 3, iz)} {vid(ix, 3, iz+1)} {vid(ix+1, 3, iz+1)} {vid(ix+1, 3, iz)})"

    def face_z0(ix, iy):
        return f"        ({vid(ix, iy, 0)} {vid(ix, iy+1, 0)} {vid(ix+1, iy+1, 0)} {vid(ix+1, iy, 0)})"

    def face_z1(ix, iy):
        return f"        ({vid(ix, iy, 3)} {vid(ix+1, iy, 3)} {vid(ix+1, iy+1, 3)} {vid(ix, iy+1, 3)})"

    inlet_faces = [face_x0(1, 1)]
    outlet_faces = [face_x1(1, 1)]
    die_faces = [face_z0(1, iy) for iy in range(3)]

    cyclic_y0 = [face_y0(ix, iz) for iz in range(3) for ix in range(3)]
    cyclic_y1 = [face_y1(ix, iz) for iz in range(3) for ix in range(3)]

    solid_ext = []
    # z=0 outside die
    for ix in (0, 2):
        for iy in range(3):
            solid_ext.append(face_z0(ix, iy))
    # z=6mm top lid
    for ix in range(3):
        for iy in range(3):
            solid_ext.append(face_z1(ix, iy))
    # x=0 and x=L solid ends
    for iz in range(3):
        for iy in range(3):
            if not (iz == 1 and iy == 1):
                solid_ext.append(face_x0(iy, iz))
                solid_ext.append(face_x1(iy, iz))

    body = (
        foam_header("dictionary", "blockMeshDict", "system")
        + "scale 1;\n\n"
        + "vertices\n(\n" + "\n".join(verts) + "\n);\n\n"
        + "blocks\n(\n" + "\n".join(blocks) + "\n);\n\n"
        + "edges\n(\n);\n\n"
        + "boundary\n(\n"
        + "    inlet\n    {\n        type patch;\n        faces\n        (\n"
        + "\n".join(inlet_faces) + "\n        );\n    }\n"
        + "    outlet\n    {\n        type patch;\n        faces\n        (\n"
        + "\n".join(outlet_faces) + "\n        );\n    }\n"
        + "    die\n    {\n        type wall;\n        faces\n        (\n"
        + "\n".join(die_faces) + "\n        );\n    }\n"
        + "    solidExternal\n    {\n        type wall;\n        faces\n        (\n"
        + "\n".join(solid_ext) + "\n        );\n    }\n"
        + "    cyclicY0\n    {\n        type cyclic;\n        neighbourPatch cyclicY1;\n        faces\n        (\n"
        + "\n".join(cyclic_y0) + "\n        );\n    }\n"
        + "    cyclicY1\n    {\n        type cyclic;\n        neighbourPatch cyclicY0;\n        faces\n        (\n"
        + "\n".join(cyclic_y1) + "\n        );\n    }\n"
        + ");\n\n"
        + "mergePatchPairs\n(\n);\n"
    )
    return body


def build_jet_blockmesh(mesh_level: str) -> str:
    cfg = JET_MESH[mesh_level]
    n_gap = cfg["n_gap"]
    n_orf = cfg["n_orf"]

    # Build x-coordinates: 0, each orifice [xc-c/2, xc+c/2], die edges X_DIE_0 and X_DIE_1, L_PLATE
    x_pts = {0.0, L_PLATE, X_DIE_0, X_DIE_1}
    orifice_x_ranges = []
    for i in range(N_JET):
        xc = (i + 0.5) * PITCH_JET
        x0 = xc - 0.5 * C_ORIFICE
        x1 = xc + 0.5 * C_ORIFICE
        x_pts.add(x0)
        x_pts.add(x1)
        orifice_x_ranges.append((x0, x1))

    xs = sorted(x_pts)
    n_xseg = len(xs) - 1

    # Classify each x segment: is it an orifice segment?
    is_orf_x = []
    nx_list = []
    for ix in range(n_xseg):
        xm = 0.5 * (xs[ix] + xs[ix + 1])
        dx = xs[ix + 1] - xs[ix]
        orf = any(x0 < xm < x1 for x0, x1 in orifice_x_ranges)
        is_orf_x.append(orf)
        if orf:
            nx_list.append(n_orf)
        else:
            # Scale cells proportionally to segment length relative to standard inter-orifice gap
            gap_std = PITCH_JET - C_ORIFICE  # ~1.7796 mm
            nc = max(2, int(round(2 * n_gap * (dx / gap_std))))
            nx_list.append(nc)

    # y-coordinates: [0, (S-c)/2, (S+c)/2, S]
    y_orf0 = 0.5 * (PITCH_JET - C_ORIFICE)
    y_orf1 = 0.5 * (PITCH_JET + C_ORIFICE)
    ys = [0.0, y_orf0, y_orf1, PITCH_JET]
    ny_list = [n_gap, n_orf, n_gap]

    # z-coordinates: [0, T_BASE, T_BASE+H_CAVITY, T_BASE+H_CAVITY+T_ORIFICE, T_BASE+H_CAVITY+T_ORIFICE+H_PLENUM]
    zs = [
        0.0,
        T_BASE,
        T_BASE + H_CAVITY,
        T_BASE + H_CAVITY + T_ORIFICE,
        T_BASE + H_CAVITY + T_ORIFICE + H_PLENUM,
    ]
    nz_list = [cfg["nz_base"], cfg["nz_cav"], cfg["nz_orf"], cfg["nz_plen"]]

    nx_pts = len(xs)
    ny_pts = len(ys)

    def vid(ix, iy, iz):
        return (iz * ny_pts + iy) * nx_pts + ix

    verts = []
    for z in zs:
        for y in ys:
            for x in xs:
                verts.append(f"    ({x:.9g} {y:.9g} {z:.9g})")

    # Which (ix, iy, iz) blocks exist?
    # iz=0: solid base (all ix, iy)
    # iz=1: fluid cavity (all ix, iy)
    # iz=2: fluid orifices ONLY where is_orf_x[ix] and iy == 1
    # iz=3: fluid plenum (all ix, iy)
    def has_block(ix, iy, iz):
        if iz in (0, 1, 3):
            return True
        return is_orf_x[ix] and (iy == 1)

    blocks = []
    for iz in range(4):
        for iy in range(3):
            for ix in range(n_xseg):
                if not has_block(ix, iy, iz):
                    continue
                v0 = vid(ix, iy, iz)
                v1 = vid(ix + 1, iy, iz)
                v2 = vid(ix + 1, iy + 1, iz)
                v3 = vid(ix, iy + 1, iz)
                v4 = vid(ix, iy, iz + 1)
                v5 = vid(ix + 1, iy, iz + 1)
                v6 = vid(ix + 1, iy + 1, iz + 1)
                v7 = vid(ix, iy + 1, iz + 1)

                zone = "solid" if iz == 0 else "fluid"
                gx = "1"
                if iy == 0:
                    gy = "0.5"   # finer toward orifice edge
                elif iy == 1:
                    gy = "1"
                else:
                    gy = "2.0"   # finer toward orifice edge

                if iz == 0:
                    gz = "0.25"  # finer toward impingement wall z=3mm
                elif iz == 1:
                    # Finer at z=3mm impingement wall (<= 0.03 mm in L2)
                    gz = "4.0"
                elif iz == 2:
                    gz = "1"
                else:
                    gz = "2.0"   # finer near orifice plate inlet

                blocks.append(
                    f"    hex ({v0} {v1} {v2} {v3} {v4} {v5} {v6} {v7}) {zone} "
                    f"({nx_list[ix]} {ny_list[iy]} {nz_list[iz]}) simpleGrading ({gx} {gy} {gz})"
                )

    def f_x0(ix, iy, iz):
        return f"        ({vid(ix, iy, iz)} {vid(ix, iy, iz+1)} {vid(ix, iy+1, iz+1)} {vid(ix, iy+1, iz)})"

    def f_x1(ix, iy, iz):
        return f"        ({vid(ix+1, iy, iz)} {vid(ix+1, iy+1, iz)} {vid(ix+1, iy+1, iz+1)} {vid(ix+1, iy, iz+1)})"

    def f_y0(ix, iy, iz):
        return f"        ({vid(ix, iy, iz)} {vid(ix+1, iy, iz)} {vid(ix+1, iy, iz+1)} {vid(ix, iy, iz+1)})"

    def f_y1(ix, iy, iz):
        return f"        ({vid(ix, iy+1, iz)} {vid(ix, iy+1, iz+1)} {vid(ix+1, iy+1, iz+1)} {vid(ix+1, iy+1, iz)})"

    def f_z0(ix, iy, iz):
        return f"        ({vid(ix, iy, iz)} {vid(ix, iy+1, iz)} {vid(ix+1, iy+1, iz)} {vid(ix+1, iy, iz)})"

    def f_z1(ix, iy, iz):
        return f"        ({vid(ix, iy, iz+1)} {vid(ix+1, iy, iz+1)} {vid(ix+1, iy+1, iz+1)} {vid(ix, iy+1, iz+1)})"

    inlet_faces = []
    outlet_faces = []
    die_faces = []
    solid_ext = []
    fluid_walls = []
    cyclic_y0 = []
    cyclic_y1 = []

    for ix in range(n_xseg):
        xm = 0.5 * (xs[ix] + xs[ix + 1])
        in_die = (X_DIE_0 < xm < X_DIE_1)
        for iy in range(3):
            # Bottom of base (z=0)
            if in_die:
                die_faces.append(f_z0(ix, iy, 0))
            else:
                solid_ext.append(f_z0(ix, iy, 0))
            # Top of plenum (z=6.75mm) = inlet
            inlet_faces.append(f_z1(ix, iy, 3))
            # Cavity ceiling / plenum floor where no orifice
            if not (is_orf_x[ix] and iy == 1):
                fluid_walls.append(f_z1(ix, iy, 1))
                fluid_walls.append(f_z0(ix, iy, 3))
            else:
                # 4 internal walls of each square orifice (iz=2)
                fluid_walls.append(f_x0(ix, iy, 2))
                fluid_walls.append(f_x1(ix, iy, 2))
                fluid_walls.append(f_y0(ix, iy, 2))
                fluid_walls.append(f_y1(ix, iy, 2))

        # Cyclic y=0 and y=S on iz=0, 1, 3
        for iz in (0, 1, 3):
            cyclic_y0.append(f_y0(ix, 0, iz))
            cyclic_y1.append(f_y1(ix, 2, iz))

    # x=0 and x=L ends
    for iy in range(3):
        solid_ext.append(f_x0(0, iy, 0))
        solid_ext.append(f_x1(n_xseg - 1, iy, 0))
        # Cavity x=0 closed wall, x=L outlet
        fluid_walls.append(f_x0(0, iy, 1))
        outlet_faces.append(f_x1(n_xseg - 1, iy, 1))
        # Plenum x=0 and x=L closed walls
        fluid_walls.append(f_x0(0, iy, 3))
        fluid_walls.append(f_x1(n_xseg - 1, iy, 3))

    body = (
        foam_header("dictionary", "blockMeshDict", "system")
        + "scale 1;\n\n"
        + "vertices\n(\n" + "\n".join(verts) + "\n);\n\n"
        + "blocks\n(\n" + "\n".join(blocks) + "\n);\n\n"
        + "edges\n(\n);\n\n"
        + "boundary\n(\n"
        + "    inlet\n    {\n        type patch;\n        faces\n        (\n"
        + "\n".join(inlet_faces) + "\n        );\n    }\n"
        + "    outlet\n    {\n        type patch;\n        faces\n        (\n"
        + "\n".join(outlet_faces) + "\n        );\n    }\n"
        + "    die\n    {\n        type wall;\n        faces\n        (\n"
        + "\n".join(die_faces) + "\n        );\n    }\n"
        + "    solidExternal\n    {\n        type wall;\n        faces\n        (\n"
        + "\n".join(solid_ext) + "\n        );\n    }\n"
        + "    orificePlateWalls\n    {\n        type wall;\n        faces\n        (\n"
        + "\n".join(fluid_walls) + "\n        );\n    }\n"
        + "    cyclicY0\n    {\n        type cyclic;\n        neighbourPatch cyclicY1;\n        faces\n        (\n"
        + "\n".join(cyclic_y0) + "\n        );\n    }\n"
        + "    cyclicY1\n    {\n        type cyclic;\n        neighbourPatch cyclicY0;\n        faces\n        (\n"
        + "\n".join(cyclic_y1) + "\n        );\n    }\n"
        + ");\n\n"
        + "mergePatchPairs\n(\n);\n"
    )
    return body


def create_case(case_dir: Path, arch: str, flow_lpm: float, Tin_C: int, mesh_level: str, n_procs: int = 8, end_time: int = 2000):
    w = WATER[Tin_C]
    Tin_K = 273.15 + Tin_C
    # Exact Pr so OpenFOAM kappa = mu*Cp/Pr matches w["k"] to full precision
    Pr_exact = w["mu"] * w["cp"] / w["k"]

    n_strips = N_CH if arch == "channel" else N_JET
    pitch = PITCH_CH if arch == "channel" else PITCH_JET
    Q_strip = Q_TOTAL / n_strips
    A_die_strip = DIE * pitch
    q_flux = Q_strip / A_die_strip  # W/m^2 on die patch -> q_flux * A_die_strip == Q_strip exact
    Vdot_strip = (flow_lpm / 60000.0) / n_strips

    # Clean case dir if it exists
    case_dir.mkdir(parents=True, exist_ok=True)

    # 1. system/blockMeshDict
    bmd = build_channel_blockmesh(mesh_level) if arch == "channel" else build_jet_blockmesh(mesh_level)
    write_text(case_dir / "system" / "blockMeshDict", bmd)

    # 2. system/controlDict
    control_dict = (
        foam_header("dictionary", "controlDict", "system")
        + "regionSolvers\n{\n    fluid           fluid;\n    solid           solid;\n}\n\n"
        + "startFrom       startTime;\nstartTime       0;\nstopAt          endTime;\n"
        + f"endTime         {end_time};\n"
        + "deltaT          1;\nwriteControl    timeStep;\nwriteInterval   500;\npurgeWrite      2;\n"
        + "writeFormat     ascii;\nwritePrecision  8;\nwriteCompression off;\n"
        + "timeFormat      general;\ntimePrecision   6;\nrunTimeModifiable true;\nadjustTimeStep  off;\n\n"
        + "functions\n{\n"
        + "    dieTavg\n    {\n        type            surfaceFieldValue;\n"
        + "        libs            (\"libfieldFunctionObjects.so\");\n"
        + "        region          solid;\n        writeControl    timeStep;\n        writeInterval   10;\n"
        + "        writeFields     false;\n        surfaceFormat   none;\n        patch           die;\n"
        + "        operation       areaAverage;\n        fields          (T);\n    }\n"
        + "    dieTmax\n    {\n        type            surfaceFieldValue;\n"
        + "        libs            (\"libfieldFunctionObjects.so\");\n"
        + "        region          solid;\n        writeControl    timeStep;\n        writeInterval   10;\n"
        + "        writeFields     false;\n        surfaceFormat   none;\n        patch           die;\n"
        + "        operation       max;\n        fields          (T);\n    }\n"
        + "    dieTmin\n    {\n        type            surfaceFieldValue;\n"
        + "        libs            (\"libfieldFunctionObjects.so\");\n"
        + "        region          solid;\n        writeControl    timeStep;\n        writeInterval   10;\n"
        + "        writeFields     false;\n        surfaceFormat   none;\n        patch           die;\n"
        + "        operation       min;\n        fields          (T);\n    }\n"
        + "    inletP\n    {\n        type            surfaceFieldValue;\n"
        + "        libs            (\"libfieldFunctionObjects.so\");\n"
        + "        region          fluid;\n        writeControl    timeStep;\n        writeInterval   10;\n"
        + "        writeFields     false;\n        surfaceFormat   none;\n        patch           inlet;\n"
        + "        operation       areaAverage;\n        fields          (p_rgh p);\n    }\n"
        + "    outletP\n    {\n        type            surfaceFieldValue;\n"
        + "        libs            (\"libfieldFunctionObjects.so\");\n"
        + "        region          fluid;\n        writeControl    timeStep;\n        writeInterval   10;\n"
        + "        writeFields     false;\n        surfaceFormat   none;\n        patch           outlet;\n"
        + "        operation       areaAverage;\n        fields          (p_rgh p);\n    }\n"
        + "    inletMassFlow\n    {\n        type            surfaceFieldValue;\n"
        + "        libs            (\"libfieldFunctionObjects.so\");\n"
        + "        region          fluid;\n        writeControl    timeStep;\n        writeInterval   10;\n"
        + "        writeFields     false;\n        surfaceFormat   none;\n        patch           inlet;\n        operation       sum;\n        fields          (phi);\n    }\n"
        + "    outletMassFlow\n    {\n        type            surfaceFieldValue;\n"
        + "        libs            (\"libfieldFunctionObjects.so\");\n"
        + "        region          fluid;\n        writeControl    timeStep;\n        writeInterval   10;\n"
        + "        writeFields     false;\n        surfaceFormat   none;\n        patch           outlet;\n        operation       sum;\n        fields          (phi);\n    }\n"
        + "    outletTbulk\n    {\n        type            surfaceFieldValue;\n"
        + "        libs            (\"libfieldFunctionObjects.so\");\n"
        + "        region          fluid;\n        writeControl    timeStep;\n        writeInterval   10;\n"
        + "        writeFields     false;\n        surfaceFormat   none;\n        patch           outlet;\n        operation       average;\n        weightField     phi;\n        fields          (T);\n    }\n"
        + "    wallHeatFluxSolid\n    {\n        type            wallHeatFlux;\n"
        + "        libs            (\"libfieldFunctionObjects.so\");\n"
        + "        region          solid;\n        writeControl    writeTime;\n        patches         (die solid_to_fluid);\n    }\n"
        + "    wallHeatFluxFluid\n    {\n        type            wallHeatFlux;\n"
        + "        libs            (\"libfieldFunctionObjects.so\");\n"
        + "        region          fluid;\n        writeControl    writeTime;\n        patches         (fluid_to_solid);\n    }\n"
        + "}\n"
    )
    write_text(case_dir / "system" / "controlDict", control_dict)

    # 3. system/fvSchemes & system/fvSolution (top-level)
    write_text(
        case_dir / "system" / "fvSchemes",
        foam_header("dictionary", "fvSchemes", "system")
        + "ddtSchemes { default steadyState; }\n"
        + "gradSchemes { default Gauss linear; }\n"
        + "divSchemes { default none; }\n"
        + "laplacianSchemes { default Gauss linear corrected; }\n"
        + "interpolationSchemes { default linear; }\n"
        + "snGradSchemes { default corrected; }\n"
    )
    write_text(
        case_dir / "system" / "fvSolution",
        foam_header("dictionary", "fvSolution", "system")
        + "PIMPLE\n{\n    nOuterCorrectors 1;\n}\n"
    )

    # 4. system/decomposeParDict (scotch)
    decomp = (
        foam_header("dictionary", "decomposeParDict", "system")
        + f"numberOfSubdomains {n_procs};\nmethod          scotch;\n"
    )
    write_text(case_dir / "system" / "decomposeParDict", decomp)

    # 5. system/fluid/fvSchemes & fvSolution
    write_text(
        case_dir / "system" / "fluid" / "fvSchemes",
        foam_header("dictionary", "fvSchemes", "system/fluid")
        + "ddtSchemes\n{\n    default         steadyState;\n}\n\n"
        + "gradSchemes\n{\n    default         Gauss linear;\n"
        + "    grad(U)         cellLimited Gauss linear 1;\n"
        + "    grad(h)         cellLimited Gauss linear 1;\n}\n\n"
        + "divSchemes\n{\n    default         none;\n"
        + "    div(phi,U)      bounded Gauss linearUpwind grad(U);\n"
        + "    div(phi,h)      bounded Gauss linearUpwind grad(h);\n"
        + "    div(phi,K)      bounded Gauss linear;\n"
        + "    div(((rho*nuEff)*dev2(T(grad(U))))) Gauss linear;\n}\n\n"
        + "laplacianSchemes\n{\n    default         Gauss linear corrected;\n}\n\n"
        + "interpolationSchemes\n{\n    default         linear;\n}\n\n"
        + "snGradSchemes\n{\n    default         corrected;\n}\n"
    )

    n_non_orth = 0  # Pure orthogonal Cartesian blockMesh
    u_relax = 0.7 if arch == "channel" else 0.6
    p_relax = 0.3
    h_relax = 0.95

    write_text(
        case_dir / "system" / "fluid" / "fvSolution",
        foam_header("dictionary", "fvSolution", "system/fluid")
        + "solvers\n{\n"
        + "    \"p_rgh.*\"\n    {\n        solver           GAMG;\n        smoother         symGaussSeidel;\n"
        + "        tolerance        1e-8;\n        relTol           0.01;\n    }\n"
        + "    \"(U|h).*\"\n    {\n        solver           PBiCGStab;\n        preconditioner   DILU;\n"
        + "        tolerance        1e-8;\n        relTol           0.05;\n    }\n}\n\n"
        + "PIMPLE\n{\n    momentumPredictor   yes;\n"
        + f"    nNonOrthogonalCorrectors {n_non_orth};\n"
        + "    pRefCell            0;\n    pRefValue           0;\n}\n\n"
        + "relaxationFactors\n{\n    fields\n    {\n        rho             1.0;\n"
        + f"        p_rgh           {p_relax};\n    }}\n"
        + f"    equations\n    {{\n        U               {u_relax};\n        h               {h_relax};\n    }}\n}}\n"
    )

    # 6. system/solid/fvSchemes & fvSolution
    write_text(
        case_dir / "system" / "solid" / "fvSchemes",
        foam_header("dictionary", "fvSchemes", "system/solid")
        + "ddtSchemes\n{\n    default         steadyState;\n}\n\n"
        + "gradSchemes\n{\n    default         Gauss linear;\n}\n\n"
        + "divSchemes\n{\n    default         none;\n}\n\n"
        + "laplacianSchemes\n{\n    default         Gauss linear corrected;\n}\n\n"
        + "interpolationSchemes\n{\n    default         linear;\n}\n\n"
        + "snGradSchemes\n{\n    default         corrected;\n}\n"
    )

    write_text(
        case_dir / "system" / "solid" / "fvSolution",
        foam_header("dictionary", "fvSolution", "system/solid")
        + "solvers\n{\n"
        + "    \"e.*\"\n    {\n        solver           GAMG;\n        smoother         symGaussSeidel;\n"
        + "        tolerance        1e-8;\n        relTol           0.01;\n    }\n}\n\n"
        + "PIMPLE\n{\n    nNonOrthogonalCorrectors 0;\n}\n\n"
        + "relaxationFactors\n{\n    equations\n    {\n        e               0.999;\n    }\n}\n"
    )

    # 7. constant/fluid/{physicalProperties, momentumTransport, g}
    write_text(
        case_dir / "constant" / "fluid" / "physicalProperties",
        foam_header("dictionary", "physicalProperties", "constant/fluid")
        + "thermoType\n{\n"
        + "    type            heRhoThermo;\n"
        + "    mixture         pureMixture;\n"
        + "    transport       const;\n"
        + "    thermo          hConst;\n"
        + "    equationOfState rhoConst;\n"
        + "    specie          specie;\n"
        + "    energy          sensibleEnthalpy;\n}\n\n"
        + "mixture\n{\n"
        + "    specie\n    {\n        molWeight       18.015;\n    }\n"
        + f"    equationOfState\n    {{\n        rho             {w['rho']:.6f};\n    }}\n"
        + f"    thermodynamics\n    {{\n        Cp              {w['cp']:.6f};\n        hf              0;\n    }}\n"
        + f"    transport\n    {{\n        mu              {w['mu']:.8e};\n        Pr              {Pr_exact:.8f};\n    }}\n}}\n"
    )
    write_text(
        case_dir / "constant" / "fluid" / "momentumTransport",
        foam_header("dictionary", "momentumTransport", "constant/fluid")
        + "simulationType  laminar;\n"
    )
    write_text(
        case_dir / "constant" / "fluid" / "g",
        foam_header("uniformDimensionedVectorField", "g", "constant/fluid")
        + "dimensions      [0 1 -2 0 0 0 0];\nvalue           (0 0 0);\n"
    )

    # 8. constant/solid/physicalProperties
    write_text(
        case_dir / "constant" / "solid" / "physicalProperties",
        foam_header("dictionary", "physicalProperties", "constant/solid")
        + "thermoType\n{\n"
        + "    type            heSolidThermo;\n"
        + "    mixture         pureMixture;\n"
        + "    transport       constIsoSolid;\n"
        + "    thermo          eConst;\n"
        + "    equationOfState rhoConst;\n"
        + "    specie          specie;\n"
        + "    energy          sensibleInternalEnergy;\n}\n\n"
        + "mixture\n{\n"
        + "    specie\n    {\n        molWeight       63.546;\n    }\n"
        + f"    equationOfState\n    {{\n        rho             {COPPER['rho']:.3f};\n    }}\n"
        + f"    transport\n    {{\n        kappa           {COPPER['k']:.3f};\n    }}\n"
        + f"    thermodynamics\n    {{\n        hf              0;\n        Cv              {COPPER['cp']:.3f};\n    }}\n}}\n"
    )

    # 9. 0/fluid/{U, p, p_rgh, T}
    orifice_u = ""
    orifice_p = ""
    orifice_t = ""
    if arch == "jet":
        orifice_u = "    orificePlateWalls\n    {\n        type            noSlip;\n    }\n"
        orifice_p = "    orificePlateWalls\n    {\n        type            fixedFluxPressure;\n        value           $internalField;\n    }\n"
        orifice_t = "    orificePlateWalls\n    {\n        type            zeroGradient;\n    }\n"

    write_text(
        case_dir / "0" / "fluid" / "U",
        foam_header("volVectorField", "U", "0/fluid")
        + "dimensions      [0 1 -1 0 0 0 0];\n\ninternalField   uniform (0 0 0);\n\nboundaryField\n{\n"
        + '    #includeEtc "caseDicts/setConstraintTypes"\n\n'
        + "    inlet\n    {\n        type            flowRateInletVelocity;\n"
        + f"        volumetricFlowRate constant {Vdot_strip:.10e};\n"
        + "        value           $internalField;\n    }\n"
        + "    outlet\n    {\n        type            pressureInletOutletVelocity;\n"
        + "        value           $internalField;\n    }\n"
        + "    fluid_to_solid\n    {\n        type            noSlip;\n    }\n"
        + orifice_u
        + "}\n"
    )

    write_text(
        case_dir / "0" / "fluid" / "p_rgh",
        foam_header("volScalarField", "p_rgh", "0/fluid")
        + "dimensions      [1 -1 -2 0 0 0 0];\n\ninternalField   uniform 0;\n\nboundaryField\n{\n"
        + '    #includeEtc "caseDicts/setConstraintTypes"\n\n'
        + "    inlet\n    {\n        type            fixedFluxPressure;\n        value           $internalField;\n    }\n"
        + "    outlet\n    {\n        type            fixedValue;\n        value           uniform 0;\n    }\n"
        + "    fluid_to_solid\n    {\n        type            fixedFluxPressure;\n        value           $internalField;\n    }\n"
        + orifice_p
        + "}\n"
    )

    write_text(
        case_dir / "0" / "fluid" / "p",
        foam_header("volScalarField", "p", "0/fluid")
        + "dimensions      [1 -1 -2 0 0 0 0];\n\ninternalField   uniform 0;\n\nboundaryField\n{\n"
        + '    #includeEtc "caseDicts/setConstraintTypes"\n\n'
        + '    ".*"\n    {\n        type            calculated;\n        value           $internalField;\n    }\n'
        + "}\n"
    )

    write_text(
        case_dir / "0" / "fluid" / "T",
        foam_header("volScalarField", "T", "0/fluid")
        + f"dimensions      [0 0 0 1 0 0 0];\n\ninternalField   uniform {Tin_K:.2f};\n\nboundaryField\n{{\n"
        + '    #includeEtc "caseDicts/setConstraintTypes"\n\n'
        + f"    inlet\n    {{\n        type            fixedValue;\n        value           uniform {Tin_K:.2f};\n    }}\n"
        + f"    outlet\n    {{\n        type            inletOutlet;\n        inletValue      uniform {Tin_K:.2f};\n        value           uniform {Tin_K:.2f};\n    }}\n"
        + "    fluid_to_solid\n    {\n        type            coupledTemperature;\n        value           $internalField;\n    }\n"
        + orifice_t
        + "}\n"
    )

    # 10. 0/solid/T
    write_text(
        case_dir / "0" / "solid" / "T",
        foam_header("volScalarField", "T", "0/solid")
        + f"dimensions      [0 0 0 1 0 0 0];\n\ninternalField   uniform {Tin_K + 20.0:.2f};\n\nboundaryField\n{{\n"
        + '    #includeEtc "caseDicts/setConstraintTypes"\n\n'
        + "    die\n    {\n        type            externalTemperature;\n"
        + f"        q               uniform {q_flux:.6f};\n"
        + "        value           $internalField;\n    }\n"
        + "    solidExternal\n    {\n        type            zeroGradient;\n    }\n"
        + "    solid_to_fluid\n    {\n        type            coupledTemperature;\n        value           $internalField;\n    }\n"
        + "}\n"
    )

    # Touch .foam file for ParaView
    (case_dir / f"{case_dir.name}.foam").write_text("", encoding="utf-8")

    return {
        "case": case_dir.name,
        "arch": arch,
        "flow_lpm": flow_lpm,
        "Tin_C": Tin_C,
        "mesh": mesh_level,
        "Q_strip_W": Q_strip,
        "q_flux_W_m2": q_flux,
        "Vdot_strip_m3_s": Vdot_strip,
    }


def main():
    ap = argparse.ArgumentParser(description="Generate OpenFOAM 13 CHT cases for Study #14")
    ap.add_argument("--out", required=True, help="Root runs directory")
    ap.add_argument("--cases", nargs="+", default=["M2", "J2"], help="Case IDs (e.g. M1 M2 J1 J2 or ALL)")
    ap.add_argument("--procs", type=int, default=8, help="MPI subdomains")
    ap.add_argument("--end-time", type=int, default=2000, help="Steady iteration count")
    args = ap.parse_args()

    out_root = Path(args.out)
    selected = list(CASES.keys()) if args.cases == ["ALL"] else args.cases
    for cid in selected:
        if cid not in CASES:
            raise ValueError(f"Unknown case {cid}")
        arch, flow_lpm, Tin_C, mesh_level = CASES[cid]
        info = create_case(out_root / cid, arch, flow_lpm, Tin_C, mesh_level, n_procs=args.procs, end_time=args.end_time)
        print(f"Created {cid}: {info}")


if __name__ == "__main__":
    main()
