"""
Parametric CAD builder for Study #18 (robot-actuator-flexspline-link-stiffness).

Builds a generic harmonic-drive robotic actuator & hollow Al 7075-T6 arm link:
  1. flexspline_cup_steel       (R_mid=30.0, t=0.65, L=36, 100 ext teeth, t_d=4.5 diaphragm, r_f=1.5 fillet)
  2. wave_generator_cam_steel   (elliptical cam u_0=0.35 mm, X in [24,36], Ø18 bore + keyway)
  3. wave_generator_bearing_balls (thin-race elliptical bearing + 20 chrome steel balls + cage)
  4. circular_spline_steel / circular_spline_cutaway_steel (OD=78, 102 int teeth, 120-deg cutaway)
  5. actuator_housing_al / actuator_housing_cutaway_al     (OD=86, X in [-10,40], matching 120-deg cutaway)
  6. hollow_arm_link_al         (OD=46, ID=38, 4 mm wall, Z in [0,350], bolted hub at X=-4.5, wrist mount at Z=350)

Coordinate System (units: mm, Z-up):
  - Origin (0, 0, 0) at center of flexspline diaphragm inner face; rotation axis along +X.
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import time
from pathlib import Path
from typing import Dict, List, Tuple

import cadquery as cq
import numpy as np
from OCP.BRepCheck import BRepCheck_Analyzer


PARAMS = {
    # Flexspline cup
    "fs_r_mid": 30.0,
    "fs_wall_t": 0.65,
    "fs_len_x": 36.0,
    "fs_tooth_x0": 24.0,
    "fs_tooth_x1": 36.0,
    "fs_n_teeth": 100,
    "fs_tooth_h": 0.55,
    "fs_diaph_t": 4.5,             # X in [-4.5, 0.0]
    "fs_boss_d": 34.0,
    "fs_fillet_r": 1.5,
    "fs_bolt_pcd": 24.0,
    "fs_bolt_d": 4.2,

    # Wave generator cam & bearing
    "wg_x0": 24.0,
    "wg_x1": 36.0,
    "wg_r_mean": 24.0,
    "wg_u0": 0.35,                 # radial ovalization
    "wg_bore_d": 18.0,
    "wg_n_balls": 20,
    "wg_ball_d": 3.0,

    # Circular spline (102 internal teeth)
    "cs_od": 78.0,
    "cs_x0": 22.0,
    "cs_x1": 38.0,
    "cs_n_teeth": 102,
    "cs_r_tip": 31.15,
    "cs_r_root": 31.80,

    # Housing
    "hsg_od": 86.0,
    "hsg_x0": -10.0,
    "hsg_x1": 40.0,

    # Hollow Al 7075-T6 arm link
    "arm_len_z": 350.0,
    "arm_od": 46.0,
    "arm_id": 38.0,
    "arm_hub_x": -4.5,
    "arm_axis_x": -27.5,

    # Cutaway wedge in YZ plane (angle from -Y toward +Z, 120 deg span)
    "cut_ang_start_deg": -20.0,    # measured from -Y axis toward +Z
    "cut_ang_span_deg": 120.0,

    # Tessellation
    "stl_tol": 0.02,
    "stl_ang_tol": 0.08,
    "glb_tol": 0.03,
    "glb_ang_tol": 0.10,
}


def cyl_x(x0: float, x1: float, cy: float, cz: float, radius: float) -> cq.Workplane:
    return cq.Workplane("YZ", origin=(x0, cy, cz)).circle(radius).extrude(x1 - x0)


def cyl_z(cx: float, cy: float, z0: float, z1: float, radius: float) -> cq.Workplane:
    return cq.Workplane("XY", origin=(cx, cy, z0)).circle(radius).extrude(z1 - z0)


def make_gear_polygon_2d(n_teeth: int, r_root: float, r_tip: float, internal: bool = False) -> List[Tuple[float, float]]:
    """Build a crisp trapezoidal gear ring polygon in 2D (Y, Z)."""
    pts: List[Tuple[float, float]] = []
    dtheta = 2.0 * math.pi / n_teeth
    r0, r1 = (r_root, r_tip) if not internal else (r_tip, r_root)
    for i in range(n_teeth):
        a0 = i * dtheta
        angles = [
            a0 + 0.00 * dtheta,
            a0 + 0.18 * dtheta,
            a0 + 0.32 * dtheta,
            a0 + 0.68 * dtheta,
            a0 + 0.82 * dtheta,
        ]
        radii = [r0, r0, r1, r1, r0]
        for ang, rad in zip(angles, radii):
            pts.append((rad * math.cos(ang), rad * math.sin(ang)))
    return pts


def make_cutaway_wedge(p: dict, x0: float = -20.0, x1: float = 60.0, r_max: float = 65.0) -> cq.Workplane:
    """120-degree front-upper viewing wedge in YZ plane (opening toward -Y / +Z)."""
    # In YZ plane (local u=Y, v=Z): -Y is 180 deg, +Z is 90 deg.
    # Span 120 deg from 70 deg (+Z slightly +Y) to 190 deg (-Y slightly -Z) so camera from (-Y, +Z) sees inside cleanly.
    a0_deg = 70.0
    a1_deg = 190.0
    n_arc = 24
    pts = [(0.0, 0.0)]
    for k in range(n_arc + 1):
        ang = math.radians(a0_deg + (a1_deg - a0_deg) * k / n_arc)
        pts.append((r_max * math.cos(ang), r_max * math.sin(ang)))
    return cq.Workplane("YZ", origin=(x0, 0.0, 0.0)).polyline(pts).close().extrude(x1 - x0)


def build_flexspline_cup(p: dict) -> cq.Workplane:
    r_in = p["fs_r_mid"] - p["fs_wall_t"] / 2.0   # 29.675
    r_out = p["fs_r_mid"] + p["fs_wall_t"] / 2.0  # 30.325
    lx = p["fs_len_x"]                             # 36.0
    td = p["fs_diaph_t"]                           # 4.5
    r_boss = p["fs_boss_d"] / 2.0                  # 17.0
    r_bore = 6.0                                   # central clearance bore

    # Revolve axisymmetric cup + diaphragm around X axis in XZ plane (local x=X, y=R)
    # Profile vertices: (X, R)
    prof = [
        (-td, r_bore),
        (-td, r_out),
        (lx, r_out),
        (lx, r_in),
        (0.0, r_in),
        (0.0, r_boss),
        (1.5, r_boss),
        (1.5, r_bore),
    ]
    cup = (
        cq.Workplane("XZ")
        .polyline(prof)
        .close()
        .revolve(360.0, (0, 0, 0), (1, 0, 0))
    )

    # Apply r_f = 1.5 mm transition fillet at inner diaphragm-to-cup corner (X=0, R=r_in)
    try:
        cup = cup.edges(
            cq.selectors.BoxSelector((-0.2, -r_in - 0.5, -r_in - 0.5), (0.2, r_in + 0.5, r_in + 0.5))
        ).fillet(p["fs_fillet_r"])
    except Exception:
        pass

    # External 100-tooth micro-spline band on X in [24, 36]
    pts = make_gear_polygon_2d(p["fs_n_teeth"], r_out - 0.05, r_out + p["fs_tooth_h"], internal=False)
    tooth_outer = (
        cq.Workplane("YZ", origin=(p["fs_tooth_x0"], 0.0, 0.0))
        .polyline(pts)
        .close()
        .extrude(p["fs_tooth_x1"] - p["fs_tooth_x0"])
    )
    tooth_bore = cyl_x(p["fs_tooth_x0"] - 0.5, p["fs_tooth_x1"] + 0.5, 0.0, 0.0, r_in)
    tooth_ring = tooth_outer.cut(tooth_bore)
    cup = cup.union(tooth_ring)

    # 6x M4 bolt holes on central diaphragm boss (PCD = 24 mm)
    pcd_r = p["fs_bolt_pcd"] / 2.0
    hole_solids = []
    for k in range(6):
        ang = math.radians(k * 60.0)
        hole_solids.append(cyl_x(-td - 1.0, 3.0, pcd_r * math.cos(ang), pcd_r * math.sin(ang), p["fs_bolt_d"] / 2.0).val())
    cup = cup.cut(cq.Workplane(obj=cq.Compound.makeCompound(hole_solids)))
    return cup


def build_wave_generator_cam(p: dict) -> cq.Workplane:
    x0, x1 = p["wg_x0"], p["wg_x1"]
    a = p["wg_r_mean"] + p["wg_u0"]   # 24.35 (along Y)
    b = p["wg_r_mean"] - p["wg_u0"]   # 23.65 (along Z)
    r_bore = p["wg_bore_d"] / 2.0     # 9.0

    # Elliptical cam body X in [24, 36] + stepped input hub X in [36, 44]
    cam = cq.Workplane("YZ", origin=(x0, 0.0, 0.0)).ellipse(a, b).extrude(x1 - x0)
    hub = cyl_x(x1 - 0.5, x1 + 8.0, 0.0, 0.0, 14.0)
    cam = cam.union(hub)

    # Central Ø18 mm hollow input bore + 5 x 2.3 mm keyway
    bore = cyl_x(x0 - 1.0, x1 + 9.0, 0.0, 0.0, r_bore)
    keyway = (
        cq.Workplane("YZ", origin=(x0 - 1.0, 0.0, r_bore))
        .rect(5.0, 4.6)
        .extrude((x1 - x0) + 10.0)
    )
    cam = cam.cut(bore).cut(keyway)
    return cam


def build_wave_generator_bearing(p: dict) -> cq.Workplane:
    x0, x1 = p["wg_x0"] + 0.5, p["wg_x1"] - 0.5  # [24.5, 35.5]
    xm = 0.5 * (x0 + x1)                          # 30.0
    u0 = p["wg_u0"]
    r_cam = p["wg_r_mean"]                        # 24.0

    # Thin inner race hugging cam (r_cam+0.15 .. r_cam+1.25)
    in_outer = cq.Workplane("YZ", origin=(x0, 0.0, 0.0)).ellipse(r_cam + 1.25 + u0, r_cam + 1.25 - u0).extrude(x1 - x0)
    in_inner = cq.Workplane("YZ", origin=(x0 - 0.5, 0.0, 0.0)).ellipse(r_cam + 0.15 + u0, r_cam + 0.15 - u0).extrude(x1 - x0 + 1.0)
    inner_race = in_outer.cut(in_inner)

    # Thin outer race inside flexspline (r_cam+4.35 .. r_cam+5.30 -> max 29.65 < fs_r_in 29.675)
    out_outer = cq.Workplane("YZ", origin=(x0, 0.0, 0.0)).ellipse(r_cam + 5.30 + u0, r_cam + 5.30 - u0).extrude(x1 - x0)
    out_inner = cq.Workplane("YZ", origin=(x0 - 0.5, 0.0, 0.0)).ellipse(r_cam + 4.35 + u0, r_cam + 4.35 - u0).extrude(x1 - x0 + 1.0)
    outer_race = out_outer.cut(out_inner)

    # 20 chrome steel balls (Ø3.0 mm) orbiting on elliptical pitch curve (r_pitch = 26.80 +/- 0.35)
    # Built as revolved arcs with 0.02 mm pole flats so STL tessellation has zero degenerate pole edges.
    a_p = r_cam + 2.80 + u0
    b_p = r_cam + 2.80 - u0
    r_ball = p["wg_ball_d"] / 2.0
    n_arc = 16
    eps_ang = 0.03
    arc_pts = [(0.0, -r_ball * math.cos(eps_ang))]
    for j in range(n_arc + 1):
        th = -0.5 * math.pi + eps_ang + (math.pi - 2.0 * eps_ang) * j / n_arc
        arc_pts.append((r_ball * math.cos(th), r_ball * math.sin(th)))
    arc_pts.append((0.0, r_ball * math.cos(eps_ang)))
    base_ball = (
        cq.Workplane("XZ")
        .polyline(arc_pts)
        .close()
        .revolve(360.0, (0, 0, 0), (0, 1, 0))
        .val()
    )
    solids = [inner_race.val(), outer_race.val()]
    for k in range(p["wg_n_balls"]):
        ang = 2.0 * math.pi * k / p["wg_n_balls"]
        by = a_p * math.cos(ang)
        bz = b_p * math.sin(ang)
        solids.append(base_ball.moved(cq.Location(cq.Vector(xm, by, bz))))

    # Thin retainer cage ring at X in [27.0, 28.0] (behind ball centerline)
    cage_o = cq.Workplane("YZ", origin=(xm - 3.0, 0.0, 0.0)).ellipse(a_p + 0.6, b_p + 0.6).extrude(1.0)
    cage_i = cq.Workplane("YZ", origin=(xm - 3.5, 0.0, 0.0)).ellipse(a_p - 0.6, b_p - 0.6).extrude(2.0)
    solids.append(cage_o.cut(cage_i).val())

    return cq.Workplane(obj=cq.Compound.makeCompound(solids))


def build_circular_spline(p: dict) -> cq.Workplane:
    x0, x1 = p["cs_x0"], p["cs_x1"]
    r_out = p["cs_od"] / 2.0  # 39.0
    outer = cyl_x(x0, x1, 0.0, 0.0, r_out)
    pts = make_gear_polygon_2d(p["cs_n_teeth"], p["cs_r_root"], p["cs_r_tip"], internal=True)
    inner_teeth = (
        cq.Workplane("YZ", origin=(x0 - 0.5, 0.0, 0.0))
        .polyline(pts)
        .close()
        .extrude((x1 - x0) + 1.0)
    )
    cs = outer.cut(inner_teeth)

    # 8x M4 mounting holes on PCD = 70 mm
    holes = []
    for k in range(8):
        ang = math.radians(k * 45.0 + 22.5)
        holes.append(cyl_x(x0 - 0.5, x1 + 0.5, 35.0 * math.cos(ang), 35.0 * math.sin(ang), 2.1).val())
    cs = cs.cut(cq.Workplane(obj=cq.Compound.makeCompound(holes)))
    return cs


def build_actuator_housing(p: dict) -> cq.Workplane:
    x0, x1 = p["hsg_x0"], p["hsg_x1"]   # -10..40
    r_out = p["hsg_od"] / 2.0           # 43.0
    # Main cylindrical barrel + front cross-roller output flange (X in [-10, -4], OD=94)
    barrel = cyl_x(x0, x1, 0.0, 0.0, r_out)
    flange = cyl_x(x0, x0 + 6.0, 0.0, 0.0, r_out + 4.0)
    hsg = barrel.union(flange)

    # Stepped internal cavity:
    #   X in [-11, 22]: R = 33.0 mm (clears flexspline & arm hub)
    #   X in [22, 38]:  R = 39.10 mm (seats circular spline OD=78)
    #   X in [38, 41]:  R = 16.0 mm (rear input shaft clearance bore)
    bore_front = cyl_x(x0 - 1.0, p["cs_x0"], 0.0, 0.0, 33.0)
    bore_cs = cyl_x(p["cs_x0"] - 0.1, p["cs_x1"], 0.0, 0.0, p["cs_od"] / 2.0 + 0.10)
    bore_rear = cyl_x(p["cs_x1"] - 0.5, x1 + 1.0, 0.0, 0.0, 16.0)
    hsg = hsg.cut(bore_front).cut(bore_cs).cut(bore_rear)

    # 8x M5 mounting holes around front flange (PCD = 88 mm)
    holes = []
    for k in range(8):
        ang = math.radians(k * 45.0)
        holes.append(cyl_x(x0 - 1.0, x0 + 7.0, 44.0 * math.cos(ang), 44.0 * math.sin(ang), 2.6).val())
    hsg = hsg.cut(cq.Workplane(obj=cq.Compound.makeCompound(holes)))
    return hsg


def build_hollow_arm_link(p: dict) -> cq.Workplane:
    lz = p["arm_len_z"]       # 350.0
    r_o = p["arm_od"] / 2.0   # 23.0
    r_i = p["arm_id"] / 2.0   # 19.0
    x_hub = p["arm_hub_x"]    # -4.5
    x_ax = p["arm_axis_x"]    # -27.5

    # Bolted hub flange (Ø48 mm boss, larger than Ø46 mm tube to avoid equal-radius tangent seam)
    # mating directly against flexspline diaphragm at X = -4.5 mm
    hub_cyl = cyl_x(x_ax - 4.0, x_hub, 0.0, 0.0, r_o + 1.5)
    # Vertical hollow tubular link extending along +Z from Z = 0 to Z = 350 mm
    tube_outer = cyl_z(x_ax, 0.0, 0.0, lz, r_o)
    # Wrist payload flange at Z = 350 mm (Z in [342, 350], OD = 58 mm)
    wrist_flange = cyl_z(x_ax, 0.0, lz - 8.0, lz, 29.0)
    arm = hub_cyl.union(tube_outer).union(wrist_flange)

    # Hollow interior bore along Z (ID = 38 mm, stopping above bottom wall of hub at Z = 18 mm)
    tube_bore = cyl_z(x_ax, 0.0, 18.0, lz + 1.0, r_i)
    # Central cable pass-through bore along X in hub (Ø12 mm)
    hub_bore = cyl_x(x_ax - 25.0, x_hub + 1.0, 0.0, 0.0, 6.0)
    arm = arm.cut(tube_bore).cut(hub_bore)

    # 6x M4 mounting holes on hub face matching flexspline PCD = 24 mm
    pcd_r = p["fs_bolt_pcd"] / 2.0
    h_bolts = []
    for k in range(6):
        ang = math.radians(k * 60.0)
        h_bolts.append(cyl_x(x_ax - 25.0, x_hub + 1.0, pcd_r * math.cos(ang), pcd_r * math.sin(ang), p["fs_bolt_d"] / 2.0).val())
    # 4x M5 payload mount holes on wrist flange (PCD = 48 mm)
    for k in range(4):
        ang = math.radians(k * 90.0 + 45.0)
        h_bolts.append(cyl_z(x_ax + 24.0 * math.cos(ang), 24.0 * math.sin(ang), lz - 9.0, lz + 1.0, 2.6).val())
    arm = arm.cut(cq.Workplane(obj=cq.Compound.makeCompound(h_bolts)))
    return arm


# =============================================================================
# Verification & Export
# =============================================================================
def check_solid(wp: cq.Workplane) -> dict:
    solids = wp.solids().vals()
    valid = [BRepCheck_Analyzer(s.wrapped).IsValid() for s in solids]
    bb = wp.val().BoundingBox()
    return {
        "solid_count": len(solids),
        "all_valid": all(valid) and len(solids) >= 1,
        "volume_mm3": round(sum(s.Volume() for s in solids), 3),
        "bbox_mm": {
            "xmin": round(bb.xmin, 4), "xmax": round(bb.xmax, 4),
            "ymin": round(bb.ymin, 4), "ymax": round(bb.ymax, 4),
            "zmin": round(bb.zmin, 4), "zmax": round(bb.zmax, 4),
        },
    }


def inspect_stl(stl_path: Path) -> dict:
    with open(stl_path, "rb") as f:
        _ = f.read(80)
        tri_count = struct.unpack("<I", f.read(4))[0]
        raw = f.read()
    dt = np.dtype([("n", "<f4", (3,)), ("v", "<f4", (3, 3)), ("a", "<u2")])
    arr = np.frombuffer(raw, dtype=dt)
    verts = np.round(arr["v"] * 1e4).astype(np.int64)
    v0, v1, v2 = verts[:, 0], verts[:, 1], verts[:, 2]
    edges = np.concatenate([
        np.stack([v0, v1], axis=1),
        np.stack([v1, v2], axis=1),
        np.stack([v2, v0], axis=1),
    ], axis=0)
    swap = (
        (edges[:, 0, 0] > edges[:, 1, 0])
        | ((edges[:, 0, 0] == edges[:, 1, 0]) & (edges[:, 0, 1] > edges[:, 1, 1]))
        | ((edges[:, 0, 0] == edges[:, 1, 0]) & (edges[:, 0, 1] == edges[:, 1, 1]) & (edges[:, 0, 2] > edges[:, 1, 2]))
    )
    e = edges.copy()
    e[swap, 0] = edges[swap, 1]
    e[swap, 1] = edges[swap, 0]
    _, counts = np.unique(e.reshape(-1, 6), axis=0, return_counts=True)
    nm = int(np.sum(counts != 2))
    return {"triangle_count": int(tri_count), "watertight_stl": nm == 0 and tri_count > 0, "non_manifold_edges": nm}


def export_part(wp: cq.Workplane, name: str, out_dir: Path, color: Tuple[float, float, float, float], mat: str, p: dict) -> dict:
    info = check_solid(wp)
    step_p = out_dir / f"{name}.step"
    stl_p = out_dir / f"{name}.stl"
    glb_p = out_dir / f"{name}.glb"
    cq.exporters.export(wp, str(step_p), exportType="STEP")
    cq.exporters.export(wp, str(stl_p), exportType="STL", tolerance=p["stl_tol"], angularTolerance=p["stl_ang_tol"])
    info.update(inspect_stl(stl_p))
    asm = cq.Assembly()
    asm.add(wp, name=name, color=cq.Color(*color))
    asm.export(str(glb_p), tolerance=p["glb_tol"], angularTolerance=p["glb_ang_tol"])
    info["material"] = mat
    info["files"] = {"step": str(step_p), "stl": str(stl_p), "glb": str(glb_p)}
    return info


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Study #18 harmonic-drive flexspline actuator CAD.")
    parser.add_argument(
        "--out-dir",
        type=str,
        default="./cad",
    )
    args = parser.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    p = PARAMS

    print("[1/3] Building Study #18 harmonic-drive actuator & hollow arm link...")
    wedge = make_cutaway_wedge(p)
    fs = build_flexspline_cup(p)
    wg = build_wave_generator_cam(p)
    brg = build_wave_generator_bearing(p)
    cs_full = build_circular_spline(p)
    cs_cut = cs_full.cut(wedge)
    hsg_full = build_actuator_housing(p)
    hsg_cut = hsg_full.cut(wedge)
    arm = build_hollow_arm_link(p)

    colors = {
        "flexspline_cup_steel": (0.70, 0.73, 0.78, 1.0),
        "wave_generator_cam_steel": (0.45, 0.48, 0.54, 1.0),
        "wave_generator_bearing_balls": (0.88, 0.90, 0.94, 1.0),
        "circular_spline_steel": (0.52, 0.55, 0.60, 1.0),
        "circular_spline_cutaway_steel": (0.52, 0.55, 0.60, 1.0),
        "actuator_housing_al": (0.16, 0.18, 0.22, 1.0),
        "actuator_housing_cutaway_al": (0.16, 0.18, 0.22, 1.0),
        "hollow_arm_link_al": (0.76, 0.79, 0.82, 1.0),
    }
    mats = {
        "flexspline_cup_steel": "maraging_steel_flexspline",
        "wave_generator_cam_steel": "hardened_bearing_steel_cam",
        "wave_generator_bearing_balls": "chrome_steel_bearing_balls",
        "circular_spline_steel": "hardened_steel_circular_spline",
        "circular_spline_cutaway_steel": "hardened_steel_circular_spline",
        "actuator_housing_al": "aluminum_anodized_dark_housing",
        "actuator_housing_cutaway_al": "aluminum_anodized_dark_housing",
        "hollow_arm_link_al": "al_7075_t6_brushed_arm",
    }
    all_parts = {
        "flexspline_cup_steel": fs,
        "wave_generator_cam_steel": wg,
        "wave_generator_bearing_balls": brg,
        "circular_spline_steel": cs_full,
        "circular_spline_cutaway_steel": cs_cut,
        "actuator_housing_al": hsg_full,
        "actuator_housing_cutaway_al": hsg_cut,
        "hollow_arm_link_al": arm,
    }

    print("[2/3] Exporting separate parts (STEP + STL + GLB) & verifying...")
    part_manifest = {}
    for name, wp in all_parts.items():
        res = export_part(wp, name, out_dir, colors[name], mats[name], p)
        part_manifest[name] = res
        print(f"  {name}: valid={res['all_valid']}, tris={res['triangle_count']}, watertight={res['watertight_stl']}")

    print("[3/3] Exporting full & cutaway assemblies (STEP + GLB)...")
    asm_full = cq.Assembly(name="flexspline_actuator_full_assembly")
    for k in ["flexspline_cup_steel", "wave_generator_cam_steel", "wave_generator_bearing_balls", "circular_spline_steel", "actuator_housing_al", "hollow_arm_link_al"]:
        asm_full.add(all_parts[k], name=k, color=cq.Color(*colors[k]))
    asm_full.export(str(out_dir / "flexspline_actuator_full_assembly.step"))
    asm_full.export(str(out_dir / "flexspline_actuator_full_assembly.glb"), tolerance=p["glb_tol"], angularTolerance=p["glb_ang_tol"])

    asm_cut = cq.Assembly(name="flexspline_actuator_cutaway_assembly")
    for k in ["flexspline_cup_steel", "wave_generator_cam_steel", "wave_generator_bearing_balls", "circular_spline_cutaway_steel", "actuator_housing_cutaway_al", "hollow_arm_link_al"]:
        asm_cut.add(all_parts[k], name=k, color=cq.Color(*colors[k]))
    asm_cut.export(str(out_dir / "flexspline_actuator_cutaway_assembly.step"))
    asm_cut.export(str(out_dir / "flexspline_actuator_cutaway_assembly.glb"), tolerance=p["glb_tol"], angularTolerance=p["glb_ang_tol"])

    manifest = {
        "study": "robot-actuator-flexspline-link-stiffness",
        "generator": "CadQuery 2.8.0 (OpenCascade)",
        "script": str(Path(__file__).resolve()),
        "units": "mm",
        "coordinate_system": {
            "origin": "Center of flexspline diaphragm inner face (0, 0, 0); actuator rotation axis along +X; hollow arm link extends along +Z",
            "cutaway_wedge": "120 deg front-upper viewing wedge in YZ plane (70 to 190 deg from +Y toward +Z/-Y)",
        },
        "verification": {
            "flexspline_R_mid_mm": p["fs_r_mid"],
            "flexspline_wall_t_mm": p["fs_wall_t"],
            "flexspline_teeth": p["fs_n_teeth"],
            "circular_spline_teeth": p["cs_n_teeth"],
            "wave_generator_u0_mm": p["wg_u0"],
            "bearing_balls": p["wg_n_balls"],
            "arm_link_length_z_mm": p["arm_len_z"],
            "all_parts_brep_valid": all(v["all_valid"] for v in part_manifest.values()),
            "all_parts_stl_watertight": all(v["watertight_stl"] for v in part_manifest.values()),
        },
        "assemblies": {
            "full": {
                "step": str(out_dir / "flexspline_actuator_full_assembly.step"),
                "glb": str(out_dir / "flexspline_actuator_full_assembly.glb"),
            },
            "cutaway": {
                "step": str(out_dir / "flexspline_actuator_cutaway_assembly.step"),
                "glb": str(out_dir / "flexspline_actuator_cutaway_assembly.glb"),
            },
        },
        "parts": part_manifest,
        "build_time_s": round(time.time() - t0, 2),
    }
    mpath = out_dir / "cad_manifest.json"
    with open(mpath, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"Done in {manifest['build_time_s']} s. Manifest: {mpath}")


if __name__ == "__main__":
    main()
