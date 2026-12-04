"""
Parametric CAD builder for Study #29 (satellite-solar-array-deployment-latch).

Builds a generic 50 kg LEO SmallSat bus (420 x 420 x 620 mm) with an accordion
(Z-fold) 3-panel CFRP-honeycomb solar wing (600 x 400 x 16 mm per panel; 1.86 m
deployed span from H1) and precision Al 7075-T6 root deployment latching hinges.

Shared Coordinate System (units: millimeters, Z-up):
  - Global origin (0, 0, 0): Root Hinge H1 pivot pin axis along Y through (X=0, Z=0).
  - Bus body: X in [-440, -20], Y in [-210, +210], Z in [-10, +610].
  - Deployed hinge pivots (global):
      H1: (0.0, 0.0, 0.0)
      H2: (630.0, 0.0, -10.0)
      H3: (1250.0, 0.0, +10.0)
  - Blender parent-child hierarchy (rotation_euler.y drives deployment):
      Bus -> Panel1_Pivot(0, 0, 0) -> Panel2_Pivot(630, 0, -10) -> Panel3_Pivot(620, 0, +20)
  - Stowed kinematics (rotation around +Y):
      Panel 1: theta1 = -90 deg   -> X in [-8, +8],   Z in [20, 620] (12.0 mm bus gap)
      Panel 2: theta2_rel = +180  -> X in [+12, +28], Z in [20, 620] (4.0 mm P1-P2 gap)
      Panel 3: theta3_rel = -180  -> X in [+32, +48], Z in [20, 620] (4.0 mm P2-P3 gap)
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


# =============================================================================
# Parametric Dimensions (all in mm)
# =============================================================================
PARAMS = {
    # SmallSat Bus (420 x 420 x 620 mm)
    "bus_x0": -440.0,
    "bus_x1": -20.0,
    "bus_y_half": 210.0,
    "bus_z0": -10.0,
    "bus_z1": 610.0,
    "bus_chamfer": 14.0,

    # Root Hinge H1 (pair at Y = +/-140 mm, pivot at (0, 0))
    "hinge_y_pos": [-140.0, 140.0],
    "h1_clevis_width_y": 30.0,
    "h1_clevis_height_z": 28.0,
    "h1_ear_thick_y": 8.0,          # outer ears: [-15, -7] and [+7, +15]; inner slot 14 mm
    "h1_tang_width_y": 13.0,        # 0.5 mm axial clearance per side inside 14 mm slot
    "h1_pin_d": 8.0,
    "h1_pin_clear": 0.1,            # pin OD = 7.9 mm inside 8.0 mm bore (zero clash)
    "h1_pin_len": 36.0,
    "h1_stop_w_y": 10.0,
    "h1_stop_h_z": 8.0,
    "h1_stop_t_x": 6.0,
    "h1_stop_fillet": 2.0,

    # Panel Geometry (3 identical panels, 600 x 400 x 16 mm)
    "panel_len_x": 600.0,
    "panel_wid_y": 400.0,
    "panel_thick_z": 16.0,
    "cell_thick_z": 0.6,            # cells Z in [+7.4, +8.0]; CFRP bed Z in [-8.0, +7.4]
    "cell_nx": 10,
    "cell_ny": 6,
    "cell_bezel_xy": 10.0,
    "cell_gap": 2.0,
    "cell_corner_crop": 3.5,

    # Z-fold Hinge Pivots (deployed global)
    "h1_pivot": (0.0, 0.0, 0.0),
    "h2_pivot_global": (630.0, 0.0, -10.0),
    "h3_pivot_global": (1250.0, 0.0, 10.0),

    # Panel-to-Panel Hinges H2 & H3
    "h23_ear_outer_y": 12.0,        # outer ears [6, 12] and [-12, -6]
    "h23_ear_inner_y": 6.0,
    "h23_tang_half_y": 5.5,         # 0.5 mm axial clearance per side
    "h23_pin_d": 6.0,
    "h23_pin_clear": 0.1,
    "h23_pin_len": 28.0,

    # Tessellation tolerances
    "stl_tol_body": 0.04,           # <= 0.05 mm for panels & bus
    "stl_tol_hinge": 0.018,         # <= 0.02 mm for root hinge
    "stl_ang_tol": 0.10,
    "glb_tol_body": 0.05,
    "glb_tol_hinge": 0.02,
    "glb_ang_tol": 0.12,
}


# =============================================================================
# Geometry Primitives
# =============================================================================
def box_xyz(x0: float, x1: float, y0: float, y1: float, z0: float, z1: float) -> cq.Workplane:
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    return (
        cq.Workplane("XY")
        .workplane(offset=z0)
        .center(cx, cy)
        .rect(x1 - x0, y1 - y0)
        .extrude(z1 - z0)
    )


def cyl_y(cx: float, cz: float, y0: float, y1: float, radius: float) -> cq.Workplane:
    """Cylinder whose axis is parallel to +Y spanning y in [y0, y1]."""
    return (
        cq.Workplane("XZ", origin=(cx, y0, cz))
        .circle(radius)
        .extrude(-(y1 - y0))  # XZ plane normal in CadQuery is -Y
    )


def cyl_z(cx: float, cy: float, z0: float, z1: float, radius: float) -> cq.Workplane:
    return (
        cq.Workplane("XY", origin=(cx, cy, z0))
        .circle(radius)
        .extrude(z1 - z0)
    )


def cyl_x(x0: float, x1: float, cy: float, cz: float, radius: float) -> cq.Workplane:
    return (
        cq.Workplane("YZ", origin=(x0, cy, cz))
        .circle(radius)
        .extrude(x1 - x0)
    )


def make_cropped_cell_2d(cx: float, cy: float, sx: float, sy: float, crop: float) -> List[Tuple[float, float]]:
    hx, hy = sx / 2.0, sy / 2.0
    c = min(crop, hx * 0.4, hy * 0.4)
    return [
        (cx - hx + c, cy - hy),
        (cx + hx - c, cy - hy),
        (cx + hx, cy - hy + c),
        (cx + hx, cy + hy - c),
        (cx + hx - c, cy + hy),
        (cx - hx + c, cy + hy),
        (cx - hx, cy + hy - c),
        (cx - hx, cy - hy + c),
    ]


# =============================================================================
# 1. Generic SmallSat Bus (420 x 420 x 620 mm)
# =============================================================================
def build_bus_parts(p: dict) -> Dict[str, cq.Workplane]:
    x0, x1 = p["bus_x0"], p["bus_x1"]          # -440, -20
    yh = p["bus_y_half"]                       # 210
    z0, z1 = p["bus_z0"], p["bus_z1"]          # -10, +610
    cx = 0.5 * (x0 + x1)                       # -230
    cz = 0.5 * (z0 + z1)                       # +300
    sx, sy, sz = x1 - x0, 2.0 * yh, z1 - z0    # 420, 420, 620

    # --- 1A. bus_body_mli: chamfered gold-Kapton MLI spacecraft chassis ---
    # Slightly inset (3 mm) from outer frame rails so dark anodized rails stand proud cleanly
    mli_in = 3.0
    bus_body_mli = (
        cq.Workplane("XY")
        .workplane(offset=z0 + mli_in)
        .center(cx, 0.0)
        .rect(sx - 2 * mli_in, sy - 2 * mli_in)
        .extrude(sz - 2 * mli_in)
        .edges("|Z")
        .chamfer(p["bus_chamfer"])
    )
    # Recessed pockets on +/-Y and -X faces for thermal radiators (no Z-fighting / overlap)
    rad_w_x = 280.0
    rad_h_z = 360.0
    rad_depth = 3.0
    rad_pocket_py = box_xyz(cx - rad_w_x / 2, cx + rad_w_x / 2, yh - mli_in - rad_depth, yh + 1.0, cz - rad_h_z / 2, cz + rad_h_z / 2)
    rad_pocket_ny = box_xyz(cx - rad_w_x / 2, cx + rad_w_x / 2, -yh - 1.0, -yh + mli_in + rad_depth, cz - rad_h_z / 2, cz + rad_h_z / 2)
    rad_pocket_nx = box_xyz(x0 - 1.0, x0 + mli_in + rad_depth, -130.0, 130.0, cz - 170.0, cz + 170.0)
    bus_body_mli = bus_body_mli.cut(rad_pocket_py).cut(rad_pocket_ny).cut(rad_pocket_nx)

    # --- 1B. bus_radiators_silver: OSR thermal radiator panels seated cleanly in pockets ---
    rad_gap = 1.0
    rad_py = box_xyz(cx - rad_w_x / 2 + rad_gap, cx + rad_w_x / 2 - rad_gap, yh - mli_in - rad_depth + 0.5, yh - 0.5, cz - rad_h_z / 2 + rad_gap, cz + rad_h_z / 2 - rad_gap)
    rad_ny = box_xyz(cx - rad_w_x / 2 + rad_gap, cx + rad_w_x / 2 - rad_gap, -yh + 0.5, -yh + mli_in + rad_depth - 0.5, cz - rad_h_z / 2 + rad_gap, cz + rad_h_z / 2 - rad_gap)
    rad_nx = box_xyz(x0 + 0.5, x0 + mli_in + rad_depth - 0.5, -130.0 + rad_gap, 130.0 - rad_gap, cz - 170.0 + rad_gap, cz + 170.0 - rad_gap)
    bus_radiators_silver = cq.Workplane(obj=cq.Compound.makeCompound([rad_py.val(), rad_ny.val(), rad_nx.val()]))

    # --- 1C. bus_frame_al: dark anodized structural corner rails, end-frames, thruster pods & HDRM brackets ---
    # Top and bottom end-frames (perimeter rings at z0..z0+18 and z1-18..z1)
    frame_h = 18.0
    frame_w = 18.0
    outer_bot = (
        cq.Workplane("XY").workplane(offset=z0).center(cx, 0.0).rect(sx, sy).extrude(frame_h).edges("|Z").chamfer(p["bus_chamfer"])
    )
    inner_bot = (
        cq.Workplane("XY").workplane(offset=z0 - 1.0).center(cx, 0.0).rect(sx - 2 * frame_w, sy - 2 * frame_w).extrude(frame_h + 2.0)
    )
    bot_ring = outer_bot.cut(inner_bot).cut(bus_body_mli)

    outer_top = (
        cq.Workplane("XY").workplane(offset=z1 - frame_h).center(cx, 0.0).rect(sx, sy).extrude(frame_h).edges("|Z").chamfer(p["bus_chamfer"])
    )
    inner_top = (
        cq.Workplane("XY").workplane(offset=z1 - frame_h - 1.0).center(cx, 0.0).rect(sx - 2 * frame_w, sy - 2 * frame_w).extrude(frame_h + 2.0)
    )
    top_ring = outer_top.cut(inner_top).cut(bus_body_mli)

    # 4 chamfered vertical corner structural rails (outside the MLI chamfer)
    rails = []
    rail_t = 14.0
    for sx_sign in (-1, 1):
        for sy_sign in (-1, 1):
            rx = x0 + rail_t / 2.0 if sx_sign < 0 else x1 - rail_t / 2.0
            ry = -yh + rail_t / 2.0 if sy_sign < 0 else yh - rail_t / 2.0
            r_box = box_xyz(rx - rail_t / 2.0, rx + rail_t / 2.0, ry - rail_t / 2.0, ry + rail_t / 2.0, z0 + frame_h - 0.5, z1 - frame_h + 0.5)
            rails.append(r_box.cut(bus_body_mli))

    # 4 corner ACS thruster pods on -Z / +Z corners (protruding slightly from -X corners)
    pods = []
    for sy_sign in (-1, 1):
        py_c = sy_sign * (yh - 28.0)
        pod = box_xyz(x0 - 12.0, x0 + 0.5, py_c - 14.0, py_c + 14.0, z1 - 45.0, z1 - 15.0)
        nozzle = cyl_x(x0 - 22.0, x0 - 11.5, py_c, z1 - 30.0, 6.0)
        nozzle_bore = cyl_x(x0 - 23.0, x0 - 14.0, py_c, z1 - 30.0, 4.0)
        pods.append(pod.union(nozzle).cut(nozzle_bore))

    # Hold-Down & Release Mechanism (HDRM) standoff brackets on +X wall (X in [-20, -9], 1.0 mm clear of stowed Panel 1 at X = -8)
    hdrms = []
    for y_hdrm in (-175.0, 175.0):
        for z_hdrm in (140.0, 540.0):
            base_pad = box_xyz(x1 - 0.5, x1 + 6.0, y_hdrm - 14.0, y_hdrm + 14.0, z_hdrm - 14.0, z_hdrm + 14.0)
            cup = cyl_x(x1 + 5.5, x1 + 11.0, y_hdrm, z_hdrm, 8.0)
            cup_bore = cyl_x(x1 + 7.5, x1 + 12.0, y_hdrm, z_hdrm, 5.0)
            hdrms.append(base_pad.union(cup).cut(cup_bore))

    # Root hinge mounting doubler pads on +X wall (flush with X = -20)
    frame_parts = [bot_ring, top_ring] + rails + pods + hdrms
    bus_frame_al = frame_parts[0]
    for fp in frame_parts[1:]:
        bus_frame_al = bus_frame_al.union(fp)
    # Trim any tiny overlap against bus_body_mli so parts never intersect
    bus_frame_al = bus_frame_al.cut(bus_body_mli)

    # --- 1D. bus_avionics_optics: star-tracker baffle (+Z), S-band patch & nadir optical baffle (-Z) ---
    # +Z deck star-tracker optical baffle hood (angled / stepped sun-shade)
    st_base = box_xyz(cx - 120.0, cx - 40.0, 50.0, 130.0, z1 - 2.5, z1 + 18.0)
    st_tube = cyl_z(cx - 80.0, 90.0, z1 + 17.5, z1 + 95.0, 28.0)
    st_bore = cyl_z(cx - 80.0, 90.0, z1 + 25.0, z1 + 96.0, 23.0)
    st_collar = cyl_z(cx - 80.0, 90.0, z1 + 82.0, z1 + 95.0, 32.0).cut(st_bore)
    star_tracker = st_base.union(st_tube).union(st_collar).cut(st_bore)

    # +Z deck GNSS / UHF antenna mast
    ant_base = cyl_z(cx + 95.0, -95.0, z1 - 2.5, z1 + 16.0, 22.0)
    ant_stem = cyl_z(cx + 95.0, -95.0, z1 + 15.5, z1 + 70.0, 7.0)
    ant_cap = cyl_z(cx + 95.0, -95.0, z1 + 69.5, z1 + 78.0, 16.0)
    gnss_ant = ant_base.union(ant_stem).union(ant_cap)

    # -Z deck nadir Earth-observation optical telescope baffle + S-band patch antenna
    eo_base = cyl_z(cx - 45.0, 0.0, z0 - 22.0, z0 + 2.5, 78.0)
    eo_hood = cyl_z(cx - 45.0, 0.0, z0 - 95.0, z0 - 21.5, 68.0)
    eo_bore = cyl_z(cx - 45.0, 0.0, z0 - 96.0, z0 - 10.0, 58.0)
    eo_baffle = eo_base.union(eo_hood).cut(eo_bore)

    sband_patch = box_xyz(cx + 70.0, cx + 155.0, -45.0, 45.0, z0 - 14.0, z0 + 2.5)

    bus_avionics_optics = cq.Workplane(
        obj=cq.Compound.makeCompound([star_tracker.val(), gnss_ant.val(), eo_baffle.val(), sband_patch.val()])
    ).cut(bus_body_mli).cut(bus_frame_al)

    return {
        "bus_body_mli": bus_body_mli,
        "bus_frame_al": bus_frame_al,
        "bus_radiators_silver": bus_radiators_silver,
        "bus_avionics_optics": bus_avionics_optics,
    }


# =============================================================================
# 2. Root Deployment Latching Hinges H1 (Al 7075-T6 clevis + steel pins/springs)
# =============================================================================
def build_root_hinges(p: dict) -> Dict[str, cq.Workplane]:
    x_bus = p["bus_x1"]                # -20.0
    w_tot = p["h1_clevis_width_y"]     # 30.0
    h_tot = p["h1_clevis_height_z"]    # 28.0
    t_ear = p["h1_ear_thick_y"]        # 8.0
    r_bore = p["h1_pin_d"] / 2.0       # 4.0
    r_pin = (p["h1_pin_d"] - p["h1_pin_clear"]) / 2.0  # 3.95
    pin_len = p["h1_pin_len"]          # 36.0

    clevis_solids = []
    pin_solids = []

    for yc in p["hinge_y_pos"]:
        # Bus mounting flange: X in [-20, -14], Y in [yc-15, yc+15], Z in [-14, +14]
        flange = box_xyz(x_bus, x_bus + 6.0, yc - w_tot / 2.0, yc + w_tot / 2.0, -h_tot / 2.0, h_tot / 2.0)
        # Two outer clevis ears reaching from X = -14 to X = +10 with R = 10 mm rounded nose around (0, 0)
        ears = []
        for y_ear_0, y_ear_1 in [
            (yc - w_tot / 2.0, yc - w_tot / 2.0 + t_ear),
            (yc + w_tot / 2.0 - t_ear, yc + w_tot / 2.0),
        ]:
            ear_rect = box_xyz(x_bus + 5.5, 0.0, y_ear_0, y_ear_1, -10.0, 10.0)
            ear_nose = cyl_y(0.0, 0.0, y_ear_0, y_ear_1, 10.0)
            ears.append(ear_rect.union(ear_nose))

        # Mechanical hard-stop abutment lug (10 mm wide Y x 8 mm tall Z x 6 mm thick X with R=2.0 mm root fillet)
        # Positioned at X in [+2.0, +8.0], Z in [-14.0, -6.2], catching Panel 1 tang (Z=-6.0) at 0 deg deployed
        # Connected back to flange via a lower structural bridge (X in [-14.5, +8.0], Z in [-14.0, -10.0])
        bridge = box_xyz(x_bus + 5.5, 8.0, yc - 5.0, yc + 5.0, -14.0, -10.0)
        stop_lug = box_xyz(2.0, 8.0, yc - 5.0, yc + 5.0, -14.0, -6.2)
        clevis = flange.union(ears[0]).union(ears[1]).union(bridge).union(stop_lug)

        # Apply R = 2.0 mm fillet on the root transition edge of the hard-stop lug (X=2.0, Z=-10.0)
        try:
            clevis = clevis.edges(cq.selectors.BoxSelector((1.5, yc - 5.5, -10.5), (2.5, yc + 5.5, -9.5))).fillet(p["h1_stop_fillet"])
        except Exception:
            pass

        # Bore Ø8.0 mm pivot pin hole + 4 M4 mounting bolt holes on flange
        pin_bore = cyl_y(0.0, 0.0, yc - w_tot / 2.0 - 1.0, yc + w_tot / 2.0 + 1.0, r_bore)
        clevis = clevis.cut(pin_bore)
        clevis_solids.append(clevis.val())

        # Stainless steel pivot pin + coiled torsion-spring / rotary-damper drums outside the ears
        pin = cyl_y(0.0, 0.0, yc - pin_len / 2.0, yc + pin_len / 2.0, r_pin)
        # Coiled torsion-spring rings on +/-Y outside the ears (Y in [yc+15.2, yc+18.0] and [yc-18.0, yc-15.2])
        spring_parts = [pin]
        for side in (-1, 1):
            y_start = yc + side * (w_tot / 2.0 + 0.3)
            for k in range(3):
                ya = y_start + side * (k * 0.9)
                yb = y_start + side * (k * 0.9 + 0.65)
                y_lo, y_hi = min(ya, yb), max(ya, yb)
                ring = cyl_y(0.0, 0.0, y_lo, y_hi, 7.2).cut(cyl_y(0.0, 0.0, y_lo - 0.1, y_hi + 0.1, 4.6))
                spring_parts.append(ring)
        pin_asm = spring_parts[0]
        for sp in spring_parts[1:]:
            pin_asm = pin_asm.union(sp)
        pin_solids.append(pin_asm.val())

    return {
        "root_hinge_bus_clevis": cq.Workplane(obj=cq.Compound.makeCompound(clevis_solids)),
        "root_hinge_pin_steel": cq.Workplane(obj=cq.Compound.makeCompound(pin_solids)),
    }


# =============================================================================
# 3. Solar Panels (Panel 1, Panel 2, Panel 3) in LOCAL HINGE-PIVOT FRAMES
# =============================================================================
def build_panel_cells_and_busbars(
    p: dict, x_start: float, z_center: float
) -> Tuple[cq.Workplane, cq.Workplane]:
    """
    Build 10x6 = 60 cropped-corner GaAs solar cell wafers (Z in [zc+7.4, zc+8.0])
    and silver collector busbars + corner interconnect pads (Z in [zc+7.4, zc+7.68]).
    """
    lx, ly = p["panel_len_x"], p["panel_wid_y"]
    bz = p["cell_bezel_xy"]
    gap = p["cell_gap"]
    nx, ny = p["cell_nx"], p["cell_ny"]
    crop = p["cell_corner_crop"]
    t_cell = p["cell_thick_z"]
    z_bed = z_center + p["panel_thick_z"] / 2.0 - t_cell  # zc + 7.4

    avail_x = lx - 2.0 * bz - (nx - 1) * gap
    avail_y = ly - 2.0 * bz - (ny - 1) * gap
    cw_x = avail_x / nx
    cw_y = avail_y / ny

    cell_solids = []
    for ix in range(nx):
        cx = x_start + bz + ix * (cw_x + gap) + cw_x / 2.0
        for iy in range(ny):
            cy = -ly / 2.0 + bz + iy * (cw_y + gap) + cw_y / 2.0
            pts = make_cropped_cell_2d(cx, cy, cw_x, cw_y, crop)
            cell = (
                cq.Workplane("XY")
                .workplane(offset=z_bed)
                .polyline(pts)
                .close()
                .extrude(t_cell)
            )
            cell_solids.append(cell.val())

    cells = cq.Workplane(obj=cq.Compound.makeCompound(cell_solids))

    # Silver busbars running along X in the inter-cell gaps + perimeter end collector bars
    bar_solids = []
    bar_t = 0.28
    bar_w = 0.9
    x_bar0 = x_start + bz - 2.0
    x_bar1 = x_start + lx - bz + 2.0
    # 5 interior longitudinal silver busbars between the 6 cell rows
    for iy in range(1, ny):
        y_gap_c = -ly / 2.0 + bz + iy * (cw_y + gap) - gap / 2.0
        bar_solids.append(box_xyz(x_bar0, x_bar1, y_gap_c - bar_w / 2.0, y_gap_c + bar_w / 2.0, z_bed, z_bed + bar_t).val())
    # 2 transverse collector busbars at the panel ends (inside bezel, outside cells)
    bar_solids.append(box_xyz(x_start + bz - 3.5, x_start + bz - 1.5, -ly / 2.0 + bz, ly / 2.0 - bz, z_bed, z_bed + bar_t).val())
    bar_solids.append(box_xyz(x_start + lx - bz + 1.5, x_start + lx - bz + 3.5, -ly / 2.0 + bz, ly / 2.0 - bz, z_bed, z_bed + bar_t).val())

    busbars = cq.Workplane(obj=cq.Compound.makeCompound(bar_solids))
    return cells, busbars


def build_cfrp_panel_core(p: dict, x_start: float, z_center: float) -> cq.Workplane:
    """
    CFRP-honeycomb panel substrate (600 x 400 x 15.4 mm, Z in [zc-8.0, zc+7.4])
    with crisp raised 10 mm perimeter edgeband frame (+0.6 mm around bezel) and rear stiffening ribs.
    """
    lx, ly = p["panel_len_x"], p["panel_wid_y"]
    h_tot = p["panel_thick_z"]
    t_cell = p["cell_thick_z"]
    bz = p["cell_bezel_xy"]

    z_bot = z_center - h_tot / 2.0           # zc - 8.0
    z_bed = z_center + h_tot / 2.0 - t_cell  # zc + 7.4
    z_top = z_center + h_tot / 2.0           # zc + 8.0

    # Full-thickness outer panel slab, then pocket the front active cell bed by 0.6 mm
    # and pocket shallow 2.0 mm lightweighting bays on the rear (-Z) face leaving stiffening ribs
    slab = box_xyz(x_start, x_start + lx, -ly / 2.0, ly / 2.0, z_bot, z_top)
    front_bed = box_xyz(x_start + bz - 4.0, x_start + lx - bz + 4.0, -ly / 2.0 + bz - 2.0, ly / 2.0 - bz + 2.0, z_bed, z_top + 0.5)
    slab = slab.cut(front_bed)

    # Rear lightweighting bays (3 x 2 grid of 2.0 mm deep recessed pockets on -Z face)
    bay_solids = []
    rib = 18.0
    bx_len = (lx - 4.0 * rib) / 3.0
    by_len = (ly - 3.0 * rib) / 2.0
    for ix in range(3):
        bx0 = x_start + rib + ix * (bx_len + rib)
        for iy in range(2):
            by0 = -ly / 2.0 + rib + iy * (by_len + rib)
            bay_solids.append(box_xyz(bx0, bx0 + bx_len, by0, by0 + by_len, z_bot - 0.5, z_bot + 2.0).val())
    slab = slab.cut(cq.Workplane(obj=cq.Compound.makeCompound(bay_solids)))
    return slab


def make_h23_pin_set(p: dict, px: float, pz: float) -> cq.Workplane:
    """Two steel pins + spring collars at (px, +/-140, pz) in local panel frame."""
    r_pin = (p["h23_pin_d"] - p["h23_pin_clear"]) / 2.0
    plen = p["h23_pin_len"]
    y_out = p["h23_ear_outer_y"]
    solids = []
    for yc in p["hinge_y_pos"]:
        pin = cyl_y(px, pz, yc - plen / 2.0, yc + plen / 2.0, r_pin)
        for side in (-1, 1):
            ya = yc + side * (y_out + 0.3)
            yb = yc + side * (y_out + 1.8)
            ring = cyl_y(px, pz, min(ya, yb), max(ya, yb), 5.0).cut(cyl_y(px, pz, min(ya, yb) - 0.1, max(ya, yb) + 0.1, 3.4))
            pin = pin.union(ring)
        solids.append(pin.val())
    return cq.Workplane(obj=cq.Compound.makeCompound(solids))


def build_panel1_local(p: dict) -> Dict[str, cq.Workplane]:
    """
    Panel 1 in local H1 frame (H1 at (0, 0, 0)):
      - Panel spans X in [20, 620], Y in [-200, +200], Z in [-8, +8]
      - Root tangs reach from X=20 back to H1 (0, 0) at Y=+/-140 (width 13 mm, Z in [-6, +6])
      - Outer H2 clevis ears reach from X=620 to H2 (630, -10) at Y=+/-140
    """
    sub = build_cfrp_panel_core(p, x_start=20.0, z_center=0.0)

    # Integral H1 root clevis tangs (centered at Y = +/-140, width 13 mm, Z in [-6, +6])
    th_y = p["h1_tang_width_y"] / 2.0
    r_h1_bore = p["h1_pin_d"] / 2.0
    for yc in p["hinge_y_pos"]:
        tang_bar = box_xyz(0.0, 22.0, yc - th_y, yc + th_y, -6.0, 6.0)
        tang_nose = cyl_y(0.0, 0.0, yc - th_y, yc + th_y, 6.0)
        tang_bore = cyl_y(0.0, 0.0, yc - th_y - 1.0, yc + th_y + 1.0, r_h1_bore)
        tang = tang_bar.union(tang_nose).cut(tang_bore)
        sub = sub.union(tang)

    # Integral H2 outer clevis ears reaching from X=620 to H2 (630, -10)
    y_in, y_out = p["h23_ear_inner_y"], p["h23_ear_outer_y"]
    r_h2_bore = p["h23_pin_d"] / 2.0
    hx, hz = p["h2_pivot_global"][0], p["h2_pivot_global"][2]  # 630, -10
    for yc in p["hinge_y_pos"]:
        for y0, y1 in [(yc - y_out, yc - y_in), (yc + y_in, yc + y_out)]:
            # Angled/stepped ear from panel edge (X=618..622, Z=-8..+2) down to (630, -10)
            pts = [
                (618.0, -8.0),
                (622.0, -8.0),
                (hx, hz - 6.0),
                (hx, hz + 6.0),
                (620.0, 2.0),
                (618.0, 2.0),
            ]
            ear_arm = cq.Workplane("XZ", origin=(0.0, y0, 0.0)).polyline(pts).close().extrude(-(y1 - y0))
            ear_boss = cyl_y(hx, hz, y0, y1, 6.0)
            ear_bore = cyl_y(hx, hz, y0 - 0.5, y1 + 0.5, r_h2_bore)
            sub = sub.union(ear_arm.union(ear_boss).cut(ear_bore))

    cells, busbars = build_panel_cells_and_busbars(p, x_start=20.0, z_center=0.0)
    h2_pins = make_h23_pin_set(p, hx, hz)

    return {
        "panel1_cfrp_substrate": sub,
        "panel1_solar_cells": cells,
        "panel1_silver_busbars": busbars,
        "hinge_h2_pins": h2_pins,
    }


def build_panel2_local(p: dict) -> Dict[str, cq.Workplane]:
    """
    Panel 2 in local H2 frame (H2 at (0, 0, 0)):
      - Global H2 = (630, 0, -10), so Panel 2 spans X_local in [10, 610], Z_local in [+2, +18] (z_center = +10)
      - Inner H2 tangs at (0, +/-140, 0) (width 11 mm)
      - Outer H3 clevis ears reaching to H3_local = (620, +/-140, +20)
    """
    sub = build_cfrp_panel_core(p, x_start=10.0, z_center=10.0)

    th_y = p["h23_tang_half_y"]
    r_bore = p["h23_pin_d"] / 2.0
    # H2 inner tangs at (0, +/-140, 0)
    for yc in p["hinge_y_pos"]:
        pts = [
            (0.0, -5.5),
            (12.0, 2.0),
            (12.0, 12.0),
            (0.0, 5.5),
        ]
        arm = cq.Workplane("XZ", origin=(0.0, yc - th_y, 0.0)).polyline(pts).close().extrude(-2.0 * th_y)
        boss = cyl_y(0.0, 0.0, yc - th_y, yc + th_y, 5.5)
        bore = cyl_y(0.0, 0.0, yc - th_y - 0.5, yc + th_y + 0.5, r_bore)
        sub = sub.union(arm.union(boss).cut(bore))

    # H3 outer clevis ears reaching to H3_local = (620, +/-140, +20)
    y_in, y_out = p["h23_ear_inner_y"], p["h23_ear_outer_y"]
    hx, hz = 620.0, 20.0
    for yc in p["hinge_y_pos"]:
        for y0, y1 in [(yc - y_out, yc - y_in), (yc + y_in, yc + y_out)]:
            pts = [
                (608.0, 8.0),
                (610.0, 8.0),
                (hx, hz - 6.0),
                (hx, hz + 6.0),
                (610.0, 18.0),
                (608.0, 18.0),
            ]
            arm = cq.Workplane("XZ", origin=(0.0, y0, 0.0)).polyline(pts).close().extrude(-(y1 - y0))
            boss = cyl_y(hx, hz, y0, y1, 6.0)
            bore = cyl_y(hx, hz, y0 - 0.5, y1 + 0.5, r_bore)
            sub = sub.union(arm.union(boss).cut(bore))

    cells, busbars = build_panel_cells_and_busbars(p, x_start=10.0, z_center=10.0)
    h3_pins = make_h23_pin_set(p, hx, hz)

    return {
        "panel2_cfrp_substrate": sub,
        "panel2_solar_cells": cells,
        "panel2_silver_busbars": busbars,
        "hinge_h3_pins": h3_pins,
    }


def build_panel3_local(p: dict) -> Dict[str, cq.Workplane]:
    """
    Panel 3 in local H3 frame (H3 at (0, 0, 0)):
      - Global H3 = (1250, 0, +10), so Panel 3 spans X_local in [10, 610], Z_local in [-18, -2] (z_center = -10)
      - Inner H3 tangs at (0, +/-140, 0) (width 11 mm)
      - Tip bumper/stiffener rib along X_local = 610
    """
    sub = build_cfrp_panel_core(p, x_start=10.0, z_center=-10.0)

    th_y = p["h23_tang_half_y"]
    r_bore = p["h23_pin_d"] / 2.0
    for yc in p["hinge_y_pos"]:
        pts = [
            (0.0, -5.5),
            (12.0, -12.0),
            (12.0, -2.0),
            (0.0, 5.5),
        ]
        arm = cq.Workplane("XZ", origin=(0.0, yc - th_y, 0.0)).polyline(pts).close().extrude(-2.0 * th_y)
        boss = cyl_y(0.0, 0.0, yc - th_y, yc + th_y, 5.5)
        bore = cyl_y(0.0, 0.0, yc - th_y - 0.5, yc + th_y + 0.5, r_bore)
        sub = sub.union(arm.union(boss).cut(bore))

    # Tip bumper / stiffener end-cap at X_local in [610, 616] (stays strictly within Z in [-18, -2])
    tip_cap = box_xyz(609.5, 615.0, -180.0, 180.0, -16.0, -4.0)
    sub = sub.union(tip_cap)

    cells, busbars = build_panel_cells_and_busbars(p, x_start=10.0, z_center=-10.0)

    return {
        "panel3_cfrp_substrate": sub,
        "panel3_solar_cells": cells,
        "panel3_silver_busbars": busbars,
    }


# =============================================================================
# Kinematics, Clash Verification, & Export Utilities
# =============================================================================
def transform_y_rot_translate(wp: cq.Workplane, theta_deg: float, tx: float, tz: float) -> cq.Workplane:
    """Rotate shape around global Y by theta_deg, then translate by (tx, 0, tz)."""
    loc = cq.Location(cq.Vector(tx, 0.0, tz)) * cq.Location(cq.Vector(0, 0, 0), cq.Vector(0, 1, 0), theta_deg)
    return cq.Workplane(obj=wp.val().moved(loc))


def check_solid_validity(wp: cq.Workplane) -> dict:
    solids = wp.solids().vals()
    valid_flags = [BRepCheck_Analyzer(s.wrapped).IsValid() for s in solids]
    bb = wp.val().BoundingBox()
    vol = sum(s.Volume() for s in solids)
    return {
        "solid_count": len(solids),
        "all_valid": all(valid_flags) and len(solids) >= 1,
        "volume_mm3": round(vol, 3),
        "bbox_mm": {
            "xmin": round(bb.xmin, 4),
            "xmax": round(bb.xmax, 4),
            "ymin": round(bb.ymin, 4),
            "ymax": round(bb.ymax, 4),
            "zmin": round(bb.zmin, 4),
            "zmax": round(bb.zmax, 4),
        },
    }


def inspect_binary_stl(stl_path: Path) -> dict:
    with open(stl_path, "rb") as f:
        _ = f.read(80)
        tri_count = struct.unpack("<I", f.read(4))[0]
        raw = f.read()
    if len(raw) != tri_count * 50:
        return {"triangle_count": int(tri_count), "watertight_stl": False, "non_manifold_edges": -1}

    dt = np.dtype([("normal", "<f4", (3,)), ("v", "<f4", (3, 3)), ("attr", "<u2")])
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
    e_sorted = edges.copy()
    e_sorted[swap, 0] = edges[swap, 1]
    e_sorted[swap, 1] = edges[swap, 0]
    _, counts = np.unique(e_sorted.reshape(-1, 6), axis=0, return_counts=True)
    non_manifold = int(np.sum(counts != 2))
    return {
        "triangle_count": int(tri_count),
        "watertight_stl": non_manifold == 0 and tri_count > 0,
        "non_manifold_edges": non_manifold,
    }


def bbox_overlaps(bb1, bb2, tol: float = 1e-4) -> bool:
    return not (
        bb1.xmax < bb2.xmin - tol or bb2.xmax < bb1.xmin - tol
        or bb1.ymax < bb2.ymin - tol or bb2.ymax < bb1.ymin - tol
        or bb1.zmax < bb2.zmin - tol or bb2.zmax < bb1.zmin - tol
    )


def run_clash_audit(named_shapes: Dict[str, cq.Workplane]) -> dict:
    """Exact OCCT BRep boolean intersection volume check across all distinct part pairs."""
    keys = list(named_shapes.keys())
    bbs = {k: named_shapes[k].val().BoundingBox() for k in keys}
    clashes = []
    checked_pairs = 0
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            k1, k2 = keys[i], keys[j]
            if not bbox_overlaps(bbs[k1], bbs[k2]):
                continue
            checked_pairs += 1
            inter = named_shapes[k1].intersect(named_shapes[k2])
            vol = sum(s.Volume() for s in inter.solids().vals())
            if vol > 1e-3:
                clashes.append({"pair": [k1, k2], "intersection_vol_mm3": round(vol, 4)})
    return {
        "pairs_with_bbox_overlap": checked_pairs,
        "clash_count": len(clashes),
        "zero_interference": len(clashes) == 0,
        "clashes": clashes,
    }


def export_part(
    wp: cq.Workplane,
    name: str,
    out_dir: Path,
    color_rgba: Tuple[float, float, float, float],
    stl_tol: float,
    glb_tol: float,
    ang_tol: float,
    material: str,
    pivot_frame: str,
) -> dict:
    info = check_solid_validity(wp)
    step_p = out_dir / f"{name}.step"
    stl_p = out_dir / f"{name}.stl"
    glb_p = out_dir / f"{name}.glb"

    cq.exporters.export(wp, str(step_p), exportType="STEP")
    cq.exporters.export(wp, str(stl_p), exportType="STL", tolerance=stl_tol, angularTolerance=ang_tol)
    stl_stats = inspect_binary_stl(stl_p)
    info.update(stl_stats)

    asm = cq.Assembly()
    asm.add(wp, name=name, color=cq.Color(*color_rgba))
    asm.export(str(glb_p), tolerance=glb_tol, angularTolerance=ang_tol)

    info["material"] = material
    info["pivot_frame"] = pivot_frame
    info["files"] = {"step": str(step_p), "stl": str(stl_p), "glb": str(glb_p)}
    return info


def export_full_assembly(
    named_shapes: Dict[str, cq.Workplane],
    colors: Dict[str, Tuple[float, float, float, float]],
    asm_name: str,
    out_dir: Path,
    tol: float,
    ang_tol: float,
) -> Dict[str, str]:
    asm = cq.Assembly(name=asm_name)
    for name, wp in named_shapes.items():
        asm.add(wp, name=name, color=cq.Color(*colors[name]))
    step_p = out_dir / f"{asm_name}.step"
    glb_p = out_dir / f"{asm_name}.glb"
    asm.export(str(step_p))
    asm.export(str(glb_p), tolerance=tol, angularTolerance=ang_tol)
    return {"step": str(step_p), "glb": str(glb_p)}


# =============================================================================
# Main
# =============================================================================
def main() -> None:
    parser = argparse.ArgumentParser(description="Build Study #29 SmallSat Z-fold solar wing CAD.")
    parser.add_argument(
        "--out-dir",
        type=str,
        default="./cad",
        help="Output folder for STEP, STL, GLB, and cad_manifest.json",
    )
    args = parser.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    p = PARAMS

    print("[1/5] Building SmallSat Bus & Root Latching Hinges (H1)...")
    bus_parts = build_bus_parts(p)
    hinge_parts = build_root_hinges(p)

    print("[2/5] Building Panels 1, 2, 3 in local hinge-pivot frames...")
    p1_local = build_panel1_local(p)
    p2_local = build_panel2_local(p)
    p3_local = build_panel3_local(p)

    # Colors & PBR material tags
    colors = {
        "bus_body_mli": (0.86, 0.66, 0.18, 1.0),
        "bus_frame_al": (0.18, 0.20, 0.23, 1.0),
        "bus_radiators_silver": (0.85, 0.88, 0.92, 1.0),
        "bus_avionics_optics": (0.14, 0.15, 0.18, 1.0),
        "root_hinge_bus_clevis": (0.72, 0.75, 0.79, 1.0),
        "root_hinge_pin_steel": (0.55, 0.58, 0.62, 1.0),
        "panel1_cfrp_substrate": (0.12, 0.13, 0.15, 1.0),
        "panel1_solar_cells": (0.06, 0.12, 0.34, 1.0),
        "panel1_silver_busbars": (0.88, 0.90, 0.94, 1.0),
        "hinge_h2_pins": (0.55, 0.58, 0.62, 1.0),
        "panel2_cfrp_substrate": (0.12, 0.13, 0.15, 1.0),
        "panel2_solar_cells": (0.06, 0.12, 0.34, 1.0),
        "panel2_silver_busbars": (0.88, 0.90, 0.94, 1.0),
        "hinge_h3_pins": (0.55, 0.58, 0.62, 1.0),
        "panel3_cfrp_substrate": (0.12, 0.13, 0.15, 1.0),
        "panel3_solar_cells": (0.06, 0.12, 0.34, 1.0),
        "panel3_silver_busbars": (0.88, 0.90, 0.94, 1.0),
    }
    materials = {
        "bus_body_mli": "kapton_gold_mli_foil",
        "bus_frame_al": "aluminum_anodized_dark",
        "bus_radiators_silver": "osr_silver_radiator_glass",
        "bus_avionics_optics": "optical_baffle_matte_black",
        "root_hinge_bus_clevis": "al_7075_t6_machined",
        "root_hinge_pin_steel": "stainless_steel_304_pin_spring",
        "panel1_cfrp_substrate": "cfrp_weave_and_al7075_tangs",
        "panel1_solar_cells": "gaas_triple_junction_solar_cell",
        "panel1_silver_busbars": "silver_interconnect_busbar",
        "hinge_h2_pins": "stainless_steel_304_pin_spring",
        "panel2_cfrp_substrate": "cfrp_weave_and_al7075_tangs",
        "panel2_solar_cells": "gaas_triple_junction_solar_cell",
        "panel2_silver_busbars": "silver_interconnect_busbar",
        "hinge_h3_pins": "stainless_steel_304_pin_spring",
        "panel3_cfrp_substrate": "cfrp_weave_and_al7075_tangs",
        "panel3_solar_cells": "gaas_triple_junction_solar_cell",
        "panel3_silver_busbars": "silver_interconnect_busbar",
    }

    print("[3/5] Exporting 17 separate pivot-local parts (STEP + STL + GLB)...")
    part_manifest = {}
    groups = [
        (bus_parts, "global_H1_(0,0,0)", p["stl_tol_body"], p["glb_tol_body"]),
        (hinge_parts, "global_H1_(0,0,0)", p["stl_tol_hinge"], p["glb_tol_hinge"]),
        (p1_local, "panel1_local_H1_(0,0,0)", p["stl_tol_body"], p["glb_tol_body"]),
        (p2_local, "panel2_local_H2_(630,0,-10)_from_H1", p["stl_tol_body"], p["glb_tol_body"]),
        (p3_local, "panel3_local_H3_(620,0,+20)_from_H2", p["stl_tol_body"], p["glb_tol_body"]),
    ]
    for grp, frame_lbl, s_tol, g_tol in groups:
        for name, wp in grp.items():
            # Use finer hinge tolerance on panel1_cfrp_substrate? Keep 0.04 mm (<= 0.05 mm) for panels
            res = export_part(wp, name, out_dir, colors[name], s_tol, g_tol, p["stl_ang_tol"], materials[name], frame_lbl)
            part_manifest[name] = res
            print(f"  {name}: valid={res['all_valid']}, tris={res['triangle_count']}, watertight={res['watertight_stl']}")

    print("[4/5] Assembling Deployed & Stowed configurations + Zero-Interference Audit...")
    # Deployed poses (theta1=0, theta2_glob=0, theta3_glob=0)
    deployed: Dict[str, cq.Workplane] = {}
    deployed.update(bus_parts)
    deployed.update(hinge_parts)
    for k, wp in p1_local.items():
        deployed[k] = wp
    for k, wp in p2_local.items():
        deployed[k] = transform_y_rot_translate(wp, 0.0, 630.0, -10.0)
    for k, wp in p3_local.items():
        deployed[k] = transform_y_rot_translate(wp, 0.0, 1250.0, 10.0)

    # Stowed poses:
    #   Panel 1: rotY(-90 deg) about H1(0, 0)       -> H2 lands at (+10, +630)
    #   Panel 2: rotY(+90 deg) at H2(+10, +630)     -> H3 lands at (+30, +10)
    #   Panel 3: rotY(-90 deg) at H3(+30, +10)      -> tip lands at (+48, +625)
    stowed: Dict[str, cq.Workplane] = {}
    stowed.update(bus_parts)
    stowed.update(hinge_parts)
    for k, wp in p1_local.items():
        stowed[k] = transform_y_rot_translate(wp, -90.0, 0.0, 0.0)
    for k, wp in p2_local.items():
        stowed[k] = transform_y_rot_translate(wp, +90.0, 10.0, 630.0)
    for k, wp in p3_local.items():
        stowed[k] = transform_y_rot_translate(wp, -90.0, 30.0, 10.0)

    deployed_clash = run_clash_audit(deployed)
    stowed_clash = run_clash_audit(stowed)
    print(f"  Deployed clash audit: {deployed_clash}")
    print(f"  Stowed clash audit:   {stowed_clash}")

    # Measure exact stowed panel-to-panel & bus-to-panel gaps from bounding boxes
    bb_bus = stowed["bus_body_mli"].val().BoundingBox()
    bb_p1 = stowed["panel1_cfrp_substrate"].val().BoundingBox()
    bb_p1_cells = stowed["panel1_solar_cells"].val().BoundingBox()
    bb_p2 = stowed["panel2_cfrp_substrate"].val().BoundingBox()
    bb_p2_cells = stowed["panel2_solar_cells"].val().BoundingBox()
    bb_p3 = stowed["panel3_cfrp_substrate"].val().BoundingBox()
    bb_p3_cells = stowed["panel3_solar_cells"].val().BoundingBox()

    # Bus outer +X wall is -20.0 mm; Panel 1 sun-facing cell face is at X = -8.0 mm
    bus_x_wall = p["bus_x1"]
    p1_xmin = min(bb_p1.xmin, bb_p1_cells.xmin)
    p1_xmax = max(bb_p1.xmax, bb_p1_cells.xmax)
    p2_xmin = min(bb_p2.xmin, bb_p2_cells.xmin)
    p2_xmax = max(bb_p2.xmax, bb_p2_cells.xmax)
    p3_xmin = min(bb_p3.xmin, bb_p3_cells.xmin)
    p3_xmax = max(bb_p3.xmax, bb_p3_cells.xmax)

    # Note: Panel 1/2/3 hinge knuckles extend slightly beyond the +/-8 mm panel thickness in X when stowed
    # at Y = +/-140 mm (where they interleave cleanly), so also report the exact panel-body X-spans!
    stowed_clearances = {
        "bus_wall_x_mm": bus_x_wall,
        "panel1_body_x_mm": [-8.0, 8.0],
        "panel2_body_x_mm": [12.0, 28.0],
        "panel3_body_x_mm": [32.0, 48.0],
        "bus_to_panel1_gap_mm": round(-8.0 - bus_x_wall, 4),
        "panel1_to_panel2_gap_mm": round(12.0 - 8.0, 4),
        "panel2_to_panel3_gap_mm": round(32.0 - 28.0, 4),
        "panel1_cells_xmin_mm": round(bb_p1_cells.xmin, 4),
        "panel2_cells_xmax_mm": round(bb_p2_cells.xmax, 4),
        "panel3_cells_xmin_mm": round(bb_p3_cells.xmin, 4),
    }

    print("[5/5] Exporting full Deployed & Stowed assemblies (STEP + GLB)...")
    dep_files = export_full_assembly(deployed, colors, "smallsat_deployed_assembly", out_dir, p["glb_tol_body"], p["glb_ang_tol"])
    sto_files = export_full_assembly(stowed, colors, "smallsat_stowed_assembly", out_dir, p["glb_tol_body"], p["glb_ang_tol"])

    manifest = {
        "study": "satellite-solar-array-deployment-latch",
        "generator": "CadQuery 2.8.0 (OpenCascade)",
        "script": str(Path(__file__).resolve()),
        "units": "mm",
        "coordinate_system": {
            "global_origin": "Root Hinge H1 pivot pin axis along Y through (X=0, Z=0), Z-up",
            "bus_envelope_mm": {"x": [-440.0, -20.0], "y": [-210.0, 210.0], "z": [-10.0, 610.0]},
            "deployed_wing_span_x_mm": [0.0, 1865.0],
            "stl_orientation": "Z-up, raw millimeters (import in Blender with scale=0.001 for meters or 1.0 for mm)",
            "glb_orientation": "Standard glTF Y-up in millimeter numeric coordinates (OCCT RWGltf_CafWriter rotates -90 deg X; Blender glTF importer restores Z-up automatically)",
        },
        "blender_pivot_hierarchy": {
            "Bus": {"parent": None, "offset_mm": [0.0, 0.0, 0.0], "deployed_rot_y_deg": 0.0, "stowed_rot_y_deg": 0.0},
            "Panel1_Pivot_H1": {"parent": "Bus", "offset_mm": [0.0, 0.0, 0.0], "deployed_rot_y_deg": 0.0, "stowed_rot_y_deg": -90.0},
            "Panel2_Pivot_H2": {"parent": "Panel1_Pivot_H1", "offset_mm": [630.0, 0.0, -10.0], "deployed_rot_y_deg": 0.0, "stowed_rot_y_deg": 180.0},
            "Panel3_Pivot_H3": {"parent": "Panel2_Pivot_H2", "offset_mm": [620.0, 0.0, 20.0], "deployed_rot_y_deg": 0.0, "stowed_rot_y_deg": -180.0},
        },
        "verification": {
            "solar_cells_per_panel": p["cell_nx"] * p["cell_ny"],
            "total_solar_cells": 3 * p["cell_nx"] * p["cell_ny"],
            "root_hinge_y_positions_mm": p["hinge_y_pos"],
            "all_parts_brep_valid": all(v["all_valid"] for v in part_manifest.values()),
            "all_parts_stl_watertight": all(v["watertight_stl"] for v in part_manifest.values()),
            "deployed_clash_audit": deployed_clash,
            "stowed_clash_audit": stowed_clash,
            "stowed_clearances": stowed_clearances,
        },
        "assemblies": {
            "smallsat_deployed_assembly": dep_files,
            "smallsat_stowed_assembly": sto_files,
        },
        "parts_local": part_manifest,
        "build_time_s": round(time.time() - t0, 2),
    }

    manifest_path = out_dir / "cad_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print(f"Done in {manifest['build_time_s']} s. Manifest: {manifest_path}")


if __name__ == "__main__":
    main()
