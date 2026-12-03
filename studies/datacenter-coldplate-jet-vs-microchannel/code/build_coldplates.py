"""
Parametric CAD builder for Study #14 (datacenter-coldplate-jet-vs-microchannel).

Generates generic, watertight 3D CAD assemblies and stepped cutaway visual models
for two 2 kW direct-to-chip AI GPU copper cold plates:
  1. Parallel Rectangular Microchannel Cold Plate (100 channels, w=0.25, H=2.00, t=0.20 mm)
  2. Confined-Submerged Array Jet-Impingement Cold Plate (22x22 = 484 nozzles, d=0.30, S=2.0455, H_j=0.75 mm)

Shared Coordinate System (units: millimeters):
  - Active wetted internal footprint: x in [0.0, 45.0], y in [0.0, 45.0]
  - Copper baseplate: z in [0.0, 3.0]
  - Silicon GPU die (28.3 x 28.3 x 1.0 mm): centered at (22.5, 22.5), z in [-1.0, 0.0]
  - Package substrate PCB (55.0 x 55.0 x 1.6 mm): z in [-2.6, -1.0]

Outputs (STEP, high-res STL, GLB, and cad_manifest.json) are written to --out-dir.
"""

from __future__ import annotations

import argparse
import json
import math
import os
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
    # Shared core & envelope
    "core_len_x": 45.0,
    "core_wid_y": 45.0,
    "flange_margin": 5.0,          # 55.0 x 55.0 mm outer envelope: [-5, 50] x [-5, 50]
    "flange_corner_r": 3.0,
    "base_thick": 3.0,             # z in [0.0, 3.0]
    "m3_hole_d": 3.2,
    "m3_inset_from_core": 2.2,     # centers at (-2.2, -2.2), (47.2, -2.2), etc.

    # Silicon GPU die & substrate
    "die_size": 28.3,
    "die_thick": 1.0,              # z in [-1.0, 0.0]
    "pcb_thick": 1.6,              # z in [-2.6, -1.0]

    # Microchannel architecture
    "mc_n_channels": 100,
    "mc_chan_w": 0.25,
    "mc_fin_t": 0.20,
    "mc_chan_h": 2.00,             # z in [3.0, 5.0]
    "mc_lid_t": 1.00,              # z in [5.0, 6.0]
    "mc_header_len": 3.0,          # inlet [-3, 0], outlet [45, 48]
    "mc_header_y_margin": 2.0,     # y in [2.0, 43.0]
    "mc_port_od": 5.6,
    "mc_port_id": 3.0,
    "mc_port_h": 7.0,              # z in [6.0, 13.0]

    # Jet-impingement array architecture
    "jet_nx": 22,
    "jet_ny": 22,
    "jet_d": 0.30,
    "jet_standoff_hj": 0.75,       # z in [3.0, 3.75]
    "jet_orifice_t": 1.00,         # z in [3.75, 4.75]
    "jet_plenum_h": 2.00,          # z in [4.75, 6.75]
    "jet_roof_t": 1.50,            # z in [6.75, 8.25]
    "jet_inlet_od": 8.0,
    "jet_inlet_id": 5.0,
    "jet_inlet_h": 7.0,            # z in [8.25, 15.25]
    "jet_outlet_slot_x0": 46.0,    # partition wall x in [45.0, 46.0] above cavity
    "jet_outlet_slot_x1": 48.5,
    "jet_outlet_y_margin": 2.0,    # y in [2.0, 43.0]
    "jet_outlet_port_od": 5.6,
    "jet_outlet_port_id": 3.0,
    "jet_outlet_port_len": 7.0,    # x in [50.0, 57.0]

    # Tessellation for macro renders
    "stl_tol": 0.015,              # linear deflection <= 0.02 mm
    "stl_ang_tol": 0.08,           # angular deflection <= 0.1 rad
    "glb_tol": 0.015,
    "glb_ang_tol": 0.08,
}


# =============================================================================
# Geometry Helpers
# =============================================================================
def outer_bounds(p: dict) -> Tuple[float, float, float, float]:
    m = p["flange_margin"]
    return (-m, p["core_len_x"] + m, -m, p["core_wid_y"] + m)


def m3_centers(p: dict) -> List[Tuple[float, float]]:
    d = p["m3_inset_from_core"]
    lx, ly = p["core_len_x"], p["core_wid_y"]
    return [(-d, -d), (lx + d, -d), (-d, ly + d), (lx + d, ly + d)]


def make_flange_slab(p: dict, z0: float, height: float, with_holes: bool = True) -> cq.Workplane:
    x0, x1, y0, y1 = outer_bounds(p)
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    sx, sy = x1 - x0, y1 - y0
    wp = (
        cq.Workplane("XY")
        .workplane(offset=z0)
        .center(cx, cy)
        .rect(sx, sy)
        .extrude(height)
        .edges("|Z")
        .fillet(p["flange_corner_r"])
    )
    if with_holes:
        holes = (
            cq.Workplane("XY")
            .workplane(offset=z0 - 0.5)
            .pushPoints(m3_centers(p))
            .circle(p["m3_hole_d"] / 2.0)
            .extrude(height + 1.0)
        )
        wp = wp.cut(holes)
    return wp


def make_box_xyz(x0: float, x1: float, y0: float, y1: float, z0: float, z1: float) -> cq.Workplane:
    cx, cy, cz = 0.5 * (x0 + x1), 0.5 * (y0 + y1), 0.5 * (z0 + z1)
    return (
        cq.Workplane("XY")
        .workplane(offset=z0)
        .center(cx, cy)
        .rect(x1 - x0, y1 - y0)
        .extrude(z1 - z0)
    )


def make_barb_port_z(cx: float, cy: float, z0: float, height: float, od: float, id_: float) -> cq.Workplane:
    """Clean generic cylindrical hose-barb port along +Z."""
    r_out = od / 2.0
    r_in = id_ / 2.0
    r_barb = r_out + 0.45
    pts = [
        (r_in, 0.0),
        (r_out + 0.4, 0.0),
        (r_out + 0.4, 1.0),
        (r_out, 1.4),
        (r_out, 2.8),
        (r_barb, 3.3),
        (r_out, 4.4),
        (r_barb, 4.9),
        (r_out, 6.2),
        (r_out - 0.25, height),
        (r_in, height),
    ]
    # Build via revolve around local Z on XY plane at (cx, cy, z0)
    solid = (
        cq.Workplane("XZ", origin=(cx, cy, z0))
        .polyline(pts)
        .close()
        .revolve(360.0, (0, 0, 0), (0, 1, 0))
    )
    return solid


def make_barb_port_x(x0: float, cy: float, cz: float, length: float, od: float, id_: float) -> cq.Workplane:
    """Clean generic cylindrical hose-barb port along +X."""
    r_out = od / 2.0
    r_in = id_ / 2.0
    r_barb = r_out + 0.45
    pts = [
        (0.0, r_in),
        (0.0, r_out + 0.4),
        (1.0, r_out + 0.4),
        (1.4, r_out),
        (2.8, r_out),
        (3.3, r_barb),
        (4.4, r_out),
        (4.9, r_barb),
        (6.2, r_out),
        (length, r_out - 0.25),
        (length, r_in),
    ]
    solid = (
        cq.Workplane("XY", origin=(x0, cy, cz))
        .polyline(pts)
        .close()
        .revolve(360.0, (0, 0, 0), (1, 0, 0))
    )
    return solid


# =============================================================================
# Shared Die & Substrate
# =============================================================================
def build_die_and_substrate(p: dict) -> Tuple[cq.Workplane, cq.Workplane]:
    cx = p["core_len_x"] / 2.0
    cy = p["core_wid_y"] / 2.0
    d = p["die_size"]
    die = make_box_xyz(cx - d / 2.0, cx + d / 2.0, cy - d / 2.0, cy + d / 2.0, -p["die_thick"], 0.0)
    pcb = make_flange_slab(p, -p["die_thick"] - p["pcb_thick"], p["pcb_thick"], with_holes=True)
    return die, pcb


# =============================================================================
# Architecture 1: Parallel Rectangular Microchannel Cold Plate
# =============================================================================
def build_microchannel_parts(p: dict) -> Dict[str, cq.Workplane]:
    lx, ly = p["core_len_x"], p["core_wid_y"]
    z_base = p["base_thick"]
    h_ch = p["mc_chan_h"]
    z_ch_top = z_base + h_ch
    t_lid = p["mc_lid_t"]
    z_lid_top = z_ch_top + t_lid

    n_ch = p["mc_n_channels"]
    w_ch = p["mc_chan_w"]
    t_fin = p["mc_fin_t"]
    pitch = w_ch + t_fin
    assert abs(n_ch * pitch - ly) < 1e-6, "Channel array must span core_wid_y exactly"

    hl = p["mc_header_len"]
    ym = p["mc_header_y_margin"]

    # 1. Copper base + perimeter wall (z=0..5) minus core + header pockets
    base_block = make_flange_slab(p, 0.0, z_ch_top, with_holes=True)

    # Core cavity pocket: x in [0, 45], y in [0, 45], z in [3.0, 5.0]
    core_pocket = make_box_xyz(0.0, lx, 0.0, ly, z_base, z_ch_top + 0.1)
    # Inlet & outlet header pockets: main header x in [-3, 0] / [45, 48] (y in [2, 43])
    # plus 1.0 mm full-width distribution strips at x in [-1, 0] / [45, 46] (y in [0, 45])
    # so all 100 channels connect cleanly with >0.9 mm copper wall to M3 holes.
    in_header = make_box_xyz(-hl, 0.05, ym, ly - ym, z_base, z_ch_top + 0.1).union(
        make_box_xyz(-1.0, 0.05, 0.0, ly, z_base, z_ch_top + 0.1)
    )
    out_header = make_box_xyz(lx - 0.05, lx + hl, ym, ly - ym, z_base, z_ch_top + 0.1).union(
        make_box_xyz(lx - 0.05, lx + 1.0, 0.0, ly, z_base, z_ch_top + 0.1)
    )

    base_hollow = base_block.cut(core_pocket).cut(in_header).cut(out_header)

    # 2. Extrude 99 interior fins + 2 end half-fins in a single YZ comb profile along X=[0, 45]
    # Actually: the two end half-fins (0.10 mm thick) sit at y in [0, 0.10] and [44.90, 45.0]
    # and 99 interior fins (0.20 mm thick) sit at y in [i*pitch - 0.10, i*pitch + 0.10] for i=1..99.
    fin_solids = []
    # Left end half-fin
    fin_solids.append(make_box_xyz(0.0, lx, 0.0, t_fin / 2.0, z_base - 0.05, z_ch_top).val())
    # 99 interior fins
    for i in range(1, n_ch):
        yc = i * pitch
        fin_solids.append(make_box_xyz(0.0, lx, yc - t_fin / 2.0, yc + t_fin / 2.0, z_base - 0.05, z_ch_top).val())
    # Right end half-fin
    fin_solids.append(make_box_xyz(0.0, lx, ly - t_fin / 2.0, ly, z_base - 0.05, z_ch_top).val())

    fins_compound = cq.Compound.makeCompound(fin_solids)
    base_copper = base_hollow.union(cq.Workplane(obj=fins_compound))

    # 3. Copper top lid (z=5..6) with inlet/outlet ports centered over headers
    lid = make_flange_slab(p, z_ch_top, t_lid, with_holes=True)
    x_in_port = -hl / 2.0
    x_out_port = lx + hl / 2.0
    y_mid = ly / 2.0

    in_port = make_barb_port_z(x_in_port, y_mid, z_lid_top - 0.05, p["mc_port_h"] + 0.05, p["mc_port_od"], p["mc_port_id"])
    out_port = make_barb_port_z(x_out_port, y_mid, z_lid_top - 0.05, p["mc_port_h"] + 0.05, p["mc_port_od"], p["mc_port_id"])
    lid = lid.union(in_port).union(out_port)

    # Bore through lid at both ports
    bores = (
        cq.Workplane("XY")
        .workplane(offset=z_ch_top - 0.2)
        .pushPoints([(x_in_port, y_mid), (x_out_port, y_mid)])
        .circle(p["mc_port_id"] / 2.0)
        .extrude(t_lid + p["mc_port_h"] + 0.5)
    )
    lid = lid.cut(bores)

    # 4. Wetted internal fluid volume (100 channels + 2 headers fused into 1 watertight solid)
    chan_solids = []
    for i in range(n_ch):
        y0 = i * pitch + t_fin / 2.0
        y1 = y0 + w_ch
        chan_solids.append(make_box_xyz(-0.05, lx + 0.05, y0, y1, z_base, z_ch_top).val())
    in_fl = make_box_xyz(-hl, 0.0, ym, ly - ym, z_base, z_ch_top).union(
        make_box_xyz(-1.0, 0.0, 0.0, ly, z_base, z_ch_top)
    )
    out_fl = make_box_xyz(lx, lx + hl, ym, ly - ym, z_base, z_ch_top).union(
        make_box_xyz(lx, lx + 1.0, 0.0, ly, z_base, z_ch_top)
    )
    fluid = in_fl.union(out_fl).union(cq.Workplane(obj=cq.Compound.makeCompound(chan_solids)))

    die, pcb = build_die_and_substrate(p)

    return {
        "base_copper": base_copper,
        "lid_copper": lid,
        "die_silicon": die,
        "substrate_pcb": pcb,
        "fluid": fluid,
    }


def make_microchannel_cutaways(parts: Dict[str, cq.Workplane], p: dict) -> Dict[str, cq.Workplane]:
    """
    Stepped cutaway aligned to mid-plane y = 22.5 mm:
      - base_copper, die_silicon, substrate_pcb, fluid: clean half-section keeping y >= 22.5 mm
      - lid_copper: stepped back to y >= 33.75 mm across the core (x in [2.0, 43.0]) while
        keeping y >= 22.5 mm at the inlet/outlet port headers so both port cross-sections
        AND 25 exposed 3D microchannels are dramatically visible.
    """
    y_mid = p["core_wid_y"] / 2.0  # 22.5 mm
    cut_front = make_box_xyz(-20.0, 80.0, -20.0, y_mid, -10.0, 30.0)
    # Additional window cut on the lid to expose the microchannel fin comb from above
    y_step = 75 * (p["mc_chan_w"] + p["mc_fin_t"])  # 33.75 mm (exact fin centerline)
    lid_window = make_box_xyz(3.0, p["core_len_x"] - 3.0, y_mid - 0.1, y_step, p["base_thick"] + p["mc_chan_h"] - 0.1, 30.0)

    return {
        "base_copper": parts["base_copper"].cut(cut_front),
        "lid_copper": parts["lid_copper"].cut(cut_front).cut(lid_window),
        "die_silicon": parts["die_silicon"].cut(cut_front),
        "substrate_pcb": parts["substrate_pcb"].cut(cut_front),
        "fluid": parts["fluid"].cut(cut_front),
    }


# =============================================================================
# Architecture 2: Confined-Submerged Array Jet-Impingement Cold Plate
# =============================================================================
def build_jet_array_parts(p: dict) -> Dict[str, cq.Workplane]:
    lx, ly = p["core_len_x"], p["core_wid_y"]
    z_base = p["base_thick"]                 # 3.00
    hj = p["jet_standoff_hj"]                # 0.75
    z_cav_top = z_base + hj                  # 3.75
    t_orif = p["jet_orifice_t"]              # 1.00
    z_orif_top = z_cav_top + t_orif          # 4.75
    h_plen = p["jet_plenum_h"]               # 2.00
    z_plen_top = z_orif_top + h_plen         # 6.75
    t_roof = p["jet_roof_t"]                 # 1.50
    z_lid_top = z_plen_top + t_roof          # 8.25

    ox0 = p["jet_outlet_slot_x0"]            # 46.0
    ox1 = p["jet_outlet_slot_x1"]            # 48.5
    ym = p["jet_outlet_y_margin"]            # 2.0
    y_mid = ly / 2.0                         # 22.5
    x_mid = lx / 2.0                         # 22.5

    # 1. Copper base + 0.75 mm impingement cavity perimeter wall (z=0..3.75)
    base_block = make_flange_slab(p, 0.0, z_cav_top, with_holes=True)
    # Impingement cavity + continuous spent-flow exit slot into outlet collector
    cav_pocket = make_box_xyz(0.0, lx, 0.0, ly, z_base, z_cav_top + 0.1)
    exit_slot = make_box_xyz(lx - 0.1, ox1, ym, ly - ym, z_base, z_cav_top + 0.1)
    base_copper = base_block.cut(cav_pocket).cut(exit_slot)

    # 2. Jet orifice plate (z=3.75..4.75) with 22x22 = 484 circular nozzles (d=0.30 mm)
    nx, ny = p["jet_nx"], p["jet_ny"]
    sx = lx / nx
    sy = ly / ny
    r_noz = p["jet_d"] / 2.0

    nozzle_pts = [
        ((i + 0.5) * sx, (j + 0.5) * sy)
        for i in range(nx)
        for j in range(ny)
    ]
    assert len(nozzle_pts) == 484

    orif_slab = make_flange_slab(p, z_cav_top, t_orif, with_holes=True)
    # Outlet collector pass-through slot in orifice plate (x in [46.0, 48.5], y in [2, 43])
    orif_out_slot = make_box_xyz(ox0, ox1, ym, ly - ym, z_cav_top - 0.1, z_orif_top + 0.1)
    orif_slab = orif_slab.cut(orif_out_slot)

    # Cut all 484 circular nozzles in one compound boolean for speed and watertightness
    noz_cyls = (
        cq.Workplane("XY")
        .workplane(offset=z_cav_top - 0.2)
        .pushPoints(nozzle_pts)
        .circle(r_noz)
        .extrude(t_orif + 0.4)
    )
    orifice_plate = orif_slab.cut(noz_cyls)

    # 3. Top manifold lid (z=4.75..8.25): encloses 2.00 mm inlet plenum + 1.50 mm roof
    #    with central top inlet port and +X side outlet port
    lid_block = make_flange_slab(p, z_orif_top, h_plen + t_roof, with_holes=True)
    plenum_pocket = make_box_xyz(0.0, lx, 0.0, ly, z_orif_top - 0.1, z_plen_top)
    lid_out_collector = make_box_xyz(ox0, ox1, ym, ly - ym, z_orif_top - 0.1, z_plen_top)
    lid = lid_block.cut(plenum_pocket).cut(lid_out_collector)

    # Central top inlet port (z=8.25..15.25)
    in_port = make_barb_port_z(x_mid, y_mid, z_lid_top - 0.05, p["jet_inlet_h"] + 0.05, p["jet_inlet_od"], p["jet_inlet_id"])
    lid = lid.union(in_port)
    in_bore = (
        cq.Workplane("XY")
        .workplane(offset=z_plen_top - 0.2)
        .center(x_mid, y_mid)
        .circle(p["jet_inlet_id"] / 2.0)
        .extrude(t_roof + p["jet_inlet_h"] + 0.5)
    )
    lid = lid.cut(in_bore)

    # Side outlet port on +X face (x=50..57, y=22.5, z=6.25)
    # Note: z_port = 6.25 keeps the OD=5.6 (z in [3.45, 9.05])? Wait: z_orif_top=4.75, z_lid_top=8.25 (height 3.5 mm).
    # So we add a clean rectangular outlet boss on +X (x in [49.0, 51.0], y in [18.5, 26.5], z in [4.75, 8.25])
    # and keep the side port OD=3.4 mm (ID=2.2 mm) or center at z=6.5 with boss z in [4.75, 8.25] -> better:
    # center side port at z=6.50, OD=3.4 mm -> wait, let's check clearance: 6.5 - 1.7 = 4.80 > 4.75, 6.5 + 1.7 = 8.20 < 8.25!
    # Even better: give the lid a clean outlet boss spanning z in [3.75..8.25] or keep OD=3.4, ID=2.0 mm!
    # Wait: 2.0 mm ID is small for 4 L/min; a clean rectangular-to-round side port boss on +X spanning z in [4.75, 8.25]
    # with a 3.4 mm OD barb OR a top-side outlet port at (x=47.25, y=22.5, z=8.25..14.25) OR a side barb at z=6.5 with
    # a small raised boss (z in [4.75, 8.75]) and OD=4.8, ID=2.8 mm!
    # Let's check z=6.5 with OD=4.8 -> z spans [4.1, 8.9], which overlaps orifice plate (z=3.75..4.75) by 0.65 mm if flush.
    # Instead, center side port at z = 6.50 mm with OD = 3.4 mm? No, center at z = 6.75 mm with a small vertical boss
    # on the lid (+X side, x in [48.5, 50.0], y in [19.0, 26.0], z in [4.75, 9.25]) and side barb centered at z = 6.95 mm,
    # OD = 4.4 mm (z in [4.75, 9.15]), ID = 2.6 mm! Then it never touches the orifice plate (z <= 4.75) and stays strictly
    # part of the lid body! Let's check the bore: z in [5.65, 8.25] intersects the outlet collector (z in [4.75, 6.75])
    # over z in [5.65, 6.75] (1.1 mm height) — if we raise the local outlet collector roof to z=7.8 inside the boss,
    # the full 2.6 mm circular bore connects cleanly!
    z_side_port = 7.45
    side_od = 4.4
    side_id = 2.6
    x_outer = lx + p["flange_margin"]  # 50.0
    out_boss = make_box_xyz(ox1 - 0.5, x_outer, y_mid - 3.5, y_mid + 3.5, z_orif_top, z_side_port + side_od / 2.0 + 0.5)
    lid = lid.union(out_boss)
    side_port = make_barb_port_x(x_outer - 0.05, y_mid, z_side_port, p["jet_outlet_port_len"] + 0.05, side_od, side_id)
    lid = lid.union(side_port)
    side_bore = (
        cq.Workplane("YZ", origin=(ox0 + 0.5, y_mid, z_side_port))
        .circle(side_id / 2.0)
        .extrude((x_outer - ox0) + p["jet_outlet_port_len"] + 0.5)
    )
    # Also extend outlet collector cavity vertically at the port region so bore opens cleanly
    out_pocket_ext = make_box_xyz(ox0, ox1, y_mid - 2.0, y_mid + 2.0, z_orif_top - 0.1, z_side_port + side_id / 2.0)
    lid = lid.cut(out_pocket_ext).cut(side_bore)

    # 4. Wetted internal fluid volume (impingement cavity + 484 jet columns + inlet plenum + outlet collector)
    cav_fl = make_box_xyz(0.0, lx, 0.0, ly, z_base, z_cav_top).val()
    exit_fl = make_box_xyz(lx - 0.05, ox1, ym, ly - ym, z_base, z_cav_top).val()
    plen_fl = make_box_xyz(0.0, lx, 0.0, ly, z_orif_top, z_plen_top).val()
    out_col_fl = make_box_xyz(ox0, ox1, ym, ly - ym, z_cav_top - 0.05, z_plen_top).val()
    noz_fl = (
        cq.Workplane("XY")
        .workplane(offset=z_cav_top - 0.02)
        .pushPoints(nozzle_pts)
        .circle(r_noz)
        .extrude(t_orif + 0.04)
    )
    fluid = cq.Workplane(obj=cq.Compound.makeCompound([cav_fl, exit_fl, plen_fl, out_col_fl])).union(noz_fl)

    die, pcb = build_die_and_substrate(p)

    return {
        "base_copper": base_copper,
        "orifice_plate": orifice_plate,
        "lid_manifold": lid,
        "die_silicon": die,
        "substrate_pcb": pcb,
        "fluid": fluid,
    }


def make_jet_array_cutaways(parts: Dict[str, cq.Workplane], p: dict) -> Dict[str, cq.Workplane]:
    """
    Stepped architectural cutaway aligned to mid-plane y = 22.5 mm:
      - base_copper, die_silicon, substrate_pcb: clean half-section keeping y >= 22.5 mm
      - orifice_plate & fluid: sliced at y = 23.5227 mm (exact centerline of nozzle row j=11)
        so all 22 nozzles in that row are bisected in cross-section, exposing the 0.30 mm throats
        discharging into the 0.75 mm impingement gap!
      - lid_manifold: sliced at y = 22.5 mm (bisecting the central top inlet port and +X side
        outlet port), PLUS a front-left quadrant cutout (x < 17.0, y < 34.0) exposing ~40+ full
        circular nozzles on the orifice plate from an isometric camera view.
    """
    y_mid = p["core_wid_y"] / 2.0  # 22.5 mm
    sy = p["core_wid_y"] / p["jet_ny"]
    y_noz_row = 11.5 * sy  # 23.522727 mm (exact centerline of row j=11)

    cut_mid = make_box_xyz(-20.0, 80.0, -20.0, y_mid, -10.0, 30.0)
    cut_orif = make_box_xyz(-20.0, 80.0, -20.0, y_noz_row, -10.0, 30.0)
    # Quadrant cutaway on lid roof + plenum wall to reveal the 22x22 nozzle grid
    lid_quad = make_box_xyz(-10.0, 17.5, y_mid - 0.1, 34.5, p["base_thick"] + p["jet_standoff_hj"] + p["jet_orifice_t"] - 0.1, 30.0)

    return {
        "base_copper": parts["base_copper"].cut(cut_mid),
        "orifice_plate": parts["orifice_plate"].cut(cut_orif),
        "lid_manifold": parts["lid_manifold"].cut(cut_mid).cut(lid_quad),
        "die_silicon": parts["die_silicon"].cut(cut_mid),
        "substrate_pcb": parts["substrate_pcb"].cut(cut_mid),
        "fluid": parts["fluid"].cut(cut_orif),
    }


# =============================================================================
# Verification & Export Utilities
# =============================================================================
def check_solid_validity(wp: cq.Workplane) -> dict:
    solids = wp.solids().vals()
    valid_flags = [BRepCheck_Analyzer(s.wrapped).IsValid() for s in solids]
    bb = wp.val().BoundingBox()
    vol = sum(s.Volume() for s in solids)
    return {
        "solid_count": len(solids),
        "all_valid": all(valid_flags) and len(solids) >= 1,
        "volume_mm3": round(vol, 4),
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
    """Count triangles and verify closed/manifold edge pairing on a binary STL."""
    with open(stl_path, "rb") as f:
        header = f.read(80)
        tri_count = struct.unpack("<I", f.read(4))[0]
        raw = f.read()
    expected = tri_count * 50
    if len(raw) != expected:
        return {"triangle_count": tri_count, "watertight_stl": False, "note": "unexpected binary STL size"}

    dt = np.dtype([("normal", "<f4", (3,)), ("v", "<f4", (3, 3)), ("attr", "<u2")])
    arr = np.frombuffer(raw, dtype=dt)
    # Quantize vertices to 1e-4 mm (0.1 um) for edge-manifold check
    verts = np.round(arr["v"] * 1e4).astype(np.int64)  # (N, 3, 3)
    v0, v1, v2 = verts[:, 0], verts[:, 1], verts[:, 2]

    # Build undirected edge keys (canonical min/max vertex tuple)
    edges = np.concatenate([
        np.stack([v0, v1], axis=1),
        np.stack([v1, v2], axis=1),
        np.stack([v2, v0], axis=1),
    ], axis=0)  # (3N, 2, 3)

    # Sort each edge's two endpoints lexicographically
    swap = (
        (edges[:, 0, 0] > edges[:, 1, 0])
        | ((edges[:, 0, 0] == edges[:, 1, 0]) & (edges[:, 0, 1] > edges[:, 1, 1]))
        | ((edges[:, 0, 0] == edges[:, 1, 0]) & (edges[:, 0, 1] == edges[:, 1, 1]) & (edges[:, 0, 2] > edges[:, 1, 2]))
    )
    e_sorted = edges.copy()
    e_sorted[swap, 0] = edges[swap, 1]
    e_sorted[swap, 1] = edges[swap, 0]
    flat = e_sorted.reshape(-1, 6)
    _, counts = np.unique(flat, axis=0, return_counts=True)
    non_manifold_edges = int(np.sum(counts != 2))
    return {
        "triangle_count": int(tri_count),
        "watertight_stl": non_manifold_edges == 0 and tri_count > 0,
        "non_manifold_edges": non_manifold_edges,
    }


def export_part_files(
    wp: cq.Workplane,
    base_name: str,
    out_dir: Path,
    color_rgba: Tuple[float, float, float, float],
    p: dict,
    export_step: bool = True,
) -> dict:
    info = check_solid_validity(wp)
    files = {}

    if export_step:
        step_path = out_dir / f"{base_name}.step"
        cq.exporters.export(wp, str(step_path), exportType="STEP")
        files["step"] = str(step_path)

    stl_path = out_dir / f"{base_name}.stl"
    cq.exporters.export(
        wp,
        str(stl_path),
        exportType="STL",
        tolerance=p["stl_tol"],
        angularTolerance=p["stl_ang_tol"],
    )
    files["stl"] = str(stl_path)
    stl_stats = inspect_binary_stl(stl_path)
    info.update(stl_stats)

    glb_path = out_dir / f"{base_name}.glb"
    asm = cq.Assembly()
    asm.add(wp, name=base_name, color=cq.Color(*color_rgba))
    asm.export(str(glb_path), tolerance=p["glb_tol"], angularTolerance=p["glb_ang_tol"])
    files["glb"] = str(glb_path)

    info["files"] = files
    return info


def export_assembly(
    parts_dict: Dict[str, cq.Workplane],
    colors: Dict[str, Tuple[float, float, float, float]],
    base_name: str,
    out_dir: Path,
    p: dict,
    include_fluid: bool = False,
) -> Dict[str, str]:
    asm = cq.Assembly(name=base_name)
    for key, wp in parts_dict.items():
        if key == "fluid" and not include_fluid:
            continue
        asm.add(wp, name=f"{base_name}_{key}", color=cq.Color(*colors[key]))
    step_path = out_dir / f"{base_name}.step"
    glb_path = out_dir / f"{base_name}.glb"
    asm.export(str(step_path))
    asm.export(str(glb_path), tolerance=p["glb_tol"], angularTolerance=p["glb_ang_tol"])
    return {"step": str(step_path), "glb": str(glb_path)}


# =============================================================================
# Main
# =============================================================================
def main() -> None:
    parser = argparse.ArgumentParser(description="Build Study #14 cold plate CAD assemblies & cutaways.")
    parser.add_argument(
        "--out-dir",
        type=str,
        default="./cad",
        help="Output directory for STEP, STL, GLB, and cad_manifest.json",
    )
    args = parser.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    p = PARAMS

    # Material PBR-hint colors (RGBA 0..1)
    colors_mc = {
        "base_copper": (0.85, 0.45, 0.25, 1.0),
        "lid_copper": (0.78, 0.40, 0.22, 1.0),
        "die_silicon": (0.20, 0.22, 0.28, 1.0),
        "substrate_pcb": (0.08, 0.24, 0.14, 1.0),
        "fluid": (0.12, 0.55, 0.95, 0.45),
    }
    colors_jet = {
        "base_copper": (0.85, 0.45, 0.25, 1.0),
        "orifice_plate": (0.76, 0.72, 0.58, 1.0),
        "lid_manifold": (0.74, 0.38, 0.21, 1.0),
        "die_silicon": (0.20, 0.22, 0.28, 1.0),
        "substrate_pcb": (0.08, 0.24, 0.14, 1.0),
        "fluid": (0.12, 0.55, 0.95, 0.45),
    }

    mat_map = {
        "base_copper": "copper_machined_etp",
        "lid_copper": "copper_brushed_lid",
        "lid_manifold": "copper_brushed_lid",
        "orifice_plate": "brass_or_stainless_orifice_plate",
        "die_silicon": "silicon_polished_die",
        "substrate_pcb": "pcb_substrate_matte_dark_green",
        "fluid": "water_coolant_translucent",
    }

    print("[1/4] Building Parallel Rectangular Microchannel Cold Plate...")
    mc_full = build_microchannel_parts(p)
    mc_cut = make_microchannel_cutaways(mc_full, p)

    print("[2/4] Building Confined-Submerged Jet-Impingement Array Cold Plate...")
    jet_full = build_jet_array_parts(p)
    jet_cut = make_jet_array_cutaways(jet_full, p)

    print("[3/4] Exporting full assemblies (STEP + GLB)...")
    mc_asm_files = export_assembly(mc_full, colors_mc, "microchannel_assembly", out_dir, p, include_fluid=False)
    jet_asm_files = export_assembly(jet_full, colors_jet, "jet_array_assembly", out_dir, p, include_fluid=False)
    mc_cut_asm_files = export_assembly(mc_cut, colors_mc, "microchannel_cutaway_assembly", out_dir, p, include_fluid=False)
    jet_cut_asm_files = export_assembly(jet_cut, colors_jet, "jet_array_cutaway_assembly", out_dir, p, include_fluid=False)

    print("[4/4] Exporting separate-body cutaway parts (STEP + STL + GLB) and verifying...")
    mc_cut_exports = {}
    mc_name_map = {
        "base_copper": "microchannel_base_copper_cutaway",
        "lid_copper": "microchannel_lid_cutaway",
        "die_silicon": "microchannel_die_silicon_cutaway",
        "substrate_pcb": "microchannel_substrate_pcb_cutaway",
        "fluid": "microchannel_fluid_cutaway",
    }
    for key, wp in mc_cut.items():
        bname = mc_name_map[key]
        res = export_part_files(wp, bname, out_dir, colors_mc[key], p, export_step=True)
        res["material"] = mat_map[key]
        mc_cut_exports[bname] = res
        print(f"  {bname}: valid={res['all_valid']}, tris={res['triangle_count']}, watertight_stl={res['watertight_stl']}")

    jet_cut_exports = {}
    jet_name_map = {
        "base_copper": "jet_array_base_copper_cutaway",
        "orifice_plate": "jet_array_orifice_plate_cutaway",
        "lid_manifold": "jet_array_lid_cutaway",
        "die_silicon": "jet_array_die_silicon_cutaway",
        "substrate_pcb": "jet_array_substrate_pcb_cutaway",
        "fluid": "jet_array_fluid_cutaway",
    }
    for key, wp in jet_cut.items():
        bname = jet_name_map[key]
        res = export_part_files(wp, bname, out_dir, colors_jet[key], p, export_step=True)
        res["material"] = mat_map[key]
        jet_cut_exports[bname] = res
        print(f"  {bname}: valid={res['all_valid']}, tris={res['triangle_count']}, watertight_stl={res['watertight_stl']}")

    # Derived hydraulic/geometric verification metrics
    w = p["mc_chan_w"]
    h = p["mc_chan_h"]
    dh_mc = 2.0 * w * h / (w + h)
    s_jet = p["core_len_x"] / p["jet_nx"]
    d_jet = p["jet_d"]
    hj_jet = p["jet_standoff_hj"]
    n_jets = p["jet_nx"] * p["jet_ny"]
    open_area_ratio = (n_jets * math.pi * (d_jet / 2.0) ** 2) / (p["core_len_x"] * p["core_wid_y"])

    # Full-assembly BRep validity summary
    mc_full_checks = {k: check_solid_validity(v) for k, v in mc_full.items()}
    jet_full_checks = {k: check_solid_validity(v) for k, v in jet_full.items()}

    manifest = {
        "study": "datacenter-coldplate-jet-vs-microchannel",
        "generator": "CadQuery 2.8.0 (OpenCascade)",
        "script": str(Path(__file__).resolve()),
        "units": "mm",
        "coordinate_system": {
            "active_wetted_footprint_mm": {"x": [0.0, 45.0], "y": [0.0, 45.0]},
            "copper_base_z_mm": [0.0, 3.0],
            "silicon_die_mm": {
                "size": [28.3, 28.3, 1.0],
                "center_xy": [22.5, 22.5],
                "x": [8.35, 36.65],
                "y": [8.35, 36.65],
                "z": [-1.0, 0.0],
            },
            "substrate_pcb_z_mm": [-2.6, -1.0],
            "stl_orientation": "Z-up, raw millimeters (import in Blender with scale=0.001 for meters or 1.0 for mm)",
            "glb_orientation": "Standard glTF Y-up in millimeter numeric coordinates (OCCT RWGltf_CafWriter rotates -90 deg X; Blender glTF importer automatically restores Z-up)",
        },
        "tessellation": {
            "linear_deflection_mm": p["stl_tol"],
            "angular_deflection_rad": p["stl_ang_tol"],
        },
        "verification": {
            "microchannel": {
                "channel_count": p["mc_n_channels"],
                "pitch_mm": round(p["mc_chan_w"] + p["mc_fin_t"], 6),
                "channel_width_mm": w,
                "fin_thickness_mm": p["mc_fin_t"],
                "channel_height_mm": h,
                "channel_length_mm": p["core_len_x"],
                "D_h_mm": round(dh_mc, 6),
                "aspect_ratio_gamma": round(w / h, 6),
                "total_flow_area_mm2": round(p["mc_n_channels"] * w * h, 4),
                "all_full_solids_valid": all(v["all_valid"] for v in mc_full_checks.values()),
                "all_cutaway_solids_valid": all(v["all_valid"] for v in mc_cut_exports.values()),
                "all_cutaway_stls_watertight": all(v["watertight_stl"] for v in mc_cut_exports.values()),
            },
            "jet_array": {
                "nozzle_grid": [p["jet_nx"], p["jet_ny"]],
                "nozzle_count": n_jets,
                "nozzle_diameter_d_mm": d_jet,
                "pitch_S_mm": round(s_jet, 6),
                "S_over_d": round(s_jet / d_jet, 6),
                "standoff_H_j_mm": hj_jet,
                "H_j_over_d": round(hj_jet / d_jet, 6),
                "orifice_plate_thickness_mm": p["jet_orifice_t"],
                "inlet_plenum_height_mm": p["jet_plenum_h"],
                "open_area_ratio": round(open_area_ratio, 6),
                "cutaway_orifice_slice_y_mm": round(11.5 * s_jet, 6),
                "all_full_solids_valid": all(v["all_valid"] for v in jet_full_checks.values()),
                "all_cutaway_solids_valid": all(v["all_valid"] for v in jet_cut_exports.values()),
                "all_cutaway_stls_watertight": all(v["watertight_stl"] for v in jet_cut_exports.values()),
            },
        },
        "assemblies": {
            "microchannel_assembly": {
                "files": mc_asm_files,
                "parts_full_check": mc_full_checks,
            },
            "jet_array_assembly": {
                "files": jet_asm_files,
                "parts_full_check": jet_full_checks,
            },
            "microchannel_cutaway_assembly": {
                "files": mc_cut_asm_files,
            },
            "jet_array_cutaway_assembly": {
                "files": jet_cut_asm_files,
            },
        },
        "cutaway_parts": {
            "microchannel": mc_cut_exports,
            "jet_array": jet_cut_exports,
        },
        "build_time_s": round(time.time() - t0, 2),
    }

    manifest_path = out_dir / "cad_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print(f"Done in {manifest['build_time_s']} s. Manifest: {manifest_path}")


if __name__ == "__main__":
    main()
