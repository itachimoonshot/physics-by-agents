#!/usr/bin/env python3
"""
Parametric 3D CAD builder for the Ohmframe Toroidal Field-Ring Spacecraft Testbed
(warp-natario-metric-concept engineering concept vehicle).

Units: meters (1:1 aligned to Abaqus C3D8I structural FEA and ADM 3+1 Natario solver).
Coordinate Frame:
  X : longitudinal flight axis (+X forward bow, -X aft); main torus center at X = 0.0 m
  Y-Z : radial plane of the toroidal ring, centered at (Y = 0, Z = 0)

Exports 8 separate watertight parts as both STEP (.step) and binary STL (.stl),
runs BRepCheck_Analyzer, bounding-box/volume checks, and binary STL watertightness
audits, and writes cad_manifest.json.
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import time
from collections import Counter
from pathlib import Path
from typing import Any

import cadquery as cq
from OCP.Bnd import Bnd_Box
from OCP.BRepBndLib import BRepBndLib
from OCP.BRepCheck import BRepCheck_Analyzer


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def rotate_around_x(wp: cq.Workplane, angle_deg: float) -> cq.Workplane:
    return wp.rotate((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), angle_deg)


def make_tube_between(p0: tuple[float, float, float],
                      p1: tuple[float, float, float],
                      radius: float) -> cq.Solid:
    """Create a watertight cylindrical solid from p0 to p1."""
    v0 = cq.Vector(*p0)
    v1 = cq.Vector(*p1)
    dv = v1 - v0
    length = dv.Length
    direction = dv.normalized()
    plane = cq.Plane(origin=v0, normal=direction)
    return cq.Workplane(plane).circle(radius).extrude(length).val()


def make_revolved_profile(points_xr: list[tuple[float, float]],
                          angle_deg: float = 360.0) -> cq.Workplane:
    """Revolve a closed 2D profile in (X, r) around the global X axis."""
    wp = cq.Workplane("XY").polyline(points_xr).close()
    return wp.revolve(angle_deg, (0.0, 0.0, 0.0), (1.0, 0.0, 0.0))


def check_brep_valid(shape: cq.Shape) -> bool:
    analyzer = BRepCheck_Analyzer(shape.wrapped)
    return bool(analyzer.IsValid())


def audit_binary_stl(stl_path: Path) -> dict[str, Any]:
    """Verify binary STL watertightness, manifoldness, triangle count, and signed volume."""
    data = stl_path.read_bytes()
    if len(data) < 84:
        raise ValueError(f"STL file too short: {stl_path}")

    tri_count = struct.unpack_from("<I", data, 80)[0]
    expected_size = 84 + 50 * tri_count
    if len(data) != expected_size:
        raise ValueError(
            f"Binary STL size mismatch for {stl_path}: got {len(data)}, expected {expected_size}"
        )

    undirected_edges: Counter[tuple[tuple[int, int, int], tuple[int, int, int]]] = Counter()
    directed_edges: Counter[tuple[tuple[int, int, int], tuple[int, int, int]]] = Counter()
    signed_vol_6 = 0.0
    degenerate_tris = 0

    scale = 1_000_000.0  # 1 micron quantization in meter coordinates
    offset = 84
    unpack_tri = struct.Struct("<12fH").unpack_from

    for _ in range(tri_count):
        _, _, _, x0, y0, z0, x1, y1, z1, x2, y2, z2, _ = unpack_tri(data, offset)
        offset += 50

        # Signed volume * 6 = v0 . (v1 x v2)
        cx = y1 * z2 - z1 * y2
        cy = z1 * x2 - x1 * z2
        cz = x1 * y2 - y1 * x2
        signed_vol_6 += x0 * cx + y0 * cy + z0 * cz

        k0 = (round(x0 * scale), round(y0 * scale), round(z0 * scale))
        k1 = (round(x1 * scale), round(y1 * scale), round(z1 * scale))
        k2 = (round(x2 * scale), round(y2 * scale), round(z2 * scale))

        if k0 == k1 or k1 == k2 or k2 == k0:
            degenerate_tris += 1
            continue

        for a, b in ((k0, k1), (k1, k2), (k2, k0)):
            directed_edges[(a, b)] += 1
            e = (a, b) if a < b else (b, a)
            undirected_edges[e] += 1

    boundary_edges = sum(1 for c in undirected_edges.values() if c == 1)
    non_manifold_edges = sum(1 for c in undirected_edges.values() if c > 2)
    orientation_mismatches = sum(
        1 for (a, b), c in directed_edges.items() if directed_edges.get((b, a), 0) != c
    )

    stl_volume = signed_vol_6 / 6.0
    watertight = (
        tri_count > 0
        and boundary_edges == 0
        and non_manifold_edges == 0
        and orientation_mismatches == 0
        and stl_volume > 0.0
    )

    return {
        "triangle_count": tri_count,
        "boundary_edges": boundary_edges,
        "non_manifold_edges": non_manifold_edges,
        "orientation_mismatches": orientation_mismatches,
        "degenerate_triangles": degenerate_tris,
        "stl_volume_m3": round(stl_volume, 6),
        "watertight": watertight,
    }


def bbox_dict(shape: cq.Shape) -> dict[str, list[float]]:
    box = Bnd_Box()
    BRepBndLib.AddOptimal_s(shape.wrapped, box, False, False)
    xmin, ymin, zmin, xmax, ymax, zmax = box.Get()
    return {
        "min_m": [round(xmin, 6), round(ymin, 6), round(zmin, 6)],
        "max_m": [round(xmax, 6), round(ymax, 6), round(zmax, 6)],
        "size_m": [round(xmax - xmin, 6), round(ymax - ymin, 6), round(zmax - zmin, 6)],
    }


# ---------------------------------------------------------------------------
# Part 1 & Part 2: Torus Structural Jacket (Full & 90-deg Cutaway)
# ---------------------------------------------------------------------------

def build_torus_structural_jacket() -> tuple[cq.Workplane, cq.Workplane]:
    """
    Build:
      1) torus_structural_jacket:
         - Base containment ring: R_in = 8.60 m, R_out = 10.40 m, X in [-2.20, +2.20] m,
           0.25 m chamfer on leading/trailing outer edges.
         - 12 external radial bolted stiffening rib collars every 30 deg
           (R = 10.40..10.75 m, axial width 4.10 m, tangential thickness 0.28 m).
         - 6 outer cryostat instrumentation bosses at mid-bays (15, 75, 135, 195, 255, 315 deg).
      2) torus_structural_jacket_cutaway:
         - Identical jacket hollowed around internal coil cavity
           (R = 8.82..10.18 m, X in [-1.95, +1.95] m; 0.22 m radial wall thickness),
           with upper-front 90-deg quadrant (Y >= 0, Z >= 0) cleanly cut away.
    """
    r_in = 8.60
    r_out = 10.40
    half_x = 2.20
    ch = 0.25

    # Main revolved structural ring (exact X=[-2.20, 2.20], R_in=8.60, R_out=10.40)
    ring_profile = [
        (-half_x, r_in),
        (half_x, r_in),
        (half_x, r_out - ch),
        (half_x - ch, r_out),
        (-half_x + ch, r_out),
        (-half_x, r_out - ch),
    ]
    jacket = make_revolved_profile(ring_profile)

    # Single stiffening rib collar along +Y (theta = 0 deg), embedded from r=10.22 to 10.75 m
    # Axial width 4.10 m (X in [-2.05, +2.05] m), tangential thickness 0.28 m (Z in [-0.14, +0.14])
    rib_profile = [
        (-2.05, 10.22),
        (2.05, 10.22),
        (2.05, 10.58),
        (1.88, 10.75),
        (-1.88, 10.75),
        (-2.05, 10.58),
    ]
    base_rib = (
        cq.Workplane("XY")
        .polyline(rib_profile)
        .close()
        .extrude(0.14, both=True)
    )
    # Add bolted flange cap blocks on the outer face of each rib
    bolt_flange = (
        cq.Workplane("XY")
        .box(0.46, 0.24, 0.42)
        .translate((0.0, 10.56, 0.0))
    )
    rib_unit = base_rib.union(bolt_flange)

    for k in range(12):
        angle = k * 30.0
        jacket = jacket.union(rotate_around_x(rib_unit, angle))

    # 6 outer cryostat instrumentation bosses at mid-bays (15, 75, 135, 195, 255, 315 deg)
    boss_plane = cq.Plane(origin=(0.0, 10.24, 0.0), normal=(0.0, 1.0, 0.0))
    boss_cyl = cq.Workplane(boss_plane).circle(0.32).extrude(0.36)
    boss_cap = cq.Workplane(
        cq.Plane(origin=(0.0, 10.54, 0.0), normal=(0.0, 1.0, 0.0))
    ).circle(0.38).extrude(0.08)
    boss_unit = boss_cyl.union(boss_cap)

    for k in range(6):
        angle = 15.0 + k * 60.0
        jacket = jacket.union(rotate_around_x(boss_unit, angle))

    # Hollow internal coil cavity: R = 8.82..10.18 m, X in [-1.95, +1.95] m
    cavity_profile = [
        (-1.95, 8.82),
        (1.95, 8.82),
        (1.95, 10.18),
        (-1.95, 10.18),
    ]
    cavity = make_revolved_profile(cavity_profile)

    # Upper-front 90-deg quadrant cutout: Y >= 0, Z >= 0
    quad_cutter = (
        cq.Workplane("XY")
        .box(6.0, 12.0, 12.0, centered=(True, False, False))
    )

    jacket_cutaway = jacket.cut(cavity).cut(quad_cutter)
    return jacket, jacket_cutaway


# ---------------------------------------------------------------------------
# Part 3: Torus REBCO Superconducting Pancake Coils + LHe Manifold Pipes
# ---------------------------------------------------------------------------

def build_torus_rebco_coils() -> cq.Workplane:
    """
    6 discrete coaxial REBCO superconducting pancake magnet coils
    spanning X in [-1.80, +1.80] m, R = 8.88..10.12 m, with 0.192 m axial gaps
    plus 4 circumferential liquid-helium transfer manifold pipes (OD = 0.18 m)
    hugging the inner coil wall (R_center = 8.92 m, R = 8.83..9.01 m).
    """
    n_coils = 6
    x_span = 3.60
    t_coil = 0.44
    gap = (x_span - n_coils * t_coil) / (n_coils - 1)  # 0.192 m
    r_in = 8.88
    r_out = 10.12
    ch = 0.03

    solids: list[cq.Shape] = []
    for i in range(n_coils):
        x0 = -1.80 + i * (t_coil + gap)
        x1 = x0 + t_coil
        profile = [
            (x0 + ch, r_in),
            (x1 - ch, r_in),
            (x1, r_in + ch),
            (x1, r_out - ch),
            (x1 - ch, r_out),
            (x0 + ch, r_out),
            (x0, r_out - ch),
            (x0, r_in + ch),
        ]
        coil = make_revolved_profile(profile).val()
        solids.append(coil)

    # 4 circumferential LHe transfer manifold pipes (diameter 0.18 m -> radius 0.09 m)
    # seated in 4 inter-coil gaps at R_center = 8.92 m (R = 8.83..9.01 m, clears cavity R=8.82)
    pipe_radius = 0.09
    pipe_r_center = 8.92
    gap_centers = [
        -1.80 + (i + 1) * t_coil + (i + 0.5) * gap for i in (0, 1, 3, 4)
    ]
    for xc in gap_centers:
        pipe = (
            cq.Workplane("XY")
            .center(xc, pipe_r_center)
            .circle(pipe_radius)
            .revolve(360.0, (-xc, -pipe_r_center, 0.0), (1.0 - xc, -pipe_r_center, 0.0))
            .val()
        )
        solids.append(pipe)

    return cq.Workplane(obj=cq.Compound.makeCompound(solids))


# ---------------------------------------------------------------------------
# Part 4: 6 Radial Ti-6Al-4V Cryogenic Suspension Struts
# ---------------------------------------------------------------------------

def build_radial_cryo_struts() -> cq.Workplane:
    """
    6 radial Ti-6Al-4V cryogenic suspension struts at theta = 0, 60, 120, 180, 240, 300 deg
    in the Y-Z plane, spanning r = 3.20 m to r = 8.60 m.
    Includes 0.45 x 0.45 m chamfered beam, inner bolted clevis mount (r = 3.20..3.75 m),
    and corrugated metallic bellows / sliding radial flexure collar (r = 7.75..8.60 m).
    """
    # Build single strut along +Y from Y = 3.20 m to Y = 8.60 m
    s = 0.225  # half of 0.45 m
    c = 0.05   # corner chamfer
    beam_pts = [
        (-s + c, -s), (s - c, -s),
        (s, -s + c), (s, s - c),
        (s - c, s), (-s + c, s),
        (-s, s - c), (-s, -s + c),
    ]
    plane_base = cq.Plane(origin=(0.0, 3.20, 0.0), normal=(0.0, 1.0, 0.0))
    strut = cq.Workplane(plane_base).polyline(beam_pts).close().extrude(8.60 - 3.20)

    # Inner bolted clevis mount (r = 3.20..3.75 m)
    flange_pts = [
        (-0.34, -0.38), (0.34, -0.38),
        (0.38, -0.34), (0.38, 0.34),
        (0.34, 0.38), (-0.34, 0.38),
        (-0.38, 0.34), (-0.38, -0.34),
    ]
    inner_flange = cq.Workplane(plane_base).polyline(flange_pts).close().extrude(0.16)
    clevis_body = (
        cq.Workplane(cq.Plane(origin=(0.0, 3.34, 0.0), normal=(0.0, 1.0, 0.0)))
        .rect(0.60, 0.56)
        .extrude(0.41)
    )
    clevis_pin = (
        cq.Workplane(cq.Plane(origin=(-0.36, 3.55, 0.0), normal=(1.0, 0.0, 0.0)))
        .circle(0.14)
        .extrude(0.72)
    )
    strut = strut.union(inner_flange).union(clevis_body).union(clevis_pin)

    # Outer radial flexure collar & corrugated metallic bellows (r = 7.75..8.60 m)
    # Sliding collar ring at r = 7.75..7.90 m
    collar_ring = (
        cq.Workplane(cq.Plane(origin=(0.0, 7.75, 0.0), normal=(0.0, 1.0, 0.0)))
        .circle(0.36)
        .extrude(0.15)
    )
    strut = strut.union(collar_ring)

    # 6 corrugated bellows convolutions spanning r = 7.88..8.48 m (pitch 0.10 m)
    bellows_pts: list[tuple[float, float]] = [(7.88, 0.20)]
    for k in range(6):
        y0 = 7.88 + k * 0.10
        bellows_pts.append((y0 + 0.02, 0.28))
        bellows_pts.append((y0 + 0.05, 0.355))
        bellows_pts.append((y0 + 0.08, 0.28))
    bellows_pts.append((8.48, 0.20))
    # Revolve bellows profile around +Y axis
    bellows = (
        cq.Workplane("XY")
        .polyline([(r, y) for (y, r) in bellows_pts])
        .close()
        .revolve(360.0, (0.0, 0.0, 0.0), (0.0, 1.0, 0.0))
    )
    strut = strut.union(bellows)

    # Outer torus-interface flange at r = 8.46..8.60 m
    outer_flange = (
        cq.Workplane(cq.Plane(origin=(0.0, 8.46, 0.0), normal=(0.0, 1.0, 0.0)))
        .polyline(flange_pts)
        .close()
        .extrude(0.14)
    )
    strut = strut.union(outer_flange)

    solids = [rotate_around_x(strut, k * 60.0).val() for k in range(6)]
    return cq.Workplane(obj=cq.Compound.makeCompound(solids))


# ---------------------------------------------------------------------------
# Part 5: Payload Minkowski Core
# ---------------------------------------------------------------------------

def build_payload_minkowski_core() -> cq.Workplane:
    """
    Central flat-Minkowski cylindrical habitat & precision interferometer testbed:
      - Main cylinder: R_core = 3.20 m, X in [-6.20, +6.20] m
      - Smoothly faired forward Whipple micrometeoroid nose dome (X = +6.20..+9.20 m,
        rounded R = 1.10 m nose cap)
      - Circumferential hull ring stiffeners every 2.0 m
      - Forward laser-interferometer sensor turret/viewport ring
      - Two lateral docking collars along +/-Y
    """
    # Build axisymmetric hull profile in (X, r) and revolve around X
    # Nose cap: R = 1.10 m centered at X = 8.10 m -> apex at (9.20, 0.0)
    # Shoulder on nose cap at alpha = 52 deg from +X:
    alpha = math.radians(52.0)
    x_sh = 8.10 + 1.10 * math.cos(alpha)  # ~8.777 m
    r_sh = 1.10 * math.sin(alpha)         # ~0.867 m
    # Tangent along nose cap toward apex at shoulder is (-sin(alpha), -cos(alpha)),
    # so coming into shoulder from fairing has tangent (sin(alpha), -cos(alpha)).
    hull_wire = (
        cq.Workplane("XY")
        .moveTo(-6.20, 0.0)
        .lineTo(-6.20, 3.20)
        .lineTo(6.20, 3.20)
        .spline(
            [(6.20, 3.20), (7.55, 2.45), (x_sh, r_sh)],
            tangents=[(1.0, 0.0), (math.sin(alpha), -math.cos(alpha))],
        )
        .radiusArc((9.20, 0.0), 1.10)
        .close()
    )
    core = hull_wire.revolve(360.0, (0.0, 0.0, 0.0), (1.0, 0.0, 0.0))

    # Circumferential hull ring stiffeners every 2.0 m (X = -6, -4, -2, 0, +2, +4, +6 m)
    for x_ring in (-6.0, -4.0, -2.0, 0.0, 2.0, 4.0, 6.0):
        hw = 0.11
        ch = 0.03
        r0 = 3.12
        r1 = 3.32
        prof = [
            (x_ring - hw, r0),
            (x_ring + hw, r0),
            (x_ring + hw, r1 - ch),
            (x_ring + hw - ch, r1),
            (x_ring - hw + ch, r1),
            (x_ring - hw, r1 - ch),
        ]
        core = core.union(make_revolved_profile(prof))

    # Forward laser-interferometer sensor turret / viewport ring at X = +5.20 m
    turret_ring_prof = [
        (4.85, 3.12),
        (5.55, 3.12),
        (5.55, 3.38),
        (5.47, 3.44),
        (4.93, 3.44),
        (4.85, 3.38),
    ]
    core = core.union(make_revolved_profile(turret_ring_prof))

    # Top (+Z) and bottom (-Z) laser-interferometer optical sensor turrets at X = +5.20 m
    for sign_z in (1.0, -1.0):
        t_plane = cq.Plane(origin=(5.20, 0.0, sign_z * 3.10), normal=(0.0, 0.0, sign_z))
        turret = cq.Workplane(t_plane).circle(0.46).extrude(0.55)
        bezel = (
            cq.Workplane(
                cq.Plane(origin=(5.20, 0.0, sign_z * 3.60), normal=(0.0, 0.0, sign_z))
            )
            .circle(0.50)
            .circle(0.34)
            .extrude(0.12)
        )
        core = core.union(turret).union(bezel)

    # Two lateral docking collars along +/-Y at X = +2.80 m
    for sign_y in (1.0, -1.0):
        d_plane = cq.Plane(origin=(2.80, sign_y * 3.05, 0.0), normal=(0.0, sign_y, 0.0))
        collar = cq.Workplane(d_plane).circle(0.76).extrude(0.72)
        flange = (
            cq.Workplane(
                cq.Plane(origin=(2.80, sign_y * 3.70, 0.0), normal=(0.0, sign_y, 0.0))
            )
            .circle(0.84)
            .extrude(0.14)
        )
        recess = (
            cq.Workplane(
                cq.Plane(origin=(2.80, sign_y * 3.55, 0.0), normal=(0.0, sign_y, 0.0))
            )
            .circle(0.56)
            .extrude(0.35)
        )
        core = core.union(collar).union(flange).cut(recess)

    return core


# ---------------------------------------------------------------------------
# Part 6: Aft Cryo & Compact Power Module
# ---------------------------------------------------------------------------

def build_aft_cryo_power_module() -> cq.Workplane:
    """
    Aft cryocooler & compact power core:
      - Tapered structural adapter (R = 3.20 -> 2.40 m, X = -6.20..-7.60 m)
      - Cylindrical power core (R = 2.40 m, X = -7.60..-12.50 m)
      - 4 external cryogenic distribution ducts at 45, 135, 225, 315 deg running forward
        toward the radial strut hub (clear of payload core stiffeners at r = 3.32 m)
      - Ring of 4 aft gimbaled maneuvering thruster bells (X = -12.50..-14.20 m)
    """
    body_profile = [
        (-12.50, 0.0),
        (-6.20, 0.0),
        (-6.20, 3.20),
        (-6.35, 3.20),
        (-7.60, 2.40),
        (-12.25, 2.40),
        (-12.50, 2.15),
    ]
    aft = make_revolved_profile(body_profile)

    # Structural cooling bands on the aft power core
    for x_band in (-8.4, -10.0, -11.6):
        band_prof = [
            (x_band - 0.12, 2.34),
            (x_band + 0.12, 2.34),
            (x_band + 0.12, 2.50),
            (x_band - 0.12, 2.50),
        ]
        aft = aft.union(make_revolved_profile(band_prof))

    # 4 external cryogenic distribution ducts at theta = 45, 135, 225, 315 deg
    # Built as smooth swept pipes in the (X, Y) plane then rotated around X
    duct_r = 0.12
    duct_path = (
        cq.Workplane("XY")
        .moveTo(-11.10, 2.15)
        .lineTo(-11.10, 2.66)
        .lineTo(-7.60, 2.66)
        .lineTo(-6.20, 3.48)
        .lineTo(-0.40, 3.48)
    )
    duct_unit = (
        cq.Workplane(cq.Plane(origin=(-11.10, 2.15, 0.0), normal=(0.0, 1.0, 0.0)))
        .circle(duct_r)
        .sweep(duct_path, transition="round")
    )
    for angle in (45.0, 135.0, 225.0, 315.0):
        aft = aft.union(rotate_around_x(duct_unit, angle))

    # Ring of 4 aft gimbaled maneuvering thruster bells (X = -12.50..-14.20 m)
    # Hollow De Laval bell profile revolved around its local X axis
    bell_profile = [
        (-12.35, 0.0),
        (-12.35, 0.28),
        (-12.60, 0.22),
        (-13.10, 0.44),
        (-13.70, 0.57),
        (-14.20, 0.62),
        (-14.20, 0.56),
        (-13.65, 0.50),
        (-13.05, 0.36),
        (-12.60, 0.15),
        (-12.52, 0.0),
    ]
    bell_unit = make_revolved_profile(bell_profile)

    r_bell = 1.32
    for angle in (45.0, 135.0, 225.0, 315.0):
        rad = math.radians(angle)
        ty = r_bell * math.cos(rad)
        tz = r_bell * math.sin(rad)
        aft = aft.union(bell_unit.translate((0.0, ty, tz)))

    return aft


# ---------------------------------------------------------------------------
# Part 7: Thermal Radiator Wings
# ---------------------------------------------------------------------------

def build_thermal_radiator_wings() -> cq.Workplane:
    """
    Two deployable dark-carbon waste-heat radiator panels extending along +/-Y:
      - X in [-11.80, -6.80] m (5.00 m chord)
      - Y in [+2.50, +11.20] m and [-11.20, -2.50] m (8.70 m span each)
      - Z in [-0.08, +0.08] m with structural spine ribs and coolant header tubes
    """
    x_min, x_max = -11.80, -6.80
    x_mid = 0.5 * (x_min + x_max)
    x_len = x_max - x_min  # 5.00 m

    y_in, y_out = 2.50, 11.20
    y_mid = 0.5 * (y_in + y_out)
    y_len = y_out - y_in  # 8.70 m

    def make_wing(sign_y: float) -> cq.Solid:
        # Main thin radiator panel (Z in [-0.035, +0.035] m)
        wing = (
            cq.Workplane("XY")
            .box(x_len, y_len, 0.07)
            .translate((x_mid, sign_y * y_mid, 0.0))
        )

        # 3 longitudinal structural spine ribs along Y (Z in [-0.08, +0.08] m)
        for x_rib in (-11.71, -9.30, -6.89):
            rib = (
                cq.Workplane("XY")
                .box(0.18, y_len, 0.16)
                .translate((x_rib, sign_y * y_mid, 0.0))
            )
            wing = wing.union(rib)

        # 4 transverse coolant header tubes along X (OD = 0.14 m -> Z in [-0.07, +0.07] m)
        for y_hdr in (2.58, 5.45, 8.32, 11.12):
            tube = make_tube_between(
                (x_min + 0.04, sign_y * y_hdr, 0.0),
                (x_max - 0.04, sign_y * y_hdr, 0.0),
                0.07,
            )
            wing = wing.union(cq.Workplane(obj=tube))

        # Fine longitudinal coolant heat-pipe ribs (6 intermediate pipes)
        for x_pipe in (-11.10, -10.50, -9.90, -8.70, -8.10, -7.50):
            pipe = (
                cq.Workplane("XY")
                .box(0.06, y_len - 0.16, 0.11)
                .translate((x_pipe, sign_y * y_mid, 0.0))
            )
            wing = wing.union(pipe)

        return wing.val()

    solids = [make_wing(1.0), make_wing(-1.0)]
    return cq.Workplane(obj=cq.Compound.makeCompound(solids))


# ---------------------------------------------------------------------------
# Part 8: Secondary Quadrupole Field-Trim Coils
# ---------------------------------------------------------------------------

def build_secondary_trim_coils() -> cq.Workplane:
    """
    Twin forward/aft quadrupole field-trim rings at X = +4.80 m and X = -4.80 m:
      - R_in = 4.60 m, R_out = 5.20 m, axial width = 0.65 m
      - Each supported by 6 slender diagonal struts anchoring back to the payload core (r = 3.20 m)
    """
    r_in = 4.60
    r_out = 5.20
    hw = 0.325  # half of 0.65 m
    ch = 0.06

    def make_trim_assembly(x_center: float) -> cq.Solid:
        prof = [
            (x_center - hw + ch, r_in),
            (x_center + hw - ch, r_in),
            (x_center + hw, r_in + ch),
            (x_center + hw, r_out - ch),
            (x_center + hw - ch, r_out),
            (x_center - hw + ch, r_out),
            (x_center - hw, r_out - ch),
            (x_center - hw, r_in + ch),
        ]
        ring = make_revolved_profile(prof)

        # Anchor struts back toward midship on payload core (r = 3.20 m)
        x_anchor = x_center - math.copysign(1.25, x_center)
        for k in range(6):
            rad = math.radians(k * 60.0)
            cy, cz = math.cos(rad), math.sin(rad)
            p_core = (x_anchor, 3.20 * cy, 3.20 * cz)
            p_ring = (x_center, 4.70 * cy, 4.70 * cz)
            strut = make_tube_between(p_core, p_ring, 0.09)
            ring = ring.union(cq.Workplane(obj=strut))

            # Anchor pad collar at r = 3.20 m
            pad_dir = (0.0, cy, cz)
            pad_plane = cq.Plane(origin=p_core, normal=pad_dir)
            pad = cq.Workplane(pad_plane).circle(0.18).extrude(0.12)
            ring = ring.union(pad)

        return ring.val()

    solids = [make_trim_assembly(4.80), make_trim_assembly(-4.80)]
    return cq.Workplane(obj=cq.Compound.makeCompound(solids))


# ---------------------------------------------------------------------------
# Main Build & Verification Pipeline
# ---------------------------------------------------------------------------

PARTS_SPEC = [
    (
        "torus_structural_jacket",
        "Inconel 718 Cryogenic Containment Ring",
        "Outer structural jacket (R_in=8.60 m, R_out=10.40 m, X=[-2.20, 2.20] m) with 12 rib collars & bosses",
    ),
    (
        "torus_structural_jacket_cutaway",
        "Inconel 718 Cryogenic Containment Ring (Cutaway)",
        "Hollowed jacket (0.22 m wall, cavity R=8.82..10.18 m, X=[-1.95, 1.95] m) with Y>=0, Z>=0 quadrant removed",
    ),
    (
        "torus_rebco_coils",
        "REBCO Superconducting Copper/Tape Coils",
        "6 coaxial pancake magnet coils (R=8.88..10.12 m, X=[-1.80, 1.80] m) + 4 circumferential LHe pipes (OD 0.18 m)",
    ),
    (
        "radial_cryo_struts",
        "Ti-6Al-4V Cryogenic Suspension Struts",
        "6 radial struts at 0..300 deg (r=3.20..8.60 m) with clevis mounts and corrugated radial flexure bellows",
    ),
    (
        "payload_minkowski_core",
        "Al-Li / Whipple Shield Habitat & Interferometer Core",
        "Central core (R=3.20 m, X=[-6.20, 6.20] m), Whipple nose dome (to X=+9.20 m), stiffeners, turrets, docking collars",
    ),
    (
        "aft_cryo_power_module",
        "Titanium/MLI Aft Cryocooler & Compact Power Core",
        "Tapered adapter + aft core (R=2.40 m, X=[-12.50, -6.20] m), 4 cryo ducts, 4 aft gimbaled thruster bells (-14.20 m)",
    ),
    (
        "thermal_radiator_wings",
        "Carbon-Carbon Waste-Heat Radiator Panels",
        "Twin +/-Y radiator wings (X=[-11.80, -6.80] m, |Y|=[2.50, 11.20] m, Z=[-0.08, 0.08] m) with spines & headers",
    ),
    (
        "secondary_trim_coils",
        "NbTi/Inconel Quadrupole Field-Trim Rings",
        "Twin trim rings at X=+/-4.80 m (R=4.60..5.20 m, W=0.65 m) with 6 diagonal struts each to payload core",
    ),
]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build Ohmframe Toroidal Field-Ring Spacecraft Testbed CAD assembly (meters)."
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("."),
        help="Output directory for .step, .stl, and cad_manifest.json",
    )
    parser.add_argument(
        "--linear-deflection",
        type=float,
        default=0.025,
        help="STL linear deflection in meters (default: 0.025 m)",
    )
    parser.add_argument(
        "--angular-deflection-deg",
        type=float,
        default=8.0,
        help="STL angular deflection in degrees (default: 8.0 deg)",
    )
    args = parser.parse_args()

    out_dir: Path = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    ang_rad = math.radians(args.angular_deflection_deg)

    t0 = time.perf_counter()
    print(f"Building Ohmframe Toroidal Field-Ring Spacecraft CAD in: {out_dir}")

    jacket_full, jacket_cutaway = build_torus_structural_jacket()
    built: dict[str, cq.Workplane] = {
        "torus_structural_jacket": jacket_full,
        "torus_structural_jacket_cutaway": jacket_cutaway,
        "torus_rebco_coils": build_torus_rebco_coils(),
        "radial_cryo_struts": build_radial_cryo_struts(),
        "payload_minkowski_core": build_payload_minkowski_core(),
        "aft_cryo_power_module": build_aft_cryo_power_module(),
        "thermal_radiator_wings": build_thermal_radiator_wings(),
        "secondary_trim_coils": build_secondary_trim_coils(),
    }

    manifest_parts: list[dict[str, Any]] = []
    all_brep_valid = True
    all_stl_watertight = True
    total_triangles = 0

    for name, material, description in PARTS_SPEC:
        wp = built[name]
        shape = wp.val()

        step_path = out_dir / f"{name}.step"
        stl_path = out_dir / f"{name}.stl"

        cq.exporters.export(wp, str(step_path), exportType="STEP")
        cq.exporters.export(
            wp,
            str(stl_path),
            exportType="STL",
            tolerance=args.linear_deflection,
            angularTolerance=ang_rad,
            opt={"ascii": False},
        )

        brep_valid = check_brep_valid(shape)
        solids = shape.Solids()
        solids_valid = all(check_brep_valid(s) for s in solids)
        vol = float(shape.Volume())
        bbox = bbox_dict(shape)
        stl_audit = audit_binary_stl(stl_path)

        all_brep_valid = all_brep_valid and brep_valid and solids_valid and (vol > 0.0)
        all_stl_watertight = all_stl_watertight and stl_audit["watertight"]
        total_triangles += stl_audit["triangle_count"]

        part_record = {
            "name": name,
            "material": material,
            "description": description,
            "step_file": step_path.name,
            "stl_file": stl_path.name,
            "solid_count": len(solids),
            "brep_valid": brep_valid and solids_valid,
            "volume_m3": round(vol, 6),
            "bbox": bbox,
            "stl_audit": stl_audit,
        }
        manifest_parts.append(part_record)
        print(
            f"  [OK] {name}: solids={len(solids)}, valid={brep_valid and solids_valid}, "
            f"vol={vol:.3f} m3, tris={stl_audit['triangle_count']}, "
            f"watertight={stl_audit['watertight']}, "
            f"X=[{bbox['min_m'][0]:.3f}, {bbox['max_m'][0]:.3f}]"
        )

    # Registration audit for torus_structural_jacket
    jacket_rec = next(p for p in manifest_parts if p["name"] == "torus_structural_jacket")
    jx_min, jx_max = jacket_rec["bbox"]["min_m"][0], jacket_rec["bbox"]["max_m"][0]
    x_err_mm = max(abs(jx_min - (-2.20)), abs(jx_max - 2.20)) * 1000.0
    # Base ring R_in = 8.60 m, R_out = 10.40 m (outer ribs reach 10.75 m)
    registration_check = {
        "torus_x_span_m": [jx_min, jx_max],
        "torus_x_error_mm": round(x_err_mm, 4),
        "torus_base_r_in_m": 8.60,
        "torus_base_r_out_m": 10.40,
        "torus_rib_r_out_m": 10.75,
        "within_1mm_tolerance": x_err_mm <= 1.0,
    }

    manifest = {
        "project": "warp-natario-metric-concept",
        "assembly": "Ohmframe Toroidal Field-Ring Spacecraft Testbed",
        "cad_engine": f"CadQuery {cq.__version__} (OpenCascade)",
        "units": "meters",
        "coordinate_frame": {
            "X": "longitudinal flight axis (+X forward bow, -X aft), main torus center at X=0.0 m",
            "Y_Z": "radial plane of toroidal ring centered at (Y=0, Z=0)",
            "natario_bubble_radius_m": 10.0,
        },
        "tessellation": {
            "linear_deflection_m": args.linear_deflection,
            "angular_deflection_deg": args.angular_deflection_deg,
            "stl_format": "binary",
        },
        "verification": {
            "part_count": len(manifest_parts),
            "all_valid": all_brep_valid,
            "all_stl_watertight": all_stl_watertight,
            "total_triangles": total_triangles,
            "registration_check": registration_check,
        },
        "parts": manifest_parts,
    }

    manifest_path = out_dir / "cad_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    elapsed = time.perf_counter() - t0
    print(f"\nManifest written: {manifest_path}")
    print(
        f"Summary: parts={len(manifest_parts)}, all_valid={all_brep_valid}, "
        f"all_stl_watertight={all_stl_watertight}, total_tris={total_triangles}, "
        f"elapsed={elapsed:.2f} s"
    )

    if not (all_brep_valid and all_stl_watertight and registration_check["within_1mm_tolerance"]):
        raise SystemExit("CAD verification failed! Inspect cad_manifest.json.")


if __name__ == "__main__":
    main()
