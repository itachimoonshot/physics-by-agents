"""Blender 5.1 EEVEE Next 3D renderer for Study: warp-natario-metric-concept
Animations 1 & 2 (video_01_alcubierre_vs_natario.mp4 & video_02_energy_and_horizon.mp4).

Usage:
  blender --background --python render_warp_v1_v2.py -- --mode preview
  blender --background --python render_warp_v1_v2.py -- --mode full
"""
import argparse
import json
import math
import os
import sys
import time

import bpy
import bmesh
from mathutils import Euler, Matrix, Vector
import numpy as np

STUDY_ROOT = r"."
PV_DIR = os.path.join(STUDY_ROOT, "paraview")
RES_DIR = os.path.join(STUDY_ROOT, "solver", "results")
BLENDER_DIR = os.path.join(STUDY_ROOT, "blender")
FRAMES_DIR = os.path.join(BLENDER_DIR, "frames_3d")
PREVIEW_DIR = os.path.join(BLENDER_DIR, "preview")

os.makedirs(FRAMES_DIR, exist_ok=True)
os.makedirs(PREVIEW_DIR, exist_ok=True)

SCALE = 0.01  # 100 m -> 1.0 BU


def parse_args():
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1:]
    else:
        argv = []
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["preview", "full"], default="preview")
    p.add_argument("--shot", default="all", help="Optional single shot name to render")
    return p.parse_args(argv)


# ---------------------------------------------------------------------------
# Scene reset, dark-studio lighting & EEVEE Next setup
# ---------------------------------------------------------------------------
def reset_scene(res_x=1920, res_y=1080, samples=14):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE"
    scene.render.resolution_x = res_x
    scene.render.resolution_y = res_y
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.compression = 25

    scene.eevee.taa_render_samples = samples
    scene.eevee.use_raytracing = True
    try:
        scene.eevee.raytracing_options.resolution_scale = "2"
    except Exception:
        pass
    try:
        scene.eevee.use_gtao = True
    except Exception:
        pass

    scene.view_settings.view_transform = "AgX"
    try:
        scene.view_settings.look = "AgX - Medium High Contrast"
    except Exception:
        scene.view_settings.look = "None"
    scene.view_settings.exposure = 0.0

    # Deep #0b0f1a studio world
    world = bpy.data.worlds.new("OhmDarkStudio")
    scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()
    bg = nt.nodes.new("ShaderNodeBackground")
    bg.inputs["Color"].default_value = (0.0034, 0.0049, 0.0108, 1.0)
    bg.inputs["Strength"].default_value = 1.0
    out = nt.nodes.new("ShaderNodeOutputWorld")
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])
    return scene


def add_camera(name, location, target, lens=42.0):
    cam_data = bpy.data.cameras.new(name)
    cam_data.lens = lens
    cam_data.clip_start = 0.02
    cam_data.clip_end = 100.0
    cam_obj = bpy.data.objects.new(name, cam_data)
    bpy.context.scene.collection.objects.link(cam_obj)
    cam_obj.location = Vector(location)
    direction = Vector(target) - cam_obj.location
    cam_obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    bpy.context.scene.camera = cam_obj
    return cam_obj


def set_camera_lookat(cam_obj, location, target):
    cam_obj.location = Vector(location)
    direction = Vector(target) - cam_obj.location
    cam_obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()


def add_area_light(name, location, target, energy, color, size=2.5, glossy=False):
    ld = bpy.data.lights.new(name, type="AREA")
    ld.energy = energy
    ld.color = color
    ld.shape = "RECTANGLE"
    ld.size = size
    ld.size_y = size * 0.65
    lo = bpy.data.objects.new(name, ld)
    bpy.context.scene.collection.objects.link(lo)
    lo.location = Vector(location)
    direction = Vector(target) - lo.location
    lo.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    if hasattr(lo, "visible_glossy"):
        lo.visible_glossy = glossy
    return lo


def add_studio_lights(target=(0, 0, 0), scale=1.0):
    t = Vector(target)
    add_area_light("KeyLight", t + Vector((3.2 * scale, -3.5 * scale, 4.2 * scale)), t,
                   energy=135 * scale * scale, color=(0.88, 0.95, 1.0), size=4.0 * scale, glossy=False)
    add_area_light("RimCyan", t + Vector((-3.8 * scale, 2.8 * scale, 2.6 * scale)), t,
                   energy=95 * scale * scale, color=(0.25, 0.85, 1.0), size=3.5 * scale, glossy=False)
    add_area_light("FillWarm", t + Vector((1.5 * scale, 4.0 * scale, 1.8 * scale)), t,
                   energy=45 * scale * scale, color=(1.0, 0.68, 0.42), size=3.5 * scale, glossy=False)


# ---------------------------------------------------------------------------
# Materials
# ---------------------------------------------------------------------------
def make_obsidian_floor_mat(name="ObsidianFloor", grid_strength=0.18, grid_scale=5.0):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = (0.004, 0.006, 0.013, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.36
    bsdf.inputs["Metallic"].default_value = 0.15
    bsdf.inputs["Specular IOR Level"].default_value = 0.28

    # Subtle radial-faded coordinate grid emission
    tex = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(tex.outputs["Object"], sep.inputs["Vector"])

    # Distance radial fade
    vlen = nt.nodes.new("ShaderNodeVectorMath")
    vlen.operation = "LENGTH"
    nt.links.new(tex.outputs["Object"], vlen.inputs[0])

    fade = nt.nodes.new("ShaderNodeMapRange")
    fade.clamp = True
    fade.inputs["From Min"].default_value = 1.6
    fade.inputs["From Max"].default_value = 3.8
    fade.inputs["To Min"].default_value = 1.0
    fade.inputs["To Max"].default_value = 0.0
    nt.links.new(vlen.outputs["Value"], fade.inputs["Value"])

    # Grid lines using Brick texture as subtle grid
    brick = nt.nodes.new("ShaderNodeTexBrick")
    brick.offset = 0.0
    brick.inputs["Scale"].default_value = grid_scale
    brick.inputs["Brick Width"].default_value = 1.0
    brick.inputs["Row Height"].default_value = 1.0
    brick.inputs["Mortar Size"].default_value = 0.016
    brick.inputs["Mortar Smooth"].default_value = 0.25
    brick.inputs["Color1"].default_value = (0.0, 0.0, 0.0, 1.0)
    brick.inputs["Color2"].default_value = (0.0, 0.0, 0.0, 1.0)
    brick.inputs["Mortar"].default_value = (0.10, 0.42, 0.65, 1.0)
    nt.links.new(tex.outputs["Object"], brick.inputs["Vector"])

    em_mul = nt.nodes.new("ShaderNodeMath")
    em_mul.operation = "MULTIPLY"
    em_mul.inputs[1].default_value = grid_strength
    nt.links.new(fade.outputs["Result"], em_mul.inputs[0])

    bsdf.inputs["Emission Color"].default_value = (0.12, 0.55, 0.85, 1.0)
    nt.links.new(brick.outputs["Color"], bsdf.inputs["Emission Color"])
    nt.links.new(em_mul.outputs["Value"], bsdf.inputs["Emission Strength"])

    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def add_studio_floor(z=-1.30, size=14.0, grid_strength=0.14, grid_scale=4.0):
    bm = bmesh.new()
    bmesh.ops.create_grid(bm, x_segments=2, y_segments=2, size=size)
    mesh = bpy.data.meshes.new("StudioFloorMesh")
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new("StudioFloor", mesh)
    obj.location = (0.0, 0.0, z)
    bpy.context.scene.collection.objects.link(obj)
    obj.data.materials.append(make_obsidian_floor_mat(grid_strength=grid_strength, grid_scale=grid_scale))
    return obj


def make_emissive_mat(name, color, strength=3.0, alpha=1.0):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = (*color, 1.0)
    em.inputs["Strength"].default_value = strength
    if alpha >= 0.999:
        nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    else:
        trans = nt.nodes.new("ShaderNodeBsdfTransparent")
        mix = nt.nodes.new("ShaderNodeMixShader")
        mix.inputs["Fac"].default_value = alpha
        nt.links.new(trans.outputs["BSDF"], mix.inputs[1])
        nt.links.new(em.outputs["Emission"], mix.inputs[2])
        nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])
        if hasattr(mat, "surface_render_method"):
            mat.surface_render_method = "BLENDED"
    return mat


def make_fresnel_glass_mat(name, color, em_core=0.45, em_rim=2.6, alpha_core=0.14, alpha_rim=0.72):
    """Translucent glowing holographic/plasma glass for chevron curtains, walls, and light cones."""
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    if hasattr(mat, "surface_render_method"):
        mat.surface_render_method = "BLENDED"
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    lw = nt.nodes.new("ShaderNodeLayerWeight")
    lw.inputs["Blend"].default_value = 0.42

    # Emission strength ramps from core to rim
    em_ramp = nt.nodes.new("ShaderNodeMapRange")
    em_ramp.clamp = True
    em_ramp.inputs["To Min"].default_value = em_core
    em_ramp.inputs["To Max"].default_value = em_rim
    nt.links.new(lw.outputs["Facing"], em_ramp.inputs["Value"])

    # Alpha ramps from core to rim
    al_ramp = nt.nodes.new("ShaderNodeMapRange")
    al_ramp.clamp = True
    al_ramp.inputs["To Min"].default_value = alpha_core
    al_ramp.inputs["To Max"].default_value = alpha_rim
    nt.links.new(lw.outputs["Facing"], al_ramp.inputs["Value"])

    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = (*color, 1.0)
    nt.links.new(em_ramp.outputs["Result"], em.inputs["Strength"])

    trans = nt.nodes.new("ShaderNodeBsdfTransparent")
    mix = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(al_ramp.outputs["Result"], mix.inputs["Fac"])
    nt.links.new(trans.outputs["BSDF"], mix.inputs[1])
    nt.links.new(em.outputs["Emission"], mix.inputs[2])
    nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])
    return mat


def make_vertex_slice_mat(name, col_attr, emission_boost=2.4):
    """Material for 2D ADM field slices (alcubierre_theta_slice & natario_shear_slice)."""
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    vcol = nt.nodes.new("ShaderNodeVertexColor")
    vcol.layer_name = col_attr

    # Slight contrast lift on dark field, crisp emission driven by brightness
    hsv = nt.nodes.new("ShaderNodeSeparateColor")
    hsv.mode = "HSV"
    nt.links.new(vcol.outputs["Color"], hsv.inputs["Color"])

    em_strength = nt.nodes.new("ShaderNodeMapRange")
    em_strength.clamp = True
    em_strength.inputs["From Min"].default_value = 0.04
    em_strength.inputs["From Max"].default_value = 0.90
    em_strength.inputs["To Min"].default_value = 0.08
    em_strength.inputs["To Max"].default_value = emission_boost
    nt.links.new(hsv.outputs["Blue"], em_strength.inputs["Value"])  # V channel in SeparateColor HSV is Blue

    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Roughness"].default_value = 0.28
    bsdf.inputs["Metallic"].default_value = 0.10
    bsdf.inputs["Specular IOR Level"].default_value = 0.45
    nt.links.new(vcol.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(vcol.outputs["Color"], bsdf.inputs["Emission Color"])
    nt.links.new(em_strength.outputs["Result"], bsdf.inputs["Emission Strength"])

    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def make_vertex_pbr_shell_mat(name, col_attr, em_base=0.42, em_rim=0.75, rim_tint=(1.0, 0.45, 0.08), alpha=0.92):
    """Rich saturated PBR + Fresnel plasma-shell material for 3D energy tori and Bobrick-Martire shell."""
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    vcol = nt.nodes.new("ShaderNodeVertexColor")
    vcol.layer_name = col_attr

    # Deepen saturation slightly so AgX keeps vivid Inferno crimson-orange-gold & deep emerald
    hsv = nt.nodes.new("ShaderNodeHueSaturation")
    hsv.inputs["Saturation"].default_value = 1.18
    hsv.inputs["Value"].default_value = 0.82
    nt.links.new(vcol.outputs["Color"], hsv.inputs["Color"])

    lw = nt.nodes.new("ShaderNodeLayerWeight")
    lw.inputs["Blend"].default_value = 0.30

    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Roughness"].default_value = 0.28
    bsdf.inputs["Metallic"].default_value = 0.12
    bsdf.inputs["Specular IOR Level"].default_value = 0.32
    bsdf.inputs["Coat Weight"].default_value = 0.22
    bsdf.inputs["Coat Roughness"].default_value = 0.18
    bsdf.inputs["Alpha"].default_value = alpha
    nt.links.new(hsv.outputs["Color"], bsdf.inputs["Base Color"])

    # Mix vertex color with subtle rim tint on grazing angles
    mix_col = nt.nodes.new("ShaderNodeMix")
    mix_col.data_type = "RGBA"
    mix_col.inputs["B"].default_value = (*rim_tint, 1.0)
    nt.links.new(lw.outputs["Facing"], mix_col.inputs["Factor"])
    nt.links.new(hsv.outputs["Color"], mix_col.inputs["A"])

    em_str = nt.nodes.new("ShaderNodeMapRange")
    em_str.clamp = True
    em_str.inputs["To Min"].default_value = em_base
    em_str.inputs["To Max"].default_value = em_base + em_rim
    nt.links.new(lw.outputs["Facing"], em_str.inputs["Value"])

    nt.links.new(mix_col.outputs["Result"], bsdf.inputs["Emission Color"])
    nt.links.new(em_str.outputs["Result"], bsdf.inputs["Emission Strength"])

    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def make_metal_craft_mat(name="CraftTitanium"):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (0.72, 0.80, 0.88, 1.0)
    bsdf.inputs["Metallic"].default_value = 0.92
    bsdf.inputs["Roughness"].default_value = 0.18
    return mat


# ---------------------------------------------------------------------------
# Geometry Helpers
# ---------------------------------------------------------------------------
def import_ply_scaled(filepath, name, scale=SCALE, smooth=False):
    bpy.ops.wm.ply_import(filepath=filepath)
    obj = bpy.context.active_object
    obj.name = name
    obj.data.transform(Matrix.Scale(scale, 4))
    obj.scale = (1.0, 1.0, 1.0)
    if smooth:
        for p in obj.data.polygons:
            p.use_smooth = True
    col_attr = obj.data.color_attributes[0].name if obj.data.color_attributes else "Col"
    return obj, col_attr


def add_craft_marker(location=(0.0, 0.0, 0.06), scale=1.0, accent_color=(0.0, 0.83, 1.0)):
    """Sleek central ship-frame reference marker pointing +X (direction of travel)."""
    parent = bpy.data.objects.new("CraftMarker", None)
    bpy.context.scene.collection.objects.link(parent)
    parent.location = Vector(location)

    # Elongated sleek delta-needle fuselage pointing +X
    bm = bmesh.new()
    verts = [
        bm.verts.new((0.18 * scale, 0.0, 0.0)),           # nose +X
        bm.verts.new((-0.11 * scale, 0.055 * scale, 0.0)),
        bm.verts.new((-0.11 * scale, -0.055 * scale, 0.0)),
        bm.verts.new((-0.07 * scale, 0.0, 0.036 * scale)),  # dorsal ridge
        bm.verts.new((-0.07 * scale, 0.0, -0.022 * scale)), # ventral ridge
        bm.verts.new((-0.14 * scale, 0.0, 0.0)),           # tail
    ]
    faces = [
        (0, 1, 3), (0, 3, 2), (0, 2, 4), (0, 4, 1),
        (5, 3, 1), (5, 2, 3), (5, 4, 2), (5, 1, 4),
    ]
    for f in faces:
        bm.faces.new([verts[i] for i in f])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new("CraftHullMesh")
    bm.to_mesh(mesh)
    bm.free()

    hull = bpy.data.objects.new("CraftHull", mesh)
    bpy.context.scene.collection.objects.link(hull)
    hull.parent = parent
    hull.data.materials.append(make_metal_craft_mat())

    # Glowing cyan core beacon ring around craft
    cd = bpy.data.curves.new("CraftRingCurve", type="CURVE")
    cd.dimensions = "3D"
    cd.bevel_depth = 0.008 * scale
    cd.bevel_resolution = 3
    sp = cd.splines.new("POLY")
    n_pts = 32
    sp.points.add(n_pts - 1)
    sp.use_cyclic_u = True
    r_ring = 0.095 * scale
    for i in range(n_pts):
        ang = 2.0 * math.pi * i / n_pts
        sp.points[i].co = (r_ring * math.cos(ang), r_ring * math.sin(ang), 0.0, 1.0)
    ring = bpy.data.objects.new("CraftBeaconRing", cd)
    bpy.context.scene.collection.objects.link(ring)
    ring.parent = parent
    ring.data.materials.append(make_emissive_mat("CraftBeaconMat", accent_color, strength=5.0))
    return parent


def add_reference_circle(name, radius=1.0, z=0.015, color=(0.0, 0.83, 1.0), strength=2.2, bevel=0.006, alpha=0.85):
    cd = bpy.data.curves.new(name + "_c", type="CURVE")
    cd.dimensions = "3D"
    cd.bevel_depth = bevel
    cd.bevel_resolution = 2
    sp = cd.splines.new("POLY")
    n_pts = 96
    sp.points.add(n_pts - 1)
    sp.use_cyclic_u = True
    for i in range(n_pts):
        ang = 2.0 * math.pi * i / n_pts
        sp.points[i].co = (radius * math.cos(ang), radius * math.sin(ang), z, 1.0)
    obj = bpy.data.objects.new(name, cd)
    bpy.context.scene.collection.objects.link(obj)
    obj.data.materials.append(make_emissive_mat(name + "_m", color, strength=strength, alpha=alpha))
    return obj


def add_wireframe_sphere(name, radius=0.92, color=(0.0, 0.83, 1.0), strength=1.2, alpha=0.22):
    """Delicate 3-ring orthogonal meridian wireframe showing flat Minkowski cabin inside tori."""
    objs = []
    mat = make_emissive_mat(name + "_m", color, strength=strength, alpha=alpha)
    for idx, rot in enumerate([(0, 0, 0), (math.pi / 2, 0, 0), (0, math.pi / 2, 0)]):
        cd = bpy.data.curves.new(f"{name}_r{idx}", type="CURVE")
        cd.dimensions = "3D"
        cd.bevel_depth = 0.0045
        cd.bevel_resolution = 2
        sp = cd.splines.new("POLY")
        n_pts = 72
        sp.points.add(n_pts - 1)
        sp.use_cyclic_u = True
        for i in range(n_pts):
            a = 2.0 * math.pi * i / n_pts
            sp.points[i].co = (radius * math.cos(a), radius * math.sin(a), 0.0, 1.0)
        o = bpy.data.objects.new(f"{name}_r{idx}", cd)
        o.rotation_euler = rot
        bpy.context.scene.collection.objects.link(o)
        o.data.materials.append(mat)
        objs.append(o)
    return objs


def create_polyline_curve(name, pts_xyz, bevel=0.0045, mat=None):
    cd = bpy.data.curves.new(name + "_c", type="CURVE")
    cd.dimensions = "3D"
    cd.bevel_depth = bevel
    cd.bevel_resolution = 2
    sp = cd.splines.new("POLY")
    sp.points.add(len(pts_xyz) - 1)
    for i, (x, y, z) in enumerate(pts_xyz):
        sp.points[i].co = (x, y, z, 1.0)
    obj = bpy.data.objects.new(name, cd)
    bpy.context.scene.collection.objects.link(obj)
    if mat is not None:
        obj.data.materials.append(mat)
    return obj


# ---------------------------------------------------------------------------
# SHOT FAMILY A: Slice + Animated Streamlines + Animated Vertical Chevrons
# ---------------------------------------------------------------------------
def build_warp_flow_scene(metric_key, res_x, res_y, samples, cam_loc, cam_target, lens=44.0, is_hero=False):
    scene = reset_scene(res_x, res_y, samples=samples)
    add_studio_lights(target=(0, 0, 0), scale=1.2)
    add_studio_floor(z=-0.035, size=14.0, grid_strength=0.11, grid_scale=3.5)

    # Import verified PLY slice
    ply_name = "alcubierre_theta_slice.ply" if metric_key == "alcubierre" else "natario_shear_slice.ply"
    slice_obj, col_attr = import_ply_scaled(os.path.join(PV_DIR, ply_name), f"Slice_{metric_key}", scale=SCALE)
    slice_mat = make_vertex_slice_mat(f"Mat_{metric_key}", col_attr,
                                      emission_boost=2.3 if metric_key == "alcubierre" else 2.6)
    slice_obj.data.materials.append(slice_mat)

    # Load exact ADM streamlines & chevron trajectories
    with open(os.path.join(RES_DIR, "warp_grid_chevrons.json"), "r") as f:
        wgc = json.load(f)
    mdata = wgc[metric_key]
    streamlines = mdata["streamlines"]
    chev_t = np.array(mdata["chevron_t_m"], dtype=np.float64)
    chev_x = np.array(mdata["chevron_x_m"], dtype=np.float64) * SCALE
    chev_y = np.array(mdata["chevron_y_m"], dtype=np.float64) * SCALE

    # Streamline styling: crisp glowing blue-cyan lines contrasting against both fields
    sl_col = (0.32, 0.88, 1.0) if metric_key == "alcubierre" else (0.28, 0.82, 1.0)
    sl_mat = make_emissive_mat(f"StreamMat_{metric_key}", sl_col, strength=2.1, alpha=0.58)
    sl_pts_list = []
    for idx, sl in enumerate(streamlines):
        xs = np.array(sl["x_m"], dtype=np.float64) * SCALE
        ys = np.array(sl["y_m"], dtype=np.float64) * SCALE
        # Clip to visible domain [-1.82, 1.82]
        mask = (xs >= -1.85) & (xs <= 1.85) & (np.abs(ys) <= 1.78)
        xs_c, ys_c = xs[mask], ys[mask]
        if len(xs_c) < 3:
            continue
        pts = [(float(x), float(y), 0.022) for x, y in zip(xs_c, ys_c)]
        sl_pts_list.append(np.column_stack([xs_c, ys_c]))
        create_polyline_curve(f"SL_{idx}", pts, bevel=0.0042 if is_hero else 0.0048, mat=sl_mat)

    # Animated flow tracer beads gliding along streamlines (3 beads per streamline)
    bead_mat = make_emissive_mat(f"BeadMat_{metric_key}", (0.82, 0.97, 1.0), strength=6.5)
    bm_b = bmesh.new()
    bmesh.ops.create_icosphere(bm_b, subdivisions=2, radius=0.017 if is_hero else 0.020)
    bead_mesh = bpy.data.meshes.new("BeadMesh")
    bm_b.to_mesh(bead_mesh)
    bm_b.free()
    bead_mesh.materials.append(bead_mat)

    beads = []
    for sl_idx, arr in enumerate(sl_pts_list):
        if sl_idx % 2 == 1 and not is_hero:
            continue  # clean uncluttered density in split view
        for k in range(3):
            b_obj = bpy.data.objects.new(f"Bead_{sl_idx}_{k}", bead_mesh)
            bpy.context.scene.collection.objects.link(b_obj)
            phase0 = (k / 3.0 + (sl_idx * 0.137) % 1.0) % 1.0
            beads.append((b_obj, arr, phase0))

    # 10 simultaneous animated 3D vertical chevron ribbons + glowing top ridge curves
    n_chev = 10
    n_y = chev_x.shape[1]
    rib_col = (0.18, 0.86, 1.0) if metric_key == "alcubierre" else (0.98, 0.65, 0.18)
    top_col = (0.62, 0.94, 1.0) if metric_key == "alcubierre" else (1.0, 0.84, 0.42)
    rib_mat = make_fresnel_glass_mat(f"ChevRib_{metric_key}", rib_col,
                                     em_core=0.32, em_rim=1.25, alpha_core=0.10, alpha_rim=0.34)
    top_mat = make_emissive_mat(f"ChevTop_{metric_key}", top_col, strength=2.6)

    ribbon_objs = []
    ridge_objs = []
    z_bot = 0.018
    z_top = 0.120 if is_hero else 0.088

    for k in range(n_chev):
        # Ribbon strip mesh (2 * n_y verts, (n_y - 1) quads)
        mesh = bpy.data.meshes.new(f"ChevRibbonMesh_{k}")
        verts = [(0.0, 0.0, z_bot)] * n_y + [(0.0, 0.0, z_top)] * n_y
        faces = [(i, i + 1, n_y + i + 1, n_y + i) for i in range(n_y - 1)]
        mesh.from_pydata(verts, [], faces)
        mesh.materials.append(rib_mat)
        robj = bpy.data.objects.new(f"ChevRibbon_{k}", mesh)
        bpy.context.scene.collection.objects.link(robj)
        ribbon_objs.append(robj)

        # Glowing top ridge curve
        pts0 = [(0.0, 0.0, z_top)] * n_y
        cobj = create_polyline_curve(f"ChevRidge_{k}", pts0, bevel=0.0068 if is_hero else 0.0068, mat=top_mat)
        ridge_objs.append(cobj)

    # Central craft marker + R = 100 m bubble boundary reference circle
    add_craft_marker(location=(0.0, 0.0, 0.075), scale=1.15 if is_hero else 1.25,
                     accent_color=(0.0, 0.83, 1.0))
    add_reference_circle("BubbleR100", radius=1.0, z=0.016,
                         color=(0.0, 0.83, 1.0) if metric_key == "alcubierre" else (1.0, 0.55, 0.15),
                         strength=2.2, bevel=0.006, alpha=0.65)

    cam = add_camera("MainCam", cam_loc, cam_target, lens=lens)

    t_max = float(chev_t[-1])  # 420.0
    t_step = float(chev_t[1] - chev_t[0])  # 10.0

    def update_phase(u):
        """u in [0, 1) smoothly advances 1 full chevron spacing (t += 42 m) & streamline pulses."""
        # Update chevron ribbons
        spacing = t_max / n_chev  # 42.0 m
        for k in range(n_chev):
            tk = ((k + u) * spacing) % t_max
            f_idx = tk / t_step
            i0 = int(math.floor(f_idx))
            i1 = min(i0 + 1, len(chev_t) - 1)
            frac = f_idx - i0
            xs = (1.0 - frac) * chev_x[i0] + frac * chev_x[i1]
            ys = (1.0 - frac) * chev_y[i0] + frac * chev_y[i1]
            # Clamp cleanly to visible slice domain so ribbons don't shoot far off-edge
            xs_c = np.clip(xs, -1.85, 1.85)
            ys_c = np.clip(ys, -1.78, 1.78)
            # Subtle fade height near entry/exit x edges
            edge_w = np.clip((1.85 - np.abs(xs_c)) / 0.28, 0.0, 1.0)
            zt_arr = z_bot + (z_top - z_bot) * edge_w

            # Update ribbon mesh vertices
            coords = np.empty((2 * n_y, 3), dtype=np.float32)
            coords[:n_y, 0] = xs_c
            coords[:n_y, 1] = ys_c
            coords[:n_y, 2] = z_bot
            coords[n_y:, 0] = xs_c
            coords[n_y:, 1] = ys_c
            coords[n_y:, 2] = zt_arr
            ribbon_objs[k].data.vertices.foreach_set("co", coords.ravel())
            ribbon_objs[k].data.update()

            # Update top ridge spline points
            sp = ridge_objs[k].data.splines[0]
            p4 = np.ones((n_y, 4), dtype=np.float32)
            p4[:, 0] = xs_c
            p4[:, 1] = ys_c
            p4[:, 2] = zt_arr
            sp.points.foreach_set("co", p4.ravel())

        # Update streamline flow tracer beads (advecting +X -> -X as index increases or decreases)
        for b_obj, arr, p0 in beads:
            # Check direction of streamline points (arr[0,0] vs arr[-1,0])
            s = (p0 + u) % 1.0
            if arr[0, 0] < arr[-1, 0]:
                # points go -X -> +X, so flow from +X -> -X moves backwards along index
                pos_f = (1.0 - s) * (len(arr) - 1)
            else:
                pos_f = s * (len(arr) - 1)
            j0 = int(math.floor(pos_f))
            j1 = min(j0 + 1, len(arr) - 1)
            fr = pos_f - j0
            px = (1.0 - fr) * arr[j0, 0] + fr * arr[j1, 0]
            py = (1.0 - fr) * arr[j0, 1] + fr * arr[j1, 1]
            b_obj.location = (float(px), float(py), 0.025)

    return scene, cam, update_phase


# ---------------------------------------------------------------------------
# SHOT FAMILY B: 3D Energy Tori & Bobrick-Martire Positive-Energy Shell
# ---------------------------------------------------------------------------
def build_energy_3d_scene(ply_filename, kind, res_x=960, res_y=1080, samples=14):
    """kind in {'alc_torus', 'nat_torus', 'bm_shell'}"""
    scene = reset_scene(res_x, res_y, samples=samples)
    add_studio_lights(target=(0, 0, 0), scale=1.25)
    add_studio_floor(z=-1.38, size=14.0, grid_strength=0.13, grid_scale=3.5)

    pivot = bpy.data.objects.new("TurntablePivot", None)
    bpy.context.scene.collection.objects.link(pivot)

    obj, col_attr = import_ply_scaled(os.path.join(PV_DIR, ply_filename), f"Mesh_{kind}", scale=SCALE, smooth=True)
    obj.parent = pivot

    if kind == "bm_shell":
        mat = make_vertex_pbr_shell_mat("Mat_BM", col_attr, em_base=0.35, em_rim=0.65,
                                        rim_tint=(0.08, 0.88, 0.52), alpha=0.92)
        wire_col = (0.15, 0.95, 0.65)
        craft_col = (0.15, 0.95, 0.65)
    elif kind == "nat_torus":
        mat = make_vertex_pbr_shell_mat("Mat_Nat", col_attr, em_base=0.48, em_rim=0.85,
                                        rim_tint=(0.98, 0.42, 0.05), alpha=0.92)
        wire_col = (0.0, 0.83, 1.0)
        craft_col = (0.0, 0.83, 1.0)
    else:
        mat = make_vertex_pbr_shell_mat("Mat_Alc", col_attr, em_base=0.42, em_rim=0.72,
                                        rim_tint=(0.96, 0.36, 0.04), alpha=0.92)
        wire_col = (0.0, 0.83, 1.0)
        craft_col = (0.0, 0.83, 1.0)

    obj.data.materials.append(mat)

    # Interior Minkowski flat-space cabin reference wireframe + central craft marker
    for w in add_wireframe_sphere("CabinWire", radius=0.80, color=wire_col, strength=1.4, alpha=0.25):
        w.parent = pivot
    craft = add_craft_marker(location=(0.0, 0.0, 0.0), scale=1.35, accent_color=craft_col)
    craft.parent = pivot

    # Faint +X velocity vector arrow ahead of bubble
    arrow_mat = make_emissive_mat("VelArrowMat", wire_col, strength=3.0, alpha=0.75)
    arr_line = create_polyline_curve("VelLine", [(1.12, 0.0, 0.0), (1.42, 0.0, 0.0)], bevel=0.011, mat=arrow_mat)
    arr_line.parent = pivot

    # Camera looks from (+X, -Y, +Z) directly into cutaway quadrant (+X, -Y) with generous top/bottom margins
    cam = add_camera("MainCam", location=(3.20, -3.55, 2.05), target=(0.0, 0.0, -0.04), lens=46.0)

    def update_angle(u):
        # Smooth gentle sway around optimal cutaway viewing angle (-18 deg -> +22 deg)
        ang = math.radians(-18.0 + 40.0 * math.sin(u * math.pi)) if kind != "alc_torus" else math.radians(-22.0 + 50.0 * u)
        if kind in ("nat_torus", "bm_shell"):
            # Keep cutaway facing camera cleanly while oscillating smoothly
            ang = math.radians(-14.0 + 30.0 * (0.5 - 0.5 * math.cos(2.0 * math.pi * u)))
        else:
            ang = math.radians(-14.0 + 30.0 * (0.5 - 0.5 * math.cos(2.0 * math.pi * u)))
        pivot.rotation_euler = (0.0, 0.0, ang)

    return scene, cam, update_angle


# ---------------------------------------------------------------------------
# SHOT FAMILY C: 3D Light-Cone Tipping & Apparent Horizon (exact lightcone_profiles.npz)
# ---------------------------------------------------------------------------
def build_lightcone_scene(is_superluminal=False, res_x=960, res_y=1080, samples=14):
    scene = reset_scene(res_x, res_y, samples=samples)
    add_studio_lights(target=(0.0, 0.0, 0.45), scale=1.0)
    add_studio_floor(z=-0.02, size=12.0, grid_strength=0.14, grid_scale=4.0)

    d = np.load(os.path.join(RES_DIR, "lightcone_profiles.npz"))
    x_grid = d["x_m"]
    vp_grid = d["v_plus_1p5c"] if is_superluminal else d["v_plus_0p5c"]
    vm_grid = d["v_minus_1p5c"] if is_superluminal else d["v_minus_0p5c"]

    def r_to_x(r_m):
        # Map r in [0, 160] m -> X in [-1.25, +1.25] BU
        return -1.25 + (float(r_m) / 160.0) * 2.50

    rx_scale = 2.50 / 160.0  # BU per meter of r

    # Subtle glowing radial axis rail along Y=0, Z=0.015
    rail_mat = make_emissive_mat("RailMat", (0.45, 0.65, 0.85), strength=1.8)
    create_polyline_curve("RadialAxis", [(r_to_x(0), 0.0, 0.012), (r_to_x(160), 0.0, 0.012)], bevel=0.008, mat=rail_mat)

    # Tick marks at r = 0, 50, 100, 150 m
    tick_mat = make_emissive_mat("TickMat", (0.55, 0.72, 0.90), strength=2.2)
    for r_tick in (0, 50, 100, 150):
        xt = r_to_x(r_tick)
        create_polyline_curve(f"Tick_{r_tick}", [(xt, -0.20, 0.012), (xt, 0.20, 0.012)], bevel=0.005, mat=tick_mat)

    # Translucent Bubble Wall Band (r = 90..110 m) — super subtle backdrop so horizon plane pops
    wall_col = (0.95, 0.42, 0.08) if is_superluminal else (0.0, 0.78, 1.0)
    wall_mat = make_fresnel_glass_mat("WallBandMat", wall_col, em_core=0.14, em_rim=0.55, alpha_core=0.05, alpha_rim=0.15)
    bm_w = bmesh.new()
    x0_w, x1_w = r_to_x(90.0), r_to_x(110.0)
    v_w = [
        bm_w.verts.new((x0_w, -0.26, 0.0)), bm_w.verts.new((x1_w, -0.26, 0.0)),
        bm_w.verts.new((x1_w, 0.26, 0.0)), bm_w.verts.new((x0_w, 0.26, 0.0)),
        bm_w.verts.new((x0_w, -0.26, 1.24)), bm_w.verts.new((x1_w, -0.26, 1.24)),
        bm_w.verts.new((x1_w, 0.26, 1.24)), bm_w.verts.new((x0_w, 0.26, 1.24)),
    ]
    for f in [(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)]:
        bm_w.faces.new([v_w[i] for i in f])
    mw = bpy.data.meshes.new("WallBandMesh")
    bm_w.to_mesh(mw)
    bm_w.free()
    wobj = bpy.data.objects.new("WallBand", mw)
    bpy.context.scene.collection.objects.link(wobj)
    wobj.data.materials.append(wall_mat)

    # Apparent Horizon Wall at r_h = 103.47 m (Superluminal ONLY)
    if is_superluminal:
        xh = r_to_x(103.46624)
        hor_mat = make_fresnel_glass_mat("HorizonMat", (1.0, 0.30, 0.03),
                                         em_core=1.05, em_rim=2.6, alpha_core=0.22, alpha_rim=0.62)
        bm_h = bmesh.new()
        vh = [
            bm_h.verts.new((xh, -0.38, 0.0)), bm_h.verts.new((xh, 0.38, 0.0)),
            bm_h.verts.new((xh, 0.38, 1.32)), bm_h.verts.new((xh, -0.38, 1.32)),
        ]
        bm_h.faces.new(vh)
        mh = bpy.data.meshes.new("HorizonPlaneMesh")
        bm_h.to_mesh(mh)
        bm_h.free()
        hobj = bpy.data.objects.new("HorizonPlane", mh)
        bpy.context.scene.collection.objects.link(hobj)
        hobj.data.materials.append(hor_mat)

        # Glowing orange horizon border frame
        h_edge = make_emissive_mat("HorizonEdgeMat", (1.0, 0.42, 0.06), strength=5.0)
        create_polyline_curve("HorizonBorder", [
            (xh, -0.38, 0.015), (xh, 0.38, 0.015), (xh, 0.38, 1.32), (xh, -0.38, 1.32), (xh, -0.38, 0.015)
        ], bevel=0.009, mat=h_edge)

    # 6 cleanly spaced non-overlapping 3D oblique ADM light cones along r
    stations_r = [18.0, 52.0, 82.0, 103.47, 126.0, 150.0]
    cone_cyan = make_fresnel_glass_mat("ConeCyan", (0.0, 0.85, 1.0), em_core=0.45, em_rim=2.1, alpha_core=0.20, alpha_rim=0.62)
    cone_amb = make_fresnel_glass_mat("ConeAmber", (1.0, 0.48, 0.06), em_core=0.60, em_rim=2.5, alpha_core=0.24, alpha_rim=0.68)
    cone_red = make_fresnel_glass_mat("ConeRed", (1.0, 0.22, 0.04), em_core=0.72, em_rim=2.8, alpha_core=0.26, alpha_rim=0.72)
    stem_mat = make_emissive_mat("VertStemMat", (0.75, 0.82, 0.92), strength=1.5, alpha=0.60)
    rim_cyan = make_emissive_mat("RimCyanMat", (0.28, 0.92, 1.0), strength=3.6)
    rim_org = make_emissive_mat("RimOrgMat", (1.0, 0.48, 0.08), strength=4.2)

    z_base = 0.06
    dz = 0.28  # visual height of each light cone in Z
    dt_bu = 0.115  # crisp non-overlapping cone width

    for idx, r_m in enumerate(stations_r):
        vp = float(np.interp(r_m, x_grid, vp_grid))
        vm = float(np.interp(r_m, x_grid, vm_grid))
        cx0 = r_to_x(r_m)
        # Top ellipse center & radius (exact GR oblique cone: center = 0.5*(vp+vm)*dt, radius = 0.5*(vp-vm)*dt = dt)
        beta_x = 0.5 * (vp + vm)
        rad = 0.5 * (vp - vm) * dt_bu
        cx_top = cx0 + beta_x * dt_bu

        if vp > 0.25:
            cmat, rmat = cone_cyan, rim_cyan
        elif vp >= -0.02:
            cmat, rmat = cone_amb, rim_org
        else:
            cmat, rmat = cone_red, rim_org

        # Build cone mesh
        bm = bmesh.new()
        apex = bm.verts.new((cx0, 0.0, z_base))
        n_seg = 36
        ring_v = []
        top_pts = []
        for s in range(n_seg):
            a = 2.0 * math.pi * s / n_seg
            vx = cx_top + rad * math.cos(a)
            vy = rad * 0.72 * math.sin(a)
            ring_v.append(bm.verts.new((vx, vy, z_base + dz)))
            top_pts.append((vx, vy, z_base + dz))
        for s in range(n_seg):
            bm.faces.new((apex, ring_v[s], ring_v[(s + 1) % n_seg]))
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        cmesh = bpy.data.meshes.new(f"LightConeMesh_{idx}")
        bm.to_mesh(cmesh)
        bm.free()
        for p in cmesh.polygons:
            p.use_smooth = True
        cobj = bpy.data.objects.new(f"LightCone_{idx}", cmesh)
        bpy.context.scene.collection.objects.link(cobj)
        cobj.data.materials.append(cmat)

        # Crisp top rim ring + forward null edge ray (v_+)
        top_pts.append(top_pts[0])
        create_polyline_curve(f"ConeRim_{idx}", top_pts, bevel=0.0045, mat=rmat)
        create_polyline_curve(f"ConeFwdRay_{idx}", [(cx0, 0.0, z_base), (cx0 + vp * dt_bu, 0.0, z_base + dz)],
                              bevel=0.0055, mat=rmat)
        # Vertical time stem (dx/dt = 0) to make tipping unmistakably clear
        create_polyline_curve(f"VertStem_{idx}", [(cx0, 0.0, z_base), (cx0, 0.0, z_base + dz + 0.08)],
                              bevel=0.003, mat=stem_mat)

    # Integrate exact outgoing forward null geodesic dr/dt = v_+(r) starting from craft r = 0
    z_geo_0 = 0.45
    z_geo_1 = 1.24
    n_geo = 220
    t_total = 212.0 if not is_superluminal else 240.0
    dt_step = t_total / (n_geo - 1)
    r_cur = 2.0
    geo_pts = []
    for i in range(n_geo):
        z_cur = z_geo_0 + (i / (n_geo - 1)) * (z_geo_1 - z_geo_0)
        geo_pts.append((r_to_x(min(r_cur, 158.0)), 0.0, z_cur))
        vp_c = float(np.interp(r_cur, x_grid, vp_grid))
        r_cur = max(0.0, min(158.0, r_cur + vp_c * dt_step))
        if not is_superluminal and r_cur >= 157.8:
            break

    geo_col = (1.0, 0.45, 0.08) if is_superluminal else (0.0, 0.90, 1.0)
    geo_mat = make_emissive_mat("GeodesicMat", geo_col, strength=3.8)
    create_polyline_curve("ForwardNullGeodesic", geo_pts, bevel=0.009, mat=geo_mat)

    # Craft worldline at r = 0 (vertical glowing cylinder from floor to top)
    craft_wl_mat = make_emissive_mat("CraftWL", (0.75, 0.92, 1.0), strength=2.2, alpha=0.60)
    create_polyline_curve("CraftWorldline", [(r_to_x(0), 0.0, 0.015), (r_to_x(0), 0.0, 1.28)],
                          bevel=0.0065, mat=craft_wl_mat)
    add_craft_marker(location=(r_to_x(0), 0.0, z_geo_0), scale=0.80, accent_color=geo_col)

    # Animated photon pulses travelling along exact forward null geodesic!
    p_mat = make_emissive_mat("PhotonPulseMat", (1.0, 0.95, 0.85) if is_superluminal else (0.82, 0.98, 1.0), strength=7.5)
    bm_p = bmesh.new()
    bmesh.ops.create_icosphere(bm_p, subdivisions=2, radius=0.032)
    pmesh = bpy.data.meshes.new("PhotonMesh")
    bm_p.to_mesh(pmesh)
    bm_p.free()
    pmesh.materials.append(p_mat)

    n_photons = 6
    photons = []
    for k in range(n_photons):
        po = bpy.data.objects.new(f"Photon_{k}", pmesh)
        bpy.context.scene.collection.objects.link(po)
        photons.append(po)

    geo_arr = np.array(geo_pts, dtype=np.float64)

    # Camera framed cleanly on the 3D spacetime stage with generous left/right/top margins
    cam = add_camera("MainCam", location=(0.02, -4.25, 1.32), target=(0.00, 0.0, 0.64), lens=44.0)

    def update_photons(u):
        for k, po in enumerate(photons):
            s = (u + k / n_photons) % 1.0
            pf = s * (len(geo_arr) - 1)
            i0 = int(math.floor(pf))
            i1 = min(i0 + 1, len(geo_arr) - 1)
            fr = pf - i0
            pos = (1.0 - fr) * geo_arr[i0] + fr * geo_arr[i1]
            po.location = (float(pos[0]), float(pos[1]), float(pos[2]))
            # Subtle pulse scale
            sc = 1.0 if s < 0.92 else max(0.05, (1.0 - s) / 0.08)
            po.scale = (sc, sc, sc)

    return scene, cam, update_photons


# ---------------------------------------------------------------------------
# SHOT FAMILY D: Wall-Thickness Delta Scaling (Delta = 20 m -> 10 m -> 5 m)
# ---------------------------------------------------------------------------
def build_wall_thickness_torus(name, R_bu, delta_bu, x_offset, color_core, color_rim, em_strength):
    """Procedural cutaway axisymmetric warp wall ring visualizing wall thickness Delta & Inferno energy intensity."""
    bm = bmesh.new()
    n_u = 64  # around torus ring (angle phi around X axis)
    n_v = 36  # around polar profile (theta from -pi/2 to pi/2, cutaway 3/4)

    # Make a 270-degree cutaway thick hollow shell torus centered at (x_offset, 0, 0)
    # Using polar spherical-shell cutaway with radial thickness = delta_bu!
    phi_start = 0.0
    phi_end = 1.55 * math.pi  # 280 deg cutaway showing wall cross-section thickness!
    n_phi = 54
    n_th = 28

    r_in = R_bu - 0.5 * delta_bu
    r_out = R_bu + 0.5 * delta_bu

    outer_grid = []
    inner_grid = []
    for i in range(n_phi + 1):
        phi = phi_start + (phi_end - phi_start) * (i / n_phi)
        row_o, row_i = [], []
        for j in range(n_th + 1):
            # Polar band around waist (theta from -68 deg to +68 deg)
            th = math.radians(-68.0 + 136.0 * (j / n_th))
            ct, st = math.cos(th), math.sin(th)
            cp, sp = math.cos(phi), math.sin(phi)
            xo, yo, zo = x_offset + r_out * ct * cp, r_out * ct * sp, r_out * st
            xi, yi, zi = x_offset + r_in * ct * cp, r_in * ct * sp, r_in * st
            row_o.append(bm.verts.new((xo, yo, zo)))
            row_i.append(bm.verts.new((xi, yi, zi)))
        outer_grid.append(row_o)
        inner_grid.append(row_i)

    # Outer and inner skins
    for i in range(n_phi):
        for j in range(n_th):
            bm.faces.new((outer_grid[i][j], outer_grid[i+1][j], outer_grid[i+1][j+1], outer_grid[i][j+1]))
            bm.faces.new((inner_grid[i][j], inner_grid[i][j+1], inner_grid[i+1][j+1], inner_grid[i+1][j]))
    # Top and bottom rim caps
    for i in range(n_phi):
        bm.faces.new((outer_grid[i][0], inner_grid[i][0], inner_grid[i+1][0], outer_grid[i+1][0]))
        bm.faces.new((outer_grid[i][n_th], outer_grid[i+1][n_th], inner_grid[i+1][n_th], inner_grid[i][n_th]))
    # Cutaway cross-section end caps (clearly shows wall thickness Delta!)
    for j in range(n_th):
        bm.faces.new((outer_grid[0][j], outer_grid[0][j+1], inner_grid[0][j+1], inner_grid[0][j]))
        bm.faces.new((outer_grid[n_phi][j], inner_grid[n_phi][j], inner_grid[n_phi][j+1], outer_grid[n_phi][j+1]))

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name + "_m")
    bm.to_mesh(mesh)
    bm.free()
    for p in mesh.polygons:
        p.use_smooth = True

    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)

    mat = bpy.data.materials.new(name + "_mat")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    lw = nt.nodes.new("ShaderNodeLayerWeight")
    lw.inputs["Blend"].default_value = 0.35
    mix_c = nt.nodes.new("ShaderNodeMix")
    mix_c.data_type = "RGBA"
    mix_c.inputs["A"].default_value = (*color_core, 1.0)
    mix_c.inputs["B"].default_value = (*color_rim, 1.0)
    nt.links.new(lw.outputs["Facing"], mix_c.inputs["Factor"])

    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Roughness"].default_value = 0.28
    bsdf.inputs["Metallic"].default_value = 0.16
    bsdf.inputs["Specular IOR Level"].default_value = 0.30
    bsdf.inputs["Coat Weight"].default_value = 0.22
    nt.links.new(mix_c.outputs["Result"], bsdf.inputs["Base Color"])
    nt.links.new(mix_c.outputs["Result"], bsdf.inputs["Emission Color"])
    bsdf.inputs["Emission Strength"].default_value = em_strength
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    obj.data.materials.append(mat)
    return obj


def build_delta_scaling_scene(res_x=1920, res_y=1080, samples=14):
    scene = reset_scene(res_x, res_y, samples=samples)
    add_studio_lights(target=(0.0, 0.0, 0.1), scale=1.5)
    add_studio_floor(z=-0.92, size=20.0, grid_strength=0.12, grid_scale=5.0)

    # Three side-by-side cutaway warp shells: Delta = 20 m (thick), 10 m (mid), 5 m (razor-thin blazing hot!)
    specs = [
        ("Wall_D20", -2.18, 0.28, (0.24, 0.05, 0.36), (0.58, 0.16, 0.50), 0.45, -14.0),
        ("Wall_D10",  0.00, 0.14, (0.78, 0.22, 0.03), (0.98, 0.48, 0.06), 0.85, -24.0),
        ("Wall_D05",  2.18, 0.065,(0.98, 0.44, 0.04), (1.00, 0.84, 0.28), 1.45, -36.0),
    ]
    pivots = []
    for name, x_off, d_bu, c_core, c_rim, em_s, z_rot_deg in specs:
        piv = bpy.data.objects.new(name + "_piv", None)
        piv.location = (x_off, 0.0, 0.05)
        bpy.context.scene.collection.objects.link(piv)

        t_obj = build_wall_thickness_torus(name, R_bu=0.68, delta_bu=d_bu, x_offset=0.0,
                                           color_core=c_core, color_rim=c_rim, em_strength=em_s)
        t_obj.parent = piv
        t_obj.rotation_euler = (math.radians(10.0), 0.0, math.radians(z_rot_deg))

        cr = add_craft_marker(location=(0.0, 0.0, 0.0), scale=0.78, accent_color=(0.0, 0.83, 1.0))
        cr.parent = piv
        pivots.append(piv)

    # Frame all 3 cutaway shells cleanly in upper-middle band (y = 140..570 px) with clean top header & lower bar chart space
    cam = add_camera("MainCam", location=(0.0, -8.35, 2.05), target=(0.0, 0.0, -0.52), lens=44.0)

    def update_spin(u):
        ang = math.radians(-14.0 + 28.0 * (0.5 - 0.5 * math.cos(2.0 * math.pi * u)))
        for piv in pivots:
            piv.rotation_euler = (0.0, 0.0, ang)

    return scene, cam, update_spin


# ---------------------------------------------------------------------------
# Render Runners
# ---------------------------------------------------------------------------
def render_seq(scene, out_dir, n_frames, update_fn, prefix="f"):
    os.makedirs(out_dir, exist_ok=True)
    t0 = time.time()
    for i in range(n_frames):
        u = i / float(max(1, n_frames))
        update_fn(u)
        scene.render.filepath = os.path.join(out_dir, f"{prefix}_{i:04d}.png")
        bpy.ops.render.render(write_still=True)
    dt = time.time() - t0
    print(f"[RENDER] {out_dir}: {n_frames} frames in {dt:.1f}s ({dt/max(1,n_frames):.2f}s/f)", flush=True)


def run_preview():
    t_all = time.time()
    # 1. V1 Act 1 Hero (1920x1080)
    sc, cam, upd = build_warp_flow_scene("alcubierre", 1920, 1080, 12,
                                         cam_loc=(1.75, -2.95, 2.35), cam_target=(0.0, 0.0, -0.05), lens=40.0, is_hero=True)
    upd(0.35)
    sc.render.filepath = os.path.join(PREVIEW_DIR, "prev_v1_act1_hero.png")
    bpy.ops.render.render(write_still=True)

    # 2. V1 Act 2 Split Left & Right (960x1080)
    for key in ("alcubierre", "natario"):
        sc, cam, upd = build_warp_flow_scene(key, 960, 1080, 16,
                                             cam_loc=(0.0, -1.65, 4.95), cam_target=(0.0, -0.05, 0.0), lens=44.0, is_hero=False)
        upd(0.45)
        sc.render.filepath = os.path.join(PREVIEW_DIR, f"prev_v1_act2_{key}.png")
        bpy.ops.render.render(write_still=True)

    # 3. V1 Act 3 & V2 Act 1 3D Energy Tori / Shell (960x1080)
    for ply, kind in [
        ("energy_torus_alcubierre.ply", "alc_torus"),
        ("energy_torus_natario.ply", "nat_torus"),
        ("energy_shell_bobrick_martire.ply", "bm_shell"),
    ]:
        sc, cam, upd = build_energy_3d_scene(ply, kind, 960, 1080, 12)
        upd(0.35)
        sc.render.filepath = os.path.join(PREVIEW_DIR, f"prev_energy_{kind}.png")
        bpy.ops.render.render(write_still=True)

    # 4. V2 Act 2 Light Cones (960x1080)
    for is_sup, tag in [(False, "sub0p5c"), (True, "sup1p5c")]:
        sc, cam, upd = build_lightcone_scene(is_superluminal=is_sup, res_x=960, res_y=1080, samples=12)
        upd(0.35)
        sc.render.filepath = os.path.join(PREVIEW_DIR, f"prev_v2_lc_{tag}.png")
        bpy.ops.render.render(write_still=True)

    # 5. V2 Act 3 Wall Thickness Delta Scaling (1920x1080)
    sc, cam, upd = build_delta_scaling_scene(1920, 1080, 12)
    upd(0.35)
    sc.render.filepath = os.path.join(PREVIEW_DIR, "prev_v2_act3_delta.png")
    bpy.ops.render.render(write_still=True)

    print(f"[PREVIEW] Done 9 previews in {time.time() - t_all:.1f}s", flush=True)


def run_full(shot="all"):
    t_all = time.time()

    # Shot 1: V1 Act 1 Hero (1920x1080, 66 frames -> smooth 5.5s with 132 output frames)
    if shot in ("all", "v1_act1"):
        sc, cam, upd = build_warp_flow_scene("alcubierre", 1920, 1080, 14,
                                             cam_loc=(1.75, -2.95, 2.35), cam_target=(0.0, 0.0, -0.05), lens=40.0, is_hero=True)
        def upd_hero(u):
            # Advance 2.2 chevron cycles + gentle steady camera azimuth drift
            upd((u * 2.2) % 1.0)
            az = math.radians(-58.0 + 18.0 * u)
            r_cam = 3.42
            set_camera_lookat(cam, (r_cam * math.cos(az), r_cam * math.sin(az), 2.35), (0.0, 0.0, -0.05))
        render_seq(sc, os.path.join(FRAMES_DIR, "v1_act1"), 66, upd_hero)

    # Shot 2 & 3: V1 Act 2 Split Alcubierre & Natario (960x1080, 90 frames each -> 7.5s smooth 180 out)
    for key, sname in [("alcubierre", "v1_act2_alc"), ("natario", "v1_act2_nat")]:
        if shot in ("all", sname):
            sc, cam, upd = build_warp_flow_scene(key, 960, 1080, 16,
                                                 cam_loc=(0.0, -1.65, 4.95), cam_target=(0.0, -0.05, 0.0), lens=44.0, is_hero=False)
            render_seq(sc, os.path.join(FRAMES_DIR, sname), 90, lambda u, fn=upd: fn((u * 3.0) % 1.0))

    # Shot 4, 5, 6: 3D Energy Tori & Bobrick-Martire Shell (960x1080, 72 frames each -> shared cleanly by V1 Act 3 & V2 Act 1!)
    for ply, kind, sname in [
        ("energy_torus_alcubierre.ply", "alc_torus", "energy_alc"),
        ("energy_torus_natario.ply", "nat_torus", "energy_nat"),
        ("energy_shell_bobrick_martire.ply", "bm_shell", "energy_bm"),
    ]:
        if shot in ("all", sname):
            sc, cam, upd = build_energy_3d_scene(ply, kind, 960, 1080, 14)
            render_seq(sc, os.path.join(FRAMES_DIR, sname), 72, upd)

    # Shot 7 & 8: V2 Act 2 Light Cones (960x1080, 84 frames each -> 7.0s smooth 168 out)
    for is_sup, sname in [(False, "v2_lc_sub"), (True, "v2_lc_sup")]:
        if shot in ("all", sname):
            sc, cam, upd = build_lightcone_scene(is_superluminal=is_sup, res_x=960, res_y=1080, samples=14)
            render_seq(sc, os.path.join(FRAMES_DIR, sname), 84, lambda u, fn=upd: fn((u * 2.0) % 1.0))

    # Shot 9: V2 Act 3 Wall Thickness Delta Scaling (1920x1080, 66 frames -> 5.5s smooth 132 out)
    if shot in ("all", "v2_act3_delta"):
        sc, cam, upd = build_delta_scaling_scene(1920, 1080, 14)
        render_seq(sc, os.path.join(FRAMES_DIR, "v2_act3_delta"), 66, upd)

    print(f"[FULL] All requested shots completed in {time.time() - t_all:.1f}s", flush=True)


if __name__ == "__main__":
    args = parse_args()
    if args.mode == "preview":
        run_preview()
    else:
        run_full(args.shot)
