"""Blender 5.1 PBR Renderer for Study: warp-natario-metric-concept
Deliverables:
  1. Cycles CPU + OIDN raw renders for article-pack\cover.png (2500x1000, 5:2)
  2. Cycles CPU + OIDN raw halves for article-pack\cutaway.png (2 x 960x1080)
  3. EEVEE Next 3D frame sequences for video_03_concept_craft.mp4 (1920x1080)

Usage:
  blender --background --python render_warp_v3_and_stills.py -- --mode preview
  blender --background --python render_warp_v3_and_stills.py -- --mode stills
  blender --background --python render_warp_v3_and_stills.py -- --mode video3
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
CAD_DIR = os.path.join(STUDY_ROOT, "cad")
PV_DIR = os.path.join(STUDY_ROOT, "paraview")
RES_DIR = os.path.join(STUDY_ROOT, "solver", "results")
BLENDER_DIR = os.path.join(STUDY_ROOT, "blender")
RAW_DIR = os.path.join(BLENDER_DIR, "raw_stills")
V3_FRAMES = os.path.join(BLENDER_DIR, "frames_v3")
PREVIEW_DIR = os.path.join(BLENDER_DIR, "preview_v3")

for d in (RAW_DIR, V3_FRAMES, PREVIEW_DIR):
    os.makedirs(d, exist_ok=True)

CAD_SCALE = 0.10   # 10 m -> 1.0 BU (spacecraft length 23.4 m -> 2.34 BU, torus R=10 m -> 1.0 BU)
ADM_SCALE = 0.01   # 100 m ADM macro bubble -> 1.0 BU (exact 1:10 subscale registration onto R=10 m ring!)


def parse_args():
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1:]
    else:
        argv = []
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["preview", "stills", "video3", "all"], default="preview")
    return p.parse_args(argv)


# ---------------------------------------------------------------------------
# Engine & Dark-Studio Setup
# ---------------------------------------------------------------------------
def configure_render(scene, engine="EEVEE", res_x=1920, res_y=1080, samples=14):
    scene.render.resolution_x = res_x
    scene.render.resolution_y = res_y
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.compression = 25

    if engine == "CYCLES":
        scene.render.engine = "CYCLES"
        scene.cycles.device = "CPU"
        scene.cycles.samples = samples
        scene.cycles.use_adaptive_sampling = True
        scene.cycles.adaptive_threshold = 0.02
        scene.cycles.use_denoising = True
        try:
            scene.cycles.denoiser = "OPENIMAGEDENOISE"
        except Exception:
            pass
        scene.cycles.max_bounces = 6
        scene.cycles.diffuse_bounces = 2
        scene.cycles.glossy_bounces = 3
        scene.cycles.transmission_bounces = 4
        scene.cycles.transparent_max_bounces = 6
    else:
        scene.render.engine = "BLENDER_EEVEE"
        scene.eevee.taa_render_samples = samples
        scene.eevee.use_raytracing = True
        try:
            scene.eevee.raytracing_options.resolution_scale = "2"
        except Exception:
            pass

    scene.view_settings.view_transform = "AgX"
    try:
        scene.view_settings.look = "AgX - Medium High Contrast"
    except Exception:
        scene.view_settings.look = "None"
    scene.view_settings.exposure = 0.15


def setup_world_and_lights(scene):
    world = bpy.data.worlds.new("OhmCraftStudio")
    scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()
    bg = nt.nodes.new("ShaderNodeBackground")
    bg.inputs["Color"].default_value = (0.0034, 0.0050, 0.0110, 1.0)  # deep #0b0f1a studio
    bg.inputs["Strength"].default_value = 1.0
    out = nt.nodes.new("ShaderNodeOutputWorld")
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])

    def add_light(name, loc, tgt, energy, color, sx, sy, glossy=True):
        ld = bpy.data.lights.new(name, type="AREA")
        ld.energy = energy
        ld.color = color
        ld.shape = "RECTANGLE"
        ld.size = sx
        ld.size_y = sy
        lo = bpy.data.objects.new(name, ld)
        scene.collection.objects.link(lo)
        lo.location = Vector(loc)
        lo.rotation_euler = (Vector(tgt) - lo.location).to_track_quat("-Z", "Y").to_euler()
        if hasattr(lo, "visible_glossy"):
            lo.visible_glossy = glossy
        return lo

    # Crisp aerospace studio 4-point lighting highlighting brushed titanium, copper REBCO coils & bellows!
    add_light("KeyTopFront", (4.5, 4.8, 5.2), (0.0, 0.0, 0.0), 420.0, (0.92, 0.96, 1.00), 4.2, 3.0, glossy=True)
    add_light("RimCyanBack", (-5.2, -3.5, 3.4), (0.0, 0.0, 0.0), 260.0, (0.18, 0.84, 1.00), 4.0, 2.5, glossy=False)
    add_light("WarmCoilFill", (2.8, 3.2, 1.4), (0.0, 0.7, 0.7), 165.0, (1.00, 0.78, 0.56), 2.5, 2.0, glossy=True)
    add_light("UnderBounce", (1.2, -3.2, -4.0), (0.0, 0.0, 0.0), 95.0, (0.35, 0.58, 0.90), 5.0, 4.0, glossy=False)


# ---------------------------------------------------------------------------
# High-Craft Aerospace PBR Materials
# ---------------------------------------------------------------------------
def make_brushed_metal_mat(name, base_col, metallic=0.92, roughness=0.25, noise_scale=35.0, bump_str=0.04, coat=0.15):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = (*base_col, 1.0)
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Coat Weight"].default_value = coat

    tex = nt.nodes.new("ShaderNodeTexCoord")
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = noise_scale
    noise.inputs["Detail"].default_value = 6.0
    noise.inputs["Roughness"].default_value = 0.55
    nt.links.new(tex.outputs["Object"], noise.inputs["Vector"])

    r_map = nt.nodes.new("ShaderNodeMapRange")
    r_map.clamp = True
    r_map.inputs["To Min"].default_value = max(0.08, roughness - 0.06)
    r_map.inputs["To Max"].default_value = min(0.70, roughness + 0.08)
    nt.links.new(noise.outputs["Fac"], r_map.inputs["Value"])
    nt.links.new(r_map.outputs["Result"], bsdf.inputs["Roughness"])

    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = bump_str
    bump.inputs["Distance"].default_value = 0.005
    nt.links.new(noise.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def make_rebco_coil_mat():
    """Gleaming metallic copper/gold superconducting REBCO pancake windings with subtle fine tape banding."""
    mat = bpy.data.materials.new("REBCO_CopperGold")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Metallic"].default_value = 0.96
    bsdf.inputs["Coat Weight"].default_value = 0.35
    bsdf.inputs["Coat Roughness"].default_value = 0.12

    tex = nt.nodes.new("ShaderNodeTexCoord")
    wave = nt.nodes.new("ShaderNodeTexWave")
    wave.wave_type = "RINGS"
    wave.rings_direction = "X"
    wave.inputs["Scale"].default_value = 48.0
    wave.inputs["Distortion"].default_value = 0.4
    nt.links.new(tex.outputs["Object"], wave.inputs["Vector"])

    mix = nt.nodes.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    mix.inputs["A"].default_value = (0.86, 0.44, 0.12, 1.0)  # deep copper
    mix.inputs["B"].default_value = (0.98, 0.72, 0.28, 1.0)  # warm gold REBCO tape highlight
    nt.links.new(wave.outputs["Fac"], mix.inputs["Factor"])
    nt.links.new(mix.outputs["Result"], bsdf.inputs["Base Color"])

    rmap = nt.nodes.new("ShaderNodeMapRange")
    rmap.inputs["To Min"].default_value = 0.14
    rmap.inputs["To Max"].default_value = 0.24
    nt.links.new(wave.outputs["Fac"], rmap.inputs["Value"])
    nt.links.new(rmap.outputs["Result"], bsdf.inputs["Roughness"])

    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.08
    bump.inputs["Distance"].default_value = 0.004
    nt.links.new(wave.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    # Subtle warm internal sheen so coils pop dramatically inside cutaway
    bsdf.inputs["Emission Color"].default_value = (0.95, 0.48, 0.14, 1.0)
    bsdf.inputs["Emission Strength"].default_value = 0.12
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def make_carbon_radiator_mat():
    """Matte dark-carbon waste-heat radiator panels with subtle micro-rib heat-pipe grid."""
    mat = bpy.data.materials.new("CarbonRadiator")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = (0.045, 0.052, 0.065, 1.0)
    bsdf.inputs["Metallic"].default_value = 0.22
    bsdf.inputs["Roughness"].default_value = 0.44

    tex = nt.nodes.new("ShaderNodeTexCoord")
    brick = nt.nodes.new("ShaderNodeTexBrick")
    brick.offset = 0.0
    brick.inputs["Scale"].default_value = 26.0
    brick.inputs["Brick Width"].default_value = 1.6
    brick.inputs["Row Height"].default_value = 0.35
    brick.inputs["Mortar Size"].default_value = 0.025
    brick.inputs["Color1"].default_value = (0.0, 0.0, 0.0, 1.0)
    brick.inputs["Color2"].default_value = (0.0, 0.0, 0.0, 1.0)
    brick.inputs["Mortar"].default_value = (0.45, 0.16, 0.04, 1.0)  # subtle warm infrared heat-pipe glow
    nt.links.new(tex.outputs["Object"], brick.inputs["Vector"])

    nt.links.new(brick.outputs["Color"], bsdf.inputs["Emission Color"])
    bsdf.inputs["Emission Strength"].default_value = 0.18
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def make_fea_vertex_mat(col_attr="Col"):
    """Crisp saturated Inferno PBR + emission material for Abaqus C3D8I ring & strut von Mises stress."""
    mat = bpy.data.materials.new("AbaqusRingMises")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    vcol = nt.nodes.new("ShaderNodeVertexColor")
    vcol.layer_name = col_attr

    hsv = nt.nodes.new("ShaderNodeHueSaturation")
    hsv.inputs["Saturation"].default_value = 1.14
    hsv.inputs["Value"].default_value = 0.90
    nt.links.new(vcol.outputs["Color"], hsv.inputs["Color"])

    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Roughness"].default_value = 0.28
    bsdf.inputs["Metallic"].default_value = 0.18
    bsdf.inputs["Specular IOR Level"].default_value = 0.35
    nt.links.new(hsv.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(hsv.outputs["Color"], bsdf.inputs["Emission Color"])
    bsdf.inputs["Emission Strength"].default_value = 0.62

    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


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


def make_fresnel_halo_mat(name, color, em_core=0.06, em_rim=1.6, alpha_core=0.03, alpha_rim=0.28):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    if hasattr(mat, "surface_render_method"):
        mat.surface_render_method = "BLENDED"
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    lw = nt.nodes.new("ShaderNodeLayerWeight")
    lw.inputs["Blend"].default_value = 0.32

    em_r = nt.nodes.new("ShaderNodeMapRange")
    em_r.clamp = True
    em_r.inputs["To Min"].default_value = em_core
    em_r.inputs["To Max"].default_value = em_rim
    nt.links.new(lw.outputs["Facing"], em_r.inputs["Value"])

    al_r = nt.nodes.new("ShaderNodeMapRange")
    al_r.clamp = True
    al_r.inputs["To Min"].default_value = alpha_core
    al_r.inputs["To Max"].default_value = alpha_rim
    nt.links.new(lw.outputs["Facing"], al_r.inputs["Value"])

    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = (*color, 1.0)
    nt.links.new(em_r.outputs["Result"], em.inputs["Strength"])

    trans = nt.nodes.new("ShaderNodeBsdfTransparent")
    mix = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(al_r.outputs["Result"], mix.inputs["Fac"])
    nt.links.new(trans.outputs["BSDF"], mix.inputs[1])
    nt.links.new(em.outputs["Emission"], mix.inputs[2])
    nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])
    return mat


# ---------------------------------------------------------------------------
# Import CAD & FEA Assembly (1:1 Registered)
# ---------------------------------------------------------------------------
def import_stl_scaled(filename, name, scale=CAD_SCALE):
    bpy.ops.wm.stl_import(filepath=os.path.join(CAD_DIR, filename))
    obj = bpy.context.active_object
    obj.name = name
    obj.data.transform(Matrix.Scale(scale, 4))
    obj.scale = (1.0, 1.0, 1.0)
    for p in obj.data.polygons:
        p.use_smooth = True
    # Auto-smooth crisp CAD edges via Edge Split modifier (34 deg) so bevels & chamfers look razor-sharp!
    mod = obj.modifiers.new("EdgeSplit", type="EDGE_SPLIT")
    mod.split_angle = math.radians(34.0)
    return obj


def add_studio_floor(scene, z=-1.32, size=18.0):
    bm = bmesh.new()
    bmesh.ops.create_grid(bm, x_segments=2, y_segments=2, size=size)
    mesh = bpy.data.meshes.new("CraftFloorMesh")
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new("CraftFloor", mesh)
    obj.location = (0.0, 0.0, z)
    scene.collection.objects.link(obj)

    mat = bpy.data.materials.new("CraftFloorMat")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = (0.004, 0.006, 0.013, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.36
    bsdf.inputs["Metallic"].default_value = 0.14
    bsdf.inputs["Specular IOR Level"].default_value = 0.25

    tex = nt.nodes.new("ShaderNodeTexCoord")
    vlen = nt.nodes.new("ShaderNodeVectorMath")
    vlen.operation = "LENGTH"
    nt.links.new(tex.outputs["Object"], vlen.inputs[0])
    fade = nt.nodes.new("ShaderNodeMapRange")
    fade.clamp = True
    fade.inputs["From Min"].default_value = 1.8
    fade.inputs["From Max"].default_value = 4.6
    fade.inputs["To Min"].default_value = 0.11
    fade.inputs["To Max"].default_value = 0.0
    nt.links.new(vlen.outputs["Value"], fade.inputs["Value"])

    brick = nt.nodes.new("ShaderNodeTexBrick")
    brick.offset = 0.0
    brick.inputs["Scale"].default_value = 4.5
    brick.inputs["Brick Width"].default_value = 1.0
    brick.inputs["Row Height"].default_value = 1.0
    brick.inputs["Mortar Size"].default_value = 0.014
    brick.inputs["Mortar Smooth"].default_value = 0.25
    brick.inputs["Color1"].default_value = (0.0, 0.0, 0.0, 1.0)
    brick.inputs["Color2"].default_value = (0.0, 0.0, 0.0, 1.0)
    brick.inputs["Mortar"].default_value = (0.08, 0.44, 0.68, 1.0)
    nt.links.new(tex.outputs["Object"], brick.inputs["Vector"])

    nt.links.new(brick.outputs["Color"], bsdf.inputs["Emission Color"])
    nt.links.new(fade.outputs["Result"], bsdf.inputs["Emission Strength"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    obj.data.materials.append(mat)
    return obj


def build_natario_3d_streamlines(parent, scene):
    """Build ethereal 3D revolved Natario shear-field streamlines from warp_grid_chevrons.json
    scaled 1:10 (ADM_SCALE=0.01) so they wrap cleanly around the R=10 m ring leaving central cabin undisturbed!"""
    with open(os.path.join(RES_DIR, "warp_grid_chevrons.json"), "r") as f:
        wgc = json.load(f)
    sls = wgc["natario"]["streamlines"]
    # Pick positive-y0 streamlines that curve smoothly around the R=100 m (1.0 BU) ring (y0 in 55..145 m)
    chosen = [sl for sl in sls if 48.0 <= sl["y0_m"] <= 145.0]
    chosen = chosen[::2] if len(chosen) > 4 else chosen  # clean uncluttered filament density

    fil_mat = make_emissive_mat("NatarioFilamentMat", (0.0, 0.84, 1.0), strength=2.2, alpha=0.34)
    bead_mat = make_emissive_mat("NatarioBeadMat", (0.72, 0.96, 1.0), strength=6.5)

    bm_b = bmesh.new()
    bmesh.ops.create_icosphere(bm_b, subdivisions=2, radius=0.013)
    bmesh_data = bpy.data.meshes.new("CraftFlowBeadMesh")
    bm_b.to_mesh(bmesh_data)
    bm_b.free()
    bmesh_data.materials.append(bead_mat)

    fil_objs = []
    bead_data = []

    # Azimuths placed cleanly around torus avoiding direct camera-nose obstruction in +Y,+Z!
    az_degs = [0.0, 58.0, 95.0, 138.0, 180.0, 222.0, 265.0, 315.0]
    for az_i, deg in enumerate(az_degs):
        phi = math.radians(deg)
        cp, sp = math.cos(phi), math.sin(phi)
        for s_i, sl in enumerate(chosen):
            xs = np.array(sl["x_m"], dtype=np.float64) * ADM_SCALE
            rs = np.array(sl["y_m"], dtype=np.float64) * ADM_SCALE
            mask = (xs >= -2.10) & (xs <= 1.85)
            xs, rs = xs[mask], rs[mask]
            if len(xs) < 4:
                continue
            pts_3d = np.column_stack([xs, rs * cp, rs * sp])

            cd = bpy.data.curves.new(f"NatFil_{az_i}_{s_i}", type="CURVE")
            cd.dimensions = "3D"
            cd.bevel_depth = 0.0034
            cd.bevel_resolution = 2
            sp_c = cd.splines.new("POLY")
            sp_c.points.add(len(pts_3d) - 1)
            for k, p in enumerate(pts_3d):
                sp_c.points[k].co = (float(p[0]), float(p[1]), float(p[2]), 1.0)
            o = bpy.data.objects.new(f"NatFil_{az_i}_{s_i}", cd)
            scene.collection.objects.link(o)
            o.parent = parent
            o.data.materials.append(fil_mat)
            fil_objs.append(o)

            # 2 animated glowing cyan pulses per outer filament
            if s_i in (0, 1):
                for b_k in range(2):
                    bo = bpy.data.objects.new(f"NatBead_{az_i}_{s_i}_{b_k}", bmesh_data)
                    scene.collection.objects.link(bo)
                    bo.parent = parent
                    phase0 = (b_k * 0.5 + (az_i * 0.13 + s_i * 0.27)) % 1.0
                    bead_data.append((bo, pts_3d, phase0))

    # Subtle translucent cyan Fresnel shear halo ring around the R=10 m torus (scaled 1:10 from energy_torus_alcubierre!)
    bpy.ops.wm.ply_import(filepath=os.path.join(PV_DIR, "energy_torus_alcubierre.ply"))
    halo = bpy.context.active_object
    halo.name = "NatarioFieldHalo"
    halo.data.transform(Matrix.Scale(ADM_SCALE * 1.05, 4))
    halo.scale = (1.0, 1.0, 1.0)
    for p in halo.data.polygons:
        p.use_smooth = True
    halo.parent = parent
    halo.data.materials.append(make_fresnel_halo_mat("HaloCyan", (0.0, 0.83, 1.0),
                                                     em_core=0.02, em_rim=0.88, alpha_core=0.012, alpha_rim=0.115))
    fil_objs.append(halo)
    return fil_objs, bead_data


def build_master_craft_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    setup_world_and_lights(scene)
    add_studio_floor(scene, z=-1.34, size=20.0)

    root = bpy.data.objects.new("SpacecraftRoot", None)
    scene.collection.objects.link(root)

    # Materials
    m_inconel = make_brushed_metal_mat("Inconel718_Cryo", (0.34, 0.38, 0.44), metallic=0.92, roughness=0.26, coat=0.22)
    m_inconel_cut = make_brushed_metal_mat("Inconel718_Cut", (0.36, 0.40, 0.46), metallic=0.92, roughness=0.25, coat=0.25)
    m_rebco = make_rebco_coil_mat()
    m_ti_strut = make_brushed_metal_mat("Ti6Al4V_Struts", (0.62, 0.66, 0.72), metallic=0.93, roughness=0.22, coat=0.20)
    m_habitat = make_brushed_metal_mat("AlLi_Habitat", (0.76, 0.80, 0.86), metallic=0.68, roughness=0.28, coat=0.25)
    m_aft = make_brushed_metal_mat("Aft_CryoCore", (0.28, 0.31, 0.37), metallic=0.88, roughness=0.30, coat=0.15)
    m_radiator = make_carbon_radiator_mat()
    m_trim = make_brushed_metal_mat("Trim_NbTi", (0.22, 0.28, 0.36), metallic=0.90, roughness=0.24, coat=0.30)
    m_ghost_ctx = make_brushed_metal_mat("ContextStealth", (0.20, 0.23, 0.28), metallic=0.82, roughness=0.36, coat=0.10)

    # Import all 8 verified watertight CAD STLs (1:1 aligned, scaled 0.10)
    parts = {}
    cad_specs = [
        ("jacket_full", "torus_structural_jacket.stl", m_inconel),
        ("jacket_cut",  "torus_structural_jacket_cutaway.stl", m_inconel_cut),
        ("rebco_coils", "torus_rebco_coils.stl", m_rebco),
        ("struts",      "radial_cryo_struts.stl", m_ti_strut),
        ("habitat",     "payload_minkowski_core.stl", m_habitat),
        ("aft_module",  "aft_cryo_power_module.stl", m_aft),
        ("radiators",   "thermal_radiator_wings.stl", m_radiator),
        ("trim_coils",  "secondary_trim_coils.stl", m_trim),
    ]
    for key, fn, mat in cad_specs:
        obj = import_stl_scaled(fn, f"CAD_{key}", scale=CAD_SCALE)
        obj.parent = root
        obj.data.materials.append(mat)
        parts[key] = obj

    # Subtle forward interferometer cyan optical bezel ring at X = +0.92 BU (9.2 m) + aft ion glow rings
    acc_mat = make_emissive_mat("CyanAccentMat", (0.0, 0.86, 1.0), strength=5.5)
    for tag, x_pos, r_pos, bev in [
        ("NoseBezel", 0.915, 0.085, 0.008),
        ("TrimRingFwd", 0.48, 0.49, 0.007),
        ("TrimRingAft", -0.48, 0.49, 0.007),
    ]:
        cd = bpy.data.curves.new(tag + "_c", type="CURVE")
        cd.dimensions = "3D"
        cd.bevel_depth = bev
        cd.bevel_resolution = 3
        sp = cd.splines.new("POLY")
        n_p = 48
        sp.points.add(n_p - 1)
        sp.use_cyclic_u = True
        for i in range(n_p):
            a = 2.0 * math.pi * i / n_p
            sp.points[i].co = (x_pos, r_pos * math.cos(a), r_pos * math.sin(a), 1.0)
        o = bpy.data.objects.new(tag, cd)
        scene.collection.objects.link(o)
        o.parent = root
        o.data.materials.append(acc_mat)
        parts[tag] = o

    # Import 1:1 aligned Abaqus C3D8I Ring FEA with exact Shape Key morph (Basis -> Deformed25x)!
    bpy.ops.wm.ply_import(filepath=os.path.join(PV_DIR, "concept_ring_fea_mises.ply"))
    fea_obj = bpy.context.active_object
    fea_obj.name = "AbaqusRingFEA"
    fea_obj.data.transform(Matrix.Scale(CAD_SCALE, 4))
    fea_obj.scale = (1.0, 1.0, 1.0)
    for p in fea_obj.data.polygons:
        p.use_smooth = True
    col_attr = fea_obj.data.color_attributes[0].name if fea_obj.data.color_attributes else "Col"
    fea_obj.data.materials.append(make_fea_vertex_mat(col_attr))
    fea_obj.parent = root

    # Add Shape Key Basis + Deformed25x from concept_ring_fea_deformed_25x.ply
    sk_basis = fea_obj.shape_key_add(name="Basis", from_mix=False)
    bpy.ops.wm.ply_import(filepath=os.path.join(PV_DIR, "concept_ring_fea_deformed_25x.ply"))
    fea_def = bpy.context.active_object
    fea_def.data.transform(Matrix.Scale(CAD_SCALE, 4))
    sk_def = fea_obj.shape_key_add(name="Deformed25x", from_mix=False)
    n_v = len(fea_obj.data.vertices)
    def_co = np.empty(n_v * 3, dtype=np.float32)
    fea_def.data.vertices.foreach_get("co", def_co)
    sk_def.data.foreach_set("co", def_co)
    sk_def.value = 0.0
    bpy.data.objects.remove(fea_def, do_unlink=True)
    parts["fea_ring"] = fea_obj

    # Subtle undeformed R=10.4 m reference wire ring for FEA radial-breathing visual contrast
    ref_mat = make_emissive_mat("UndefRefMat", (0.0, 0.83, 1.0), strength=2.6, alpha=0.65)
    cd_r = bpy.data.curves.new("UndefRingRef_c", type="CURVE")
    cd_r.dimensions = "3D"
    cd_r.bevel_depth = 0.006
    sp_r = cd_r.splines.new("POLY")
    sp_r.points.add(71)
    sp_r.use_cyclic_u = True
    for i in range(72):
        a = 2.0 * math.pi * i / 72
        sp_r.points[i].co = (0.22, 1.04 * math.cos(a), 1.04 * math.sin(a), 1.0)
    ref_o = bpy.data.objects.new("UndefRingRef", cd_r)
    scene.collection.objects.link(ref_o)
    ref_o.parent = root
    ref_o.data.materials.append(ref_mat)
    parts["fea_ref_ring"] = ref_o

    # Ethereal 3D Natario shear-field streamlines & halo
    fil_objs, bead_data = build_natario_3d_streamlines(root, scene)

    # Camera
    cam_data = bpy.data.cameras.new("CraftCam")
    cam_data.clip_start = 0.02
    cam_data.clip_end = 100.0
    cam_obj = bpy.data.objects.new("CraftCam", cam_data)
    scene.collection.objects.link(cam_obj)
    scene.camera = cam_obj

    ctx_mats = {
        "habitat": (m_habitat, m_ghost_ctx),
        "aft_module": (m_aft, m_ghost_ctx),
        "radiators": (m_radiator, m_ghost_ctx),
        "trim_coils": (m_trim, m_ghost_ctx),
    }

    def set_vis(obj, visible):
        obj.hide_render = not visible
        obj.hide_viewport = not visible

    def set_display_mode(mode_name, deform_val=0.0):
        """mode_name in {'hero_full', 'hero_cutaway', 'cad_cutaway_clean', 'fea_stress'}"""
        show_field = mode_name in ("hero_full", "hero_cutaway")
        for o in fil_objs:
            set_vis(o, show_field)
        for bo, _, _ in bead_data:
            set_vis(bo, show_field and mode_name == "hero_full")

        if mode_name == "hero_full":
            set_vis(parts["jacket_full"], True)
            set_vis(parts["jacket_cut"], False)
            set_vis(parts["rebco_coils"], False)
            set_vis(parts["struts"], True)
            set_vis(parts["fea_ring"], False)
            set_vis(parts["fea_ref_ring"], False)
            for k, (m_norm, _) in ctx_mats.items():
                parts[k].data.materials[0] = m_norm
        elif mode_name in ("hero_cutaway", "cad_cutaway_clean"):
            set_vis(parts["jacket_full"], False)
            set_vis(parts["jacket_cut"], True)
            set_vis(parts["rebco_coils"], True)
            set_vis(parts["struts"], True)
            set_vis(parts["fea_ring"], False)
            set_vis(parts["fea_ref_ring"], False)
            for k, (m_norm, _) in ctx_mats.items():
                parts[k].data.materials[0] = m_norm
        elif mode_name == "fea_stress":
            set_vis(parts["jacket_full"], False)
            set_vis(parts["jacket_cut"], False)
            set_vis(parts["rebco_coils"], False)
            set_vis(parts["struts"], False)
            set_vis(parts["fea_ring"], True)
            set_vis(parts["fea_ref_ring"], True)
            parts["fea_ring"].data.shape_keys.key_blocks["Deformed25x"].value = float(deform_val)
            for k, (_, m_ghost) in ctx_mats.items():
                parts[k].data.materials[0] = m_ghost

    def update_beads(u):
        for bo, pts, p0 in bead_data:
            s = (p0 + u) % 1.0
            # Flow travels +X -> -X
            if pts[0, 0] < pts[-1, 0]:
                pf = (1.0 - s) * (len(pts) - 1)
            else:
                pf = s * (len(pts) - 1)
            i0 = int(math.floor(pf))
            i1 = min(i0 + 1, len(pts) - 1)
            fr = pf - i0
            pos = (1.0 - fr) * pts[i0] + fr * pts[i1]
            bo.location = (float(pos[0]), float(pos[1]), float(pos[2]))

    def set_cam(loc, tgt, lens=45.0):
        cam_obj.data.lens = lens
        cam_obj.location = Vector(loc)
        cam_obj.rotation_euler = (Vector(tgt) - cam_obj.location).to_track_quat("-Z", "Y").to_euler()

    return scene, root, cam_obj, set_display_mode, update_beads, set_cam


# ---------------------------------------------------------------------------
# Camera Presets (all viewing into +Y, +Z cutaway quadrant!)
# ---------------------------------------------------------------------------
# Cover 2500x1000 (5:2 wide): hero 3/4 view with generous margins top/bottom/sides & 90-deg open cutaway coils!
CAM_COVER = ((3.55, 4.55, 2.05), (-0.16, 0.0, -0.02), 34.0)
# Cutaway 960x1080 panes: crisp 3/4 view with generous top pill & bottom colorbar clearance
CAM_CUT_LEFT  = ((2.78, 3.12, 1.82), (0.00, 0.12, 0.04), 42.0)
CAM_CUT_RIGHT = ((3.05, 3.45, 1.92), (-0.08, 0.04, -0.02), 41.0)


def run_preview():
    t0 = time.time()
    scene, root, cam, set_mode, upd_beads, set_cam = build_master_craft_scene()

    # 1. Cover 5:2 preview (EEVEE quick check)
    configure_render(scene, "EEVEE", 1250, 500, samples=12)
    set_mode("hero_cutaway")
    upd_beads(0.2)
    set_cam(*CAM_COVER)
    scene.render.filepath = os.path.join(PREVIEW_DIR, "prev_cover_5x2.png")
    bpy.ops.render.render(write_still=True)

    # 2. Cutaway Left (CAD Cryostat 90-deg cutaway)
    configure_render(scene, "EEVEE", 960, 1080, samples=12)
    set_mode("cad_cutaway_clean")
    set_cam(*CAM_CUT_LEFT)
    scene.render.filepath = os.path.join(PREVIEW_DIR, "prev_cutaway_left.png")
    bpy.ops.render.render(write_still=True)

    # 3. Cutaway Right (1:1 Abaqus 25x deformed stress)
    set_mode("fea_stress", deform_val=1.0)
    set_cam(*CAM_CUT_RIGHT)
    scene.render.filepath = os.path.join(PREVIEW_DIR, "prev_cutaway_right.png")
    bpy.ops.render.render(write_still=True)

    # 4. Video 3 Act 1 Hero (full jacket + Natario cyan filaments)
    configure_render(scene, "EEVEE", 1920, 1080, samples=12)
    set_mode("hero_full")
    upd_beads(0.35)
    set_cam((2.75, 3.65, 1.85), (-0.18, 0.0, 0.0), lens=40.0)
    scene.render.filepath = os.path.join(PREVIEW_DIR, "prev_v3_act1_hero.png")
    bpy.ops.render.render(write_still=True)

    print(f"[PREVIEW_V3] Done 4 craft previews in {time.time() - t0:.1f}s", flush=True)


def run_stills():
    t0 = time.time()
    scene, root, cam, set_mode, upd_beads, set_cam = build_master_craft_scene()

    # 1. Cycles CPU + OIDN cover.png (2500x1000, 72 spp)
    configure_render(scene, "CYCLES", 2500, 1000, samples=72)
    set_mode("hero_cutaway")
    upd_beads(0.25)
    set_cam(*CAM_COVER)
    t_c = time.time()
    scene.render.filepath = os.path.join(RAW_DIR, "cover_raw.png")
    bpy.ops.render.render(write_still=True)
    print(f"[CYCLES] cover_raw.png (2500x1000, 72 spp) in {time.time() - t_c:.1f}s", flush=True)

    # 2. Cycles CPU + OIDN cutaway left (960x1080, 76 spp)
    configure_render(scene, "CYCLES", 960, 1080, samples=76)
    set_mode("cad_cutaway_clean")
    set_cam(*CAM_CUT_LEFT)
    t_l = time.time()
    scene.render.filepath = os.path.join(RAW_DIR, "cutaway_left_raw.png")
    bpy.ops.render.render(write_still=True)
    print(f"[CYCLES] cutaway_left_raw.png (960x1080, 76 spp) in {time.time() - t_l:.1f}s", flush=True)

    # 3. Cycles CPU + OIDN cutaway right (960x1080, 76 spp)
    set_mode("fea_stress", deform_val=1.0)
    set_cam(*CAM_CUT_RIGHT)
    t_r = time.time()
    scene.render.filepath = os.path.join(RAW_DIR, "cutaway_right_raw.png")
    bpy.ops.render.render(write_still=True)
    print(f"[CYCLES] cutaway_right_raw.png (960x1080, 76 spp) in {time.time() - t_r:.1f}s", flush=True)
    print(f"[STILLS] Total Cycles CPU stills time: {time.time() - t0:.1f}s", flush=True)


def run_video3():
    t0 = time.time()
    scene, root, cam, set_mode, upd_beads, set_cam = build_master_craft_scene()
    configure_render(scene, "EEVEE", 1920, 1080, samples=14)

    # Act 1 (0..6.0 s -> 72 unique 3D frames): Dramatic slow orbital hero reveal + Natario streamlines
    d1 = os.path.join(V3_FRAMES, "act1_hero")
    os.makedirs(d1, exist_ok=True)
    set_mode("hero_full")
    t1 = time.time()
    for i in range(72):
        u = i / 71.0
        upd_beads((u * 1.8) % 1.0)
        az = math.radians(38.0 + 26.0 * u)  # gentle steady sweep in (+X, +Y) front-upper hemisphere
        rad = 4.55
        set_cam((rad * math.cos(az), rad * math.sin(az), 1.85 - 0.18 * u), (-0.16, 0.0, 0.0), lens=40.0)
        scene.render.filepath = os.path.join(d1, f"f_{i:04d}.png")
        bpy.ops.render.render(write_still=True)
    print(f"[V3 Act 1] 72 frames in {time.time() - t1:.1f}s", flush=True)

    # Act 2 (6.0..12.5 s -> 78 unique 3D frames): 90-deg Cryostat Cutaway Macro Reveal
    # First 12 frames = full jacket at matching angle so compositor crossfades smoothly into cutaway!
    d2_full = os.path.join(V3_FRAMES, "act2_full_pre")
    d2_cut = os.path.join(V3_FRAMES, "act2_cutaway")
    os.makedirs(d2_full, exist_ok=True)
    os.makedirs(d2_cut, exist_ok=True)
    t2 = time.time()
    for i in range(78):
        u = i / 77.0
        az = math.radians(52.0 - 16.0 * u)
        rad = 3.95 - 0.35 * (0.5 - 0.5 * math.cos(math.pi * min(1.0, u * 1.4)))
        loc = (rad * math.cos(az), rad * math.sin(az), 1.72 - 0.10 * u)
        tgt = (-0.02, 0.14, 0.08)
        set_cam(loc, tgt, lens=44.0)
        if i < 16:
            set_mode("hero_full")
            upd_beads(0.5)
            scene.render.filepath = os.path.join(d2_full, f"f_{i:04d}.png")
            bpy.ops.render.render(write_still=True)
        set_mode("cad_cutaway_clean")
        scene.render.filepath = os.path.join(d2_cut, f"f_{i:04d}.png")
        bpy.ops.render.render(write_still=True)
    print(f"[V3 Act 2] 78 cutaway (+16 pre) frames in {time.time() - t2:.1f}s", flush=True)

    # Act 3 (12.5..19.0 s -> 78 unique 3D frames): Real Abaqus 20 T Lorentz Load-Path & 25x Radial Breathing Morph
    d3 = os.path.join(V3_FRAMES, "act3_fea")
    os.makedirs(d3, exist_ok=True)
    t3 = time.time()
    for i in range(78):
        u = i / 77.0
        # 0 -> 0.45: smooth Lorentz energize & radial breathing (0 -> 1.0 -> 0.25 -> 1.0), then steady peak hold!
        if u < 0.28:
            val = 0.5 - 0.5 * math.cos(math.pi * (u / 0.28))
        elif u < 0.46:
            val = 1.0 - 0.72 * (0.5 - 0.5 * math.cos(math.pi * ((u - 0.28) / 0.18)))
        elif u < 0.64:
            val = 0.28 + 0.72 * (0.5 - 0.5 * math.cos(math.pi * ((u - 0.46) / 0.18)))
        else:
            val = 1.0  # generous ~2.3 s calm hold at peak 25x radial breathing & 940.9 MPa stress!
        set_mode("fea_stress", deform_val=val)
        az = math.radians(44.0 + 12.0 * u)
        rad = 4.25
        set_cam((rad * math.cos(az), rad * math.sin(az), 1.78), (-0.10, 0.04, 0.02), lens=44.0)
        scene.render.filepath = os.path.join(d3, f"f_{i:04d}.png")
        bpy.ops.render.render(write_still=True)
    print(f"[V3 Act 3] 78 FEA morph frames in {time.time() - t3:.1f}s", flush=True)
    print(f"[VIDEO3] Total EEVEE Next render time: {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    args = parse_args()
    if args.mode == "preview":
        run_preview()
    elif args.mode == "stills":
        run_stills()
    elif args.mode == "video3":
        run_video3()
    else:
        run_stills()
        run_video3()
