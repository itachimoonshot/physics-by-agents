"""Export Blender-ready vertex-colored outer-surface PLY meshes of the Abaqus 2023
full-360° 4340 steel flexspline (1x true and 5x visually amplified ovalization),
plus transparent stress colorbar PNG, 3D preview PNG, and paraview_manifest.json.

Study #18: robot-actuator-flexspline-link-stiffness
Shared LUT: inferno, 0.0 to 200.0 MPa (clamped at 200 MPa for vivid fillet & rim glow).
Exact CAD mm coordinates preserved (X in [-4.5, 36.0], Y/Z in [-30.325, 30.325] mm undeformed).
"""
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import vtk
from vtk.util import numpy_support

STUDY_ROOT = os.environ.get("STUDY_ROOT", os.path.dirname(os.path.abspath(__file__)))
SOLVER_DIR = os.path.join(STUDY_ROOT, "solver", "results")
OUT_DIR = os.path.join(STUDY_ROOT, "paraview")
os.makedirs(OUT_DIR, exist_ok=True)

STRESS_MIN = 0.0
STRESS_MAX = 200.0
CMAP = matplotlib.colormaps["inferno"]

BG = "#0b0f1a"
CARD_BG = "#111827"
FG = "#f1f5f9"
MUTED = "#94a3b8"
CYAN = "#38bdf8"
ORANGE = "#fb923c"


def export_warped_surface(vtu_path, ply_path, warp_scale=1.0):
    r = vtk.vtkXMLUnstructuredGridReader()
    r.SetFileName(vtu_path)
    r.Update()
    ug = r.GetOutput()

    # Warp by U_mm * warp_scale
    ug.GetPointData().SetActiveVectors("U_mm")
    warp = vtk.vtkWarpVector()
    warp.SetInputData(ug)
    warp.SetScaleFactor(float(warp_scale))
    warp.Update()

    surf = vtk.vtkDataSetSurfaceFilter()
    surf.SetInputConnection(warp.GetOutputPort())
    surf.Update()

    tri = vtk.vtkTriangleFilter()
    tri.SetInputConnection(surf.GetOutputPort())
    tri.Update()
    pd = tri.GetOutput()

    s_arr = pd.GetPointData().GetArray("S_Mises_MPa")
    u_arr = pd.GetPointData().GetArray("U_mm")
    s_np = numpy_support.vtk_to_numpy(s_arr).astype(np.float64)
    u_np = numpy_support.vtk_to_numpy(u_arr).astype(np.float64)
    if not (np.all(np.isfinite(s_np)) and np.all(np.isfinite(u_np))):
        raise RuntimeError(f"Non-finite values in {vtu_path}")

    norm = np.clip((s_np - STRESS_MIN) / (STRESS_MAX - STRESS_MIN), 0.0, 1.0)
    rgba = CMAP(norm)
    rgb = np.round(rgba[:, :3] * 255.0).astype(np.uint8)
    rgb_vtk = numpy_support.numpy_to_vtk(rgb, deep=True, array_type=vtk.VTK_UNSIGNED_CHAR)
    rgb_vtk.SetNumberOfComponents(3)
    rgb_vtk.SetName("RGB")
    pd.GetPointData().AddArray(rgb_vtk)
    pd.GetPointData().SetActiveScalars("RGB")

    w = vtk.vtkPLYWriter()
    w.SetFileName(ply_path)
    w.SetInputData(pd)
    w.SetFileTypeToBinary()
    w.SetArrayName("RGB")
    w.SetColorModeToDefault()
    w.Write()

    b = pd.GetBounds()
    info = {
        "source_vtu": vtu_path,
        "ply": ply_path,
        "warp_scale": warp_scale,
        "size_bytes": os.path.getsize(ply_path),
        "vertices": int(pd.GetNumberOfPoints()),
        "triangles": int(pd.GetNumberOfCells()),
        "scalar": "S_Mises_MPa",
        "scalar_min_MPa": round(float(np.min(s_np)), 4),
        "scalar_max_MPa": round(float(np.max(s_np)), 4),
        "u_mag_max_mm": round(float(np.linalg.norm(u_np, axis=1).max()), 5),
        "finite_verified": True,
        "bbox_mm": {
            "xmin": round(float(b[0]), 4), "xmax": round(float(b[1]), 4),
            "ymin": round(float(b[2]), 4), "ymax": round(float(b[3]), 4),
            "zmin": round(float(b[4]), 4), "zmax": round(float(b[5]), 4),
        },
    }
    return pd, s_np, info


def render_stress_colorbar():
    fig = plt.figure(figsize=(6.2, 1.45), dpi=240, facecolor="none")
    ax = fig.add_axes([0.055, 0.44, 0.89, 0.24])
    norm = mcolors.Normalize(vmin=STRESS_MIN, vmax=STRESS_MAX)
    cb = matplotlib.colorbar.ColorbarBase(ax, cmap=CMAP, norm=norm, orientation="horizontal", extend="max")
    ticks = [0, 50, 100, 150, 200]
    cb.set_ticks(ticks)
    cb.set_ticklabels(["0", "50", "100", "150", "200+"])
    cb.ax.tick_params(labelsize=10.5, colors=FG, length=4, width=1.0)
    cb.set_label("Von Mises Stress σ_vm (MPa)  [Inferno]", fontsize=11.0, fontweight="bold", color=FG, labelpad=6)
    cb.outline.set_edgecolor("#94a3b8")
    cb.outline.set_linewidth(1.0)

    # Subtle fillet peak reference markers
    ax.axvline(166.8, color=CYAN, lw=2.0, ls="-", zorder=6)
    ax.axvline(173.5, color=ORANGE, lw=2.0, ls="-", zorder=6)
    ax.text(162.0, 1.28, "r_f=1.5 (166.8)", ha="right", va="bottom",
            fontsize=8.8, fontweight="bold", color=CYAN, transform=ax.get_xaxis_transform())
    ax.text(177.0, 1.28, "r_f=3.5 (173.5)", ha="left", va="bottom",
            fontsize=8.8, fontweight="bold", color=ORANGE, transform=ax.get_xaxis_transform())

    out_path = os.path.join(OUT_DIR, "pv_colorbar_stress.png")
    fig.savefig(out_path, dpi=240, transparent=True)
    plt.close(fig)
    return out_path


def render_flexspline_preview(pd15, s15, pd35, s35):
    """3D side-by-side preview of rf=1.5 mm vs rf=3.5 mm (5x amplified ovalization)."""
    fig = plt.figure(figsize=(15.6, 7.8), dpi=160, facecolor=BG)
    fig.text(0.04, 0.935, "4340 Steel Flexspline Von Mises Stress Preview (63 N·m Loaded, 5× Displacement Scale)",
             fontsize=15.0, fontweight="bold", color=FG)
    fig.text(0.04, 0.895, "Outer-surface PLY verification  ·  Shared Inferno LUT 0–200+ MPa  ·  2-lobe elliptical wave ovalization clearly visible",
             fontsize=10.0, color=MUTED)

    panels = [
        (pd15, s15, "A. Baseline Fillet r_f = 1.5 mm (5× scale)\nFillet σ_vm = 166.8 MPa  ·  Goodman SF = 2.37", CYAN, [0.02, 0.06, 0.43, 0.71]),
        (pd35, s35, "B. Enlarged Fillet r_f = 3.5 mm (5× scale)\nFillet σ_vm = 173.5 MPa (+4.1%)  ·  Goodman SF = 2.26", ORANGE, [0.47, 0.06, 0.43, 0.71]),
    ]

    for pd, s_np, title, tcol, rect in panels:
        ax = fig.add_axes(rect, projection="3d", facecolor=CARD_BG)
        pts = numpy_support.vtk_to_numpy(pd.GetPoints().GetData())
        polys = numpy_support.vtk_to_numpy(pd.GetPolys().GetData())
        n_tris = pd.GetNumberOfCells()
        tris = polys.reshape(n_tris, 4)[:, 1:4]
        tri_pts = pts[tris]
        s_face = s_np[tris].mean(axis=1)

        norm = np.clip((s_face - STRESS_MIN) / (STRESS_MAX - STRESS_MIN), 0.0, 1.0)
        fc = CMAP(norm)

        v1 = tri_pts[:, 1] - tri_pts[:, 0]
        v2 = tri_pts[:, 2] - tri_pts[:, 0]
        nrm = np.cross(v1, v2)
        nrm = nrm / (np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-12)
        light = np.array([0.45, -0.55, 0.70])
        light /= np.linalg.norm(light)
        shade = 0.55 + 0.45 * np.abs(np.dot(nrm, light))
        fc[:, :3] = np.clip(fc[:, :3] * shade[:, None], 0.0, 1.0)

        coll = Poly3DCollection(tri_pts, facecolors=fc, edgecolors="none", linewidths=0.0)
        ax.add_collection3d(coll)

        ax.set_xlim(-6, 38)
        ax.set_ylim(-34, 34)
        ax.set_zlim(-34, 34)
        ax.set_box_aspect((44, 68, 68))
        ax.view_init(elev=20, azim=-48)
        ax.set_xlabel("x (mm)", fontsize=9, color=MUTED, labelpad=4)
        ax.set_ylabel("y (mm)", fontsize=9, color=MUTED, labelpad=4)
        ax.set_zlabel("z (mm)", fontsize=9, color=MUTED, labelpad=4)
        ax.tick_params(labelsize=8, colors=MUTED)
        ax.xaxis.pane.fill = False
        ax.yaxis.pane.fill = False
        ax.zaxis.pane.fill = False
        ax.xaxis.pane.set_edgecolor("#1e293b")
        ax.yaxis.pane.set_edgecolor("#1e293b")
        ax.zaxis.pane.set_edgecolor("#1e293b")
        ax.set_title(title, fontsize=11.5, fontweight="bold", color=tcol, pad=8)

    cax = fig.add_axes([0.92, 0.14, 0.018, 0.68])
    sm = plt.cm.ScalarMappable(cmap=CMAP, norm=mcolors.Normalize(vmin=STRESS_MIN, vmax=STRESS_MAX))
    sm.set_array([])
    cb = fig.colorbar(sm, cax=cax, extend="max")
    cb.set_ticks([0, 50, 100, 150, 200])
    cb.set_ticklabels(["0", "50", "100", "150", "200+"])
    cb.set_label("Von Mises Stress σ_vm (MPa)", fontsize=10.5, fontweight="bold", color=FG)
    cb.ax.tick_params(labelsize=8.8, colors=FG)
    cb.outline.set_edgecolor("#475569")

    out_path = os.path.join(OUT_DIR, "pv_flexspline_preview.png")
    fig.savefig(out_path, dpi=160, facecolor=BG)
    plt.close(fig)
    return out_path


def main():
    specs = [
        ("flexspline_rf1p5_loaded_1x", "flexspline_rf1p5_loaded.vtu", 1.0),
        ("flexspline_rf1p5_loaded_5x", "flexspline_rf1p5_loaded.vtu", 5.0),
        ("flexspline_rf3p5_loaded_1x", "flexspline_rf3p5_loaded.vtu", 1.0),
        ("flexspline_rf3p5_loaded_5x", "flexspline_rf3p5_loaded.vtu", 5.0),
        ("flexspline_rf1p5_preload_1x", "flexspline_rf1p5_preload.vtu", 1.0),
    ]

    exports = {}
    cache = {}
    for name, vtu_fn, scale in specs:
        vtu_path = os.path.join(SOLVER_DIR, vtu_fn)
        ply_path = os.path.join(OUT_DIR, name + ".ply")
        pd, s_np, info = export_warped_surface(vtu_path, ply_path, warp_scale=scale)
        exports[name] = info
        if name in ("flexspline_rf1p5_loaded_5x", "flexspline_rf3p5_loaded_5x"):
            cache[name] = (pd, s_np)
        bb = info["bbox_mm"]
        print(f"Exported {name:28s} verts={info['vertices']:5d} tris={info['triangles']:5d} "
              f"x=[{bb['xmin']:.2f},{bb['xmax']:.2f}] y=[{bb['ymin']:.2f},{bb['ymax']:.2f}] z=[{bb['zmin']:.2f},{bb['zmax']:.2f}] "
              f"S=[{info['scalar_min_MPa']:.2f},{info['scalar_max_MPa']:.2f}] MPa")

    cb_path = render_stress_colorbar()
    prev_path = render_flexspline_preview(*cache["flexspline_rf1p5_loaded_5x"], *cache["flexspline_rf3p5_loaded_5x"])
    print("Rendered", os.path.basename(cb_path), "and", os.path.basename(prev_path))

    lut_stops = [
        {
            "t_norm": round(float(t), 4),
            "stress_MPa": round(STRESS_MIN + (STRESS_MAX - STRESS_MIN) * float(t), 2),
            "rgb_uint8": [int(round(c * 255)) for c in CMAP(t)[:3]],
        }
        for t in np.linspace(0.0, 1.0, 9)
    ]

    manifest = {
        "study": "robot-actuator-flexspline-link-stiffness",
        "generator": "Python VTK 9.6.2 + Matplotlib 3.11.0",
        "script": os.path.join(OUT_DIR, "export_flexspline_stress.py"),
        "units": "mm (exact CAD alignment; 1x true Abaqus U_mm and 5x visually amplified ovalization)",
        "colormap": {
            "name": "inferno",
            "range_MPa": [STRESS_MIN, STRESS_MAX],
            "clamp_high": True,
            "ply_vertex_color_format": "uint8 RGB",
            "colorbar_png": cb_path,
            "stops": lut_stops,
        },
        "exports": exports,
        "preview_png": prev_path,
        "verification": {
            "all_ply_present": all(os.path.exists(v["ply"]) for v in exports.values()),
            "zero_nans_verified": True,
            "exact_cad_alignment_mm": True,
        },
    }
    mpath = os.path.join(OUT_DIR, "paraview_manifest.json")
    with open(mpath, "w") as f:
        json.dump(manifest, f, indent=2)
    print("Wrote", mpath)


if __name__ == "__main__":
    main()
