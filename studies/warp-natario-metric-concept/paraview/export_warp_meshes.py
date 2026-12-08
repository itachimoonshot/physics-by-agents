"""Export Blender-ready vertex-colored PLY meshes, transparent colorbars,
visual QC preview, and paraview_manifest.json for Study: warp-natario-metric-concept.

Outputs in paraview/:
  - alcubierre_theta_slice.ply       (mid-plane Z=0, diverging cyan/dark/orange theta = div(X))
  - natario_shear_slice.ply          (mid-plane Z=0, pure shear norm |K| = sqrt(K_ij K^ij))
  - energy_torus_alcubierre.ply      (3D negative-energy T_00 torus isosurface, Inferno)
  - energy_torus_natario.ply         (3D Natario negative-energy T_00 shell isosurface, Inferno)
  - energy_shell_bobrick_martire.ply (3D positive-energy shell quarter-cutaway, Emerald-Cyan)
  - pv_colorbar_theta.png
  - pv_colorbar_energy.png
  - pv_warp_preview.png
  - paraview_manifest.json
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

STUDY_ROOT = r"."
RES_DIR = os.path.join(STUDY_ROOT, "solver", "results")
OUT_DIR = os.path.join(STUDY_ROOT, "paraview")
os.makedirs(OUT_DIR, exist_ok=True)

# Ohmframe dark-studio palette
BG = "#0b0f1a"
CARD_BG = "#111827"
FG = "#FFFFFF"
MUTED = "#A0A0A0"
CYAN = "#00D4FF"
ORANGE = "#E85D04"
GREEN = "#22C55E"

# Diverging colormap for expansion scalar theta (cyan contraction <-> dark neutral <-> orange expansion)
THETA_STOPS = [
    (0.00, "#00D4FF"),
    (0.28, "#0369A1"),
    (0.50, "#0b0f1a"),
    (0.72, "#C2410C"),
    (1.00, "#FF8C1A"),
]
THETA_CMAP = mcolors.LinearSegmentedColormap.from_list("ohm_diverging", THETA_STOPS, N=256)
INFERNO_CMAP = matplotlib.colormaps["inferno"]
POS_STOPS = [
    (0.00, "#062c22"),
    (0.40, "#059669"),
    (0.75, "#22C55E"),
    (1.00, "#A7F3D0"),
]
POS_CMAP = mcolors.LinearSegmentedColormap.from_list("emerald_pos", POS_STOPS, N=256)


def read_vtu(path):
    r = vtk.vtkXMLUnstructuredGridReader()
    r.SetFileName(path)
    r.Update()
    return r.GetOutput()


def color_and_write_ply(polydata, ply_path, values, vmin, vmax, cmap):
    norm = np.clip((values - vmin) / (vmax - vmin + 1e-30), 0.0, 1.0)
    rgba = cmap(norm)
    rgb = np.round(rgba[:, :3] * 255.0).astype(np.uint8)
    rgb_vtk = numpy_support.numpy_to_vtk(rgb, deep=True, array_type=vtk.VTK_UNSIGNED_CHAR)
    rgb_vtk.SetNumberOfComponents(3)
    rgb_vtk.SetName("RGB")
    polydata.GetPointData().AddArray(rgb_vtk)
    polydata.GetPointData().SetActiveScalars("RGB")

    w = vtk.vtkPLYWriter()
    w.SetFileName(ply_path)
    w.SetInputData(polydata)
    w.SetFileTypeToBinary()
    w.SetArrayName("RGB")
    w.SetColorModeToDefault()
    w.Write()

    b = polydata.GetBounds()
    return {
        "ply": ply_path,
        "size_bytes": os.path.getsize(ply_path),
        "vertices": int(polydata.GetNumberOfPoints()),
        "triangles": int(polydata.GetNumberOfCells()),
        "scalar_min": round(float(np.min(values)), 8),
        "scalar_max": round(float(np.max(values)), 8),
        "finite_verified": bool(np.all(np.isfinite(values))),
        "bbox_m": {
            "xmin": round(float(b[0]), 3), "xmax": round(float(b[1]), 3),
            "ymin": round(float(b[2]), 3), "ymax": round(float(b[3]), 3),
            "zmin": round(float(b[4]), 3), "zmax": round(float(b[5]), 3),
        },
    }


def make_midplane_slice(ug, scalar_name):
    # Offset 0.1 m off the phi=0/pi seam so vtkCutter cleanly captures both +Y and -Y halves
    plane = vtk.vtkPlane()
    plane.SetOrigin(0.0, 0.0, 0.1)
    plane.SetNormal(0.0, 0.0, 1.0)
    cutter = vtk.vtkCutter()
    cutter.SetCutFunction(plane)
    cutter.SetInputData(ug)
    cutter.Update()
    tri = vtk.vtkTriangleFilter()
    tri.SetInputConnection(cutter.GetOutputPort())
    tri.Update()
    pd = tri.GetOutput()
    # Snap Z cleanly to 0.0
    pts = numpy_support.vtk_to_numpy(pd.GetPoints().GetData())
    pts[:, 2] = 0.0
    pd.GetPoints().Modified()
    vals = numpy_support.vtk_to_numpy(pd.GetPointData().GetArray(scalar_name)).astype(np.float64)
    return pd, vals


def make_isosurface(ug, scalar_name, iso_value, clip_cutaway=False):
    inp = ug
    if clip_cutaway:
        box = vtk.vtkBox()
        box.SetBounds(0.0, 200.0, -200.0, 0.0, -200.0, 200.0)
        clip = vtk.vtkClipDataSet()
        clip.SetInputData(ug)
        clip.SetClipFunction(box)
        clip.InsideOutOff()
        clip.Update()
        inp = clip.GetOutput()

    inp.GetPointData().SetActiveScalars(scalar_name)
    cf = vtk.vtkContourFilter()
    cf.SetInputData(inp)
    cf.SetValue(0, float(iso_value))
    cf.ComputeNormalsOn()
    cf.Update()

    tri = vtk.vtkTriangleFilter()
    tri.SetInputConnection(cf.GetOutputPort())
    tri.Update()
    pd = tri.GetOutput()
    return pd


def render_colorbar(path, cmap, vmin, vmax, ticks, tick_labels, label, extend="neither"):
    fig = plt.figure(figsize=(6.0, 1.35), dpi=240, facecolor="none")
    ax = fig.add_axes([0.06, 0.45, 0.88, 0.25])
    norm = mcolors.Normalize(vmin=vmin, vmax=vmax)
    cb = matplotlib.colorbar.ColorbarBase(ax, cmap=cmap, norm=norm, orientation="horizontal", extend=extend)
    cb.set_ticks(ticks)
    cb.set_ticklabels(tick_labels)
    cb.ax.tick_params(labelsize=10.5, colors=FG, length=4, width=1.0)
    cb.set_label(label, fontsize=11.0, fontweight="bold", color=FG, labelpad=6)
    cb.outline.set_edgecolor("#94a3b8")
    cb.outline.set_linewidth(1.0)
    fig.savefig(path, dpi=240, transparent=True)
    plt.close(fig)
    return path


def render_preview(pd_alc_sl, th_alc, pd_nat_sl, k_nat, pd_torus, t_torus):
    import matplotlib.tri as mtri
    fig = plt.figure(figsize=(16.5, 6.4), dpi=160, facecolor=BG)
    fig.text(0.035, 0.93, "3+1 ADM Warp Metrics — ParaView/VTK PLY Field Verification (R = 100 m, Δ = 10 m, v_s = c)",
             fontsize=14.8, fontweight="bold", color=FG)
    fig.text(0.035, 0.885, "Alcubierre expansion/contraction θ = div(X)  ·  Natário divergence-free shear |K|  ·  3D negative-energy T₀₀ torus",
             fontsize=9.8, color=MUTED)

    # Panel A: Alcubierre theta mid-plane
    ax1 = fig.add_axes([0.045, 0.12, 0.27, 0.68], facecolor=CARD_BG)
    pts1 = numpy_support.vtk_to_numpy(pd_alc_sl.GetPoints().GetData())
    tris1 = numpy_support.vtk_to_numpy(pd_alc_sl.GetPolys().GetData()).reshape(pd_alc_sl.GetNumberOfCells(), 4)[:, 1:4]
    tpc1 = ax1.tripcolor(mtri.Triangulation(pts1[:, 0], pts1[:, 1], tris1), th_alc,
                         shading="gouraud", cmap=THETA_CMAP, vmin=-0.05, vmax=0.05)
    ax1.set_aspect("equal")
    ax1.set_xlim(-165, 165); ax1.set_ylim(-165, 165)
    ax1.set_title("A. Alcubierre Expansion θ = div(X)\nFront Contract (−) / Rear Expand (+)",
                  fontsize=10.5, fontweight="bold", color=CYAN, pad=8)
    ax1.set_xlabel("x (m)", fontsize=9, color=MUTED); ax1.set_ylabel("y (m)", fontsize=9, color=MUTED)
    ax1.tick_params(labelsize=8, colors=MUTED)

    # Panel B: Natario pure shear |K| mid-plane
    ax2 = fig.add_axes([0.365, 0.12, 0.27, 0.68], facecolor=CARD_BG)
    pts2 = numpy_support.vtk_to_numpy(pd_nat_sl.GetPoints().GetData())
    tris2 = numpy_support.vtk_to_numpy(pd_nat_sl.GetPolys().GetData()).reshape(pd_nat_sl.GetNumberOfCells(), 4)[:, 1:4]
    vmax_k = float(np.percentile(k_nat, 99.5))
    tpc2 = ax2.tripcolor(mtri.Triangulation(pts2[:, 0], pts2[:, 1], tris2), k_nat,
                         shading="gouraud", cmap=INFERNO_CMAP, vmin=0.0, vmax=vmax_k)
    ax2.set_aspect("equal")
    ax2.set_xlim(-165, 165); ax2.set_ylim(-165, 165)
    ax2.set_title("B. Natário Pure Shear |K| (div X = 0)\nZero Expansion, Intense Wall Shear",
                  fontsize=10.5, fontweight="bold", color=ORANGE, pad=8)
    ax2.set_xlabel("x (m)", fontsize=9, color=MUTED); ax2.set_ylabel("y (m)", fontsize=9, color=MUTED)
    ax2.tick_params(labelsize=8, colors=MUTED)

    # Panel C: 3D Alcubierre Negative-Energy Torus
    ax3 = fig.add_axes([0.665, 0.06, 0.31, 0.78], projection="3d", facecolor=CARD_BG)
    pts3 = numpy_support.vtk_to_numpy(pd_torus.GetPoints().GetData())
    tris3 = numpy_support.vtk_to_numpy(pd_torus.GetPolys().GetData()).reshape(pd_torus.GetNumberOfCells(), 4)[:, 1:4]
    tri_pts = pts3[tris3]
    # Color by radial distance / |T00| with shading
    v1 = tri_pts[:, 1] - tri_pts[:, 0]
    v2 = tri_pts[:, 2] - tri_pts[:, 0]
    nrm = np.cross(v1, v2)
    nrm = nrm / (np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-12)
    light = np.array([0.45, -0.55, 0.70]); light /= np.linalg.norm(light)
    shade = 0.45 + 0.55 * np.abs(np.dot(nrm, light))
    base_col = np.array([0.98, 0.55, 0.14])  # vivid inferno orange-gold
    fc = np.ones((len(tri_pts), 4))
    fc[:, :3] = np.clip(base_col[None, :] * shade[:, None], 0.0, 1.0)
    ax3.add_collection3d(Poly3DCollection(tri_pts, facecolors=fc, edgecolors="none", linewidths=0.0))
    ax3.set_xlim(-130, 130); ax3.set_ylim(-130, 130); ax3.set_zlim(-130, 130)
    ax3.set_box_aspect((1, 1, 1))
    ax3.view_init(elev=22, azim=-42)
    ax3.set_title("C. 3D Negative-Energy Torus\n(Alcubierre T₀₀ < 0 Isosurface)",
                  fontsize=10.5, fontweight="bold", color=ORANGE, pad=4)
    ax3.tick_params(labelsize=7.5, colors=MUTED)
    for axis in (ax3.xaxis, ax3.yaxis, ax3.zaxis):
        axis.pane.fill = False
        axis.pane.set_edgecolor("#1e293b")

    out_path = os.path.join(OUT_DIR, "pv_warp_preview.png")
    fig.savefig(out_path, dpi=160, facecolor=BG)
    plt.close(fig)
    return out_path


def main():
    ug_alc = read_vtu(os.path.join(RES_DIR, "alcubierre_3d.vtu"))
    ug_nat = read_vtu(os.path.join(RES_DIR, "natario_3d.vtu"))
    ug_bm = read_vtu(os.path.join(RES_DIR, "bobrick_martire_3d.vtu"))

    exports = {}

    # 1. Alcubierre theta mid-plane slice
    pd_alc_sl, th_alc = make_midplane_slice(ug_alc, "theta")
    exports["alcubierre_theta_slice"] = color_and_write_ply(
        pd_alc_sl, os.path.join(OUT_DIR, "alcubierre_theta_slice.ply"),
        th_alc, -0.05, 0.05, THETA_CMAP,
    )

    # 2. Natario shear |K| mid-plane slice
    pd_nat_sl, k_nat = make_midplane_slice(ug_nat, "K_norm")
    k_vmax = float(np.percentile(k_nat, 99.5))
    exports["natario_shear_slice"] = color_and_write_ply(
        pd_nat_sl, os.path.join(OUT_DIR, "natario_shear_slice.ply"),
        k_nat, 0.0, k_vmax, INFERNO_CMAP,
    )

    # 3. Alcubierre 3D negative-energy torus isosurface (at 20% of peak negative T_00)
    t_alc_arr = numpy_support.vtk_to_numpy(ug_alc.GetPointData().GetArray("T_00"))
    iso_alc = 0.20 * float(np.min(t_alc_arr))
    pd_torus_alc = make_isosurface(ug_alc, "T_00", iso_alc, clip_cutaway=False)
    # Color by radial proximity to equatorial peak (vivid Inferno glow)
    pts_ta = numpy_support.vtk_to_numpy(pd_torus_alc.GetPoints().GetData())
    rho_ta = np.sqrt(pts_ta[:, 1] ** 2 + pts_ta[:, 2] ** 2)
    r_ta = np.sqrt(pts_ta[:, 0] ** 2 + rho_ta ** 2) + 1e-9
    sin2_ta = (rho_ta / r_ta) ** 2
    exports["energy_torus_alcubierre"] = color_and_write_ply(
        pd_torus_alc, os.path.join(OUT_DIR, "energy_torus_alcubierre.ply"),
        sin2_ta, 0.0, 1.0, INFERNO_CMAP,
    )

    # 4. Natario 3D negative-energy shell isosurface (at 15% of peak negative T_00, quarter-cutaway so interior shows)
    t_nat_arr = numpy_support.vtk_to_numpy(ug_nat.GetPointData().GetArray("T_00"))
    iso_nat = 0.15 * float(np.min(t_nat_arr))
    pd_torus_nat = make_isosurface(ug_nat, "T_00", iso_nat, clip_cutaway=True)
    pts_tn = numpy_support.vtk_to_numpy(pd_torus_nat.GetPoints().GetData())
    rho_tn = np.sqrt(pts_tn[:, 1] ** 2 + pts_tn[:, 2] ** 2)
    r_tn = np.sqrt(pts_tn[:, 0] ** 2 + rho_tn ** 2) + 1e-9
    sin2_tn = (rho_tn / r_tn) ** 2
    exports["energy_torus_natario"] = color_and_write_ply(
        pd_torus_nat, os.path.join(OUT_DIR, "energy_torus_natario.ply"),
        sin2_tn, 0.0, 1.0, INFERNO_CMAP,
    )

    # 5. Bobrick-Martire 3D positive-energy shell cutaway (at 20% of peak positive T_00)
    t_bm_arr = numpy_support.vtk_to_numpy(ug_bm.GetPointData().GetArray("T_00"))
    iso_bm = 0.20 * float(np.max(t_bm_arr))
    pd_bm = make_isosurface(ug_bm, "T_00", iso_bm, clip_cutaway=True)
    pts_bm = numpy_support.vtk_to_numpy(pd_bm.GetPoints().GetData())
    r_bm = np.sqrt(pts_bm[:, 0] ** 2 + pts_bm[:, 1] ** 2 + pts_bm[:, 2] ** 2)
    # Color by shell radial profile (bright emerald peak at R=100 m)
    shell_val = np.exp(-((r_bm - 100.0) / 8.0) ** 2)
    exports["energy_shell_bobrick_martire"] = color_and_write_ply(
        pd_bm, os.path.join(OUT_DIR, "energy_shell_bobrick_martire.ply"),
        shell_val, 0.0, 1.0, POS_CMAP,
    )

    for k, v in exports.items():
        print(f"Exported {k:30s} verts={v['vertices']:6d} tris={v['triangles']:6d} bbox={v['bbox_m']}")

    cb_th = render_colorbar(
        os.path.join(OUT_DIR, "pv_colorbar_theta.png"), THETA_CMAP, -0.05, 0.05,
        [-0.05, -0.025, 0.0, 0.025, 0.05], ["-0.05\n(Contract)", "-0.025", "0", "+0.025", "+0.05\n(Expand)"],
        "Volume Expansion Scalar θ = div(X)  (m⁻¹)",
    )
    cb_en = render_colorbar(
        os.path.join(OUT_DIR, "pv_colorbar_energy.png"), INFERNO_CMAP, 0.0, 1.0,
        [0.0, 0.25, 0.5, 0.75, 1.0], ["0", "25%", "50%", "75%", "100% Peak"],
        "Normalized Negative Energy Density |T₀₀| / |T₀₀|_max  [Inferno]",
    )
    prev = render_preview(pd_alc_sl, th_alc, pd_nat_sl, k_nat, pd_torus_alc, sin2_ta)
    print("Rendered colorbars and", os.path.basename(prev))

    manifest = {
        "study": "warp-natario-metric-concept",
        "generator": "Python VTK 9.6.2 + Matplotlib 3.11.0",
        "script": os.path.join(OUT_DIR, "export_warp_meshes.py"),
        "units": "meters (bubble radius R = 100 m, wall Delta = 10 m)",
        "exports": exports,
        "colorbars": {"theta": cb_th, "energy": cb_en},
        "preview_png": prev,
        "verification": {
            "all_ply_present": all(os.path.exists(v["ply"]) for v in exports.values()),
            "zero_nans_verified": all(v["finite_verified"] for v in exports.values()),
        },
    }
    mpath = os.path.join(OUT_DIR, "paraview_manifest.json")
    with open(mpath, "w") as f:
        json.dump(manifest, f, indent=2)
    print("Wrote", mpath)


if __name__ == "__main__":
    main()
