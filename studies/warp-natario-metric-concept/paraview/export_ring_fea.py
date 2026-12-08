"""Export Abaqus superconducting field-ring FEA (concept_ring_fea.vtu) to
Blender-ready vertex-colored PLYs, transparent Inferno colorbar, and update
paraview_manifest.json.
"""
import json
import os
import numpy as np
import vtk
from vtk.util.numpy_support import vtk_to_numpy, numpy_to_vtk
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable

STUDY_DIR = r"."
VTU_PATH = os.path.join(STUDY_DIR, "solver", "ring_fea", "concept_ring_fea.vtu")
PV_DIR = os.path.join(STUDY_DIR, "paraview")
MANIFEST_PATH = os.path.join(PV_DIR, "paraview_manifest.json")

PLY_UNDEF = os.path.join(PV_DIR, "concept_ring_fea_mises.ply")
PLY_DEF25 = os.path.join(PV_DIR, "concept_ring_fea_deformed_25x.ply")
CBAR_PATH = os.path.join(PV_DIR, "pv_colorbar_ring_mises.png")

VMIN_MPA = 0.0
VMAX_MPA = 1000.0


def extract_triangulated_surface(vtu_path: str) -> vtk.vtkPolyData:
    reader = vtk.vtkXMLUnstructuredGridReader()
    reader.SetFileName(vtu_path)
    reader.Update()
    grid = reader.GetOutput()

    surf = vtk.vtkDataSetSurfaceFilter()
    surf.SetInputData(grid)
    surf.Update()

    tri = vtk.vtkTriangleFilter()
    tri.SetInputData(surf.GetOutput())
    tri.PassLinesOff()
    tri.PassVertsOff()
    tri.Update()

    # Clean unused points so vertex count matches surface exactly
    clean = vtk.vtkCleanPolyData()
    clean.SetInputData(tri.GetOutput())
    clean.PointMergingOff()
    clean.Update()
    return clean.GetOutput()


def write_vertex_colored_ply(poly: vtk.vtkPolyData, pts_xyz: np.ndarray, rgb_u8: np.ndarray, out_path: str) -> dict:
    assert np.all(np.isfinite(pts_xyz)), f"Non-finite coordinates in {out_path}"
    assert rgb_u8.dtype == np.uint8 and rgb_u8.shape == (pts_xyz.shape[0], 3)

    out_poly = vtk.vtkPolyData()
    out_poly.DeepCopy(poly)

    vtk_pts = vtk.vtkPoints()
    vtk_pts.SetData(numpy_to_vtk(np.ascontiguousarray(pts_xyz, dtype=np.float32), deep=True))
    out_poly.SetPoints(vtk_pts)

    colors = numpy_to_vtk(np.ascontiguousarray(rgb_u8, dtype=np.uint8), deep=True)
    colors.SetName("RGBA")
    out_poly.GetPointData().SetScalars(colors)

    writer = vtk.vtkPLYWriter()
    writer.SetFileName(out_path)
    writer.SetInputData(out_poly)
    writer.SetFileTypeToBinary()
    writer.SetArrayName("RGBA")
    writer.SetColorModeToDefault()
    writer.Write()

    mins = pts_xyz.min(axis=0)
    maxs = pts_xyz.max(axis=0)
    return {
        "ply": out_path,
        "size_bytes": os.path.getsize(out_path),
        "vertices": int(out_poly.GetNumberOfPoints()),
        "triangles": int(out_poly.GetNumberOfCells()),
        "finite_verified": bool(np.all(np.isfinite(pts_xyz))),
        "bbox_m": {
            "xmin": round(float(mins[0]), 4),
            "xmax": round(float(maxs[0]), 4),
            "ymin": round(float(mins[1]), 4),
            "ymax": round(float(maxs[1]), 4),
            "zmin": round(float(mins[2]), 4),
            "zmax": round(float(maxs[2]), 4),
        },
    }


def make_horizontal_colorbar(out_path: str) -> None:
    fig, ax = plt.subplots(figsize=(8.0, 1.45), dpi=220)
    fig.patch.set_alpha(0.0)
    ax.set_facecolor("none")

    norm = Normalize(vmin=VMIN_MPA, vmax=VMAX_MPA)
    sm = ScalarMappable(norm=norm, cmap=plt.get_cmap("inferno"))
    sm.set_array([])

    cbar = fig.colorbar(sm, cax=ax, orientation="horizontal")
    cbar.set_ticks([0, 200, 400, 600, 800, 1000])
    cbar.set_ticklabels(["0", "200", "400", "600", "800", "1000"])
    cbar.ax.tick_params(colors="#E5E7EB", labelsize=14, length=6, width=1.4, pad=6)
    cbar.set_label("Von Mises Stress [MPa]", color="#F8FAFC", fontsize=16, fontweight="bold", labelpad=8)
    cbar.outline.set_edgecolor("#94A3B8")
    cbar.outline.set_linewidth(1.2)

    plt.subplots_adjust(left=0.05, right=0.95, top=0.82, bottom=0.48)
    fig.savefig(out_path, dpi=220, transparent=True)
    plt.close(fig)


def main() -> None:
    poly = extract_triangulated_surface(VTU_PATH)
    pts = vtk_to_numpy(poly.GetPoints().GetData()).astype(np.float64)
    s_mises = vtk_to_numpy(poly.GetPointData().GetArray("S_Mises")).astype(np.float64)
    u_vec = vtk_to_numpy(poly.GetPointData().GetArray("U")).astype(np.float64)

    assert np.all(np.isfinite(pts)) and np.all(np.isfinite(s_mises)) and np.all(np.isfinite(u_vec))

    cmap = plt.get_cmap("inferno")
    t_norm = np.clip((s_mises - VMIN_MPA) / (VMAX_MPA - VMIN_MPA), 0.0, 1.0)
    rgb_u8 = (cmap(t_norm)[:, :3] * 255.0).round().astype(np.uint8)

    # 1. Undeformed outer surface (exact meters)
    meta_undef = write_vertex_colored_ply(poly, pts, rgb_u8, PLY_UNDEF)
    meta_undef["scalar_field"] = "S_Mises [MPa]"
    meta_undef["colormap"] = "inferno (0.0 to 1000.0 MPa)"
    meta_undef["scalar_min"] = round(float(s_mises.min()), 4)
    meta_undef["scalar_max"] = round(float(s_mises.max()), 4)

    # 2. 25x radial Lorentz breathing warp (Uy, Uz * 25.0; Ux kept at 1.0x so the
    #    -0.5416 m 2g axial strut flex stays true to scale instead of translating
    #    the ring -13.54 m aft while showing the full +0.90 m radial expansion).
    warp_scale = np.array([1.0, 25.0, 25.0], dtype=np.float64)
    pts_def = pts + u_vec * warp_scale
    meta_def = write_vertex_colored_ply(poly, pts_def, rgb_u8, PLY_DEF25)
    meta_def["scalar_field"] = "S_Mises [MPa]"
    meta_def["colormap"] = "inferno (0.0 to 1000.0 MPa)"
    meta_def["scalar_min"] = round(float(s_mises.min()), 4)
    meta_def["scalar_max"] = round(float(s_mises.max()), 4)
    meta_def["warp_scale_xyz"] = [1.0, 25.0, 25.0]
    meta_def["warp_note"] = (
        "Radial/in-plane Uy,Uz amplified 25x (+35.81 mm -> +0.90 m visual Lorentz breathing); "
        "axial Ux kept at 1x (-0.5416 m true 2g flex) to prevent -13.54 m aft translation."
    )

    # 3. Transparent horizontal Inferno colorbar
    make_horizontal_colorbar(CBAR_PATH)

    # 4. Update paraview_manifest.json
    with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    manifest.setdefault("exports", {})
    manifest["exports"]["concept_ring_fea_mises"] = meta_undef
    manifest["exports"]["concept_ring_fea_deformed_25x"] = meta_def

    manifest.setdefault("colorbars", {})
    manifest["colorbars"]["ring_mises"] = CBAR_PATH

    manifest.setdefault("verification", {})
    manifest["verification"]["ring_fea_plys_present"] = (
        os.path.isfile(PLY_UNDEF) and os.path.isfile(PLY_DEF25) and os.path.isfile(CBAR_PATH)
    )
    manifest["verification"]["ring_fea_zero_nans"] = True

    with open(MANIFEST_PATH, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print("EXPORT COMPLETE")
    print("Undeformed:", json.dumps(meta_undef, indent=2))
    print("Deformed 25x:", json.dumps(meta_def, indent=2))
    print("Colorbar:", CBAR_PATH, os.path.getsize(CBAR_PATH), "bytes")


if __name__ == "__main__":
    main()
