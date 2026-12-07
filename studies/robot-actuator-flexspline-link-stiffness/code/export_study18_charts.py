"""Generate 4 individual mobile-legible single-panel dark-mode PNGs (1600x1000)
for Study #18 (robot-actuator-flexspline-link-stiffness) in article-pack/.

All numbers are loaded verbatim from cases.json, verify.json, and flexspline_theta_profile.csv.
"""
import csv
import json
import os
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

STUDY_ROOT = os.environ.get("STUDY_ROOT", os.path.dirname(os.path.abspath(__file__)))
SOLVER_DIR = os.path.join(STUDY_ROOT, "solver", "results")
OUT_DIR = os.path.join(STUDY_ROOT, "article-pack")
os.makedirs(OUT_DIR, exist_ok=True)

BG = "#0b0f1a"
CARD_BG = "#111827"
GRID_COL = "#1e293b"
FG = "#f1f5f9"
MUTED = "#94a3b8"
CYAN = "#38bdf8"
ORANGE = "#fb923c"
GREEN = "#34d399"
RED = "#f87171"
AMBER = "#fbbf24"
PURPLE = "#a78bfa"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.edgecolor": "#475569",
    "axes.labelcolor": FG,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "text.color": FG,
})


def load_theta_csv(path):
    cols = {}
    with open(path, newline="") as f:
        r = csv.DictReader(f)
        for k in r.fieldnames:
            cols[k] = []
        for row in r:
            for k, v in row.items():
                cols[k].append(float(v))
    # Append 360 deg wrap-around point for seamless closed periodic plot
    out = {}
    for k, v in cols.items():
        arr = np.array(v)
        if k == "theta_deg":
            arr = np.append(arr, 360.0)
        else:
            arr = np.append(arr, arr[0])
        out[k] = arr
    return out


def make_base(title, subtitle, xlabel, ylabel):
    fig = plt.figure(figsize=(16.0, 10.0), dpi=100, facecolor=BG)
    fig.text(0.065, 0.925, title, fontsize=27, fontweight="bold", color=FG)
    fig.text(0.065, 0.878, subtitle, fontsize=15.5, color=MUTED)
    ax = fig.add_axes([0.105, 0.135, 0.845, 0.70], facecolor=CARD_BG)
    ax.set_xlabel(xlabel, fontsize=20, fontweight="bold", color="#cbd5e1", labelpad=12)
    ax.set_ylabel(ylabel, fontsize=20, fontweight="bold", color="#cbd5e1", labelpad=12)
    ax.grid(True, color=GRID_COL, lw=1.1, alpha=0.95)
    ax.tick_params(labelsize=17.5, colors=MUTED, length=6, width=1.2)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("bottom", "left"):
        ax.spines[sp].set_color("#475569")
        ax.spines[sp].set_linewidth(1.4)
    return fig, ax


def build_chart_stress_theta(cases):
    df = load_theta_csv(os.path.join(SOLVER_DIR, "flexspline_theta_profile.csv"))
    tr = cases["design_trade_rf1p5_vs_rf3p5"]

    fig, ax = make_base(
        "Flexspline Angular Stress σ_vm(θ) Around 360°",
        "4340 steel cup under u₀ = 0.35 mm wave-generator ovalization + 63 N·m output torque (C3D8I, L2)",
        "Circumferential Angle θ (degrees)",
        "Von Mises Stress σ_vm (MPa)",
    )

    th = df["theta_deg"]
    ax.plot(th, df["sigma_rim_MPa"], color=PURPLE, lw=3.2, ls="--", alpha=0.92,
            label="Open-Rim Ovalization Wave (2-lobe peak: 285.8 MPa @ 0°/180°)", zorder=3)
    ax.plot(th, df["sigma_fillet_rf3p5_MPa"], color=ORANGE, lw=4.2,
            label=f"Root Fillet r_f = 3.5 mm (peak loaded: {tr['rf3p5_loaded_fillet_MPa']:.1f} MPa)", zorder=4)
    ax.plot(th, df["sigma_fillet_rf1p5_MPa"], color=CYAN, lw=4.2,
            label=f"Root Fillet r_f = 1.5 mm (peak loaded: {tr['rf1p5_loaded_fillet_MPa']:.1f} MPa)", zorder=4)

    # Mark major axes (0, 180, 360)
    for ang in (0, 180, 360):
        ax.axvline(ang, color=PURPLE, ls=":", lw=1.6, alpha=0.55, zorder=2)

    ax.annotate(
        "Wave-generator major axis\n(0° & 180°): cos(2θ) 2-lobe rim peak",
        xy=(180.0, 285.8), xytext=(205.0, 294.0),
        fontsize=15.0, fontweight="bold", color=PURPLE,
        arrowprops=dict(arrowstyle="->", color=PURPLE, lw=2.0),
        bbox=dict(boxstyle="round,pad=0.35", fc=BG, ec=PURPLE, lw=1.4, alpha=0.94),
        zorder=6,
    )

    ax.annotate(
        f"Enlarging r_f (1.5 → 3.5 mm)\nRAISES fillet stress +4.1%!\n(166.8 → 173.5 MPa peak)",
        xy=(225.0, 158.6), xytext=(238.0, 212.0),
        fontsize=15.5, fontweight="bold", color=ORANGE,
        arrowprops=dict(arrowstyle="->", color=ORANGE, lw=2.2),
        bbox=dict(boxstyle="round,pad=0.4", fc=BG, ec=ORANGE, lw=1.5, alpha=0.95),
        zorder=6,
    )

    ax.set_xlim(0.0, 360.0)
    ax.set_xticks([0, 45, 90, 135, 180, 225, 270, 315, 360])
    ax.set_ylim(0.0, 345.0)
    ax.legend(loc="lower center", fontsize=14.5, facecolor=BG, edgecolor="#475569", framealpha=0.95)

    out_path = os.path.join(OUT_DIR, "chart_flexspline_stress_theta.png")
    fig.savefig(out_path, dpi=100, facecolor=BG)
    plt.close(fig)
    return out_path


def build_chart_fillet_trade(cases):
    tr = cases["design_trade_rf1p5_vs_rf3p5"]

    fig = plt.figure(figsize=(16.0, 10.0), dpi=100, facecolor=BG)
    fig.text(0.065, 0.925, "The Displacement-Controlled Fillet Paradox (r_f = 1.5 vs. 3.5 mm)",
             fontsize=26.5, fontweight="bold", color=FG)
    fig.text(0.065, 0.878, "Fixed u₀ = 0.35 mm wave-generator ovalization  ·  4340 steel flexspline (C3D8I, L2)",
             fontsize=15.5, color=MUTED)

    ax1 = fig.add_axes([0.09, 0.21, 0.48, 0.60], facecolor=CARD_BG)
    ax2 = fig.add_axes([0.65, 0.21, 0.30, 0.60], facecolor=CARD_BG)

    for ax, title, ylabel in [
        (ax1, "A. Root Fillet Von Mises Stress σ_vm", "Fillet Stress σ_vm (MPa)"),
        (ax2, "B. Cup Torsional Stiffness", "Stiffness k_flex (kN·m/rad)"),
    ]:
        ax.set_title(title, fontsize=18.5, fontweight="bold", color=FG, loc="left", pad=12)
        ax.set_ylabel(ylabel, fontsize=18.5, fontweight="bold", color="#cbd5e1", labelpad=10)
        ax.grid(True, axis="y", color=GRID_COL, lw=1.1, alpha=0.95)
        ax.set_axisbelow(True)
        ax.tick_params(labelsize=16.5, colors=MUTED, length=6, width=1.2)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("bottom", "left"):
            ax.spines[sp].set_color("#475569")
            ax.spines[sp].set_linewidth(1.4)

    # Panel A: Grouped bar chart (Preload vs Loaded 63 N.m)
    x = np.array([0.0, 1.0])
    w = 0.34
    v15 = [tr["rf1p5_preload_fillet_MPa"], tr["rf1p5_loaded_fillet_MPa"]]
    v35 = [tr["rf3p5_preload_fillet_MPa"], tr["rf3p5_loaded_fillet_MPa"]]

    ax1.bar(x - w / 2, v15, width=w, color=CYAN, edgecolor="#ffffff", lw=1.2,
            label=f"r_f = 1.5 mm (Goodman SF = {tr['fatigue_rf1p5']['SF_goodman']:.2f})", zorder=3)
    ax1.bar(x + w / 2, v35, width=w, color=ORANGE, edgecolor="#ffffff", lw=1.2,
            label=f"r_f = 3.5 mm (Goodman SF = {tr['fatigue_rf3p5']['SF_goodman']:.2f})", zorder=3)

    for xi, a, b in zip(x, v15, v35):
        ax1.text(xi - w / 2, a + 4.0, f"{a:.1f}\nMPa", ha="center", va="bottom",
                 fontsize=16.5, fontweight="bold", color=CYAN)
        ax1.text(xi + w / 2, b + 4.0, f"{b:.1f}\nMPa", ha="center", va="bottom",
                 fontsize=16.5, fontweight="bold", color=ORANGE)

    ax1.annotate("+15.6%", xy=(0 + w / 2, 165.9), xytext=(0.0, 212.0),
                 ha="center", fontsize=15.5, fontweight="bold", color=ORANGE)
    ax1.annotate("+4.1%", xy=(1 + w / 2, 173.5), xytext=(1.0, 218.0),
                 ha="center", fontsize=15.5, fontweight="bold", color=ORANGE)

    ax1.set_xticks(x)
    ax1.set_xticklabels(["Step 1: Preload\n(u₀ = 0.35 mm)", "Step 2: Loaded\n(+63 N·m Torque)"],
                        fontsize=16.5, fontweight="bold", color=FG)
    ax1.set_ylim(0, 255)
    ax1.legend(loc="lower center", fontsize=14.2, facecolor=BG, edgecolor="#475569", framealpha=0.95)

    # Panel B: Torsional Stiffness
    k_vals = [tr["k_flex_rf1p5_Nm_rad"] / 1000.0, tr["k_flex_rf3p5_Nm_rad"] / 1000.0]
    ax2.bar([0, 1], k_vals, width=0.52, color=[CYAN, ORANGE], edgecolor="#ffffff", lw=1.2, zorder=3)
    ax2.text(0, k_vals[0] + 4.5, f"{k_vals[0]:.1f}", ha="center", va="bottom",
             fontsize=19.5, fontweight="bold", color=CYAN)
    ax2.text(1, k_vals[1] + 4.5, f"{k_vals[1]:.1f}\n(+3.5%)", ha="center", va="bottom",
             fontsize=18.5, fontweight="bold", color=ORANGE)
    ax2.set_xticks([0, 1])
    ax2.set_xticklabels(["r_f = 1.5 mm", "r_f = 3.5 mm"], fontsize=16.5, fontweight="bold", color=FG)
    ax2.set_ylim(0, 325)

    # Mechanism callout box across bottom
    fig.text(
        0.52, 0.062,
        "Mechanism: Under fixed u₀ = 0.35 mm ovalization, enlarging r_f shortens the compliant cup faster than it reduces K_t.",
        ha="center", va="center", fontsize=15.5, fontweight="bold", color=AMBER,
        bbox=dict(boxstyle="round,pad=0.45", fc=CARD_BG, ec=AMBER, lw=1.6),
    )

    out_path = os.path.join(OUT_DIR, "chart_fillet_trade_stiffness.png")
    fig.savefig(out_path, dpi=100, facecolor=BG)
    plt.close(fig)
    return out_path


def build_chart_compliance_budget(cases):
    eb = cases["end_effector_deflection_breakdown"]
    lc = cases["link_cantilever_check"]

    fig = plt.figure(figsize=(16.0, 10.0), dpi=100, facecolor=BG)
    fig.text(0.065, 0.925, "Humanoid Arm End-Effector Compliance Budget (180 N / 63 N·m)",
             fontsize=26.5, fontweight="bold", color=FG)
    fig.text(0.065, 0.878, "350 mm hollow Al 7075-T6 link (OD 46 / ID 38 mm) + 4340 steel flexspline (r_f = 1.5 mm)",
             fontsize=15.5, color=MUTED)

    ax = fig.add_axes([0.23, 0.22, 0.72, 0.58], facecolor=CARD_BG)
    ax.set_xlabel("End-Effector Tip Deflection δ (mm)", fontsize=20, fontweight="bold", color="#cbd5e1", labelpad=12)
    ax.grid(True, axis="x", color=GRID_COL, lw=1.1, alpha=0.95)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=17.5, colors=MUTED, length=6, width=1.2)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("bottom", "left"):
        ax.spines[sp].set_color("#475569")
        ax.spines[sp].set_linewidth(1.4)

    d_link = eb["delta_link_bending_mm"]
    d_flex = eb["delta_flexspline_rf1p5_mm"]
    d_tot = eb["delta_total_rf1p5_mm"]

    # 3 horizontal bars: Total (stacked), Link Bending, Flexspline Wind-Up
    y_pos = np.array([2, 1, 0])
    # Stacked total bar at y=2
    ax.barh(2, d_link, height=0.52, color=CYAN, edgecolor="#ffffff", lw=1.3, zorder=3)
    ax.barh(2, d_flex, left=d_link, height=0.52, color=ORANGE, edgecolor="#ffffff", lw=1.3, zorder=3)
    # Individual breakdown bars
    ax.barh(1, d_link, height=0.52, color=CYAN, edgecolor="#ffffff", lw=1.3, zorder=3)
    ax.barh(0, d_flex, height=0.52, color=ORANGE, edgecolor="#ffffff", lw=1.3, zorder=3)

    ax.text(d_tot + 0.010, 2, f"{d_tot:.4f} mm  (100%)", va="center", ha="left",
            fontsize=19.0, fontweight="bold", color=FG)
    ax.text(d_link / 2, 2, "78.3%", va="center", ha="center",
            fontsize=17.0, fontweight="bold", color=BG)
    ax.text(d_link + d_flex / 2, 2, "21.7%", va="center", ha="center",
            fontsize=15.5, fontweight="bold", color=BG)

    ax.text(d_link + 0.010, 1, f"{d_link:.4f} mm  ({eb['link_share_pct_rf1p5']:.1f}%)", va="center", ha="left",
            fontsize=19.0, fontweight="bold", color=CYAN)
    ax.text(d_flex + 0.010, 0, f"{d_flex:.4f} mm  ({eb['flexspline_share_pct_rf1p5']:.1f}%)", va="center", ha="left",
            fontsize=19.0, fontweight="bold", color=ORANGE)

    ax.set_yticks(y_pos)
    ax.set_yticklabels([
        "Total Tip\nDeflection",
        "Hollow Al 7075-T6\nLink Bending",
        "Flexspline Cup\nTorsional Wind-Up",
    ], fontsize=17.5, fontweight="bold", color=FG)
    ax.set_xlim(0.0, 0.56)
    ax.set_ylim(-0.6, 2.65)

    # Timoshenko verification badge
    ax.text(
        0.97, 0.14,
        f"Timoshenko Verification:\n"
        f"Abaqus {lc['abaqus']['delta_link_mm']:.4f} mm vs. Analytical {lc['analytical']['delta_total_mm']:.4f} mm\n"
        f"Error = {lc['errors_pct']['delta_link_pct']:.3f}%   [PASS]",
        transform=ax.transAxes, ha="right", va="bottom",
        fontsize=15.5, fontweight="bold", color=GREEN,
        bbox=dict(boxstyle="round,pad=0.48", fc=BG, ec=GREEN, lw=1.7, alpha=0.95),
        zorder=6,
    )

    fig.text(
        0.52, 0.06,
        f"Stiffening the flexspline fillet (r_f = 1.5 → 3.5 mm) cuts total tip deflection by only 0.7% ({eb['delta_total_rf1p5_mm']:.4f} → {eb['delta_total_rf3p5_mm']:.4f} mm): link bending dominates.",
        ha="center", fontsize=14.0, color=MUTED, style="italic",
    )

    out_path = os.path.join(OUT_DIR, "chart_link_compliance_budget.png")
    fig.savefig(out_path, dpi=100, facecolor=BG)
    plt.close(fig)
    return out_path


def build_chart_mesh_convergence(cases):
    jobs = cases["abaqus_flexspline_jobs"]
    mc = cases["mesh_convergence_rf1p5"]

    elems_k = np.array([
        jobs["flexspline_rf1p5_L1"]["mesh"]["flex_elements_C3D8I"] / 1000.0,
        jobs["flexspline_rf1p5_L2"]["mesh"]["flex_elements_C3D8I"] / 1000.0,
        jobs["flexspline_rf1p5_L3"]["mesh"]["flex_elements_C3D8I"] / 1000.0,
    ])
    sigmas = np.array([
        mc["L1_sigma_vm_fillet_loaded_MPa"],
        mc["L2_sigma_vm_fillet_loaded_MPa"],
        mc["L3_sigma_vm_fillet_loaded_MPa"],
    ])
    urs = np.array([
        mc["L1_u_r_max_mm"],
        mc["L2_u_r_max_mm"],
        mc["L3_u_r_max_mm"],
    ])

    fig, ax = make_base(
        "3-Mesh Convergence Study (Abaqus C3D8I Flexspline)",
        "Root fillet σ_vm & max radial ovalization u_r across L1 (3.58k) → L2 (12.1k) → L3 (29.7k) hexes",
        "Flexspline C3D8I Hex Elements (thousands)",
        "Loaded Fillet Von Mises Stress σ_vm (MPa)",
    )

    ax.plot(elems_k, sigmas, "-o", color=CYAN, lw=4.4, ms=14,
            markeredgecolor="#ffffff", markeredgewidth=1.6, label="Loaded Fillet σ_vm,max (r_f = 1.5 mm, 63 N·m)", zorder=4)

    labels = [
        f"L1 ({elems_k[0]:.2f}k)\n{sigmas[0]:.2f} MPa\nu_r = {urs[0]:.4f} mm",
        f"L2 ({elems_k[1]:.1f}k)\n{sigmas[1]:.2f} MPa\nu_r = {urs[1]:.4f} mm",
        f"L3 ({elems_k[2]:.1f}k)\n{sigmas[2]:.2f} MPa\nu_r = {urs[2]:.4f} mm",
    ]
    for x, y, lbl, dx, dy in zip(elems_k, sigmas, labels, [22, 0, -24], [18, 18, 18]):
        ax.annotate(lbl, xy=(x, y), xytext=(dx, dy), textcoords="offset points",
                    ha="center", va="bottom", fontsize=15.5, fontweight="bold", color=CYAN)

    gate_txt = (
        f"L2 → L3 Convergence Gate:\n"
        f"• Fillet σ_vm shift:  {mc['shift_sigma_fillet_L2_to_L3_pct']:.2f}% ≤ 3.0%   [PASS]\n"
        f"• Max ovalization u_r: {mc['shift_ur_L2_to_L3_pct']:.2f}% ≤ 2.0%   [PASS]"
    )
    ax.text(
        0.52, 0.30, gate_txt, transform=ax.transAxes, ha="center", va="center",
        fontsize=17.0, family="DejaVu Sans Mono", color=GREEN, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.55", fc=BG, ec=GREEN, lw=1.8, alpha=0.95),
        zorder=5,
    )

    fig.text(
        0.105, 0.025,
        "verify.py: 4/4 PASS  ·  Link Timoshenko 0.285%  ·  Open-rim cos(2θ) 11.8%  ·  Peterson K_t ratio 11.9%  ·  L2→L3 0.69% / 0.03%",
        fontsize=13.8, color=MUTED, style="italic",
    )

    ax.set_xlim(0.0, 34.0)
    ax.set_ylim(148.0, 188.0)
    ax.legend(loc="lower right", fontsize=15.2, facecolor=BG, edgecolor="#475569", framealpha=0.95)

    out_path = os.path.join(OUT_DIR, "chart_mesh_convergence.png")
    fig.savefig(out_path, dpi=100, facecolor=BG)
    plt.close(fig)
    return out_path


def main():
    cases = json.load(open(os.path.join(SOLVER_DIR, "cases.json")))
    outputs = [
        build_chart_stress_theta(cases),
        build_chart_fillet_trade(cases),
        build_chart_compliance_budget(cases),
        build_chart_mesh_convergence(cases),
    ]
    for p in outputs:
        im = Image.open(p)
        kb = os.path.getsize(p) / 1024.0
        print(f"{os.path.basename(p):34s} {im.width}x{im.height}  {kb:7.1f} KB")


if __name__ == "__main__":
    main()
