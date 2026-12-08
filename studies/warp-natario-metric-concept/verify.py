"""4-Gate Mathematical Verification Suite for Study: warp-natario-metric-concept.

Gates:
  1. 1_natario_divergence_free:
       max |div(X_Natario)| / max |div(X_Alcubierre)| < 1e-3 AND
       numerical theta_Alcubierre matches analytical v_s*(x/r)*f'(r) within <= 0.5%.
  2. 2_adm_energy_pfenning_ford:
       Numerical 3D volume integral E_Alcubierre matches exact smooth-tanh thin-wall
       analytical formula E_thin = -(1/36)*v_s^2*R^2/Delta within <= 3.0% at sigma*R = 20 (Delta=5 m).
  3. 3_horizon_causality_and_wec:
       Apparent horizon r_h at v_s = 1.5 c matches analytical root f(r_h)=1-1/v_s within <= 0.5%,
       zero horizon at v_s = 0.5 c, WEC violated (min T_00 < 0) for Alcubierre & Natario,
       and WEC satisfied (min T_00 >= 0) for Bobrick-Martire positive-energy shell.
  4. 4_grid_convergence_L2_to_L3:
       L2 -> L3 shift on E_Alcubierre, E_Natario, and max |T_00| all <= 1.0%.
"""
import json
import os
import sys

STUDY_ROOT = r"."
RES_DIR = os.path.join(STUDY_ROOT, "solver", "results")
CASES_PATH = os.path.join(RES_DIR, "cases.json")
VERIFY_PATH = os.path.join(RES_DIR, "verify.json")


def main():
    c = json.load(open(CASES_PATH))
    base = c["baseline_L2_comparison"]
    conv = c["grid_convergence"]
    pf = c["pfenning_ford_wall_sweep"]
    hz = c["causality_horizons"]

    # Gate 1: Natario divergence-free & Alcubierre theta exactness
    div_ratio = base["natario"]["div_ratio_vs_alcubierre"]
    th_err = base["alcubierre"]["theta_vs_exact_err_pct"]
    g1_pass = (div_ratio < 1e-3) and (th_err <= 0.5)

    # Gate 2: ADM energy vs exact thin-wall tanh formula at sigma*R = 20 (Delta = 5 m)
    pf20 = [r for r in pf if abs(r["sigma_R"] - 20.0) < 1e-3][0]
    pf10 = [r for r in pf if abs(r["sigma_R"] - 10.0) < 1e-3][0]
    g2_pass = pf20["diff_vs_thin_tanh_pct"] <= 3.0

    # Gate 3: Horizon causality & WEC
    h15 = hz["superluminal_1p5c"]
    h05 = hz["subluminal_0p5c"]
    wec_ok = (
        (not base["alcubierre"]["WEC_satisfied"])
        and (not base["natario"]["WEC_satisfied"])
        and base["bobrick_martire_0p5c"]["WEC_satisfied"]
    )
    g3_pass = (
        h15["has_apparent_horizon"]
        and (h15["r_horizon_err_pct"] <= 0.5)
        and (not h05["has_apparent_horizon"])
        and wec_ok
    )

    # Gate 4: 3-grid convergence L2 -> L3 <= 1.0%
    shifts = {
        "E_alcubierre_pct": conv["shift_E_alcubierre_L2_to_L3_pct"],
        "E_natario_pct": conv["shift_E_natario_L2_to_L3_pct"],
        "T00_max_alcubierre_pct": conv["shift_T00_max_alcubierre_L2_to_L3_pct"],
        "T00_max_natario_pct": conv["shift_T00_max_natario_L2_to_L3_pct"],
    }
    g4_pass = all(v <= 1.0 for v in shifts.values())

    overall = g1_pass and g2_pass and g3_pass and g4_pass
    payload = {
        "study": c["study"],
        "overall_pass": overall,
        "gates_passed": sum([g1_pass, g2_pass, g3_pass, g4_pass]),
        "gates_total": 4,
        "gates": {
            "1_natario_divergence_free": {
                "pass": g1_pass,
                "div_ratio_nat_over_alc": div_ratio,
                "threshold_div_ratio": 1e-3,
                "theta_alcubierre_vs_exact_err_pct": th_err,
                "threshold_theta_err_pct": 0.5,
            },
            "2_adm_energy_pfenning_ford": {
                "pass": g2_pass,
                "threshold_pct": 3.0,
                "sigma_R_20": pf20,
                "sigma_R_10_baseline": pf10,
                "note": "Exact smooth-tanh thin-wall integral E_thin = -(1/36)*v_s^2*R^2/Delta (vs Pfenning-Ford piecewise-linear -(1/12)*v_s^2*R^2/Delta).",
            },
            "3_horizon_causality_and_wec": {
                "pass": g3_pass,
                "superluminal_1p5c": h15,
                "subluminal_0p5c": h05,
                "WEC_alcubierre_violated": not base["alcubierre"]["WEC_satisfied"],
                "WEC_natario_violated": not base["natario"]["WEC_satisfied"],
                "WEC_bobrick_martire_satisfied": base["bobrick_martire_0p5c"]["WEC_satisfied"],
            },
            "4_grid_convergence_L2_to_L3": {
                "pass": g4_pass,
                "threshold_pct": 1.0,
                "shifts_L2_to_L3_pct": shifts,
            },
        },
    }
    with open(VERIFY_PATH, "w") as f:
        json.dump(payload, f, indent=2)

    for k, v in payload["gates"].items():
        print(f"  {k:32s}: {'PASS' if v['pass'] else 'FAIL'}")
    print(f"OVERALL: {payload['gates_passed']}/{payload['gates_total']} {'PASS' if overall else 'FAIL'}")
    return 0 if overall else 1


if __name__ == "__main__":
    sys.exit(main())
