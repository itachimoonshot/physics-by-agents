"""Closed-form references and check gate for study datacenter-coldplate-jet-vs-microchannel (#14).

Unit cell / strip models: one 0.45 mm microchannel pitch, one 2.14 mm jet pitch.
Everything here is arithmetic on the correlations named in TOPIC_BRIEF.md section 3.3.

  microchannel : Dh = 2 w H/(w+H);  Re = rho V Dh/mu;  f_D = C(Re)/Re with
                 C in [56.92, 96] (Shah & London, square -> parallel plates);
                 dP = f_D (L/Dh) (rho V^2/2) + K (rho V^2/2),  K = 1.5;
                 Nu_Dh = 6.490 for gamma = w/H = 0.125 at uniform q_w (L&L Table 7.4)
  jet array    : Nu_d = 1.485 Re^0.46 (S/d)^-0.442 (H/d)^-0.00716 Pr^0.4
                 (Robinson & Schnitzler 2007, 600 <= Re_d <= 6000, 3 <= S/d <= 7, 2 <= H/d <= 3)
                 dP_orifice = f (rho V^2/2)(t_p/d),  f = 0.51 + 229.9/Re_d
                 Martin (1977) with the 2 Pr^0.42 factor as context only
  energy       : Q = mdot cp dT_bulk

usage
  python verify.py --analytic            print every reference for 2/4/6 L/min
  python verify.py --results cases.json  gate rows 1-3, write verify.json
"""
import json
import math
import sys

# ---------------------------------------------------------------- fluid (Engineering ToolBox)
WATER = {
    30: {"rho": 995.65, "mu": 0.79722e-3, "cp": 4180.1, "k": 0.61450, "Pr": 5.43},
    40: {"rho": 992.22, "mu": 0.65272e-3, "cp": 4179.6, "k": 0.62856, "Pr": 4.340},
}

# ---------------------------------------------------------------- geometry (PLAN section 3)
L_PLATE = 45.0e-3          # m, wetted footprint
DIE = 28.3e-3
Q_TOTAL = 2000.0           # W
Q_DIE = 2000.0 / DIE ** 2  # W/m^2, 2.497e6

N_CH, W_CH, H_CH = 100, 0.25e-3, 2.0e-3
T_FIN = L_PLATE / N_CH - W_CH          # 0.20 mm

D_JET, N_JET = 0.30e-3, 22             # per side (441 total), square array
PITCH_JET = L_PLATE / N_JET            # 2.143 mm
H_STANDOFF = 0.75e-3                   # H/d = 2.5
T_ORIFICE = 1.0e-3
C_ORIFICE = math.sqrt(math.pi * D_JET ** 2 / 4.0)   # square-equivalent side, 0.266 mm

K_MINOR = 1.5
C_LO, C_HI = 56.92, 96.0

TOL = {"jet_nu": 25.0, "channel_dp": 10.0, "energy": 2.0}
GATE = {"jet_nu": "J2", "channel_dp": "M2", "energy": ("M2", "J2")}


def props(T):
    return WATER[T]


def channel(flow_lpm, T=30):
    p = props(T)
    q = flow_lpm / 60000.0                      # L/min -> m^3/s
    A = N_CH * W_CH * H_CH
    V = q / A
    Dh = 2 * W_CH * H_CH / (W_CH + H_CH)
    Re = p["rho"] * V * Dh / p["mu"]
    qd = 0.5 * p["rho"] * V ** 2
    dp = {}
    for tag, C in (("C_lo", C_LO), ("C_hi", C_HI)):
        f = C / Re
        dp[tag] = f * (L_PLATE / Dh) * qd + K_MINOR * qd
    h = 6.490 * p["k"] / Dh
    return {"arch": "channel", "T_in": T, "flow_lpm": flow_lpm, "V": V, "Dh": Dh, "Re": Re,
            "fRe_lo": C_LO, "fRe_hi": C_HI, "dP_lo": dp["C_lo"], "dP_hi": dp["C_hi"],
            "q_dyn": qd, "Nu_ref": 6.490, "h_ref": h, "A_flow": A, "gamma": W_CH / H_CH}


def jet(flow_lpm, T=30):
    p = props(T)
    q = flow_lpm / 60000.0
    A = math.pi * D_JET ** 2 / 4.0 * N_JET ** 2
    V = q / A
    Re = p["rho"] * V * D_JET / p["mu"]
    Sd = PITCH_JET / D_JET
    Hd = H_STANDOFF / D_JET
    Nu = 1.485 * Re ** 0.46 * Sd ** -0.442 * Hd ** -0.00716 * p["Pr"] ** 0.4
    f = 0.51 + 229.9 / Re
    qd = 0.5 * p["rho"] * V ** 2
    dp = f * qd * (T_ORIFICE / D_JET)
    # Martin (1977), square array; no-Pr form = the NASA/CR air form, with 2Pr^0.42 = water form
    A_ratio = (math.pi / 4.0 * D_JET ** 2) / PITCH_JET ** 2
    z = H_STANDOFF
    nu_m0 = (1 + (z / D_JET / (0.6 / math.sqrt(A_ratio))) ** 6) ** -0.05 \
        * math.sqrt(A_ratio) * (1 - 2.2 * math.sqrt(A_ratio)) / \
        (1 + 0.2 * (z / D_JET - 6) * math.sqrt(A_ratio)) * Re ** (2.0 / 3.0)
    return {"arch": "jet", "T_in": T, "flow_lpm": flow_lpm, "V": V, "Re": Re, "S_over_d": Sd,
            "H_over_d": Hd, "Nu_rob": Nu, "h_ref": Nu * p["k"] / D_JET, "f_orifice": f,
            "dP_orifice": dp, "q_dyn": qd, "Nu_martin_air": nu_m0,
            "Nu_martin_water": nu_m0 * 2.0 * p["Pr"] ** 0.42, "A_noz": A,
            "open_area": A_ratio, "C_orifice": C_ORIFICE}


def energy(flow_lpm, T=30):
    p = props(T)
    mdot = p["rho"] * flow_lpm / 60000.0
    return {"mdot": mdot, "dT_bulk": Q_TOTAL / (mdot * p["cp"]),
            "V_dot": flow_lpm / 60000.0}


def table(flows=(3.0, 4.0, 6.0)):
    rows = []
    for f in flows:
        rows.append(channel(f))
        rows.append(jet(f))
    return rows


def gate(results_path, out=None):
    data = json.load(open(results_path))
    recs = {r["case"]: r for r in (data if isinstance(data, list) else data["cases"])}
    rows, ok = [], True

    # row 1 - jet array Nusselt number at its own Re_d
    cid = GATE["jet_nu"]
    if cid in recs:
        r = recs[cid]
        ref = jet(r["flow_lpm"], r.get("Tin_C", 30))["Nu_rob"]
        d = (r["Nu_d"] - ref) / ref * 100.0
        p = abs(d) <= TOL["jet_nu"]
        rows.append({"check": "jet array Nu_d vs Robinson & Schnitzler", "case": cid,
                     "solver": r["Nu_d"], "reference": ref, "unit": "-",
                     "delta_pct": d, "tol_pct": TOL["jet_nu"], "pass": p})
        ok = ok and p
    else:
        rows.append({"check": "jet array Nu_d", "case": cid, "note": "missing", "pass": False})
        ok = False

    # row 2 - microchannel friction: implied f_D*Re must sit in the Shah-London bracket
    cid = GATE["channel_dp"]
    if cid in recs:
        r = recs[cid]
        c = r["fRe_implied"]
        d = (c - C_HI) / C_HI * 100.0
        p = (C_LO * 0.9 <= c <= C_HI * 1.1) and abs(d) <= TOL["channel_dp"] + 10.0
        rows.append({"check": "microchannel f_D*Re vs Shah-London bracket 56.9-96", "case": cid,
                     "solver": c, "reference": C_HI, "unit": "-", "delta_pct": d,
                     "tol_pct": TOL["channel_dp"], "pass": p,
                     "note": "bracket %.2f-%.2f" % (C_LO, C_HI)})
        ok = ok and p
    else:
        rows.append({"check": "microchannel f_D*Re", "case": cid, "note": "missing", "pass": False})
        ok = False

    # row 3 - energy balance on both baseline cases
    for cid in GATE["energy"]:
        if cid in recs:
            e = abs(recs[cid]["energy_err_pct"])
            p = e <= TOL["energy"]
            rows.append({"check": "energy balance mdot cp dT vs Q", "case": cid,
                         "solver": recs[cid]["energy_err_pct"], "reference": 0.0, "unit": "%",
                         "delta_pct": recs[cid]["energy_err_pct"], "tol_pct": TOL["energy"],
                         "pass": p})
            ok = ok and p

    payload = {"frozen": "PLAN.md section 9, 2026-11-21", "tolerances_pct": TOL,
               "shah_london_bracket": [C_LO, C_HI], "rows": rows, "all_pass": ok}
    if out:
        json.dump(payload, open(out, "w"), indent=1)
    print("%-56s %-4s %10s %10s %8s %6s %s"
          % ("check", "case", "solver", "reference", "delta%", "tol%", "pass"))
    for r in rows:
        if "solver" in r:
            print("%-56s %-4s %10.4g %10.4g %8.2f %6.1f %s"
                  % (r["check"][:56], r["case"], r["solver"], r["reference"],
                     r["delta_pct"], r["tol_pct"], "ok" if r["pass"] else "FAIL"))
        else:
            print("%-56s %-4s %s" % (r["check"][:56], r["case"], r.get("note")))
    print("ALL CHECKS PASS" if ok else "CHECK FAILED")
    return 0 if ok else 1


def main(argv):
    if len(argv) > 1 and argv[1] == "--analytic":
        print("water 30C rho=%.2f mu=%.5e cp=%.1f k=%.4f Pr=%.2f"
              % (WATER[30]["rho"], WATER[30]["mu"], WATER[30]["cp"], WATER[30]["k"], WATER[30]["Pr"]))
        print("channel: N=%d w=%.2f mm H=%.2f mm fin=%.3f mm Dh=%.4f mm gamma=%.3f"
              % (N_CH, W_CH * 1e3, H_CH * 1e3, T_FIN * 1e3,
                 2 * W_CH * H_CH / (W_CH + H_CH) * 1e3, W_CH / H_CH))
        j = jet(4.0)
        print("jet: d=%.2f mm pitch=%.3f mm S/d=%.2f H/d=%.1f open area=%.4f, square equiv side %.3f mm"
              % (D_JET * 1e3, PITCH_JET * 1e3, j["S_over_d"], j["H_over_d"],
                 j["open_area"], C_ORIFICE * 1e3))
        print()
        print("%-8s %5s %7s %8s %9s %9s %9s %9s %8s"
              % ("arch", "lpm", "V m/s", "Re", "dP_lo_Pa", "dP_hi_Pa", "Nu_ref", "h_ref", "1D dT"))
        for r in table():
            e = energy(r["flow_lpm"])
            if r["arch"] == "channel":
                print("%-8s %5.1f %7.3f %8.1f %9.0f %9.0f %9.2f %9.0f %8.2f"
                      % ("channel", r["flow_lpm"], r["V"], r["Re"], r["dP_lo"], r["dP_hi"],
                         r["Nu_ref"], r["h_ref"], e["dT_bulk"]))
            else:
                print("%-8s %5.1f %7.3f %8.1f %9.0f %9.0f %9.2f %9.0f %8.2f"
                      % ("jet", r["flow_lpm"], r["V"], r["Re"], r["dP_orifice"], r["dP_orifice"],
                         r["Nu_rob"], r["h_ref"], e["dT_bulk"]))
        print()
        for f in (3.0, 4.0, 6.0):
            c, jj, e = channel(f), jet(f), energy(f)
            print("flow %.1f L/min: channel dP %.1f-%.1f kPa (pump %.2f-%.2f W), "
                  "jet orifice dP %.2f kPa (pump %.2f W), bulk rise %.2f K, mdot %.5f kg/s"
                  % (f, c["dP_lo"] / 1e3, c["dP_hi"] / 1e3,
                     f / 60000.0 * c["dP_lo"], f / 60000.0 * c["dP_hi"],
                     jj["dP_orifice"] / 1e3, f / 60000.0 * jj["dP_orifice"],
                     e["dT_bulk"], e["mdot"]))
        print()
        j4 = jet(4.0)
        print("jet Re_d 4 L/min = %.0f, Nu_Robinson = %.2f, Martin air %.2f, Martin water %.2f"
              % (j4["Re"], j4["Nu_rob"], j4["Nu_martin_air"], j4["Nu_martin_water"]))
        print("QC 30 C: die flux %.4e W/m2 over %.1f mm; plate %0.0f mm; 2 kW"
              % (Q_DIE, DIE * 1e3, L_PLATE * 1e3))
        return 0
    if len(argv) > 2 and argv[1] == "--results":
        out = argv[argv.index("--out") + 1] if "--out" in argv else None
        return gate(argv[2], out)
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))

