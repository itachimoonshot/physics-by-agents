"""Pillow + FFmpeg compositor for Study: warp-natario-metric-concept
Animations 1 & 2:
  - video_01_alcubierre_vs_natario.mp4 (25.00 s, 600 frames @ 24 fps, 1920x1080)
  - video_02_energy_and_horizon.mp4    (25.00 s, 600 frames @ 24 fps, 1920x1080)

Uses locked Ohmframe brand overlay helper:
  ..\\_brand_overlay.py
"""
import math
import os
import subprocess
import sys
import time

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw

STUDY_ROOT = r"."
PV_DIR = os.path.join(STUDY_ROOT, "paraview")
BLENDER_DIR = os.path.join(STUDY_ROOT, "blender")
FRAMES_DIR = os.path.join(BLENDER_DIR, "frames_3d")
QC_DIR = os.path.join(BLENDER_DIR, "qc")
os.makedirs(QC_DIR, exist_ok=True)

# Import official Ohmframe brand overlay module
sys.path.insert(0, r"..")
import _brand_overlay as brand

W, H = 1920, 1080
FPS = 24
N_TOTAL = 600  # 25.00 s exactly (within 24-26 s standing rule)

BG_CANVAS = (11, 15, 26)      # #0b0f1a
CARD_BG = (17, 22, 34)        # dark slate-obsidian card
CARD_BORDER = (45, 55, 72)    # crisp subtle border
CYAN = brand.PALETTE["cyan"]          # #00D4FF
ORANGE = brand.PALETTE["orange"]      # #E85D04
AMBER = brand.PALETTE["amber"]        # #F59E0B
GREEN = brand.PALETTE["green"]        # #22C55E
RED = brand.PALETTE["red"]            # #EF4444
WHITE = brand.PALETTE["white"]
LIGHT = brand.PALETTE["light"]
MUTED = brand.PALETTE["muted"]


# ---------------------------------------------------------------------------
# Frame loading & smooth temporal blending helpers
# ---------------------------------------------------------------------------
def load_seq(subdir):
    d = os.path.join(FRAMES_DIR, subdir)
    files = sorted(f for f in os.listdir(d) if f.endswith(".png"))
    if not files:
        raise FileNotFoundError(f"No PNG frames in {d}")
    return [Image.open(os.path.join(d, f)).convert("RGB") for f in files]


def sample_frame(frames, u, nearest=False):
    """Sample frame sequence cleanly (blend for slow pans, nearest for crisp fast beads/photons)."""
    n = len(frames)
    if n == 1:
        return frames[0]
    pos = max(0.0, min(1.0, u)) * (n - 1)
    if nearest:
        return frames[int(round(pos))]
    i0 = int(math.floor(pos))
    i1 = min(i0 + 1, n - 1)
    fr = pos - i0
    if fr < 1e-4 or i0 == i1:
        return frames[i0]
    return Image.blend(frames[i0], frames[i1], fr)


def crossfade(img_a, img_b, alpha):
    if alpha <= 0.0:
        return img_a
    if alpha >= 1.0:
        return img_b
    return Image.blend(img_a, img_b, alpha)


def build_clean_colorbar_from_pv(filename, target_w, ticks, title):
    """Extract the exact ParaView gradient bar from the PV PNG and render crisp unclipped Ohmframe ticks + title."""
    raw = Image.open(os.path.join(PV_DIR, filename)).convert("RGBA")
    arr = np.array(raw)
    alpha_row = (arr[:, :, 3] > 200).mean(axis=1)
    bar_rows = np.where(alpha_row > 0.72)[0]
    y0, y1 = int(bar_rows[0]), int(bar_rows[-1]) + 1
    alpha_col = (arr[y0:y1, :, 3] > 200).mean(axis=0)
    bar_cols = np.where(alpha_col > 0.72)[0]
    x0, x1 = int(bar_cols[0]), int(bar_cols[-1]) + 1

    bar = raw.crop((x0, y0, x1, y1)).resize((target_w, 22), Image.Resampling.LANCZOS)

    f_tick = brand.load_sans_font(14, bold=False)
    f_title = brand.load_sans_font(16, bold=True)
    pad_lr = 54
    cw = target_w + 2 * pad_lr
    ch = 78
    out = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
    od = ImageDraw.Draw(out)
    out.alpha_composite(bar, (pad_lr, 4))
    od.rectangle([pad_lr, 4, pad_lr + target_w, 26], outline=(148, 163, 184, 230), width=1)

    n_t = len(ticks)
    for idx, t_lbl in enumerate(ticks):
        tx = pad_lr + int(round(target_w * idx / float(max(1, n_t - 1))))
        od.line([(tx, 26), (tx, 31)], fill=(180, 194, 212, 230), width=1)
        draw_centered_text(od, tx, 33, t_lbl, f_tick, (*LIGHT, 238))

    draw_centered_text(od, cw / 2.0, 54, title, f_title, (*WHITE, 252))
    return out


# ---------------------------------------------------------------------------
# Clean Ohmframe UI Primitives (zero HUD clutter, generous spacing)
# ---------------------------------------------------------------------------
def draw_centered_text(draw, cx, y, text, font, fill):
    bb = draw.textbbox((0, 0), text, font=font)
    tw = bb[2] - bb[0]
    draw.text((cx - tw / 2.0, y), text, font=font, fill=fill)


def draw_pill_header(base_rgba, cx, y_top, title, subtitle, accent_rgb, max_w=860):
    """Clean two-line pane header pill strictly at y_top >= 74 px (never collides with top-right Ohmframe pill)."""
    assert y_top >= brand.VIDEO_SPLIT_PILL_MIN_Y, f"y_top={y_top} violates >=74 px clearance!"
    f_title = brand.load_sans_font(22, bold=True)
    f_sub = brand.load_sans_font(16, bold=False)

    draw = ImageDraw.Draw(base_rgba)
    bb1 = draw.textbbox((0, 0), title, font=f_title)
    bb2 = draw.textbbox((0, 0), subtitle, font=f_sub)
    w1, h1 = bb1[2] - bb1[0], bb1[3] - bb1[1]
    w2, h2 = bb2[2] - bb2[0], bb2[3] - bb2[1]

    pill_w = min(max_w, max(w1, w2) + 46)
    pill_h = h1 + h2 + 28
    x0 = int(round(cx - pill_w / 2.0))
    y0 = int(round(y_top))

    ov = Image.new("RGBA", base_rgba.size, (0, 0, 0, 0))
    od = ImageDraw.Draw(ov)
    od.rounded_rectangle([x0, y0, x0 + pill_w, y0 + pill_h], radius=11,
                         fill=(11, 15, 26, 212), outline=(*CARD_BORDER, 235), width=1)
    # Left vertical accent bar
    od.rounded_rectangle([x0 + 1, y0 + 1, x0 + 6, y0 + pill_h - 1], radius=3, fill=(*accent_rgb, 245))
    draw_centered_text(od, cx + 2, y0 + 9, title, f_title, (*WHITE, 255))
    draw_centered_text(od, cx + 2, y0 + 14 + h1, subtitle, f_sub, (*LIGHT, 230))
    return Image.alpha_composite(base_rgba, ov)


def draw_bottom_caption(base_rgba, text, x_left=36, y_bottom=1044, accent_rgb=CYAN):
    """Whisper-clean single-line lower caption pill."""
    f = brand.load_sans_font(19, bold=True)
    ov = Image.new("RGBA", base_rgba.size, (0, 0, 0, 0))
    od = ImageDraw.Draw(ov)
    bb = od.textbbox((0, 0), text, font=f)
    tw, th = bb[2] - bb[0], bb[3] - bb[1]
    pad_x, pad_y = 20, 11
    x0 = x_left
    y0 = y_bottom - th - 2 * pad_y
    od.rounded_rectangle([x0, y0, x0 + tw + 2 * pad_x + 8, y_bottom], radius=9,
                         fill=(11, 15, 26, 210), outline=(*CARD_BORDER, 230), width=1)
    od.rectangle([x0 + 1, y0 + 6, x0 + 5, y_bottom - 6], fill=(*accent_rgb, 245))
    od.text((x0 + pad_x + 4, y0 + pad_y - bb[1]), text, font=f, fill=(*WHITE, 248))
    return Image.alpha_composite(base_rgba, ov)


def draw_colorbar_pill(base_rgba, cb_img, cx, y_bottom=1052, extra_note=None):
    """Composite a ParaView transparent colorbar inside a subtle dark pill for crisp readability."""
    ov = Image.new("RGBA", base_rgba.size, (0, 0, 0, 0))
    od = ImageDraw.Draw(ov)
    pad_x, pad_y = 22, 10
    note_h = 0
    f_note = brand.load_sans_font(15, bold=False)
    if extra_note:
        bb = od.textbbox((0, 0), extra_note, font=f_note)
        note_h = (bb[3] - bb[1]) + 10
    pw = cb_img.width + 2 * pad_x
    ph = cb_img.height + 2 * pad_y + note_h
    x0 = int(round(cx - pw / 2.0))
    y0 = int(round(y_bottom - ph))
    od.rounded_rectangle([x0, y0, x0 + pw, y0 + ph], radius=11,
                         fill=(11, 15, 26, 216), outline=(*CARD_BORDER, 225), width=1)
    ov.alpha_composite(cb_img, (x0 + pad_x, y0 + pad_y))
    if extra_note:
        draw_centered_text(od, cx, y0 + pad_y + cb_img.height + 4, extra_note, f_note, (*LIGHT, 230))
    return Image.alpha_composite(base_rgba, ov)


def draw_split_divider(base_rgba):
    ov = Image.new("RGBA", base_rgba.size, (0, 0, 0, 0))
    od = ImageDraw.Draw(ov)
    od.rectangle([W // 2 - 1, 70, W // 2 + 1, H - 18], fill=(38, 52, 74, 220))
    return Image.alpha_composite(base_rgba, ov)


# ---------------------------------------------------------------------------
# VIDEO 1: Alcubierre vs Natario (25.00 s = 600 frames)
# ---------------------------------------------------------------------------
def make_v1_scoreboard():
    img = Image.new("RGBA", (W, H), (*BG_CANVAS, 255))
    d = ImageDraw.Draw(img)

    # Subtle top accent glow bar
    d.rectangle([80, 104, 1840, 107], fill=(*CYAN, 170))

    f_eyebrow = brand.load_sans_font(18, bold=True)
    f_title = brand.load_display_font(54, weight=700, width=88)
    f_sub = brand.load_sans_font(22, bold=False)
    f_k_lbl = brand.load_sans_font(20, bold=True)
    f_k_big = brand.load_display_font(62, weight=700, width=88)
    f_k_sub = brand.load_sans_font(19, bold=False)
    f_k_mono = brand.load_mono_font(18)
    f_ver = brand.load_sans_font(20, bold=True)

    d.text((84, 126), "3+1 ADM NUMERICAL RELATIVITY  ·  VERIFIED COMPARISON", font=f_eyebrow, fill=(*CYAN, 245))
    d.text((84, 158), "ALCUBIERRE vs NATARIO WARP METRICS", font=f_title, fill=(*WHITE, 255))
    d.text((84, 226), "4th-Order Axisymmetric ADM Solver  ·  Bubble Radius R = 100 m, Wall Δ = 10 m, Speed v_s = c",
           font=f_sub, fill=(*MUTED, 245))

    # 3 Spacious KPI Cards
    cards = [
        (
            "EXPANSION vs ZERO-DIVERGENCE",
            CYAN,
            "div(X) = 0",
            "Natário eliminates volume change cleanly",
            [
                "Alcubierre: |θ|_max = 0.0499 m⁻¹ (front/rear)",
                "Natário L2: div ratio = 6.51×10⁻⁴ (L3: 2.08×10⁻⁴)",
                "Pure shear wall norm: |K|_max = 0.152 m⁻¹",
            ],
        ),
        (
            "HIDDEN SHEAR ENERGY PENALTY (Δ = 10 m)",
            ORANGE,
            "21.9x MORE",
            "Negative exotic energy required by Natário",
            [
                "Alcubierre: E = −0.0189 M_sun (−19.8 M_Jup)",
                "Natário:    E = −0.4136 M_sun (−433.3 M_Jup)",
                "Both violate Weak Energy Condition (T₀₀ < 0)",
            ],
        ),
        (
            "THIN-WALL SCALING EXPLOSION (Δ = 5 m)",
            AMBER,
            "81.9x MORE",
            "Transverse wall shear scales as R⁴ / Δ³",
            [
                "Alcubierre (Δ = 5 m): E = −0.0376 M_sun",
                "Natário    (Δ = 5 m): E = −3.082 M_sun",
                "Eliminating expansion trades it for R⁴/Δ³ shear",
            ],
        ),
    ]

    card_w, card_h = 562, 468
    gap = 37
    x_start = 80
    y_card = 305
    for idx, (label, acc, big_val, sub_line, bullets) in enumerate(cards):
        x0 = x_start + idx * (card_w + gap)
        d.rounded_rectangle([x0, y_card, x0 + card_w, y_card + card_h], radius=16,
                            fill=(*CARD_BG, 248), outline=(*CARD_BORDER, 240), width=2)
        d.rounded_rectangle([x0 + 2, y_card + 2, x0 + card_w - 2, y_card + 10], radius=4, fill=(*acc, 245))
        d.text((x0 + 30, y_card + 34), label, font=f_k_lbl, fill=(*acc, 245))
        d.text((x0 + 30, y_card + 86), big_val, font=f_k_big, fill=(*WHITE, 255))
        d.text((x0 + 30, y_card + 172), sub_line, font=f_k_sub, fill=(*LIGHT, 238))
        d.line([x0 + 30, y_card + 220, x0 + card_w - 30, y_card + 220], fill=(*CARD_BORDER, 220), width=1)
        by = y_card + 246
        for b in bullets:
            d.text((x0 + 30, by), "•  " + b, font=f_k_mono, fill=(*LIGHT, 232))
            by += 54

    # Verification Gate Banner
    y_ban = 824
    d.rounded_rectangle([80, y_ban, 1840, y_ban + 84], radius=14,
                        fill=(14, 28, 26, 240), outline=(*GREEN, 210), width=2)
    draw_centered_text(
        d, W / 2.0, y_ban + 28,
        "4/4 VERIFICATION GATES PASS  ·  L2→L3 Energy Convergence ≤ 0.015%  ·  Exact Thin-Wall Integral ≤ 0.32%",
        f_ver, (*GREEN, 255),
    )

    # Quiet Ohmframe footer + constant top-right pill
    img = brand.draw_scoreboard_footer(img, y_center=1008)
    return img.convert("RGB")


def compose_video_1():
    t0 = time.time()
    print("[V1] Loading 3D frame sequences...", flush=True)
    f_hero = load_seq("v1_act1")
    f_alc = load_seq("v1_act2_alc")
    f_nat = load_seq("v1_act2_nat")
    f_tor_alc = load_seq("energy_alc")
    f_tor_nat = load_seq("energy_nat")

    cb_theta = build_clean_colorbar_from_pv(
        "pv_colorbar_theta.png", 470,
        ["−0.05 (Contract)", "−0.025", "0", "+0.025", "+0.05 (Expand)"],
        "Volume Expansion Scalar θ = div(X)  [m⁻¹]",
    )
    cb_energy = build_clean_colorbar_from_pv(
        "pv_colorbar_energy.png", 470,
        ["0", "25%", "50%", "75%", "100% Peak"],
        "Normalized Negative Energy Density |T₀₀| / |T₀₀|_max  [Inferno]",
    )
    scoreboard = make_v1_scoreboard()

    # Act schedule (total = 600 frames = 25.00 s @ 24 fps)
    # Act 1:   0..131 (5.5 s) — Establishing 3D ship-frame warp flow
    # Act 2: 132..311 (7.5 s) — Side-by-side Alcubierre vs Natario + animated chevrons
    # Act 3: 312..455 (6.0 s) — Hidden 21.9x negative-energy torus reveal
    # Act 4: 456..599 (6.0 s) — Spacious Ohmframe closing scoreboard
    FADE = 10

    def render_act1(idx_local, n_local):
        u = idx_local / float(max(1, n_local - 1))
        base = sample_frame(f_hero, u).convert("RGBA")
        base = draw_bottom_caption(
            base,
            "SHIP-FRAME 3+1 ADM METRIC  ·  ds² = −dt² + (dx − X dt)²  ·  SPACE STREAMING PAST R = 100 m BUBBLE",
            x_left=36, y_bottom=1044, accent_rgb=CYAN,
        )
        return base.convert("RGB")

    def render_act2(idx_local, n_local):
        u = idx_local / float(max(1, n_local - 1))
        left = sample_frame(f_alc, u)
        right = sample_frame(f_nat, u)
        canvas = Image.new("RGB", (W, H), BG_CANVAS)
        canvas.paste(left, (0, 0))
        canvas.paste(right, (960, 0))
        rgba = canvas.convert("RGBA")
        rgba = draw_split_divider(rgba)
        rgba = draw_pill_header(
            rgba, cx=480, y_top=78,
            title="ALCUBIERRE  (div(X) ≠ 0)",
            subtitle="Front contraction + rear expansion  |  |θ|_max = 0.050 m⁻¹",
            accent_rgb=CYAN,
        )
        rgba = draw_pill_header(
            rgba, cx=1440, y_top=78,
            title="NATÁRIO  (div(X) = 0)",
            subtitle="Pure shear, zero compression  |  div ratio = 6.51×10⁻⁴",
            accent_rgb=ORANGE,
        )
        rgba = draw_colorbar_pill(rgba, cb_theta, cx=W // 2, y_bottom=1054)
        return rgba.convert("RGB")

    def render_act3(idx_local, n_local):
        u = idx_local / float(max(1, n_local - 1))
        left = sample_frame(f_tor_alc, u)
        right = sample_frame(f_tor_nat, u)
        canvas = Image.new("RGB", (W, H), BG_CANVAS)
        canvas.paste(left, (0, 0))
        canvas.paste(right, (960, 0))
        rgba = canvas.convert("RGBA")
        rgba = draw_split_divider(rgba)
        rgba = draw_pill_header(
            rgba, cx=480, y_top=78,
            title="ALCUBIERRE NEGATIVE ENERGY  (1×)",
            subtitle="E = −0.0189 M_sun (−19.8 M_Jup)  ·  R = 100 m, Δ = 10 m",
            accent_rgb=CYAN,
        )
        rgba = draw_pill_header(
            rgba, cx=1440, y_top=78,
            title="NATÁRIO SHEAR PENALTY  (21.9× MORE)",
            subtitle="E = −0.4136 M_sun (−433.3 M_Jup)  ·  81.9× at Δ = 5 m",
            accent_rgb=ORANGE,
        )
        rgba = draw_colorbar_pill(
            rgba, cb_energy, cx=W // 2, y_bottom=1054,
            extra_note="Zero expansion forces R⁴/Δ³ transverse wall shear — 21.9× higher negative energy",
        )
        return rgba.convert("RGB")

    out_mp4 = os.path.join(STUDY_ROOT, "video_01_alcubierre_vs_natario.mp4")
    encode_video(out_mp4, [
        (0, 132, render_act1),
        (132, 312, render_act2),
        (312, 456, render_act3),
        (456, 600, lambda i, n: scoreboard),
    ], fade_frames=FADE)
    print(f"[V1] Finished {out_mp4} in {time.time() - t0:.1f}s", flush=True)
    return out_mp4


# ---------------------------------------------------------------------------
# VIDEO 2: Energy Conditions, Light-Cone Horizon & Wall Scaling (25.00 s)
# ---------------------------------------------------------------------------
def make_v2_scoreboard():
    img = Image.new("RGBA", (W, H), (*BG_CANVAS, 255))
    d = ImageDraw.Draw(img)
    d.rectangle([80, 102, 1840, 105], fill=(*CYAN, 170))

    f_eyebrow = brand.load_sans_font(18, bold=True)
    f_title = brand.load_display_font(52, weight=700, width=88)
    f_sub = brand.load_sans_font(21, bold=False)
    f_k_lbl = brand.load_sans_font(21, bold=True)
    f_k_big = brand.load_display_font(54, weight=700, width=88)
    f_k_mono = brand.load_mono_font(18)
    f_badge = brand.load_sans_font(18, bold=True)
    f_hor = brand.load_sans_font(21, bold=True)

    d.text((84, 122), "ENERGY CONDITIONS  ·  CAUSALITY HORIZON  ·  WALL SCALING", font=f_eyebrow, fill=(*CYAN, 245))
    d.text((84, 152), "WARP METRIC REALITY CHECK (3+1 ADM SOLVER)", font=f_title, fill=(*WHITE, 255))
    d.text((84, 218), "R = 100 m, Δ = 10 m  ·  Negative-Energy Exotic Tori vs Positive-Energy Subluminal Shell",
           font=f_sub, fill=(*MUTED, 245))

    cards = [
        (
            "ALCUBIERRE (v_s = 1.0 c)",
            ORANGE,
            "-0.0189 M_sun",
            "WEC VIOLATED (T₀₀ < 0)",
            RED,
            [
                "Equivalent:  −19.8 M_Jup exotic",
                "Expansion:   |θ|_max = 0.050 m⁻¹",
                "Wall law:    E ~ −R² / Δ (tanh)",
                "Causality:   Horizon at v_s > c",
            ],
        ),
        (
            "NATÁRIO (v_s = 1.0 c)",
            AMBER,
            "-0.4136 M_sun",
            "WEC VIOLATED (21.9x COST)",
            RED,
            [
                "Equivalent:  −433.3 M_Jup exotic",
                "Divergence:  div(X) = 0 (pure shear)",
                "Wall law:    E ~ −R⁴ / Δ³ (−3.082 at 5 m)",
                "Causality:   Horizon at v_s > c",
            ],
        ),
        (
            "BOBRICK–MARTIRE (0.5 c)",
            GREEN,
            "+0.0218 M_sun",
            "WEC SATISFIED (T₀₀ ≥ 0)",
            GREEN,
            [
                "Exotic mass: ZERO (positive shell)",
                "Shell span:  R_in=90 m, R_out=110 m",
                "Forward ray: min v₊ = +0.5 c > 0",
                "Causality:   Steerable, no horizon",
            ],
        ),
    ]

    card_w, card_h = 562, 438
    gap = 37
    x_start = 80
    y_card = 282
    for idx, (label, acc, big_val, badge, badge_col, rows) in enumerate(cards):
        x0 = x_start + idx * (card_w + gap)
        d.rounded_rectangle([x0, y_card, x0 + card_w, y_card + card_h], radius=16,
                            fill=(*CARD_BG, 248), outline=(*CARD_BORDER, 240), width=2)
        d.rounded_rectangle([x0 + 2, y_card + 2, x0 + card_w - 2, y_card + 10], radius=4, fill=(*acc, 245))
        d.text((x0 + 28, y_card + 30), label, font=f_k_lbl, fill=(*acc, 245))
        d.text((x0 + 28, y_card + 72), big_val, font=f_k_big, fill=(*WHITE, 255))

        # Status badge pill (solid dark tinted fill + crisp bright border & text)
        bb = d.textbbox((0, 0), badge, font=f_badge)
        bw = (bb[2] - bb[0]) + 32
        bg_tint = (52, 18, 22, 255) if badge_col == RED else (14, 46, 28, 255)
        d.rounded_rectangle([x0 + 28, y_card + 146, x0 + 28 + bw, y_card + 184], radius=8,
                            fill=bg_tint, outline=(*badge_col, 240), width=2)
        d.text((x0 + 44, y_card + 153), badge, font=f_badge, fill=(*badge_col, 255))

        d.line([x0 + 28, y_card + 206, x0 + card_w - 28, y_card + 206], fill=(*CARD_BORDER, 220), width=1)
        ry = y_card + 226
        for r_txt in rows:
            d.text((x0 + 28, ry), "•  " + r_txt, font=f_k_mono, fill=(*LIGHT, 232))
            ry += 48

    # Superluminal horizon & 4/4 verification strips
    y_hor = 754
    d.rounded_rectangle([80, y_hor, 1840, y_hor + 72], radius=12,
                        fill=(38, 18, 12, 238), outline=(*ORANGE, 225), width=2)
    draw_centered_text(
        d, W / 2.0, y_hor + 22,
        "SUPERLUMINAL HORIZON (v_s = 1.5 c):  r_h = 103.47 m (0.0005% vs exact)  ·  min v₊ = −0.5 c  ·  Unsteerable from Inside",
        f_hor, (*AMBER, 255),
    )

    y_ver = 846
    d.rounded_rectangle([80, y_ver, 1840, y_ver + 66], radius=12,
                        fill=(14, 28, 26, 238), outline=(*GREEN, 210), width=2)
    draw_centered_text(
        d, W / 2.0, y_ver + 20,
        "4/4 VERIFICATION GATES PASS  ·  L2→L3 Convergence ≤ 0.015%  ·  WEC & Horizon Exact Match",
        f_hor, (*GREEN, 255),
    )

    img = brand.draw_scoreboard_footer(img, y_center=1008)
    return img.convert("RGB")


def draw_delta_scaling_overlay(base_rgba, reveal_t=1.0):
    """Overlay crisp Ohmframe Delta = 20 m -> 10 m -> 5 m labels and 1/Delta vs 1/Delta^3 bar comparison."""
    ov = Image.new("RGBA", base_rgba.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)

    # Top centered header pill at y_top = 74 px (>= 74 px safe clearance!)
    f_hdr = brand.load_sans_font(22, bold=True)
    f_sub = brand.load_sans_font(16, bold=False)
    hw = 1140
    hx0 = (W - hw) // 2
    d.rounded_rectangle([hx0, 74, hx0 + hw, 146], radius=12,
                        fill=(11, 15, 26, 218), outline=(*CARD_BORDER, 235), width=1)
    d.rounded_rectangle([hx0 + 1, 75, hx0 + 6, 145], radius=3, fill=(*ORANGE, 245))
    draw_centered_text(d, W / 2.0, 82, "WALL-THICKNESS Δ SCALING — ALCUBIERRE (~1/Δ) vs NATÁRIO (~1/Δ³)", f_hdr, (*WHITE, 255))
    draw_centered_text(d, W / 2.0, 114, "Compressing the warp wall from Δ = 20 m to 5 m triggers a 46.7× Natário shear explosion (−0.066 → −3.082 M_sun)",
                       f_sub, (*LIGHT, 230))

    # Labels directly under each 3D cutaway shell
    shell_xs = [415, 960, 1505]
    shell_lbls = [
        ("Δ = 20 m  (Thick Wall)", "Natário 6.9× Alcubierre", (180, 130, 225)),
        ("Δ = 10 m  (Baseline)", "Natário 21.9× Alcubierre", ORANGE),
        ("Δ = 5 m  (Thin Wall)", "Natário 81.9× Alcubierre", AMBER),
    ]
    f_sl = brand.load_sans_font(20, bold=True)
    f_ss = brand.load_sans_font(16, bold=False)
    for sx, (t1, t2, col) in zip(shell_xs, shell_lbls):
        d.rounded_rectangle([sx - 160, 560, sx + 160, 622], radius=10,
                            fill=(11, 15, 26, 215), outline=(*col, 215), width=1)
        draw_centered_text(d, sx, 567, t1, f_sl, (*WHITE, 255))
        draw_centered_text(d, sx, 594, t2, f_ss, (*col, 255))

    # Lower crisp dark comparison card (y = 648..1040) — log/normalized comparative horizontal bars!
    cx0, cy0, cx1, cy1 = 120, 648, 1800, 1034
    d.rounded_rectangle([cx0, cy0, cx1, cy1], radius=16,
                        fill=(11, 15, 26, 230), outline=(*CARD_BORDER, 235), width=2)

    f_sec = brand.load_sans_font(19, bold=True)
    f_row = brand.load_sans_font(19, bold=True)
    f_val = brand.load_mono_font(18)
    d.text((cx0 + 32, cy0 + 18), "TOTAL NEGATIVE ENERGY |E| (SOLAR MASSES M_sun, LOG-PROPORTIONAL BARS)  ·  R = 100 m, v_s = c",
           font=f_sec, fill=(*LIGHT, 240))
    # Legend right-aligned inside card
    d.rounded_rectangle([cx1 - 470, cy0 + 21, cx1 - 450, cy0 + 39], radius=4, fill=(*CYAN, 245))
    d.text((cx1 - 440, cy0 + 18), "Alcubierre (~1/Δ)", font=f_sub, fill=(*CYAN, 255))
    d.rounded_rectangle([cx1 - 245, cy0 + 21, cx1 - 225, cy0 + 39], radius=4, fill=(*ORANGE, 245))
    d.text((cx1 - 215, cy0 + 18), "Natário (~1/Δ³)", font=f_sub, fill=(*ORANGE, 255))

    rows = [
        ("Δ = 20 m", 0.009529, 0.065949, "−0.0095 M_sun", "−0.0659 M_sun  (6.9×)"),
        ("Δ = 10 m", 0.018871, 0.413620, "−0.0189 M_sun", "−0.4136 M_sun  (21.9×)"),
        ("Δ = 5 m",  0.037648, 3.082148, "−0.0376 M_sun", "−3.0821 M_sun  (81.9×)"),
    ]
    # Log10 mapping from 0.005 -> 4.0 M_sun onto bar width 0..1080 px
    log_min, log_max = math.log10(0.004), math.log10(4.2)
    bar_x0 = cx0 + 170
    bar_max_w = 1080
    anim = max(0.05, min(1.0, reveal_t))

    for idx, (lbl, v_alc, v_nat, txt_alc, txt_nat) in enumerate(rows):
        ry = cy0 + 72 + idx * 102
        d.text((cx0 + 34, ry + 20), lbl, font=f_row, fill=(*WHITE, 255))

        w_alc = int(bar_max_w * anim * (math.log10(v_alc) - log_min) / (log_max - log_min))
        w_nat = int(bar_max_w * anim * (math.log10(v_nat) - log_min) / (log_max - log_min))

        # Track backgrounds
        d.rounded_rectangle([bar_x0, ry + 4, bar_x0 + bar_max_w, ry + 34], radius=6, fill=(24, 32, 48, 180))
        d.rounded_rectangle([bar_x0, ry + 44, bar_x0 + bar_max_w, ry + 74], radius=6, fill=(24, 32, 48, 180))

        # Filled bars
        d.rounded_rectangle([bar_x0, ry + 4, bar_x0 + max(18, w_alc), ry + 34], radius=6, fill=(*CYAN, 235))
        d.rounded_rectangle([bar_x0, ry + 44, bar_x0 + max(18, w_nat), ry + 74], radius=6, fill=(*ORANGE, 245))

        # Exact verbatim values right of bars
        d.text((bar_x0 + max(18, w_alc) + 16, ry + 8), txt_alc, font=f_val, fill=(*CYAN, 255))
        d.text((bar_x0 + max(18, w_nat) + 16, ry + 48), txt_nat, font=f_val, fill=(*AMBER, 255))

    return Image.alpha_composite(base_rgba, ov)


def draw_lightcone_axis_labels(base_rgba):
    """Minimal clean radial ticks & horizon callout under both 3D light-cone panes."""
    ov = Image.new("RGBA", base_rgba.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    f_ax = brand.load_sans_font(17, bold=True)
    f_tag = brand.load_sans_font(17, bold=True)
    f_note = brand.load_sans_font(16, bold=False)

    # Left pane (Subluminal 0.5 c): r = 0, 50, 100, 150 m aligned to projected ticks
    draw_centered_text(d, 128, 764, "r = 0 m\n(Craft)", f_ax, (*WHITE, 235))
    draw_centered_text(d, 355, 764, "50 m", f_ax, (*MUTED, 230))
    draw_centered_text(d, 588, 764, "R = 100 m\n(Wall)", f_ax, (*CYAN, 245))
    draw_centered_text(d, 818, 764, "150 m", f_ax, (*MUTED, 230))
    draw_centered_text(d, 480, 995, "All cones enclose vertical +t axis  ·  Forward photons escape ahead of bubble", f_note, (*CYAN, 240))

    # Right pane (Superluminal 1.5 c): r = 0, 50, r_h = 103.47 m, 150 m
    draw_centered_text(d, 960 + 128, 764, "r = 0 m\n(Craft)", f_ax, (*WHITE, 235))
    draw_centered_text(d, 960 + 355, 764, "50 m", f_ax, (*MUTED, 230))
    draw_centered_text(d, 960 + 602, 764, "r_h = 103.47 m\n(Horizon)", f_ax, (*ORANGE, 255))
    draw_centered_text(d, 960 + 818, 764, "150 m", f_ax, (*MUTED, 230))
    draw_centered_text(d, 1440, 995, "Cones tip past vertical at r_h = 103.47 m  ·  Forward light trapped inside bubble", f_note, (*AMBER, 245))

    # Clean floating callout pill pointing to horizon plane on right pane (auto-width with generous padding)
    t_hor = "APPARENT HORIZON  r_h = 103.47 m"
    bb_h = d.textbbox((0, 0), t_hor, font=f_tag)
    hw_h = (bb_h[2] - bb_h[0]) + 36
    cx_h = 960 + 648
    d.rounded_rectangle([cx_h - hw_h // 2, 222, cx_h + hw_h // 2, 272], radius=9,
                        fill=(32, 16, 10, 230), outline=(*ORANGE, 235), width=1)
    draw_centered_text(d, cx_h, 235, t_hor, f_tag, (*AMBER, 255))

    # Clean floating callout pill on left pane
    t_nh = "NO HORIZON  ·  PHOTONS ESCAPE"
    bb_n = d.textbbox((0, 0), t_nh, font=f_tag)
    hw_n = (bb_n[2] - bb_n[0]) + 36
    cx_n = 655
    d.rounded_rectangle([cx_n - hw_n // 2, 222, cx_n + hw_n // 2, 272], radius=9,
                        fill=(10, 24, 34, 230), outline=(*CYAN, 225), width=1)
    draw_centered_text(d, cx_n, 235, t_nh, f_tag, (*CYAN, 255))

    return Image.alpha_composite(base_rgba, ov)


def compose_video_2():
    t0 = time.time()
    print("[V2] Loading 3D frame sequences...", flush=True)
    f_tor_alc = load_seq("energy_alc")
    f_bm = load_seq("energy_bm")
    f_lc_sub = load_seq("v2_lc_sub")
    f_lc_sup = load_seq("v2_lc_sup")
    f_delta = load_seq("v2_act3_delta")

    cb_energy = build_clean_colorbar_from_pv(
        "pv_colorbar_energy.png", 440,
        ["0", "25%", "50%", "75%", "100% Peak"],
        "Normalized Negative Energy Density |T₀₀| / |T₀₀|_max",
    )
    scoreboard = make_v2_scoreboard()

    # Act schedule (total = 600 frames = 25.00 s @ 24 fps)
    # Act 1:   0..155 (6.5 s) — Exotic Negative-Energy Torus vs Bobrick-Martire Positive-Energy Shell
    # Act 2: 156..323 (7.0 s) — 3D Light-Cone Tipping & Apparent Horizon (0.5 c vs 1.5 c)
    # Act 3: 324..455 (5.5 s) — Wall-Thickness Delta Scaling (20 m -> 10 m -> 5 m)
    # Act 4: 456..599 (6.0 s) — Spacious Ohmframe Closing Scoreboard
    FADE = 10

    def render_act1(idx_local, n_local):
        u = idx_local / float(max(1, n_local - 1))
        left = sample_frame(f_tor_alc, u)
        right = sample_frame(f_bm, u)
        canvas = Image.new("RGB", (W, H), BG_CANVAS)
        canvas.paste(left, (0, 0))
        canvas.paste(right, (960, 0))
        rgba = canvas.convert("RGBA")
        rgba = draw_split_divider(rgba)
        rgba = draw_pill_header(
            rgba, cx=480, y_top=78,
            title="EXOTIC NEGATIVE-ENERGY TORUS  (v_s = c)",
            subtitle="T₀₀ < 0  ·  WEC Violated  ·  −0.0189 to −0.4136 M_sun",
            accent_rgb=ORANGE,
        )
        rgba = draw_pill_header(
            rgba, cx=1440, y_top=78,
            title="BOBRICK–MARTIRE SHELL  (v_s = 0.5 c)",
            subtitle="T₀₀ ≥ 0  ·  WEC Satisfied  ·  +0.0218 M_sun (Zero Exotic Matter)",
            accent_rgb=GREEN,
        )
        rgba = draw_colorbar_pill(rgba, cb_energy, cx=480, y_bottom=1054)

        # Matching clean positive-energy emerald scale legend under right pane
        ov = Image.new("RGBA", rgba.size, (0, 0, 0, 0))
        od = ImageDraw.Draw(ov)
        px0, py0, px1, py1 = 1190, 956, 1690, 1054
        od.rounded_rectangle([px0, py0, px1, py1], radius=11,
                             fill=(11, 15, 26, 216), outline=(*CARD_BORDER, 225), width=1)
        # Emerald gradient bar
        gx0, gy0, gx1, gy1 = px0 + 28, py0 + 18, px1 - 28, py0 + 42
        for x in range(gx0, gx1):
            t = (x - gx0) / float(max(1, gx1 - gx0 - 1))
            r = int(6 + (167 - 6) * (t ** 1.4))
            g = int(44 + (243 - 44) * (t ** 0.7))
            b = int(34 + (208 - 34) * (t ** 1.1))
            od.line([(x, gy0), (x, gy1)], fill=(r, g, b, 255))
        od.rectangle([gx0, gy0, gx1, gy1], outline=(148, 163, 184, 220), width=1)
        f_sm = brand.load_sans_font(15, bold=True)
        draw_centered_text(od, 1440, py0 + 52, "Positive Energy Density T₀₀ ≥ 0  (Ordinary Stress-Energy)", f_sm, (*GREEN, 248))
        rgba = Image.alpha_composite(rgba, ov)
        return rgba.convert("RGB")

    def render_act2(idx_local, n_local):
        u = idx_local / float(max(1, n_local - 1))
        left = sample_frame(f_lc_sub, u, nearest=True)
        right = sample_frame(f_lc_sup, u, nearest=True)
        canvas = Image.new("RGB", (W, H), BG_CANVAS)
        canvas.paste(left, (0, 0))
        canvas.paste(right, (960, 0))
        rgba = canvas.convert("RGBA")
        rgba = draw_split_divider(rgba)
        rgba = draw_pill_header(
            rgba, cx=480, y_top=78,
            title="SUBLUMINAL  (v_s = 0.5 c) — STEERABLE",
            subtitle="min v₊ = +0.5 c > 0  ·  No Horizon  ·  Light Escapes Front Wall",
            accent_rgb=CYAN,
        )
        rgba = draw_pill_header(
            rgba, cx=1440, y_top=78,
            title="SUPERLUMINAL  (v_s = 1.5 c) — HORIZON LOCKED",
            subtitle="r_h = 103.47 m  ·  min v₊ = −0.5 c < 0  ·  Causally Cut Off",
            accent_rgb=ORANGE,
        )
        rgba = draw_lightcone_axis_labels(rgba)
        return rgba.convert("RGB")

    def render_act3(idx_local, n_local):
        u = idx_local / float(max(1, n_local - 1))
        base = sample_frame(f_delta, u).convert("RGBA")
        # Smoothly grow bars in first 0.9 s then hold rock-steady for ~4.6 s!
        reveal = min(1.0, idx_local / 22.0)
        reveal_eased = 1.0 - (1.0 - reveal) ** 3
        base = draw_delta_scaling_overlay(base, reveal_t=reveal_eased)
        return base.convert("RGB")

    out_mp4 = os.path.join(STUDY_ROOT, "video_02_energy_and_horizon.mp4")
    encode_video(out_mp4, [
        (0, 156, render_act1),
        (156, 324, render_act2),
        (324, 456, render_act3),
        (456, 600, lambda i, n: scoreboard),
    ], fade_frames=FADE)
    print(f"[V2] Finished {out_mp4} in {time.time() - t0:.1f}s", flush=True)
    return out_mp4


# ---------------------------------------------------------------------------
# FFmpeg Streaming Encoder & QC Frame Extractor
# ---------------------------------------------------------------------------
def encode_video(out_mp4, segments, fade_frames=10):
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [
        ffmpeg, "-y",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-pix_fmt", "rgb24",
        "-s", f"{W}x{H}",
        "-r", str(FPS),
        "-i", "-",
        "-c:v", "libx264",
        "-profile:v", "high",
        "-level:v", "4.1",
        "-pix_fmt", "yuv420p",
        "-crf", "17",
        "-preset", "medium",
        "-movflags", "+faststart",
        out_mp4,
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    brand_ov = brand.make_video_brand_overlay(W, H)

    def get_seg_frame(seg_idx, global_f):
        s0, s1, fn = segments[seg_idx]
        local_i = max(0, min(s1 - s0 - 1, global_f - s0))
        return fn(local_i, s1 - s0)

    for f in range(N_TOTAL):
        # Find active segment
        cur_idx = 0
        for idx, (s0, s1, _) in enumerate(segments):
            if s0 <= f < s1:
                cur_idx = idx
                break
        s0, s1, _ = segments[cur_idx]
        frame = get_seg_frame(cur_idx, f)

        # Smooth crossfade from previous segment at start of act
        if cur_idx > 0 and (f - s0) < fade_frames:
            alpha = (f - s0 + 1) / float(fade_frames + 1)
            prev_frame = get_seg_frame(cur_idx - 1, segments[cur_idx - 1][1] - 1)
            frame = crossfade(prev_frame, frame, alpha)

        # Apply locked constant top-right Ohmframe pill across EVERY frame
        branded = Image.alpha_composite(frame.convert("RGBA"), brand_ov).convert("RGB")
        proc.stdin.write(branded.tobytes())

    proc.stdin.close()
    _, err = proc.communicate()
    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg encode failed ({proc.returncode}): {err.decode('utf-8', errors='ignore')}")


def extract_qc_and_probe(mp4_path, prefix, timestamps):
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    # Stream probe
    pr = subprocess.run([ffmpeg, "-i", mp4_path], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    print(f"=== PROBE {os.path.basename(mp4_path)} ({os.path.getsize(mp4_path):,} B) ===")
    for line in pr.stderr.splitlines():
        if any(k in line for k in ("Duration:", "Stream #0")):
            print(" ", line.strip())

    out_paths = []
    for idx, ts in enumerate(timestamps, 1):
        out_png = os.path.join(QC_DIR, f"{prefix}_qc_{idx:02d}_{str(ts).replace('.', 'p')}s.png")
        subprocess.run(
            [ffmpeg, "-y", "-ss", str(ts), "-i", mp4_path, "-frames:v", "1", out_png],
            check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )
        out_paths.append(out_png)
        print(f"  QC -> {out_png}")
    return out_paths


if __name__ == "__main__":
    mp4_1 = compose_video_1()
    extract_qc_and_probe(mp4_1, "v1", [2.0, 7.5, 11.5, 16.0, 22.0])
    mp4_2 = compose_video_2()
    extract_qc_and_probe(mp4_2, "v2", [3.0, 9.0, 12.0, 16.5, 22.5])
