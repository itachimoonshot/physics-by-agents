"""Pillow + FFmpeg compositor for Study: warp-natario-metric-concept
Deliverables:
  - article-pack\cover.png   (2500x1000, 5:2, ZERO title/body text, ONLY Ohmframe 44 px bottom-right pill)
  - article-pack\cutaway.png (1920x1080, CAD 90-deg Cryostat Cutaway | Abaqus C3D8I 20 T Lorentz Stress)
  - video_03_concept_craft.mp4 (25.00 s, 600 frames @ 24 fps, 1920x1080, H.264 High yuv420p)

Uses locked Ohmframe brand overlay helper:
  ..\\_brand_overlay.py
"""
import argparse
import math
import os
import subprocess
import sys
import time

import imageio_ffmpeg
from PIL import Image, ImageDraw

STUDY_ROOT = r"."
PV_DIR = os.path.join(STUDY_ROOT, "paraview")
PACK_DIR = os.path.join(STUDY_ROOT, "article-pack")
BLENDER_DIR = os.path.join(STUDY_ROOT, "blender")
RAW_DIR = os.path.join(BLENDER_DIR, "raw_stills")
V3_FRAMES = os.path.join(BLENDER_DIR, "frames_v3")
QC_DIR = os.path.join(BLENDER_DIR, "qc")

os.makedirs(PACK_DIR, exist_ok=True)
os.makedirs(QC_DIR, exist_ok=True)

sys.path.insert(0, r"..")
import _brand_overlay as brand

W, H = 1920, 1080
FPS = 24
N_TOTAL = 600  # 25.00 s @ 24 fps

BG_CANVAS = (11, 15, 26)
CARD_BG = (17, 22, 34)
CARD_BORDER = (45, 55, 72)
CYAN = brand.PALETTE["cyan"]
ORANGE = brand.PALETTE["orange"]
AMBER = brand.PALETTE["amber"]
GREEN = brand.PALETTE["green"]
WHITE = brand.PALETTE["white"]
LIGHT = brand.PALETTE["light"]
MUTED = brand.PALETTE["muted"]


def load_seq(subdir):
    d = os.path.join(V3_FRAMES, subdir)
    files = sorted(f for f in os.listdir(d) if f.endswith(".png"))
    if not files:
        raise FileNotFoundError(f"No PNG frames in {d}")
    return [Image.open(os.path.join(d, f)).convert("RGB") for f in files]


def sample_frame(frames, u):
    n = len(frames)
    if n == 1:
        return frames[0]
    pos = max(0.0, min(1.0, u)) * (n - 1)
    i0 = int(math.floor(pos))
    i1 = min(i0 + 1, n - 1)
    fr = pos - i0
    if fr < 1e-4 or i0 == i1:
        return frames[i0]
    return Image.blend(frames[i0], frames[i1], fr)


def load_colorbar_rgba(filename, target_w):
    im = Image.open(os.path.join(PV_DIR, filename)).convert("RGBA")
    bbox = im.getbbox()
    if bbox:
        im = im.crop(bbox)
    aspect = im.height / float(im.width)
    target_h = max(20, int(round(target_w * aspect)))
    return im.resize((target_w, target_h), Image.Resampling.LANCZOS)


def draw_centered_text(draw, cx, y, text, font, fill):
    bb = draw.textbbox((0, 0), text, font=font)
    tw = bb[2] - bb[0]
    draw.text((cx - tw / 2.0, y), text, font=font, fill=fill)


def draw_pill_header(base_rgba, cx, y_top, title, subtitle, accent_rgb, max_w=880):
    assert y_top >= brand.VIDEO_SPLIT_PILL_MIN_Y, f"y_top={y_top} violates >=74 px clearance!"
    f_title = brand.load_sans_font(21, bold=True)
    f_sub = brand.load_sans_font(15, bold=False)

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
                         fill=(11, 15, 26, 214), outline=(*CARD_BORDER, 235), width=1)
    od.rounded_rectangle([x0 + 1, y0 + 1, x0 + 6, y0 + pill_h - 1], radius=3, fill=(*accent_rgb, 245))
    draw_centered_text(od, cx + 2, y0 + 9, title, f_title, (*WHITE, 255))
    draw_centered_text(od, cx + 2, y0 + 14 + h1, subtitle, f_sub, (*LIGHT, 232))
    return Image.alpha_composite(base_rgba, ov)


def draw_left_header(base_rgba, x_left, y_top, title, subtitle, accent_rgb):
    assert y_top >= brand.VIDEO_SPLIT_PILL_MIN_Y
    f_title = brand.load_sans_font(21, bold=True)
    f_sub = brand.load_sans_font(16, bold=False)
    ov = Image.new("RGBA", base_rgba.size, (0, 0, 0, 0))
    od = ImageDraw.Draw(ov)
    bb1 = od.textbbox((0, 0), title, font=f_title)
    bb2 = od.textbbox((0, 0), subtitle, font=f_sub)
    w1, h1 = bb1[2] - bb1[0], bb1[3] - bb1[1]
    w2, h2 = bb2[2] - bb2[0], bb2[3] - bb2[1]
    pw = max(w1, w2) + 46
    ph = h1 + h2 + 28
    od.rounded_rectangle([x_left, y_top, x_left + pw, y_top + ph], radius=11,
                         fill=(11, 15, 26, 214), outline=(*CARD_BORDER, 235), width=1)
    od.rounded_rectangle([x_left + 1, y_top + 1, x_left + 6, y_top + ph - 1], radius=3, fill=(*accent_rgb, 245))
    od.text((x_left + 22, y_top + 9), title, font=f_title, fill=(*WHITE, 255))
    od.text((x_left + 22, y_top + 14 + h1), subtitle, font=f_sub, fill=(*LIGHT, 232))
    return Image.alpha_composite(base_rgba, ov)


def draw_bottom_caption(base_rgba, text, x_left=36, y_bottom=1044, accent_rgb=CYAN):
    f = brand.load_sans_font(18, bold=True)
    ov = Image.new("RGBA", base_rgba.size, (0, 0, 0, 0))
    od = ImageDraw.Draw(ov)
    bb = od.textbbox((0, 0), text, font=f)
    tw, th = bb[2] - bb[0], bb[3] - bb[1]
    pad_x, pad_y = 20, 11
    y0 = y_bottom - th - 2 * pad_y
    od.rounded_rectangle([x_left, y0, x_left + tw + 2 * pad_x + 8, y_bottom], radius=9,
                         fill=(11, 15, 26, 212), outline=(*CARD_BORDER, 230), width=1)
    od.rectangle([x_left + 1, y0 + 6, x_left + 5, y_bottom - 6], fill=(*accent_rgb, 245))
    od.text((x_left + pad_x + 4, y0 + pad_y - bb[1]), text, font=f, fill=(*WHITE, 248))
    return Image.alpha_composite(base_rgba, ov)


def draw_colorbar_pill(base_rgba, cb_img, cx, y_bottom=1052, extra_note=None):
    ov = Image.new("RGBA", base_rgba.size, (0, 0, 0, 0))
    od = ImageDraw.Draw(ov)
    pad_x, pad_y = 24, 10
    note_h = 0
    f_note = brand.load_sans_font(15, bold=False)
    if extra_note:
        bb = od.textbbox((0, 0), extra_note, font=f_note)
        note_h = (bb[3] - bb[1]) + 10
        note_w = (bb[2] - bb[0]) + 44
    else:
        note_w = 0
    pw = max(cb_img.width + 2 * pad_x, note_w)
    ph = cb_img.height + 2 * pad_y + note_h
    x0 = int(round(cx - pw / 2.0))
    y0 = int(round(y_bottom - ph))
    od.rounded_rectangle([x0, y0, x0 + pw, y0 + ph], radius=11,
                         fill=(11, 15, 26, 220), outline=(*CARD_BORDER, 225), width=1)
    ov.alpha_composite(cb_img, (int(round(cx - cb_img.width / 2.0)), y0 + pad_y))
    if extra_note:
        draw_centered_text(od, cx, y0 + pad_y + cb_img.height + 4, extra_note, f_note, (*LIGHT, 235))
    return Image.alpha_composite(base_rgba, ov)


# ---------------------------------------------------------------------------
# 1. Compose Cycles Stills (cover.png & cutaway.png)
# ---------------------------------------------------------------------------
def compose_stills():
    # cover.png: 2500x1000 exact 5:2, ZERO title/body text, ONLY Ohmframe 44 px bottom-right pill!
    cover_raw = Image.open(os.path.join(RAW_DIR, "cover_raw.png")).convert("RGB")
    assert cover_raw.size == (2500, 1000), f"Unexpected cover size {cover_raw.size}"
    cover_out = brand.apply_cover_brand(cover_raw)
    cover_path = os.path.join(PACK_DIR, "cover.png")
    cover_out.save(cover_path, "PNG", compress_level=6)
    print(f"[COVER] Saved {cover_path} ({cover_out.size}, {os.path.getsize(cover_path):,} B)", flush=True)

    # cutaway.png: 1920x1080 dual split (CAD Cryostat Cutaway | Abaqus C3D8I 20 T Lorentz Load Path)
    left = Image.open(os.path.join(RAW_DIR, "cutaway_left_raw.png")).convert("RGB")
    right = Image.open(os.path.join(RAW_DIR, "cutaway_right_raw.png")).convert("RGB")
    canvas = Image.new("RGB", (W, H), BG_CANVAS)
    canvas.paste(left, (0, 0))
    canvas.paste(right, (960, 0))
    rgba = canvas.convert("RGBA")

    # Crisp split divider
    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    ImageDraw.Draw(ov).rectangle([W // 2 - 1, 70, W // 2 + 1, H - 18], fill=(38, 52, 74, 225))
    rgba = Image.alpha_composite(rgba, ov)

    rgba = draw_pill_header(
        rgba, cx=480, y_top=78,
        title="90° CRYOSTAT CUTAWAY — 20 T REBCO RING",
        subtitle="6-Stack REBCO Coils · LHe Manifolds · Ti-6Al-4V Flexure Struts (R = 10 m)",
        accent_rgb=CYAN,
    )
    rgba = draw_pill_header(
        rgba, cx=1440, y_top=78,
        title="ABAQUS C3D8I 20 T LORENTZ LOAD PATH (25× BOW)",
        subtitle="Bore 940.9 MPa (SF 1.32) · +35.8 mm Growth · Struts 463.3 MPa (SF 2.37)",
        accent_rgb=ORANGE,
    )
    cb_mises = load_colorbar_rgba("pv_colorbar_ring_mises.png", 520)
    rgba = draw_colorbar_pill(
        rgba, cb_mises, cx=W // 2, y_bottom=1054,
        extra_note="P_mag = 159.2 MPa bore pressure · 863.1 MPa hoop (1.84% vs Lamé) · Flexures take only 0.53% radial load",
    )

    # Constant 36 px top-right Ohmframe pill (y_top=20, x_right=1888)
    cutaway_out = brand.apply_cutaway_brand(rgba.convert("RGB"))
    cutaway_path = os.path.join(PACK_DIR, "cutaway.png")
    cutaway_out.save(cutaway_path, "PNG", compress_level=6)
    print(f"[CUTAWAY] Saved {cutaway_path} ({cutaway_out.size}, {os.path.getsize(cutaway_path):,} B)", flush=True)


# ---------------------------------------------------------------------------
# 2. Compose Video 3: Concept Spacecraft Testbed (25.00 s = 600 frames)
# ---------------------------------------------------------------------------
def make_v3_scoreboard():
    img = Image.new("RGBA", (W, H), (*BG_CANVAS, 255))
    d = ImageDraw.Draw(img)
    d.rectangle([80, 102, 1840, 105], fill=(*CYAN, 170))

    f_eyebrow = brand.load_sans_font(18, bold=True)
    f_title = brand.load_display_font(52, weight=700, width=88)
    f_sub = brand.load_sans_font(21, bold=False)
    f_card_h = brand.load_sans_font(22, bold=True)
    f_big = brand.load_display_font(54, weight=700, width=88)
    f_lbl = brand.load_sans_font(17, bold=False)
    f_mono = brand.load_mono_font(18)
    f_ver = brand.load_sans_font(20, bold=True)

    d.text((84, 122), "OHMFRAME TOROIDAL FIELD-RING TESTBED  ·  ENGINEERING vs RELATIVITY", font=f_eyebrow, fill=(*CYAN, 245))
    d.text((84, 152), "20 T SUPERCONDUCTING RING FEA & ADM ENERGY REALITY", font=f_title, fill=(*WHITE, 255))
    d.text((84, 218), "1:10 Subscale Cryo Spacecraft (R = 10 m, SIMULIA Abaqus C3D8I)  ·  3+1 ADM Macro Bubble (R = 100 m, Δ = 10 m)",
           font=f_sub, fill=(*MUTED, 245))

    # Left Big Panel: Real Abaqus 20 T Structural Testbed (855 px wide)
    lx0, ly0, lx1, ly1 = 80, 282, 938, 818
    d.rounded_rectangle([lx0, ly0, lx1, ly1], radius=16, fill=(*CARD_BG, 248), outline=(*CARD_BORDER, 240), width=2)
    d.rounded_rectangle([lx0 + 2, ly0 + 2, lx1 - 2, ly0 + 10], radius=4, fill=(*CYAN, 245))
    d.text((lx0 + 30, ly0 + 28), "REAL ABAQUS C3D8I 20 T RING STRUCTURE (L2 = 5,472 HEXES)", font=f_card_h, fill=(*CYAN, 245))

    # 2x2 metric tiles inside Left Panel
    tiles = [
        ("940.9 MPa", "Peak Cryo Inconel 718 VM", "SF = 1.32 vs 1,240 MPa yield", ORANGE),
        ("+35.81 mm", "Radial Lorentz Breathing", "0.28% vs Lamé 35.91 mm", CYAN),
        ("463.3 MPa", "6 Ti-6Al-4V Flexure Struts", "SF = 2.37 · 2 g axial (9.38 MN)", GREEN),
        ("0.53%", "Strut Radial Force Share", "Isolates 37,837 MN magnetic load", AMBER),
    ]
    for idx, (val, l1, l2, acc) in enumerate(tiles):
        col_i = idx % 2
        row_i = idx // 2
        tx0 = lx0 + 28 + col_i * 408
        ty0 = ly0 + 82 + row_i * 195
        d.rounded_rectangle([tx0, ty0, tx0 + 390, ty0 + 172], radius=12,
                            fill=(11, 15, 26, 225), outline=(*CARD_BORDER, 210), width=1)
        d.text((tx0 + 22, ty0 + 18), val, font=f_big, fill=(*acc, 255))
        d.text((tx0 + 22, ty0 + 96), l1, font=brand.load_sans_font(18, bold=True), fill=(*WHITE, 250))
        d.text((tx0 + 22, ty0 + 126), l2, font=f_lbl, fill=(*MUTED, 235))

    d.text((lx0 + 30, ly1 - 46), "Bore hoop 863.1 MPa (1.84% vs Lamé) · L1→L2 mesh shift ≤ 0.77%", font=f_mono, fill=(*LIGHT, 232))

    # Right Big Panel: 3+1 ADM Warp Energy Scaling Reality (855 px wide)
    rx0, ry0, rx1, ry1 = 982, 282, 1840, 818
    d.rounded_rectangle([rx0, ry0, rx1, ry1], radius=16, fill=(*CARD_BG, 248), outline=(*CARD_BORDER, 240), width=2)
    d.rounded_rectangle([rx0 + 2, ry0 + 2, rx1 - 2, ry0 + 10], radius=4, fill=(*ORANGE, 245))
    d.text((rx0 + 30, ry0 + 28), "3+1 ADM WARP METRIC REALITY (R = 100 m, Δ = 10 m)", font=f_card_h, fill=(*ORANGE, 245))

    rows_adm = [
        ("ALCUBIERRE (1.0 c)", "-0.0189 M_sun", "−19.8 M_Jup · |θ| = 0.050 m⁻¹ · WEC Violated", ORANGE),
        ("NATÁRIO (1.0 c)", "-0.4136 M_sun", "−433.3 M_Jup · div(X) = 0 · 21.9× Shear Cost", AMBER),
        ("BOBRICK–MARTIRE (0.5 c)", "+0.0218 M_sun", "Positive Shell · Zero Exotic Matter · WEC Pass", GREEN),
    ]
    for idx, (m_name, m_val, m_desc, acc) in enumerate(rows_adm):
        ry = ry0 + 84 + idx * 136
        d.rounded_rectangle([rx0 + 28, ry, rx1 - 28, ry + 116], radius=12,
                            fill=(11, 15, 26, 225), outline=(*acc, 180), width=1)
        d.text((rx0 + 48, ry + 14), m_name, font=brand.load_sans_font(19, bold=True), fill=(*acc, 255))
        d.text((rx0 + 475, ry + 8), m_val, font=brand.load_display_font(38, weight=700, width=88), fill=(*WHITE, 255))
        d.text((rx0 + 48, ry + 64), m_desc, font=f_mono, fill=(*LIGHT, 232))

    d.text((rx0 + 30, ry1 - 46), "Superluminal 1.5 c horizon locks at r_h = 103.47 m (0.0005% err)", font=f_mono, fill=(*AMBER, 238))

    # Verification Gate Banner
    y_ver = 848
    d.rounded_rectangle([80, y_ver, 1840, y_ver + 70], radius=12,
                        fill=(14, 28, 26, 240), outline=(*GREEN, 210), width=2)
    draw_centered_text(
        d, W / 2.0, y_ver + 21,
        "4/4 ADM VERIFICATION GATES PASS  ·  ABAQUS LAMÉ & MESH CONVERGENCE PASS (≤ 0.77%)  ·  8/8 WATERTIGHT CAD",
        f_ver, (*GREEN, 255),
    )

    img = brand.draw_scoreboard_footer(img, y_center=1008)
    return img.convert("RGB")


def compose_video_3():
    t0 = time.time()
    print("[V3] Loading 3D frame sequences...", flush=True)
    f_act1 = load_seq("act1_hero")
    f_act2_pre = load_seq("act2_full_pre")
    f_act2_cut = load_seq("act2_cutaway")
    f_act3 = load_seq("act3_fea")

    cb_mises = load_colorbar_rgba("pv_colorbar_ring_mises.png", 500)
    scoreboard = make_v3_scoreboard()

    # Act schedule (total = 600 frames = 25.00 s @ 24 fps)
    # Act 1:   0..143 (6.0 s) — Slow orbital hero reveal + Natario shear-streamline filaments
    # Act 2: 144..299 (6.5 s) — 90-deg Cryostat Cutaway reveal (smooth outer jacket dissolve -> REBCO coils)
    # Act 3: 300..455 (6.5 s) — Real Abaqus 20 T Lorentz load-path & 25x radial breathing morph
    # Act 4: 456..599 (6.0 s) — Spacious Ohmframe closing engineering & physics scoreboard
    FADE = 10

    def render_act1(idx_local, n_local):
        u = idx_local / float(max(1, n_local - 1))
        base = sample_frame(f_act1, u).convert("RGBA")
        base = draw_left_header(
            base, x_left=36, y_top=78,
            title="OHMFRAME TOROIDAL FIELD-RING TESTBED",
            subtitle="1:10 Subscale Concept (R = 10 m)  ·  Natário Shear Filaments (ADM R = 100 m)",
            accent_rgb=CYAN,
        )
        base = draw_bottom_caption(
            base,
            "SHEAR STREAMLINES WRAP CLEANLY AROUND TORUS  ·  CENTRAL MINKOWSKI HABITAT UNDISTURBED",
            x_left=36, y_bottom=1044, accent_rgb=CYAN,
        )
        return base.convert("RGB")

    def render_act2(idx_local, n_local):
        u = idx_local / float(max(1, n_local - 1))
        cut_img = sample_frame(f_act2_cut, u)
        # First ~24 frames smoothly dissolve from outer Inconel jacket into the 90-deg cutaway!
        if idx_local < 26:
            pre_u = idx_local / 25.0
            pre_img = sample_frame(f_act2_pre, pre_u)
            blend_a = idx_local / 25.0
            base = Image.blend(pre_img, cut_img, blend_a).convert("RGBA")
        else:
            base = cut_img.convert("RGBA")

        base = draw_left_header(
            base, x_left=36, y_top=78,
            title="90° CRYOSTAT CUTAWAY — 20 T SUPERCONDUCTING RING",
            subtitle="Inconel 718 Jacket  ·  6-Stack REBCO Coils + LHe Manifolds  ·  6 Ti-6Al-4V Bellows Flexures",
            accent_rgb=AMBER,
        )
        base = draw_bottom_caption(
            base,
            "CORRUGATED RADIAL BELLOWS ISOLATE +35.8 mm RING GROWTH FROM CENTRAL HABITAT",
            x_left=36, y_bottom=1044, accent_rgb=AMBER,
        )
        return base.convert("RGB")

    def render_act3(idx_local, n_local):
        u = idx_local / float(max(1, n_local - 1))
        base = sample_frame(f_act3, u).convert("RGBA")
        base = draw_left_header(
            base, x_left=36, y_top=78,
            title="SIMULIA ABAQUS C3D8I — 20 T LORENTZ LOAD PATH (25× GROWTH)",
            subtitle="P_mag = 159.2 MPa · Bore 940.9 MPa (SF 1.32) · Hoop 863.1 MPa · Struts 463.3 MPa (SF 2.37)",
            accent_rgb=ORANGE,
        )
        base = draw_colorbar_pill(
            base, cb_mises, cx=W // 2, y_bottom=1054,
            extra_note="Radial breathing +35.81 mm (0.28% vs Lamé) · Flexures take only 0.53% of 37,837 MN magnetic load",
        )
        return base.convert("RGB")

    out_mp4 = os.path.join(STUDY_ROOT, "video_03_concept_craft.mp4")
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [
        ffmpeg, "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
        "-c:v", "libx264", "-profile:v", "high", "-level:v", "4.1",
        "-pix_fmt", "yuv420p", "-crf", "17", "-preset", "medium",
        "-movflags", "+faststart", out_mp4,
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    brand_ov = brand.make_video_brand_overlay(W, H)

    segments = [
        (0, 144, render_act1),
        (144, 300, render_act2),
        (300, 456, render_act3),
        (456, 600, lambda i, n: scoreboard),
    ]

    def get_seg_frame(seg_idx, global_f):
        s0, s1, fn = segments[seg_idx]
        return fn(max(0, min(s1 - s0 - 1, global_f - s0)), s1 - s0)

    for f in range(N_TOTAL):
        cur_idx = 0
        for idx, (s0, s1, _) in enumerate(segments):
            if s0 <= f < s1:
                cur_idx = idx
                break
        s0, s1, _ = segments[cur_idx]
        frame = get_seg_frame(cur_idx, f)
        if cur_idx > 0 and (f - s0) < FADE:
            alpha = (f - s0 + 1) / float(FADE + 1)
            prev_frame = get_seg_frame(cur_idx - 1, segments[cur_idx - 1][1] - 1)
            frame = Image.blend(prev_frame, frame, alpha)
        branded = Image.alpha_composite(frame.convert("RGBA"), brand_ov).convert("RGB")
        proc.stdin.write(branded.tobytes())

    proc.stdin.close()
    _, err = proc.communicate()
    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg encode failed: {err.decode('utf-8', errors='ignore')}")

    # Stream probe & 5 QC frames
    pr = subprocess.run([ffmpeg, "-i", out_mp4], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    print(f"=== PROBE {os.path.basename(out_mp4)} ({os.path.getsize(out_mp4):,} B) ===")
    for line in pr.stderr.splitlines():
        if any(k in line for k in ("Duration:", "Stream #0")):
            print(" ", line.strip())

    for idx, ts in enumerate([2.5, 9.5, 14.5, 18.0, 22.5], 1):
        out_png = os.path.join(QC_DIR, f"v3_qc_{idx:02d}_{str(ts).replace('.', 'p')}s.png")
        subprocess.run([ffmpeg, "-y", "-ss", str(ts), "-i", out_mp4, "-frames:v", "1", out_png],
                       check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        print(f"  QC -> {out_png}")
    print(f"[V3] Finished {out_mp4} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["stills", "video3", "all"], default="all")
    args = p.parse_args()
    if args.mode in ("stills", "all"):
        compose_stills()
    if args.mode in ("video3", "all"):
        compose_video_3()
