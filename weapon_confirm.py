# weapon_confirm.py
# Multi-stage confirmation engine
# Confirms whether a detection is a genuine weapon threat

import cv2
import numpy as np
from weapon_config import CLASSES, SAFE_KNIFE_CONTEXTS

# ── Rifle feature checks ──────────────────────────────────────
def analyse_rifle_features(crop):
    h, w = crop.shape[:2]
    gray  = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    score = 0
    flags = []

    # Elongation — rifles are very long relative to height
    ratio = w / max(h, 1)
    if ratio > 2.5:
        score += 2; flags.append("elongated_shape")

    # Edge density — rifles have strong linear edges
    edges     = cv2.Canny(gray, 50, 150)
    edge_den  = np.sum(edges > 0) / (h * w)
    if edge_den > 0.08:
        score += 1; flags.append("high_edge_density")

    # Dark barrel region — barrel tends to be dark cylindrical region
    dark_mask = gray < 80
    dark_ratio = np.sum(dark_mask) / (h * w)
    if dark_ratio > 0.15:
        score += 1; flags.append("dark_barrel_region")

    # Horizontal line detection — barrel is a strong horizontal line
    lines = cv2.HoughLinesP(edges, 1, np.pi/180, 40,
                             minLineLength=w//3, maxLineGap=10)
    if lines is not None and len(lines) > 0:
        score += 2; flags.append("barrel_line_detected")

    # Scope/attachment — small rectangular protrusion on top
    top_strip = gray[:h//4, :]
    top_edges = cv2.Canny(top_strip, 50, 150)
    if np.sum(top_edges > 0) / max(top_strip.size, 1) > 0.05:
        score += 1; flags.append("possible_scope_attachment")

    # Magazine region — rectangular protrusion at bottom-center
    bottom_center = gray[h//2:, w//3:2*w//3]
    bc_edges = cv2.Canny(bottom_center, 50, 150)
    if np.sum(bc_edges > 0) / max(bottom_center.size, 1) > 0.06:
        score += 1; flags.append("possible_magazine")

    return score, flags

# ── Knife feature checks ──────────────────────────────────────
def analyse_knife_features(crop):
    h, w    = crop.shape[:2]
    gray    = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    score   = 0
    flags   = []

    # Blade reflection — knives have bright specular regions
    bright_mask  = gray > 200
    bright_ratio = np.sum(bright_mask) / (h * w)
    if bright_ratio > 0.05:
        score += 2; flags.append("blade_reflection")

    # Sharp edge — strong diagonal edges
    edges = cv2.Canny(gray, 60, 160)
    lines = cv2.HoughLinesP(edges, 1, np.pi/180, 30,
                             minLineLength=min(h,w)//3, maxLineGap=5)
    if lines is not None and len(lines) > 0:
        score += 2; flags.append("sharp_edge_detected")

    # Blade taper — narrow at one end, wider at other
    rows_sum = np.sum(edges > 0, axis=1)
    if rows_sum.max() > 0:
        taper = rows_sum.std() / (rows_sum.mean() + 1e-6)
        if taper > 0.5:
            score += 1; flags.append("blade_taper")

    # Handle contrast — handle region darker than blade
    upper = gray[:h//2, :]
    lower = gray[h//2:, :]
    if abs(float(upper.mean()) - float(lower.mean())) > 30:
        score += 1; flags.append("handle_blade_contrast")

    return score, flags

# ── Context analysis — safe knife usage ─────────────────────
def check_safe_context(scene_frame, bbox):
    x1,y1,x2,y2 = bbox
    h, w = scene_frame.shape[:2]

    # Analyse the area AROUND the detection for context clues
    # Look for counter/table surfaces (horizontal lines below weapon)
    pad    = 80
    ctx_x1 = max(0, x1-pad)
    ctx_y1 = max(0, y1-pad)
    ctx_x2 = min(w, x2+pad)
    ctx_y2 = min(h, y2+pad)

    ctx_region = scene_frame[ctx_y1:ctx_y2, ctx_x1:ctx_x2]
    gray_ctx   = cv2.cvtColor(ctx_region, cv2.COLOR_BGR2GRAY)

    # Detect horizontal surfaces (tables, counters, chopping boards)
    edges  = cv2.Canny(gray_ctx, 50, 150)
    lines  = cv2.HoughLinesP(edges, 1, np.pi/180, 30,
                              minLineLength=ctx_region.shape[1]//3,
                              maxLineGap=15)
    horiz_lines = 0
    if lines is not None:
        for line in lines:
            x1l,y1l,x2l,y2l = line[0]
            angle = abs(np.degrees(np.arctan2(y2l-y1l, x2l-x1l)))
            if angle < 15 or angle > 165:
                horiz_lines += 1

    # Green/food colors in surrounding context
    hsv      = cv2.cvtColor(ctx_region, cv2.COLOR_BGR2HSV)
    green_m  = cv2.inRange(hsv, (35,40,40),(85,255,255))
    yellow_m = cv2.inRange(hsv, (20,40,40),(35,255,255))
    food_ratio = (np.sum(green_m>0) + np.sum(yellow_m>0)) / max(ctx_region.size//3, 1)

    safe_signals = 0
    safe_reasons = []

    if horiz_lines >= 2:
        safe_signals += 2; safe_reasons.append("counter_or_table_surface")
    if food_ratio > 0.1:
        safe_signals += 2; safe_reasons.append("food_colors_in_scene")

    return safe_signals, safe_reasons

# ── Holding posture — aggressive vs normal ───────────────────
def check_holding_posture(scene_frame, bbox):
    x1,y1,x2,y2 = bbox
    h, w = scene_frame.shape[:2]

    # Look below and around the weapon for arm/body posture
    arm_region = scene_frame[min(y2,h-1):min(y2+80,h),
                              max(x1-20,0):min(x2+20,w)]
    if arm_region.size == 0:
        return 0, []

    # Skin tone detection in arm region
    ycrcb    = cv2.cvtColor(arm_region, cv2.COLOR_BGR2YCrCb)
    skin_m   = cv2.inRange(ycrcb, (0,133,77),(255,173,127))
    skin_ratio = np.sum(skin_m>0) / max(arm_region.size//3, 1)

    flags = []
    score = 0
    if skin_ratio > 0.15:
        score += 1; flags.append("person_holding_weapon")

    # Elevated position — weapon held high is aggressive
    center_y = (y1+y2)//2
    if center_y < h//3:
        score += 2; flags.append("weapon_raised_high")
    elif center_y < h//2:
        score += 1; flags.append("weapon_at_mid_level")

    return score, flags

# ════════════════════════════════════════════════════════════
#  MASTER CONFIRMATION
# ════════════════════════════════════════════════════════════
def confirm_detection(scene_frame, bbox, class_name, model_conf):
    x1,y1,x2,y2 = [int(v) for v in bbox]
    h, w = scene_frame.shape[:2]
    x1,y1 = max(0,x1),max(0,y1)
    x2,y2 = min(w,x2),min(h,y2)

    crop = scene_frame[y1:y2, x1:x2]
    if crop.size == 0:
        return False, 0.0, ["empty_crop"]

    all_flags   = []
    threat_score = 0
    safe_score   = 0

    # Model confidence base
    threat_score += model_conf * 3

    if class_name == "rifle":
        feat_score, feat_flags = analyse_rifle_features(crop)
        threat_score += feat_score
        all_flags    += feat_flags

        hold_score, hold_flags = check_holding_posture(scene_frame, (x1,y1,x2,y2))
        threat_score += hold_score
        all_flags    += hold_flags

        # Rifles in civilian contexts are always flagged
        confirmed = threat_score >= 6.0
        final_conf = min(1.0, threat_score / 8.0)

    elif class_name == "knife":
        feat_score, feat_flags = analyse_knife_features(crop)
        threat_score += feat_score
        all_flags    += feat_flags

        ctx_score, ctx_flags = check_safe_context(scene_frame, (x1,y1,x2,y2))
        safe_score += ctx_score
        all_flags  += ctx_flags

        hold_score, hold_flags = check_holding_posture(scene_frame, (x1,y1,x2,y2))
        threat_score += hold_score
        all_flags    += hold_flags

        # Knife: only threat if threat > safe
        net   = threat_score - safe_score
        confirmed  = net >= 3.0
        final_conf = min(1.0, max(0.0, net / 6.0))

    else:
        confirmed  = model_conf > 0.5
        final_conf = model_conf

    return confirmed, round(final_conf, 3), all_flags