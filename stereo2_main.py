"""
stereo2_main.py — Two-camera stereo overlay pipeline (v2).

All steps are in this single file; no stereo2_calibrate.py needed.

  Step 1  ROI              — drag two ROI boxes, one per camera
  Step 2  Sync             — one sync point for both cameras (sharp native loupe)
  Step 3  Cam A Intrinsics — grid calibration (Q to skip → estimate_K fallback)
  Step 4  Cam A Pose       — click sensors → solvePnP
  Step 5  Cam B Intrinsics — same for Camera B
  Step 6  Cam B Pose       — same for Camera B
  Step 7  Triangulate      — ray-gap cross-check vs MT ground truth
  Step 8  Playback         — side-by-side scrub overlay

Usage:
    python stereo2_main.py test.mp4 "OMSNI 24 MT.txt"
    python stereo2_main.py test.mp4 "OMSNI 24 MT.txt" --redo intrinsics_a
    python stereo2_main.py test.mp4 "OMSNI 24 MT.txt" --redo cam_a
    python stereo2_main.py test.mp4 "OMSNI 24 MT.txt" --session my.json
"""

import sys
import cv2
import argparse
import numpy as np
from pathlib import Path

from video_handler import VideoHandler
from mt_loader import MTData, SENSOR_LABELS
from sync_tool import SyncMapper
import stereo_session
import stereo_overlay
from stereo_triangulate import check_all, print_report
from stereo_utils import (
    put, is_enter, nav_keys, crop_roi, disp_scale_for,
    estimate_K, _pnp_once, _project_all, _annotate,
    TERM_SENSOR_IDS, C_BG_PANEL, C_BG_SEL, C_BG_PLACED,
    C_SEL, C_PLACED, C_DIM, C_TEXT,
)

MT_HZ = 240.0

# ── grid constants (edit to match your physical grid) ─────────────────────────
GRID_SQUARE_CM = 2.54   # one inch per square
GRID_COLS      = 20     # squares across  (intersections = GRID_COLS+1)
GRID_ROWS      = 29     # squares down    (intersections = GRID_ROWS+1)
MIN_GRID_PTS   = 8      # min points before ENTER is allowed

_GRID_PANEL_W = 370
_GRID_M       = 14
_C_BG_G       = (28,  28,  28)
_C_GRID_LINE  = (62,  62,  62)
_C_DOT        = (130, 130, 130)
_C_PLACED_G   = (0,   200, 255)
_C_PROJ_G     = (0,   220, 255)

# ── pose calibration panel constants ─────────────────────────────────────────
POSE_BODY_GROUPS = [
    ("Manikin [recommended]", frozenset({9, 10, 11})),
    ("Hands",                 frozenset({1, 2, 3, 4, 5})),
    ("Laryngoscope",          frozenset({14, 15})),
]
RECOMMENDED_POSE_SIDS = frozenset({9, 10, 11})
_PANEL_W = 272
_ROW_H   = 24
_HDR     = 46
_FOOT    = 42
MIN_PTS  = 4


# ══════════════════════════════════════════════════════════════════════════════
# Loupe helpers
# ══════════════════════════════════════════════════════════════════════════════

def _loupe_native_sync(disp, raw_frame, mx, my, pre_scale, dw, dh):
    """
    Sync-step loupe. Samples from raw_frame (full-res), not the display copy.
    mx, my are in display (scaled) coords; pre_scale maps them back to native.
    """
    r  = 55
    rH, rW = raw_frame.shape[:2]
    nx = int(round(mx / pre_scale));  ny = int(round(my / pre_scale))
    nx0, ny0 = max(0, nx-r), max(0, ny-r)
    nx1, ny1 = min(rW, nx+r), min(rH, ny+r)
    if nx1-nx0 < 8 or ny1-ny0 < 8:
        return
    lw = (nx1-nx0)*4;  lh = (ny1-ny0)*4
    lupe = cv2.resize(raw_frame[ny0:ny1, nx0:nx1], (lw, lh),
                      interpolation=cv2.INTER_LANCZOS4)
    lx = (dw-lw-6) if mx < dw//2 else 6
    ly = (dh-lh-6) if my < dh//2 else 6
    if lx < 0 or ly < 0 or lx+lw > dw or ly+lh > dh:
        return
    disp[ly:ly+lh, lx:lx+lw] = lupe
    cv2.rectangle(disp, (lx,ly), (lx+lw-1,ly+lh-1), (0,255,120), 2)
    cx_l = lx+(nx-nx0)*4;  cy_l = ly+(ny-ny0)*4
    cv2.line(disp, (cx_l-12,cy_l), (cx_l+12,cy_l), (0,255,120), 1)
    cv2.line(disp, (cx_l,cy_l-12), (cx_l,cy_l+12), (0,255,120), 1)


def _loupe_native_pose(disp, raw, mx, my, dscale, roi, dw, dh):
    """Pose-step loupe. Samples 110×110 from the full-res native frame."""
    r  = 55
    rH, rW = raw.shape[:2]
    nx = int(round(mx/dscale)) + roi["x1"]
    ny = int(round(my/dscale)) + roi["y1"]
    nx0, ny0 = max(0, nx-r), max(0, ny-r)
    nx1, ny1 = min(rW, nx+r), min(rH, ny+r)
    if nx1-nx0 < 8 or ny1-ny0 < 8:
        return
    lw = (nx1-nx0)*4;  lh = (ny1-ny0)*4
    lupe = cv2.resize(raw[ny0:ny1, nx0:nx1], (lw,lh), interpolation=cv2.INTER_LANCZOS4)
    lx = (dw-lw-6) if mx < dw//2 else 6
    ly = (dh-lh-6) if my < dh//2 else 6
    if lx < 0 or ly < 0 or lx+lw > dw or ly+lh > dh:
        return
    disp[ly:ly+lh, lx:lx+lw] = lupe
    cv2.rectangle(disp, (lx,ly), (lx+lw-1,ly+lh-1), (0,255,120), 2)
    cx_l = lx+(nx-nx0)*4;  cy_l = ly+(ny-ny0)*4
    cv2.line(disp, (cx_l-12,cy_l), (cx_l+12,cy_l), (0,255,120), 1)
    cv2.line(disp, (cx_l,cy_l-12), (cx_l,cy_l+12), (0,255,120), 1)


def _loupe_grid(draw_img, src_img, mx, my, dw, dh):
    """
    Grid-step loupe.
    src_img  — clean native-res ROI crop to sample from (no annotation dots).
    draw_img — annotated display image to draw the loupe onto.
    Returns (lx, ly, lw, lh, x0_src, y0_src, scale) so the caller can map
    any click inside the loupe back to exact source coords via:
        src_x = x0_src + (click_x - abs_lx) / scale
        src_y = y0_src + (click_y - ly)      / scale
    """
    r  = 30
    x0, y0 = max(0, mx-r), max(0, my-r)
    x1, y1 = min(dw, mx+r), min(dh, my+r)
    pw = x1-x0;  ph = y1-y0
    if pw < 8 or ph < 8:
        return None
    # cap at 3× so the loupe stays small enough not to obscure adjacent dots
    scale = min(3, (dw-12)//pw, (dh-12)//ph)
    if scale < 2:
        return None
    lw = pw*scale;  lh = ph*scale
    # sample from the clean source image, not the annotated display
    lupe = cv2.resize(src_img[y0:y1, x0:x1], (lw,lh), interpolation=cv2.INTER_LANCZOS4)
    lx = (dw-lw-6) if mx < dw//2 else 6
    ly = (dh-lh-6) if my < dh//2 else 6
    if lx < 0 or ly < 0 or lx+lw > dw or ly+lh > dh:
        return None
    draw_img[ly:ly+lh, lx:lx+lw] = lupe
    cv2.rectangle(draw_img, (lx,ly), (lx+lw-1,ly+lh-1), (0,255,120), 2)
    cx_ = lx + (mx-x0)*scale;  cy_ = ly + (my-y0)*scale
    cv2.line(draw_img, (cx_-14,cy_), (cx_+14,cy_), (0,255,120), 1)
    cv2.line(draw_img, (cx_,cy_-14), (cx_,cy_+14), (0,255,120), 1)
    # return x0,y0 so click→source mapping is unambiguous (no center-offset math)
    return lx, ly, lw, lh, x0, y0, scale


# ══════════════════════════════════════════════════════════════════════════════
# Grid calibration helpers
# ══════════════════════════════════════════════════════════════════════════════

def _draw_grid_panel(h, placed_set, selected):
    n_ic = GRID_COLS+1;  n_ir = GRID_ROWS+1
    M = _GRID_M;         HDR  = 48
    img = np.full((h, _GRID_PANEL_W, 3), _C_BG_G, dtype=np.uint8)
    put(img, "GRID PANEL", (M,22), scale=0.48, color=C_SEL)
    put(img, f"{GRID_COLS}×{GRID_ROWS} sq  |  {n_ic}×{n_ir} intersections  |  {GRID_SQUARE_CM}cm/sq",
        (M,36), scale=0.28, color=C_DIM)
    cv2.line(img, (0,HDR-2), (_GRID_PANEL_W,HDR-2), (55,55,55), 1)
    FT = 34;  aw = _GRID_PANEL_W-2*M;  ah = h-HDR-M-FT
    if aw < n_ic or ah < n_ir:
        return img, 1.0, 1.0, M, HDR
    cw = aw/n_ic;  ch = ah/n_ir;  ox, oy = M, HDR
    for c in range(n_ic+1):
        x = int(ox+c*cw); cv2.line(img,(x,oy),(x,oy+int(ah)),_C_GRID_LINE,1)
    for r in range(n_ir+1):
        y = int(oy+r*ch); cv2.line(img,(ox,y),(ox+int(aw),y),_C_GRID_LINE,1)
    for c in range(0,n_ic,5):
        put(img,str(c),(int(ox+c*cw)-5,oy-3),scale=0.26,color=C_DIM)
    for r in range(0,n_ir,5):
        put(img,str(r),(2,int(oy+r*ch)+4),scale=0.26,color=C_DIM)
    for c in range(n_ic):
        for r in range(n_ir):
            px = int(ox+c*cw);  py = int(oy+r*ch)
            if selected==(c,r):
                cv2.circle(img,(px,py),6,C_SEL,-1)
                cv2.circle(img,(px,py),7,(255,255,255),1)
            elif (c,r) in placed_set:
                cv2.circle(img,(px,py),4,_C_PLACED_G,-1)
            else:
                cv2.circle(img,(px,py),2,_C_DOT,-1)
    n = len(placed_set);  ready = n >= MIN_GRID_PTS;  fy = h-FT+12
    put(img,f"pts={n}  ({'ENTER=solve' if ready else f'need {MIN_GRID_PTS-n} more'})",
        (M,fy),scale=0.34,color=C_SEL if ready else (200,200,60))
    put(img,"U=undo  SPACE=next col  A/D=frame  Q=skip",(M,fy+16),scale=0.28,color=C_DIM)
    return img, cw, ch, ox, oy


def _panel_hit(px, py, cw, ch, ox, oy):
    col = max(0,min(GRID_COLS,int(round((px-ox)/cw))))
    row = max(0,min(GRID_ROWS,int(round((py-oy)/ch))))
    if abs(px-int(ox+col*cw)) > cw*0.55 or abs(py-int(oy+row*ch)) > ch*0.55:
        return None
    return col, row


def _do_grid_cal(corrs, rw, rh):
    obj = np.array([[c["col"]*GRID_SQUARE_CM, c["row"]*GRID_SQUARE_CM, 0.0]
                    for c in corrs], dtype=np.float32)
    img = np.array([[c["px"],c["py"]] for c in corrs], dtype=np.float32)
    Ki  = np.array([[max(rw,rh),0,rw/2.0],[0,max(rw,rh),rh/2.0],[0,0,1.0]],
                   dtype=np.float64)
    rms,K,dist,rvecs,tvecs = cv2.calibrateCamera(
        [obj],[img],(rw,rh),cameraMatrix=Ki,
        distCoeffs=np.zeros((1,5)),flags=cv2.CALIB_USE_INTRINSIC_GUESS)
    return rms, K, dist.flatten(), rvecs[0], tvecs[0]


def _grid_reproject(corrs, K, dist, rv, tv):
    obj = np.array([[[c["col"]*GRID_SQUARE_CM, c["row"]*GRID_SQUARE_CM, 0.0]]
                    for c in corrs], dtype=np.float32)
    proj,_ = cv2.projectPoints(obj, rv, tv, K, dist.reshape(-1,1))
    return proj.reshape(-1,2)


def _grid_overlay(roi_img, corrs, K, dist, rv, tv, rw, rh):
    """
    Draw the full sheet projection (all intersections as dim grid) plus
    the per-clicked-point error lines and reprojected dots.
    """
    out = roi_img.copy()

    # Project every grid intersection and draw the full sheet
    all_pts = np.array(
        [[[c*GRID_SQUARE_CM, r*GRID_SQUARE_CM, 0.0]]
         for r in range(GRID_ROWS+1) for c in range(GRID_COLS+1)],
        dtype=np.float32)
    proj_all,_ = cv2.projectPoints(all_pts, rv, tv, K, dist.reshape(-1,1))
    pts2 = proj_all.reshape(-1,2)

    # Draw grid lines (dim) for visible portions of the sheet
    def _clip(p):
        return int(round(float(p[0]))), int(round(float(p[1])))

    n_ic = GRID_COLS+1
    for r in range(GRID_ROWS+1):
        for c in range(GRID_COLS):
            i0 = r*n_ic + c;  i1 = r*n_ic + c+1
            p0 = _clip(pts2[i0]);  p1 = _clip(pts2[i1])
            if (-rw < p0[0] < 2*rw and -rh < p0[1] < 2*rh and
                -rw < p1[0] < 2*rw and -rh < p1[1] < 2*rh):
                cv2.line(out, p0, p1, (55,55,55), 1, cv2.LINE_AA)
    for r in range(GRID_ROWS):
        for c in range(GRID_COLS+1):
            i0 = r*n_ic + c;  i1 = (r+1)*n_ic + c
            p0 = _clip(pts2[i0]);  p1 = _clip(pts2[i1])
            if (-rw < p0[0] < 2*rw and -rh < p0[1] < 2*rh and
                -rw < p1[0] < 2*rw and -rh < p1[1] < 2*rh):
                cv2.line(out, p0, p1, (55,55,55), 1, cv2.LINE_AA)

    # Dim dots at every intersection that falls inside the image
    for pt in pts2:
        px, py = int(round(float(pt[0]))), int(round(float(pt[1])))
        if 0 <= px < rw and 0 <= py < rh:
            cv2.circle(out, (px,py), 2, (90,90,90), -1)

    # Bright overlay: clicked points with reprojection error lines
    proj = _grid_reproject(corrs, K, dist, rv, tv)
    for i,c in enumerate(corrs):
        ox_,oy_ = int(round(c["px"])),int(round(c["py"]))
        rx,ry   = int(round(proj[i][0])),int(round(proj[i][1]))
        cv2.line(out,(ox_,oy_),(rx,ry),(0,80,200),1)
        cv2.circle(out,(rx,ry),5,_C_PROJ_G,2)
        cv2.circle(out,(ox_,oy_),4,(60,220,80),-1)
        put(out,f"{c['col']},{c['row']}",(ox_+5,oy_-3),scale=0.28,color=(220,220,80))
    return out


def _print_grid_result(rms, K, dist, tv, corrs, rw, rh):
    fx,fy = float(K[0,0]),float(K[1,1])
    cx,cy = float(K[0,2]),float(K[1,2])
    fov_h = float(np.degrees(2*np.arctan(rw/(2*fx))))
    s = "OK" if rms<=2 else "[!] marginal" if rms<=3 else "[!] HIGH"
    print(f"\n  ── Grid result ({len(corrs)} pts) ─────────────────────────────────")
    print(f"  RMS {rms:.3f}px  {s}")
    print(f"  fx={fx:.1f}  fy={fy:.1f}  cx={cx:.1f}  cy={cy:.1f}  FOV_h={fov_h:.1f}°")
    d = dist
    print(f"  k1={d[0]:.5f}  k2={d[1]:.5f}  p1={d[2]:.6f}  p2={d[3]:.6f}  k3={d[4]:.5f}")
    print(f"  Camera depth ≈ {float(tv.flatten()[2]):.1f} cm\n")


# ══════════════════════════════════════════════════════════════════════════════
# Step: grid intrinsics UI
# ══════════════════════════════════════════════════════════════════════════════

def run_grid_intrinsics(video_path: str, roi: dict, start_frame: int,
                        cam_label: str = "Camera") -> dict | None:
    """
    Interactive grid calibration (cv2.calibrateCamera).
    LEFT panel — click the intersection to label.
    RIGHT image — click its matching position in the video.
    Returns intrinsics dict or None if user skips (Q).
    """
    print(f"\n── {cam_label} Grid Intrinsics ──────────────────────────────────────────")
    print(f"  Grid: {GRID_COLS}×{GRID_ROWS} squares, {GRID_SQUARE_CM} cm/sq")
    print(f"  LEFT panel → select intersection   RIGHT image → click its location")
    print(f"  SPACE=advance col   U=undo   A/D=±frame   ENTER=solve   Y=save   Q=skip\n")

    vh  = VideoHandler(video_path)
    fps = vh.fps

    def get_roi(fn):
        return crop_roi(vh.get_frame(fn), roi)

    rh, rw = get_roi(start_frame).shape[:2]

    cur=[start_frame]; sel=[None]; corrs=[]; calib=[None]
    mode=["pick"]; loupe=[None]; mxy=[-1,-1]; redraw_=[True]; geo=[None]
    placed = lambda: {(c["col"],c["row"]) for c in corrs}

    WIN = f"Grid Intrinsics — {cam_label}  (Q=skip)"
    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)

    def redraw():
        roi_img = get_roi(cur[0])
        if calib[0] is not None and mode[0] == "review":
            rms,K,dist,rv,tv = calib[0]
            disp  = _grid_overlay(roi_img, corrs, K, dist, rv, tv, rw, rh)
            fx    = float(K[0,0])
            fov_h = float(np.degrees(2*np.arctan(rw/(2*fx))))
            col   = (80,255,130) if rms<2 else (0,200,255) if rms<3 else (0,80,220)
            put(disp, f"RMS={rms:.2f}px  fx={fx:.0f}  FOV={fov_h:.0f}deg"
                      f"  [Y=save  N=more  Q=skip]",
                (6,rh-8), scale=0.40, color=col)
        else:
            disp = roi_img.copy()
            for c in corrs:
                ox_,oy_ = int(round(c["px"])),int(round(c["py"]))
                cv2.circle(disp,(ox_,oy_),4,(60,220,80),-1)
                put(disp,f"{c['col']},{c['row']}",(ox_+5,oy_-3),
                    scale=0.28,color=(220,220,80))

        mx,my = mxy
        vmx = mx - _GRID_PANEL_W
        if mode[0]=="pick" and 0<=vmx<rw and 0<=my<rh:
            loupe[0] = _loupe_grid(disp, roi_img, vmx, my, rw, rh)
        else:
            loupe[0] = None

        fn=cur[0]; ts=fn/fps; mm,ss=divmod(ts,60)
        sel_txt=(f"col={sel[0][0]}, row={sel[0][1]}" if sel[0]
                 else "← click grid panel to select")
        put(disp,f"Frame {fn}  {int(mm):02d}:{ss:05.2f}  |  {sel_txt}",
            (6,20),color=(255,255,255))

        panel,cw,ch,ox,oy = _draw_grid_panel(rh, placed(), sel[0])
        geo[0] = (cw,ch,ox,oy)
        cv2.imshow(WIN, np.hstack([panel, disp]))
        cv2.resizeWindow(WIN, min(_GRID_PANEL_W+rw,1600), min(rh+40,940))

    def on_mouse(event, x, y, flags, _):
        mxy[0],mxy[1]=x,y;  redraw_[0]=True
        if event != cv2.EVENT_LBUTTONDOWN: return
        if x < _GRID_PANEL_W:
            if geo[0] is None: return
            rc = _panel_hit(x, y, *geo[0])
            if rc is None: return
            sel[0]=rc; print(f"  Selected  col={rc[0]}  row={rc[1]}")
            redraw_[0]=True
        elif mode[0]=="pick":
            if sel[0] is None:
                print("  Click an intersection on the LEFT panel first."); return
            vx = float(x-_GRID_PANEL_W);  vy = float(y)
            if loupe[0] is not None:
                lx,ly,lw_,lh_,x0s,y0s,sc = loupe[0]
                abs_lx = lx + _GRID_PANEL_W
                if abs_lx<=x<abs_lx+lw_ and ly<=y<ly+lh_:
                    # direct mapping: (lx,ly) in display ≡ (x0s,y0s) in source
                    vx = x0s + (x - abs_lx) / sc
                    vy = y0s + (y - ly)      / sc
            gray = cv2.cvtColor(get_roi(cur[0]),cv2.COLOR_BGR2GRAY)
            pt   = np.array([[[vx,vy]]],dtype=np.float32)
            crit = (cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_MAX_ITER,40,0.01)
            try:
                ref = cv2.cornerSubPix(gray,pt,(11,11),(-1,-1),crit)
                rx,ry=float(ref[0,0,0]),float(ref[0,0,1])
                if (rx-vx)**2+(ry-vy)**2>144: rx,ry=vx,vy
            except cv2.error:
                rx,ry=vx,vy
            col,row=sel[0]
            corrs[:] = [c for c in corrs if not (c["col"]==col and c["row"]==row)]
            corrs.append({"col":col,"row":row,"px":rx,"py":ry,"frame":cur[0]})
            calib[0]=None
            print(f"  col={col}, row={row}  →  ({rx:.1f},{ry:.1f})  [frame {cur[0]}]")
            nc=col+1;  sel[0]=(nc,row) if nc<=GRID_COLS else None
            redraw_[0]=True

    cv2.setMouseCallback(WIN, on_mouse)
    result=[None]

    while True:
        if redraw_[0]: redraw(); redraw_[0]=False
        key=cv2.waitKeyEx(30)
        if key==-1:
            if cv2.getWindowProperty(WIN,cv2.WND_PROP_VISIBLE)<1: break
            continue
        k8=key&0xFF
        nf=nav_keys(key,cur[0],vh.frame_count)
        if nf is not None: cur[0]=nf; redraw_[0]=True; continue

        if k8==ord(' ') and sel[0] is not None:
            col,row=sel[0]; nc=col+1
            if nc<=GRID_COLS: sel[0]=(nc,row); print(f"  → col={nc}  row={row}")
            redraw_[0]=True; continue

        if k8==ord('u') and corrs:
            c=corrs.pop(); calib[0]=None; sel[0]=(c["col"],c["row"])
            if mode[0]=="review": mode[0]="pick"
            print(f"  Undo: col={c['col']}, row={c['row']}")
            redraw_[0]=True

        elif is_enter(key) and mode[0]=="pick":
            if len(corrs)<MIN_GRID_PTS:
                print(f"  Need ≥{MIN_GRID_PTS} pts (have {len(corrs)})."); continue
            print(f"  Calibrating with {len(corrs)} points…")
            try:
                rms,K,dist,rv,tv = _do_grid_cal(corrs,rw,rh)
            except Exception as e:
                print(f"  Failed: {e}"); continue
            _print_grid_result(rms,K,dist,tv,corrs,rw,rh)
            calib[0]=(rms,K,dist,rv,tv); mode[0]="review"
            print("  Y=save   N=add more   Q=skip (will use estimate_K)")
            redraw_[0]=True

        elif k8==ord('n') and mode[0]=="review":
            mode[0]="pick"; redraw_[0]=True

        elif k8==ord('y') and mode[0]=="review":
            rms,K,dist,rv,tv=calib[0]
            fx,fy=float(K[0,0]),float(K[1,1])
            cx,cy=float(K[0,2]),float(K[1,2])
            fov_h=float(np.degrees(2*np.arctan(rw/(2*fx))))
            result[0]={"camera_matrix":K.tolist(),"dist_coeffs":dist.tolist(),
                       "fx":fx,"fy":fy,"cx":cx,"cy":cy,
                       "fov_horizontal_deg":round(fov_h,2),
                       "rms_reprojection_px":round(float(rms),4),
                       "grid_square_cm":GRID_SQUARE_CM,
                       "n_points_used":len(corrs),"image_size":[rw,rh]}
            print(f"  {cam_label} intrinsics saved"
                  f"  rms={rms:.3f}px  fx={fx:.0f}  FOV={fov_h:.1f}°  k1={dist[0]:.4f}")
            break

        elif k8 in (ord('q'),27):
            print(f"  Grid intrinsics skipped for {cam_label} — estimate_K() will be used.")
            break

    cv2.destroyWindow(WIN); vh.close()
    return result[0]


# ══════════════════════════════════════════════════════════════════════════════
# Pose calibration — sensor panel + solvePnP UI
# ══════════════════════════════════════════════════════════════════════════════

def _body_name(sid):
    for name, sids in POSE_BODY_GROUPS:
        if sid in sids: return name
    return None


def _build_sensor_panel(h, sids_present, selected_sid, placed_sids):
    img=np.full((h,_PANEL_W,3),C_BG_PANEL,dtype=np.uint8)
    put(img,"SENSORS",(10,22),scale=0.48,color=C_SEL)
    put(img,"click to select",(10,36),scale=0.28,color=C_DIM)
    cv2.line(img,(0,_HDR-2),(_PANEL_W,_HDR-2),(55,55,55),1)
    hit_rows=[];  covered=set();  y=_HDR
    for grp_name,grp_sids in POSE_BODY_GROUPS:
        grp_present=[s for s in sids_present if s in grp_sids]
        if not grp_present: continue
        covered.update(grp_present); is_rec=grp_sids==RECOMMENDED_POSE_SIDS
        if y+17>h-_FOOT: break
        cv2.line(img,(6,y),(_PANEL_W-6,y),(60,60,60),1)
        put(img,grp_name,(8,y+13),scale=0.28,color=(60,210,110) if is_rec else (90,90,140))
        y+=17
        for sid in grp_present:
            if y+_ROW_H>h-_FOOT: break
            is_sel=sid==selected_sid; is_placed=sid in placed_sids
            img[y:y+_ROW_H,:] = (C_BG_SEL if is_sel else C_BG_PLACED if is_placed else
                                  (18,42,22) if is_rec else C_BG_PANEL)
            dot_c=(C_SEL if is_sel else C_PLACED if is_placed else
                   (55,190,90) if is_rec else C_DIM)
            cv2.circle(img,(14,y+_ROW_H//2),4,dot_c,-1)
            tc=(C_SEL if is_sel else C_PLACED if is_placed else
                (75,210,110) if is_rec else C_TEXT)
            put(img,f"S{sid:02d}  {SENSOR_LABELS.get(sid,f'Sensor {sid}')}",
                (26,y+_ROW_H//2+5),scale=0.33,color=tc,thick=1)
            hit_rows.append((sid,y,y+_ROW_H)); y+=_ROW_H
    other=[s for s in sids_present if s not in covered]
    if other and y+17<=h-_FOOT:
        cv2.line(img,(6,y),(_PANEL_W-6,y),(60,60,60),1)
        put(img,"Other",(8,y+13),scale=0.28,color=(90,90,140)); y+=17
        for sid in other:
            if y+_ROW_H>h-_FOOT: break
            is_sel=sid==selected_sid; is_placed=sid in placed_sids
            img[y:y+_ROW_H,:]=(C_BG_SEL if is_sel else C_BG_PLACED if is_placed else C_BG_PANEL)
            cv2.circle(img,(14,y+_ROW_H//2),4,C_SEL if is_sel else C_PLACED if is_placed else C_DIM,-1)
            tc=C_SEL if is_sel else C_PLACED if is_placed else C_TEXT
            put(img,f"S{sid:02d}  {SENSOR_LABELS.get(sid,f'Sensor {sid}')}",
                (26,y+_ROW_H//2+5),scale=0.33,color=tc,thick=1)
            hit_rows.append((sid,y,y+_ROW_H)); y+=_ROW_H
    n=len(placed_sids); fy=h-38
    put(img,f"pts={n}  ({'ENTER=PnP' if n>=MIN_PTS else f'need {MIN_PTS-n} more'})",
        (10,fy),scale=0.33,color=C_SEL if n>=MIN_PTS else (200,200,60))
    put(img,"U=undo  N=repick  R=reframe  Q=quit",(10,fy+16),scale=0.28,color=C_DIM)
    return img, hit_rows


def run_camera_cal(video_path: str, mt_path: str, sm: SyncMapper,
                   roi: dict, cam_label: str = "Camera",
                   K: np.ndarray | None = None,
                   dist: np.ndarray | None = None) -> dict:
    """
    Interactive pose calibration (solvePnP).
    K/dist may be numpy arrays from run_grid_intrinsics; None falls back to estimate_K.
    """
    print(f"\n── {cam_label} Pose Calibration ──────────────────────────────────────────")
    print("  1. Scrub to a frame with ≥4 visible sensors → ENTER to lock")
    print("  2. Select sensor on RIGHT panel, click its position on the video")
    print("  3. ENTER to solve PnP → Y to save")
    print("  Nav: A/D ±1   [/] ±10   -/= ±100")
    print("  U=undo  N=add more  R=new frame  L=labels  Q=quit\n")

    vh=VideoHandler(video_path); fps=vh.fps
    mt=MTData.from_file(mt_path)
    sync_vf=sm.video_frame; sync_mf=sm.mt_frame; ratio=MT_HZ/fps

    def mt_frame_for(vf):
        raw=int(round(sync_mf+(vf-sync_vf)*ratio))
        return min(mt.frames,key=lambda f:abs(f-raw))

    start=sm.video_frame
    raw0=vh.get_frame(start)
    if raw0 is None:
        raw0=vh.get_frame(0)
    rh,rw=crop_roi(raw0,roi).shape[:2]
    dw,dh,dscale=disp_scale_for(rw,rh)

    intr_source="grid"
    if K is None:
        K,dist=estimate_K(rw,rh); intr_source="estimated"
        fov_h=float(np.degrees(2.0*np.arctan(rw/(2.0*K[0,0]))))
        print(f"  ROI {rw}×{rh}  est. fx={K[0,0]:.0f}  FOV≈{fov_h:.0f}°")
    else:
        if dist is None: dist=np.zeros(5,dtype=np.float64)
        fov_h=float(np.degrees(2.0*np.arctan(rw/(2.0*K[0,0]))))
        print(f"  ROI {rw}×{rh}  fx={K[0,0]:.1f}  fy={K[1,1]:.1f}"
              f"  cx={K[0,2]:.1f}  cy={K[1,2]:.1f}  FOV≈{fov_h:.0f}°  [grid]")

    _ci,_cf=[-1],[None]
    def get_frame(fn):
        if _ci[0]!=fn: _cf[0]=vh.get_frame(fn); _ci[0]=fn
        return _cf[0]
    def to_disp(raw):
        if raw is None: return np.zeros((dh,dw,3),dtype=np.uint8)
        c=crop_roi(raw,roi)
        if c is None: return np.zeros((dh,dw,3),dtype=np.uint8)
        return c.copy() if dscale==1.0 else cv2.resize(c,(dw,dh),interpolation=cv2.INTER_LINEAR)

    cur=[start]; pose_frame=[start]; mt_fn=[mt_frame_for(start)]
    poses=[mt.get_frame(mt_fn[0])]; corrs=[]; pnp_res=[None]
    mode=["nav"]; mxy=[-1,-1]; redraw_=[True]; hit_rows_=[None]; show_labels=[True]
    def active_sids(): return [s for s in sorted(poses[0].keys()) if s not in TERM_SENSOR_IDS]
    sel_sid=[active_sids()[0] if active_sids() else None]

    WINDOW=f"Calibrate — {cam_label}"
    cv2.namedWindow(WINDOW,cv2.WINDOW_NORMAL)
    tb_max=vh.frame_count+max(200,vh.frame_count//50)
    def _on_tb(v):
        cur[0]=v
        if mode[0]=="nav": mt_fn[0]=mt_frame_for(v); poses[0]=mt.get_frame(mt_fn[0])
        redraw_[0]=True
    cv2.createTrackbar("Frame",WINDOW,start,tb_max,_on_tb)
    def placed_set(): return {c["sensor_id"] for c in corrs}

    def redraw():
        vf=cur[0] if mode[0]=="nav" else pose_frame[0]
        raw=get_frame(vf); mx,my=mxy; placed=placed_set()
        disp=to_disp(raw)

        # Draw loupe FIRST from the clean raw frame so sensor dots render on top
        if raw is not None and 0<=mx<dw and 0<=my<dh:
            _loupe_native_pose(disp,raw,mx,my,dscale,roi,dw,dh)

        if mode[0]=="review" and pnp_res[0] is not None:
            rv,tv,err=pnp_res[0]
            proj=_project_all(poses[0],K,dist,rv,tv)
            disp=_annotate(disp,corrs,proj,dscale,show_labels[0])
            col=(80,255,130) if err<5 else (0,200,255)
            put(disp,f"RMS={err:.2f}px  [Y=save  N=more  R=reframe  Q=quit]",
                (6,dh-10),scale=0.42,color=col)
        else:
            for c in corrs:
                dpx=int(round(c["px"]*dscale)); dpy=int(round(c["py"]*dscale))
                cv2.circle(disp,(dpx,dpy),5,C_PLACED,-1)
                cv2.circle(disp,(dpx,dpy),5,(255,255,255),1)
                if show_labels[0]:
                    put(disp,f"S{c['sensor_id']}",(dpx+7,dpy-4),scale=0.38,color=C_PLACED)
        ts=vf/fps; mm,ss=divmod(ts,60); mf=mt_fn[0]
        lbl="L=on" if show_labels[0] else "L=off"
        if mode[0]=="nav":
            txt=f"Frame {vf}  {int(mm):02d}:{ss:05.2f}  |  MT {mf}  |  ENTER=lock"
            cv2.rectangle(disp,(4,dh-40),(dw-4,dh-4),(30,30,30),-1)
            put(disp,"NAVIGATION — scrub to ≥4 visible sensors, then ENTER",
                (10,dh-14),scale=0.42,color=(0,220,255))
        else:
            sel_txt=f"S{sel_sid[0]}" if sel_sid[0] else "→ pick sensor on right panel"
            txt=(f"Frame {vf} (locked)  MT {mf}"
                 f"  |  sel={sel_txt}  pts={len(corrs)}  |  ENTER=PnP  {lbl}")
            if corrs:
                bodies={_body_name(c["sensor_id"]) or "Other" for c in corrs}
                cv2.rectangle(disp,(0,27),(dw,51),(20,20,20),-1)
                if len(bodies)>1:
                    put(disp,f"[!] MIXING BODIES: {', '.join(sorted(bodies))}",
                        (6,46),scale=0.38,color=(80,120,255))
                else:
                    body=next(iter(bodies))
                    put(disp,f"Body: {body}",(6,46),scale=0.38,
                        color=(60,210,110) if "Manikin" in body else C_TEXT)
        put(disp,txt,(6,20),scale=0.38,color=(255,255,255))
        panel,hr=_build_sensor_panel(dh,active_sids(),sel_sid[0],placed)
        hit_rows_[0]=hr
        cv2.imshow(WINDOW,np.hstack([disp,panel]))
        cv2.resizeWindow(WINDOW,min(dw+_PANEL_W,1800),dh+40)
        cv2.setTrackbarPos("Frame",WINDOW,vf)

    def on_mouse(event,x,y,flags,_):
        mxy[0],mxy[1]=x,y; redraw_[0]=True
        if event!=cv2.EVENT_LBUTTONDOWN: return
        if x>=dw:
            if mode[0]=="nav" or hit_rows_[0] is None: return
            for sid,y0,y1 in hit_rows_[0]:
                if y0<=y<y1:
                    sel_sid[0]=sid
                    print(f"  Selected S{sid}: {SENSOR_LABELS.get(sid,'')}")
                    if mode[0]=="review": mode[0]="pick"
                    redraw_[0]=True; return
            return
        if mode[0]=="nav": print("  Press ENTER to lock first."); return
        if mode[0]!="pick": return
        if sel_sid[0] is None: print("  Select a sensor on RIGHT panel first."); return
        if sel_sid[0] not in poses[0]:
            print(f"  S{sel_sid[0]} has no MT data here."); return
        roi_x=float(x)/dscale; roi_y=float(y)/dscale
        sid=sel_sid[0]; pose=poses[0][sid]
        corrs[:] = [c for c in corrs if c["sensor_id"]!=sid]
        corrs.append({"sensor_id":sid,"px":roi_x,"py":roi_y,
                      "X":pose.x,"Y":pose.y,"Z":pose.z})
        pnp_res[0]=None
        print(f"  S{sid:02d}: ({roi_x:.1f},{roi_y:.1f})"
              f"  3D ({pose.x:.2f},{pose.y:.2f},{pose.z:.2f}) cm")
        placed={c["sensor_id"] for c in corrs}
        remaining=[s for s in active_sids() if s not in placed]
        sel_sid[0]=remaining[0] if remaining else None; redraw_[0]=True

    cv2.setMouseCallback(WINDOW,on_mouse)
    result=[None]

    while True:
        if redraw_[0]: redraw(); redraw_[0]=False
        key=cv2.waitKeyEx(30)
        if key==-1:
            if cv2.getWindowProperty(WINDOW,cv2.WND_PROP_VISIBLE)<1: break
            continue
        k8=key&0xFF
        nf=nav_keys(key,cur[0],vh.frame_count)
        if nf is not None:
            cur[0]=nf
            if mode[0]=="nav": mt_fn[0]=mt_frame_for(nf); poses[0]=mt.get_frame(mt_fn[0])
            redraw_[0]=True; continue
        if is_enter(key):
            if mode[0]=="nav":
                pose_frame[0]=cur[0]; mode[0]="pick"; sids=active_sids(); placed=placed_set()
                sel_sid[0]=(next((s for s in sids if s in RECOMMENDED_POSE_SIDS and s not in placed),None)
                            or next((s for s in sids if s not in placed),None))
                print(f"  Locked: video={pose_frame[0]} MT={mt_fn[0]}")
                rec=[s for s in sids if s in RECOMMENDED_POSE_SIDS]
                if rec: print(f"  Recommended (Manikin): S{rec}")
                redraw_[0]=True
            elif mode[0]=="pick":
                valid=[c for c in corrs if c["sensor_id"] in poses[0]]
                if len(valid)<MIN_PTS: print(f"  Need ≥{MIN_PTS} (have {len(valid)})."); continue
                bodies_used={}
                for c in valid:
                    bodies_used.setdefault(_body_name(c["sensor_id"]) or "Other",[]).append(c["sensor_id"])
                if len(bodies_used)>1:
                    print(f"\n  [!] Mixing {len(bodies_used)} rigid bodies — use Manikin S9/S10/S11.\n")
                p3=np.array([[c["X"],c["Y"],c["Z"]] for c in valid],dtype=np.float64)
                p2=np.array([[c["px"],c["py"]]       for c in valid],dtype=np.float64)
                res=_pnp_once(p3,p2,K,dist)
                if res is None: print("  PnP failed."); continue
                rv,tv,err=res; pnp_res[0]=(rv,tv,err); mode[0]="review"
                print(f"\n  PnP: RMS={err:.3f}px  FOV={fov_h:.0f}°")
                if err>8: print("  [!] High RMS — check for mixed bodies or imprecise clicks.")
                print("  Y=save  N=more  R=new frame  Q=quit\n"); redraw_[0]=True
            continue
        if k8==ord('l'): show_labels[0]=not show_labels[0]; redraw_[0]=True; continue
        if k8==ord('u') and corrs:
            c=corrs.pop(); pnp_res[0]=None
            if mode[0]=="review": mode[0]="pick"
            sel_sid[0]=c["sensor_id"]; print(f"  Undo S{c['sensor_id']}")
            redraw_[0]=True; continue
        if k8==ord('n') and mode[0]=="review": mode[0]="pick"; redraw_[0]=True; continue
        if k8==ord('r'):
            mode[0]="nav"; corrs.clear(); pnp_res[0]=None
            mt_fn[0]=mt_frame_for(cur[0]); poses[0]=mt.get_frame(mt_fn[0])
            print("  Reset."); redraw_[0]=True; continue
        if k8==ord('y') and mode[0]=="review" and pnp_res[0] is not None:
            rv,tv,err=pnp_res[0]
            fov_s=float(np.degrees(2.0*np.arctan(rw/(2.0*K[0,0]))))
            result[0]={"camera_matrix":K.tolist(),"dist_coeffs":dist.tolist(),
                       "rvec":rv.flatten().tolist(),"tvec":tv.flatten().tolist(),
                       "reprojection_error_px":round(err,4),
                       "focal_length_px":round(float(K[0,0]),1),
                       "fov_horizontal_deg":round(fov_s,1),
                       "roi_size":[rw,rh],"intrinsics_source":intr_source,
                       "correspondences":list(corrs),
                       "calibration_video_frame":int(pose_frame[0]),
                       "calibration_mt_frame":int(mt_fn[0])}
            print(f"  {cam_label}: RMS={err:.3f}px  FOV={fov_s:.0f}°  pts={len(corrs)}")
            break
        if k8==27:
            if mode[0]=="review": mode[0]="pick"; redraw_[0]=True
            elif mode[0]=="pick":
                mode[0]="nav"; corrs.clear(); pnp_res[0]=None
                mt_fn[0]=mt_frame_for(cur[0]); poses[0]=mt.get_frame(mt_fn[0])
                print("  Back to navigation."); redraw_[0]=True
            continue
        if k8==ord('q'): break

    cv2.destroyWindow(WINDOW); vh.close()
    if result[0] is None:
        sys.exit(f"  {cam_label} pose calibration not completed — exiting.")
    return result[0]


# ══════════════════════════════════════════════════════════════════════════════
# Step 1: drag two ROIs
# ══════════════════════════════════════════════════════════════════════════════

def step_roi_two(video_path: str) -> tuple[dict, dict]:
    vh=VideoHandler(video_path); frame=vh.get_frame(0); vh.close()
    fh,fw=frame.shape[:2]; pre_scale=min(1.0,1400/max(fw,fh))
    disp=(cv2.resize(frame,(int(fw*pre_scale),int(fh*pre_scale)))
          if pre_scale<1.0 else frame.copy())
    PAD=48
    padded=cv2.copyMakeBorder(disp,PAD,PAD,PAD,PAD,cv2.BORDER_CONSTANT,value=(55,55,55))

    def to_roi(x,y,rw,rh):
        return {"x1":max(0,int((x-PAD)/pre_scale)),"y1":max(0,int((y-PAD)/pre_scale)),
                "x2":min(fw,int((x-PAD+rw)/pre_scale)),"y2":min(fh,int((y-PAD+rh)/pre_scale))}

    def select_one(label, prev_roi=None):
        canvas=padded.copy()
        if prev_roi is not None:
            p1=(int(prev_roi["x1"]*pre_scale)+PAD,int(prev_roi["y1"]*pre_scale)+PAD)
            p2=(int(prev_roi["x2"]*pre_scale)+PAD,int(prev_roi["y2"]*pre_scale)+PAD)
            cv2.rectangle(canvas,p1,p2,(0,255,0),2)
            put(canvas,"Camera A (green)",(p1[0]+4,p1[1]+20),scale=0.40,color=(0,255,0))
        put(canvas,f"Drag {label} — ENTER/SPACE confirm, C reset",
            (PAD+4,PAD-8),scale=0.50,color=(0,255,120))
        while True:
            x,y,rw,rh=cv2.selectROI("ROI Selection",canvas,showCrosshair=True,fromCenter=False)
            if rw>10 and rh>10: break
            print("  Too small — try again.")
        cv2.destroyWindow("ROI Selection")
        return to_roi(x,y,rw,rh)

    print("\n── Step 1a: ROI — Camera A ─────────────────────────────────────────────")
    roi_a=select_one("Camera A")
    ra=roi_a
    print(f"  Cam A: x {ra['x1']}–{ra['x2']},  y {ra['y1']}–{ra['y2']}"
          f"  ({ra['x2']-ra['x1']}×{ra['y2']-ra['y1']} px)")
    print("\n── Step 1b: ROI — Camera B ─────────────────────────────────────────────")
    roi_b=select_one("Camera B",prev_roi=roi_a)
    rb=roi_b
    print(f"  Cam B: x {rb['x1']}–{rb['x2']},  y {rb['y1']}–{rb['y2']}"
          f"  ({rb['x2']-rb['x1']}×{rb['y2']-rb['y1']} px)")
    return roi_a, roi_b


# ══════════════════════════════════════════════════════════════════════════════
# Step 2: sync
# ══════════════════════════════════════════════════════════════════════════════

def step_sync(video_path: str, roi_a: dict, roi_b: dict) -> dict:
    print("\n── Step 2: Sync ────────────────────────────────────────────────────────")
    print("  Scrub to a moment identifiable in the MT software recording.")
    print("  A/← -1   D/→ +1   [ -10   ] +10   - -100   = +100")
    print("  G=jump   S=set sync   Q=quit\n")

    vh=VideoHandler(video_path); fps=vh.fps; fw,fh=vh.width,vh.height
    pre_scale=min(1.0,1400/max(fw,fh))
    dw=int(fw*pre_scale); dh=int(fh*pre_scale)
    cur=[0]; result=[None]; drawn=[True]; mxy=[-1,-1]; _ci,_cf=[-1],[None]
    tb_max=vh.frame_count+max(200,vh.frame_count//50)

    WINDOW="Sync  (S=set sync   Q=quit)"
    cv2.namedWindow(WINDOW,cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW,dw,dh+30)
    cv2.createTrackbar("Frame",WINDOW,0,tb_max,
                       lambda v:(cur.__setitem__(0,v),drawn.__setitem__(0,True)))

    def _get_base(fn):
        if _ci[0]!=fn: f=vh.get_frame(fn); _cf[0]=f; _ci[0]=fn
        return _cf[0].copy() if _cf[0] is not None else None

    def _sroi(roi,ps):
        return int(roi["x1"]*ps),int(roi["y1"]*ps),int(roi["x2"]*ps),int(roi["y2"]*ps)

    def redraw():
        img=_get_base(cur[0])
        if img is None: cur[0]=max(0,cur[0]-1); return
        if pre_scale!=1.0: img=cv2.resize(img,(dw,dh),interpolation=cv2.INTER_LINEAR)
        ax1,ay1,ax2,ay2=_sroi(roi_a,pre_scale); bx1,by1,bx2,by2=_sroi(roi_b,pre_scale)
        cv2.rectangle(img,(ax1,ay1),(ax2,ay2),(0,255,0),2)
        cv2.rectangle(img,(bx1,by1),(bx2,by2),(0,180,255),2)
        put(img,"Cam A",(ax1+4,ay1+20),scale=0.40,color=(0,255,0))
        put(img,"Cam B",(bx1+4,by1+20),scale=0.40,color=(0,180,255))
        ts=cur[0]/fps; mm,ss=divmod(ts,60)
        put(img,f"Frame {cur[0]}   {int(mm):02d}:{ss:06.3f}   |   S=set sync   Q=quit",
            (8,28),scale=0.55,color=(255,255,255))
        if result[0]:
            vf,mf=result[0]["video_frame"],result[0]["mt_frame"]
            put(img,f"SYNC SET  video {vf} <-> MT {mf}",(8,56),scale=0.52,color=(80,255,130))
        mx,my=mxy
        if mx>=0 and _cf[0] is not None:
            _loupe_native_sync(img,_cf[0],mx,my,pre_scale,dw,dh)
        cv2.imshow(WINDOW,img); cv2.setTrackbarPos("Frame",WINDOW,cur[0])

    cv2.setMouseCallback(WINDOW,
        lambda e,x,y,f,_:(mxy.__setitem__(0,x),mxy.__setitem__(1,y),drawn.__setitem__(0,True)))

    while True:
        if drawn[0]: redraw(); drawn[0]=False
        key=cv2.waitKeyEx(30)
        if key==-1:
            if cv2.getWindowProperty(WINDOW,cv2.WND_PROP_VISIBLE)<1: break
            continue
        k8=key&0xFF
        nf=nav_keys(key,cur[0],vh.frame_count)
        if nf is not None: cur[0]=nf; drawn[0]=True; continue
        if k8==ord('g'):
            try:
                v=int(input(f"  Go to frame [0-{vh.frame_count-1}]: ").strip())
                cur[0]=max(0,min(v,vh.frame_count-1)); drawn[0]=True
                print("  (click Sync window to return focus)")
            except (ValueError,EOFError): pass
        elif k8==ord('s'):
            ts=cur[0]/fps; mm,ss=divmod(ts,60)
            print(f"\n  Video frame {cur[0]}  =  {int(mm):02d}:{ss:06.3f}")
            print("  Find this moment in MT software and read its FrameNum.")
            try:
                mf=int(input("  Enter MT FrameNum: ").strip())
                result[0]={"video_frame":cur[0],"mt_frame":mf,"video_fps":fps,"mt_hz":MT_HZ}
                ratio=MT_HZ/fps
                print(f"  MT = {mf} + round((video_frame − {cur[0]}) × {ratio:.4f})")
                print("  (click Sync window to return focus)"); drawn[0]=True
            except (ValueError,EOFError): print("  (cancelled)")
        elif k8 in (ord('q'),27): break

    cv2.destroyWindow(WINDOW); vh.close()
    if result[0] is None: sys.exit("  Sync not set — exiting.")
    return result[0]


# ══════════════════════════════════════════════════════════════════════════════
# Orchestrator
# ══════════════════════════════════════════════════════════════════════════════

def _K_dist(intr):
    if intr is None: return None, None
    return (np.array(intr["camera_matrix"],dtype=np.float64),
            np.array(intr["dist_coeffs"],  dtype=np.float64).flatten())


def main():
    ap=argparse.ArgumentParser(description="Stereo overlay v2 (grid intrinsics + sharp loupe)")
    ap.add_argument("video",   help="Video file (multi-view mosaic)")
    ap.add_argument("mt_file", help="MT .txt data file")
    ap.add_argument("--redo",
                    choices=["roi","sync","intrinsics_a","cam_a","intrinsics_b","cam_b"],
                    help="Re-run a specific step")
    ap.add_argument("--session",default="stereo2_session.json",
                    help="Session file (default: stereo2_session.json)")
    args=ap.parse_args()

    session=stereo_session.load(args.session)
    session["video_path"]=args.video; session["mt_path"]=args.mt_file
    redo=args.redo

    def ask(label):
        return input(f"  Redo {label}? [y/N]: ").strip().lower()=="y"

    # ── Step 1: ROI ──────────────────────────────────────────────────────────
    if "roi_a" not in session or "roi_b" not in session or redo=="roi":
        roi_a,roi_b=step_roi_two(args.video)
        session["roi_a"]=roi_a; session["roi_b"]=roi_b
        for k in ("sync","intrinsics_a","cam_a","intrinsics_b","cam_b"): session.pop(k,None)
        stereo_session.save(args.session,session)
    else:
        ra,rb=session["roi_a"],session["roi_b"]
        print(f"\nStep 1 (ROI): Cam A {ra['x2']-ra['x1']}×{ra['y2']-ra['y1']}  "
              f"Cam B {rb['x2']-rb['x1']}×{rb['y2']-rb['y1']} px")
        if ask("ROI (both cameras)"):
            roi_a,roi_b=step_roi_two(args.video)
            session["roi_a"]=roi_a; session["roi_b"]=roi_b
            for k in ("sync","intrinsics_a","cam_a","intrinsics_b","cam_b"): session.pop(k,None)
            stereo_session.save(args.session,session)
    roi_a=session["roi_a"]; roi_b=session["roi_b"]

    # ── Step 2: Sync ─────────────────────────────────────────────────────────
    if "sync" not in session or redo in ("sync","roi"):
        session["sync"]=step_sync(args.video,roi_a,roi_b)
        for k in ("cam_a","cam_b"): session.pop(k,None)
        stereo_session.save(args.session,session)
    else:
        s=session["sync"]
        print(f"\nStep 2 (Sync): video {s['video_frame']} ↔ MT {s['mt_frame']}")
        if ask("Sync"):
            session["sync"]=step_sync(args.video,roi_a,roi_b)
            for k in ("cam_a","cam_b"): session.pop(k,None)
            stereo_session.save(args.session,session)
    sync=session["sync"]
    sm=SyncMapper(sync["video_frame"],sync["mt_frame"],
                  sync["video_fps"],sync.get("mt_hz",MT_HZ))

    # ── Step 3: Camera A Grid Intrinsics ─────────────────────────────────────
    if "intrinsics_a" not in session or redo in ("intrinsics_a","roi"):
        intr=run_grid_intrinsics(args.video,roi_a,sync["video_frame"],"Camera A")
        session["intrinsics_a"]=intr; session.pop("cam_a",None)
        stereo_session.save(args.session,session)
    else:
        ia=session["intrinsics_a"]
        if ia: print(f"\nStep 3 (Cam A Intrinsics): rms={ia['rms_reprojection_px']:.3f}px"
                     f"  fx={ia['fx']:.0f}  FOV={ia['fov_horizontal_deg']:.1f}°")
        else:  print(f"\nStep 3 (Cam A Intrinsics): skipped (estimate_K in use)")
        if ask("Camera A Grid Intrinsics"):
            intr=run_grid_intrinsics(args.video,roi_a,sync["video_frame"],"Camera A")
            session["intrinsics_a"]=intr; session.pop("cam_a",None)
            stereo_session.save(args.session,session)
    K_a,dist_a=_K_dist(session.get("intrinsics_a"))

    # ── Step 4: Camera A Pose ─────────────────────────────────────────────────
    if "cam_a" not in session or redo in ("cam_a","intrinsics_a","sync","roi"):
        session["cam_a"]=run_camera_cal(args.video,args.mt_file,sm,roi_a,"Camera A",K=K_a,dist=dist_a)
        stereo_session.save(args.session,session)
    else:
        ca=session["cam_a"]
        print(f"\nStep 4 (Cam A Pose): RMS={ca['reprojection_error_px']:.2f}px"
              f"  FOV={ca['fov_horizontal_deg']:.0f}°  src={ca.get('intrinsics_source','?')}"
              f"  pts={len(ca.get('correspondences',[]))}")
        if ask("Camera A Pose"):
            session["cam_a"]=run_camera_cal(args.video,args.mt_file,sm,roi_a,"Camera A",K=K_a,dist=dist_a)
            stereo_session.save(args.session,session)

    # ── Step 5: Camera B Grid Intrinsics ─────────────────────────────────────
    if "intrinsics_b" not in session or redo in ("intrinsics_b","roi"):
        intr=run_grid_intrinsics(args.video,roi_b,sync["video_frame"],"Camera B")
        session["intrinsics_b"]=intr; session.pop("cam_b",None)
        stereo_session.save(args.session,session)
    else:
        ib=session["intrinsics_b"]
        if ib: print(f"\nStep 5 (Cam B Intrinsics): rms={ib['rms_reprojection_px']:.3f}px"
                     f"  fx={ib['fx']:.0f}  FOV={ib['fov_horizontal_deg']:.1f}°")
        else:  print(f"\nStep 5 (Cam B Intrinsics): skipped (estimate_K in use)")
        if ask("Camera B Grid Intrinsics"):
            intr=run_grid_intrinsics(args.video,roi_b,sync["video_frame"],"Camera B")
            session["intrinsics_b"]=intr; session.pop("cam_b",None)
            stereo_session.save(args.session,session)
    K_b,dist_b=_K_dist(session.get("intrinsics_b"))

    # ── Step 6: Camera B Pose ─────────────────────────────────────────────────
    if "cam_b" not in session or redo in ("cam_b","intrinsics_b","sync","roi"):
        session["cam_b"]=run_camera_cal(args.video,args.mt_file,sm,roi_b,"Camera B",K=K_b,dist=dist_b)
        stereo_session.save(args.session,session)
    else:
        cb=session["cam_b"]
        print(f"\nStep 6 (Cam B Pose): RMS={cb['reprojection_error_px']:.2f}px"
              f"  FOV={cb['fov_horizontal_deg']:.0f}°  src={cb.get('intrinsics_source','?')}"
              f"  pts={len(cb.get('correspondences',[]))}")
        if ask("Camera B Pose"):
            session["cam_b"]=run_camera_cal(args.video,args.mt_file,sm,roi_b,"Camera B",K=K_b,dist=dist_b)
            stereo_session.save(args.session,session)

    cam_a=session["cam_a"]; cam_b=session["cam_b"]

    # ── Step 7: Triangulation cross-check ────────────────────────────────────
    results=check_all(cam_a["correspondences"],cam_b["correspondences"],cam_a,cam_b)
    print_report(results,cam_a,cam_b)

    # ── Step 8: Playback overlay ─────────────────────────────────────────────
    print("Launching stereo playback overlay.")
    stereo_overlay.run_playback(args.video,args.mt_file,roi_a,roi_b,sync,cam_a,cam_b)


if __name__ == "__main__":
    main()
