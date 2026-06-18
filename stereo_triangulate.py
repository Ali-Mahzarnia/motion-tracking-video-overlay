"""
stereo_triangulate.py — Ray-ray triangulation cross-check for the stereo pipeline.

Both cameras' poses are expressed in the shared Polhemus world frame (because
solvePnP was called with Polhemus 3-D coords as objectPoints).  For any sensor
clicked in both camera views, this module back-projects two rays from each
camera's optical centre and finds their closest 3-D point.

Two independent residuals are reported:

  gap_cm      Ray-ray gap — distance between the two closest-approach points.
              Measures geometric self-consistency of the two camera solves.
              Depends only on intrinsics + poses + click positions; the MT file
              is NOT used to compute this number.

  mt_dist_cm  Triangulated-vs-MT distance — |midpoint - MT_position|.
              End-to-end accuracy: folds in intrinsics quality, sync precision,
              and click precision.  Uses the Polhemus position stored at
              calibration time.

Interpretation matrix:
  small gap, small MT dist  → consistent and accurate
  small gap, large MT dist  → cameras agree with each other but both wrong
                               (check sync or MT calibration)
  large gap, small MT dist  → lucky cancellation, not trustworthy
  large gap, large MT dist  → cameras disagree (check intrinsics or clicks)
"""

from __future__ import annotations

import cv2
import numpy as np
from typing import NamedTuple


class TriResult(NamedTuple):
    sensor_id:  int
    gap_cm:     float         # ray-ray gap (geometry self-consistency), cm
    mt_dist_cm: float         # |triangulated – MT position|, cm
    pt_tri:     np.ndarray    # (3,) triangulated midpoint in Polhemus space, cm


def _R(rvec) -> np.ndarray:
    return cv2.Rodrigues(np.asarray(rvec, dtype=np.float64).reshape(3, 1))[0]


def camera_center(rvec, tvec) -> np.ndarray:
    """Camera optical centre in Polhemus world coordinates (cm)."""
    t = np.asarray(tvec, dtype=np.float64).reshape(3, 1)
    return (-_R(rvec).T @ t).flatten()


def ray_direction(u: float, v: float, K, rvec) -> np.ndarray:
    """Unit ray direction in Polhemus world space for pixel (u, v)."""
    K_inv = np.linalg.inv(np.asarray(K, dtype=np.float64))
    d     = _R(rvec).T @ K_inv @ np.array([u, v, 1.0])
    return d / np.linalg.norm(d)


def ray_ray_closest(C_a, d_a, C_b, d_b):
    """
    Closest approach between two unit-direction rays.

    Solves the linear system:
        s - b*t = -D    (D = d_a · (C_a - C_b))
        b*s - t = -E    (E = d_b · (C_a - C_b),  b = d_a · d_b)

    Returns (midpoint, gap) where gap is the distance between the two
    closest-approach points on each ray.
    """
    C_a = np.asarray(C_a, dtype=np.float64)
    C_b = np.asarray(C_b, dtype=np.float64)
    d_a = np.asarray(d_a, dtype=np.float64)
    d_b = np.asarray(d_b, dtype=np.float64)

    w     = C_a - C_b
    b     = float(d_a @ d_b)
    denom = 1.0 - b * b

    if abs(denom) < 1e-10:                    # rays are nearly parallel
        cross_mag = float(np.linalg.norm(np.cross(d_a, w)))
        return (C_a + C_b) / 2.0, cross_mag

    D  = float(d_a @ w)
    E  = float(d_b @ w)
    s  = (b * E - D) / denom
    t  = (E - b * D) / denom
    P  = C_a + s * d_a
    Q  = C_b + t * d_b
    return (P + Q) / 2.0, float(np.linalg.norm(P - Q))


def check_sensor(
    sid:    int,
    u_a: float, v_a: float,
    u_b: float, v_b: float,
    K_a, rvec_a, tvec_a,
    K_b, rvec_b, tvec_b,
    mt_xyz: np.ndarray,
) -> TriResult:
    """Triangulate one sensor clicked in both views and return both residuals."""
    C_a    = camera_center(rvec_a, tvec_a)
    C_b    = camera_center(rvec_b, tvec_b)
    d_a    = ray_direction(u_a, v_a, K_a, rvec_a)
    d_b    = ray_direction(u_b, v_b, K_b, rvec_b)
    pt, gap = ray_ray_closest(C_a, d_a, C_b, d_b)
    mt_dist = float(np.linalg.norm(pt - np.asarray(mt_xyz, dtype=np.float64)))
    return TriResult(sid, gap, mt_dist, pt)


def check_all(
    corrs_a: list[dict],
    corrs_b: list[dict],
    cam_a:   dict,
    cam_b:   dict,
) -> list[TriResult]:
    """
    Triangulate every sensor that was clicked in BOTH camera views.
    Sensors present in only one camera are skipped.
    """
    K_a    = np.array(cam_a["camera_matrix"], dtype=np.float64)
    rvec_a = np.array(cam_a["rvec"],          dtype=np.float64)
    tvec_a = np.array(cam_a["tvec"],          dtype=np.float64)
    K_b    = np.array(cam_b["camera_matrix"], dtype=np.float64)
    rvec_b = np.array(cam_b["rvec"],          dtype=np.float64)
    tvec_b = np.array(cam_b["tvec"],          dtype=np.float64)

    map_a  = {c["sensor_id"]: c for c in corrs_a}
    map_b  = {c["sensor_id"]: c for c in corrs_b}
    shared = sorted(set(map_a) & set(map_b))

    return [
        check_sensor(
            sid,
            float(map_a[sid]["px"]), float(map_a[sid]["py"]),
            float(map_b[sid]["px"]), float(map_b[sid]["py"]),
            K_a, rvec_a, tvec_a,
            K_b, rvec_b, tvec_b,
            np.array([map_a[sid]["X"], map_a[sid]["Y"], map_a[sid]["Z"]]),
        )
        for sid in shared
    ]


def print_report(results: list[TriResult], cam_a: dict, cam_b: dict) -> None:
    from mt_loader import SENSOR_LABELS

    if not results:
        print("\n  No sensors common to both cameras — triangulation skipped.")
        print("  Click the same sensors in both calibrations to enable the cross-check.")
        return

    err_a = cam_a.get("reprojection_error_px", 0.0)
    err_b = cam_b.get("reprojection_error_px", 0.0)
    print(f"\n── Triangulation Cross-check ─────────────────────────────────────────────")
    print(f"  Cam-A reprojection: {err_a:.2f} px   Cam-B: {err_b:.2f} px")
    print(f"  {'Sensor':<28}  {'Ray-ray gap':>12}  {'Tri-vs-MT':>10}  {'Triangulated XYZ (cm)'}")
    print(f"  {'-'*28}  {'-'*12}  {'-'*10}  {'-'*26}")

    for r in results:
        label = SENSOR_LABELS.get(r.sensor_id, f"Sensor {r.sensor_id}")
        name  = f"S{r.sensor_id:02d} {label}"
        pt    = r.pt_tri
        gap_col = "!" if r.gap_cm > 2.0 else " "
        mt_col  = "!" if r.mt_dist_cm > 3.0 else " "
        print(f"  {name:<28}  {r.gap_cm:>10.2f} cm{gap_col} {r.mt_dist_cm:>8.2f} cm{mt_col} "
              f" ({pt[0]:6.1f}, {pt[1]:6.1f}, {pt[2]:6.1f})")

    n = len(results)
    mean_gap = sum(r.gap_cm for r in results) / n
    mean_mt  = sum(r.mt_dist_cm for r in results) / n
    print(f"\n  Mean ray-ray gap: {mean_gap:.2f} cm   Mean tri-vs-MT: {mean_mt:.2f} cm")

    if mean_gap > 2.0:
        print("  [!] Large ray-ray gap — cameras' geometry is inconsistent.")
        print("      Likely cause: imprecise estimated intrinsics or misaligned clicks.")
    if mean_mt > 3.0:
        print("  [!] Large tri-vs-MT dist — end-to-end accuracy is poor.")
        print("      Check sync precision, pose solve quality, or intrinsics.")
    print()
