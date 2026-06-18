# Motion Tracking to Video Overlay

A computer vision system I built to overlay 6DOF electromagnetic motion
tracking data (Polhemus Viper, 240 Hz) onto synchronized clinical video for a
neonatal intubation study. The system projects the true 3D positions of a
laryngoscope, the operators hands, and a manikin onto the camera views frame by
frame, and includes a full statistical toolkit for validating the tracking
data.

![Axis dropout analysis](screenshots/axis_dropout_analysis.png)

The blade is a rigid body so the two sensors on it should stay a fixed 3.8
inches apart. The top panel shows the measured distance over time (raw and
Kalman filtered) against the true value, and the lower three panels drop one
axis at a time. The variation is dominated by one axis, which is how the
distortion was localized.
## The overlay system

- Camera calibration. A ruler based calibration method that recovers focal
  length and field of view from inch rulers and vanishing point lines visible
  in the scene, producing a field of view around 50 degrees.
- Manikin anchored pose. Since the hands, blade and manikin each move
  independently, the system solves the manikin pose on its own with RANSAC PnP
  from the three manikin sensors (55 of 55 inliers, 0.1 px reprojection), giving
  a pose that locks across the whole video, and handles the moving sensors
  separately.
- Stereo triangulation. With manikin anchored poses in multiple cameras sharing
  the same tracker frame, each moving sensor is triangulated per frame,
  reaching 0.97 cm agreement with the tracker and a 0.17 cm ray gap.
- Temporal sync. A half frame correction aligns the 240 Hz tracker samples with
  the 24 fps video so the sampled pose matches the displayed frame.
- Filtering. Kalman and Extended Kalman smoothing of sensor position and
  orientation, quaternion based, with a constant acceleration motion model.

## Tracking data validation

The system includes a statistical toolkit to verify the tracking data against
known physical ground truth. The core test uses the laryngoscope as a rigid
body: two sensors fixed on it must stay a constant distance apart. The toolkit
measures that distance across all 128,449 frames and characterizes it with:

- Region and stillness analysis of the inter sensor distance.
- Partial correlation and collinearity checks to separate spatial location from
  sensor proximity.
- Orientation versus position partial correlations.
- A frame by frame scan for discrete coordinate jumps (hemisphere flip test).
- Per axis decomposition of the distance error.
- An interactive viewer that plots distance versus time synced to the video,
  with raw and Kalman filtered curves against the true blade length.

This analysis characterized the tracker behavior as a smooth, position
dependent magnetic field effect, dominated by one axis (r = -0.87 with X), and
consistent with the manufacturer accuracy envelope (specified within a 76 cm
radius of the source in a magnetically clean environment).

## Files

Overlay engine
- mt_loader.py            parses the raw tracker output
- video_handler.py        video loading and frame access
- main_ba3.py             single camera overlay, ruler calibration + RANSAC pose
- main_ba4.py             N camera stereo, manikin anchored
- stereo_ba_main.py       stereo pipeline entry point
- stereo_triangulate.py   per frame triangulation of moving sensors

Tracking data validation
- sensor_distance_check.py      inter sensor distance over all frames
- distortion_check.py           region, proximity and stillness analysis
- verify_proximity.py           partial correlation, location vs proximity
- blade_jump_scan.py            discrete jump scan, hemisphere flip test
- blade_orientation_analysis.py orientation vs position partial correlations
- ekf_all_sensors.py            Kalman / EKF filtering, position and orientation
- blade_distance_viewer.py      interactive distance vs time viewer synced to video
- axis_dropout_check.py         per axis error decomposition

## Note on data

The tracker data and clinical video are not included, for privacy and IRB
reasons. This repo is the methods and tools.

## Tech

Python, numpy, pandas, OpenCV, matplotlib.
