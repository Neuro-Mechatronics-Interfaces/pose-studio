# Offline hand reconstruction

Use two different recordings of the same hand with synchronized MaViS manifests and one participant per take. Keep study outputs outside the checkout. The study command reads the unsmoothed multiview positions. It leaves the recording, the live decoder and playback defaults unchanged.

```sh
python -m pose_studio.study /data/session.mavis.json --train 0 --test 2 \
  --camera-fit /data/estimated-2.npz --port A --output /results/hand-2.npz
```

Replace the indices and recording port with verified values. Reverse the indices and use the matching camera fit to evaluate the other direction. The command rejects shared camera filenames, repeated pose paths and repeated EMG paths when EMG is requested. Check that the underlying trials are disjoint, including renamed or copied files. A second take from the same wearer does not test transfer to another person.

## Geometry

- Input poses need SDK frame IDs, increasing approximately uniform times in seconds, a frames × 21 × 3 array of calibrated world positions in metres and a boolean frames × cameras × 21 membership mask. Missing positions are NaN.
- Optional `--camera-fit` takes a MaViS estimate archive with matching `sdk` IDs and an `estimate` array in metres containing only camera-supported additions. Do not use a fit that already includes interpolated or held points. Check that the file belongs to this take.
- `source` identifies each output landmark. Values are 0 missing, 1 original optical, 2 camera fit and 3 interpolated. `xyz_m` preserves optical positions. `gap_frames` counts missing frames only for internally bracketed gaps. It is zero at unbounded ends and on optical observations.
- Calibration uses per-edge medians and median absolute deviations for one tracked subject. A camera counts only if it contributed to both endpoints. The fit uses three or more shared views when at least 40 such samples exist. Otherwise it needs at least 20 samples with two or more shared views. The `edges`, `length_m`, `mad_m`, `samples` and `min_views` arrays preserve the evidence. These are landmark distances, not measured bone lengths. The `conflict` mask records discrepancies before rejecting interpolations. The guard threshold is the larger of five median absolute deviations and 35% of median length. It is a heuristic.
- Motion models use the opposite take for training and nine frames of context on either side. Only bounded gaps up to about 300 ms are filled, with no chaining. Recompute calibration and camera fits after masking in any artificial occlusion test.
- For offline mesh review, `study_hand.select_replay` selects between two precomputed whole-pose tracks. Supply synchronized palm-frame fingertip positions in mm, accepted digit counts and intersection counts computed with identical meshes and skin settings. The selector excludes frames with more crossing pairs than the reference and penalizes switching. Never treat this selection metric as independent validation.

## EMG pilot

Omit `--port` to skip EMG. Repeat it for additional verified recording ports. Supply actual labeled channels, trailing RMS in µV, window completion timestamps and measured clock anchors. Reject mismatched channel order between takes. Missing features invalidate the estimate. The conservative default feature timing expects roughly 10 ms envelope updates.

Supply `emg.window_ms` so the full RMS window of every lag stays inside the sync interval. With no duration metadata, only envelope completion times can be checked.

The experimental decoder fits each bend separately on unfiltered optical targets. It uses log-scaled trailing envelopes at 0, 80 and 160 ms before each query. It uses the offline clock fit, restricts predictions to the anchored interval, and needs no test-take hand pose to predict a bend. The archive keeps `bend_emg_deg` separate from `bend_optical_deg` and from the reconstructed position track. In thumb-to-little order these are unsigned thumb IP and finger PIP bend proxies. They cannot establish muscle activation, force or 3D hand pose. Test against a mean, a delayed signal and a last-pose reference before considering any use for playback.
