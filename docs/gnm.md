# Google GNM in Pose Studio

Install the Studio extra and configure the NML Hand Exo viewer as in the
[quick start](../README.md). In PowerShell, choose a local asset directory
outside the checkout and use it for setup and subsequent launches.

```powershell
$env:POSE_STUDIO_HOME = "$env:LOCALAPPDATA\PoseStudio"
python -m pose_studio.gnm "$env:POSE_STUDIO_HOME"
pose-studio
```

If you already use a library, keep its location. A source checkout defaults
to the sibling `External_Resources/PoseStudio`. An installed package defaults
to `%LOCALAPPDATA%/PoseStudio` or `~/.local/share/PoseStudio`. The optional
installer accepts `--variant body` or `--variant openxr_head`. Only this
explicit command downloads assets. On startup Studio verifies the SHA-256
digests before reading local arrays with pickle disabled. Move any damaged
file aside before running setup again. Without these assets Studio keeps
the standard viewer and hides the corresponding options.

## Try a recording

```powershell
pose-studio --full-scene "D:\Results\arm.json.gz" --gnm-face "D:\Results\face.json.gz"
```

Either argument can be omitted. Use prepared Studio and FaceEMG bundles.
These timelines are independent. Opening the head panel pauses the body.

* Under **Controls → Anatomy → Surface**, select **Google GNM Body**.
  Try **Skin + skeleton**, layer opacity, manual joint controls and playback.
  The body uses the Studio full-body scene, including streamed poses. A prepared
  right-arm replay needs a compatible skin, inverse bind frames and sleeve.
  Switching between compatible surfaces preserves the camera, timeline,
  selected EMG channel, sleeve mode and opacity. Optional reprojection is
  limited to 128 MiB of expanded scene data.
  Other clips retain their original surface. In a browser, append `#gnm` to
  the Studio URL to start with GNM on compatible clips.
* Select **GNM Head** and drag or scroll on the model. Use **Manual** for
  jaw, eyelids, smile, brow lift and lip pucker. Select **Replay → Play**
  to use recorded landmark timing. Missing frames show the neutral template.
  The model is generic. Expression weights are estimated from eye-normalized
  landmark distances and clip percentiles. Eye direction is fixed.

## Interpretation

MyoSim continues to supply joint transforms and anatomy. The GNM Body
preview uses its neutral mesh and control weights retargeted to Studio's
skeleton with up to four influences per vertex and a separate radius twist.
It does not run learned pose correctives, estimate a person's body shape or
change the hand reconstruction. Inspect overlap at extreme joint angles.

Full-body registration uses the displayed skeleton's skull, ribs and feet.
It matches reference-pose extents, which cannot establish tissue thickness
or exclude collisions while moving. The skinning weights blend flexion over
the elbow, and the finger weights use only connected mesh neighbors. The
body mesh and the recording remain separate.

For compatible arm clips, Studio fits the radius using only reference vertices
with at least 50% combined right ulna and radius influence. The adjustment
tapers at both joints. Existing sleeve vertices are projected onto nearby
triangles. The skin button tooltip reports maximum displacement in mm.
This describes a change of surface, not measured placement accuracy. The
replay retains its original contact identities, RMS values and validity masks.
A displacement above 25 mm disables this preview for that clip. On older
right-arm clips with a retired torso binding the default view also trims
the open shoulder at mid-humerus when no sleeve contact would be cut.
The trim only affects display.

For visual checks, rotate the elbow to view both sides with the sleeve
hidden, then enable **Skin + skeleton** and **Inspect physical depth**.
Check the straightest and most flexed poses and the thumb and finger webs.
Sharp changes in adjacent face normals are useful warning signs. They can
also occur at genuine creases, so inspect the rendered pose before drawing
conclusions.

The OpenXR panel drives nine shape deltas. Only explicit geometry previews
with a grid layout and matching contact count can show illustrative contacts.
The transfer uses a nominal 92 mm outer-eye span and a 32 degree cheek
tangent angle. It preserves the supplied row and column counts and checks
neighbor distances against the specified pitches. A neutral fit exceeding
15% of the smaller pitch is omitted. Above 10%, neighboring contacts move
toward the requested spacing. If all edges exceed 15% or any still exceed
15% after adjustment, a rigid fit preserves the neutral grid. The panel
reports the largest correction in millimeters. Pads have a small display offset. This panel
shows no facial EMG amplitudes or inferred muscle activation.

## Finger contact during reconstruction

For a new offline replay, add `--finger-contact` to a `--full-recording`
export. This runs after landmark fitting, before any display scaling and
before generating bone, muscle and skin tracks. The optical fit remains
the starting point on every frame. The contact pass uses sampled finger
volumes, a palm clearance constraint and the model's hinge axes and limits.
It bounds the angle changes and leaves wrist and arm coordinates alone.
The dimensions are template estimates. Intersections can remain during
deep flexion or crossed fingers. This feature does not infer missing motion.

The exported session records the method and number of adjusted frames.
**Joint constraints only** turns off additional skin corrections on this
replay. To compare the optical poses themselves, export a second scene
without `--finger-contact`. Preserve the original for motion analysis.
Existing scenes and live input keep their original joint trajectories.

For new strip sleeve exports, placement files supply the camera-derived
axial extent. The default neutral pose centers the middle strip over
brachioradialis with zero imposed roll and twist. Neighboring strips are
spaced by equal fractions of the local skin perimeter. This allows some
curvature on a tapered arm. All contacts then move with the skin.
The original camera roll and twist are saved in `cameraAnglesDeg`.
Use `--camera-strip-angles` to reproduce the previous angle fit.

## Skin motion

Choose **Google GNM Body** and use **Skin motion** to compare the same pose.

- **Original skin** shows the baseline joint deformation.
- **Finger contact** adjusts the display mesh between nearby finger surfaces
  and relaxes local creases. It uses fixed rings of vertices on each digit and
  a bounded correction toward a plane between neighboring centerlines. Deep
  overlaps, palm contact and crossed joints can remain. The recorded angles
  and the simulation are unaffected.
- **Contact + muscle** is the default for supported right-arm sleeve replays.
  The forearm follows the same modeled belly profiles and path shortening
  used for the muscle layer, including when that layer is hidden.
- **Contact + muscle + RMS** adds a local illustrative lift around valid
  sleeve samples using the recording's amplitude scale. Missing samples add
  no lift. The combined radial displacement is capped at 3 mm and fades at
  each joint. The sleeve follows the final skin. Avoid interpreting this
  effect as measured tissue displacement, force or a verified mapping from
  electrodes to individual muscles.

For offline calibration add `--fit-forearm` to a `--full-recording` export.
Use the matching `--full-sleeve-recording`, `--full-sleeve-placement` and
`--skin-avatar` for a sleeve replay. Write to a new `--export-session` path.
The fit uses the median elbow to hand-wrist distance after excluding estimated
wrists, missing points, wrist disagreements of 85 mm or more, and outliers.
It requires at least 30 retained samples, rejects high scatter and limits
length changes to 20%. It adjusts only the forward-kinematics display copy
after tracking. The fit summarizes the full take and must stay out of
held-out accuracy evaluation and online prediction. Rebuild the paired
Muscle Viz replay against the new scene before using synchronized playback.

## Model provenance

See [Google GNM](https://github.com/google/gnm), the
[Body preview](https://google.github.io/GNM/body/) and
[Google's GNM v4 assets](https://huggingface.co/google/gnm-v4/tree/8d61589a34a9d2edbaf29a36bf280421f3aab632/v4_0).
The installer pins that revision and stores `gnm_body.npz` and
`gnm_openxr_head.npz` under `GNM/v4_0`. Model files and participant recordings
stay outside the package. Follow the upstream license for any redistribution.
