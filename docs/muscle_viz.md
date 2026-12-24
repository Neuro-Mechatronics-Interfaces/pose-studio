# Muscle Viz in Pose Studio

For an installed wheel, set `POSE_STUDIO_HOME` to the folder containing
`MuscleViz` or use the default `%LOCALAPPDATA%/PoseStudio` on Windows and
`~/.local/share/PoseStudio` elsewhere. A source checkout defaults to the
sibling `External_Resources/PoseStudio` directory. The atlas, Three.js and
participant replays are external to the wheel.

Use the **Muscle Viz** toolbar button. It appears when the local reference files are installed. A normal launch offers manual right-hand posing with no participant data. Pass `--muscle-replay path/to/take.json.gz` to add a prepared recorded take. Pass the matching `--full-scene path/to/scene.json.gz` for two-way timeline and channel selection. Open `/#muscle` to start in the panel. The viewer chooses an open, tracked frame with spatial contrast when opened directly. The standalone route `/muscle` loads the same view without the Studio timeline link.

- **Hand** and **Wrist** fit smaller regions. Select a structure by name or by clicking the model. Cyan indicates the selection, including a translucent pass through overlying tissue. Isolate keeps skeletal context. Hide peels away a structure. Show all restores layers.
- In **Manual pose**, set forearm roll, wrist bend or deviation, thumb spread or opposition and independent digit curls. Curl couples the digit joints for visual exploration. These values are illustrative.
- In **Replay**, choose a contact in the flat map or on the fitted sleeve. **Locate** faces the selected pad toward the camera. **Under pad** pauses and selects the first reference surface intersected along a single inward normal within 36 mm, including hidden structures. No tissue conductivity or electrical pickup model is implied. The 1.4 mm visualization offset is removed before intersection.
- **Light up** is enabled in replay. Blue through red, orange and yellow indicates increasing nearby RMS. Muted brown means no estimate. Gaps and manual poses restore anatomical colors. Toggle the sleeve's **3D** overlay to show electrode locations on top. The scale ceiling controls both color maps without changing recorded values.
- **Hand projection** lights digit tendons in violet and associated hand muscles in green. Select **Hand** and **Flip** to inspect each surface. A faint violet pass reveals tendon segments behind opaque tissue. Selecting a hand muscle reveals its illustrative forearm links. Follow a link to inspect the supporting contacts.
- Click an angle under **Optical bend** to change the trace, filter the ranked list and follow that digit's projection. **All digits** restores the overview. The five buttons always show thumb MCP and finger PIP. A dash means no observed angle. The dropdown below the viewport also offers thumb IP and finger DIP. Filtering leaves forearm heat values unchanged. Select a row to pause and see the associated contacts in descending order of weighted power. Click one to inspect the recorded signal and optical angle.
- Zoom with the wheel, rotate by dragging, pan with Shift or the right button. Double-click to refit the current region. Muscle Viz keeps its forearm-stabilized camera fixed between explicit view changes. Tight closeups can let a moving finger leave the viewport.
- In the main Studio sleeve replay, **Fit arm motion** fits the wrist, elbow and digit tracks across the take once. **Follow forearm** opts into tracking. Turning it off holds the current angle, center and scale. **Fit view** restores the scene basis and fits displayed geometry. Loading a new scene initializes a new view.
- Click the trace to seek. The RMS trace and optical bend have independent scales. Optical PIP/DIP and thumb MCP/IP bends use angles between adjacent landmark segments, in degrees. Missing, collapsed and reconstructed points produce gaps. **Movement overlap** reports strict upper-quartile co-occurrence among paired frames and the corresponding remaining-frame rate. At least 30 paired frames, six high frames per signal and a 5° optical 90th–10th percentile span are required. Export saves available comparisons for the selected channel. These are exploratory posture associations without lag correction or subject-level inference.

## Live hand and EMG

Launch Studio with the same local atlas and `--muscle-replay <take.json.gz> --stream 5011`, then open `/#muscle-live`. The replay file provides the reference sleeve layout, channel names and first fitted surface. Live does not play its movement or use its RMS samples. The nominal layout must match your hardware and placement. This prototype uses a static reference fit with modeled forearm twist. Verify the pad routing before interpreting the colors.

1. Broadcast calibrated right-hand landmarks from MAVIS to UDP 127.0.0.1 port 5011 using the Studio rig_pose.v1 format. Include body landmarks for wrist tracking. The receiver is shared with Studio, so only one copy of Studio should bind this port. Configure changes in Studio settings.
2. Use **EMG source** to select one input. Keep one active Live tab. Connections use local sockets except LSL discovery. The viewer never starts or stops an acquisition. Source changes clear display history. The receiver times out about three seconds after polling stops.
3. The footer shows the last six seconds of browser samples and the selected channel and joint. Move the scale ceiling if necessary. All feeds use the latest arrivals. The ages are receiver ages and exclude device buffering. There is no hardware synchronization or lag correction. Missing inputs clear independently after roughly 500 ms. If tracking is lost, the forearm can still show EMG in a reference pose. Hand projections require a current pose and EMG. Partial hand fits can hold individual joints. The atlas uses approximate hinge retargeting, with limited thumb motion and no finger splay.

| Source | Required input |
| --- | --- |
| Labeled UDP RMS (default) | Loopback port 50124. UTF-8 JSON such as `{"schema":"emg.rms.v1","seq":42,"rms_uv":{"A-000":91.2,"A-001":84.9}}`. Increment seq each frame. Omitted and null channels are missing. |
| Intan RHX | RHD waveform TCP 5001, only amplifier wideband columns, blocks of 128 samples. Enter the actual rate and all enabled channels in native wire order. Read-only, no commands. The receiver checks framing and ticks. The wire cannot detect a swapped label. |
| LSL | Install pylsl. Use a unique exact outlet name with regular raw samples in µV. Automatic mapping requires channel labels and units in LSL metadata. An explicit list overrides metadata and confirms µV. |
| Open Ephys | Install pyzmq. ZMQ DATA on 5556, heartbeat on 5557. Enter the exact stream and channel list indexed from channel_num 0. Raw samples must be float32 µV. Complete groups are matched by sample number. |

Raw inputs use a trailing 100 ms mean-subtracted RMS window. There is no bandpass, artifact rejection or MVC normalization. Use comma-separated sleeve names in source order with a dash for each unused column. Only use **Use reference order** after verifying that it matches the sender. No channel-count inference. The hand projection is an illustrative association only.

## How the muscle colors work

Each frame uses up to 240 skinned surface vertices per forearm structure, proximal to the wrist with tendon blend below 0.08. The 1.4 mm display lift is removed from the pad centers. For each valid contact we find the nearest supported sample using squared distance (lateral mm / 7)² + (inward mm / 10)². Candidates must be within 26 mm, 0–22 mm inward, 15 mm lateral and squared distance ≤ 4. The weight is exp(−squared distance / 2). Pool up to eight highest weights as sqrt(sum(weight × RMS²) / sum(weight)), requiring at least two contacts and 0.6 total weight. The four highest summaries in the chosen list are shown. Bones, tendon regions and intrinsic hand muscles receive no EMG color. A single pad can support several structures.

These distances and thresholds are visualization heuristics. Pose changes can alter support. The generic atlas, estimated surface fit, unverified routing and shared pickup preclude identifying individual sources. The display does not use optical bend magnitude to infer recruitment or estimate force. No fitted decoder or calibration is involved.

## Following a digit

The projection uses relative brightness only. The source level is the nearby forearm RMS scaled to the current display range, clamped to 0–1. Each digit tendon inherits its own forearm source. The shared FDS surface uses the stronger supported FDS head. FDP, FDS and extensor digitorum branch to digits 2–5. Thumb paths, extensor indicis and extensor digiti minimi use individual mesh IDs. Wrist-only muscles, retinaculum and bones are excluded. Missing signals and manual mode clear projections.

In the right atlas bind pose, the three shared meshes are split at y < −40 mm. Connected distal components are ordered radially to ulnarly. This labeling stays attached through skinning. Intrinsic groups use whole connected components. Components below 100 vertices in these split meshes are omitted, and a mismatched component count disables that mesh. Lumbricals map to digits 2–5, palmar interossei to 2, 4, 5 and dorsal interossei to 2, 3, 3, 4. Thenar and adductor pollicis meshes use the thumb and hypothenar meshes the little finger. See the [intrinsic anatomy review](https://pmc.ncbi.nlm.nih.gov/articles/PMC10508329/) and [dorsal aponeurosis review](https://pubmed.ncbi.nlm.nih.gov/11210974/).

Green brightness follows the strongest displayed source associated with that digit. Muscles of a digit share this cue. It cannot resolve their individual activation, estimate tendon force or distinguish co-contraction. **Emphasize motion** is optional and off by default. It multiplies branch brightness by 0.35 + 0.65 × min(1, absolute optical bend speed / 120° per second). Speed uses consecutive thumb MCP or finger PIP samples no more than 200 ms apart. A missing pair uses the 0.35 baseline. This is purely a display weighting and can dim sustained holds. Neither projection nor speed affects the forearm calculation, traces, exports or decoder.

## Implementation and validation

The local reference uses BodyParts3D 3.0 OBJ files from the 99% reduction archive. The builder welds vertices, reorients axes and estimates one translation from matching group centers. Rigid bones use explicit phalanx assignments. Other surfaces transfer up to four influences from nearby vertices in matching human-muscle-rig 1.0.0 groups. A 64-direction visibility estimate shades the neutral pose. Pale tendon transitions are approximated from axial location on extrinsic muscles. Joint weights, tissue depth and placement are approximate. Extreme postures can produce gaps, intersections or stretching. MyoHand names identify related mechanical groups and do not assign EMG sources.

The Session 9 adapter checks capture IDs, timestamps, channel names, electrode identities, strip groups, CAD layout, validity, RMS and the paired scene. The registered surface and local xyzw rotations come from the anatomical review. Replay uses source capture samples. EMG is interpolated spatially within each strip with Gaussian weights (width 0.52 of local nearest-pad spacing, cutoff 1.65 spacings), with unsupported edges faded. Invalid nearest contacts remain gray. Fixed display limits clip colors only. Worn orientation and nominal Port A routing require independent verification. Measurements use the original µV array. A SHA-256 comparison prevents linking to a different full scene.

## Local assets

Keep all third-party files and recordings outside Git. Under Pose Studio's library directory (default sibling `External_Resources/PoseStudio`, or `POSE_STUDIO_HOME`), place `MuscleViz/atlas.json.gz` and the vetted Three.js r128 `MuscleViz/three.min.js`. The accepted library digest is in `scripts/anatomy_muscle_viz.py`. Preserve the original MIT notice.

Build the reference from the public OBJ archive, the study's right.json containing weighted per-cell reference layers, and the reviewed right-hand-lookup.json. The optional replay adapter is specific to the Session 9 anatomical review and sibling full-scene files. Use a new external destination for generated data.

~~~powershell
python scripts/anatomy_muscle_build.py <archive.zip> <right.json> <right-hand-lookup.json> <atlas.json.gz>
python scripts/anatomy_muscle_replay.py <review-folder> <subject-replay-folder> <atlas.json.gz> <take.json.gz>
python scripts/pose_studio.py --full-scene <session-09-full-scene.json.gz> --muscle-replay <take.json.gz>
~~~

BodyParts3D, Copyright © The Database Center for Life Science, licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). [DBCLS release 3.0](https://dbarchive.biosciencedbc.jp/data/bodyparts3d/20110915/README_e.html). [human-muscle-rig](https://github.com/robin38n/human-muscle-rig) © 2026 Robin Neubauer, licensed under CC BY 4.0. Adapted from BodyParts3D, © The Database Center for Life Science licensed under CC Attribution 4.0 International. Changes are described above.
