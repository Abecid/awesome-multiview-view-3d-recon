# Awesome TV/Movie Multiview 3D Reconstruction for Ego-View Generation

_Last audited: 2026-05-27_

A curated map of current 3D/4D reconstruction, human reconstruction, segmentation, and exo→ego video models for the task:

> Given **n clips** from the same TV/movie scene/space, each with **m_i frames**, reconstruct a static background scene plus enough actor/camera information to create an EgoX-compatible `ego_Prior.mp4` and metadata.

This list is optimized for **practical use**, not paper novelty. The priorities are:

1. high reconstruction quality,
2. robustness to TV/movie cuts and dynamic foregrounds,
3. easy integration / public code / usable output formats,
4. compatibility with **EgoX** as the initial exo→ego diffusion baseline.

---

## TL;DR Recommended Stack

### Best first POC: static-camera clips, same physical scene, edited cuts

Use this when each clip is effectively a fixed camera shot. This is the best fit for sitcom/multicam TV footage and EgoX.

```text
n clips from same room/scene
→ SAM3.1 actor/person masks over all frames
→ clean background plate per clip/camera
→ VGGT-Ω or VGGT camera/depth on n background plates
→ optional Depth Anything 3 pose-conditioned depth refinement
→ fused static colored point/surfel cloud
→ selected character pose/head trajectory via SAM-Body4D / SAM 3D Body / PromptHMR
→ render ego_Prior.mp4 from static point cloud along character head camera
→ export EgoX dataset: exo.mp4, ego_Prior.mp4, depth_maps, meta.json
→ run EgoX
```

Default decisions:

| Component | Default | Why |
|---|---|---|
| Segmentation/tracking | **SAM3.1** | Open-vocabulary image/video segmentation + multi-object tracking. |
| Static camera/depth | **VGGT-Ω if usable, otherwise VGGT** | Feed-forward cameras/depth/point maps; VGGT has mature COLMAP export. |
| Depth refinement | **Depth Anything 3** | Multi-view and pose-conditioned depth. |
| Static scene representation | **colored point/surfel cloud** | Simpler than 3DGS and aligned with EgoX point-cloud prior idea. |
| Optional static scene upgrade | **Splatfacto-W / gsplat** | Add only if point-cloud render is too holey. |
| Human/head pose | **SAM-Body4D + SAM 3D Body**, fallback PromptHMR | Good temporal human mesh recovery from masklets; enough for head/ego camera. |
| Human-scene ideas | **ShowMak3r-style 3DLocator + ShotMatcher** | Use the idea, not necessarily code. |
| Exo→ego baseline | **EgoX** | Released code; expects fixed exo camera, 49 frames, ego prior video. |

---

## Core dataset regimes

### Regime A — static cameras, temporally continuous edited cuts

Most practical first target.

```text
clip_000: fixed camera A, frames 0..m0-1
clip_001: fixed camera B, frames 0..m1-1
clip_002: fixed camera C, frames 0..m2-1
```

The static scene can be fused across clips. Humans cannot be treated as synchronized multiview unless the clips truly show the same performance at the same time, but neighboring clips can be stitched using continuity.

Recommended:

```text
SAM3.1 → background plates → VGGT/VGGT-Ω → DA3 → point cloud → EgoX export
```

Avoid:

```text
per-frame camera calibration
moving-camera SLAM
NoPo4D/CHROMM as default if clips are edited/non-synchronized
```

### Regime B — static cameras, synchronized multiview

Best for geometry and humans if you can get it.

```text
camera A/B/C observe the same action at the same timestamps
```

Recommended additions:

```text
CHROMM when code is released
NoPo4D for dynamic 4D Gaussian reconstruction
multi-view human triangulation/fusion
```

### Regime C — moving cameras within clips

Hard mode. Use only if the footage forces it.

```text
clip_i has a local camera trajectory T_i(t)
```

Recommended:

```text
SAM3.1 masks
→ global static map from selected clean keyframes/background plates
→ local per-clip camera/depth with PAGE-4D / MegaSaM / MASt3R-SLAM / CUT3R
→ align each local trajectory into global static stage with static background correspondences
→ render priors
```

EgoX caveat: unmodified EgoX expects fixed exocentric camera videos. For moving-camera exo clips, either filter them out, use short approximately static windows, stabilize/rectify them, or modify EgoX.

---

## Decision tree

```text
Are clips static-camera within each cut?
├── yes
│   ├── Are clips synchronized multiview?
│   │   ├── yes: VGGT/VGGT-Ω + CHROMM/NoPo4D optional + EgoX windows
│   │   └── no:  VGGT/VGGT-Ω + static point cloud + SAM-Body4D head pose + EgoX
│   └── Build one camera pose per clip; do not estimate per-frame camera by default.
└── no
    ├── Is there enough static background visible?
    │   ├── yes: PAGE-4D/MegaSaM/MASt3R-SLAM per clip + Sim(3) alignment to global stage
    │   └── no: dataset is bad for this POC; filter or manually curate.
    └── EgoX as-is is not ideal because exo camera is moving.
```

---

## Canonical outputs to standardize everything

### Cameras

```python
# cameras/{clip_id}.npz
K:              float32 [T, 3, 3]   # repeat if static camera
T_w2c:           float32 [T, 4, 4]
T_c2w:           float32 [T, 4, 4]
frame_idx:       int32   [T]
timestamp_sec:   float32 [T]
camera_mode:     str     # static/interpolated/moving
confidence:      float32 [T]
```

For EgoX, export fixed exo camera samples as:

```json
"camera_intrinsics": [[fx,0,cx],[0,fy,cy],[0,0,1]],
"camera_extrinsics": [[...],[...],[...]],
"ego_intrinsics": [[...],[...],[...]],
"ego_extrinsics": [[[...],[...],[...]], ... 49 frames]
```

### Static scene

```python
# static/static_points.npz
xyz:          float32 [P, 3]
rgb:          uint8   [P, 3]
normal:       float32 [P, 3] optional
confidence:   float32 [P]
source_view:  int32   [P]
```

### EgoX sample

```text
egox_dataset/
  meta.json
  videos/<take>/exo.mp4
  videos/<take>/ego_Prior.mp4
  depth_maps/<take>/frame_000.npy ... frame_048.npy
```

---

## Segmentation / tracking

### SAM3 / SAM3.1

- **Use for:** person masks, actor masklets, static-valid masks.
- **Input:** frames + text/exemplar/point/box prompts.
- **Output:** masks and video tracklets.
- **Why it matters:** SAM3 is a unified promptable segmentation model for images/videos; SAM3.1 adds Object Multiplex for faster multi-object tracking.
- **Fit:** default.
- **Links:**
  - https://github.com/facebookresearch/sam3
  - https://github.com/facebookresearch/sam3/blob/main/RELEASE_SAM3p1.md
  - https://ai.meta.com/blog/segment-anything-model-3/

### Cutie

- **Use for:** manual refinement / VOS cleanup when SAM3 tracklets drift.
- **Input:** first-frame masks or corrected masks.
- **Output:** temporally stable masks.
- **Fit:** optional QA/correction tool.
- **Link:** https://github.com/hkchengrex/Cutie

---

## Static/unposed 3D reconstruction and depth

### VGGT

- **Use for:** camera intrinsics/extrinsics, depth maps, point maps, tracks from background plates or selected keyframes.
- **Input:** one/few/hundreds of images.
- **Output:** cameras, depth, point maps, tracks.
- **Strength:** mature repo, clean API, COLMAP export with optional bundle adjustment.
- **Weakness:** trained primarily for static geometry; dynamic humans should be masked or removed.
- **Fit:** best practical fallback/default.
- **Links:**
  - https://vgg-t.github.io/
  - https://github.com/facebookresearch/vggt
  - https://arxiv.org/abs/2503.11651

### VGGT-Ω

- **Use for:** stronger feed-forward static/dynamic scene geometry when code/checkpoints are usable.
- **Input:** image collections / sequences.
- **Output:** cameras/depth/geometry.
- **Strength:** scaled-up VGGT variant for static and dynamic scenes.
- **Weakness:** newer; less battle-tested.
- **Fit:** first try if setup is smooth; otherwise VGGT.
- **Links:**
  - https://vggt-omega.github.io/
  - https://github.com/facebookresearch/vggt-omega

### Depth Anything 3

- **Use for:** depth refinement, pose-conditioned depth, multi-view depth consistency, sometimes pose estimation.
- **Input:** monocular or multi-view images, optionally camera poses.
- **Output:** depth maps, camera estimates, sometimes Gaussian estimates.
- **Strength:** simple any-view depth/pose model; supports pose-conditioned depth.
- **Weakness:** check scale/convention consistency carefully.
- **Fit:** depth refinement after VGGT/VGGT-Ω.
- **Links:**
  - https://depth-anything-3.github.io/
  - https://github.com/bytedance-seed/depth-anything-3
  - https://arxiv.org/abs/2511.10647

### MapAnything

- **Use for:** unified framework / common interface for multiple 3D reconstruction backends.
- **Input:** images, calibration, poses, depth, partial reconstructions.
- **Output:** metric geometry/cameras/depth/rays depending on task.
- **Strength:** supports many tasks and model backends; great for long-term modularity.
- **Weakness:** framework overhead; for v0, direct VGGT may be simpler.
- **Fit:** integration layer later.
- **Links:**
  - https://map-anything.github.io/
  - https://github.com/facebookresearch/map-anything
  - https://arxiv.org/abs/2509.13414

### Fast3R

- **Use for:** huge unordered keyframe pools, e.g. many frames/episodes of the same room.
- **Input:** many images.
- **Output:** 3D reconstruction and camera poses.
- **Strength:** designed for 1000+ images in one forward pass.
- **Weakness:** not dynamic-human-aware; less directly EgoX-oriented.
- **Fit:** optional scale-up backend.
- **Links:**
  - https://fast3r-3d.github.io/
  - https://github.com/facebookresearch/fast3r

### GenWildSplat

- **Use for:** sparse unposed in-the-wild static scene reconstruction with transient objects/appearance variation.
- **Input:** 2–6 unconstrained images.
- **Output:** 3D Gaussian scene.
- **Strength:** handles sparse views, lighting variation, transient occluders.
- **Weakness:** static scene only; mostly outdoor/unconstrained focus.
- **Fit:** optional if background plates are sparse and appearance-varied.
- **Links:**
  - https://genwildsplat.github.io/
  - https://github.com/Vinayak-VG/GenWildSplat

---

## Moving-camera / dynamic 3D reconstruction

Use these only if clips have camera motion or if you need dense dynamic geometry. For static-camera EgoX POC, they are not default.

### PAGE-4D

- **Use for:** dynamic scenes where moving humans corrupt static camera-pose estimation.
- **Input:** video/images.
- **Output:** camera pose, depth, point cloud, dynamics-aware mask.
- **Strength:** explicitly disentangles dynamic regions for pose vs geometry; extends VGGT to dynamic scenes.
- **Weakness:** new; API maturity may lag VGGT.
- **Fit:** first moving-camera/dynamic backend to try.
- **Links:**
  - https://page4d.github.io/
  - https://github.com/kaichen-z/PAGE4D
  - https://arxiv.org/abs/2510.17568

### MegaSaM

- **Use for:** robust camera/depth from casual monocular dynamic videos.
- **Input:** monocular video.
- **Output:** camera parameters and depth maps.
- **Strength:** explicitly targets dynamic casual videos where SfM/SLAM breaks.
- **Weakness:** not a full compositional human/scene system.
- **Fit:** robust fallback for moving-camera clips.
- **Links:**
  - https://mega-sam.github.io/
  - https://github.com/mega-sam/mega-sam

### MASt3R-SLAM

- **Use for:** longer moving-camera clips with loop closure/global consistency.
- **Input:** monocular RGB video.
- **Output:** dense SLAM map, camera trajectory.
- **Strength:** real-time dense SLAM with MASt3R priors, loop closure, global optimization.
- **Weakness:** dynamic actors still need masks/robust handling.
- **Fit:** moving-camera sequence mapping.
- **Links:**
  - https://edexheim.github.io/mast3r-slam/
  - https://github.com/rmurai0610/MASt3R-SLAM

### MonST3R

- **Use for:** dynamic point cloud + camera poses/intrinsics from dynamic video.
- **Input:** monocular video.
- **Output:** time-varying dynamic point cloud, camera poses, intrinsics.
- **Strength:** useful dynamic/static segmentation and point cloud baseline.
- **Weakness:** memory/convention friction; older than newer VGGT-4D descendants.
- **Fit:** fallback/comparison.
- **Links:**
  - https://monst3r-project.github.io/
  - https://github.com/Junyi42/monst3r

### CUT3R / G-CUT3R

- **Use for:** streaming 3D perception with persistent state; guided reconstruction with priors.
- **Input:** image stream, optionally priors for G-CUT3R.
- **Output:** pointmaps/camera parameters.
- **Strength:** persistent state and linear memory; good conceptual fit for long sequences.
- **Weakness:** not TV-specific; dynamic actors still need compositional handling.
- **Fit:** experimental moving-camera backend.
- **Links:**
  - https://cut3r.github.io/
  - https://github.com/CUT3R/CUT3R

### V-DPM

- **Use for:** dense 4D dynamic point maps from video/multi-view inputs.
- **Input:** multiple views / video frames.
- **Output:** dynamic point maps, time-synchronized point maps.
- **Strength:** recovers full 3D motion of points, not only dynamic depth.
- **Weakness:** not actor-parametric; young code.
- **Fit:** dynamic-scene research backend.
- **Links:**
  - https://www.robots.ox.ac.uk/~vgg/research/vdpm/
  - https://github.com/eldar/vdpm

### 4RC

- **Use for:** feed-forward monocular-video 4D reconstruction and queryable 4D attributes.
- **Input:** monocular video.
- **Output:** dense scene geometry/motion query results.
- **Strength:** encode-once, query-anytime design; released code.
- **Weakness:** needs canonicalization for our pipeline.
- **Fit:** experimental 4D backend.
- **Links:**
  - https://yihangluo.com/projects/4RC/
  - https://github.com/Luo-Yihang/4RC

### Any4D

- **Use for:** dense metric 4D reconstruction from RGB video plus optional RGB-D/IMU/radar.
- **Input:** RGB video, optionally more sensors.
- **Output:** dense per-pixel geometry and motion.
- **Strength:** modular egocentric/allocentric representation; metric-scale emphasis.
- **Weakness:** young code; more general than our TV POC.
- **Fit:** experimental/future backend.
- **Links:**
  - https://any-4d.github.io/
  - https://github.com/Any-4D/Any4D

### NoPo4D

- **Use for:** true synchronized multiview dynamic reconstruction from unposed videos.
- **Input:** multiple uncalibrated video streams of the same dynamic event.
- **Output:** dynamic 3D Gaussians, depth, poses, optical-flow-supervised motion.
- **Strength:** feed-forward dynamic Gaussian reconstruction from unposed multiview videos.
- **Weakness:** wrong assumption for edited/non-synchronized TV cuts.
- **Fit:** only for synchronized multi-camera footage.
- **Links:**
  - https://bralani.github.io/nopo4d_html/
  - https://github.com/bralani/NoPo4D

---

## Human / actor reconstruction

### SAM-Body4D + SAM 3D Body

- **Use for:** temporally consistent human mesh recovery from videos, using masklets.
- **Input:** video frames and human masklets.
- **Output:** body mesh trajectories; SAM-Body4D release notes include SMPL-X export.
- **Strength:** training-free, temporally robust, uses segmentation continuity.
- **Weakness:** needs mask quality; not automatically globally aligned to scene.
- **Fit:** default human/head-pose extractor for EgoX prior.
- **Links:**
  - https://github.com/gaomingqi/sam-body4d
  - https://github.com/facebookresearch/sam-3d-body
  - https://ai.meta.com/research/publications/sam-3d-body-robust-full-body-human-mesh-recovery/

### PromptHMR

- **Use for:** promptable SMPL-X recovery from boxes/masks/language/spatial cues.
- **Input:** image + prompts such as person box/mask/face box.
- **Output:** SMPL-X parameters.
- **Strength:** accepts exactly the side information our pipeline has.
- **Weakness:** per-frame outputs need temporal smoothing/alignment.
- **Fit:** fallback/parallel HMR.
- **Links:**
  - https://yufu-wang.github.io/phmr-page/
  - https://github.com/yufu-wang/PromptHMR

### Multi-HMR

- **Use for:** fast multi-person expressive human mesh recovery from a single frame.
- **Input:** RGB image.
- **Output:** multi-person human meshes in camera space.
- **Strength:** simple and effective for multi-person frames.
- **Weakness:** no built-in temporal/world track.
- **Fit:** fallback per-frame estimator.
- **Links:**
  - https://github.com/naver/multi-hmr

### GVHMR / TRAM / WHAM

- **Use for:** world-grounded monocular human motion, especially when a temporal trajectory prior is needed.
- **Input:** video.
- **Output:** human motion in a world-like frame.
- **Strength:** temporal trajectory priors.
- **Weakness:** not enough by itself for TV set alignment; needs stage/depth/floor constraints.
- **Fit:** optional trajectory prior.
- **Links:**
  - https://zju3dv.github.io/gvhmr/
  - https://github.com/zju3dv/GVHMR
  - https://yufu-wang.github.io/tram4d/

### JOSH

- **Use for:** human-scene contact-aware optimization.
- **Input:** initialized human mesh, scene geometry, camera poses.
- **Output:** refined human motion, scene, cameras.
- **Strength:** contact constraints reduce floating/sliding.
- **Weakness:** optimization-heavy, setup-heavy.
- **Fit:** optional refinement, not v0.
- **Links:**
  - https://vail-ucla.github.io/JOSH/
  - https://github.com/genforce/JOSH

### CHROMM

- **Use for:** synchronized multi-view human-scene reconstruction.
- **Input:** multi-person multi-view videos.
- **Output:** cameras, scene point cloud, human meshes.
- **Strength:** almost exactly the joint geometry target for synchronized multiview.
- **Weakness:** code not released at audit time; edited TV cuts are not necessarily synchronized multiview.
- **Fit:** future/conditional.
- **Links:**
  - https://nstar1125.github.io/chromm/
  - https://arxiv.org/abs/2603.12789

---

## TV/movie-specific compositional reconstruction

### ShowMak3r

- **Use for:** conceptual pipeline design: static stage, actor localization, shot matching, actor expression.
- **Input:** TV-show-style edited clips.
- **Output:** compositional dynamic radiance field with stage and actors.
- **Strength:** closest TV-specific prior; 3DLocator and ShotMatcher ideas are gold.
- **Weakness:** code not released at audit time; 3DGS/actor reconstruction heavier than EgoX v0 needs.
- **Fit:** steal the pipeline ideas, not necessarily the exact implementation.
- **Links:**
  - https://nstar1125.github.io/showmak3r/
  - https://arxiv.org/abs/2504.19584
  - https://github.com/nstar1125/ShowMak3r

Useful borrowed ideas:

```text
mask actors → reconstruct static stage
3DLocator: place actors with depth, 2D alignment, smoothness, penetration/contact
ShotMatcher: match/interpolate actors across shot changes
```

---

## Scene representation / rendering

### Colored point/surfel cloud

- **Use for:** default static scene representation for EgoX prior.
- **Input:** cameras + depth + background plates.
- **Output:** `xyz/rgb/confidence/source_view` points.
- **Strength:** simple, inspectable, easy to render, aligned with EgoX point-cloud prior concept.
- **Weakness:** holey at unseen views; no view-dependent appearance.
- **Fit:** default.

### Splatfacto / Splatfacto-W / gsplat

- **Use for:** optional higher-quality static scene rendering.
- **Input:** posed images and optional point cloud initialization.
- **Output:** 3D Gaussian scene.
- **Strength:** fast rasterization and smoother novel views; Splatfacto-W handles appearance variation/transients better.
- **Weakness:** CUDA/training complexity; overkill if diffusion handles rendering.
- **Fit:** optional upgrade.
- **Links:**
  - https://docs.nerf.studio/nerfology/methods/splat.html
  - https://kevinxu02.github.io/splatfactow/
  - https://github.com/nerfstudio-project/gsplat

---

## Ego-view video generation

### EgoX

- **Use for:** first baseline exocentric-to-egocentric video generation.
- **Input:** one fixed-camera exo video, `ego_Prior.mp4`, depth maps, camera/ego metadata.
- **Output:** generated ego video.
- **Strength:** released code, LoRA on video diffusion, explicitly uses egocentric prior.
- **Weakness:** fixed exo camera assumption; single-exo, not native multi-exo; 49-frame window and resolution constraints.
- **Fit:** baseline.
- **Links:**
  - https://keh0t0.github.io/EgoX/
  - https://github.com/DAVIAN-Robotics/EgoX
  - https://github.com/kdh8156/EgoX-EgoPriorRenderer

### Exo2Ego-V / EgoExo-Gen / EgoExo-WM

- **Use for:** related design references around exo→ego generation and hand/body priors.
- **Fit:** not as directly plug-and-play as EgoX for this POC.
- **Links:**
  - https://github.com/showlab/Exo2Ego-V
  - https://arxiv.org/abs/2504.11732

---

## Practical recipes

### Recipe 1 — Friends/Big Bang Theory static-camera TV cut POC

```text
1. Clip selection
   - choose one room/set
   - prefer 3–6 fixed camera angles
   - avoid zooms/pans
   - prefer wide shots with floor visible

2. SAM3.1 person masks
   - prompt: "person"
   - produce actor masklets and static-valid masks

3. Background plates
   - masked temporal median per clip/camera
   - inpaint never-visible pixels

4. Camera/depth
   - run VGGT-Ω or VGGT on n background plates
   - optionally refine depth with DA3
   - manually add anchors if camera alignment is wrong

5. Static point cloud
   - unproject background plates using depth/cameras
   - fuse/downsample/filter by confidence

6. Ego camera
   - run SAM-Body4D or SAM 3D Body for selected character
   - use head/eye joints; fallback to body-facing direction

7. EgoX export
   - 49-frame windows inside each fixed camera clip
   - exo.mp4 = original fixed-camera clip window, 448x784
   - ego_Prior.mp4 = point-cloud render from ego camera, 448x448
   - depth_maps = exo depth for each frame
   - meta.json = EgoX schema
```

### Recipe 2 — Modern Family / The Office with moving camera

```text
1. Filter aggressively for approximately static windows first.
2. If camera motion remains, run PAGE-4D or MegaSaM per clip.
3. Build global static stage from stable background keyframes.
4. Align local clip trajectories to global stage using static masks/correspondences.
5. EgoX as-is is not ideal; use short fixed-camera-ish windows or modify EgoX.
```

### Recipe 3 — synchronized multi-camera dataset

```text
1. Use VGGT/VGGT-Ω or CHROMM for cameras + scene + humans.
2. Use NoPo4D if you want feed-forward dynamic 4D Gaussians.
3. EgoX still takes one exo video by default; multi-exo EgoX requires model changes.
```

---

## Common failure modes

| Failure | Cause | Fix |
|---|---|---|
| Camera alignment wrong | Too little background overlap; actors dominate | clean plates, manual anchors, more wide shots |
| Static point cloud has ghost people | masks too weak | SAM3.1 + temporal stability filter + Cutie cleanup |
| Point-cloud ego prior is too holey | unseen background regions | add more views, 3DGS/Splatfacto-W optional, inpaint/render mean background |
| EgoX output ignores geometry | weak ego_Prior or bad metadata | validate prior, depth maps, camera conventions |
| Moving-camera clips fail EgoX | EgoX expects fixed exo camera | filter static windows or modify EgoX |
| Actor head camera wrong | poor human pose/head estimate | SAM-Body4D, PromptHMR, manual head-direction override |

---

## Canonical recommendation

For the current project stage, do this:

```text
Use fixed-camera TV clips first.
Do not start with moving-camera clips.
Do not start with avatars.
Do not start with 3DGS.

Start with:
SAM3.1 → clean plates → VGGT/VGGT-Ω + DA3 → point cloud → SAM-Body4D head camera → EgoX export.
```

Then iterate:

```text
+ manual anchors
+ projected skeletons in ego prior
+ optional Splatfacto-W
+ optional actor avatars
+ moving-camera backends only after static-camera POC works
```
