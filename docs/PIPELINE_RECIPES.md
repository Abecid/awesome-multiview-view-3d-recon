# Pipeline Recipes

## Recipe A: Static-camera edited TV cuts — recommended first

Assumptions:

- all clips are from the same physical space,
- each clip has an unmoving or nearly unmoving camera,
- neighboring clips are temporally continuous but not synchronized multiview.

Pipeline:

```text
clips/*.mp4
→ extract frames
→ SAM3.1 person masks/masklets
→ static-valid masks = not person and temporally stable
→ clean background plate per clip
→ VGGT-Ω/VGGT on background plates
→ DA3 pose-conditioned depth refinement
→ fused colored point cloud
→ selected-character head/pose via SAM-Body4D
→ render ego_Prior.mp4 from point cloud
→ export EgoX 49-frame fixed-exo samples
```

Why this is best:

- It respects EgoX's fixed-exo assumption.
- It avoids per-frame camera drift.
- It exploits static cameras to remove people via temporal median.
- It uses dynamic models only where they help.

## Recipe B: Moving cameras within clips

Assumptions:

- camera motion inside clips is real,
- there is still enough static background visible.

Pipeline:

```text
extract frames
→ SAM3.1 masks
→ choose static-background keyframes
→ build global static stage with VGGT/VGGT-Ω/DA3
→ run PAGE-4D or MegaSaM per moving clip
→ get local camera trajectory and depth
→ align local trajectory to global static stage with robust Sim(3)
→ render priors
```

Caveat:

- EgoX as-is is not designed for moving exo camera videos. Filter approximately static windows or modify EgoX.

## Recipe C: Synchronized multiview clips

Assumptions:

- multiple cameras observe the same action at the same time.

Pipeline:

```text
SAM3.1 masks
→ VGGT/VGGT-Ω or CHROMM for cameras/scene/humans
→ NoPo4D optional if dynamic 4D Gaussian output is useful
→ choose one fixed exo camera window for EgoX, but use multiview scene for ego prior
```

Caveat:

- CHROMM code was not released at audit time.
- NoPo4D is not correct for edited non-synchronized cuts.
