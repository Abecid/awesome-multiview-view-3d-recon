# EgoX Export Contract

Unmodified EgoX expects one fixed exocentric camera video per sample.

## Directory

```text
egox_dataset/
  meta.json
  videos/
    take_name/
      exo.mp4
      ego_Prior.mp4
  depth_maps/
    take_name/
      frame_000.npy
      ...
      frame_048.npy
```

## Windowing

- 49 frames.
- exo video: 448 x 784.
- ego prior: 448 x 448.
- do not cross cuts unless the exo camera is still the same.

## Metadata

```json
{
  "test_datasets": [
    {
      "exo_path": "./egox_dataset/videos/take_name/exo.mp4",
      "ego_prior_path": "./egox_dataset/videos/take_name/ego_Prior.mp4",
      "prompt": "...",
      "camera_intrinsics": [[fx,0,cx],[0,fy,cy],[0,0,1]],
      "camera_extrinsics": [[r11,r12,r13,tx],[r21,r22,r23,ty],[r31,r32,r33,tz]],
      "ego_intrinsics": [[fx,0,cx],[0,fy,cy],[0,0,1]],
      "ego_extrinsics": [
        [[r11,r12,r13,tx],[r21,r22,r23,ty],[r31,r32,r33,tz]]
      ]
    }
  ]
}
```

## Important

For TV/movie clips without ground-truth ego video, use EgoX for inference, not supervised training. EgoX training requires `ego.mp4` ground truth.
