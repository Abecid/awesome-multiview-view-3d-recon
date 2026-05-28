# Global Alignment for Moving-Camera Clips

If each clip has moving camera, per-clip reconstruction backends output a local coordinate frame:

```text
T_local[s, t]
P_local[s, t, u]
D_local[s, t]
```

To align to the global static stage:

1. Build a global static map from clean background/keyframes.
2. Select anchor frames in each moving clip:
   - high static background area,
   - low person occupancy,
   - high depth/geometry confidence,
   - good overlap with global stage.
3. For each anchor, collect static local points outside person masks.
4. Match local static points to global stage points using image features / 3D tracks / manual anchors.
5. Solve robust Sim(3):

```text
A_s = argmin_A Σ || A * X_local[s,t,u] - X_global[q] ||
```

6. Apply to full local trajectory:

```text
T_world[s,t] = T_local[s,t] composed with A_s^{-1 or + depending convention}
```

7. Refine with pose graph if needed:

```text
E = feature reprojection + point-to-stage + depth consistency + temporal smoothness + loop closure
```

This is harder than static cameras. The biggest practical boost is to filter the dataset to fixed-camera clips first.
