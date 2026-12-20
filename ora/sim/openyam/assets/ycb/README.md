# YCB subset

Textured Google 16K YCB meshes and CoACD collision components from
[Elpis Lab's YCB_Dataset](https://github.com/elpis-lab/YCB_Dataset), pinned to
`9e8c6488a2ff673d9aa48a91492fb89423c1b106`. Its MIT license is in
`LICENSE.elpis`. Original object data: [Yale-CMU-Berkeley Object and Model Set](https://www.ycbbenchmarks.com/).
Credit Berk Calli, Arjun Singh, Aaron Walsman, Siddhartha Srinivasa, Pieter Abbeel,
and Aaron Dollar, *The YCB Object and Model Set: Towards Common Benchmarks for
Manipulation Research*, ICAR 2015 / IJRR 2017.

The six objects are mustard bottle (006), tomato soup can (005), cracker box
(003), gelatin box (009), banana (011), and lemon (014). Geometry and textures
are unchanged from the pinned source. Masses are the source's YCB values in kg;
all dimensions remain in metres. `manifest.json` records collision vertices,
hull volumes, source revision, and file hashes.

The scene loader replaces the upstream constant diagonal inertia with inertia
estimated from its collision hulls, distributing each object's mass by hull
volume. The visual mesh has zero mass and no collisions. Friction is a nominal
simulation setting, not a measured material property. CoACD hulls are coarse
approximations; these scenes do not establish real-world grasp performance.

Reproduce missing downloads with `python3 scripts/setup_openyam_ycb.py` from the
repository root. The default downloads only this six-object subset.
