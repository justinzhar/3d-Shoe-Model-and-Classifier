# Rack shoe reconstruction

Start from the project folder and follow the [setup instructions](../../README.md). The five camera photos go in `work/capture`. The reference table `rack-shoes.csv` identifies the 30 shoes on the capture platform. Each camera entry holds heel, toe, and approximate half-width coordinates from 1600-pixel-wide previews. The photo masks are generated at the original camera resolution.

```powershell
.\outputs\batch\run.ps1 -Stage Geometry
```

Geometry creates masked references, generates one shoe at a time, screens the meshes, and exports GLBs. Use `-Stage All` after installing the geometry, multiview, and Paint checkpoints to include retries and texture inference. Accepted underside photos are projected after a silhouette fit. Meshes are oriented against their inferred sole plane. Compare results with the capture before using them.

Use `-Stage Prepare`, `-Stage Generate`, `-Stage Retry`, `-Stage Review`, `-Stage Paint` or `-Stage Export` to rerun one phase. Use `-Only 04,15,23` to limit generation or painting. `-IncludeFlagged` creates textured diagnostic previews for weaker geometries. Generation skips candidates already saved in the batch directory.

## Files

- `models` contains one named GLB per rack position when an export is available.
- `inventory.csv` lists each model, texture state, source candidate and review status.
- `logs` holds the phase output and exit codes.
- `model-overview.png` shows the batch at a glance.
- `review` holds the eight-view sheets. `geometry.csv` reports potential holes, collapsed shapes, weak sole orientation and mismatches to the photo silhouettes.
- `references`, `candidates` and `textured-candidates` retain the inputs and trials used to produce the exports.

## Captures from another run

Copy `rack-shoes.csv` to a fresh batch directory and update its rows against the new camera photos. `preferred_camera` chooses the first source. Camera columns can be left blank for shoes that are obscured in a given photo. Clear the reference overrides specific to this test capture.

```powershell
& outputs\batch\run.ps1 -BatchDir 'C:\path\to\batch' -CaptureDir 'C:\path\to\camera-jpgs'
```

The source surfaces visible in the five camera images constrain the shape and materials. The unseen surfaces, lighting-independent colors, and exact scale remain approximate. The automatic checks screen for visible side openings and other likely geometry errors. A passing score requires visual review against the actual capture.
