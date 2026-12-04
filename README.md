# 3D Shoe Model and Classifier

Generate individual GLBs from an annotated five-camera rack capture, then join the 3D inventory and photo-based classifications by shoe ID. The sample annotation table maps 30 positions across the five cameras. New racks need their own mapping.

## Install on Windows

From the repository folder in PowerShell, with [Python 3.11 x64](https://www.python.org/downloads/release/python-3119/) and an NVIDIA GPU driver that supports the [CUDA 12.4 PyTorch wheel](https://docs.pytorch.org/get-started/previous-versions/#v260), run:

```powershell
.\setup.ps1 -Weights Shape
```

Setup installs the Python environment, downloads the pinned [Tencent Hunyuan3D-2 source](https://github.com/Tencent-Hunyuan/Hunyuan3D-2/tree/f8db63096c8282cb27354314d896feba5ba6ff8a), and downloads the Mini Turbo checkpoint. Downloads stay under the ignored `work` folders. Allow about 10 GB for the shape setup, or about 20 GB for the full set. Run setup again with `-Weights Paint`, `-Weights Multiview`, or `-Weights All` to add the other models. Review the [Tencent Community License](https://github.com/Tencent-Hunyuan/Hunyuan3D-2/blob/main/LICENSE) before using Hunyuan.

The existing installation on this machine can be used without downloading anything. It holds the portable Python environment and all four checkpoint files:

```powershell
$runtime = "$env:USERPROFILE\Downloads\coding\3dmodelshoe-handoff-under-1GB\3dmodelshoe\work"
```

Add `-RuntimeDir $runtime` to any batch command below to reuse it. The source files and outputs still come from this repository.

## Generate one shoe

The local handoff already has the five JPGs in `work/capture`. On another computer, bring your own copy of the capture ZIP and use `Expand-Archive -LiteralPath 'C:\path\to\5cameratest.zip' -DestinationPath .\work\capture`. For another rack, copy and update the annotation table first.

```powershell
$batch = '.\work\runs\test'
New-Item -ItemType Directory -Path $batch -Force | Out-Null
Copy-Item .\outputs\batch\rack-shoes.csv $batch
.\outputs\batch\run.ps1 -Stage Geometry -BatchDir $batch -Only 11
```

This runs preprocessing, local Mini Turbo shape generation, geometry review, and GLB export. The orange shoe is ID 11. Remove `-Only 11` to queue every annotated shoe. Look in `$batch\models` for the GLBs, `$batch\inventory.csv` for output status, and `$batch\logs` for phase logs.

## Resume the saved rack or add textures

- The saved rack is in `outputs/batch`. Its 30 model previews include 12 embedded textures and 18 geometry-only exports. Five later revisions are in `outputs/rack-refinements`. Open GLBs in Blender using Material Preview.
- To paint a reviewed batch, run `.\setup.ps1 -Weights Paint` if needed. Run `.\outputs\batch\run.ps1 -Stage Paint -BatchDir $batch -Only 11`, then run the same command with `-Stage Export` and no `-Only`. Painting uses the selected geometry and prepared reference crops. It skips flagged shapes unless you pass `-IncludeFlagged`.
- To texture on a separate Windows GPU machine, clone the repo there, run setup with `-Weights Paint`, and transfer the batch folder and any local reference files used by its annotation table. Run Paint and Export there and copy back the GLBs and inventory. Texture quality and VRAM use vary. This cloud workflow has no provider-specific account or upload step.
- For more reconstruction options and camera annotation details, see [the batch README](outputs/batch/README.md). Occluded surfaces and outsole details are inferred where coverage is missing. Geometry is for visualization and has no verified physical scale. The original Paint run stopped partway through the rack.

## Classifier

See [the classifier README](classifier/README.md) for sizing, reviewed labels, optional Ollama analysis, and retraining the small athletic category classifier. Existing catalog results are in `classifier/shoe-catalog.csv` and `classifier/shoe-catalog.json`.

## Push and clone

In GitHub Desktop, select **3d Shoe Model and Classifier**, review the Changes list, commit to your branch, and choose **Push origin**. On another machine, clone the repository and run setup from the clone. The original captures, GLBs, trial images, model weights, and installed packages are ignored. Transfer the local capture and saved outputs separately when needed.
