# Shoe rack classifier

`shoe-catalog.csv` and `shoe-catalog.json` contain one record per rack ID, 01–30. The IDs match the 3D model inventory. The `model_file` column is the GLB path relative to the supplied batch folder. Join by `id` if the selected GLB changes.

## Rack results

The catalog was reviewed against the segmented original camera photos. It records style and observed colors for all 30 shoes, brand from 15 visible marks or wordmarks, six likely brands, and nine unknown brands. Style is a visual assessment. Color names are approximate under the original lighting. The sizing stage generated a relative length estimate for all 30 shoes. The image matcher found one likely product match, #11, a men's HOKA Mach 5 Flame/Dandelion. The other departments and all printed US sizes are unknown for this capture. `automatic-sizing.csv` shows the sizing run without the review CSV.

The included athletic-vs-casual model uses ResNet-18 image features from the exterior views and a lightweight classifier trained on this rack. In a leave-one-shoe-out check against the photo review, it correctly classified 22 of 25 athletic shoes and zero of five casual shoes. The accuracy figures apply to this rack only. Use the photo-reviewed catalog fields for these shoes. `held-out-evaluation.json` contains the per-shoe check, and `category-predictions.csv` contains the fitted model's outputs on this same rack. Positive margins lean athletic. Margins are raw scores.

`vision-sample.csv` contains a local LLaVA trial on #03, #11, and #20. Its brand candidates for #03 and #11 matched the review. It missed the New Balance mark on #20. Its style suggestion was the broad “athletic sneaker” for all three. The `ai_*` fields are visual candidates for review.

## Run on a rack

From the extracted package directory in PowerShell, point `$batch` at the 3D project's prepared `outputs\batch` folder. It contains `rack-shoes.csv`, `references\`, and optionally `inventory.csv`. Install Pillow, NumPy, PyTorch, and torchvision into your Python environment. Product matching runs on CPU and uses the cached ResNet-18 checkpoint, which torchvision downloads on first use if needed. For visual suggestions, start Ollama with the local `llava:latest` model installed. The runner defaults to CPU. `--gpu` allows Ollama to use the GPU.

```powershell
$batch = 'C:\path\to\3dmodelshoe\outputs\batch'
py -m pip install Pillow numpy torch torchvision
ollama pull llava
py classify.py --batch $batch --review rack-photo-review.csv --out results
```

The review CSV belongs to the current capture. Omit `--review` or pass your own review CSV when classifying a different rack. Add `--only 03 11 20` for a quick model run. Add `--review-only` to skip the Ollama exterior prompts. Geometry and product matching still run. Add `--no-product-catalog` to disable the product matcher and its PyTorch dependencies. Output fields are documented by the CSV header. `vision_status` records whether inference ran and whether it produced suggestions. The command reports model errors by shoe and returns a nonzero exit status if a request fails.

## Run the sizing stage

```powershell
py classify.py --batch $batch --sizing-only --out results/sizing
```

This command runs without an Ollama server or a review CSV. The output has three sizing sources:

- The same overhead camera's heel/toe annotations drive relative estimates. More than 5% above or below the full rack median is longer or shorter. A subset run still uses the full rack median. Add `--scale-reference 11=290` only if you have physically measured the exterior heel-to-toe length of #11 as 290 mm. This supplies a same-camera scale for approximate exterior lengths. It does not convert sole length to a printed US size.
- The ResNet-18 matcher compares multiple shoe views to known product images. The bundled reference embeddings cover HOKA Mach 5 Flame/Dandelion only. The model uses 0.78 mean cosine similarity across its two strongest views and, with multiple products, a 0.04 lead over the runner-up. These are matching heuristics and scores are not calibrated probabilities. The CSV includes the candidate, score, decision, and source for accepted matches. General accuracy has not been measured beyond this rack.
- Add `--label-photos tags` with close-up tag photos named by shoe ID, such as `03.jpg`. Ollama reads printed sizes and department and exports supported values with a review status. Human-verified values from `--verified-labels verified-labels.csv` take precedence. Use `verified-labels-template.csv` as the starting point.

Use `--product-catalog my-products.json` to load additional labeled models. Build it from a CSV with columns `product_id,name,department,source,image_path`. Use one row per photo and repeat the same product metadata when adding more angles of that product. Paths are relative to the input CSV unless absolute. Department values are `men`, `women`, `unisex`, and `kids`.

```powershell
py product_match.py --manifest my-product-photos.csv --out my-products.json
```

## Run or retrain the athletic category model

Use a Python environment with compatible torch, torchvision, numpy, and Pillow. Torchvision will use its cached ImageNet ResNet-18 weights if available. Its first run otherwise downloads those weights.

```powershell
py sport_model.py --batch $batch --train-review rack-photo-review.csv --out results/training
py sport_model.py --batch $batch --head results/training/athletic-category-head.json --out results/predictions
```

The trained head is generated locally by the first command. The training mode reports leave-one-shoe-out evaluation and fits the exported head on the full labeled rack. Add verified examples across brands, shoe types, and a second rack before relying on this model for new inventory.


