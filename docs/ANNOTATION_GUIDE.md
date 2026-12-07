# External Real-World Shelf Annotation Guide

This guide defines how to manually label the isolated 20-image external ground-truth subset in `data/external_test_gt/annotations.json` for quantitative evaluation via `shelf.experimental_gt_eval`.

---

## 1. JSON Schema & Coordinate Convention

`data/external_test_gt/annotations.json` uses the following structure:

```json
{
  "schema_version": "1.0",
  "classes": ["Biscuits", "Cereal", "Juice", "Soap", "Noodles", "Tea", "gap"],
  "images": {
    "partially_empty/partial_001.jpg": {
      "image_path": "data/external_test/partially_empty/partial_001.jpg",
      "category": "partially_empty",
      "annotations": [
        {"label": "Juice", "box": [120, 45, 210, 390]},
        {"label": "gap", "box": [950, 1400, 1120, 1780]}
      ]
    }
  }
}
```

- **Box format:** `[x1, y1, x2, y2]` in pixels with `x1 < x2`, `y1 < y2`, and `(0, 0)` at the **top-left** corner.
- **EXIF-upright coordinates:** Always annotate the image in **EXIF-upright orientation** (how Windows Photos, browsers, and `shelf.experimental_gt_eval --visualize-gt` display the photo). Several images (e.g., `empty/empty_001.jpg`, `empty/empty_002.jpg`, `difficult/difficult_001.jpg`) carry EXIF rotation tags; do **not** label un-transposed raw sensor coordinates.

---

## 2. Class Definitions

| Label | Meaning | When to use |
| --- | --- | --- |
| `Biscuits`, `Cereal`, `Juice`, `Soap`, `Noodles`, `Tea` | AZ4C product categories | Use when evaluating **strict 7-class** matching and the visible item clearly corresponds to that product type (e.g., bottled drinks -> `Juice`, cereal/boxed dry goods -> `Cereal`, biscuit/cracker packs -> `Biscuits`, noodle cups/packs -> `Noodles`, tea boxes -> `Tea`, soap/detergent -> `Soap`). |
| `product` *(optional generic label)* | Any retail product facing | Use for real supermarket SKUs that do not fit the 6 synthetic AZ4C brands (e.g., bread loaves, meat trays, canned goods, sauces). Evaluated cleanly under the **Product vs. Gap** (`product_vs_gap`) mode alongside strict 7-class metrics. |
| `gap` | One empty shelf facing | An unstocked slot on a shelf where at least one product facing is missing. |

---

## 3. Labeling Rules by Scenario

### A. Product Regions
1. Draw one tight box around each **front-most visible product facing** (or clearly separable multi-pack unit such as a shrink-wrapped 6-pack).
2. Exclude the shelf price rail below the item and empty air above the item.
3. For **stacked identical items** (e.g., stacked noodle bowls in `stocked_001.jpg`), label each front facing individually if clearly separable, or the front-most visible stack column consistently across the bay.
4. For **partially occluded items**, bound only the visible facing (if `>= 30%` visible); skip tiny background slivers deeper in the aisle that cannot be visually resolved.

### B. Empty Shelf Gaps (`gap`)
1. Label a `gap` **only inside an actual shelf bay** between the shelf floor/rail and the shelf above (never on ceilings, floors, walls, or aisle signs).
2. Split **wide continuous empty stretches** into individual nominal-facing slots matching the spacing of neighboring products on the same shelf (or approximate pack width on completely bare shelves like `empty/empty_001.jpg`).
3. Do **not** label:
   - Perforated grey pegboard back-walls as products.
   - Metallic wire shelf lips or plastic lane dividers as products or gaps.
   - White paper store notices / "out of stock" signs (`empty/empty_025.jpg`, `difficult/difficult_003.jpg`) as `gap` boxes unless they sit directly in front of an unmistakably empty slot—if a sign covers products behind a glass door, do not mark it as `gap`.

### C. Partially Empty Regions
1. Annotate **both** all visible stocked product facings and all missing facing slots (`gap`) on the same shelf bay (`partially_empty/partial_001.jpg`, `partial_002.jpg`).
2. Keep boxes aligned to the shelf's local height; do not extend a `gap` box across multiple vertical shelf rows.

### D. Difficult or Ambiguous Cases
1. **Perspective / angled aisles (`stocked_001.jpg`, `difficult_004.jpg`):** Annotate clearly visible foreground and mid-ground bays; stop labeling deep-background vanishing-point clutter where individual facings are `< 15 px` wide.
2. **Glass cooler reflections / glare (`difficult_002.jpg`, `difficult_003.jpg`):** Label the physical products/gaps behind the glass, ignoring specular reflections.
3. **Non-shelf or outlier images in template (`partially_empty/partial_003.jpg` antique diorama, `difficult/difficult_001.jpg` floor view):**
   - If an image shows no real retail shelf facings (`partial_003.jpg`), leave `"annotations": []` (or skip it in a filtered evaluation file) rather than inventing synthetic boxes.
   - For `difficult_001.jpg`, label only the genuine partial shelf edge visible in the corner if resolvable; do **not** label floor tiles or floor decals.

---

## 4. Verification & Evaluation Workflow

After adding annotations to `data/external_test_gt/annotations.json`:

```powershell
# 1. Generate the grouped visual annotation gallery (HTML + category contact sheets)
python -m shelf.annotate_gt --gallery

# 2. Launch the interactive EXIF-upright bounding-box annotator in your browser
python -m shelf.annotate_gt --serve

# 3. Render EXIF-upright preview images with your saved GT boxes for visual inspection
python -m shelf.experimental_gt_eval --gt data/external_test_gt/annotations.json --visualize-gt

# 4. Evaluate and compare Baseline vs. Experimental against identical ground truth
python -m shelf.experimental_gt_eval --gt data/external_test_gt/annotations.json --compare
```

- Preview images are saved to `output/external_test_gt/gt_preview/`.
- Comparison tables and triplet visuals (`GT | Baseline | Experimental`) are saved to `output/external_test_gt/`.
- If `annotations.json` contains `0` boxes, `shelf.experimental_gt_eval` refuses to compute `Precision`, `Recall`, `F1-score`, or `mAP@0.5` (`status: "unlabelled_no_ground_truth"`).
