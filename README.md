# L3 Vertebra Localization in 3D CT Volumes

**Yonatan Jenudi, MD | Data Scientist** — March 2026

This document describes two independent approaches for identifying the Z-axis position of the **L3 vertebra** within a 3D CT volume loaded from DICOM. Both architectures produce the same output — a single integer `l3_z`, the axial slice index of L3 in the original volume — but take fundamentally different paths to get there.

| | Architecture 1 | Architecture 2 |
|-|---------------|---------------|
| **Method** | Classical image processing | Deep-learning segmentation (nnU-Net) |
| **Labels required** | None | Yes — voxel-level vertebral annotations |
| **Compute** | Seconds (CPU) | ~1 min / fold · ~5 min with 5-fold ensemble (GPU) |


⚠️ Note: This repository focuses on the algorithmic design.  
Prototype code used for experimentation is not included because the assignment
emphasizes architecture and methodology rather than implementation.

---

# Architecture 1 — Anatomical Localization of L3 in a 3D DICOM Volume

This architecture uses classical image processing and the bilateral symmetry of the skeleton to navigate from a known landmark (the coccyx) up through the sacrum to L3 — purely from voxel intensities, with no machine learning or labeled data.

---

### Input

The input is a 3D medical image loaded with dicom, shape `(X, Y, Z)`:

| Axis | Direction | Anatomical plane |
|------|-----------|-----------------|
| X | right → left | Sagittal |
| Y | anterior → posterior | Coronal |
| Z | inferior → superior | Axial |

Only voxel intensities are used — no spatial registration or atlas metadata. Standard DICOM rescale fields (`RescaleSlope`, `RescaleIntercept`) are used solely for HU conversion.

![Anatomical planes](images/planes.PNG)

### HU Conversion

**Pixel values are converted to Hounsfield Units (HU) using `RescaleSlope` and `RescaleIntercept`; outliers below `-1024` HU are floored.**

Raw DICOM pixel values are scanner-dependent integers that have no universal physical meaning. Applying the linear transform:

```
HU = pixel_value × RescaleSlope + RescaleIntercept
```

maps them to the standardised HU scale, where tissue types always occupy the same fixed ranges regardless of scanner or protocol:

| Tissue | HU range |
|--------|----------|
| Air | −1000 |
| Fat | −120 to −90 |
| Soft tissue | +20 to +80 |
| Bone (cortical) | +400 to +3000 |

Without this conversion, a pixel value of e.g. `3000` means something different on every scanner — making any threshold meaningless across patients or sites. After conversion, a threshold like `> 400 HU` reliably selects bone on any CT.

Values below `−1024 HU` are physically impossible (denser than vacuum) and represent scanner artefacts, padding, or out-of-FOV background. Flooring them to `−1024` prevents these outliers from skewing percentile calculations and ensures the bottom of the intensity distribution is anchored to a known value (air).

### Bone Mask

```python
thr = np.percentile(img_d, 99)
data = img_d > thr
```

The top 1% of intensity values correspond to bone — the densest tissue in CT. Thresholding at the 99th percentile produces a binary 3D mask where `True` = bone. All subsequent processing operates on this mask only.

![Bone mask](images/bone_mask.PNG)

### Finding the Sagittal Midline

A 2D slice is extracted at the **50th percentile of the Y axis**, giving the central **coronal plane** — a frontal cross-section where the skeleton appears arranged symmetrically around the body's midline.

`overlap_scan_vertical_flip` exploits this bilateral symmetry by sweeping candidate cut rows `i` along the X axis (within the 25th–75th percentile range to avoid edge noise). In the 2D coronal slice, rows map to the X axis (right → left), so each cut `i` splits the image into a **top** half (`mask[:i, :]`, right side of patient) and a **bottom** half (`mask[i:, :]`, left side of patient). For each candidate `i`:
1. The top half is **vertically flipped** (rows reversed)
2. The flipped top is overlaid on the bottom and the number of coinciding bone pixels is counted

The cut row with maximum overlap is where the right and left halves of the skeleton match best — the **sagittal midline**. `argmax_overlap` returns that best X index.

#### Illustration

The algorithm runs this comparison for **every candidate row between the 25th and 75th percentile** of the X axis. The grid below shows the process at a handful of sampled percentiles to make it readable:

![Vertical flip illustration](images/illustrate_vertical_flip.PNG)

Each row corresponds to one candidate cut position. The columns show:

| Column | Content |
|--------|---------|
| **Original** | The full coronal bone mask |
| **Cut location** | The same image with the candidate cut row highlighted in red |
| **Upper part** | The top half of the mask (`mask[:i, :]`) |
| **Lower (flipped)** | The bottom half flipped vertically (`mask[i:, :][::-1]`) |
| **Overlay** | The flipped bottom overlaid on the lower portion of the top half — **gray** = bone only in top, **blue** = bone only in flipped bottom, **green** = bone in both (the counted overlap) |

The number on the right of each row is the **overlap pixel count** for that cut position — exactly the value the algorithm records. The last row (highlighted in gold) is the **winner**: the cut position with the highest overlap count across the full 25th–75th percentile sweep. This is the row that `argmax_overlap` returns as the sagittal midline.

### Isolating the Central Band (`zero_outside_x_band`)

With the midline known, a band of ±10% of the total X extent is kept around it. All voxels outside `[midline − 0.1·X,  midline + 0.1·X]` are set to zero. This discards the limbs, shoulder girdle, and other lateral structures, focusing the volume on the narrow central column where the **vertebrae** lie.

#### Illustration

![Band isolation](images/illustrate_band_isolation.PNG)

Each row is a different Y slice sampled around the central coronal plane (`y_mid ± offset`). The columns show:

| Column | Content |
|--------|---------|
| **Before (band overlay)** | The full X-Z slice; the region to be zeroed is tinted red, the midline is the gold line, and the band boundaries are white dashed lines |
| **Band (zoomed)** | Only the kept band `mask[x_left:x_right, :, :]` cropped out |
| **After** | The same X-Z slice after zeroing — only the central column survives |
| **Axial (Z view)** | Top-down view (`mask[:, :, z_mid]`) after zeroing, showing the band as a narrow vertical strip; the cyan dotted line marks the Y slice shown in that row |

### Extracting the Sagittal Working Slice

With the cleaned 3D mask in hand, a single 2D slice is extracted at `X = best_i` — the sagittal midline found earlier:

```python
sag = vol_biggest[best_i, :, :]
```

This is the **optimal sagittal plane**: it sits exactly on the axis of bilateral symmetry, so it captures the vertebral column head-on rather than at an oblique angle. The result is a clean 2D binary image (Y × Z) where the vertebrae appear as a connected chain of bright structures running from bottom (inferior) to top (superior).

All downstream steps — seed detection, ray casting — operate on this single slice.

![Sagittal working slice](images/best_sag.PNG)

### Keeping the Dominant Bony Structure (`keep_largest_island_3d`)

Even within the central band, the mask still contains disconnected fragments — partial rib arcs, noise voxels, small isolated bone chips. The image below shows the band-isolated mask before the cleanup step:

![Before keep largest island](images/sag_before.PNG)

A full 3D connected-component analysis is run using 26-connectivity (faces + edges + corners) via `scipy.ndimage.label`. All components except the **largest** are zeroed out. The largest connected component is the vertebral column — the only structure in this narrow central band that forms one continuous chain from top to bottom. Everything else (isolated fragments, partial rib ends) is discarded.

![After keep largest island](images/sag_after.PNG)

### Finding the Seed Point (`first_white_pixel`)

With a clean binary sagittal slice in hand, the next task is to place a **seed point** at the top of the vertebral column — the entry point for the ray that will trace the spine's orientation.

`first_white_pixel` scans the 2D slice and returns the coordinates of the **leftmost bone pixel**, breaking ties by taking the topmost one. On the sagittal slice the column axis maps to Z (inferior → superior), so the leftmost column is the most inferior point of the vertebral column — the **coccyx** (tailbone). This is the intended seed: by anchoring the ray at the coccyx we always start from a known, consistent anatomical landmark at the base of the spine.

```python
seed_xy = first_white_pixel(sag)   # returns (x, y) in image coordinates
```

![Coccyx seed point](images/coccyx.PNG)

### Determining Spine Orientation (`best_downward_ray`)

From the seed point, a ray is swept through all downward angles (0° – 90° in 1° steps) using `sample_line_points`. Each ray is a straight line of sampled pixel coordinates at a given angle:

```python
xi, yi = sample_line_points(x0, y0, angle_deg, length)
```

`count_hits` then counts how many of those coordinates land on a white (bone) pixel. `best_downward_ray` collects the hit count for every angle and returns the one with the **maximum hits** — the direction in which the ray travels the longest distance through continuous bone.

Intuitively, the winning ray follows the **densest continuous flow of white pixels** emanating from the coccyx. Because the sacrum forms a broad, dense triangular block of bone directly above the coccyx, the ray that aligns with the sacrum accumulates far more hits than any oblique alternative. The result is a direction vector that runs from the coccyx upward through the sacrum and points straight toward the **L5 vertebra** — the lowest lumbar vertebra and the natural entry point for tracing the rest of the spine.

This is the **orientation of the vertebral column**: the angle at which the spine runs on the sagittal plane. It is stored as `ray_angle` in the pipeline result and used for all subsequent downstream processing.

#### Ray length

The ray needs to be long enough to reach from the coccyx through the sacrum to L5, but not so long that it overshoots into unrelated structures. The length is set adaptively by finding the **row with the most bone pixels** in the sagittal slice and taking a fixed fraction of that count:

```
row_sums  = number of bone pixels at each Y position (summed across Z)
ray_length = max(row_sums) × factor
```

The densest row sits at the anterior-posterior depth where bone is spread across the most Z levels — typically right through the vertebral bodies. Its pixel count is therefore a natural scale for how large the bony structures are in this particular scan and resolution. Multiplying by a factor (e.g. 0.5) converts that density measure into a ray length that is proportional to the actual size of the spine, adapting automatically to different CT resolutions and patient sizes without any hardcoded pixel value.

#### Illustration

`illustrate_ray_sweep` visualises this search across a handful of sampled angles **plus the winner**. The full internal sweep still runs every integer degree from 0° to 90°; only a representative subset is shown in the grid to keep it readable.

![Ray sweep illustration](images/illustrate_ray_sweep.PNG)

Each row corresponds to one candidate angle. The columns show:

| Column | Content |
|--------|---------|
| **Ray on image** | The sagittal bone mask with a **crosshair** centred on the seed point (marking its exact X and Y position), the seed dot, and the candidate ray drawn at the given angle |
| **Hit map** | The same image colour-coded: **white** = bone not on the ray, **green** = bone pixel the ray passes through (counted hit), **red** = non-bone pixel the ray passes through (miss) |

The number to the right of each row is the **hit count** for that angle. The last row (highlighted in gold) is the **winner**: the angle returned by `best_downward_ray` as the spine orientation.

### Locating L5 and L3 (`plot_crosshair_and_ray`)

Once the best ray is found, `plot_crosshair_and_ray` produces a three-panel summary that confirms the detected vertebral levels:

![Crosshair ray and axial slices](images/l3_example1.PNG)

| Panel | Content |
|-------|---------|
| **Sagittal** | The bone mask with the seed crosshair, the winning ray, a dashed **blue** vertical line at the ray tip (L5 column position), and a dashed **orange** vertical line at the estimated L3 column position |
| **L5 axial** | Axial slice from the original CT volume at the Z level of the ray tip — shows the anatomy at L5 |
| **L3 axial** | Axial slice at the estimated L3 Z level, found by scanning the bone density profile forward from L5 and picking the third vertebral peak (peaks: L5 → L4 → L3) |

The L3 Z index is estimated by `best_downward_ray` directly: it builds a 1-D bone density profile along the Z axis from the ray tip, finds peaks (vertebral bodies separated by dark disc spaces), and returns the third peak as `l3_z`.

**The key output of this entire pipeline stage is a single integer — `l3_z` — the Z-axis index in the original CT volume where L3 is located.** This index is what all downstream processing uses to anchor further analysis to the correct vertebral level.

#### More examples

![Example 2](images/l3_example2.PNG)

![Example 3](images/l3_example3.PNG)

![Example 4](images/l3_example4.PNG)

---

### Evaluation

This architecture operates in a **label-free setting** — no ground-truth vertebral annotations were available during development, so standard supervised metrics (e.g. mean absolute error in slices) cannot be computed directly.

The evaluation strategy is therefore **visual inspection at scale**: run the pipeline on 100 representative DICOM scans and review the three-panel output for each case. For every case a human reviewer answers one question: does the L3 axial slice show anatomy consistent with the L3 vertebral level? This binary judgement (correct / incorrect) is fast to apply because the axial view makes the vertebral level immediately recognisable — L3 sits at the level of the kidneys and shows a characteristic cross-section of the lumbar vertebral body.

From the 100 reviewed cases an **accuracy score** can be derived:

```
accuracy = number of cases where L3 was correctly located / 100
```

A result of **≥ 90 %** is considered acceptable for this anatomical localisation task — meaning the pipeline places the axial slice within the correct vertebral level on at least 9 out of 10 scans. Cases that fail can be inspected to identify systematic failure modes (e.g. unusual patient positioning, incomplete FOV, severe scoliosis) and guide targeted improvements.

#### Inter-rater agreement

To ensure the visual review is objective and not dependent on a single reviewer's judgement, two reviewers independently label the same 100 outputs as correct or incorrect. **Cohen's kappa** is then computed to measure agreement beyond chance. A kappa of ≥ 0.80 indicates strong agreement and confirms that the pass/fail criterion is well-defined and reproducible. If kappa is low, the definition of "correct" needs to be tightened (e.g. specifying an acceptable slice tolerance) before the accuracy score can be trusted.

#### Cross-patient consistency (repeat scans)

For patients who have more than one CT scan in the dataset (different dates or acquisition protocols), the pipeline is run on each scan independently and the resulting `l3_z` values are compared after normalising for differences in Z spacing (converting slice index to millimetres). A stable algorithm should return the same anatomical level regardless of scanner or protocol. High variance on the same patient is a sign of algorithmic instability rather than true anatomical change, and flags cases where the pipeline is sensitive to image acquisition parameters rather than actual anatomy.

---

# Architecture 2 — Deep-Learning Vertebral Segmentation for L3 Localization in 3D CT Volumes

This approach treats L3 localisation as a **multi-class 3D semantic segmentation** problem: a neural network labels every voxel as one of the five lumbar vertebrae (L1–L5) or background. The L3 slice index is then read from the centroid of the predicted L3 mask.

**This is a supervised approach — it requires a training set of CT volumes with voxel-level vertebral annotations (L1–L5 labels per voxel).** Without annotated data the model cannot be trained.

The architecture follows the **nnU-Net** framework (Isensee et al., 2021), which auto-configures preprocessing, architecture, and training hyperparameters from dataset properties. It has achieved state-of-the-art results on over 23 medical segmentation benchmarks, including spine tasks like VerSe.

---

### Input & Output Definitions

#### Input

The input is a **3D CT volume** loaded from a DICOM series, identical to Architecture 1. After loading and preprocessing, the volume is a single-channel 3D tensor:

```
X ∈ ℝ^(1 × D × H × W)
```

where `W` is the left–right axis (X), `H` is the anterior–posterior axis (Y), and `D` is the inferior–superior axis (Z) — matching the `(X, Y, Z)` convention used in Architecture 1. The volume is resampled to isotropic voxel spacing and cropped to a spine-centred region of interest (ROI) before entering the network.

#### Output

The model produces a **multi-class voxel-wise segmentation map**:

```
Ŷ ∈ {0, 1, 2, 3, 4, 5}^(D × H × W)
```

where each class label corresponds to:

| Class | Label | Anatomical Structure |
|-------|-------|---------------------|
| 0 | Background | All non-vertebral tissue |
| 1 | L1 | First lumbar vertebra |
| 2 | L2 | Second lumbar vertebra |
| **3** | **L3** | **Third lumbar vertebra (target)** |
| 4 | L4 | Fourth lumbar vertebra |
| 5 | L5 | Fifth lumbar vertebra |

The **final output** is a single integer — **`l3_z`** — the Z-axis index in the original DICOM volume corresponding to the mid-axial slice of L3, computed as:

```python
l3_z = round( np.mean( np.where(Ŷ == 3)[2] ) )  # mean Z of all L3 voxels
```

---

### Preprocessing Pipeline

Raw DICOM data is preprocessed before feeding a 3D convolutional network. The pipeline is **deterministic and fully automatic** — no manual intervention required.

| Step | | Details |
|------|---|---------|
| **Load DICOM Series** | → | pydicom / SimpleITK |
| **HU Conversion** | → | slope × pixel + intercept |
| **Isotropic Resampling** | → | 1.5 × 1.5 × 1.5 mm voxels |
| **Spine ROI Crop** | → | sagittal midline (bilateral symmetry) ± 80 mm |
| **Intensity Clipping + Z-score** | ✓ | clip [−100, 1500], then normalise |

#### Step 1 — DICOM Loading

The 3D volume is assembled from a folder of `.dcm` files using SimpleITK or pydicom. Slices are sorted by `ImagePositionPatient[2]` (the Z coordinate) to guarantee correct anatomical ordering. The result is a 3D NumPy array with shape `(X, Y, Z)` and metadata containing pixel spacing and slice thickness.

#### Step 2 — HU Conversion

Pixel values are converted to Hounsfield Units using the standard linear transform:

```
HU = pixel_value × RescaleSlope + RescaleIntercept
```

This ensures tissue densities are consistent across scanners and protocols. Values below `−1024 HU` are floored to remove scanner artefacts.

#### Step 3 — Isotropic Resampling

CT volumes have anisotropic voxel spacing (e.g. `0.7 × 0.7 × 3.0 mm`). The volume is resampled to **1.5 × 1.5 × 1.5 mm** using trilinear interpolation (nearest-neighbour for label masks during training). The 1.5 mm target balances resolution against GPU memory — a typical abdominal CT at this spacing fits within `128 × 128 × 96` voxels after cropping.

#### Step 4 — Spine ROI Cropping

The sagittal midline is found using the same bilateral-symmetry approach as Architecture 1: a coronal slice is extracted at the 50th Y percentile, and a vertical-flip overlap scan sweeps candidate cut rows to find the X position where the left and right halves of the skeleton match best. A band of ±10% of the X extent is kept around this midline — discarding the limbs and shoulder girdle — and the volume is then cropped to a **192 × 192 × 144 mm** box centred on the midline (128 × 128 × 96 voxels at 1.5 mm spacing). The 144 mm Z extent is necessary to cover the full L1–L5 span (~120–160 mm in adults). This cuts input size by roughly 80%, reducing GPU memory use and focusing the network on the spinal column.

#### Step 5 — Intensity Clipping & Z-Score Normalisation

HU values are clipped to **[−100, 1500]**, covering fat (−100) through cortical bone (~1500) while discarding air and metal artefacts. Per-volume **z-score normalisation** (subtract mean, divide by standard deviation) is then applied to standardise inputs across patients and scanners, following the nnU-Net convention.

---

### Model Architecture

The segmentation model is a **3D nnU-Net** — a fully convolutional encoder-decoder with skip connections, operating directly on 3D volumetric patches. The nnU-Net framework was chosen for two reasons:

1. **Automatic configuration** — it reads the dataset fingerprint (median volume shape, spacing, intensity statistics) and sets the patch size, batch size, network depth, and feature channels to fit available GPU memory.
2. **3D spatial context** — unlike 2D slice-wise models, the 3D architecture captures the vertical stacking pattern of vertebrae. This matters for distinguishing L3 from L2 and L4, which look nearly identical in cross-section.

![3D nnU-Net architecture](images/nnunet_architecture_v2.png)

#### Encoder Path

The encoder has 4 resolution stages. Each stage contains two 3D convolutional blocks (`3 × 3 × 3` kernel, instance normalisation, LeakyReLU) followed by strided convolution (stride 2) for downsampling. Feature channels double at each stage: `32 → 64 → 128 → 256`. Instance normalisation is used instead of batch normalisation because small batch sizes (typically 2) make batch statistics unreliable.

#### Bottleneck

At the lowest resolution (`8 × 8 × 6` voxels), the bottleneck uses 512 channels and captures the most abstract features — including the vertebra's position within the full spine.

#### Decoder Path

The decoder mirrors the encoder, using transposed 3D convolutions for upsampling. At each stage, the upsampled features are concatenated with encoder features via **skip connections**, preserving fine-grained spatial detail (vertebral edges, disc boundaries). Feature channels decrease: `256 → 128 → 64 → 32`.

#### Output Head & Deep Supervision

The final layer is a `1 × 1 × 1` convolution to 6 channels (background + 5 lumbar vertebrae), followed by softmax. **Deep supervision** adds auxiliary output heads at each decoder stage. During training, all outputs contribute to the loss with exponentially decaying weights for lower-resolution outputs, which speeds up convergence. At inference, only the full-resolution output is used.

#### Architecture Summary

| Stage | Resolution | Channels | Operation |
|-------|-----------|----------|-----------|
| Encoder 1 | 128 × 128 × 96 | 32 | 2× (Conv3D + IN + LeakyReLU) |
| Encoder 2 | 64 × 64 × 48 | 64 | Stride-2 Conv + 2× ConvBlock |
| Encoder 3 | 32 × 32 × 24 | 128 | Stride-2 Conv + 2× ConvBlock |
| Encoder 4 | 16 × 16 × 12 | 256 | Stride-2 Conv + 2× ConvBlock |
| **Bottleneck** | **8 × 8 × 6** | **512** | **2× ConvBlock** |
| Decoder 4 | 16 × 16 × 12 | 256 | TransConv + Skip + 2× ConvBlock |
| Decoder 3 | 32 × 32 × 24 | 128 | TransConv + Skip + 2× ConvBlock |
| Decoder 2 | 64 × 64 × 48 | 64 | TransConv + Skip + 2× ConvBlock |
| Decoder 1 | 128 × 128 × 96 | 32 | TransConv + Skip + 2× ConvBlock |
| Output | 128 × 128 × 96 | 6 | 1×1×1 Conv + Softmax |

*IN = Instance Normalisation. TransConv = Transposed 3D Convolution.*

---

### Training Strategy

#### Dataset & Annotations

Training requires approximately **100–200 3D CT volumes** with **voxel-level vertebral labels** for all five lumbar levels (L1–L5). Each voxel in the volume must be assigned one of six classes (background + L1–L5).

#### Loss Function

The training loss is a **combination of Dice loss and cross-entropy**, following the nnU-Net convention:

```
L = L_Dice + L_CE
```

The Dice component handles the severe class imbalance (background is ~92% of voxels; each vertebra is ~1.6%). Cross-entropy provides stable per-voxel gradients. Outputs from earlier decoder stages contribute less to the total loss — the deeper the stage, the smaller its weight.

#### Data Augmentation

On-the-fly augmentation is important for a small medical dataset:

| Augmentation | Probability | Parameters / Notes |
|-------------|------------|-------------------|
| Random rotation | 0.2 | ±15° around each axis |
| Random scaling | 0.2 | Scale factor [0.85, 1.25] |
| Gaussian noise | 0.15 | σ ∈ [0, 0.1] |
| Gaussian blur | 0.2 | σ ∈ [0.5, 1.5] |
| Brightness + contrast | 0.15 | Multiplicative: [0.7, 1.3] |
| Mirror (all 3 axes) | 0.5 | Exploits bilateral spine symmetry |
| Elastic deformation | 0.3 | α=900, σ=12 (nnU-Net default) |
| Gamma correction | 0.15 | γ ∈ [0.7, 1.5] |

#### Patch-Based Training

The full volume cannot fit on a single GPU, so the nnU-Net trains on **random patches** of size `128 × 128 × 96` voxels. Foreground oversampling ensures at least 33% of patches contain a vertebral voxel near the patch centre, preventing the network from seeing mostly empty background.

![Expected training convergence](images/training_curves_v2.png)

#### 5-Fold Cross-Validation

Training uses **5-fold cross-validation** with patient-level splits. At inference, predictions from all 5 folds are ensembled by averaging softmax probabilities, which improves robustness and reduces variance.

---

### Workflow Steps

The complete workflow from raw DICOM input to the final L3 slice index:

| Stage | | Details |
|-------|---|---------|
| **3D DICOM Volume** | → | Raw `.dcm` files — full body or abdomen CT |
| **Preprocessing** | → | HU conversion · isotropic resampling · spine-region crop |
| **3D nnU-Net Segmentation** | → | Multi-class 3D semantic segmentation (L1–L5 + background) |
| **Post-Processing** | → | Connected-component filtering · anatomical ordering check |
| **L3 Centroid → Slice Index** | ✓ | Centroid of L3 label mapped back to Z-index in original volume |

**Step 1 — Load DICOM series.** Read all `.dcm` files from the input folder, sort by slice position, assemble into a 3D array `(X, Y, Z)` with spatial metadata (pixel spacing, slice thickness, image orientation).

**Step 2 — HU conversion.** Apply the linear rescale transform to convert raw pixel values to Hounsfield Units. Floor values below −1024.

**Step 3 — Isotropic resampling.** Resample the volume to `1.5 × 1.5 × 1.5 mm` voxels using trilinear interpolation. Record the original-to-resampled coordinate mapping for later back-projection.

**Step 4 — Spine ROI crop.** Find the sagittal midline using bilateral symmetry (same method as Architecture 1): extract a coronal slice, sweep candidate cut rows with a vertical-flip overlap scan, and take the X position with the highest left–right overlap. Keep a ±10% X band around this midline, then crop a `128 × 128 × 96`-voxel box centred on it. Store the crop offset for back-projection.

**Step 5 — Intensity normalisation.** Clip HU to `[−100, 1500]`, then z-score normalise. Clipping removes air and metal artefacts at the extremes while keeping the diagnostically relevant range from fat (−100) to cortical bone (~1500). Z-score normalisation then centres the intensity distribution around zero, ensuring the network receives consistent input scale regardless of scanner or protocol differences between patients.

**Step 6 — Sliding-window inference.** Run the trained 3D nnU-Net with a sliding window at 50% overlap and Gaussian importance weighting (centre voxels weighted higher than border voxels). If 5-fold ensembling is used, average softmax outputs across all folds.

**Step 7 — Argmax.** Convert the 6-channel softmax output to a single-channel label map by taking the argmax at each voxel.

**Step 8 — Connected-component filtering.** For each vertebral class (1–5), run 3D connected-component analysis (26-connectivity). Keep only the largest component per class. Remove any component smaller than 500 voxels (noise).

**Step 9 — Anatomical ordering verification.** Check that the centroids of classes 1–5 are ordered correctly along the Z axis (L1 most superior, L5 most inferior). If not, flag the case for manual review.

**Step 10 — L3 centroid extraction.** Extract all voxels where the label map equals 3 (L3). Compute the centroid along the Z axis. Map this Z coordinate back through the crop offset and resampling transform to get the slice index in the **original DICOM volume**. This is the final output: **`l3_z`**.

---

### Evaluation

Unlike Architecture 1 (which operates in a label-free setting), this segmentation-based approach can be evaluated quantitatively when ground-truth vertebral labels are available.

#### Segmentation Metrics (on labeled data)

For each vertebral class, standard segmentation metrics are computed:

- **Dice Similarity Coefficient (DSC)** measures volumetric overlap between predicted and ground-truth masks. A per-class Dice above 0.85 is expected for lumbar vertebrae given the strong contrast of bone on CT.

#### Localization Accuracy

The primary metric for the downstream task is **Mean Absolute Error (MAE)** between the predicted L3 slice index and the ground-truth L3 mid-slice, measured in millimetres:

```
MAE = (1/N) × Σ |predicted_z_mm − gt_z_mm|
```

#### Clinical Acceptability (visual review)

As in Architecture 1, visual inspection of the selected L3 axial slice is the final clinical check. 100 cases are reviewed by two independent readers, each judging whether the anatomy shown is consistent with the L3 level. Cohen's kappa quantifies inter-rater agreement (target: κ ≥ 0.80). An accuracy of **≥ 90%** is the acceptance threshold.

#### Cross-patient consistency (repeat scans)

For patients with more than one scan in the dataset, the pipeline is run independently on each and the resulting `l3_z` values are compared after normalising for Z spacing (converting slice index to millimetres). High variance on the same patient signals sensitivity to acquisition parameters rather than true anatomical change — particularly relevant here since scanner protocol shifts could affect the learned intensity distribution.

---

## Comparison

The two architectures take different approaches — rule-based vs. data-driven — and their strengths suit different deployment scenarios.

| Dimension | Architecture 1 (Classical) | Architecture 2 (nnU-Net Segmentation) |
|-----------|---------------------------|--------------------------------------|
| **Approach** | Rule-based image processing | Supervised 3D semantic segmentation |
| **Training data required** | None | ~100–200 annotated CT volumes |
| **Anchor strategy** | Bottom-up: coccyx → sacrum → L5 → L3 | Direct multi-class vertebral labelling |
| **Spatial context** | 2D sagittal slice | Full 3D volume |
| **Robustness to anatomy variants** | Relies on bilateral symmetry + coccyx visibility | Learns from data; handles variants seen in training |
| **Compute at inference** | Seconds (CPU) | ~1 min / fold · ~5 min with ensemble (GPU) |
| **Failure modes** | Scoliosis, missing coccyx, asymmetric patients | Transitional vertebrae, metal artefacts, out-of-distribution |
| **Interpretability** | High — every step is visualisable | Lower — requires activation maps for insight |
| **Expected accuracy** | ~90% (visual review) | ~95%+ (with sufficient training data) |

In production, the two approaches can be combined as a **hybrid pipeline**: Architecture 2 (nnU-Net) is the primary method, while Architecture 1 (classical) acts as a fast, label-free fallback for cases where the deep-learning model produces low-confidence predictions (e.g. maximum softmax probability below 0.7). This gives both accuracy and resilience.
