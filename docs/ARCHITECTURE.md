# Architecture

Diagrams in `docs/figures/` are produced by `tumorsagenet diagram`, which
builds each model and records tensor shapes during a forward pass. Every shape
below was recorded that way (`docs/figures/SHAPES.md`), not typed in.

Each design choice is tagged:
**[paper]** stated in the article · **[assumption]** reproduction assumption ·
**[extension]** added here, not in the article.

## 1. Custom CNN (`custom_cnn`)

![Custom CNN layer outputs](figures/custom_cnn_architecture.svg)

| Stage | Setting | Tag |
|---|---|---|
| Input | 224 x 224 x 3 | [paper] |
| Three conv stages | 3 x 3 convolution, ReLU, 2 x 2 max pooling; 32 / 64 / 128 filters | [paper] stages and kernel; widths [assumption] |
| Batch normalisation | after each convolution | [paper] (p17 lists batch normalisation) |
| Head | global average pooling -> dense 256 -> dropout 0.5 -> 8-way linear | dropout [paper]; pooling and width [assumption] |
| Loss | categorical cross-entropy | [paper] |

## 2. Hybrid (`hybrid`)

![Hybrid architecture with recorded shapes](figures/hybrid_architecture.svg)

| Stage | Recorded shape (batch 1) | Notes |
|---|---|---|
| Input | 3 x 528 x 528 | [paper] |
| EfficientNet-B7 features (torchvision, ImageNet) | 2560 x **17 x 17** | the article says "approximately 16 x 16 x 2560"; torchvision's stride-32 network gives ceil(528/32) = 17 |
| Grid alignment | 2560 x 16 x 16 | adaptive average pooling to the article's 16 x 16 grid [assumption]; set `align: none` to refuse instead |
| Patch merging | 8 x 8 x 256 | concatenate each 2 x 2 neighbourhood (4 x 2560), LayerNorm, linear to 256 [paper] operation, 256 [assumption] |
| W-MSA block | 8 x 8 x 256 | four 4 x 4 windows of 16 tokens, 8 heads, relative position bias, MLP ratio 4 [paper] windows; heads/MLP [assumption] |
| SW-MSA block | 8 x 8 x 256 | cyclic shift by 2, Swin region mask (-100 on cross-region pairs), reverse shift [paper] |
| Token sequence | 64 x 256 | row-major order over the 8 x 8 grid |
| LSTM | 64 x 128 | one layer, hidden 128 [assumption] |
| Readout | 128 | last time step [assumption]; `readout: mean` available |
| Classifier | 8 | dropout 0.5, linear |

### What the LSTM does here

The article describes the LSTM as capturing "temporal" dependencies. A single
image has no time axis. In this implementation the LSTM reads the 64 spatial
tokens in row-major order, so it models dependencies along a **fixed spatial
scan**, not over time. The scan order is a modelling choice the article does not
specify; it is recorded in `HybridNet.forward_features` and can be ablated with
`readout: mean` or `mode: attention_no_lstm`.

### Ablation modes

`HybridNet(mode=...)`:

| Mode | Path |
|---|---|
| `backbone_only` | B7 -> global average pool -> linear |
| `attention_no_lstm` | B7 -> align -> merge -> W-MSA -> SW-MSA -> token mean -> linear |
| `lstm_no_attention` | B7 -> align -> merge -> LSTM -> linear [extension] |
| `full` | B7 -> align -> merge -> W-MSA -> SW-MSA -> LSTM -> linear |

`use_wmsa` / `use_swmsa` switch each attention block independently [extension].

## 3. Baselines

| ID | Model | Input | Head | Weights |
|---|---|---|---|---|
| `knn3`, `knn10` | k-nearest neighbours on standardised colour histograms (32 bins per channel + channel mean/std) | 128 px | majority vote | none |
| `alexnet` | torchvision AlexNet | 224 | last linear replaced | `AlexNet_Weights.IMAGENET1K_V1` |
| `vgg16` | torchvision VGG16 | 224 | last linear replaced | `VGG16_Weights.IMAGENET1K_V1` |
| `vgg19` | torchvision VGG19 | 224 | last linear replaced | `VGG19_Weights.IMAGENET1K_V1` |
| `efficientnet_b7` | torchvision EfficientNet-B7 | 528 | last linear replaced | `EfficientNet_B7_Weights.IMAGENET1K_V1` |
| `resnet50` | torchvision ResNet50 (supplemental: mentioned only in prose on p18) | 224 | fc replaced | `ResNet50_Weights.IMAGENET1K_V2` |

The article does not state the KNN feature representation; colour histograms
are an [assumption]. `feature: pixels` (32 x 32 raw pixels) is available.

The article evaluates its KNN as eight one-vs-rest problems over all 800
images (see the audit). This repository evaluates KNN like every other model:
single-label, eight classes, on the held-out test split.

## 4. Smoke-only model

`hybrid_smoke` uses a three-layer CPU backbone with the same merge / attention
/ LSTM head at small widths. It exists so CI can exercise the hybrid code path.
It is refused for any run status other than `SMOKE_SYNTHETIC`.

## 5. Preprocessing

`ImagePipeline`: resize (area interpolation) -> training-only augmentation ->
colour-space conversion -> scale to [0, 1] per channel -> normalisation.

* Augmentation [paper]: horizontal/vertical flips, rotation within +-25 deg,
  zoom up to 20 %, contrast variation. Probabilities and the contrast range are
  [assumption]. Seeded per (seed, epoch, index).
* Colour spaces [paper]: RGB, HSL, LAB, XYZ, YCbCr via OpenCV 8-bit
  conversions, re-ordered to the named channel order (OpenCV returns HLS and
  YCrCb).
* Normalisation [assumption]: ImageNet statistics only for pretrained RGB
  models; otherwise per-channel mean/std fitted on the training split without
  augmentation. ImageNet statistics on non-RGB input is refused.
