
import os
import numpy as np
import imageio.v3 as imageio
import torch

from micro_sam.v2.automatic_segmentation import (
    get_predictor_and_segmenter,
    automatic_instance_segmentation,
)

# ==========================================
# 1. PATHS
# ==========================================

IMAGE_PATH = r"D:\CytoDArk0\images\image_001.tif"

OUTPUT_DIR = r"D:\CytoDArk0\MicroSAM_Results"
os.makedirs(OUTPUT_DIR, exist_ok=True)

OUTPUT_PATH = os.path.join(
    OUTPUT_DIR, "image_001_prediction.tif"
)

# ==========================================
# 2. DEVICE
# ==========================================

# device = "cuda" if torch.cuda.is_available() else "cpu"
device = "cpu"

print("Device:", device)

if device == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))

# ==========================================
# 3. LOAD IMAGE
# ==========================================

image = imageio.imread(IMAGE_PATH)

print("Image shape:", image.shape)
print("Image dtype:", image.dtype)
print("Image min:", image.min())
print("Image max:", image.max())

# ==========================================
# 4. LOAD PRETRAINED MICROSAM
# ==========================================

predictor, segmenter = get_predictor_and_segmenter(
    model_type="hvit_t_cells",
    segmentation_mode="ais",
    device=device,
)

print("MicroSAM model loaded successfully!")

# ==========================================
# 5. AUTOMATIC INSTANCE SEGMENTATION
# ==========================================

segmentation = automatic_instance_segmentation(
    predictor=predictor,
    segmenter=segmenter,
    input_path=IMAGE_PATH,
    ndim=2,

    # Supported parameters in your installed version
    foreground_threshold=0.5,
    boundary_mask_threshold=0.5,
    min_size=0,
)

# ==========================================
# 6. SAVE PREDICTION
# ==========================================

imageio.imwrite(OUTPUT_PATH, segmentation)

print("\nInference completed!")
print("Prediction saved at:", OUTPUT_PATH)

print("Segmentation shape:", segmentation.shape)
print("Number of predicted instances:",
      len(np.unique(segmentation)) - 1)
