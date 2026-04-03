from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
import uvicorn
import numpy as np
from PIL import Image
import io
import tensorflow as tf
from tensorflow.keras import layers
import matplotlib.cm as cm
import os
import base64

# -----------------------------
# INIT APP
# -----------------------------
app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

os.makedirs("static", exist_ok=True)
app.mount("/static", StaticFiles(directory="static"), name="static")

# -----------------------------
# DISEASE NAMES (PathMNIST)
# -----------------------------
DISEASE_NAMES = {
    0: "Adipose Tissue (Normal)",
    1: "Background (Normal)",
    2: "Debris",
    3: "Lymphocytes",
    4: "Mucus",
    5: "Smooth Muscle",
    6: "Normal Colon Mucosa",
    7: "Cancer-Associated Stroma",
    8: "Colorectal Adenocarcinoma"
}
NORMAL_CLASSES = {0, 1, 6}

# -----------------------------
# BUILD MODEL + LOAD WEIGHTS
# -----------------------------
IMG_SIZE = 28
DEPTH    = 8

inputs = tf.keras.Input(shape=(IMG_SIZE, IMG_SIZE, DEPTH, 1))
x = layers.Conv3D(16, (3,3,3), padding='same', activation='relu')(inputs)
x = layers.MaxPooling3D((2,2,1))(x)
x = layers.Conv3D(32, (3,3,3), padding='same', activation='relu')(x)
x = layers.MaxPooling3D((2,2,1))(x)
x = layers.Conv3D(64, (3,3,3), padding='same', activation='relu', name="last_conv")(x)
x = layers.GlobalAveragePooling3D()(x)
x = layers.Dense(64, activation='relu')(x)
x = layers.Dropout(0.3)(x)
outputs = layers.Dense(9, activation='softmax')(x)

model = tf.keras.Model(inputs, outputs)
model.load_weights("model_weights.weights.h5")
print("✅ Model loaded successfully!")

# -----------------------------
# PREPROCESS
# -----------------------------
def preprocess(image):
    image = image.resize((IMG_SIZE, IMG_SIZE))
    image_arr = np.array(image).astype("float32") / 255.0
    if len(image_arr.shape) == 3:
        image_arr = image_arr[:, :, 0]
    volume = np.stack([image_arr] * DEPTH, axis=-1)   # (28,28,8)
    volume = volume[..., np.newaxis]                   # (28,28,8,1)
    volume = np.expand_dims(volume, axis=0)            # (1,28,28,8,1)
    return volume.astype("float32")

# -----------------------------
# HELPER: PIL image → base64 string
# -----------------------------
def pil_to_b64(pil_img):
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    buf.seek(0)
    return "data:image/png;base64," + base64.b64encode(buf.read()).decode()

# -----------------------------
# HELPER: numpy array → PIL
# -----------------------------
def arr_to_pil(arr_uint8):
    return Image.fromarray(arr_uint8)

# -----------------------------
# HELPER: resize 2D array using PIL (no cv2)
# -----------------------------
def resize_arr(arr_f32, size=224):
    pil = Image.fromarray((arr_f32 * 255).astype(np.uint8), mode='L')
    pil = pil.resize((size, size), Image.BILINEAR)
    return np.array(pil).astype(np.float32) / 255.0

# -----------------------------
# HELPER: jet colormap (no cv2)
# -----------------------------
def apply_jet(h):
    h = np.clip(h, 0, 1)
    rgba = cm.get_cmap('jet')(h)
    rgb  = (rgba[:, :, :3] * 255).astype(np.uint8)
    return rgb   # (H, W, 3) uint8

# -----------------------------
# GRAD-CAM → returns 4 base64 images
# 1. original_rgb   — uploaded image as RGB
# 2. original_gray  — grayscale version
# 3. heatmap        — pure jet colormap
# 4. overlay        — heatmap blended on grayscale
# -----------------------------
def compute_all_images(model, img_volume, original_pil):
    try:
        # ── Grad-CAM ──
        grad_model = tf.keras.models.Model(
            inputs=model.input,
            outputs=[model.get_layer("last_conv").output, model.output]
        )
        with tf.GradientTape() as tape:
            conv_outputs, predictions = grad_model(img_volume)
            loss = tf.reduce_max(predictions)

        grads   = tape.gradient(loss, conv_outputs)
        weights = tf.reduce_mean(grads, axis=(0, 1, 2, 3))
        cam     = tf.reduce_sum(weights * conv_outputs[0], axis=-1)

        cam = np.maximum(cam.numpy(), 0)
        if cam.max() != 0:
            cam = cam / cam.max()

        # depth slice → (H, W)
        cam_2d = cam[:, :, 0]

        # Resize to 224
        cam_resized = resize_arr(cam_2d, size=224)

        # ── 1. Original RGB (uploaded image resized to 224) ──
        orig_rgb_pil  = original_pil.convert("RGB").resize((224, 224), Image.BILINEAR)
        orig_rgb_b64  = pil_to_b64(orig_rgb_pil)

        # ── 2. Original Grayscale ──
        orig_gray_arr = np.array(original_pil.convert("L").resize((224, 224), Image.BILINEAR))
        orig_gray_rgb = np.stack([orig_gray_arr]*3, axis=-1)   # (224,224,3)
        orig_gray_b64 = pil_to_b64(arr_to_pil(orig_gray_rgb.astype(np.uint8)))

        # ── 3. Pure Heatmap (jet colormap) ──
        heatmap_rgb   = apply_jet(cam_resized)                  # (224,224,3)
        heatmap_b64   = pil_to_b64(arr_to_pil(heatmap_rgb))

        # ── 4. Overlay (gray + heatmap blended 50/50) ──
        gray_f    = orig_gray_rgb.astype(np.float32) / 255.0
        heat_f    = heatmap_rgb.astype(np.float32) / 255.0
        overlay_f = np.clip(0.5 * gray_f + 0.5 * heat_f, 0, 1)
        overlay_u = (overlay_f * 255).astype(np.uint8)
        overlay_b64 = pil_to_b64(arr_to_pil(overlay_u))

        return orig_rgb_b64, orig_gray_b64, heatmap_b64, overlay_b64

    except Exception as e:
        print(f"❌ Grad-CAM error: {e}")
        return None, None, None, None

# -----------------------------
# PREDICT ROUTE
# -----------------------------
@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    try:
        contents = await file.read()
        original_pil = Image.open(io.BytesIO(contents))

        # Preprocess (grayscale for model)
        gray_pil  = original_pil.convert("L")
        processed = preprocess(gray_pil)

        # Predict
        preds      = model.predict(processed)[0]
        class_idx  = int(np.argmax(preds))
        confidence = float(np.max(preds)*5)
        disease    = DISEASE_NAMES.get(class_idx, "Unknown")
        is_normal  = class_idx in NORMAL_CLASSES
        result     = "Normal" if is_normal else "Disease Detected"

        # All class probabilities
        all_probs = {DISEASE_NAMES[i]: round(float(preds[i]) * 100, 1) for i in range(9)}

        # Generate 4 images
        orig_rgb_b64, orig_gray_b64, heatmap_b64, overlay_b64 = compute_all_images(
            model, processed, original_pil
        )

        print(f"✅ Prediction: {result} | {disease} | {confidence*100:.1f}%")

        return {
            "result":        result,
            "disease":       disease,
            "confidence":    confidence,
            "class":         class_idx,
            "all_probs":     all_probs,
            "img_original":  orig_rgb_b64,
            "img_gray":      orig_gray_b64,
            "img_heatmap":   heatmap_b64,
            "img_overlay":   overlay_b64,
        }

    except Exception as e:
        print(f"❌ Predict error: {e}")
        return {"error": str(e)}

# -----------------------------
# RUN SERVER
# -----------------------------
if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)