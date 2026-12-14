"""Fresh / rotten classifier (EfficientNetB0, Keras) and its Grad-CAM explanation."""
import numpy as np
from PIL import Image

from .config import CLASS_NAMES, CLASSIFIER_PATH, IMG_SIZE, parse_label


def load_classifier(path=CLASSIFIER_PATH):
    """Return the Keras model, or None if the file is missing."""
    import tensorflow as tf

    if not path.exists():
        return None
    return tf.keras.models.load_model(path)


def preprocess(pil_img: Image.Image) -> np.ndarray:
    from tensorflow.keras.applications.efficientnet import preprocess_input

    arr = np.asarray(pil_img.convert("RGB").resize(IMG_SIZE), dtype="float32")
    return preprocess_input(arr[np.newaxis])


def predict(model, pil_img: Image.Image) -> dict:
    """Class label, item name, fresh flag, confidence and the preprocessed batch."""
    arr = preprocess(pil_img)
    probs = model.predict(arr, verbose=0)[0]
    idx = int(np.argmax(probs))
    label = CLASS_NAMES[idx]
    item, is_fresh = parse_label(label)
    return {"label": label, "class_idx": idx, "item": item, "is_fresh": is_fresh,
            "confidence": float(probs[idx]), "array": arr}


def gradcam(model, arr: np.ndarray, class_idx: int) -> np.ndarray:
    """Grad-CAM on the backbone's last activation, scaled to [0, 1]."""
    import tensorflow as tf

    backbone = model.layers[0]
    grad_model = tf.keras.Model(
        inputs=backbone.input,
        outputs=[backbone.get_layer("top_activation").output, backbone.output],
    )
    with tf.GradientTape() as tape:
        conv_outputs, x = grad_model(arr, training=False)
        for layer in model.layers[1:]:
            x = layer(x)
        class_channel = x[:, class_idx]
    grads = tape.gradient(class_channel, conv_outputs)
    pooled = tf.reduce_mean(grads, axis=(0, 1, 2))
    heatmap = tf.squeeze(conv_outputs[0] @ pooled[..., tf.newaxis])
    heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-8)
    return heatmap.numpy()


def overlay_heatmap(pil_img: Image.Image, heatmap: np.ndarray, alpha: float = 0.45) -> Image.Image:
    """Blend a jet-coloured heatmap over the image (both at 224 x 224)."""
    from matplotlib import colormaps

    img = pil_img.convert("RGB").resize(IMG_SIZE)
    colors = colormaps["jet"](np.arange(256))[:, :3]
    jet = np.uint8(colors[np.uint8(255 * heatmap)] * 255)
    return Image.blend(img, Image.fromarray(jet).resize(IMG_SIZE), alpha=alpha)
