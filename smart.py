"""
Poultry Disease Classifier — Transfer Learning + Mobile API (TensorFlow/Keras)

All-in-one script that can:
  1) Train a transfer-learning image classifier (MobileNetV2 by default) on 4 classes:
     ["Salmonella", "NewCastle", "Coccidiosis", "Healthy"].
  2) Export the trained model to TensorFlow Lite for on-device/mobile inference.
  3) Run a FastAPI server that accepts an image and returns prediction + guidance.

USAGE
-----
# 1) TRAIN
python poultry_disease_classifier.py train \
  --data_dir ./data \
  --image_size 224 224 \
  --batch_size 32 \
  --epochs 15 \
  --model_out ./models/poultry_mobilenetv2.keras \
  --tflite_out ./models/poultry_mobilenetv2.tflite

Data directory should follow ImageNet-style structure:
./data/train/<class_name>/*.jpg
./data/val/<class_name>/*.jpg

Class names must exactly match these (case-insensitive allowed; will be normalized):
  Salmonella, NewCastle, Coccidiosis, Healthy

# 2) SERVE (FastAPI)
python poultry_disease_classifier.py serve \
  --tflite_path ./models/poultry_mobilenetv2.tflite \
  --host 0.0.0.0 --port 8000

Then POST an image to /predict as base64 or multipart/form-data.

# 3) ON-DEVICE (example)
See the `example_infer_local()` function for how to load and run the TFLite model in Python.

NOTES
-----
- This script focuses on image-based diagnosis. You can extend it to fuse symptom/environment
  inputs by training a small MLP on tabular features and concatenating with the CNN embedding.
- For field use, consider quantization (int8 / float16) to shrink the TFLite model size.
"""

import argparse
import base64
import io
import json
import os
from pathlib import Path
from typing import List, Tuple

import numpy as np
from PIL import Image

# TensorFlow / Keras
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

# Optional: FastAPI serving
try:
    from fastapi import FastAPI, File, UploadFile, HTTPException
    from fastapi.middleware.cors import CORSMiddleware
    from pydantic import BaseModel
    import uvicorn
except Exception:
    FastAPI = None  # allows training without FastAPI installed


# ---------------------------
# Constants & Utilities
# ---------------------------
CANONICAL_CLASSES = ["Salmonella", "NewCastle", "Coccidiosis", "Healthy"]
CLASS_LOWER_MAP = {c.lower(): c for c in CANONICAL_CLASSES}

GUIDANCE = {
    "Coccidiosis": {
        "summary": "Protozoal infection (Eimeria). Common signs: diarrhea (often bloody), lethargy, ruffled feathers.",
        "actions": [
            "Isolate severely affected birds; reduce stocking density.",
            "Administer anticoccidials as advised by a veterinarian (e.g., amprolium).",
            "Improve litter management and hygiene; ensure dry bedding.",
            "Provide electrolytes and clean water to prevent dehydration."
        ]
    },
    "NewCastle": {
        "summary": "Viral disease with respiratory, nervous and digestive signs; high transmissibility.",
        "actions": [
            "Immediately quarantine affected birds and restrict movement.",
            "Notify local animal health authorities if legally required.",
            "Enhance biosecurity: disinfect equipment, control visitor access.",
            "Review vaccination program with a veterinarian."
        ]
    },
    "Salmonella": {
        "summary": "Bacterial infection; may cause diarrhea, dehydration, drop in egg production.",
        "actions": [
            "Consult a veterinarian for appropriate antibiotics (culture & sensitivity recommended).",
            "Maintain strict hygiene; remove contaminated feed/water.",
            "Isolate affected birds and monitor flock closely.",
            "Ensure safe handling of eggs and carcasses to reduce human risk."
        ]
    },
    "Healthy": {
        "summary": "No strong disease signals detected in the image.",
        "actions": [
            "Maintain routine hygiene, nutrition, and vaccination schedule.",
            "Continue monitoring for any emerging signs of illness.",
            "Log conditions in the app for longitudinal tracking."
        ]
    }
}


def normalize_class_names(dir_classes: List[str]) -> List[str]:
    norm = []
    for c in dir_classes:
        key = c.lower()
        if key not in CLASS_LOWER_MAP:
            raise ValueError(
                f"Found unexpected class folder '{c}'. Expected one of: {CANONICAL_CLASSES}"
            )
        norm.append(CLASS_LOWER_MAP[key])
    return norm


# ---------------------------
# Data Pipeline
# ---------------------------

def build_datasets(data_dir: str,
                   image_size: Tuple[int, int] = (224, 224),
                   batch_size: int = 32) -> Tuple[tf.data.Dataset, tf.data.Dataset, List[str]]:
    data_dir = Path(data_dir)
    train_dir = data_dir / "train"
    val_dir = data_dir / "val"
    if not train_dir.exists() or not val_dir.exists():
        raise FileNotFoundError("Expected ./data/train and ./data/val directories.")

    train_ds = tf.keras.utils.image_dataset_from_directory(
        train_dir,
        labels='inferred',
        label_mode='int',
        image_size=image_size,
        batch_size=batch_size,
        shuffle=True,
    )
    val_ds = tf.keras.utils.image_dataset_from_directory(
        val_dir,
        labels='inferred',
        label_mode='int',
        image_size=image_size,
        batch_size=batch_size,
        shuffle=False,
    )

    # Validate class names
    class_names = normalize_class_names(train_ds.class_names)

    AUTOTUNE = tf.data.AUTOTUNE

    preprocess = keras.Sequential([
        layers.Resizing(image_size[0], image_size[1]),
        layers.Rescaling(1./255)
    ], name="preprocess")

    aug = keras.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.1),
        layers.RandomZoom(0.1),
        layers.RandomBrightness(0.1)
    ], name="augment")

    def prepare(ds, training=False):
        ds = ds.map(lambda x, y: (preprocess(x), y), num_parallel_calls=AUTOTUNE)
        if training:
            ds = ds.map(lambda x, y: (aug(x, training=True), y), num_parallel_calls=AUTOTUNE)
        return ds.cache().prefetch(AUTOTUNE)

    return prepare(train_ds, training=True), prepare(val_ds, training=False), class_names


# ---------------------------
# Model (Transfer Learning)
# ---------------------------

def build_model(input_shape=(224, 224, 3), num_classes=4, base='MobileNetV2') -> keras.Model:
    if base == 'MobileNetV2':
        backbone = keras.applications.MobileNetV2(
            input_shape=input_shape, include_top=False, weights='imagenet')
        preprocess_input = keras.applications.mobilenet_v2.preprocess_input
    elif base == 'EfficientNetB0':
        backbone = keras.applications.EfficientNetB0(
            input_shape=input_shape, include_top=False, weights='imagenet')
        preprocess_input = keras.applications.efficientnet.preprocess_input
    else:
        raise ValueError("Unsupported base model. Choose 'MobileNetV2' or 'EfficientNetB0'.")

    backbone.trainable = False  # freeze for initial training

    inputs = keras.Input(shape=input_shape)
    x = preprocess_input(inputs)
    x = backbone(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.2)(x)
    outputs = layers.Dense(num_classes, activation='softmax')(x)

    model = keras.Model(inputs, outputs)
    model.compile(
        optimizer=keras.optimizers.Adam(1e-3),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    return model


def fine_tune(model: keras.Model, backbone_layers_unfrozen: int = 40, lr: float = 1e-4):
    # Unfreeze the last N layers of the backbone for fine-tuning
    trainable_set = 0
    for layer in model.layers:
        if hasattr(layer, 'name') and any(b in layer.name for b in ['MobilenetV2', 'efficientnet']):
            # Unfreeze last K layers
            # Find the backbone
            backbone = layer
            break
    else:
        backbone = None

    if backbone is None:
        return model

    # unfreeze last N layers
    for layer in backbone.layers[-backbone_layers_unfrozen:]:
        layer.trainable = True
        trainable_set += 1

    model.compile(
        optimizer=keras.optimizers.Adam(lr),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    return model


# ---------------------------
# Training / Evaluation / Export
# ---------------------------

def train_and_export(args):
    img_h, img_w = args.image_size
    train_ds, val_ds, class_names = build_datasets(
        args.data_dir, image_size=(img_h, img_w), batch_size=args.batch_size)

    model = build_model(input_shape=(img_h, img_w, 3), num_classes=len(class_names), base=args.base)

    ckpt_dir = Path(args.output_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    callbacks = [
        keras.callbacks.ModelCheckpoint(
            filepath=str(Path(args.model_out)),
            monitor='val_accuracy',
            mode='max',
            save_best_only=True,
            save_weights_only=False,
            verbose=1
        ),
        keras.callbacks.EarlyStopping(monitor='val_accuracy', patience=5, restore_best_weights=True)
    ]

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs,
        callbacks=callbacks
    )

    # Fine-tune
    model = fine_tune(model, backbone_layers_unfrozen=args.unfreeze_last, lr=args.ft_lr)
    ft_history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.ft_epochs,
        callbacks=callbacks
    )

    # Save final model
    model.save(args.model_out)
    print(f"Saved Keras model to {args.model_out}")

    # Export to TFLite
    if args.tflite_out:
        converter = tf.lite.TFLiteConverter.from_saved_model(args.model_out)
        if args.quantize == 'float16':
            converter.optimizations = [tf.lite.Optimize.DEFAULT]
            converter.target_spec.supported_types = [tf.float16]
        elif args.quantize == 'int8':
            converter.optimizations = [tf.lite.Optimize.DEFAULT]
            # Full int8 post-training quantization requires a representative dataset.
            # Here we provide a simple generator stub; customize for best results.
            def representative_dataset():
                for images, _ in train_ds.take(50):
                    yield [tf.cast(images, tf.float32)]
            converter.representative_dataset = representative_dataset
            converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
            converter.inference_input_type = tf.uint8
            converter.inference_output_type = tf.uint8
        tflite_model = converter.convert()
        Path(args.tflite_out).parent.mkdir(parents=True, exist_ok=True)
        with open(args.tflite_out, 'wb') as f:
            f.write(tflite_model)
        print(f"Saved TFLite model to {args.tflite_out}")

    # Save class index mapping
    mapping_path = Path(args.output_dir) / 'class_mapping.json'
    with open(mapping_path, 'w') as f:
        json.dump({i: c for i, c in enumerate(CANONICAL_CLASSES)}, f, indent=2)
    print(f"Saved class mapping to {mapping_path}")


# ---------------------------
# Inference Helpers
# ---------------------------

def load_tflite_interpreter(tflite_path: str):
    # Works with full TF installed. For minimal footprint on device, use tflite_runtime.Interpreter.
    interpreter = tf.lite.Interpreter(model_path=tflite_path)
    interpreter.allocate_tensors()
    return interpreter


def preprocess_image_for_model(img: Image.Image, image_size: Tuple[int, int]) -> np.ndarray:
    img = img.convert('RGB').resize(image_size)
    arr = np.array(img).astype('float32') / 255.0
    arr = np.expand_dims(arr, axis=0)
    return arr


def tflite_predict(interpreter, input_array: np.ndarray) -> np.ndarray:
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    # Handle quantized input if necessary
    if input_details[0]['dtype'] == np.uint8:
        scale, zero_point = input_details[0]['quantization']
        input_array = input_array / scale + zero_point
        input_array = input_array.astype(np.uint8)

    interpreter.set_tensor(input_details[0]['index'], input_array)
    interpreter.invoke()

    output = interpreter.get_tensor(output_details[0]['index'])

    # Handle quantized output
    if output_details[0]['dtype'] == np.uint8:
        scale, zero_point = output_details[0]['quantization']
        output = scale * (output.astype(np.float32) - zero_point)

    return output[0]


def example_infer_local(tflite_path: str, image_path: str, image_size=(224, 224)):
    interpreter = load_tflite_interpreter(tflite_path)
    img = Image.open(image_path)
    x = preprocess_image_for_model(img, image_size)
    probs = tflite_predict(interpreter, x)
    pred_idx = int(np.argmax(probs))
    pred_class = CANONICAL_CLASSES[pred_idx]
    return {
        "pred_class": pred_class,
        "probs": {c: float(probs[i]) for i, c in enumerate(CANONICAL_CLASSES)},
        "guidance": GUIDANCE[pred_class]
    }


# ---------------------------
# FastAPI Server (optional)
# ---------------------------

class PredictResponse(BaseModel):
    pred_class: str
    probabilities: dict
    guidance: dict


def create_app(tflite_path: str, image_size: Tuple[int, int] = (224, 224)):
    if FastAPI is None:
        raise RuntimeError("FastAPI not installed. Install with: pip install fastapi uvicorn")

    app = FastAPI(title="Poultry Disease Classifier API", version="1.0")

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    interpreter = load_tflite_interpreter(tflite_path)

    @app.post("/predict", response_model=PredictResponse)
    async def predict(file: UploadFile = File(None), b64_image: str = None):
        if file is None and not b64_image:
            raise HTTPException(status_code=400, detail="Provide an image file or b64_image.")

        if file is not None:
            content = await file.read()
            img = Image.open(io.BytesIO(content))
        else:
            try:
                img_bytes = base64.b64decode(b64_image)
                img = Image.open(io.BytesIO(img_bytes))
            except Exception:
                raise HTTPException(status_code=400, detail="Invalid base64 image.")

        x = preprocess_image_for_model(img, image_size)
        probs = tflite_predict(interpreter, x)
        pred_idx = int(np.argmax(probs))
        pred_class = CANONICAL_CLASSES[pred_idx]
        return PredictResponse(
            pred_class=pred_class,
            probabilities={c: float(probs[i]) for i, c in enumerate(CANONICAL_CLASSES)},
            guidance=GUIDANCE[pred_class]
        )

    @app.get("/")
    async def root():
        return {"message": "Poultry Disease Classifier API", "classes": CANONICAL_CLASSES}

    return app


# ---------------------------
# CLI
# ---------------------------

def parse_args():
    parser = argparse.ArgumentParser(description="Poultry Disease Classifier")
    sub = parser.add_subparsers(dest='cmd', required=True)

    # train
    p_train = sub.add_parser('train', help='Train and export TFLite model')
    p_train.add_argument('--data_dir', type=str, required=True)
    p_train.add_argument('--image_size', type=int, nargs=2, default=[224, 224])
    p_train.add_argument('--batch_size', type=int, default=32)
    p_train.add_argument('--epochs', type=int, default=10)
    p_train.add_argument('--base', type=str, default='MobileNetV2', choices=['MobileNetV2', 'EfficientNetB0'])
    p_train.add_argument('--unfreeze_last', type=int, default=40, help='Backbone layers to unfreeze for fine-tuning')
    p_train.add_argument('--ft_epochs', type=int, default=5)
    p_train.add_argument('--ft_lr', type=float, default=1e-4)
    p_train.add_argument('--output_dir', type=str, default='./models')
    p_train.add_argument('--model_out', type=str, default='./models/poultry_mobilenetv2.keras')
    p_train.add_argument('--tflite_out', type=str, default='./models/poultry_mobilenetv2.tflite')
    p_train.add_argument('--quantize', type=str, default='none', choices=['none', 'float16', 'int8'])

    # serve
    p_serve = sub.add_parser('serve', help='Run FastAPI inference server using a TFLite model')
    p_serve.add_argument('--tflite_path', type=str, required=True)
    p_serve.add_argument('--image_size', type=int, nargs=2, default=[224, 224])
    p_serve.add_argument('--host', type=str, default='0.0.0.0')
    p_serve.add_argument('--port', type=int, default=8000)

    # local infer example
    p_infer = sub.add_parser('infer', help='Run a local TFLite inference on a single image')
    p_infer.add_argument('--tflite_path', type=str, required=True)
    p_infer.add_argument('--image', type=str, required=True)
    p_infer.add_argument('--image_size', type=int, nargs=2, default=[224, 224])

    return parser.parse_args()


def main():
    args = parse_args()

    if args.cmd == 'train':
        train_and_export(args)

    elif args.cmd == 'serve':
        app = create_app(args.tflite_path, tuple(args.image_size))
        uvicorn.run(app, host=args.host, port=args.port)

    elif args.cmd == 'infer':
        result = example_infer_local(args.tflite_path, args.image, tuple(args.image_size))
        print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
