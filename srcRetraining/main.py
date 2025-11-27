# main.py
from flask import Flask, request, jsonify
import os, random, numpy as np, tempfile
from datetime import datetime
from PIL import Image
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from sklearn.preprocessing import LabelEncoder

import firebase_admin
from firebase_admin import storage as fb_storage

app = Flask(__name__)

# ---- Config via ENV ----
BUCKET_NAME    = os.environ.get("FIREBASE_STORAGE_BUCKET", "cos30049-group-wee.appspot.com")
DATA_PREFIX    = os.environ.get("DATA_PREFIX", "trainingData/")
MODELS_PREFIX  = os.environ.get("MODELS_PREFIX", "models/")
LATEST_TFLITE  = os.environ.get("LATEST_TFLITE", "mobilenetv2_latest.tflite")
LATEST_LABELS  = os.environ.get("LATEST_LABELS", "labels_latest.txt")
LATEST_KERAS   = os.environ.get("LATEST_KERAS",  "model_latest.h5")
IMG_SIZE       = (256, 256)

# ---- Firebase Admin: use ADC on Cloud Run ----
if not firebase_admin._apps:
    firebase_admin.initialize_app(options={"storageBucket": BUCKET_NAME})

def _timestamp():
    return datetime.utcnow().strftime("%Y%m%d-%H%M")

def _list_images(prefix):
    for b in bucket.list_blobs(prefix=prefix):
        parts = b.name.split('/')
        if len(parts) >= 3 and parts[2]:  # trainingData/<label>/<file>
            yield parts[1], b

def _download_dataset_to_tmp():
    tmpdir = tempfile.mkdtemp()
    n = 0
    for label, blob in _list_images(DATA_PREFIX):
        d = os.path.join(tmpdir, label)
        os.makedirs(d, exist_ok=True)
        local = os.path.join(d, os.path.basename(blob.name))
        blob.download_to_filename(local)
        n += 1
    return tmpdir, n

def _encode_labels(y_train, y_val, y_test):
    le = LabelEncoder()
    le.fit(np.concatenate([y_train, y_val, y_test]))
    return le

def _build_new_model(num_classes):
    base = MobileNetV2(weights="imagenet", include_top=False, input_shape=(256,256,3))
    base.trainable = False
    x = GlobalAveragePooling2D()(base.output)
    x = Dense(256, activation="relu")(x)
    x = Dropout(0.5)(x)
    out = Dense(num_classes, activation="softmax")(x)
    m = tf.keras.Model(inputs=base.input, outputs=out)
    m.compile(optimizer=Adam(5e-4), loss="categorical_crossentropy", metrics=["accuracy"])
    return m

def _load_latest_keras_if_compatible(num_classes):
    latest_blob = bucket.blob(MODELS_PREFIX + LATEST_KERAS)
    if not latest_blob.exists():
        return None
    tmp_h5 = tempfile.mktemp(suffix=".h5")
    latest_blob.download_to_filename(tmp_h5)
    try:
        m = load_model(tmp_h5)
        out_units = m.layers[-1].output_shape[-1]
        if out_units != num_classes:
            return None
        for layer in m.layers:
            layer.trainable = True
        m.compile(optimizer=Adam(1e-5), loss="categorical_crossentropy", metrics=["accuracy"])
        return m
    except Exception:
        return None

def _save_and_upload_artifacts(model, labels):
    os.makedirs("saved_models", exist_ok=True)
    version = _timestamp()
    h5_path     = f"saved_models/model_{version}.h5"
    tflite_path = f"saved_models/model_{version}.tflite"
    labels_path = f"saved_models/labels_{version}.txt"

    model.save(h5_path)
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    tflite = converter.convert()
    with open(tflite_path, "wb") as f: f.write(tflite)
    with open(labels_path, "w", encoding="utf-8") as f:
        for c in labels: f.write(c + "\n")

    uploads = {
        MODELS_PREFIX + LATEST_KERAS: h5_path,
        MODELS_PREFIX + f"model_{version}.h5": h5_path,
        MODELS_PREFIX + "mobilenetv2_latest.tflite": tflite_path,
        MODELS_PREFIX + f"model_{version}.tflite": tflite_path,
        MODELS_PREFIX + "labels_latest.txt": labels_path,
        MODELS_PREFIX + f"labels_{version}.txt": labels_path,
    }
    urls = {}
    for remote, local in uploads.items():
        b = bucket.blob(remote)
        b.upload_from_filename(local)
        b.make_public()  # ok for now (you can lock down later)
        urls[remote] = b.public_url
    return version, urls

@app.get("/")
def root():
    return "ok", 200

@app.get("/ping")
def ping():
    return "ok", 200

@app.post("/retrain")
def retrain():
    tmpdir, n_imgs = _download_dataset_to_tmp()

    pairs = []
    for label in os.listdir(tmpdir):
        d = os.path.join(tmpdir, label)
        if not os.path.isdir(d): continue
        files = [f for f in os.listdir(d) if f.lower().endswith((".jpg",".jpeg",".png"))]
        random.shuffle(files)
        n = len(files)
        v = max(1, int(0.1*n))
        t = max(1, int(0.1*n))
        pairs += [(label, os.path.join(d,f), 'train') for f in files[:n-(v+t)]]
        pairs += [(label, os.path.join(d,f), 'val')   for f in files[n-(v+t): n-t]]
        pairs += [(label, os.path.join(d,f), 'test')  for f in files[n-t:]]

    def to_arrays(split):
        X,y = [],[]
        for (lab, path, s) in pairs:
            if s != split: continue
            try:
                img = Image.open(path).convert('RGB').resize(IMG_SIZE)
                X.append(np.array(img))
                y.append(lab)
            except Exception:
                continue
        return np.asarray(X, dtype=np.float32)/255.0, np.asarray(y)

    X_train, y_train = to_arrays('train')
    X_val,   y_val   = to_arrays('val')
    X_test,  y_test  = to_arrays('test')

    le = _encode_labels(y_train, y_val, y_test)
    classes = list(le.classes_)
    k = len(classes)
    y_train_c = to_categorical(le.transform(y_train), k)
    y_val_c   = to_categorical(le.transform(y_val),   k)

    model = _load_latest_keras_if_compatible(k)
    if model is None:
        model = _build_new_model(k)

    callbacks = [
        EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True),
        ReduceLROnPlateau(monitor='val_loss', factor=0.2, patience=2),
    ]
    model.fit(X_train, y_train_c, validation_data=(X_val, y_val_c),
              epochs=30, batch_size=32, callbacks=callbacks, verbose=1)

    version, urls = _save_and_upload_artifacts(model, classes)

    return jsonify({
        "ok": True,
        "images": int(n_imgs),
        "classes": classes,
        "num_classes": int(k),
        "version": version,
        "latest_model": MODELS_PREFIX + "mobilenetv2_latest.tflite",
        "latest_labels": MODELS_PREFIX + "labels_latest.txt",
        "latest_keras":  MODELS_PREFIX + LATEST_KERAS,
        "files": urls
    }), 200

if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8080"))
    print(f"Starting Flask on 0.0.0.0:{port}, bucket={BUCKET_NAME}")
    app.run(host="0.0.0.0", port=port)
