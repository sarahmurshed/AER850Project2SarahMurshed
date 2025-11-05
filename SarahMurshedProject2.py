# ---- Imports (compat with TF/Keras variants)
import tensorflow as tf
from pathlib import Path
try:
    from keras import layers
except:
    from tensorflow import keras
    layers = keras.layers
   
import os
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"


#STEP 1

IMG_SIZE   = (500, 500)
BATCH_SIZE = 32
SEED       = 42

DATA_ROOT = Path(r"C:\Users\reggy\Desktop\Sarah'sAER850\Project 2 Data\Data")
TRAIN_DIR = DATA_ROOT / "train"
VAL_DIR   = DATA_ROOT / "valid"
TEST_DIR  = DATA_ROOT / "test"  


train_ds_raw = tf.keras.utils.image_dataset_from_directory(
    TRAIN_DIR, image_size=IMG_SIZE, batch_size=BATCH_SIZE,
    label_mode="categorical", shuffle=True, seed=SEED, color_mode="rgb"
)
val_ds_raw = tf.keras.utils.image_dataset_from_directory(
    VAL_DIR, image_size=IMG_SIZE, batch_size=BATCH_SIZE,
    label_mode="categorical", shuffle=False, color_mode="rgb"
)


class_names = train_ds_raw.class_names
print("Classes:", class_names)


augment = tf.keras.Sequential([
    layers.Rescaling(1./255),
    layers.RandomZoom(0.15),
   
])
rescale_only = tf.keras.Sequential([layers.Rescaling(1./255)])


train_ds = train_ds_raw.map(lambda x, y: (augment(x, training=True), y),
                            num_parallel_calls=tf.data.AUTOTUNE)
val_ds   = val_ds_raw.map(lambda x, y: (rescale_only(x, training=False), y),
                          num_parallel_calls=tf.data.AUTOTUNE)


train_ds = train_ds.prefetch(tf.data.AUTOTUNE)
val_ds   = val_ds.prefetch(tf.data.AUTOTUNE)

#STEP 2
from keras import layers, models, optimizers, callbacks

NUM_CLASSES = 3
INPUT_SHAPE = (500, 500, 3)


def make_model_a(input_shape=INPUT_SHAPE, num_classes=NUM_CLASSES):
    x = inputs = layers.Input(shape=input_shape)
    # Block 1
    x = layers.Conv2D(32, (3,3), padding='same', activation='relu')(x)
    x = layers.MaxPooling2D((2,2))(x)
    # Block 2
    x = layers.Conv2D(64, (3,3), padding='same', activation='relu')(x)
    x = layers.MaxPooling2D((2,2))(x)
    # Block 3
    x = layers.Conv2D(128, (3,3), padding='same', activation='relu')(x)
    x = layers.MaxPooling2D((2,2))(x)

    x = layers.Flatten()(x)
    x = layers.Dropout(0.30)(x)
    x = layers.Dense(128, activation='relu')(x)
    outputs = layers.Dense(num_classes, activation='softmax')(x)

    model = models.Model(inputs, outputs, name="CNN_Model_A")
    model.compile(optimizer=optimizers.Adam(1e-3),
                  loss="categorical_crossentropy",
                  metrics=["accuracy"])
    return model




def make_model_b(input_shape=INPUT_SHAPE, num_classes=NUM_CLASSES):
    x = inputs = layers.Input(shape=input_shape)
    # Block 1
    x = layers.Conv2D(48, (5,5), padding='same', activation='relu')(x)
    x = layers.MaxPooling2D((2,2))(x)

    # Block 2
    x = layers.Conv2D(96, (3,3), strides=2, padding='same', activation='relu')(x)
    x = layers.MaxPooling2D((2,2))(x)

    # Block 3
    x = layers.Conv2D(192, (3,3), padding='same', activation='relu')(x)
    x = layers.MaxPooling2D((2,2))(x)
    x = layers.Flatten()(x)
    x = layers.Dropout(0.40)(x)
    x = layers.Dense(192, activation='relu')(x)
    outputs = layers.Dense(num_classes, activation='softmax')(x)

    model = models.Model(inputs, outputs, name="CNN_Model_B")
    model.compile(optimizer=optimizers.Adam(1e-3),
                  loss="categorical_crossentropy",
                  metrics=["accuracy"])
    return model



early_stop = callbacks.EarlyStopping(patience=3, restore_best_weights=True, monitor="val_accuracy")
ckpt_a = callbacks.ModelCheckpoint("model_a.keras", save_best_only=True, monitor="val_accuracy")
ckpt_b = callbacks.ModelCheckpoint("model_b.keras", save_best_only=True, monitor="val_accuracy")


model_a = make_model_a()
model_a.summary()  
history_a = model_a.fit(
    train_ds,
    validation_data=val_ds,
    epochs= 8,
    callbacks=[early_stop, ckpt_a],
    verbose=1
)


model_b = make_model_b()
model_b.summary()  
history_b = model_b.fit(
    train_ds,
    validation_data=val_ds,
    epochs= 8,
    callbacks=[early_stop, ckpt_b],
    verbose=1
)

#STEP 3
import itertools, json, math, time
import tensorflow as tf
from keras import layers, models, optimizers, callbacks

NUM_CLASSES = 3
INPUT_SHAPE = (500, 500, 3)


def act_layer(name):
    name = name.lower()
    if name == "relu":
        return layers.ReLU()
    if name == "leakyrelu":
        return layers.LeakyReLU(alpha=0.1)
    if name == "elu":
        return layers.ELU()
    raise ValueError(f"Unknown activation: {name}")

def build_cnn(
    input_shape=INPUT_SHAPE,
    num_classes=NUM_CLASSES,
    conv_filters=(32, 64, 128),
    kernel_size=3,
    conv_activation="relu",
    dense_units=128,
    dense_activation="relu",
    dropout=0.3,
):
    """Conv stack -> Flatten -> Dense/Dropout -> Softmax(3)"""
    x = inputs = layers.Input(shape=input_shape)
    for f in conv_filters:
        x = layers.Conv2D(f, kernel_size, padding="same")(x)
        x = act_layer(conv_activation)(x)
        x = layers.MaxPooling2D()(x)

    x = layers.Flatten()(x)
    x = layers.Dropout(dropout)(x)
    x = layers.Dense(dense_units)(x)
    x = act_layer(dense_activation)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = models.Model(inputs, outputs)
    return model

def compile_model(model, optimizer_name="adam", lr=1e-3):
    if optimizer_name.lower() == "adam":
        opt = optimizers.Adam(learning_rate=lr)
    elif optimizer_name.lower() == "sgd":
        opt = optimizers.SGD(learning_rate=lr, momentum=0.9)
    elif optimizer_name.lower() == "rmsprop":
        opt = optimizers.RMSprop(learning_rate=lr)
    else:
        raise ValueError("Unknown optimizer")
    model.compile(optimizer=opt, loss="categorical_crossentropy", metrics=["accuracy"])
    return model


SEARCH_SPACE = {
    "conv_activation": ["relu", "leakyrelu"],
    "dense_activation": ["relu", "elu"],
    "conv_filters": [(32, 64, 128), (48, 96, 192)],
    "kernel_size": [3, 5],
    "dense_units": [128, 192],
    "dropout": [0.3, 0.4],
    "optimizer": ["adam"],
    "lr": [1e-3, 5e-4],
}


EPOCHS = 6                 
EARLY = callbacks.EarlyStopping(monitor="val_accuracy", patience=3,
                                restore_best_weights=True)

results = []
start_all = time.time()

keys = list(SEARCH_SPACE.keys())
for values in itertools.product(*SEARCH_SPACE.values()):
    hp = dict(zip(keys, values))
    name = (
        f"F{hp['conv_filters']}_k{hp['kernel_size']}_"
        f"ca{hp['conv_activation']}_da{hp['dense_activation']}_"
        f"d{hp['dense_units']}_drop{hp['dropout']}_"
        f"{hp['optimizer']}_lr{hp['lr']}"
    )
    print("\n=== Training:", name)
    model = build_cnn(
        conv_filters=hp["conv_filters"],
        kernel_size=hp["kernel_size"],
        conv_activation=hp["conv_activation"],
        dense_units=hp["dense_units"],
        dense_activation=hp["dense_activation"],
        dropout=hp["dropout"],
    )
    model = compile_model(model, optimizer_name=hp["optimizer"], lr=hp["lr"])
    hist = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS,
        callbacks=[EARLY],
        verbose=1,
    )

    val_acc = max(hist.history["val_accuracy"])
    trn_acc = max(hist.history["accuracy"])
    best_epoch = int(tf.argmax(hist.history["val_accuracy"])) + 1
    params = model.count_params()

    results.append({
        "name": name,
        "conv_filters": hp["conv_filters"],
        "kernel_size": hp["kernel_size"],
        "conv_activation": hp["conv_activation"],
        "dense_units": hp["dense_units"],
        "dense_activation": hp["dense_activation"],
        "dropout": hp["dropout"],
        "optimizer": hp["optimizer"],
        "lr": hp["lr"],
        "best_val_acc": float(val_acc),
        "best_trn_acc": float(trn_acc),
        "best_epoch": best_epoch,
        "params": int(params),
        "epochs_run": len(hist.history["val_accuracy"]),
    })


results_sorted = sorted(results, key=lambda d: d["best_val_acc"], reverse=True)
print("\nTop 5 by val accuracy:")
for r in results_sorted[:5]:
    print(f"{r['best_val_acc']:.4f}  {r['name']}  (params={r['params']:,}, epoch={r['best_epoch']})")



best = results_sorted[0]   # highest validation accuracy

best_hp = {
    "conv_filters": tuple(best["conv_filters"]),
    "kernel_size": int(best["kernel_size"]),
    "conv_activation": best["conv_activation"],
    "dense_units": int(best["dense_units"]),
    "dense_activation": best["dense_activation"],
    "dropout": float(best["dropout"]),
    "optimizer": best["optimizer"],
    "lr": float(best["lr"]),
}
print("Using best hyperparameters:", best_hp)

# Rebuild, compile, and train the final model
final_model = build_cnn(
    conv_filters=best_hp["conv_filters"],
    kernel_size=best_hp["kernel_size"],
    conv_activation=best_hp["conv_activation"],
    dense_units=best_hp["dense_units"],
    dense_activation=best_hp["dense_activation"],
    dropout=best_hp["dropout"],
)
final_model = compile_model(final_model, optimizer_name=best_hp["optimizer"], lr=best_hp["lr"])

EARLY_FINAL = callbacks.EarlyStopping(monitor="val_accuracy", patience=3, restore_best_weights=True)
history_final = final_model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=6,
    callbacks=[EARLY_FINAL],
    verbose=1,
)

final_model.save("best_cnn.keras")
print("Saved: best_cnn.keras")


#STEP 4
import matplotlib.pyplot as plt
import numpy as np

def plot_training_curves(history, model_name="CNN Model", savepath=None):
    acc      = np.array(history.history["accuracy"])
    val_acc  = np.array(history.history["val_accuracy"])
    loss     = np.array(history.history["loss"])
    val_loss = np.array(history.history["val_loss"])
    epochs   = np.arange(1, len(acc)+1)

    best_idx = int(val_acc.argmax())
    best_ep  = int(epochs[best_idx])

    plt.figure(figsize=(12,4))

    # Accuracy
    plt.subplot(1,2,1)
    plt.plot(epochs, acc, label="Training Accuracy")
    plt.plot(epochs, val_acc, label="Validation Accuracy")
    plt.scatter(best_ep, val_acc[best_idx], s=120, marker="*", label="Best Val Acc")
    plt.title(f"{model_name} — Accuracy"); plt.xlabel("Epochs"); plt.ylabel("Accuracy")
    plt.grid(True); plt.legend()

    # Loss
    plt.subplot(1,2,2)
    plt.plot(epochs, loss, label="Training Loss")
    plt.plot(epochs, val_loss, label="Validation Loss")
    plt.scatter(best_ep, val_loss[best_idx], s=120, marker="*", label="Best Val Loss")
    plt.title(f"{model_name} — Loss"); plt.xlabel("Epochs"); plt.ylabel("Loss")
    plt.grid(True); plt.legend()

    plt.tight_layout()
    if savepath: plt.savefig(savepath, dpi=220)
    plt.show()

    print(f"[{model_name}] best_epoch={best_ep}, "
          f"best_val_acc={val_acc[best_idx]:.4f}, best_val_loss={val_loss[best_idx]:.4f}")

# Your calls (keep these)
plot_training_curves(history_final, "Best CNN (Step 3 winner)", "Step4_BestCNN.png")

try:  plot_training_curves(history_a, "Model A (Baseline)", "Step4_ModelA.png")
except NameError: pass

try:  plot_training_curves(history_b, "Model B (Deeper)", "Step4_ModelB.png")
except NameError: pass