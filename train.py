import os, json, tensorflow as tf
from tensorflow.keras import layers

DATA_DIR="data/PlantVillage"
OUT_DIR="models"
IMG_SIZE=(224,224)
BATCH_SIZE=32
EPOCHS_HEAD=8
EPOCHS_FINE=5
SEED=42

if not os.path.isdir(DATA_DIR):
    raise SystemExit("Dataset folder not found. See README.md for setup.")

train_ds=tf.keras.utils.image_dataset_from_directory(
    DATA_DIR, validation_split=0.2, subset="training", seed=SEED,
    image_size=IMG_SIZE, batch_size=BATCH_SIZE)
val_ds=tf.keras.utils.image_dataset_from_directory(
    DATA_DIR, validation_split=0.2, subset="validation", seed=SEED,
    image_size=IMG_SIZE, batch_size=BATCH_SIZE)
class_names=train_ds.class_names
os.makedirs(OUT_DIR, exist_ok=True)
with open(os.path.join(OUT_DIR,"class_names.json"),"w",encoding="utf-8") as f:
    json.dump(class_names,f,indent=2)

AUTOTUNE=tf.data.AUTOTUNE
train_ds=train_ds.cache().shuffle(1000).prefetch(AUTOTUNE)
val_ds=val_ds.cache().prefetch(AUTOTUNE)

augment=tf.keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.08),
    layers.RandomZoom(0.12),
    layers.RandomContrast(0.1)
])
base=tf.keras.applications.MobileNetV2(
    input_shape=(224,224,3), include_top=False, weights="imagenet")
base.trainable=False

inputs=layers.Input(shape=(224,224,3))
x=augment(inputs)
x=tf.keras.applications.mobilenet_v2.preprocess_input(x)
x=base(x,training=False)
x=layers.GlobalAveragePooling2D()(x)
x=layers.Dropout(0.25)(x)
outputs=layers.Dense(len(class_names),activation="softmax")(x)
model=tf.keras.Model(inputs,outputs)
model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
              loss="sparse_categorical_crossentropy",metrics=["accuracy"])
callbacks=[
 tf.keras.callbacks.EarlyStopping(patience=3,restore_best_weights=True,monitor="val_accuracy"),
 tf.keras.callbacks.ModelCheckpoint(os.path.join(OUT_DIR,"best_model.keras"),save_best_only=True,monitor="val_accuracy")
]
print("Training classifier head...")
model.fit(train_ds,validation_data=val_ds,epochs=EPOCHS_HEAD,callbacks=callbacks)

print("Fine-tuning upper feature layers...")
base.trainable=True
for layer in base.layers[:-35]:
    layer.trainable=False
model.compile(optimizer=tf.keras.optimizers.Adam(1e-5),
              loss="sparse_categorical_crossentropy",metrics=["accuracy"])
model.fit(train_ds,validation_data=val_ds,epochs=EPOCHS_FINE,callbacks=callbacks)
best=os.path.join(OUT_DIR,"best_model.keras")
if os.path.exists(best):
    model=tf.keras.models.load_model(best)
model.save(os.path.join(OUT_DIR,"plant_health_model.keras"))
loss,acc=model.evaluate(val_ds,verbose=0)
print(f"Validation accuracy: {acc*100:.2f}%")
print("Saved model to models/plant_health_model.keras")
