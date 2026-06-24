import tensorflow as tf
from tqdm import tqdm
import os
import time
import csv

from src.data_loader import create_dataset
from src.cyclegan import CycleGAN
from src.checkpoints import create_checkpoint_manager
from src.inference import generate_image

# ======================
# Configuration
# ======================

EPOCHS = 100
SAVE_EVERY = 5

# ======================
# Paths
# ======================

if os.path.exists("/kaggle/input/competitions/gan-getting-started"):

    MONET_PATH = "/kaggle/input/competitions/gan-getting-started/monet_jpg/*.jpg"

    PHOTO_PATH = "/kaggle/input/competitions/gan-getting-started/photo_jpg/*.jpg"

    print("Running on Kaggle")

else:

    MONET_PATH = "data/monet_jpg/*.jpg"

    PHOTO_PATH = "data/photo_jpg/*.jpg"

    print("Running locally")

os.makedirs(
    "outputs",
    exist_ok=True
)

# ======================
# CSV Logging
# ======================

with open(
    "outputs/training_log.csv",
    "w",
    newline=""
) as f:

    writer = csv.writer(f)

    writer.writerow([
        "epoch",
        "G_loss",
        "F_loss",
        "DX_loss",
        "DY_loss"
    ])

# ======================
# Datasets
# ======================

monet_ds = create_dataset(
    MONET_PATH,
    batch_size=1
)

photo_ds = create_dataset(
    PHOTO_PATH,
    batch_size=1
)

dataset = tf.data.Dataset.zip(
    (photo_ds, monet_ds)
)

print(
    "Datasets loaded successfully."
)

# Fixed image for visual tracking

sample_photo = next(
    iter(photo_ds.take(1))
)

# ======================
# Model
# ======================

cyclegan = CycleGAN()

cyclegan.compile(

    gen_g_optimizer=tf.keras.optimizers.Adam(
        2e-4,
        beta_1=0.5
    ),

    gen_f_optimizer=tf.keras.optimizers.Adam(
        2e-4,
        beta_1=0.5
    ),

    disc_x_optimizer=tf.keras.optimizers.Adam(
        2e-4,
        beta_1=0.5
    ),

    disc_y_optimizer=tf.keras.optimizers.Adam(
        2e-4,
        beta_1=0.5
    )
)

# ======================
# Checkpoints
# ======================

checkpoint, manager = create_checkpoint_manager(
    cyclegan
)

if manager.latest_checkpoint:

    checkpoint.restore(
        manager.latest_checkpoint
    )

    print(
        f"Restored from {manager.latest_checkpoint}"
    )

else:

    print(
        "Initializing from scratch."
    )

# ======================
# Training Loop
# ======================

for epoch in range(EPOCHS):

    print(
        f"\nEpoch {epoch+1}/{EPOCHS}"
    )

    epoch_start = time.time()

    progress_bar = tqdm(dataset)

    for batch in progress_bar:

        metrics = cyclegan.train_step(
            batch
        )

        progress_bar.set_postfix({
            "G": f"{float(metrics['G_loss']):.3f}",
            "F": f"{float(metrics['F_loss']):.3f}",
            "DX": f"{float(metrics['DX_loss']):.3f}",
            "DY": f"{float(metrics['DY_loss']):.3f}"
        })

    # Save checkpoint
    manager.save()

    print(
        f"Checkpoint saved for epoch {epoch+1}"
    )

    # Log losses
    with open(
        "outputs/training_log.csv",
        "a",
        newline=""
    ) as f:

        writer = csv.writer(f)

        writer.writerow([
            epoch + 1,
            float(metrics["G_loss"]),
            float(metrics["F_loss"]),
            float(metrics["DX_loss"]),
            float(metrics["DY_loss"])
        ])

    # Save sample image every N epochs
    if (epoch + 1) % SAVE_EVERY == 0:

        generate_image(
            cyclegan.generator_g,
            sample_photo,
            f"outputs/epoch_{epoch+1}.png"
        )

        print(
            f"Sample image saved: outputs/epoch_{epoch+1}.png"
        )

    print(
        f"Epoch time: {time.time()-epoch_start:.2f} sec"
    )

    print(
        f"G_loss={float(metrics['G_loss']):.3f} | "
        f"F_loss={float(metrics['F_loss']):.3f} | "
        f"DX_loss={float(metrics['DX_loss']):.3f} | "
        f"DY_loss={float(metrics['DY_loss']):.3f}"
    )

# ======================
# Final Output
# ======================

generate_image(
    cyclegan.generator_g,
    sample_photo,
    "outputs/final.png"
)

print(
    "\nTraining Complete."
)