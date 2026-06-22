import tensorflow as tf
from tqdm import tqdm
import os

from data_loader import create_dataset
from cyclegan import CycleGAN
from checkpoints import create_checkpoint_manager


# ======================
# Configuration
# ======================

EPOCHS = 5

MONET_PATH = "data/monet_jpg/*.jpg"
PHOTO_PATH = "data/photo_jpg/*.jpg"

os.makedirs("outputs", exist_ok=True)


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

    progress_bar = tqdm(dataset)

    for batch in progress_bar:

        metrics = cyclegan.train_step(
            batch
        )

        progress_bar.set_postfix({
            "G": float(metrics["G_loss"]),
            "F": float(metrics["F_loss"]),
            "DX": float(metrics["DX_loss"]),
            "DY": float(metrics["DY_loss"])
        })

    manager.save()

    print(
        f"Checkpoint saved for epoch {epoch+1}"
    )

print("\nTraining Complete.")