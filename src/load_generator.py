import tensorflow as tf

from src.cyclegan import CycleGAN
from src.checkpoints import create_checkpoint_manager


def load_generator():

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

    checkpoint, manager = create_checkpoint_manager(
        cyclegan
    )

    checkpoint.restore(
        manager.latest_checkpoint
    ).expect_partial()

    print(
        f"Loaded checkpoint: {manager.latest_checkpoint}"
    )

    return cyclegan.generator_g