import tensorflow as tf


def create_checkpoint_manager(
    cyclegan,
    checkpoint_dir="checkpoints"
):

    checkpoint = tf.train.Checkpoint(
        generator_g=cyclegan.generator_g,
        generator_f=cyclegan.generator_f,
        discriminator_x=cyclegan.discriminator_x,
        discriminator_y=cyclegan.discriminator_y,

        gen_g_optimizer=cyclegan.gen_g_optimizer,
        gen_f_optimizer=cyclegan.gen_f_optimizer,

        disc_x_optimizer=cyclegan.disc_x_optimizer,
        disc_y_optimizer=cyclegan.disc_y_optimizer
    )

    manager = tf.train.CheckpointManager(
        checkpoint,
        checkpoint_dir,
        max_to_keep=5
    )

    return checkpoint, manager