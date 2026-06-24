import tensorflow as tf

from src.generator import build_generator
from src.discriminator import build_discriminator

from src.losses import (
    generator_loss,
    discriminator_loss,
    cycle_consistency_loss,
    identity_loss
)


class CycleGAN(tf.keras.Model):

    def __init__(self):
        super().__init__()

        # Photo -> Monet
        self.generator_g = build_generator()

        # Monet -> Photo
        self.generator_f = build_generator()

        # Photo Discriminator
        self.discriminator_x = build_discriminator()

        # Monet Discriminator
        self.discriminator_y = build_discriminator()

    def compile(
        self,
        gen_g_optimizer,
        gen_f_optimizer,
        disc_x_optimizer,
        disc_y_optimizer
    ):
        super().compile()

        self.gen_g_optimizer = gen_g_optimizer
        self.gen_f_optimizer = gen_f_optimizer

        self.disc_x_optimizer = disc_x_optimizer
        self.disc_y_optimizer = disc_y_optimizer

    @tf.function
    def train_step(self, batch_data):

        real_x, real_y = batch_data

        with tf.GradientTape(persistent=True) as tape:

            # --------------------------
            # Forward Translation
            # --------------------------

            fake_y = self.generator_g(
                real_x,
                training=True
            )

            fake_x = self.generator_f(
                real_y,
                training=True
            )

            # --------------------------
            # Cycle Reconstruction
            # --------------------------

            cycled_x = self.generator_f(
                fake_y,
                training=True
            )

            cycled_y = self.generator_g(
                fake_x,
                training=True
            )

            # --------------------------
            # Identity Mapping
            # --------------------------

            same_x = self.generator_f(
                real_x,
                training=True
            )

            same_y = self.generator_g(
                real_y,
                training=True
            )

            # --------------------------
            # Discriminator Predictions
            # --------------------------

            disc_real_x = self.discriminator_x(
                real_x,
                training=True
            )

            disc_real_y = self.discriminator_y(
                real_y,
                training=True
            )

            disc_fake_x = self.discriminator_x(
                fake_x,
                training=True
            )

            disc_fake_y = self.discriminator_y(
                fake_y,
                training=True
            )

            # --------------------------
            # Generator Adversarial Loss
            # --------------------------

            gen_g_loss = generator_loss(
                disc_fake_y
            )

            gen_f_loss = generator_loss(
                disc_fake_x
            )

            # --------------------------
            # Cycle Consistency Loss
            # --------------------------

            total_cycle_loss = (
                cycle_consistency_loss(
                    real_x,
                    cycled_x
                )
                +
                cycle_consistency_loss(
                    real_y,
                    cycled_y
                )
            )

            # --------------------------
            # Identity Loss
            # --------------------------

            id_loss_g = identity_loss(
                real_y,
                same_y
            )

            id_loss_f = identity_loss(
                real_x,
                same_x
            )

            # --------------------------
            # Total Generator Losses
            # --------------------------

            total_gen_g_loss = (
                gen_g_loss
                + total_cycle_loss
                + id_loss_g
            )

            total_gen_f_loss = (
                gen_f_loss
                + total_cycle_loss
                + id_loss_f
            )

            # --------------------------
            # Discriminator Losses
            # --------------------------

            disc_x_loss = discriminator_loss(
                disc_real_x,
                disc_fake_x
            )

            disc_y_loss = discriminator_loss(
                disc_real_y,
                disc_fake_y
            )

        # --------------------------
        # Compute Gradients
        # --------------------------

        generator_g_gradients = tape.gradient(
            total_gen_g_loss,
            self.generator_g.trainable_variables
        )

        generator_f_gradients = tape.gradient(
            total_gen_f_loss,
            self.generator_f.trainable_variables
        )

        discriminator_x_gradients = tape.gradient(
            disc_x_loss,
            self.discriminator_x.trainable_variables
        )

        discriminator_y_gradients = tape.gradient(
            disc_y_loss,
            self.discriminator_y.trainable_variables
        )

        # --------------------------
        # Apply Gradients
        # --------------------------

        self.gen_g_optimizer.apply_gradients(
            zip(
                generator_g_gradients,
                self.generator_g.trainable_variables
            )
        )

        self.gen_f_optimizer.apply_gradients(
            zip(
                generator_f_gradients,
                self.generator_f.trainable_variables
            )
        )

        self.disc_x_optimizer.apply_gradients(
            zip(
                discriminator_x_gradients,
                self.discriminator_x.trainable_variables
            )
        )

        self.disc_y_optimizer.apply_gradients(
            zip(
                discriminator_y_gradients,
                self.discriminator_y.trainable_variables
            )
        )

        del tape

        return {
            "G_loss": total_gen_g_loss,
            "F_loss": total_gen_f_loss,
            "DX_loss": disc_x_loss,
            "DY_loss": disc_y_loss,
            "Cycle_loss": total_cycle_loss
        }


if __name__ == "__main__":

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

    print("CycleGAN initialized successfully!")