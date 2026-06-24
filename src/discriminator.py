import tensorflow as tf
from tensorflow.keras import layers

from src.generator import InstanceNormalization

def discriminator_block(filters, size, apply_norm=True):

    initializer = tf.random_normal_initializer(
        0.0,
        0.02
    )

    result = tf.keras.Sequential()

    result.add(
        layers.Conv2D(
            filters,
            size,
            strides=2,
            padding="same",
            kernel_initializer=initializer,
            use_bias=False
        )
    )

    if apply_norm:
        result.add(
            InstanceNormalization()
        )

    result.add(
        layers.LeakyReLU(0.2)
    )

    return result

def build_discriminator():

    initializer = tf.random_normal_initializer(
        0.0,
        0.02
    )

    inputs = layers.Input(
        shape=[256,256,3]
    )

    x = inputs

    x = discriminator_block(
        64,
        4,
        apply_norm=False
    )(x)

    x = discriminator_block(
        128,
        4
    )(x)

    x = discriminator_block(
        256,
        4
    )(x)

    x = layers.Conv2D(
        512,
        4,
        strides=1,
        padding="same",
        kernel_initializer=initializer,
        use_bias=False
    )(x)

    x = InstanceNormalization()(x)

    x = layers.LeakyReLU(0.2)(x)

    outputs = layers.Conv2D(
        1,
        4,
        strides=1,
        padding="same",
        kernel_initializer=initializer
    )(x)

    return tf.keras.Model(
        inputs,
        outputs,
        name="PatchGAN_Discriminator"
    )

if __name__ == "__main__":

    discriminator = build_discriminator()

    discriminator.summary()

    sample = tf.random.normal(
        [1,256,256,3]
    )

    output = discriminator(sample)

    print(output.shape)