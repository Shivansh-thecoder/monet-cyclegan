import tensorflow as tf
from tensorflow.keras import layers

class InstanceNormalization(layers.Layer):

    def __init__(self, epsilon=1e-5):
        super().__init__()

        self.epsilon = epsilon

    def build(self, input_shape):

        self.scale = self.add_weight(
            name="scale",
            shape=(input_shape[-1],),
            initializer="ones",
            trainable=True
        )

        self.offset = self.add_weight(
            name="offset",
            shape=(input_shape[-1],),
            initializer="zeros",
            trainable=True
        )

    def call(self, x):

        mean, variance = tf.nn.moments(
            x,
            axes=[1, 2],
            keepdims=True
        )

        normalized = (
            x - mean
        ) / tf.sqrt(
            variance + self.epsilon
        )

        return (
            self.scale * normalized
            + self.offset
        )

def downsample(filters, size, apply_norm=True):

    initializer = tf.random_normal_initializer(
        mean=0.0,
        stddev=0.02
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
        layers.ReLU()
    )

    return result

def residual_block(x):

    initializer = tf.random_normal_initializer(
        0.0,
        0.02
    )

    input_tensor = x

    x = layers.Conv2D(
        filters=input_tensor.shape[-1],
        kernel_size=3,
        padding="same",
        kernel_initializer=initializer,
        use_bias=False
    )(x)

    x = InstanceNormalization()(x)

    x = layers.ReLU()(x)

    x = layers.Conv2D(
        filters=input_tensor.shape[-1],
        kernel_size=3,
        padding="same",
        kernel_initializer=initializer,
        use_bias=False
    )(x)

    x = InstanceNormalization()(x)

    x = layers.Add()(
        [input_tensor, x]
    )

    return x

def upsample(filters, size):

    initializer = tf.random_normal_initializer(
        0.0,
        0.02
    )

    result = tf.keras.Sequential()

    result.add(
        layers.Conv2DTranspose(
            filters,
            size,
            strides=2,
            padding="same",
            kernel_initializer=initializer,
            use_bias=False
        )
    )

    result.add(
        InstanceNormalization()
    )

    result.add(
        layers.ReLU()
    )

    return result

def build_generator():

    initializer = tf.random_normal_initializer(
        0.0,
        0.02
    )

    inputs = layers.Input(
        shape=[256, 256, 3]
    )

    x = inputs

    # Initial 7x7 Conv

    x = layers.Conv2D(
        64,
        kernel_size=7,
        padding="same",
        kernel_initializer=initializer,
        use_bias=False
    )(x)

    x = InstanceNormalization()(x)

    x = layers.ReLU()(x)

    # Downsampling

    x = downsample(
        128,
        3
    )(x)

    x = downsample(
        256,
        3
    )(x)

    # 9 Residual Blocks

    for _ in range(9):
        x = residual_block(x)

    # Upsampling

    x = upsample(
        128,
        3
    )(x)

    x = upsample(
        64,
        3
    )(x)

    # Final Output Layer

    outputs = layers.Conv2D(
        3,
        kernel_size=7,
        padding="same",
        kernel_initializer=initializer,
        activation="tanh"
    )(x)

    return tf.keras.Model(
        inputs,
        outputs,
        name="ResNet_Generator"
    )

if __name__ == "__main__":

    generator = build_generator()

    generator.summary()