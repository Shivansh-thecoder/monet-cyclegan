import tensorflow as tf
import numpy as np
from PIL import Image

from src.load_generator import load_generator

IMG_SIZE = 256


def load_image(image_path):

    image = tf.io.read_file(image_path)

    image = tf.image.decode_jpeg(
        image,
        channels=3
    )

    image = tf.image.resize(
        image,
        [IMG_SIZE, IMG_SIZE]
    )

    image = tf.cast(
        image,
        tf.float32
    )

    image = (image / 127.5) - 1

    return image


def save_image(image_tensor, output_path):

    image_tensor = (image_tensor + 1.0) * 127.5

    image_tensor = tf.clip_by_value(
        image_tensor,
        0,
        255
    )

    image = image_tensor.numpy().astype(np.uint8)

    Image.fromarray(image).save(output_path)


def generate_image(
    generator,
    image_tensor,
    output_path
):

    generated = generator(
        image_tensor,
        training=False
    )

    save_image(
        generated[0],
        output_path
    )


if __name__ == "__main__":

    import glob
    import os

    os.makedirs(
        "outputs",
        exist_ok=True
    )

    # Load trained generator from checkpoint
    generator = load_generator()

    image_path = glob.glob(
        "data/photo_jpg/*.jpg"
    )[0]

    print("Using:", image_path)

    image = load_image(
        image_path
    )

    image = tf.expand_dims(
        image,
        axis=0
    )

    generate_image(
        generator,
        image,
        "outputs/test_output.png"
    )

    print("Image saved.")