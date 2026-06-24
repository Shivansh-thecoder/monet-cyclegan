import tensorflow as tf

IMG_SIZE = 256
AUTOTUNE = tf.data.AUTOTUNE


def normalize(image):
    """
    Convert image from [0,255] to [-1,1]
    """

    image = tf.cast(image, tf.float32)

    image = (image / 127.5) - 1.0 #mandatory normalization for generator

    return image


def load_image(image_path):
    """
    Read jpeg -> resize -> normalize
    """

    image = tf.io.read_file(image_path) #read image byte

    image = tf.image.decode_jpeg( #convert byte->tensor
        image,
        channels=3
    )

    image = tf.image.resize(
        image,
        [IMG_SIZE, IMG_SIZE]
    )

    image = normalize(image)

    return image


def random_jitter(image):
    """
    CycleGAN augmentation
    """

    image = tf.image.resize(
        image,
        [286, 286]
    )

    image = tf.image.random_crop(
        image,
        size=[256, 256, 3]
    )

    image = tf.image.random_flip_left_right(
        image
    )

    return image


def preprocess_train(image_path):

    image = load_image(image_path)

    image = random_jitter(image)

    return image


def preprocess_test(image_path):

    image = load_image(image_path)

    return image


def create_dataset(
    path_pattern,
    batch_size=1,
    training=True
):

    dataset = tf.data.Dataset.list_files(
        path_pattern
    )

    if training:

        dataset = dataset.map(
            preprocess_train,
            num_parallel_calls=AUTOTUNE
        )

        dataset = dataset.shuffle(
            1000
        )

    else:

        dataset = dataset.map(
            preprocess_test,
            num_parallel_calls=AUTOTUNE
        )

    dataset = dataset.batch(
        batch_size
    )

    dataset = dataset.prefetch( #cpu prepares the next batch while gpu is training the current batch
        AUTOTUNE
    )

    return dataset