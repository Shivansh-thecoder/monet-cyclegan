import tensorflow as tf

loss_obj = tf.keras.losses.BinaryCrossentropy(
    from_logits=True
)

def generator_loss(fake_prediction):

    return loss_obj(
        tf.ones_like(fake_prediction),
        fake_prediction
    )

def discriminator_loss(
    real_prediction,
    fake_prediction
):

    real_loss = loss_obj(
        tf.ones_like(real_prediction),
        real_prediction
    )

    fake_loss = loss_obj(
        tf.zeros_like(fake_prediction),
        fake_prediction
    )

    total_loss = (
        real_loss +
        fake_loss
    )

    return total_loss * 0.5

def cycle_consistency_loss(
    real_image,
    cycled_image,
    lambda_cycle=10
):

    loss = tf.reduce_mean(
        tf.abs(
            real_image -
            cycled_image
        )
    )

    return lambda_cycle * loss

def identity_loss(
    real_image,
    same_image,
    lambda_cycle=10
):

    loss = tf.reduce_mean(
        tf.abs(
            real_image -
            same_image
        )
    )

    return lambda_cycle * 0.5 * loss

