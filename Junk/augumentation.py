import tensorflow as tf

def mix_up(images, labels, alpha=0.2):
    """
    Applies MixUp regularization to a batch of images and labels.
    """
    batch_size = tf.shape(images)[0]

    gamma_samples = tf.random.gamma(shape=[batch_size], alpha=alpha)
    beta_samples = tf.random.gamma(shape=[batch_size], alpha=alpha)
    lam = gamma_samples / (gamma_samples + beta_samples)

    lam_images = tf.reshape(lam, [batch_size, 1, 1, 1])
    lam_labels = tf.reshape(lam, [batch_size, 1])

    indices = tf.range(batch_size)
    shuffled_indices = tf.random.shuffle(indices)

    images_partner = tf.gather(images, shuffled_indices)
    labels_partner = tf.gather(labels, shuffled_indices)

    new_images = (lam_images * images) + ((1 - lam_images) * images_partner)
    new_labels = (lam_labels * labels) + ((1 - lam_labels) * labels_partner)

    return new_images, new_labels
