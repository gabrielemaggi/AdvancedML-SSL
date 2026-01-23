import collections

import tensorflow as tf


def plot_class_distribution(dataset, class_names=None):
    counter = collections.Counter()
    for _, labels in dataset.unbatch():
        counter[int(labels.numpy())] += 1
    for k in sorted(counter):
        name = class_names[k] if class_names else str(k)
        print(f"Class {name}: {counter[k]} samples")
    return counter

def to_categorical(image, label):
    label = tf.one_hot(label, depth = 5)
    return image, label
