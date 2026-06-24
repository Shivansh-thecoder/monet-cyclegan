from src.data_loader import create_dataset

monet_ds = create_dataset(
    "data/monet_jpg/*.jpg"
)

sample = next(iter(monet_ds))

print(sample.shape)
print(sample.dtype)

import matplotlib.pyplot as plt

img = sample[0]

img = (img + 1) / 2

plt.imshow(img)
plt.axis("off")
plt.show()