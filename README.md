Input Image (256x256x3)

        ↓

7x7 Conv

        ↓

Downsample 64

        ↓

Downsample 128

        ↓

Downsample 256

        ↓

9 Residual Blocks

        ↓

Upsample 128

        ↓

Upsample 64

        ↓

7x7 Conv

        ↓

Tanh

        ↓

Output Image (256x256x3)



Generator Loss
    ↓
Fool discriminator

Discriminator Loss
    ↓
Catch generator

Cycle Loss
    ↓
Preserve content

Identity Loss
    ↓
Preserve colors/style