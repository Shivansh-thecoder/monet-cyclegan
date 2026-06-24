import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import tempfile

from src.load_generator import load_generator
from src.inference import save_image

IMG_SIZE = 256

st.set_page_config(
    page_title="Monet Style Transfer",
    page_icon="🎨",
    layout="wide"
)

st.title("🎨 Monet Style Transfer")
st.write(
    "Upload a photo and convert it into a Monet-style painting."
)

@st.cache_resource
def get_generator():
    return load_generator()

generator = get_generator()

uploaded_file = st.file_uploader(
    "Upload an image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file:

    image = Image.open(
        uploaded_file
    ).convert("RGB")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Original Image")
        st.image(
            image,
            use_container_width=True
        )

    image_np = np.array(image)

    image_tf = tf.convert_to_tensor(
        image_np,
        dtype=tf.float32
    )

    image_tf = tf.image.resize(
        image_tf,
        [IMG_SIZE, IMG_SIZE]
    )

    image_tf = (image_tf / 127.5) - 1

    image_tf = tf.expand_dims(
        image_tf,
        axis=0
    )

    generated = generator(
        image_tf,
        training=False
    )[0]

    generated = (generated + 1.0) * 127.5

    generated = tf.clip_by_value(
        generated,
        0,
        255
    )

    generated = generated.numpy().astype(np.uint8)

    generated_image = Image.fromarray(
        generated
    )

    with col2:
        st.subheader("Monet Painting")
        st.image(
            generated_image,
            use_container_width=True
        )

    with tempfile.NamedTemporaryFile(
        delete=False,
        suffix=".png"
    ) as tmp:

        generated_image.save(
            tmp.name
        )

        st.download_button(
            "⬇ Download Painting",
            data=open(
                tmp.name,
                "rb"
            ).read(),
            file_name="monet_painting.png",
            mime="image/png"
        )