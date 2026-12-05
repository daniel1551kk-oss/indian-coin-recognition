
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import os

st.set_page_config(
    page_title="Indian Coin Recognition",
    page_icon="🪙",
    layout="wide"
)

BINARY_MODEL_PATH = "models/coin_vs_noncoin_model.keras"
COIN_MODEL_PATH = "models/final_coin_model.keras"

CLASS_NAMES = ["1 Rupee", "2 Rupee", "5 Rupee", "10 Rupee"]

@st.cache_resource
def load_models():
    binary_model = tf.keras.models.load_model(BINARY_MODEL_PATH)
    coin_model = tf.keras.models.load_model(COIN_MODEL_PATH)
    return binary_model, coin_model

st.title("🪙 Indian Coin Recognition System")
st.write("Upload an image to identify Indian coin denominations.")

if not os.path.exists(BINARY_MODEL_PATH) or not os.path.exists(COIN_MODEL_PATH):
    st.error("Model files not found. Check your models folder.")
    st.stop()

try:
    binary_model, coin_model = load_models()
    st.success("Both trained models loaded successfully!")
except Exception as e:
    st.error(f"Unable to load models: {e}")
    st.stop()

uploaded_file = st.file_uploader(
    "Upload a coin image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.image(image, caption="Uploaded Image", width=350)

    if st.button("Recognize Coin"):

        with st.spinner("Analyzing image..."):

            resized_image = image.resize((224, 224))

            image_array = np.array(
                resized_image,
                dtype=np.float32
            )

            # Preprocessing for binary model
            binary_input = image_array / 255.0
            binary_input = np.expand_dims(binary_input, axis=0)

            # Preprocessing for MobileNetV2 classifier
            coin_input = tf.keras.applications.mobilenet_v2.preprocess_input(
                image_array.copy()
            )
            coin_input = np.expand_dims(coin_input, axis=0)

            # Binary coin/non-coin prediction
            binary_prediction = binary_model.predict(
                binary_input,
                verbose=0
            )

            binary_score = float(
                np.array(binary_prediction).reshape(-1)[0]
            )

            st.write(f"Binary model score: {binary_score:.4f}")

            if binary_score < 0.5:

                st.error(
                    "No coin detected. Please upload a valid coin image."
                )

            else:

                # Four-class denomination prediction
                coin_prediction = coin_model.predict(
                    coin_input,
                    verbose=0
                )

                probabilities = coin_prediction[0]

                predicted_index = int(np.argmax(probabilities))

                denomination = CLASS_NAMES[predicted_index]

                confidence = float(
                    probabilities[predicted_index]
                ) * 100

                st.success("Coin detected successfully!")

                st.subheader("Recognition Result")

                st.metric(
                    "Predicted Denomination",
                    denomination
                )

                st.metric(
                    "Classification Confidence",
                    f"{confidence:.2f}%"
                )

                st.subheader("All Class Probabilities")

                for name, probability in zip(
                    CLASS_NAMES,
                    probabilities
                ):
                    st.write(
                        f"{name}: {probability * 100:.2f}%"
                    )

st.divider()

st.caption(
    "Indian Coin Recognition System | MobileNetV2 Deep Learning"
)
