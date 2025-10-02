import cv2
import numpy as np
import streamlit as st
from tensorflow.keras.applications.mobilenet_v2 import (
    MobileNetV2,
    preprocess_input,
    decode_predictions
)
from PIL import Image

def load_model():

    return MobileNetV2(weights='imagenet')


def preprocess_image(image):

    img = np.array(image)
    img = cv2.resize(img, (244,244))
    img = preprocess_image(img)
    img = np.expand(img, axis=0)
    return img

def classify_image(model, image):

    try:
        processed_image = preprocess_image(image)
        predictions = model.predict(processed_image)
        decoded_preditions = decode_predictions(predictions, top=3)[0]
        return decoded_preditions
    
    except Exception as e:

        st.error(f"Error classifying image: {str(e)}")


def main():

    st.set_page_config(page_title="AI Image Classifier", page_icon="🖼", layout="centered")
    st.title("AI Image Classifier")
    st.write("Upload an image for classification")

    @st.cache_resource
    def load_cached_model():
        return load_model()
    
    model = load_cached_model()
    uploaded_file = st.file_uploader("Choose a image", type=['png','jpeg'])

    if uploaded_file is not None:
        image = st.image(
            uploaded_file, caption="uploaded Image",use_container_width=True
        )
        btn = st.button("Classify Image")

        if btn:
            with st.spinner("Analyzing Image..."):

                image = Image.open(uploaded_file)
                predictions = classify_image(model,image)

                if predictions:

                    st.subheader("Predictions")

                    for _,label,score in predictions:

                        st.write(f"**{label}**: {score:.2%}")

if __name__ == "__main__":
    main()
