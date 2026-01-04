import streamlit as st
import numpy as np
from ultralytics import YOLO
from PIL import Image
from io import BytesIO
import os

os.environ["YOLO_CONFIG_DIR"] = "/tmp/ultralytics"

def about():
    st.header("About")
    st.markdown(
        """
        To use, upload an image of one's conjunctiva or a peripheral blood smear taken through a Foldscope microscope. The application will analyze the image using a custom-trained YOLOv8 model to detect anemia and acute lymphoblastic leukemia. Use the sidebar to navigate between the anemia and leukemia demos.
        """
    )

def disclaimer():
    st.header("Disclaimer")
    st.markdown(
        """
        This application is for demonstration purposes only. Do not use it for medical diagnosis or treatment.
        Always consult a qualified healthcare professional for medical advice.
        """
    )

def demo_anemia():
    st.header("Anemia Demo")
    st.markdown(
        """
        This is a demo of the AI Foldscope application for anemia. Please upload an image of one's conjunctiva to begin.
        """
    )
    
    @st.cache_resource
    def load_model():
        return YOLO("best.onnx")  # custom trained model

    model = load_model()

    uploaded_file = st.file_uploader("Choose an Image", type=["png", "jpg", "jpeg", "gif", "bmp"])

    if uploaded_file is not None:
        try:
            #image = Image.open(uploaded_file)
            image_bytes = uploaded_file.read()
            image = Image.open(BytesIO(image_bytes)).convert("RGB")
            img_array = np.array(image)

        except Exception as e:
            st.error(f"Error opening image: {e}")
        else:
            if st.button("View"):
                st.image(image, width=700, caption="Original Image")
                st.write("class names", model.names)
                with st.spinner("Running YOLOv8..."):
                    #results = model(img_array, conf=0.5)
                    results = model(image, conf=0.3, verbose=False)
                    st.write(results)

                annotated = results[0].plot()
                st.image(annotated, caption="Detected Objects", use_column_width=True)

                for box in results[0].boxes:
                    cls_id = int(box.cls[0])
                    cls_name = model.names[cls_id]
                    st.write(f"Detected: {cls_name}")

def demo_luke():
    st.header("Leukemia Demo")
    st.markdown(
        """
        This is a demo of the AI Foldscope application for leukemia. Please upload an image of one's peripheral blood smear to begin. Use a Foldscope and a smartphone to capture the image.
        """
    )
    
    @st.cache_resource
    def load_model():
        return YOLO("best-luke.pt")  # custom trained model

    model = load_model()

    uploaded_file = st.file_uploader("Choose an Image", type=["png", "jpg", "jpeg", "gif", "bmp"])

    if uploaded_file is not None:
        try:
            #image = Image.open(uploaded_file)
            image_bytes = uploaded_file.read()
            image = Image.open(BytesIO(image_bytes)).convert("RGB")
            img_array = np.array(image)

        except Exception as e:
            st.error(f"Error opening image: {e}")
        else:
            if st.button("View"):
                st.image(image, width=700, caption="Original Image")
                st.write("class names", model.names)
                with st.spinner("Running YOLOv8..."):
                    #results = model(img_array, conf=0.5)
                    results = model(image, conf=0.3, verbose=False)
                    st.write(results)

                annotated = results[0].plot()
                st.image(annotated, caption="Detected Objects", use_column_width=True)

                for box in results[0].boxes:
                    cls_id = int(box.cls[0])
                    cls_name = model.names[cls_id]
                    st.write(f"Detected: {cls_name}")

PAGES = {
    "About": about,
    "Disclaimer": disclaimer,
    "Anemia Demo": demo_anemia,
    "Leukemia Demo": demo_luke,
}

st.sidebar.title("Navigation")
selection = st.sidebar.radio("Go to", list(PAGES.keys()))

st.title("AI Foldscope Application")
#st.header("Upload the File and View an Image")
#st.header("This application takes a picture as input and analyzes it using AI techniques.")

# Render selected page
PAGES[selection]()