import streamlit as st
from ultralytics import YOLO
from PIL import Image

st.title("That's Not a Real Dog")
model = YOLO('model_to_test/best.pt')

uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption='Uploaded Image', use_column_width=True)

    results = model(image)

    probs = results[0].probs
    top1_index = probs.top1
    class_name = results[0].names[top1_index]
    confidence = probs.top1conf.item()

    st.header(f"Verdict: {class_name}")
    st.write(f"Confidence: {confidence:.2%}")

    if class_name == "fake_dog":
        st.error("That's not a real dog!")
    elif class_name == "real_dog":
        st.success("That's a real dog!'")
    else:
        st.info("That's not a dog at all!'")
