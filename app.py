
# 1. Import libraries
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

# 2. Load trained CNN model
model = tf.keras.models.load_model("mnist_cnn.keras")

# 3. Create web application
st.title("MNIST Digit Classifier")
st.write("Upload a handwritten digit image")

# 4. Upload image
upload_file = st.file_uploader(
    "Upload Image",
    type=["png", "jpg", "jpeg"]
)

# 5. Process uploaded image
if upload_file is not None:

    image = Image.open(upload_file).convert("L")

    st.image(image, caption="Uploaded Image")

    # Resize image to 28 x 28 pixels
    image = image.resize((28, 28))

    # 6. Convert image to NumPy array
    image_array = np.array(image)

    # Invert image colors
    image_array = 255 - image_array

    # 7. Normalize image
    image_array = image_array / 255.0

    # 8. Reshape image
    image_array = image_array.reshape(1, 28, 28, 1)

    # 9. Predict image
    prediction = model.predict(image_array)

    predict_digit = np.argmax(prediction[0])

    confidence = np.max(prediction[0]) * 100

    # 10. Display result
    st.success(f"Predicted Digit: {predict_digit}")

    st.write(f"Confidence: {confidence:.2f}%")
