#1.  import laibraries
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image, ImageOps

#2. load trained CNN model

model = tf.keras.models. load_model("mnist_cnn.keras")
#3. create webapplication
st.title("MNIST Digit Classifier")
st.write("Upload a handwriten digit image")

#4. Upload image
upload_file = st.file_uploader(
  "Upload Image",
  type = ["png","jpg","jpeg"]
)

#5. Process Uploaded Image
if upload_file is not None:
  image = Image.open(upload_file).convert("L")
  st.image(image,caption="Uploaded Image")
  image = image.resize((28,28))
  #Convert image to NumPy array
  image_array = np.array(image)

  #6. Convert IMage To Array
  image_array = 255 - image_array
  
  #7. Normalize Image
  image_array = image_array/255.0
  
  #8. Reshape Image
  image_array = image_array.reshape(1,28,28,1)
  
  #9. Prediction Image
  prediction = model.predict(image_array)
  predict_digit = np.argmax(prediction)*100
  
  #10. Display Result
  st.success(f"Predicted Digit:{predict_digit}")
  st.write(f"Confidence: {confidence:.2f}%")

