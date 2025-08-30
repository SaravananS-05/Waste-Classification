from flask import Flask, request, render_template
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np
from io import BytesIO  # <-- Added for file handling

app = Flask(__name__)
model = load_model("best_model.h5")

@app.route("/")
def home():
    return render_template("index.html")  # HTML page with upload form

@app.route("/predict", methods=["POST"])
def predict():
    file = request.files['file']
    
    # Check if a file is uploaded
    if not file:
        return render_template("index.html", prediction="No file uploaded")
    
    # Convert uploaded file to BytesIO and load image
    img = image.load_img(BytesIO(file.read()), target_size=(256, 256))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)  # batch dimension
    img_array /= 255.0  # scale if needed

    prediction = model.predict(img_array)
    
    # Assuming binary classification: 0=organic, 1=recyclable
    if prediction[0][0] > 0.5:
        result = "Recyclable"
    else:
        result = "Organic"

    return render_template("index.html", prediction=result)

if __name__ == "__main__":
    app.run(debug=True)
