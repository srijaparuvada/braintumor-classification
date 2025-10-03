from flask import Flask, request, jsonify, send_file
from keras.models import load_model
from keras.preprocessing import image
import numpy as np
from flask_cors import CORS
import os

app = Flask(__name__)
CORS(app)

# Check if model file exists
model_path = 'braintumor.h5'
if not os.path.exists(model_path):
    raise FileNotFoundError(f"Model file {model_path} not found!")

# Load the model
model = load_model(model_path)
print("Model loaded successfully!")

# Categories
labels = ['glioma_tumor', 'meningioma_tumor', 'no_tumor', 'pituitary_tumor']

@app.route('/predict', methods=['POST'])
def predict():
    try:
        print("Received prediction request")
        
        if 'file' not in request.files:
            print("No file in request")
            return jsonify({'result': 'No file uploaded'}), 400

        file = request.files['file']
        
        if file.filename == '':
            print("Empty filename")
            return jsonify({'result': 'No file selected'}), 400

        print(f"Processing file: {file.filename}")

        # Convert SpooledTemporaryFile to BytesIO
        file_bytes = file.read()
        from io import BytesIO
        image_bytes = BytesIO(file_bytes)

        # Process the image using BytesIO
        img = image.load_img(image_bytes, target_size=(150, 150))
        img_array = image.img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0)

        # Make prediction
        prediction = model.predict(img_array)
        predicted_class = labels[np.argmax(prediction[0])]
        print(f"Prediction successful: {predicted_class}")
        
        return jsonify({'result': predicted_class})

    except Exception as e:
        print(f"Error in predict route: {str(e)}")
        return jsonify({'result': f'Error processing image: {str(e)}'}), 500

@app.route('/')
def home():
    return '''
    <html>
        <body>
            <h1>Brain Tumor Classification API</h1>
            <p>API is running. Use the /predict endpoint for classification.</p>
        </body>
    </html>
    '''

if __name__ == '__main__':
    app.run(debug=True, port=5000)