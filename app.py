from flask import Flask, request, jsonify
import tensorflow as tf
import numpy as np
import cv2

app = Flask(__name__)

# Load the trained model
model = tf.keras.models.load_model("acne_model.h5")
classes = ['none', 'mild', 'moderate', 'severe']

@app.route("/predict", methods=["POST"])
def predict():
    if 'file' not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    file = request.files['file']
    npimg = np.frombuffer(file.read(), np.uint8)
    img = cv2.imdecode(npimg, cv2.IMREAD_COLOR)

    # Preprocess
    img = cv2.resize(img, (224, 224))
    img = img.astype(np.float32) / 255.0
    img = np.expand_dims(img, axis=0)  # Shape: (1,224,224,3)

    # Predict
    preds = model.predict(img)
    class_id = np.argmax(preds, axis=1)[0]
    confidence = float(np.max(preds))

    return jsonify({
        "class": classes[class_id],
        "confidence": round(confidence, 2)
    })

if __name__ == "__main__":
    app.run(debug=True)
