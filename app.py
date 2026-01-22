from flask import Flask, render_template, request
import joblib
import numpy as np
import os

app = Flask(__name__)

# Load the saved model
# We point to the 'model' folder where your .pkl file is located
model_path = os.path.join('model', 'house_price_model.pkl')
model = joblib.load(model_path)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    # Collect input features from the form
    input_features = [float(x) for x in request.form.values()]
    final_features = [np.array(input_features)]
    
    # Make prediction
    prediction = model.predict(final_features)
    output = round(prediction[0], 2)

    return render_template('index.html', 
                           prediction_text=f'Estimated House Price: ${output:,}')

if __name__ == "__main__":
    app.run(debug=True)