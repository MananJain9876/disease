import csv
from flask import Flask, render_template, request
import diseaseprediction

app = Flask(__name__)

# Load the new dataset headers
with open('templates/Testing.csv', newline='') as f:
    reader = csv.reader(f)
    features = next(reader)[:-1]  # Exclude target column

@app.route('/', methods=['GET'])
def home():
    return render_template('home.html', features=features)

@app.route('/disease_predict', methods=['POST'])
def predict():
    user_input = {}
    for feature in features:
        value = request.form.get(feature, "")
        if value:
            user_input[feature] = float(value) if value.replace('.', '', 1).isdigit() else value
    
    result = diseaseprediction.predict_metabolic_syndrome(user_input)
    return render_template('disease_predict.html', result=result, features=features)

if __name__ == '__main__':
    app.run(debug=True)
