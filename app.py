
import numpy as np
import pandas as pd
from flask import Flask, request, render_template
import pickle

app = Flask(__name__)


model = pickle.load(open('model.pkl', 'rb'))

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.form
        input_dict = {
            'Sadness': data.get('Sadness'),
            'Euphoric': data.get('Euphoric'),
            'Exhausted': data.get('Exhausted'),
            'Sleep dissorder': data.get('Sleep dissorder'),
            'Mood Swing': 1 if data.get('Mood Swing')=='Yes' else 0,
            'Suicidal thoughts': 1 if data.get('Suicidal thoughts')=='Yes' else 0,
            'Authority Respect': 1 if data.get('Authority Respect')=='Yes' else 0,
            'Nervous Break-down': 1 if data.get('Nervous Break-down')=='Yes' else 0,
            'Overthinking': 1 if data.get('Overthinking')=='Yes' else 0,
            'Sexual Activity': int(data.get('sexual_activity')),
            'Concentration': int(data.get('Concentration')),
            'Optimisim': int(data.get('Optimisim'))
        }
        input_df = pd.DataFrame([input_dict])
        prediction = model.predict(input_df)[0]
        label_map = {0:'Normal',1:'Bipolar Type-1',2:'Bipolar Type-2',3:'Depression'}
        result = label_map[prediction]
        return render_template('result.html', prediction_text=f"Predicted Diagnosis: {result}")
    except Exception as e:
        return render_template('result.html', prediction_text=f"Error occurred: {str(e)}")


if __name__ == '__main__':
    app.run(debug=True)
