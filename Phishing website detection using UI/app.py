from flask import Flask, render_template, request
import FeatureExtraction
import pickle
import pandas as pd

app = Flask(__name__)

@app.route('/')
def index():
    return render_template("home.html")

@app.route('/about')
def about():
    return render_template("about.html")

@app.route('/getURL', methods=['GET','POST'])
def getURL():
    if request.method == 'POST':
        url = request.form['url']

        # Extract features
        data = FeatureExtraction.getAttributess(url)

        # Keep only numeric columns
        data = data.select_dtypes(include=['int64','float64'])
        data = data.fillna(0)

        # Load feature order
        feature_columns = pickle.load(open("feature_columns.pkl", "rb"))

        # Reorder columns exactly like training
        data = data.reindex(columns=feature_columns, fill_value=0)

        # Load model
        RFmodel = pickle.load(open('RandomForestModel.sav', 'rb'))

        predicted_value = RFmodel.predict(data)

        if predicted_value[0] == 0:
            result = "Legitimate Website"
            color = "green"
        else:
            result = "Phishing Website"
            color = "red"

        return render_template("home.html", result=result, color=color)

if __name__ == "__main__":
    app.run(debug=True)