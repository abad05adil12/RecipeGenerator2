from flask import Flask, render_template, request
import joblib

app = Flask(__name__)

model = joblib.load("recipe_model.pkl")

@app.route("/", methods=["GET", "POST"])
def home():

    prediction = ""
    steps = ""

    if request.method == "POST":

        user_input = request.form["recipe"]

        # predict category
        result = model.predict([user_input])
        prediction = result[0]

        # get steps from saved dictionary/model
        recipe_steps = joblib.load("recipe_steps.pkl")

        steps = recipe_steps.get(prediction, "No steps found for this category.")

    return render_template(
        "index.html",
        prediction=prediction,
        steps=steps
    )
    
if __name__ == "__main__":
    app.run(debug=True)