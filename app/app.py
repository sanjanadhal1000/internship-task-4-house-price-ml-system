from flask import Flask, render_template, request
import pickle
import pandas as pd

app = Flask(__name__)

# Load trained model
MODEL_PATH = "../models/house_price_model_v1.pkl"

with open(MODEL_PATH, "rb") as f:
    model_data = pickle.load(f)

model = model_data["model"]
features_used = model_data["features_used"]

@app.route("/", methods=["GET", "POST"])
def index():
    predicted_price = None
    error_msg = None  # For validation errors

    if request.method == "POST":
        try:
            # Read input
            area = float(request.form.get("Area", 0))
            bedrooms = int(request.form.get("Bedrooms", 0))
            bathrooms = int(request.form.get("Bathrooms", 0))
            age = int(request.form.get("Age", 0))
            location = request.form.get("Location", "").strip()

            # Validation
            if area <= 0:
                error_msg = "Error: Area must be positive."
            elif bedrooms <= 0:
                error_msg = "Error: Bedrooms must be positive."
            elif bathrooms <= 0:
                error_msg = "Error: Bathrooms must be positive."
            elif age < 0:
                error_msg = "Error: Age cannot be negative."
            elif f"Location_{location}" not in features_used:
                error_msg = f"Error: Location '{location}' not recognized."

            # If all valid, make prediction
            if not error_msg:
                input_data = pd.DataFrame([[0] * len(features_used)], columns=features_used)
                input_data["Area"] = area
                input_data["Bedrooms"] = bedrooms
                input_data["Bathrooms"] = bathrooms
                input_data["Age"] = age
                input_data[f"Location_{location}"] = 1

                predicted_price = round(model.predict(input_data)[0], 2)

        except ValueError:
            error_msg = "Error: Please enter valid numbers for all fields."

    return render_template("index.html", predicted_price=predicted_price, error_msg=error_msg)

if __name__ == "__main__":
    app.run(debug=True)
