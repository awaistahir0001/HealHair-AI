from flask import Flask, render_template, request, jsonify
from inference_resnet import load_ensemble, read_and_preprocess, predict_ensemble
from rag_recommendation import generate_recommendation

app = Flask(__name__)

# load models once when the server starts
print("Loading ResNet50 ensemble...")
ENSEMBLE_MODELS = load_ensemble()
print("Done loading models.")

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/about")
def about():
    return render_template("about.html")


@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return jsonify({"error": "No image uploaded"}), 400

    file = request.files["image"]

    # read + preprocess image
    _, img_tensor = read_and_preprocess(file)

    # run ensemble prediction
    result = predict_ensemble(ENSEMBLE_MODELS, img_tensor)

    return jsonify(result)


@app.route("/recommend", methods=["POST"])
def recommend():
    data = request.get_json()

    # keep original text casing; RAG will handle normalization
    diagnosis = data.get("diagnosis", "")
    description = data.get("description", "")

    # Pass text into RAG-based recommendation model
    rec_text = generate_recommendation(diagnosis, description)

    return jsonify({"recommendation": rec_text})


if __name__ == "__main__":
    # debug=True for development only
    app.run(debug=True)
