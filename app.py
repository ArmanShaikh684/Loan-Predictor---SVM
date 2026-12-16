import os
import pickle

import pandas as pd
from flask import Flask, jsonify, render_template_string, request

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "svm.pkl")

with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)

app = Flask(__name__)

# Column order the model was trained with
FEATURES = [
    "Gender", "Married", "Dependents", "Education", "Self_Employed",
    "ApplicantIncome", "CoapplicantIncome", "LoanAmount",
    "Loan_Amount_Term", "Credit_History", "Property_Area",
]

# Label encodings (alphabetical LabelEncoder style, as used in the Loan Prediction dataset)
GENDER = {"Female": 0, "Male": 1}
MARRIED = {"No": 0, "Yes": 1}
DEPENDENTS = {"0": 0, "1": 1, "2": 2, "3+": 3}
EDUCATION = {"Graduate": 0, "Not Graduate": 1}
SELF_EMPLOYED = {"No": 0, "Yes": 1}
PROPERTY_AREA = {"Rural": 0, "Semiurban": 1, "Urban": 2}

PAGE = """
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Loan Approval Predictor</title>
<style>
  body{font-family:system-ui,Arial,sans-serif;background:#f4f6fb;margin:0;padding:24px;color:#1f2937}
  .card{max-width:620px;margin:auto;background:#fff;padding:28px;border-radius:14px;box-shadow:0 4px 18px rgba(0,0,0,.08)}
  h1{margin-top:0;font-size:1.5rem}
  label{display:block;margin:14px 0 4px;font-weight:600;font-size:.9rem}
  input,select{width:100%;padding:10px;border:1px solid #cbd5e1;border-radius:8px;font-size:1rem;box-sizing:border-box}
  button{margin-top:22px;width:100%;padding:12px;background:#2563eb;color:#fff;border:0;border-radius:8px;font-size:1rem;cursor:pointer}
  button:hover{background:#1d4ed8}
  .result{margin-top:20px;padding:14px;border-radius:8px;font-weight:600;text-align:center}
  .ok{background:#dcfce7;color:#166534}.no{background:#fee2e2;color:#991b1b}.err{background:#fef3c7;color:#92400e}
  .grid{display:grid;grid-template-columns:1fr 1fr;gap:0 16px}
  @media(max-width:560px){.grid{grid-template-columns:1fr}}
</style>
</head>
<body>
<div class="card">
  <h1>Loan Approval Predictor</h1>
  <form method="post" action="/">
    <div class="grid">
      <div><label>Gender</label>
        <select name="Gender">{% for o in g %}<option {{ 'selected' if form.get('Gender')==o }}>{{o}}</option>{% endfor %}</select></div>
      <div><label>Married</label>
        <select name="Married">{% for o in m %}<option {{ 'selected' if form.get('Married')==o }}>{{o}}</option>{% endfor %}</select></div>
      <div><label>Dependents</label>
        <select name="Dependents">{% for o in d %}<option {{ 'selected' if form.get('Dependents')==o }}>{{o}}</option>{% endfor %}</select></div>
      <div><label>Education</label>
        <select name="Education">{% for o in e %}<option {{ 'selected' if form.get('Education')==o }}>{{o}}</option>{% endfor %}</select></div>
      <div><label>Self Employed</label>
        <select name="Self_Employed">{% for o in s %}<option {{ 'selected' if form.get('Self_Employed')==o }}>{{o}}</option>{% endfor %}</select></div>
      <div><label>Property Area</label>
        <select name="Property_Area">{% for o in p %}<option {{ 'selected' if form.get('Property_Area')==o }}>{{o}}</option>{% endfor %}</select></div>
      <div><label>Applicant Income</label>
        <input type="number" step="any" min="0" name="ApplicantIncome" value="{{ form.get('ApplicantIncome','') }}" required></div>
      <div><label>Coapplicant Income</label>
        <input type="number" step="any" min="0" name="CoapplicantIncome" value="{{ form.get('CoapplicantIncome','0') }}" required></div>
      <div><label>Loan Amount (in thousands)</label>
        <input type="number" step="any" min="0" name="LoanAmount" value="{{ form.get('LoanAmount','') }}" required></div>
      <div><label>Loan Term (months)</label>
        <input type="number" step="any" min="1" name="Loan_Amount_Term" value="{{ form.get('Loan_Amount_Term','360') }}" required></div>
    </div>
    <label>Credit History</label>
    <select name="Credit_History">
      <option value="1" {{ 'selected' if form.get('Credit_History')=='1' }}>Good (1)</option>
      <option value="0" {{ 'selected' if form.get('Credit_History')=='0' }}>Bad / none (0)</option>
    </select>
    <button type="submit">Predict</button>
  </form>
  {% if result %}<div class="result {{ css }}">{{ result }}</div>{% endif %}
</div>
</body>
</html>
"""


def build_row(data):
    """Convert raw (string) inputs into the numeric row the model expects."""
    row = {
        "Gender": GENDER[data["Gender"]],
        "Married": MARRIED[data["Married"]],
        "Dependents": DEPENDENTS[str(data["Dependents"])],
        "Education": EDUCATION[data["Education"]],
        "Self_Employed": SELF_EMPLOYED[data["Self_Employed"]],
        "ApplicantIncome": float(data["ApplicantIncome"]),
        "CoapplicantIncome": float(data["CoapplicantIncome"]),
        "LoanAmount": float(data["LoanAmount"]),
        "Loan_Amount_Term": float(data["Loan_Amount_Term"]),
        "Credit_History": float(data["Credit_History"]),
        "Property_Area": PROPERTY_AREA[data["Property_Area"]],
    }
    return pd.DataFrame([row], columns=FEATURES)


def predict(data):
    label = model.predict(build_row(data))[0]
    return "Approved" if label == "Y" else "Rejected"


@app.route("/", methods=["GET", "POST"])
def home():
    ctx = dict(
        g=GENDER, m=MARRIED, d=DEPENDENTS, e=EDUCATION, s=SELF_EMPLOYED,
        p=PROPERTY_AREA, form={}, result=None, css="",
    )
    if request.method == "POST":
        ctx["form"] = request.form
        try:
            outcome = predict(request.form)
            ctx["result"] = f"Loan {outcome}"
            ctx["css"] = "ok" if outcome == "Approved" else "no"
        except (KeyError, ValueError) as exc:
            ctx["result"] = f"Invalid input: {exc}"
            ctx["css"] = "err"
    return render_template_string(PAGE, **ctx)


@app.route("/predict", methods=["POST"])
def predict_api():
    """JSON API. Example body:
    {"Gender":"Male","Married":"Yes","Dependents":"0","Education":"Graduate",
     "Self_Employed":"No","ApplicantIncome":5000,"CoapplicantIncome":0,
     "LoanAmount":128,"Loan_Amount_Term":360,"Credit_History":1,
     "Property_Area":"Urban"}
    """
    data = request.get_json(silent=True) or {}
    missing = [f for f in FEATURES if f not in data]
    if missing:
        return jsonify(error=f"Missing fields: {missing}"), 400
    try:
        return jsonify(prediction=predict(data))
    except (KeyError, ValueError) as exc:
        return jsonify(error=f"Invalid value: {exc}"), 400


@app.route("/health")
def health():
    return jsonify(status="ok")


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))
