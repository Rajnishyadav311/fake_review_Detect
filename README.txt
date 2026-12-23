FAKE PRODUCT REVIEW DETECTION - WEBSITE

FILES
- app.py: Flask backend; loads your trained model and serves predictions.
- fake_revew_model.pkl: your uploaded trained TF-IDF + Logistic Regression pipeline.
- templates/index.html: website layout.
- static/style.css: responsive styling.
- static/app.js: interactive navigation, prediction display and charts.
- history.json: created automatically after the first prediction.

RUN ON WINDOWS (VS CODE TERMINAL)
1. Open this folder in VS Code.
2. Recommended: use the same Python environment/version used to train the model.
3. Install dependencies:
   python -m pip install -r requirements.txt
4. Start the website:
   python app.py
5. Open this address in Chrome:
   http://127.0.0.1:5000

MODEL DETAILS FROM YOUR NOTEBOOK
- Pipeline: TfidfVectorizer + LogisticRegression
- TF-IDF: stop_words='english', max_features=15000, ngram_range=(1, 2)
- Labels: CG = Computer Generated; OR = Original
- Test accuracy recorded in notebook: 0.884876963 (88.49%)

IMPORTANT
The app uses your actual uploaded .pkl model for every prediction. Probability values are model class probabilities, not proof that a review is fake or genuine. The notebook saved the model with scikit-learn 1.6.1; this project pins that version to reduce pickle compatibility problems. If you use a different environment, install the matching scikit-learn version before loading the model.
Charts and counters show predictions made in this web app, not the entire training dataset. History is stored locally in history.json.
