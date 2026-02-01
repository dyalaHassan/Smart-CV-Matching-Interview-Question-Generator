# Task 3 - Recruitment Screening Portal (Flask)

## Folder structure

```
.../task3_portal/
  app.py
  utils.py
  requirements.txt
  templates/
  static/
  uploads/
  models/
```

## Put your saved artifacts in `models/`
Copy these files from your own VSCode project (the screenshot you sent):

- `tfidf_vectorizer.joblib`
- `kmeans_model.joblib`
- `cluster_names.json`
- `cluster_summary_table.csv`

> Note: DBSCAN cannot predict new points, so the portal uses KMeans for vacancy classification.

## Run

```bash
pip install -r requirements.txt
python app.py
```

Open: http://127.0.0.1:5000

## (Optional) Enable Gemini
Set an environment variable:

- Windows (PowerShell): `setx GEMINI_API_KEY "YOUR_KEY"`
- Mac/Linux: `export GEMINI_API_KEY="YOUR_KEY"`

If you do not set it, the chat page will still retrieve and display evidence, but will not call Gemini.
