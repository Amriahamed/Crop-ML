# Crop Recommendation (Flask)

This project runs a **Crop Recommendation System** as a **Flask website** with:

- User **registration + login**
- Crop **prediction form**
- Per-user **prediction history** (stored in SQLite)

## Run locally (Windows / PowerShell)

From the project folder (`C:\Users\amrya\Desktop\Amry\Crop`):

```bash
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python app.py
```

Then open `http://127.0.0.1:5000` in your browser.

## Notes

- The app loads your trained model from `models/best_crop_model.pkl`.
- A local SQLite DB is created automatically at `instance/app.db` on first run.
- To change the Flask session secret key:
  - Set an environment variable named `FLASK_SECRET_KEY` before running.

