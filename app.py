from __future__ import annotations

import os
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import joblib
import pandas as pd
from flask import Flask, flash, g, redirect, render_template, request, session, url_for
from werkzeug.security import check_password_hash, generate_password_hash

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "best_crop_model.pkl"
DB_PATH = BASE_DIR / "instance" / "app.db"


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def create_app() -> Flask:
    app = Flask(__name__, instance_relative_config=True)
    app.config["SECRET_KEY"] = os.environ.get("FLASK_SECRET_KEY", "dev-secret-change-me")
    app.config["DB_PATH"] = str(DB_PATH)

    (BASE_DIR / "instance").mkdir(parents=True, exist_ok=True)

    @app.before_request
    def open_db() -> None:
        g.db = sqlite3.connect(app.config["DB_PATH"])
        g.db.row_factory = sqlite3.Row

    @app.teardown_request
    def close_db(exc: Optional[BaseException]) -> None:
        db = getattr(g, "db", None)
        if db is not None:
            db.close()

    def init_db() -> None:
        db: sqlite3.Connection = g.db
        db.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT NOT NULL UNIQUE,
                password_hash TEXT NOT NULL,
                full_name TEXT,
                phone TEXT,
                location TEXT,
                farm_size_acres REAL,
                created_at TEXT NOT NULL
            )
            """
        )
        db.execute(
            """
            CREATE TABLE IF NOT EXISTS interactions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                n INTEGER NOT NULL,
                p INTEGER NOT NULL,
                k INTEGER NOT NULL,
                temperature REAL NOT NULL,
                humidity REAL NOT NULL,
                ph REAL NOT NULL,
                rainfall REAL NOT NULL,
                prediction TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY(user_id) REFERENCES users(id)
            )
            """
        )
        db.commit()

        # Lightweight "migration": add columns if DB existed already.
        existing_cols = {row["name"] for row in db.execute("PRAGMA table_info(users)").fetchall()}
        for col_def in (
            ("full_name", "TEXT"),
            ("phone", "TEXT"),
            ("location", "TEXT"),
            ("farm_size_acres", "REAL"),
        ):
            name, col_type = col_def
            if name not in existing_cols:
                db.execute(f"ALTER TABLE users ADD COLUMN {name} {col_type}")
        db.commit()

    def is_profile_complete(user_id: int) -> bool:
        db: sqlite3.Connection = g.db
        row = db.execute(
            "SELECT full_name, phone, location, farm_size_acres FROM users WHERE id = ?",
            (user_id,),
        ).fetchone()
        if row is None:
            return False
        return bool((row["full_name"] or "").strip()) and bool((row["location"] or "").strip())

    @dataclass(frozen=True)
    class Inputs:
        n: int
        p: int
        k: int
        temperature: float
        humidity: float
        ph: float
        rainfall: float

    def current_user_id() -> Optional[int]:
        uid = session.get("user_id")
        return int(uid) if uid is not None else None

    def require_login() -> int:
        uid = current_user_id()
        if uid is None:
            return redirect(url_for("login"))
        return uid

    def parse_inputs(form: dict[str, Any]) -> Inputs:
        n = int(form.get("n", 0))
        p = int(form.get("p", 0))
        k = int(form.get("k", 0))
        temperature = float(form.get("temperature", 0))
        humidity = float(form.get("humidity", 0))
        ph = float(form.get("ph", 0))
        rainfall = float(form.get("rainfall", 0))

        if not (0 <= n <= 140 and 0 <= p <= 145 and 0 <= k <= 205):
            raise ValueError("N/P/K values are out of expected range.")
        if not (0.0 <= temperature <= 50.0):
            raise ValueError("Temperature is out of expected range.")
        if not (0.0 <= humidity <= 100.0):
            raise ValueError("Humidity is out of expected range.")
        if not (0.0 <= ph <= 14.0):
            raise ValueError("pH value is out of expected range.")
        if not (0.0 <= rainfall <= 500.0):
            raise ValueError("Rainfall is out of expected range.")

        return Inputs(n=n, p=p, k=k, temperature=temperature, humidity=humidity, ph=ph, rainfall=rainfall)

    def load_model() -> Any:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(f"Model not found at: {MODEL_PATH}")
        return joblib.load(str(MODEL_PATH))

    @app.route("/")
    def index():
        if current_user_id() is not None:
            return redirect(url_for("dashboard"))
        return redirect(url_for("login"))

    @app.route("/register", methods=["GET", "POST"])
    def register():
        init_db()
        if request.method == "POST":
            username = (request.form.get("username") or "").strip()
            password = request.form.get("password") or ""

            if len(username) < 3:
                flash("Username must be at least 3 characters.", "danger")
                return render_template("register.html")
            if len(password) < 6:
                flash("Password must be at least 6 characters.", "danger")
                return render_template("register.html")

            db: sqlite3.Connection = g.db
            try:
                db.execute(
                    "INSERT INTO users (username, password_hash, created_at) VALUES (?, ?, ?)",
                    (username, generate_password_hash(password), utc_now_iso()),
                )
                db.commit()
            except sqlite3.IntegrityError:
                flash("That username is already taken.", "danger")
                return render_template("register.html")

            flash("Account created. Please log in.", "success")
            return redirect(url_for("login"))

        return render_template("register.html")

    @app.route("/login", methods=["GET", "POST"])
    def login():
        init_db()
        if request.method == "POST":
            username = (request.form.get("username") or "").strip()
            password = request.form.get("password") or ""

            db: sqlite3.Connection = g.db
            user = db.execute("SELECT id, username, password_hash FROM users WHERE username = ?", (username,)).fetchone()
            if user is None or not check_password_hash(user["password_hash"], password):
                flash("Invalid username or password.", "danger")
                return render_template("login.html")

            session.clear()
            session["user_id"] = int(user["id"])
            session["username"] = str(user["username"])
            flash("Logged in successfully.", "success")
            if not is_profile_complete(int(user["id"])):
                return redirect(url_for("onboarding"))
            return redirect(url_for("dashboard"))

        return render_template("login.html")

    @app.route("/logout", methods=["POST"])
    def logout():
        session.clear()
        flash("Logged out.", "info")
        return redirect(url_for("login"))

    @app.route("/dashboard", methods=["GET"])
    def dashboard():
        init_db()
        uid_or_redirect = require_login()
        if not isinstance(uid_or_redirect, int):
            return uid_or_redirect
        if not is_profile_complete(uid_or_redirect):
            return redirect(url_for("onboarding"))
        last_prediction = session.get("last_prediction")
        last_inputs = session.get("last_inputs")
        return render_template("dashboard.html", prediction=last_prediction, last_inputs=last_inputs)

    @app.route("/onboarding", methods=["GET", "POST"])
    def onboarding():
        init_db()
        uid_or_redirect = require_login()
        if not isinstance(uid_or_redirect, int):
            return uid_or_redirect

        db: sqlite3.Connection = g.db
        if request.method == "POST":
            full_name = (request.form.get("full_name") or "").strip()
            phone = (request.form.get("phone") or "").strip()
            location = (request.form.get("location") or "").strip()
            farm_size = (request.form.get("farm_size_acres") or "").strip()

            farm_size_value: Optional[float] = None
            if farm_size:
                try:
                    farm_size_value = float(farm_size)
                except ValueError:
                    flash("Farm size must be a number.", "danger")
                    return render_template("onboarding.html")

            if len(full_name) < 2:
                flash("Please enter your full name.", "danger")
                return render_template("onboarding.html")
            if len(location) < 2:
                flash("Please enter your location (village/city).", "danger")
                return render_template("onboarding.html")

            db.execute(
                """
                UPDATE users
                SET full_name = ?, phone = ?, location = ?, farm_size_acres = ?
                WHERE id = ?
                """,
                (full_name, phone or None, location, farm_size_value, uid_or_redirect),
            )
            db.commit()
            flash("Profile saved. You can start predicting now.", "success")
            return redirect(url_for("dashboard"))

        if is_profile_complete(uid_or_redirect):
            return redirect(url_for("dashboard"))

        return render_template("onboarding.html")

    @app.route("/predict", methods=["POST"])
    def predict():
        init_db()
        uid_or_redirect = require_login()
        if not isinstance(uid_or_redirect, int):
            return uid_or_redirect
        if not is_profile_complete(uid_or_redirect):
            return redirect(url_for("onboarding"))

        try:
            inputs = parse_inputs(request.form)  # type: ignore[arg-type]
            model = load_model()
            df = pd.DataFrame(
                [[inputs.n, inputs.p, inputs.k, inputs.temperature, inputs.humidity, inputs.ph, inputs.rainfall]],
                columns=["N", "P", "K", "temperature", "humidity", "ph", "rainfall"],
            )
            pred = model.predict(df)
            prediction = str(pred[0])
        except Exception as e:
            flash(f"Prediction failed: {e}", "danger")
            return redirect(url_for("dashboard"))

        db: sqlite3.Connection = g.db
        db.execute(
            """
            INSERT INTO interactions
            (user_id, n, p, k, temperature, humidity, ph, rainfall, prediction, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                uid_or_redirect,
                inputs.n,
                inputs.p,
                inputs.k,
                inputs.temperature,
                inputs.humidity,
                inputs.ph,
                inputs.rainfall,
                prediction,
                utc_now_iso(),
            ),
        )
        db.commit()

        session["last_prediction"] = prediction
        session["last_inputs"] = {
            "n": inputs.n,
            "p": inputs.p,
            "k": inputs.k,
            "temperature": inputs.temperature,
            "humidity": inputs.humidity,
            "ph": inputs.ph,
            "rainfall": inputs.rainfall,
        }

        return render_template(
            "dashboard.html",
            prediction=prediction,
            last_inputs=session.get("last_inputs"),
        )

    @app.route("/history")
    def history():
        init_db()
        uid_or_redirect = require_login()
        if not isinstance(uid_or_redirect, int):
            return uid_or_redirect

        db: sqlite3.Connection = g.db
        rows = db.execute(
            """
            SELECT n, p, k, temperature, humidity, ph, rainfall, prediction, created_at
            FROM interactions
            WHERE user_id = ?
            ORDER BY id DESC
            LIMIT 50
            """,
            (uid_or_redirect,),
        ).fetchall()

        return render_template("history.html", rows=rows)

    @app.get("/health")
    def health():
        init_db()
        return {"ok": True}

    return app


app = create_app()

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", "5000")), debug=True)
