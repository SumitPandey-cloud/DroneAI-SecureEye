import sys, os, secrets, threading, traceback
from flask import Flask, render_template, redirect, url_for, session, jsonify

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

app = Flask(
    __name__,
    template_folder=BASE_DIR,  # the HTML pages sit next to this file
    static_folder=os.path.join(BASE_DIR, "static")
)
# Without FLASK_SECRET_KEY, everyone is logged out when the server restarts.
app.secret_key = os.environ.get("FLASK_SECRET_KEY") or secrets.token_hex(32)

# "stop" is the event that ends the newest detection thread.
system_state = {"running": False, "thread": None, "stop": None}

def run_detection(stop, previous=None):
    try:
        if previous is not None:
            previous.join()  # it may still be closing the camera
        if stop.is_set():
            return
        sys.path.insert(0, BASE_DIR)
        from combined_run import run_combined
        run_combined(stop)
    except Exception as e:
        print(f"[SYSTEM ERROR] {e}")
        traceback.print_exc()
    finally:
        if system_state["stop"] is stop:  # a newer run may have started
            system_state["running"] = False
        print("[SYSTEM] Detection stopped.")

from auth import auth_bp
from api  import api_bp

app.register_blueprint(auth_bp)
app.register_blueprint(api_bp, url_prefix="/api")

@app.route("/")
def index():
    if "user" not in session:
        return redirect(url_for("auth.login"))
    return redirect(url_for("dashboard"))

@app.route("/dashboard")
def dashboard():
    if "user" not in session:
        return redirect(url_for("auth.login"))
    return render_template("dashboard.html")

@app.route("/live")
def live():
    if "user" not in session:
        return redirect(url_for("auth.login"))
    return render_template("live.html")

@app.route("/alerts")
def alerts():
    if "user" not in session:
        return redirect(url_for("auth.login"))
    return render_template("alerts.html")

@app.route("/dataset")
def dataset():
    if "user" not in session:
        return redirect(url_for("auth.login"))
    return render_template("dataset.html")

@app.route("/statistics")
def statistics():
    if "user" not in session:
        return redirect(url_for("auth.login"))
    return render_template("statistics.html")


# ----------- ADDED ROUTES (AS REQUESTED) ----------- #

@app.route("/loading")
def loading():
    if "user" not in session:
        return redirect("/login")
    return render_template("loading.html")

@app.route("/about")
def about():
    if "user" not in session:
        return redirect("/login")
    return render_template("about.html")

@app.route("/manual")
def manual():
    if "user" not in session:
        return redirect("/login")
    return render_template("manual.html")

# -------------------------------------------------- #


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False, threaded=True)