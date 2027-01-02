import hmac
import os

from flask import Blueprint, render_template, request, \
                 redirect, url_for, session, flash

auth_bp = Blueprint("auth", __name__)

def _load_users(value):
    """Read "name:password,name:password" from the environment."""
    users = {}
    for entry in value.split(","):
        name, _, password = entry.strip().partition(":")
        if name and password:
            users[name] = password
    return users

USERS = _load_users(os.environ.get("SECUREEYE_USERS", ""))

@auth_bp.route("/login", methods=["GET","POST"])
def login():
    if request.method == "POST":
        username = request.form.get("username","").strip()
        password = request.form.get("password","").strip()
        if username in USERS and hmac.compare_digest(USERS[username].encode(), password.encode()):
            session["user"] = username
            return redirect("/loading")   # ✅ CHANGED HERE
        flash("Wrong username or password.")
    return render_template("login.html")

@auth_bp.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("auth.login"))