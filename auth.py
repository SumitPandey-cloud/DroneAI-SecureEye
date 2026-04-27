from flask import Blueprint, render_template, request, \
                 redirect, url_for, session, flash

auth_bp = Blueprint("auth", __name__)

USERS = {
    "admin": "drone2026",
    "rajku": "secure123"
}

@auth_bp.route("/login", methods=["GET","POST"])
def login():
    if request.method == "POST":
        username = request.form.get("username","").strip()
        password = request.form.get("password","").strip()
        if username in USERS and USERS[username] == password:
            session["user"] = username
            return redirect("/loading")   # ✅ CHANGED HERE
        flash("Invalid credentials")
    return render_template("login.html")

@auth_bp.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("auth.login"))