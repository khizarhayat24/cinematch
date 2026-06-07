"""
app.py — CineMatch Flask App
Database: PostgreSQL (production) / SQLite (local dev)

Set env vars:
  DATABASE_URL = postgresql://user:pass@host:5432/cinematch   ← production
  SECRET_KEY   = your-secret-key

Local dev (no setup needed):
  Just run: python app.py  → uses cinematch.db (SQLite)
"""

import os
from flask import Flask, render_template, request, jsonify, redirect, url_for
from flask_login import LoginManager, login_user, logout_user, login_required, current_user
from models import db, bcrypt, User, Watchlist, WatchlistItem
from recommender import HybridRecommender
from dotenv import load_dotenv
load_dotenv()

def create_app():
    app = Flask(__name__)

    app.config["SECRET_KEY"] = os.environ.get("SECRET_KEY", "cinematch-dev-secret-key")

    # PostgreSQL in production, SQLite locally
    db_url = os.environ.get("DATABASE_URL")
    if db_url:
        # Heroku fix: postgres:// → postgresql://
        if db_url.startswith("postgres://"):
            db_url = db_url.replace("postgres://", "postgresql://", 1)
        app.config["SQLALCHEMY_DATABASE_URI"] = db_url
    else:
        basedir = os.path.abspath(os.path.dirname(__file__))
        app.config["SQLALCHEMY_DATABASE_URI"] = f"sqlite:///{os.path.join(basedir, 'cinematch.db')}"

    app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False

    db.init_app(app)
    bcrypt.init_app(app)

    login_manager = LoginManager(app)
    login_manager.login_view = "auth_page"

    @login_manager.user_loader
    def load_user(uid):
        return db.session.get(User, int(uid))

    with app.app_context():
        db.create_all()
        print(f"[DB] Using: {app.config['SQLALCHEMY_DATABASE_URI']}")

    return app

app = create_app()

# ── ML Engine ─────────────────────────────────────────────────────────────
print("[App] Loading recommendation engine...")
rec = HybridRecommender()
print("[App] Ready!")


# ══════════════════════════════════════════════════════════════════════════
#  PAGE ROUTES
# ══════════════════════════════════════════════════════════════════════════

@app.route("/")
def home():
    top_movies = rec.top_rated(top_n=12)
    genres     = rec.all_genres()
    return render_template("index.html", movies=top_movies, genres=genres)


@app.route("/auth")
def auth_page():
    if current_user.is_authenticated:
        return redirect(url_for("home"))
    return render_template("auth.html")


@app.route("/lists")
def public_lists():
    lists  = (Watchlist.query
              .filter_by(is_public=True)
              .order_by(Watchlist.created_at.desc())
              .all())
    genres = rec.all_genres()
    return render_template("lists.html", lists=lists, genres=genres)


@app.route("/profile")
@login_required
def profile():
    my_lists = (Watchlist.query
                .filter_by(user_id=current_user.id)
                .order_by(Watchlist.created_at.desc())
                .all())
    return render_template("profile.html", lists=my_lists)


# ══════════════════════════════════════════════════════════════════════════
#  AUTH API
# ══════════════════════════════════════════════════════════════════════════

@app.route("/api/signup", methods=["POST"])
def api_signup():
    data     = request.get_json()
    username = data.get("username", "").strip()
    password = data.get("password", "").strip()

    if not username or not password:
        return jsonify({"error": "Username aur password dono chahiye"}), 400
    if len(username) < 3:
        return jsonify({"error": "Username kam se kam 3 characters ka hona chahiye"}), 400
    if len(password) < 6:
        return jsonify({"error": "Password kam se kam 6 characters ka hona chahiye"}), 400
    if User.query.filter_by(username=username).first():
        return jsonify({"error": "Yeh username pehle se liya hua hai"}), 409

    user = User(username=username)
    user.set_password(password)
    db.session.add(user)
    db.session.commit()
    login_user(user, remember=True)
    return jsonify({"message": f"Welcome, {username}!", "user": user.to_dict()})


@app.route("/api/login", methods=["POST"])
def api_login():
    data     = request.get_json()
    username = data.get("username", "").strip()
    password = data.get("password", "").strip()

    user = User.query.filter_by(username=username).first()
    if not user or not user.check_password(password):
        return jsonify({"error": "Username ya password galat hai"}), 401

    login_user(user, remember=True)
    return jsonify({"message": f"Welcome back, {username}!", "user": user.to_dict()})


@app.route("/api/logout", methods=["POST"])
@login_required
def api_logout():
    logout_user()
    return jsonify({"message": "Logout ho gaye!"})


@app.route("/api/me")
def api_me():
    if current_user.is_authenticated:
        return jsonify({"user": current_user.to_dict(), "logged_in": True})
    return jsonify({"logged_in": False})


# ══════════════════════════════════════════════════════════════════════════
#  WATCHLIST API
# ══════════════════════════════════════════════════════════════════════════

@app.route("/api/watchlists", methods=["GET"])
@login_required
def get_my_watchlists():
    lists = Watchlist.query.filter_by(user_id=current_user.id).all()
    return jsonify({"watchlists": [w.to_dict() for w in lists]})


@app.route("/api/watchlists/public", methods=["GET"])
def get_public_watchlists():
    genre = request.args.get("genre", "")
    lists = (Watchlist.query
             .filter_by(is_public=True)
             .order_by(Watchlist.created_at.desc())
             .all())
    if genre:
        lists = [
            w for w in lists
            if any(genre.lower() in (i.movie_genres or "").lower() for i in w.items)
        ]
    return jsonify({"watchlists": [w.to_dict() for w in lists]})


@app.route("/api/watchlists", methods=["POST"])
@login_required
def create_watchlist():
    data = request.get_json()
    name = data.get("name", "").strip()
    if not name:
        return jsonify({"error": "List ka naam dena zaroori hai"}), 400

    wl = Watchlist(
        user_id     = current_user.id,
        name        = name,
        description = data.get("description", ""),
        is_public   = data.get("is_public", True),
    )
    db.session.add(wl)
    db.session.commit()
    return jsonify({"message": "List bana di!", "watchlist": wl.to_dict()}), 201


@app.route("/api/watchlists/<int:wl_id>", methods=["DELETE"])
@login_required
def delete_watchlist(wl_id):
    wl = db.session.get(Watchlist, wl_id)
    if not wl:
        return jsonify({"error": "List nahi mili"}), 404
    if wl.user_id != current_user.id:
        return jsonify({"error": "Yeh teri list nahi hai"}), 403
    db.session.delete(wl)
    db.session.commit()
    return jsonify({"message": "List delete ho gayi"})


@app.route("/api/watchlists/<int:wl_id>/add", methods=["POST"])
@login_required
def add_to_watchlist(wl_id):
    wl = db.session.get(Watchlist, wl_id)
    if not wl:
        return jsonify({"error": "List nahi mili"}), 404
    if wl.user_id != current_user.id:
        return jsonify({"error": "Yeh teri list nahi hai"}), 403

    data     = request.get_json()
    movie_id = data.get("movie_id")

    exists = WatchlistItem.query.filter_by(
        watchlist_id=wl_id, movie_id=movie_id
    ).first()
    if exists:
        return jsonify({"error": "Yeh movie pehle se list mein hai"}), 409

    item = WatchlistItem(
        watchlist_id = wl_id,
        movie_id     = movie_id,
        movie_title  = data.get("title", ""),
        movie_genres = data.get("genres", ""),
        movie_year   = data.get("year", 0),
        movie_emoji  = data.get("emoji", "🎬"),
    )
    db.session.add(item)
    db.session.commit()
    return jsonify({"message": f"'{item.movie_title}' list mein add ho gayi!"}), 201


@app.route("/api/watchlists/<int:wl_id>/remove/<int:movie_id>", methods=["DELETE"])
@login_required
def remove_from_watchlist(wl_id, movie_id):
    wl = db.session.get(Watchlist, wl_id)
    if not wl:
        return jsonify({"error": "List nahi mili"}), 404
    if wl.user_id != current_user.id:
        return jsonify({"error": "Yeh teri list nahi hai"}), 403
    item = WatchlistItem.query.filter_by(
        watchlist_id=wl_id, movie_id=movie_id
    ).first()
    if not item:
        return jsonify({"error": "Movie nahi mili"}), 404
    db.session.delete(item)
    db.session.commit()
    return jsonify({"message": "Movie remove ho gayi"})


# ══════════════════════════════════════════════════════════════════════════
#  MOVIE API
# ══════════════════════════════════════════════════════════════════════════

@app.route("/api/movies")
def api_movies():
    genre  = request.args.get("genre", "")
    movies = rec.top_rated(genre=genre, top_n=20)
    return jsonify({"movies": movies, "count": len(movies)})


@app.route("/api/search")
def api_search():
    query  = request.args.get("q", "").strip()
    genre  = request.args.get("genre", "").strip()
    results = rec.search(query=query, genre=genre)
    return jsonify({"results": results, "count": len(results)})


@app.route("/api/recommend")
def api_recommend():
    title = request.args.get("title", "").strip()
    if not title:
        return jsonify({"error": "Title missing"}), 400
    recs = rec.recommend(title=title, top_n=6)
    if not recs:
        return jsonify({"error": f"'{title}' nahi mila"}), 404
    return jsonify({"based_on": title, "recommendations": recs, "count": len(recs)})


@app.route("/api/genres")
def api_genres():
    return jsonify({"genres": rec.all_genres()})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(debug=False, host="0.0.0.0", port=port)