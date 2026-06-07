"""
models.py — Database Models
Tables:
  users          → signup/login
  watchlists     → user ki named lists
  watchlist_items → movie ↔ watchlist
"""

from flask_sqlalchemy import SQLAlchemy
from flask_login import UserMixin
from flask_bcrypt import Bcrypt
from datetime import datetime

db     = Bcrypt_inst = None   # set in create_app
db     = SQLAlchemy()
bcrypt = Bcrypt()


# ── User ──────────────────────────────────────────────────────────────────
class User(UserMixin, db.Model):
    __tablename__ = "users"

    id         = db.Column(db.Integer, primary_key=True)
    username   = db.Column(db.String(50), unique=True, nullable=False)
    password   = db.Column(db.String(255), nullable=False)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)

    watchlists = db.relationship("Watchlist", backref="owner",
                                 lazy=True, cascade="all, delete-orphan")

    def set_password(self, raw):
        self.password = bcrypt.generate_password_hash(raw).decode("utf-8")

    def check_password(self, raw):
        return bcrypt.check_password_hash(self.password, raw)

    def to_dict(self):
        return {"id": self.id, "username": self.username}


# ── Watchlist ─────────────────────────────────────────────────────────────
class Watchlist(db.Model):
    __tablename__ = "watchlists"

    id          = db.Column(db.Integer, primary_key=True)
    user_id     = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=False)
    name        = db.Column(db.String(100), nullable=False)
    description = db.Column(db.String(255), default="")
    is_public   = db.Column(db.Boolean, default=True)   # dusre log dekh sakte hain
    created_at  = db.Column(db.DateTime, default=datetime.utcnow)

    items = db.relationship("WatchlistItem", backref="watchlist",
                            lazy=True, cascade="all, delete-orphan")

    def to_dict(self):
        return {
            "id":          self.id,
            "user_id":     self.user_id,
            "username":    self.owner.username,
            "name":        self.name,
            "description": self.description,
            "is_public":   self.is_public,
            "count":       len(self.items),
            "created_at":  self.created_at.strftime("%d %b %Y"),
            "movies":      [i.to_dict() for i in self.items],
        }


# ── WatchlistItem ─────────────────────────────────────────────────────────
class WatchlistItem(db.Model):
    __tablename__ = "watchlist_items"

    id           = db.Column(db.Integer, primary_key=True)
    watchlist_id = db.Column(db.Integer, db.ForeignKey("watchlists.id"), nullable=False)
    movie_id     = db.Column(db.Integer, nullable=False)
    movie_title  = db.Column(db.String(200), nullable=False)
    movie_genres = db.Column(db.String(200), default="")
    movie_year   = db.Column(db.Integer, default=0)
    movie_emoji  = db.Column(db.String(10), default="🎬")
    added_at     = db.Column(db.DateTime, default=datetime.utcnow)

    def to_dict(self):
        return {
            "id":          self.id,
            "movie_id":    self.movie_id,
            "title":       self.movie_title,
            "genres":      self.movie_genres,
            "year":        self.movie_year,
            "emoji":       self.movie_emoji,
            "added_at":    self.added_at.strftime("%d %b %Y"),
        }
