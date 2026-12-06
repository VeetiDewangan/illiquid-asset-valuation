"""Flask application factory for Credence."""

from __future__ import annotations

from flask import Flask

from credence.web.routes import web_bp
from credence.web.state import CredenceAppState, build_default_app_state


def create_app(state: CredenceAppState | None = None) -> Flask:
    """Create the Credence Flask app with one immutable startup calibration state."""
    if state is not None and not isinstance(state, CredenceAppState):
        raise TypeError(
            f"state must be a CredenceAppState instance or None, got {type(state).__name__}."
        )

    app_state = state if state is not None else build_default_app_state()
    app = Flask(__name__, template_folder="templates", static_folder="static")
    app.config["CREDENCE_STATE"] = app_state
    app.register_blueprint(web_bp)
    return app
