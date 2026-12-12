"""Consistent sanitized JSON error handling for the Flask REST API."""

from __future__ import annotations

from flask import Flask, jsonify
from werkzeug.exceptions import HTTPException


def register_error_handlers(app: Flask) -> None:
    @app.errorhandler(400)
    def handle_400(err):
        return jsonify({"error": "bad_request", "message": getattr(err, "description", "Invalid request.")}), 400

    @app.errorhandler(404)
    def handle_404(_err):
        return jsonify({"error": "not_found", "message": "Requested resource was not found."}), 404

    @app.errorhandler(413)
    def handle_413(_err):
        return jsonify({"error": "payload_too_large", "message": "Uploaded payload exceeds configured size limit."}), 413

    @app.errorhandler(HTTPException)
    def handle_http(err: HTTPException):
        return jsonify({"error": err.name.lower().replace(" ", "_"), "message": err.description}), err.code or 500

    @app.errorhandler(Exception)
    def handle_unexpected(_err: Exception):
        return jsonify({"error": "internal_server_error", "message": "An internal error occurred."}), 500
