"""Dedicated HTTP API client for Streamlit <-> Flask communication in APP_MODE=full_platform.

Streamlit never accesses PostgreSQL directly in full_platform mode; every user-scoped
action flows through /api/v1/* with short-lived Bearer JWTs and refresh rotation.
"""

from __future__ import annotations

from typing import Any, Optional

import requests

from core.config import get_config


class APIError(RuntimeError):
    """Structured error returned by the Flask REST API."""

    def __init__(self, status_code: int, message: str, error_code: str = "api_error") -> None:
        super().__init__(message)
        self.status_code = status_code
        self.message = message
        self.error_code = error_code


class PlatformAPIClient:
    """Thread-safe stateless HTTP client wrapper bound to explicit tokens."""

    def __init__(
        self,
        base_url: Optional[str] = None,
        access_token: Optional[str] = None,
        refresh_token: Optional[str] = None,
    ) -> None:
        self.base_url = (base_url or get_config().api_base_url).rstrip("/")
        self.access_token = access_token
        self.refresh_token = refresh_token

    def _headers(self) -> dict[str, str]:
        hdrs: dict[str, str] = {}
        if self.access_token:
            hdrs["Authorization"] = f"Bearer {self.access_token}"
        return hdrs

    def _request(self, method: str, path: str, retry_refresh: bool = True, **kwargs) -> requests.Response:
        url = f"{self.base_url}{path}"
        headers = {**self._headers(), **(kwargs.pop("headers", {}) or {})}
        timeout = kwargs.pop("timeout", 30)
        resp = requests.request(method, url, headers=headers, timeout=timeout, **kwargs)

        if resp.status_code == 401 and retry_refresh and self.refresh_token and path != "/api/v1/auth/refresh":
            try:
                ref_resp = requests.post(
                    f"{self.base_url}/api/v1/auth/refresh",
                    json={"refresh_token": self.refresh_token},
                    timeout=10,
                )
                if ref_resp.status_code == 200:
                    data = ref_resp.json()
                    self.access_token = data.get("access_token")
                    self.refresh_token = data.get("refresh_token")
                    return self._request(method, path, retry_refresh=False, headers=kwargs.get("headers"), **kwargs)
            except Exception:
                pass
        return resp

    def _json_or_raise(self, resp: requests.Response) -> dict[str, Any]:
        try:
            payload = resp.json()
        except Exception:
            payload = {"message": resp.text[:300]}
        if resp.status_code >= 400:
            raise APIError(
                resp.status_code,
                str(payload.get("message") or f"HTTP {resp.status_code}"),
                str(payload.get("error") or "api_error"),
            )
        return payload

    # --- Health & Auth ---

    def check_readiness(self) -> tuple[bool, dict[str, Any]]:
        try:
            r = requests.get(f"{self.base_url}/api/v1/ready", timeout=3)
            return r.status_code == 200, r.json()
        except Exception as exc:
            return False, {"status": "unreachable", "error": str(exc)}

    def register(self, email: str, password: str, full_name: str = "", lang: str = "en") -> dict[str, Any]:
        r = self._request(
            "POST",
            "/api/v1/auth/register",
            retry_refresh=False,
            json={"email": email, "password": password, "full_name": full_name, "preferred_ui_language": lang},
        )
        return self._json_or_raise(r)

    def login(self, email: str, password: str) -> dict[str, Any]:
        r = self._request("POST", "/api/v1/auth/login", retry_refresh=False, json={"email": email, "password": password})
        data = self._json_or_raise(r)
        self.access_token = data.get("access_token")
        self.refresh_token = data.get("refresh_token")
        return data

    def logout(self) -> None:
        try:
            self._request("POST", "/api/v1/auth/logout", retry_refresh=False)
        finally:
            self.access_token = None
            self.refresh_token = None

    def get_me(self) -> dict[str, Any]:
        return self._json_or_raise(self._request("GET", "/api/v1/auth/me"))["user"]

    def update_me(self, full_name: str, preferred_ui_language: str) -> dict[str, Any]:
        return self._json_or_raise(
            self._request("PATCH", "/api/v1/auth/me", json={"full_name": full_name, "preferred_ui_language": preferred_ui_language})
        )["user"]

    def change_password(self, current_password: str, new_password: str) -> dict[str, Any]:
        return self._json_or_raise(
            self._request("POST", "/api/v1/auth/change-password", json={"current_password": current_password, "new_password": new_password})
        )

    def delete_account(self, password: str) -> dict[str, Any]:
        return self._json_or_raise(self._request("DELETE", "/api/v1/auth/me", json={"password": password}))

    # --- Songs & Analyses ---

    def upload_song(self, file_bytes: bytes, filename: str, title: str, rights_confirmed: bool, tags: str = "") -> dict[str, Any]:
        r = self._request(
            "POST",
            "/api/v1/songs",
            files={"file": (filename, file_bytes)},
            data={"title": title, "rights_confirmed": "true" if rights_confirmed else "false", "tags": tags},
            timeout=60,
        )
        return self._json_or_raise(r)["song"]

    def list_songs(self, q: str = "", fmt: str = "") -> list[dict[str, Any]]:
        return self._json_or_raise(self._request("GET", "/api/v1/songs", params={"q": q, "format": fmt}))["songs"]

    def fetch_audio_bytes(self, song_id: str, asset_kind: str = "original") -> bytes:
        r = self._request("GET", f"/api/v1/songs/{song_id}/audio", params={"asset_kind": asset_kind}, timeout=60)
        if r.status_code >= 400:
            raise APIError(r.status_code, "Unable to stream private audio.")
        return r.content

    def delete_song(self, song_id: str) -> dict[str, Any]:
        return self._json_or_raise(self._request("DELETE", f"/api/v1/songs/{song_id}"))

    def submit_analysis(self, song_id: str, options: dict[str, Any]) -> dict[str, Any]:
        return self._json_or_raise(self._request("POST", f"/api/v1/songs/{song_id}/analyze", json=options))["job"]

    def submit_batch_files(self, files_tuples: list[tuple[str, bytes]], rights_confirmed: bool, title: str, profile: str) -> dict[str, Any]:
        files_payload = [("files", (fname, data)) for fname, data in files_tuples]
        r = self._request(
            "POST",
            "/api/v1/batch-analyze",
            files=files_payload,
            data={"rights_confirmed": "true" if rights_confirmed else "false", "title": title, "execution_profile": profile},
            timeout=90,
        )
        return self._json_or_raise(r)

    def submit_batch_songs(self, song_ids: list[str], options: dict[str, Any], title: str) -> dict[str, Any]:
        return self._json_or_raise(
            self._request("POST", "/api/v1/batch-analyze", json={"song_ids": song_ids, "title": title, **options})
        )

    def list_jobs(self) -> list[dict[str, Any]]:
        return self._json_or_raise(self._request("GET", "/api/v1/jobs"))["jobs"]

    def cancel_job(self, job_id: str) -> dict[str, Any]:
        return self._json_or_raise(self._request("POST", f"/api/v1/jobs/{job_id}/cancel"))["job"]

    def retry_job(self, job_id: str) -> dict[str, Any]:
        return self._json_or_raise(self._request("POST", f"/api/v1/jobs/{job_id}/retry"))["job"]

    def list_analysis_runs(self, song_id: str) -> list[dict[str, Any]]:
        return self._json_or_raise(self._request("GET", f"/api/v1/songs/{song_id}/analyses"))["runs"]

    def get_song_analysis(self, song_id: str, run_id: Optional[str] = None) -> dict[str, Any]:
        params = {"run_id": run_id} if run_id else {}
        return self._json_or_raise(self._request("GET", f"/api/v1/songs/{song_id}/analysis", params=params))

    # --- Playlists & Preferences ---

    def list_playlists(self) -> list[dict[str, Any]]:
        return self._json_or_raise(self._request("GET", "/api/v1/playlists"))["playlists"]

    def create_playlist(self, name: str, collection_type: str = "manual", description: str = "") -> dict[str, Any]:
        return self._json_or_raise(
            self._request("POST", "/api/v1/playlists", json={"name": name, "collection_type": collection_type, "description": description})
        )["playlist"]

    def add_track_to_playlist(self, playlist_id: str, song_id: str) -> dict[str, Any]:
        return self._json_or_raise(
            self._request("POST", f"/api/v1/playlists/{playlist_id}/tracks", json={"song_id": song_id})
        )["playlist"]

    def remove_track_from_playlist(self, playlist_id: str, song_id: str) -> dict[str, Any]:
        return self._json_or_raise(
            self._request("DELETE", f"/api/v1/playlists/{playlist_id}/tracks/{song_id}")
        )["playlist"]

    def delete_playlist(self, playlist_id: str) -> None:
        self._json_or_raise(self._request("DELETE", f"/api/v1/playlists/{playlist_id}"))

    # --- Reports ---

    def generate_report(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self._json_or_raise(self._request("POST", "/api/v1/reports", json=payload, timeout=90))["report"]

    def list_reports(self) -> list[dict[str, Any]]:
        return self._json_or_raise(self._request("GET", "/api/v1/reports"))["reports"]

    def download_report(self, report_id: str) -> bytes:
        r = self._request("GET", f"/api/v1/reports/{report_id}/download", timeout=60)
        if r.status_code >= 400:
            raise APIError(r.status_code, "Unable to download report.")
        return r.content

    def delete_report(self, report_id: str) -> None:
        self._json_or_raise(self._request("DELETE", f"/api/v1/reports/{report_id}"))

    # --- Admin ---

    def admin_stats(self) -> dict[str, Any]:
        return self._json_or_raise(self._request("GET", "/api/v1/admin/stats"))

    def admin_users(self) -> list[dict[str, Any]]:
        return self._json_or_raise(self._request("GET", "/api/v1/admin/users"))["users"]

    def admin_set_user_active(self, user_id: str, is_active: bool) -> dict[str, Any]:
        return self._json_or_raise(
            self._request("PATCH", f"/api/v1/admin/users/{user_id}/status", json={"is_active": is_active})
        )

    def admin_audit_logs(self) -> list[dict[str, Any]]:
        return self._json_or_raise(self._request("GET", "/api/v1/admin/audit-logs"))["audit_logs"]
