"""Shared state storage: Cloud Firestore when configured, otherwise a local JSON file.

Firestore is reached through its REST API with a service-account token (google-auth already comes
with the Gemini SDK), so no extra client library is needed. Each state document lives at
<collection>/<name> with one string field, "json". Every write is conditional on the document's
updateTime from the read, so concurrent server instances never overwrite each other: on a
conflict the read-modify-write is retried.

Configure with FIREBASE_SERVICE_ACCOUNT = the service-account key JSON (raw or base64).
"""
import base64
import contextvars
import json
import os
import threading
import time
from contextlib import contextmanager

import httpx

API = "https://firestore.googleapis.com/v1"
SCOPES = ["https://www.googleapis.com/auth/datastore"]
_file_lock = threading.Lock()
_auth_lock = threading.Lock()
_creds = {}  # service-account email -> google.oauth2 credentials
_seen = {}  # document name -> (read at, JSON text): what this instance last saw, for callers that accept max_age
_sandbox: contextvars.ContextVar = contextvars.ContextVar("sandbox", default=None)


class Conflict(Exception):
    """Someone else wrote the document between our read and our write."""


def _service_account():
    raw = os.getenv("FIREBASE_SERVICE_ACCOUNT", "").strip()
    if not raw:
        return None
    try:
        info = json.loads(raw if raw.startswith("{") else base64.b64decode(raw))
    except ValueError:
        return None
    return info if info.get("type") == "service_account" and info.get("project_id") else None


def backend():
    return "firestore" if _service_account() else "file"


def _token(info):
    from google.auth.transport.requests import Request
    from google.oauth2 import service_account

    key = info["client_email"]
    with _auth_lock:
        creds = _creds.get(key)
        if creds is None:
            creds = _creds[key] = service_account.Credentials.from_service_account_info(info, scopes=SCOPES)
        if not creds.valid:
            creds.refresh(Request())
        return creds.token


def _doc_url(info, name):
    db = os.getenv("FIRESTORE_DATABASE", "(default)")
    coll = os.getenv("FIRESTORE_COLLECTION", "reliefroute")
    return f"{API}/projects/{info['project_id']}/databases/{db}/documents/{coll}/{name}"


# ---- Firestore -----------------------------------------------------------------------
def _fs_read(info, name):
    r = httpx.get(_doc_url(info, name), headers={"Authorization": f"Bearer {_token(info)}"}, timeout=10)
    if r.status_code == 404:
        return None, None
    r.raise_for_status()
    doc = r.json()
    return json.loads(doc["fields"]["json"]["stringValue"]), doc["updateTime"]


def _fs_write(info, name, data, update_time):
    pre = {"currentDocument.updateTime": update_time} if update_time else {"currentDocument.exists": "false"}
    r = httpx.patch(_doc_url(info, name), params=pre, timeout=10,
                    headers={"Authorization": f"Bearer {_token(info)}"},
                    json={"fields": {"json": {"stringValue": json.dumps(data)}}})
    if r.status_code in (400, 409) and any(s in r.text for s in ("FAILED_PRECONDITION", "ALREADY_EXISTS", "ABORTED")):
        raise Conflict(name)
    r.raise_for_status()


# ---- local file ------------------------------------------------------------------------
def _file_read(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def _file_write(path, data):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f)


# ---- public API -------------------------------------------------------------------------
@contextmanager
def sandbox():
    """Inside this block every document lives in memory only: a drill runs the real code without touching
    (or reading) the real operation. Applies to this request alone."""
    token = _sandbox.set({})
    try:
        yield
    finally:
        _sandbox.reset(token)


def read(name, path, default, max_age=0):
    """Current state of document `name` (or default() if it does not exist yet).

    max_age: seconds this instance may reuse what it last saw. Pages poll every few seconds and Firestore's
    free tier has a daily read quota, so polls share reads; anything that decides or writes reads fresh."""
    box = _sandbox.get()
    if box is not None:
        return json.loads(box[name]) if name in box else default()
    info = _service_account()
    if not info:
        data = _file_read(path)
        return data if isinstance(data, dict) else default()
    seen = _seen.get(name)
    if max_age and seen and time.monotonic() - seen[0] < max_age:
        return json.loads(seen[1])
    data = _fs_read(info, name)[0]
    if not isinstance(data, dict):
        return default()
    _seen[name] = (time.monotonic(), json.dumps(data))
    return data


def update(name, path, default, mutate, retries=6):
    """Atomically read-modify-write document `name`. mutate(state) edits state in place; its
    return value is returned. Retries on concurrent writes; the file backend uses a process lock."""
    box = _sandbox.get()
    if box is not None:
        data = json.loads(box[name]) if name in box else default()
        result = mutate(data)
        box[name] = json.dumps(data)
        return result
    info = _service_account()
    if not info:
        with _file_lock:
            data = _file_read(path)
            data = data if isinstance(data, dict) else default()
            result = mutate(data)
            _file_write(path, data)
            return result
    for attempt in range(retries):
        data, stamp = _fs_read(info, name)
        data = data if isinstance(data, dict) else default()
        result = mutate(data)
        try:
            _fs_write(info, name, data, stamp)
            _seen[name] = (time.monotonic(), json.dumps(data))
            return result
        except Conflict:
            time.sleep(0.05 * (attempt + 1))
    raise RuntimeError(f"could not update {name}: too many concurrent writes")
