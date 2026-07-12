"""AES-256-GCM encryption with key versioning for chatbot_agent.

Key naming convention in env: CA_ENCRYPTION_KEY_V<N>  (e.g. V1, V2)
Active version:               CA_ENCRYPTION_KEY_CURRENT (e.g. "v1")

Format stored in DB: base64(iv[12] + ciphertext + auth_tag[16])
Key version is stored separately in the key_version column.

Rotation: add new key env var + update CURRENT, keep old vars - never delete.
"""
from __future__ import annotations

import base64
import os

from cryptography.hazmat.primitives.ciphers.aead import AESGCM


def _load_keys() -> dict[str, bytes]:
    keys: dict[str, bytes] = {}
    for name, value in os.environ.items():
        if name.startswith("CA_ENCRYPTION_KEY_V"):
            version = name[len("CA_ENCRYPTION_KEY_"):].lower()  # "V1" → "v1"
            keys[version] = base64.b64decode(value)
    if not keys:
        raise RuntimeError(
            "No encryption keys found. Set CA_ENCRYPTION_KEY_V1 (and CA_ENCRYPTION_KEY_CURRENT)."
        )
    return keys


_KEYS: dict[str, bytes] = _load_keys()
_CURRENT_VERSION: str   = os.getenv("CA_ENCRYPTION_KEY_CURRENT", "v1").lower()

if _CURRENT_VERSION not in _KEYS:
    raise RuntimeError(
        f"CA_ENCRYPTION_KEY_CURRENT='{_CURRENT_VERSION}' has no matching key in env."
    )


def encrypt(text: str) -> tuple[str, str]:
    """Encrypt text. Returns (base64_token, key_version)."""
    iv  = os.urandom(12)
    ct  = AESGCM(_KEYS[_CURRENT_VERSION]).encrypt(iv, text.encode("utf-8"), None)
    return base64.b64encode(iv + ct).decode("ascii"), _CURRENT_VERSION


def decrypt(token: str, key_version: str) -> str:
    """Decrypt token using the key identified by key_version.

    Raises KeyError if key_version is unknown (key was deleted from env - never do this).
    Raises cryptography.exceptions.InvalidTag if token is corrupted or wrong key.
    """
    version = key_version.lower()
    if version not in _KEYS:
        raise KeyError(f"Key version '{version}' not found in env")
    data   = base64.b64decode(token)
    iv, ct = data[:12], data[12:]
    return AESGCM(_KEYS[version]).decrypt(iv, ct, None).decode("utf-8")
