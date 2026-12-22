"""Verify Firebase ID tokens (Google sign-in, email + password) without any Google SDK.

Set FIREBASE_PROJECT_ID to turn this on. Tokens are RS256 JWTs signed by Google; we check the signature
against Google's published keys, plus issuer, audience, expiry and that the email is verified.
"""
import os

import jwt
from jwt import PyJWKClient

JWKS_URL = "https://www.googleapis.com/service_accounts/v1/jwk/securetoken@system.gserviceaccount.com"
_client = PyJWKClient(JWKS_URL, cache_keys=True, lifespan=3600)


def project_id() -> str:
    return os.getenv("FIREBASE_PROJECT_ID", "").strip()


def enabled() -> bool:
    return bool(project_id())


def _key_for(token: str):
    return _client.get_signing_key_from_jwt(token).key


def verify(token: str) -> dict | None:
    """Return the token's claims, or None if it is not a valid, verified Firebase token."""
    pid = project_id()
    if not pid or not token:
        return None
    try:
        claims = jwt.decode(token, _key_for(token), algorithms=["RS256"], audience=pid,
                            issuer=f"https://securetoken.google.com/{pid}")
    except Exception:
        return None
    if not claims.get("sub") or not claims.get("email") or claims.get("email_verified") is not True:
        return None   # unverified emails must never be linked to an existing account
    return claims
