"""
PharmaGuard - Supabase Google OAuth (PKCE) Authentication
=========================================================
Handles Google OAuth URL generation, authorization-code exchange,
session restoration/refresh, and logout per Streamlit browser session.
"""

import secrets
import streamlit as st

from src.supabase_client import get_client, get_supabase_config


@st.cache_resource
def _pkce_store() -> dict[str, str]:
    """One-time server-side store mapping pkce_id -> code_verifier across OAuth redirects."""
    return {}


def get_google_login_url() -> str:
    """Start Supabase Google OAuth PKCE flow and return the authorization URL."""
    _, _, redirect_uri = get_supabase_config()
    client = get_client()
    pkce_id = secrets.token_urlsafe(16)
    callback_url = f"{redirect_uri.rstrip('/')}?pkce_id={pkce_id}"
    res = client.auth.sign_in_with_oauth(
        {
            "provider": "google",
            "options": {"redirect_to": callback_url},
        }
    )
    code_verifier = client.auth._storage.get_item(f"{client.auth._storage_key}-code-verifier")
    if code_verifier:
        _pkce_store()[pkce_id] = code_verifier
        _pkce_store()["__latest__"] = code_verifier
    return res.url


def exchange_oauth_code(auth_code: str, pkce_id: str | None = None) -> None:
    """Exchange the OAuth callback authorization code for a Supabase session."""
    client = get_client()
    params = {"auth_code": auth_code}
    store = _pkce_store()
    code_verifier = store.pop(pkce_id, None) if pkce_id else None
    if not code_verifier:
        code_verifier = store.pop("__latest__", None)
    if code_verifier:
        params["code_verifier"] = code_verifier
    res = client.auth.exchange_code_for_session(params)
    if not res or not res.session:
        raise RuntimeError("No session returned from Supabase.")
    st.session_state["sb_session"] = {
        "access_token": res.session.access_token,
        "refresh_token": res.session.refresh_token,
    }


def get_current_user():
    """Return the authenticated Supabase user, refreshing the session if needed."""
    client = get_client()
    session = client.auth.get_session()
    if not session:
        return None
    try:
        user_res = client.auth.get_user(session.access_token)
        if user_res and user_res.user:
            return user_res.user
    except Exception:
        try:
            refreshed = client.auth.refresh_session()
            if refreshed and refreshed.session and refreshed.user:
                st.session_state["sb_session"] = {
                    "access_token": refreshed.session.access_token,
                    "refresh_token": refreshed.session.refresh_token,
                }
                return refreshed.user
        except Exception:
            pass
    st.session_state.pop("sb_session", None)
    return None


def logout_user() -> None:
    """Sign out of Supabase and clear the current browser session state."""
    try:
        client = get_client()
        client.auth.sign_out()
    except Exception:
        pass
    for key in ("sb_session", "sb_client", "user_id", "user_email", "user_name"):
        st.session_state.pop(key, None)

