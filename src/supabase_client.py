"""
PharmaGuard - Per-Session Supabase Client & Session Initialization
==================================================================
Each Streamlit browser session maintains its own isolated Supabase client
and PKCE OAuth session. Never shared across users.
"""

import os

from supabase import Client, ClientOptions, create_client
import streamlit as st


def get_supabase_config() -> tuple[str, str, str]:
    """Read Supabase URL, publishable/anon key, and OAuth redirect URI."""
    url = None
    key = None
    redirect_uri = None
    if "supabase" in st.secrets:
        url = st.secrets["supabase"].get("url")
        key = st.secrets["supabase"].get("key")
        redirect_uri = st.secrets["supabase"].get("redirect_uri")
    url = url or os.environ.get("SUPABASE_URL")
    key = key or os.environ.get("SUPABASE_KEY")
    redirect_uri = redirect_uri or os.environ.get("SUPABASE_REDIRECT_URI") or "http://localhost:8501"
    if not url or not key:
        raise RuntimeError("Supabase credentials are missing in .streamlit/secrets.toml [supabase].")
    return url, key, redirect_uri


def get_client() -> Client:
    """Return a per-browser-session Supabase client (never shared across users)."""
    if "sb_client" not in st.session_state:
        url, key, _ = get_supabase_config()
        options = ClientOptions(
            flow_type="pkce",
            auto_refresh_token=True,
            persist_session=True,
        )
        st.session_state["sb_client"] = create_client(url, key, options=options)

    client: Client = st.session_state["sb_client"]
    saved = st.session_state.get("sb_session")
    if saved and not client.auth.get_session():
        try:
            res = client.auth.set_session(saved["access_token"], saved["refresh_token"])
            if res and res.session:
                st.session_state["sb_session"] = {
                    "access_token": res.session.access_token,
                    "refresh_token": res.session.refresh_token,
                }
        except Exception:
            st.session_state.pop("sb_session", None)
    return client

