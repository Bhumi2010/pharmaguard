
"""
PharmaGuard - Supabase Client & Session Management

Creates one Supabase client per Streamlit browser session.
Supports unauthenticated initialization, Google OAuth sessions,
JWT restoration, and token refresh.
"""

import os
import streamlit as st

from supabase import Client, ClientOptions, create_client


def get_supabase_config() -> tuple[str, str, str]:
    """Load Supabase credentials and OAuth redirect URI."""

    url = None
    key = None
    redirect_uri = None

    if "supabase" in st.secrets:
        config = st.secrets["supabase"]
        url = config.get("url")
        key = config.get("key")
        redirect_uri = config.get("redirect_uri")

    url = url or os.environ.get("SUPABASE_URL")
    key = key or os.environ.get("SUPABASE_KEY")

    redirect_uri = (
        redirect_uri
        or os.environ.get("SUPABASE_REDIRECT_URI")
        or "http://localhost:8501"
    )

    if not url or not key:
        raise RuntimeError(
            "Supabase credentials are missing. "
            "Configure [supabase] in .streamlit/secrets.toml."
        )

    return url, key, redirect_uri


def _save_session(session) -> None:
    """Persist the current Supabase tokens in Streamlit session state."""

    if not session:
        return

    st.session_state["sb_session"] = {
        "access_token": session.access_token,
        "refresh_token": session.refresh_token,
    }


def get_client() -> Client:
    """
    Return the current browser session's Supabase client.

    IMPORTANT:
    This function must also work before login because
    Google OAuth requires a client to initiate authentication.
    """

    if "sb_client" not in st.session_state:

        url, key, _ = get_supabase_config()

        options = ClientOptions(
            flow_type="pkce",
            auto_refresh_token=True,
            persist_session=True,
        )

        st.session_state["sb_client"] = create_client(
            url,
            key,
            options=options,
        )

    client: Client = st.session_state["sb_client"]

    url, key, _ = get_supabase_config()

    saved = st.session_state.get("sb_session")

    session = client.auth.get_session()

    # Restore the saved session when necessary.
    if saved and (
        not session
        or session.access_token != saved["access_token"]
    ):
        try:
            response = client.auth.set_session(
                saved["access_token"],
                saved["refresh_token"],
            )

            if response and response.session:
                session = response.session
                _save_session(session)

        except Exception:
            # Do not crash the application before login.
            st.session_state.pop("sb_session", None)
            session = None

    elif session:
        # Synchronize potentially refreshed tokens.
        _save_session(session)

    # Attach the authenticated JWT to PostgREST requests.
    if session and session.access_token:
        client.postgrest.auth(session.access_token)
    else:
        # Unauthenticated requests use the public/anon key.
        # RLS will still prevent unauthorized database access.
        client.postgrest.auth(key)

    return client
