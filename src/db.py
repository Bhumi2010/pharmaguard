
"""
PharmaGuard - Secure Prediction History Storage

All database operations use the authenticated Supabase session.
RLS remains enabled and enforces user-level data isolation.
"""

import json

from src.supabase_client import get_client


def _get_authenticated_client(user_id: str):
    """
    Return an authenticated client only if the current
    Supabase user matches the requested user_id.
    """

    uid = str(user_id or "").strip()

    if not uid:
        raise ValueError("A valid user UUID is required.")

    client = get_client()

    session = client.auth.get_session()

    if not session or not session.access_token:
        raise RuntimeError(
            "No authenticated Supabase session. "
            "Please sign in again using Google."
        )

    # Verify the actual Supabase session identity.
    session_user = session.user

    if not session_user:
        raise RuntimeError(
            "Supabase session does not contain a user."
        )

    authenticated_uid = str(session_user.id)

    if authenticated_uid != uid:
        raise PermissionError(
            "Authenticated user UUID does not match "
            "the requested prediction owner."
        )

    # Ensure PostgREST receives the current JWT.
    client.postgrest.auth(session.access_token)

    return client


def save_prediction(
    user_id: str,
    patient: dict,
    result: dict,
) -> None:
    """Save one prediction under the authenticated user."""

    client = _get_authenticated_client(user_id)

    payload = {
        "user_id": str(user_id),
        "drug_name": str(patient.get("drug_name", "")),
        "risk_level": str(result.get("risk_level", "")),
        "probability": float(result.get("probability", 0.0)),
        "interaction_detected": bool(
            result.get("interaction_detected", False)
        ),
        "model_used": result.get("model_used"),
        "inputs_json": json.loads(
            json.dumps(patient, default=str)
        ),
        "factors_json": [
            factor
            for factor, _ in result.get(
                "contributing_factors", []
            )
        ],
    }

    # Save prediction. Supabase RLS validates auth.uid().
    response = (
        client.table("predictions")
        .insert(payload)
        .execute()
    )

    if not response.data:
        raise RuntimeError(
            "Prediction was not saved to Supabase."
        )


def get_history(user_id: str) -> list[dict]:
    """Retrieve only the authenticated user's predictions."""

    client = _get_authenticated_client(user_id)

    response = (
        client.table("predictions")
        .select(
            "id, user_id, created_at, drug_name, "
            "risk_level, probability, interaction_detected, "
            "model_used, inputs_json, factors_json"
        )
        .eq("user_id", str(user_id))
        .order("created_at", desc=True)
        .execute()
    )

    rows = response.data or []

    # Maintain compatibility with the existing Streamlit UI.
    for row in rows:

        if isinstance(row.get("inputs_json"), dict):
            row["inputs_json"] = json.dumps(
                row["inputs_json"]
            )

        if isinstance(row.get("factors_json"), list):
            row["factors_json"] = json.dumps(
                row["factors_json"]
            )

    return rows


def delete_history(user_id: str) -> None:
    """Delete only the authenticated user's predictions."""

    client = _get_authenticated_client(user_id)

    (
        client.table("predictions")
        .delete()
        .eq("user_id", str(user_id))
        .execute()
    )
