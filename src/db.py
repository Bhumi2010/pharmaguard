"""
PharmaGuard - Per-User Prediction History Storage (Supabase)
============================================================
Stores and retrieves ADR risk predictions scoped strictly by the
authenticated user's Supabase UUID (`user_id`), enforced by RLS.
"""

import json

from src.supabase_client import get_client


def save_prediction(user_id: str, patient: dict, result: dict) -> None:
    """Save a single prediction record scoped to the authenticated user's UUID."""
    uid = (user_id or "").strip()
    if not uid:
        raise ValueError("user_id must be a non-empty UUID")

    client = get_client()
    payload = {
        "user_id": uid,
        "drug_name": str(patient.get("drug_name", "")),
        "risk_level": str(result.get("risk_level", "")),
        "probability": float(result.get("probability", 0.0)),
        "interaction_detected": bool(result.get("interaction_detected", False)),
        "model_used": result.get("model_used"),
        "inputs_json": json.loads(json.dumps(patient, default=str)),
        "factors_json": [f for f, _ in result.get("contributing_factors", [])],
    }
    client.table("predictions").insert(payload).execute()


def get_history(user_id: str) -> list[dict]:
    """Return saved prediction records for user_id only, newest first."""
    uid = (user_id or "").strip()
    if not uid:
        return []

    client = get_client()
    resp = (
        client.table("predictions")
        .select(
            "id, user_id, created_at, drug_name, risk_level, probability, "
            "interaction_detected, model_used, inputs_json, factors_json"
        )
        .eq("user_id", uid)
        .order("created_at", desc=True)
        .execute()
    )
    rows = resp.data or []
    for row in rows:
        if isinstance(row.get("inputs_json"), dict):
            row["inputs_json"] = json.dumps(row["inputs_json"])
        if isinstance(row.get("factors_json"), list):
            row["factors_json"] = json.dumps(row["factors_json"])
    return rows


def delete_history(user_id: str) -> None:
    """Delete all saved prediction records belonging to user_id."""
    uid = (user_id or "").strip()
    if not uid:
        return

    client = get_client()
    client.table("predictions").delete().eq("user_id", uid).execute()
