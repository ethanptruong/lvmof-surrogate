"""Compare archived scientific provenance without treating missing data as a match."""
from __future__ import annotations

from scientific_provenance import digest_json


def evaluation_identity_matches(evidence, current, schema_sha256):
    """Return evidence comparisons; these are identity checks, not validity scores."""
    archived = evidence.get("provenance") or {}
    current = current or {}

    def same_digest(key):
        first, second = archived.get(key), current.get(key)
        return bool(first and second and first == second)

    def same_structure(key):
        first, second = archived.get(key), current.get(key)
        return bool(isinstance(first, dict) and first and isinstance(second, dict)
                    and second and digest_json(first) == digest_json(second))

    return {
        "Dataset content": same_digest("data_sha256"),
        "Scientific code": same_digest("code_sha256"),
        "Feature schema": bool(schema_sha256 and evidence.get("schema_sha256") == schema_sha256),
        "Package environment": same_structure("environment"),
        "Descriptor resources": same_structure("external_resources"),
    }
