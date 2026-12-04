"""Create missing Qdrant collections and indexes. Refuse incompatible existing schemas."""
from __future__ import annotations

import json
import os
from urllib.error import HTTPError
from urllib.request import Request, urlopen


def layouts(style_size: int) -> dict:
    if style_size not in (768, 1024):
        raise ValueError("AGM_STYLE_VECTOR_SIZE must be 768 or 1024")
    common = {"asset_id": "keyword", "shoot_id": "keyword", "split_lock": "keyword"}
    identity = {"model_identity_cluster_id": "keyword"}
    return {
        "agm_style": ({"size": style_size, "distance": "Cosine"}, common | identity | {"style_cluster_id": "keyword"}),
        "agm_struct": ({"size": 1024, "distance": "Euclid"}, common),
        "agm_face": ({"size": 512, "distance": "Cosine"}, common | identity | {"face_idx": "integer"}),
        "agm_scene": ({
            "scene": {"size": 768, "distance": "Cosine"},
            "sscd": {"size": 512, "distance": "Cosine"},
        }, common),
    }


def vector_signature(vectors: dict) -> dict:
    if "size" in vectors:
        return {key: vectors[key] for key in ("size", "distance")}
    return {name: vector_signature(config) for name, config in vectors.items()}


def call(url: str, key: str, method: str = "GET", body: dict | None = None) -> dict:
    encoded = json.dumps(body).encode() if body is not None else None
    request = Request(url, data=encoded, method=method, headers={"Content-Type": "application/json", "api-key": key})
    with urlopen(request, timeout=35) as result:
        return json.load(result)


def ensure_collections(endpoint: str, api_key: str, style_size: int) -> None:
    for name, (expected_vectors, expected_indexes) in layouts(style_size).items():
        url = f"{endpoint.rstrip('/')}/collections/{name}"
        try:
            state = call(url, api_key)["result"]
        except HTTPError as error:
            if error.code != 404:
                raise
            call(url, api_key, "PUT", {"vectors": expected_vectors})
            state = call(url, api_key)["result"]
        actual_vectors = state["config"]["params"]["vectors"]
        if vector_signature(actual_vectors) != expected_vectors:
            raise ValueError(f"{name}: existing vector dimensions or distance differ; explicit migration required")
        indexes = state["payload_schema"]
        for field, kind in expected_indexes.items():
            if field in indexes:
                if indexes[field]["data_type"] != kind:
                    raise ValueError(f"{name}.{field}: existing index type differs; explicit migration required")
            else:
                call(f"{url}/index?wait=true", api_key, "PUT", {"field_name": field, "field_schema": kind})
        print(f"Ready {name}: {len(expected_indexes)} required indexes")


if __name__ == "__main__":
    ensure_collections(os.environ["QDRANT_URL"], os.environ["QDRANT_API_KEY"], int(os.environ["AGM_STYLE_VECTOR_SIZE"]))
