"""Opt-in discovery of pretrained models from upstream provider listings."""

from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Optional, Sequence

from .registry import FoundationModelEntry, _entry_from_adapter_spec
from .resources import _safe_name


def _read_text(url: str, timeout_sec: int) -> str:
    # Resolve the same transport as downloads, including caller overrides.
    from . import urlopen

    with urlopen(url, timeout=timeout_sec) as response:
        return response.read().decode("utf-8")


def _discover_hf_matgl_entries(limit: int = 64) -> tuple[list[FoundationModelEntry], list[str]]:
    warnings: list[str] = []
    entries: list[FoundationModelEntry] = []
    try:
        from huggingface_hub import HfApi
    except Exception as exc:
        return [], [f"Hugging Face MatGL discovery is unavailable: {exc.__class__.__name__}: {exc}"]
    try:
        models = HfApi().list_models(filter="matgl", limit=limit)
        for model in models:
            model_id = str(getattr(model, "modelId", "") or "")
            if not model_id:
                continue
            bare_name = model_id.rsplit("/", 1)[-1]
            tags = [str(tag) for tag in getattr(model, "tags", []) or []]
            entry = _entry_from_adapter_spec(
                f"matgl:{model_id}",
                f"matgl:{model_id}",
                aliases=(bare_name, bare_name.lower(), model_id.lower()),
                source="huggingface_dynamic",
                description="MatGL-compatible pretrained model discovered from Hugging Face Hub.",
                tags=("matgl", "dynamic", "huggingface", *tags),
                priority=60,
            )
            if entry is not None:
                entries.append(entry)
    except Exception as exc:
        return [], [f"Hugging Face MatGL discovery failed: {exc.__class__.__name__}: {exc}"]
    return entries, warnings


def _discover_github_matgl_entries(timeout_sec: int = 10) -> tuple[list[FoundationModelEntry], list[str]]:
    url = "https://api.github.com/repos/materialsvirtuallab/matgl/contents/pretrained_models"
    warnings: list[str] = []
    entries: list[FoundationModelEntry] = []
    try:
        payload = json.loads(_read_text(url, timeout_sec))
    except Exception as exc:
        return [], [f"MatGL dynamic discovery failed: {exc.__class__.__name__}: {exc}"]
    if not isinstance(payload, list):
        return [], ["MatGL dynamic discovery returned an unexpected payload."]
    for item in payload:
        if not isinstance(item, dict) or item.get("type") != "dir" or not item.get("name"):
            continue
        name = str(item["name"])
        entry = _entry_from_adapter_spec(
            f"matgl:{name}",
            f"matgl:{name}",
            aliases=(name, name.lower(), f"matgl-{name.lower()}"),
            source="matgl_dynamic",
            description="MatGL pretrained model discovered from the upstream pretrained_models registry.",
            tags=("matgl", "dynamic"),
            priority=50,
        )
        if entry is not None:
            entries.append(entry)
    return entries, warnings


def _discover_orb_github_entries(timeout_sec: int = 10, limit: int = 64) -> tuple[list[FoundationModelEntry], list[str]]:
    url = "https://raw.githubusercontent.com/orbital-materials/orb-models/main/MODELS.md"
    warnings: list[str] = []
    entries: list[FoundationModelEntry] = []
    try:
        text = _read_text(url, timeout_sec)
    except Exception as exc:
        return [], [f"ORB dynamic discovery failed: {exc.__class__.__name__}: {exc}"]

    names = []
    for match in re.finditer(r"`([^`]*orb[^`]*)`", text, flags=re.IGNORECASE):
        name = match.group(1).strip()
        if not name or not re.fullmatch(r"[A-Za-z0-9_-]+", name):
            continue
        lowered = name.lower()
        if lowered in {"orb-v3", "orb-v3-x-y-z"}:
            continue
        if lowered.startswith(("orb-", "orb_", "orbmol-", "orbmol_")) and lowered not in names:
            names.append(lowered)
        if len(names) >= limit:
            break

    for name in names:
        entry = _entry_from_adapter_spec(
            f"orb:{name}",
            f"orb:{name}",
            aliases=(name.replace("_", "-"), name.replace("-", "_")),
            source="orb_github_dynamic",
            description="ORB pretrained model discovered from the upstream model list.",
            tags=("orb", "dynamic", "pes"),
            priority=65,
        )
        if entry is not None:
            entries.append(entry)
    return entries, warnings


def _discover_hf_eqv2_entries(limit: int = 64) -> tuple[list[FoundationModelEntry], list[str]]:
    warnings: list[str] = []
    entries: list[FoundationModelEntry] = []
    try:
        from huggingface_hub import HfApi
    except Exception as exc:
        return [], [f"Hugging Face eqV2 discovery is unavailable: {exc.__class__.__name__}: {exc}"]
    try:
        files = HfApi().list_repo_files("facebook/OMAT24")
    except Exception as exc:
        return [], [f"Hugging Face eqV2 discovery failed: {exc.__class__.__name__}: {exc}"]

    filenames = [
        str(path)
        for path in files
        if Path(str(path)).name.startswith("eqV2") and str(path).lower().endswith(".pt")
    ]
    filenames.sort()
    for filename in filenames[:limit]:
        stem = Path(filename).stem
        entry = _entry_from_adapter_spec(
            f"eqv2:{_safe_name(stem.lower())}",
            f"eqv2:facebook/OMAT24?filename={filename}",
            aliases=(stem, stem.lower(), stem.replace("_", "-").lower()),
            source="huggingface_dynamic",
            description="EquiformerV2 checkpoint discovered from facebook/OMAT24 on Hugging Face Hub.",
            tags=("eqv2", "equiformer", "omat24", "dynamic", "huggingface", "pes"),
            priority=66,
        )
        if entry is not None:
            entries.append(entry)
    return entries, warnings


def _discover_mir_group_entries(
    family: str, timeout_sec: int, limit: int
) -> tuple[list[FoundationModelEntry], list[str]]:
    try:
        text = _read_text("https://www.nequip.net/models", timeout_sec)
    except Exception as exc:
        label = "nequip.net" if family == "NequIP" else "nequip.net Allegro"
        return [], [f"{label} discovery failed: {exc.__class__.__name__}: {exc}"]

    names = []
    for match in re.finditer(rf"mir-group/({family}-[A-Za-z0-9_-]+)", text):
        name = match.group(1)
        if name.lower().startswith("nequip-tutorial"):
            continue
        if name not in names:
            names.append(name)
        if len(names) >= limit:
            break

    backend = family.lower()
    entries = []
    for name in names:
        entry = _entry_from_adapter_spec(
            f"{backend}:{_safe_name(name.lower())}",
            f"{backend}_net:mir-group/{name}?version=0.1",
            aliases=(name, name.lower(), f"mir-group/{name}"),
            source="nequip_net_dynamic",
            description=f"{family} foundation potential discovered from nequip.net.",
            tags=(backend, "nequip.net", "dynamic", "pes"),
            priority=67 if family == "NequIP" else 68,
        )
        if entry is not None:
            entries.append(entry)
    return entries, []


def _discover_nequip_net_entries(timeout_sec: int = 10, limit: int = 64) -> tuple[list[FoundationModelEntry], list[str]]:
    return _discover_mir_group_entries("NequIP", timeout_sec, limit)


def _discover_allegro_net_entries(timeout_sec: int = 10, limit: int = 64) -> tuple[list[FoundationModelEntry], list[str]]:
    return _discover_mir_group_entries("Allegro", timeout_sec, limit)


def _select_nequip_hf_artifact(files: Sequence[str]) -> Optional[str]:
    preferred_suffixes = (".nequip.pth", ".pth", ".pt", ".zip")
    ignored_names = {"README.md", "LICENSE", "MODEL-LICENSE.md", ".gitattributes"}
    candidates = [
        str(path)
        for path in files
        if Path(str(path)).name not in ignored_names
        and str(path).lower().endswith(preferred_suffixes)
    ]
    if not candidates:
        return None
    candidates.sort(key=lambda path: (not path.lower().endswith(".zip"), path))
    return candidates[0]


def _discover_hf_nequip_entries(limit: int = 32) -> tuple[list[FoundationModelEntry], list[str]]:
    warnings: list[str] = []
    entries: list[FoundationModelEntry] = []
    try:
        from huggingface_hub import HfApi
    except Exception as exc:
        return [], [f"Hugging Face NequIP discovery is unavailable: {exc.__class__.__name__}: {exc}"]
    api = HfApi()
    try:
        models = api.list_models(search="nequip", limit=limit)
        for model in models:
            repo_id = str(getattr(model, "modelId", "") or "")
            if not repo_id:
                continue
            try:
                files = api.list_repo_files(repo_id)
            except Exception as exc:
                warnings.append(f"Skipping NequIP repo {repo_id!r}: cannot list files ({exc.__class__.__name__}: {exc}).")
                continue
            filename = _select_nequip_hf_artifact(files)
            if filename is None:
                warnings.append(f"Skipping NequIP repo {repo_id!r}: no packaged model artifact found.")
                continue
            bare_name = repo_id.rsplit("/", 1)[-1]
            tags = [str(tag) for tag in getattr(model, "tags", []) or []]
            entry = _entry_from_adapter_spec(
                f"nequip:{repo_id}",
                f"nequip_hf:{repo_id}?filename={filename}",
                aliases=(bare_name, bare_name.lower(), repo_id),
                source="huggingface_dynamic",
                description="NequIP-compatible packaged model discovered from Hugging Face Hub.",
                tags=("nequip", "dynamic", "huggingface", "pes", *tags),
                priority=70,
            )
            if entry is not None:
                entries.append(entry)
    except Exception as exc:
        return [], [f"Hugging Face NequIP discovery failed: {exc.__class__.__name__}: {exc}"]
    return entries, warnings
