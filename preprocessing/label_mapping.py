"""Documented AAMI EC57 mapping from MIT-BIH Arrhythmia Database beat symbols."""

from __future__ import annotations

from typing import Dict, List, Optional

AAMI_CLASSES: List[str] = ["N", "S", "V", "F", "Q"]
AAMI_TO_INDEX: Dict[str, int] = {cls: idx for idx, cls in enumerate(AAMI_CLASSES)}
INDEX_TO_AAMI: Dict[int, str] = {idx: cls for idx, cls in enumerate(AAMI_CLASSES)}

AAMI_FULL_NAMES: Dict[str, str] = {
    "N": "Normal Beat",
    "S": "Supraventricular Ectopic Beat",
    "V": "Ventricular Ectopic Beat",
    "F": "Fusion Beat",
    "Q": "Unknown / Paced Beat",
}

# Standard AAMI EC57 mapping for MIT-BIH beat annotation symbols.
# Non-beat annotations (e.g., '+', '~', '|', '[', ']', '!', 'x', '(', ')', 'p', 't', 'u')
# are intentionally excluded and never mapped arbitrarily.
MITBIH_TO_AAMI: Dict[str, str] = {
    # Class N: Normal & bundle branch block / escape beats
    "N": "N",  # Normal beat
    "L": "N",  # Left bundle branch block beat
    "R": "N",  # Right bundle branch block beat
    "e": "N",  # Atrial escape beat
    "j": "N",  # Nodal (junctional) escape beat
    # Class S: Supraventricular ectopic beats
    "A": "S",  # Atrial premature beat
    "a": "S",  # Aberrated atrial premature beat
    "J": "S",  # Nodal (junctional) premature beat
    "S": "S",  # Supraventricular premature or ectopic beat
    # Class V: Ventricular ectopic beats
    "V": "V",  # Premature ventricular contraction
    "E": "V",  # Ventricular escape beat
    # Class F: Fusion beats
    "F": "F",  # Fusion of ventricular and normal beat
    # Class Q: Unknown / paced beats
    "/": "Q",  # Paced beat
    "f": "Q",  # Fusion of paced and normal beat
    "Q": "Q",  # Unclassifiable beat
}

MITBIH_SYMBOL_DESCRIPTIONS: Dict[str, str] = {
    "N": "Normal beat",
    "L": "Left bundle branch block beat",
    "R": "Right bundle branch block beat",
    "e": "Atrial escape beat",
    "j": "Nodal (junctional) escape beat",
    "A": "Atrial premature beat",
    "a": "Aberrated atrial premature beat",
    "J": "Nodal (junctional) premature beat",
    "S": "Supraventricular premature or ectopic beat",
    "V": "Premature ventricular contraction",
    "E": "Ventricular escape beat",
    "F": "Fusion of ventricular and normal beat",
    "/": "Paced beat",
    "f": "Fusion of paced and normal beat",
    "Q": "Unclassifiable beat",
}


def is_valid_beat_symbol(symbol: str) -> bool:
    """Return True if the MIT-BIH annotation symbol represents a mappable beat."""
    return symbol in MITBIH_TO_AAMI


def map_mitbih_symbol(symbol: str) -> Optional[str]:
    """Map a MIT-BIH symbol to its AAMI class ('N','S','V','F','Q'), or None if non-beat."""
    return MITBIH_TO_AAMI.get(symbol)


def get_mapping_table() -> List[Dict[str, str]]:
    """Return structured rows documenting every supported MIT-BIH -> AAMI mapping."""
    rows: List[Dict[str, str]] = []
    for symbol, aami_cls in MITBIH_TO_AAMI.items():
        rows.append(
            {
                "mitbih_symbol": symbol,
                "mitbih_description": MITBIH_SYMBOL_DESCRIPTIONS.get(symbol, ""),
                "aami_class": aami_cls,
                "aami_name": AAMI_FULL_NAMES[aami_cls],
            }
        )
    return rows

