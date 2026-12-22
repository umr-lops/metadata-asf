"""ALOS-2 mission profile: L1 ScanSAR (ALOS2_L1_PSR2) products from the ASF cloud mirror.

ASF hosts the ALOS-2 / PALSAR-2 Level 1 ScanSAR archive as a single CMR collection
(``ALOS2_L1_PSR2``, files ``…R1.1__A/D``), available since 2014-08 in the ASF cloud
(``cumulus.asf.earthdatacloud.nasa.gov``). Two quirks shape this profile (verified
against the live ASF API, 2026-12):

* the collection exposes no ``PROCESSING_TYPE`` CMR attribute, so the ASF
  ``processingLevel`` filter matches nothing: the search must not pass it
  (``search_by_processing_level=False``). The collection itself is the filter:
  every product in it is an L1.1 SLC ScanSAR product;
* the ``processingLevel`` product property is ``None`` and the product type is only
  readable from the product file name (``ALOS2<orbit><frame>-<YYMMDD>-<BEAM><LVL>.<N>__<A/D>``,
  e.g. ``ALOS2523391700-240131-WBDR1.1__A`` → ``R1.1`` → SLC): the ``product_type``
  column is therefore decoded from ``granule_id``.
"""

from __future__ import annotations

import re

from metadata_asf.profiles.base import MissionProfile

#: Coarse default geographic filter: the whole planet. A real ocean-only polygon is a
#: deliberate refinement (see ``AGENTS.md`` section 13 on land-vs-ocean filtering).
_FULL_EARTH_WKT = "POLYGON((-180 -90, 180 -90, 180 90, -180 90, -180 -90))"

#: Mapping between the normalized Parquet schema columns and the raw property
#: name(s) of an ``ASFProduct.properties`` dict (asf_search). ``processingLevel`` is
#: intentionally NOT mapped: it is ``None`` on ALOS-2 (see module docstring);
#: ``product_type`` is decoded from the file name instead.
_ALOS2_FIELD_MAPPING: dict[str, list[str]] = {
    "granule_id": ["fileID"],
    "platform": ["platform"],
    "start_time": ["startTime"],
    "stop_time": ["stopTime"],
    "polarization": ["polarization"],
    "beam_mode": ["beamModeType"],
}

#: Product level (the numeric part of the ``<R|L><level>.<minor>`` token) → type
#: label. The leading ``R``/``L`` is a processing variant, not a level marker: both
#: ``R1.1`` and ``L1.1`` are L1.1 SLC products (verified against the IFREMER archive
#: catalog, 2026-12). Only ``1.1`` occurs in the current ASF collection; the other
#: levels are kept so a future collection update still yields a sensible label
#: instead of ``None``.
_LEVEL_TOKENS: dict[str, str] = {
    "1.1": "SLC",
    "1.5": "GRD",
    "2.1": "GEO",
}

_LEVEL_TOKEN_RE = re.compile(r"[RL](\d\.\d)")


def _decode_product_type(granule_id: str) -> str | None:
    """Decode the ALOS-2 product type from a product file name (``granule_id``).

    The product level is the ``<R|L><level>.<minor>`` token of the suffix
    (``WBDR1.1__A`` → ``1.1`` → ``SLC``); see the module docstring for the naming
    pattern.

    Args:
        granule_id: an ALOS-2 product file name, e.g.
            ``ALOS2523391700-240131-WBDR1.1__A``.

    Returns:
        The product type label (``SLC``, ``GRD`` or ``GEO``); ``None`` when the name
        does not match the expected shape so the caller leaves the cell empty
        rather than show a bogus value.
    """
    token = _LEVEL_TOKEN_RE.search(granule_id)
    if token is None:
        return None
    return _LEVEL_TOKENS.get(token.group(1))


#: ALOS-2 profile: L1 ScanSAR from the ASF cloud mirror (ticket ag0601d/agent_prompts#50).
alos2_profile = MissionProfile(
    name="ALOS-2",
    asf_dataset="ALOS-2",
    supported_products=[("L1", "SLC")],
    default_ocean_wkt=_FULL_EARTH_WKT,
    field_mapping=_ALOS2_FIELD_MAPPING,
    decode_product_type=_decode_product_type,
    search_by_processing_level=False,
)


__all__ = ["alos2_profile"]
