"""Tests for the mission profile registry and :class:`MissionProfile`."""

from __future__ import annotations

from collections.abc import Callable, Generator

import pytest

from metadata_asf.profiles import MISSIONS, UnknownMissionError, get_profile
from metadata_asf.profiles.alos2 import alos2_profile
from metadata_asf.profiles.base import MissionProfile
from metadata_asf.profiles.nisar import nisar_profile

# A full, correctly-shaped NISAR RSLC product name (18 underscore-separated tokens).
_FULL_NISAR_NAME = (
    "NISAR_L1_PR_RSLC_010_098_D_052_4005_SHNA_A_" "20260115T235949_20260116T000025_X05010_N_P_J_001"
)


@pytest.fixture(name="clear_registry")
def fixture_clear_registry() -> Generator[None, None, None]:
    """Snapshot and restore the global registry so tests stay independent."""
    saved = dict(MISSIONS)
    yield
    MISSIONS.clear()
    MISSIONS.update(saved)


def test_profile_defaults() -> None:
    """A profile with minimal arguments keeps documented defaults."""
    prof = MissionProfile(name="NISAR", asf_dataset="NISAR", supported_products=[("L1", "RSLC")])
    assert prof.name == "NISAR"
    assert prof.asf_dataset == "NISAR"
    assert prof.supported_products == [("L1", "RSLC")]
    assert prof.default_ocean_wkt is None
    assert prof.field_mapping == {}
    assert prof.decode_product_type is None
    assert prof.search_by_processing_level is True


def test_profile_copies_supported_products() -> None:
    """Callers can mutate the list after construction without side effects."""
    pairs = [("L1", "RSLC"), ("L2", "GSLC")]
    prof = MissionProfile(name="NISAR", asf_dataset="NISAR", supported_products=pairs)
    pairs.append(("bogus", "X"))
    assert len(prof.supported_products) == 2


def test_profile_field_mapping_provided() -> None:
    """An explicit field mapping is stored, one source property list per column."""
    prof = MissionProfile(
        name="NISAR",
        asf_dataset="NISAR",
        supported_products=[("L1", "RSLC")],
        field_mapping={"platform": ["producer"], "polarization": ["p1", "p2"]},
    )
    assert prof.field_mapping == {"platform": ["producer"], "polarization": ["p1", "p2"]}


def test_profile_field_mapping_copies_lists() -> None:
    """Callers can mutate the source lists after construction without side effects."""
    props: list[str] = ["p1"]
    prof = MissionProfile(
        name="NISAR",
        asf_dataset="NISAR",
        supported_products=[("L1", "RSLC")],
        field_mapping={"polarization": props},
    )
    props.append("p2")
    assert prof.field_mapping["polarization"] == ["p1"]


def test_registry_contains_nisar() -> None:
    """NISAR is the first registered mission (AGENTS.md sections 2-3)."""
    assert "NISAR" in MISSIONS


def test_registry_contains_alos2() -> None:
    """ALOS-2 is registered and resolves to its profile (AGENTS.md section 3)."""
    assert "ALOS-2" in MISSIONS
    assert MISSIONS["ALOS-2"] is alos2_profile
    assert get_profile("ALOS-2") is alos2_profile


def test_get_profile_known(clear_registry: None) -> None:
    """A registered name resolves back to its profile object."""
    prof = MissionProfile(name="NISAR", asf_dataset="NISAR", supported_products=[])
    MISSIONS["NISAR"] = prof
    assert get_profile("NISAR") is prof


def test_get_profile_unknown_lists_available(clear_registry: None) -> None:
    """Unknown mission raises with the list of available missions in the message."""
    MISSIONS["SENTINEL-1"] = MissionProfile(
        name="SENTINEL-1", asf_dataset="SENTINEL-1", supported_products=[]
    )
    with pytest.raises(UnknownMissionError) as excinfo:
        get_profile("ERS-2")
    assert "Unknown mission 'ERS-2'" in str(excinfo.value)
    assert "NISAR" in str(excinfo.value)
    assert "SENTINEL-1" in str(excinfo.value)
    assert set(excinfo.value.available) == {"NISAR", "ALOS-2", "SENTINEL-1"}


def test_get_profile_unknown_empty_registry(clear_registry: None) -> None:
    """Error message stays informative even when no profile exists yet."""
    MISSIONS.clear()  # fixture restores the snapshot afterwards.
    with pytest.raises(UnknownMissionError) as excinfo:
        get_profile("NISAR")
    # KeyError's str() re-quotes its payload, so assert on substrings rather than a regex.
    assert "Unknown mission 'NISAR'" in str(excinfo.value)
    assert "Available missions:" in str(excinfo.value)
    assert excinfo.value.available == []


class TestNisarBeamModeDecoder:
    """The NISAR profile decodes its ``beam_mode`` from the product file name."""

    def _decode(self) -> Callable[[str], str | None]:
        decode = nisar_profile.decode_beam_mode
        assert decode is not None
        return decode

    def test_profile_exposes_decoder(self) -> None:
        assert nisar_profile.decode_beam_mode is not None
        assert MISSIONS["NISAR"].decode_beam_mode is not None

    def test_decodes_bandwidth_and_polarization(self) -> None:
        assert self._decode()(_FULL_NISAR_NAME) == "40 MHz, single-pol HH"

    def test_pole_variants(self) -> None:
        decode = self._decode()
        base = (
            "NISAR_L1_PR_RSLC_010_098_D_052_2005_{pole}_A_"
            "20260115T235949_20260116T000025_X05010_N_P_J_001"
        )
        assert decode(base.format(pole="DHDH")) == "20 MHz, dual-pol HH/HV"
        assert decode(base.format(pole="NASV")) == "20 MHz, single-pol VV"
        assert decode(base.format(pole="QPDH")) == "20 MHz, quad-pol HH/HV/VV/VH"
        # S-band primary: the first half is NA, so the S-band half (token 9) is used.
        assert decode(base.format(pole="NAQP")) == "20 MHz, quad-pol HH/HV/VV/VH"

    def test_bandwidth_variants(self) -> None:
        decode = self._decode()
        base = (
            "NISAR_L1_PR_RSLC_010_098_D_052_{mode}_SHNA_A_"
            "20260115T235949_20260116T000025_X05010_N_P_J_001"
        )
        for mode, prefix in (("7700", "77 MHz"), ("2005", "20 MHz"), ("0005", "5 MHz")):
            result = decode(base.format(mode=mode))
            assert result is not None and result.startswith(prefix)

    def test_extension_is_stripped(self) -> None:
        assert self._decode()(_FULL_NISAR_NAME + ".h5") == "40 MHz, single-pol HH"

    @pytest.mark.parametrize("bad", ["not a nisar", "", "NISAR_L1_RSLC", "SENTINEL-1_1_PR_RSLC"])
    def test_non_nisar_names_yield_none(self, bad: str) -> None:
        assert self._decode()(bad) is None


class TestAlos2ProductTypeDecoder:
    """The ALOS-2 profile decodes its ``product_type`` from the product file name."""

    def _decode(self) -> Callable[[str], str | None]:
        decode = alos2_profile.decode_product_type
        assert decode is not None
        return decode

    def test_profile_exposes_decoder(self) -> None:
        assert alos2_profile.decode_product_type is not None
        assert MISSIONS["ALOS-2"].decode_product_type is not None

    def test_profile_disables_processing_level_filter(self) -> None:
        # The ASF ALOS-2 collection exposes no PROCESSING_TYPE attribute; filtering
        # on processingLevel would return zero products (see the profile docstring).
        assert alos2_profile.search_by_processing_level is False
        assert nisar_profile.search_by_processing_level is True

    def test_decodes_slc(self) -> None:
        decode = self._decode()
        assert decode("ALOS2523391700-240131-WBDR1.1__A") == "SLC"
        assert decode("ALOS2225333100-180726-WWDR1.1__D") == "SLC"
        # R/L is a processing variant: both R1.1 and L1.1 are L1.1 SLC products.
        assert decode("ALOS2032760050-141231-VBDL1.1__A") == "SLC"
        assert decode("ALOS2523391650-240131-WBSR1.1__D") == "SLC"

    def test_decodes_other_levels(self) -> None:
        decode = self._decode()
        assert decode("ALOS2523391700-240131-WBDR1.5RUA") == "GRD"
        assert decode("ALOS2523391700-240131-WBDL1.5RMA") == "GRD"
        assert decode("ALOS2523391700-240131-FBDR2.1GUA") == "GEO"

    @pytest.mark.parametrize(
        "bad",
        ["", "not an alos2 name", "ALOS2523391700-240131", "NISAR_L1_PR_RSLC_0005", "WBDR9.9__A"],
    )
    def test_unknown_shapes_yield_none(self, bad: str) -> None:
        assert self._decode()(bad) is None


def test_alos2_profile_shape() -> None:
    """The ALOS-2 profile carries the fields the search/extract core relies on."""
    prof = alos2_profile
    assert prof.name == "ALOS-2"
    assert prof.asf_dataset == "ALOS-2"
    assert prof.supported_products == [("L1", "SLC")]
    assert prof.default_ocean_wkt is not None
    assert prof.field_mapping == {
        "granule_id": ["fileID"],
        "platform": ["platform"],
        "start_time": ["startTime"],
        "stop_time": ["stopTime"],
        "polarization": ["polarization"],
        "beam_mode": ["beamModeType"],
    }
