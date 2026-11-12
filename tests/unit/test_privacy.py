import pytest

from rag_service.adapters.privacy.regex_guard import NoopPrivacyGuard, RegexPrivacyGuard, classify_number, luhn_valid
from rag_service.config.factory import build_privacy_guard
from rag_service.config.settings import Settings
from rag_service.domain.ports import PrivacyGuard

GUARD = RegexPrivacyGuard()


@pytest.mark.parametrize(
    ("text", "masked", "kinds"),
    [
        ("Mi RFC es GODE561231GR8, ¿cuándo me pagan la nómina?", "Mi RFC es [RFC], ¿cuándo me pagan la nómina?", ["RFC"]),
        ("rfc de empresa: abc010203xy1", "rfc de empresa: [RFC]", ["RFC"]),
        ("Mi CURP es GODE561231HDFRRN09", "Mi CURP es [CURP]", ["CURP"]),
        ("curp gode561231hdfrrn09", "curp [CURP]", ["CURP"]),
        ("Mi NSS es 12345678901", "Mi NSS es [NSS]", ["NSS"]),
        ("CLABE 002180700123456789", "CLABE [CLABE]", ["CLABE"]),
        ("tarjeta 4111 1111 1111 1111", "tarjeta [TARJETA]", ["TARJETA"]),
        ("tarjeta 4111-1111-1111-1111.", "tarjeta [TARJETA].", ["TARJETA"]),
        ("escríbeme a juan.perez+rh@gmail.com", "escríbeme a [EMAIL]", ["EMAIL"]),
        ("llámame al 55 1234 5678", "llámame al [TELEFONO]", ["TELEFONO"]),
        ("o al +52 (55) 1234-5678", "o al [TELEFONO]", ["TELEFONO"]),
        ("móvil 5512345678", "móvil [TELEFONO]", ["TELEFONO"]),
    ],
)
def test_masks_each_kind(text: str, masked: str, kinds: list[str]) -> None:
    result = GUARD.redact(text)
    assert result.text == masked
    assert result.redactions == kinds


def test_each_kind_is_reported_once_in_detection_order() -> None:
    result = GUARD.redact("RFC GODE561231GR8, tel 5512345678, otro tel 5587654321, correo a@b.mx")
    assert result.text == "RFC [RFC], tel [TELEFONO], otro tel [TELEFONO], correo [EMAIL]"
    assert result.redactions == ["EMAIL", "RFC", "TELEFONO"]


def test_curp_is_not_reported_as_rfc() -> None:
    assert GUARD.redact("GODE561231HDFRRN09").redactions == ["CURP"]


@pytest.mark.parametrize(
    "text",
    [
        "¿Cuántos días de vacaciones tengo en mi primer año?",
        "El apoyo es de 6,000 MXN cada 3 años",
        "Vigente desde 2025-07-01, 30 días naturales, 1.5 salarios",
        "Política RH-POL-011 v2.0",
        "Pedido 4111111111111112",  # 16 digits that fail Luhn: not a card
        "Código postal 03100",
    ],
)
def test_ordinary_text_is_left_alone(text: str) -> None:
    assert GUARD.redact(text).text == text
    assert GUARD.redact(text).redactions == []


def test_luhn() -> None:
    assert luhn_valid("4111111111111111")
    assert luhn_valid("79927398713")
    assert not luhn_valid("4111111111111112")


@pytest.mark.parametrize(
    ("digits", "kind"),
    [("002180700123456789", "CLABE"), ("4111111111111111", "TARJETA"), ("12345678901", "NSS"),
     ("5512345678", "TELEFONO"), ("525512345678", "TELEFONO"), ("20251231", None), ("123456789012", None)],
)
def test_classify_number(digits: str, kind: str | None) -> None:
    assert classify_number(digits) == kind


def test_noop_guard_masks_nothing() -> None:
    result = NoopPrivacyGuard().redact("Mi RFC es GODE561231GR8")
    assert (result.text, result.redactions) == ("Mi RFC es GODE561231GR8", [])


def test_factory_follows_privacy_guard_enabled() -> None:
    enabled = build_privacy_guard(Settings())
    disabled = build_privacy_guard(Settings(privacy_guard_enabled=False))
    assert isinstance(enabled, RegexPrivacyGuard) and isinstance(enabled, PrivacyGuard)
    assert isinstance(disabled, NoopPrivacyGuard) and isinstance(disabled, PrivacyGuard)
