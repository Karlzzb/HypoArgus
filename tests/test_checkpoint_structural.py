"""checkpoint 序列化：``is_structural`` 结构性标记的 roundtrip（issue #34）。

``OriginalParagraphs`` 经 :class:`HypoArgusSerializer` 持久化时，分段器的
``is_structural`` 结构判定结果须随 checkpoint 一同固化——否则 resume 后
planner 的结构性段落豁免失效。本文件锁定：

1. 新信封携带 ``structural`` 映射，decode 后逐段还原；
2. 旧 checkpoint（信封无 ``structural`` 键）decode 容忍缺省、回落 ``False``
   （与标记引入前行为一致）。
"""

from __future__ import annotations

from original_paragraphs import OriginalParagraphs
from partition import Paragraph
from runtime.checkpoint import (
    _DECODE_TAG,
    _decode_original_paragraphs,
    _encode_original_paragraphs,
)


def _store() -> OriginalParagraphs:
    return OriginalParagraphs(
        [
            Paragraph("0", b"# \xe6\xa0\x87\xe9\xa2\x98\n", is_structural=True),
            Paragraph("1", b"## \xe8\x8a\x82\n\n\xe6\xad\xa3\xe6\x96\x87\n"),
        ]
    )


def test_structural_markers_roundtrip_through_envelope() -> None:
    """encode → decode 后每段 is_structural 逐位还原。"""

    original = _store()
    envelope = _encode_original_paragraphs(original)

    assert set(envelope) == {_DECODE_TAG}
    payload = envelope[_DECODE_TAG]
    assert payload["structural"] == {"0": True, "1": False}

    restored = _decode_original_paragraphs(envelope)
    assert isinstance(restored, OriginalParagraphs)
    assert list(restored.paragraph_ids()) == ["0", "1"]
    assert restored.is_structural("0") is True
    assert restored.is_structural("1") is False
    assert restored.get("0") == original.get("0")
    assert restored.get("1") == original.get("1")


def test_legacy_envelope_without_structural_decodes_to_false() -> None:
    """旧 checkpoint（无 ``structural`` 键）容忍 decode，标记回落 False。"""

    original = _store()
    envelope = _encode_original_paragraphs(original)
    legacy = {_DECODE_TAG: {k: v for k, v in envelope[_DECODE_TAG].items() if k != "structural"}}

    restored = _decode_original_paragraphs(legacy)
    assert isinstance(restored, OriginalParagraphs)
    assert restored.is_structural("0") is False
    assert restored.is_structural("1") is False
    assert restored.get("0") == original.get("0")


def test_serializer_full_msgpack_roundtrip_preserves_structural() -> None:
    """经 :class:`HypoArgusSerializer` 真实 msgpack 编解码后标记不丢。"""

    from runtime.checkpoint import HypoArgusSerializer

    serde = HypoArgusSerializer()
    original = _store()
    restored = serde.loads_typed(serde.dumps_typed(original))

    assert isinstance(restored, OriginalParagraphs)
    assert restored.is_structural("0") is True
    assert restored.is_structural("1") is False
