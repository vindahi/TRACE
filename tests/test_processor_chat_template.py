from __future__ import annotations

from types import SimpleNamespace

from skillevomedvqa.modeling import HFMultimodalInferenceEngine


class _RecordingProcessor:
    def __init__(self) -> None:
        self.kwargs = None

    def apply_chat_template(self, messages, **kwargs):
        self.kwargs = kwargs
        return "prompt"


def _engine(model_family: str, enable_thinking: bool) -> tuple[HFMultimodalInferenceEngine, _RecordingProcessor]:
    engine = HFMultimodalInferenceEngine.__new__(HFMultimodalInferenceEngine)
    processor = _RecordingProcessor()
    engine._processor = processor
    engine._model_family = model_family
    engine.config = SimpleNamespace(enable_thinking=enable_thinking)
    return engine, processor


def test_qwen3_vl_does_not_forward_unsupported_thinking_kwarg() -> None:
    engine, processor = _engine("qwen3_vl", enable_thinking=False)

    assert engine._apply_chat_template([], add_generation_prompt=True) == "prompt"
    assert processor.kwargs == {"tokenize": False, "add_generation_prompt": True}


def test_qwen3_5_keeps_thinking_template_control() -> None:
    engine, processor = _engine("qwen3_5", enable_thinking=True)

    assert engine._apply_chat_template([], add_generation_prompt=False) == "prompt"
    assert processor.kwargs == {
        "tokenize": False,
        "add_generation_prompt": False,
        "enable_thinking": True,
    }
