import pytest

from wakewordkit import ConfigurationError, CustomWakeWord, ModelError, WakeWord
from wakewordkit.models import select_models


@pytest.mark.parametrize("word", list(WakeWord))
def test_builtin_wake_words_ship_their_onnx_model(word):
    assert word.path.is_file()
    assert word.path.suffix == ".onnx"


def test_custom_wake_word_is_labelled_by_its_name():
    custom = CustomWakeWord("hey_computer", "models/hey_computer.onnx")

    assert custom.label == "hey_computer"
    assert custom.path.name == "hey_computer.onnx"


@pytest.mark.parametrize(
    "name,model",
    [("", "x.onnx"), ("  ", "x.onnx"), (" x", "x.onnx"), ("x", ""), ("x", "x.tflite")],
)
def test_invalid_custom_wake_words_are_rejected(name, model):
    with pytest.raises(ConfigurationError):
        CustomWakeWord(name, model)


def test_selection_maps_model_files_to_labels():
    models = select_models(["alexa", "hey_jarvis_v0.1", WakeWord.HEY_MARVIN])

    assert list(models.values()) == ["alexa", "hey_jarvis", "hey_marvin"]
    assert list(models) == [
        word.path.resolve()
        for word in (WakeWord.ALEXA, WakeWord.HEY_JARVIS, WakeWord.HEY_MARVIN)
    ]


def test_empty_selection_means_every_builtin():
    assert list(select_models([]).values()) == [word.label for word in WakeWord]


@pytest.mark.parametrize(
    "selection,message",
    [
        ([[WakeWord.ALEXA]], "positional"),
        ([[]], "positional"),
        (["unknown"], "Unknown"),
    ],
)
def test_invalid_selection_is_explicit(selection, message):
    with pytest.raises(ConfigurationError, match=message):
        select_models(selection)


def test_missing_model_file_is_reported(tmp_path):
    with pytest.raises(ModelError, match="not found"):
        select_models([CustomWakeWord("missing", tmp_path / "missing.onnx")])


@pytest.mark.parametrize(
    "first,second",
    [
        (("one", "a/same.onnx"), ("two", "a/same.onnx")),
        (("one", "a/same.onnx"), ("two", "b/same.onnx")),
        (("same", "a/one.onnx"), ("same", "b/two.onnx")),
    ],
    ids=["path", "stem", "label"],
)
def test_paths_stems_and_labels_must_be_unique(tmp_path, first, second):
    words = [CustomWakeWord(name, tmp_path / path) for name, path in (first, second)]
    for word in words:
        word.path.parent.mkdir(exist_ok=True)
        word.path.touch()

    with pytest.raises(ConfigurationError, match="unique"):
        select_models(words)
