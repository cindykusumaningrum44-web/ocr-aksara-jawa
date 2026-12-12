import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ocr_model import (  # noqa: E402
    AksaraCRNN,
    build_crnn,
    ctc_greedy_decode,
    image_to_tensor,
    load_state_with_vocabulary_transfer,
    read_model_bundle,
)
from training_data import assert_group_disjoint, grouped_split  # noqa: E402
from translator import TASK_PREFIXES  # noqa: E402
from translator import JavaneseTextTranslator  # noqa: E402


class FakeOutputHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(4, 3)


class FakeCRNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Module()
        self.model.cnn = nn.Conv2d(3, 4, kernel_size=1)
        self.model.rnn = nn.ModuleList([nn.Identity(), FakeOutputHead()])


def test_ctc_greedy_decode_collapses_repeats_and_blank():
    selected = torch.tensor([1, 1, 0, 1, 2, 2])
    logits = torch.full((len(selected), 3), -10.0)
    logits[torch.arange(len(selected)), selected] = 0.0
    text, score = ctc_greedy_decode(
        torch.log_softmax(logits, dim=1),
        {1: "ꦏ", 2: "ꦶ"},
    )
    assert text == "ꦏꦏꦶ"
    assert 0 < score <= 1


def test_image_to_tensor_preserves_expected_canvas_and_range():
    tensor = image_to_tensor(Image.new("RGB", (900, 60), "white"))
    assert tensor.shape == (3, 64, 512)
    assert torch.isfinite(tensor).all()
    assert float(tensor.min()) == 1.0
    assert float(tensor.max()) == 1.0


def test_checkpoint_head_transfer_matches_shared_characters():
    source = build_crnn(3, model_factory=FakeCRNN)
    target = build_crnn(3, model_factory=FakeCRNN)
    source_state = source.state_dict()
    source_state["crnn.model.rnn.1.linear.weight"][0].fill_(10)
    source_state["crnn.model.rnn.1.linear.weight"][1].fill_(20)
    source_state["crnn.model.rnn.1.linear.weight"][2].fill_(30)
    source_state["crnn.model.rnn.1.linear.bias"][0] = 1
    source_state["crnn.model.rnn.1.linear.bias"][1] = 2
    source_state["crnn.model.rnn.1.linear.bias"][2] = 3

    load_state_with_vocabulary_transfer(
        target,
        {"model_state": source_state},
        {"a": 1, "b": 2},
        {"a": 1, "c": 2},
    )
    target_state = target.state_dict()
    assert torch.all(target_state["crnn.model.rnn.1.linear.weight"][0] == 10)
    assert torch.all(target_state["crnn.model.rnn.1.linear.weight"][1] == 20)
    assert torch.all(target_state["crnn.model.rnn.1.linear.bias"][:2] == torch.tensor([1, 2]))


def test_grouped_split_is_deterministic_and_leak_free():
    rows = [
        {
            "group": f"group-{index // 2}",
            "transcription": f"text-{index // 2}",
        }
        for index in range(20)
    ]
    first = grouped_split(rows, seed=7)
    second = grouped_split(rows, seed=7)
    assert first == second
    assert_group_disjoint(rows, first)
    groups = {
        name: {rows[index]["group"] for index in indices}
        for name, indices in first.items()
    }
    assert not (groups["train"] & groups["val"])
    assert not (groups["train"] & groups["test"])
    assert not (groups["val"] & groups["test"])


def test_grouped_split_keeps_duplicate_transcriptions_together():
    rows = [
        {"group": "doc-a", "transcription": "same text"},
        {"group": "doc-b", "transcription": "same text"},
        {"group": "doc-c", "transcription": "unique 1"},
        {"group": "doc-d", "transcription": "unique 2"},
        {"group": "doc-e", "transcription": "unique 3"},
    ]
    split = grouped_split(rows, seed=11)
    placement = {
        index: name
        for name, indices in split.items()
        for index in indices
    }
    assert placement[0] == placement[1]
    assert_group_disjoint(rows, split)


def test_model_archive_loader_requires_matching_vocabulary(tmp_path):
    checkpoint_path = tmp_path / "model.pth"
    torch.save({"model_state": {}}, checkpoint_path)
    with zipfile.ZipFile(tmp_path / "model.zip", "w") as archive:
        archive.write(checkpoint_path, "models_v3.3.1/best_aksara_jawa_v3.3.1.pth")
        archive.writestr(
            "models_v3.3.1/vocab_v3.3.1.json",
            json.dumps({"a": 1}),
        )
    checkpoint, vocabulary = read_model_bundle(tmp_path / "model.zip")
    assert checkpoint["model_state"] == {}
    assert vocabulary == {"a": 1}


def test_translator_task_prompts_are_distinct():
    assert "aksara Jawa" in TASK_PREFIXES["transliterate"]
    assert "bahasa Indonesia" in TASK_PREFIXES["translate"]


def test_translator_runs_both_tasks_with_local_model(tmp_path):
    seen_sources = []

    class FakeTokenizer:
        def __call__(self, text, **kwargs):
            seen_sources.append(text)
            return {
                "input_ids": torch.tensor([[1]]),
                "attention_mask": torch.tensor([[1]]),
            }

        def decode(self, tokens, skip_special_tokens=True):
            return "hasil"

    class FakeModel(nn.Module):
        def generate(self, **kwargs):
            return torch.tensor([[1]])

    model_dir = tmp_path / "byt5"
    model_dir.mkdir()
    translator = JavaneseTextTranslator(
        model_dir,
        device="cpu",
        model_loader=lambda path, local_files_only: FakeModel(),
        tokenizer_loader=lambda path, local_files_only: FakeTokenizer(),
    )
    assert translator.transliterate("ꦏ") == "hasil"
    assert translator.translate("ka") == "hasil"
    assert seen_sources == [
        TASK_PREFIXES["transliterate"] + "ꦏ",
        TASK_PREFIXES["translate"] + "ka",
    ]
