# Copyright 2025-present the HuggingFace Inc. team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import json
import re
import sys
from pathlib import Path

import pytest
import torch
from jinja2 import Template


BENCHMARK_DIR = Path(__file__).resolve().parent
if str(BENCHMARK_DIR) not in sys.path:
    sys.path.insert(0, str(BENCHMARK_DIR))

from data import (  # noqa: E402
    DEFAULT_CONVERSATIONAL_PROMPTS_PATH,
    DEFAULT_PROMPTS_PATH,
    format_conversational_prompt,
    load_test_prompts,
    prepare_benchmark_prompts,
)
from utils import BenchmarkConfig  # noqa: E402


CHAT_TEMPLATE = (
    "{% for message in messages %}<|{{ message['role'] }}|>{{ message['content'] }}\n{% endfor %}"
    "{% if add_generation_prompt %}<|start|>{% endif %}"
)


class SimpleTokenizer:
    """Whitespace tokenizer with a Jinja chat template, sufficient for CPU tests."""

    def __init__(self, model_max_length: int = 2048, chat_template: str | None = None):
        self.model_max_length = model_max_length
        self.chat_template = chat_template
        self._vocab: dict[str, int] = {}
        self._inverse: dict[int, str] = {}

    def _token_id(self, token: str) -> int:
        if token not in self._vocab:
            index = len(self._vocab)
            self._vocab[token] = index
            self._inverse[index] = token
        return self._vocab[token]

    def encode(self, text: str, return_tensors: str | None = None):
        ids = [self._token_id(token) for token in text.split()]
        if return_tensors == "pt":
            return torch.tensor([ids])
        return ids

    def decode(self, ids, skip_special_tokens: bool = False) -> str:
        return " ".join(self._inverse[int(token_id)] for token_id in ids)

    def apply_chat_template(
        self, messages: list[dict], tokenize: bool = False, add_generation_prompt: bool = False, **kwargs
    ):
        if self.chat_template is None:
            raise ValueError("Tokenizer does not define a chat_template")
        rendered = Template(self.chat_template).render(messages=messages, add_generation_prompt=add_generation_prompt)
        return self.encode(rendered) if tokenize else rendered


def make_config(**overrides) -> BenchmarkConfig:
    settings = {"model_id": "dummy/model", "seed": 0, "num_inference_runs": 1, "max_new_tokens": 4}
    settings.update(overrides)
    return BenchmarkConfig(**settings)


def load_default_parameters() -> dict:
    with open(BENCHMARK_DIR / "default_benchmark_params.json") as f:
        return json.load(f)


def test_benchmark_config_retains_prompt_overrides():
    config = BenchmarkConfig.from_dict(
        {
            "model_id": "dummy/model",
            "seed": 0,
            "num_inference_runs": 1,
            "max_new_tokens": 4,
            "prompts_file": "custom_prompts.json",
            "reserve_output_tokens": 7,
        }
    )

    assert config.prompts_file == "custom_prompts.json"
    assert config.reserve_output_tokens == 7
    assert config.to_dict()["prompts_file"] == "custom_prompts.json"
    assert config.to_dict()["reserve_output_tokens"] == 7
    assert BenchmarkConfig.from_dict(config.to_dict()) == config


def test_default_prompt_overrides():
    config = make_config()

    assert config.prompts_file is None
    assert config.reserve_output_tokens == 50


@pytest.mark.parametrize(
    "overrides,expected_error",
    [
        ({"prompts_file": 123}, TypeError),
        ({"reserve_output_tokens": -1}, ValueError),
        ({"reserve_output_tokens": 1.5}, TypeError),
        ({"reserve_output_tokens": True}, TypeError),
        ({"reserve_output_tokens": "50"}, TypeError),
    ],
)
def test_benchmark_config_rejects_invalid_prompt_overrides(overrides, expected_error):
    with pytest.raises(expected_error):
        make_config(**overrides)


def test_merged_prompt_overrides_are_retained_and_validated():
    config = make_config()

    config.merge_from_dict({"prompts_file": "custom_prompts.json", "reserve_output_tokens": 12})

    assert config.prompts_file == "custom_prompts.json"
    assert config.reserve_output_tokens == 12

    with pytest.raises(ValueError):
        config.merge_from_dict({"reserve_output_tokens": -1})

    with pytest.raises(TypeError):
        make_config().merge_from_dict({"prompts_file": 123})


def test_string_prompts_remain_unchanged():
    tokenizer = SimpleTokenizer(chat_template=CHAT_TEMPLATE)
    config = make_config()

    prompts = prepare_benchmark_prompts(config, tokenizer, max_input_length=2048)

    expected = load_test_prompts(config)
    assert set(prompts) == set(expected)
    for category, category_prompts in expected.items():
        assert prompts[category] == category_prompts
        assert all(isinstance(prompt, str) for prompt in prompts[category])


def test_legacy_string_prompt_config_is_backward_compatible(tmp_path):
    # Legacy prompt files only contain plain strings and must not require a chat template.
    legacy_prompts = {
        "short": ["Say hello."],
        "medium": ["Explain LoRA.", "Compare LoRA and IA3."],
        "long": ["Describe in detail how AdaLoRA differs from LoRA."],
    }
    legacy_file = tmp_path / "legacy_prompts.json"
    legacy_file.write_text(json.dumps(legacy_prompts))

    config = make_config(prompts_file=str(legacy_file))

    assert load_test_prompts(config) == legacy_prompts

    tokenizer = SimpleTokenizer()  # no chat_template on purpose
    prompts = prepare_benchmark_prompts(config, tokenizer, max_input_length=2048)

    assert prompts == legacy_prompts

    # Without an override the default (string-only) prompt file is still used.
    assert load_test_prompts(make_config()) == load_test_prompts({"prompts_file": DEFAULT_PROMPTS_PATH})


def test_conversational_prompts_use_chat_template_and_preserve_role_order():
    tokenizer = SimpleTokenizer(chat_template=CHAT_TEMPLATE)
    config = make_config(prompts_file=str(DEFAULT_CONVERSATIONAL_PROMPTS_PATH))

    prompts = prepare_benchmark_prompts(config, tokenizer)
    default_categories = set(load_default_parameters()["category_generation_params"])

    assert set(prompts) == default_categories == {"short", "medium", "long"}
    assert all(isinstance(prompt, str) for category_prompts in prompts.values() for prompt in category_prompts)

    multi_turn = next(prompt for prompt in prompts["medium"] if "<|system|>" in prompt)
    roles = re.findall(r"<\|(system|user|assistant)\|>", multi_turn)
    assert roles == ["system", "user", "assistant", "user"]
    assert multi_turn.endswith("<|start|>")


def test_dict_config_uses_conversational_prompts_file():
    tokenizer = SimpleTokenizer(chat_template=CHAT_TEMPLATE)
    config = make_config().to_dict()
    config["prompts_file"] = str(DEFAULT_CONVERSATIONAL_PROMPTS_PATH)

    prompts = prepare_benchmark_prompts(config, tokenizer)

    assert "<|user|>" in prompts["short"][0]


@pytest.mark.parametrize(
    "messages",
    [
        [{"role": "assistant", "content": "Hi"}],
        [{"role": "user", "content": "Hi"}, {"role": "user", "content": "Again"}],
        [
            {"role": "system", "content": "One"},
            {"role": "system", "content": "Two"},
            {"role": "user", "content": "Hi"},
        ],
        [
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello"},
            {"role": "system", "content": "Too late"},
        ],
    ],
)
def test_invalid_chat_role_order_is_rejected(messages):
    tokenizer = SimpleTokenizer(chat_template=CHAT_TEMPLATE)

    with pytest.raises(ValueError):
        format_conversational_prompt(messages, tokenizer)


def test_conversational_prompt_requires_chat_template():
    tokenizer = SimpleTokenizer()

    with pytest.raises(ValueError, match="chat_template"):
        format_conversational_prompt([{"role": "user", "content": "Hi"}], tokenizer)


def test_reserve_output_tokens_override_controls_truncation():
    tokenizer = SimpleTokenizer(chat_template=CHAT_TEMPLATE)
    full_prompt = "Explain quantum computing in one paragraph."

    no_reserve = prepare_benchmark_prompts(make_config(reserve_output_tokens=0), tokenizer, max_input_length=6)
    with_reserve = prepare_benchmark_prompts(make_config(reserve_output_tokens=2), tokenizer, max_input_length=6)

    assert no_reserve["short"][0] == full_prompt
    assert with_reserve["short"][0] == "Explain quantum computing in"


def test_reserve_larger_than_context_is_rejected():
    tokenizer = SimpleTokenizer(chat_template=CHAT_TEMPLATE)

    with pytest.raises(ValueError, match="reserve_output_tokens"):
        prepare_benchmark_prompts(make_config(), tokenizer, max_input_length=2)
