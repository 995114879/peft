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

"""
Data handling utilities for PEFT benchmarking.
"""

import json
import os
from typing import Optional

from transformers import PreTrainedTokenizer
from utils import BenchmarkConfig


DEFAULT_PROMPTS_PATH = os.path.join(os.path.dirname(__file__), "configs", "prompts.json")
DEFAULT_CONVERSATIONAL_PROMPTS_PATH = os.path.join(os.path.dirname(__file__), "configs", "conversational_prompts.json")

CHAT_ROLES = ("system", "user", "assistant")


def _get_config_value(config: dict | BenchmarkConfig, key: str, default):
    """Read a benchmark setting from either a dict or a BenchmarkConfig."""
    if isinstance(config, dict):
        value = config.get(key)
    else:
        value = getattr(config, key, None)
    return default if value is None else value


def load_test_prompts(config: dict | BenchmarkConfig) -> dict[str, list]:
    """
    Load prompts from JSON file.

    A prompt entry is either a plain string or a list of chat messages. Chat
    message prompts are returned as-is and formatted with the tokenizer's chat
    template by ``prepare_benchmark_prompts``.

    Args:
        config: Configuration containing prompts file path

    Returns:
        dictionary with prompts by category
    """
    prompts_file = _get_config_value(config, "prompts_file", DEFAULT_PROMPTS_PATH)

    with open(prompts_file) as f:
        prompts = json.load(f)

    return prompts


def _validate_chat_messages(messages: list[dict]) -> None:
    """Validate the structure and role ordering of a chat prompt."""
    if not isinstance(messages, list) or not messages:
        raise ValueError("A conversational prompt must be a non-empty list of messages")

    for message in messages:
        if not isinstance(message, dict):
            raise TypeError(f"Each chat message must be a dict, got {type(message).__name__}")
        if "role" not in message or "content" not in message:
            raise ValueError("Each chat message must contain 'role' and 'content'")
        if message["role"] not in CHAT_ROLES:
            raise ValueError(f"Invalid chat role {message['role']!r}; expected one of {CHAT_ROLES}")

    roles = [message["role"] for message in messages]
    system_positions = [index for index, role in enumerate(roles) if role == "system"]
    if system_positions and system_positions != [0]:
        raise ValueError("A system message may only appear as the first message")

    turns = [role for role in roles if role != "system"]
    if not turns or turns[0] != "user":
        raise ValueError("A conversational prompt must start with a user message")

    for index, role in enumerate(turns):
        expected = "user" if index % 2 == 0 else "assistant"
        if role != expected:
            raise ValueError("Chat roles must alternate between user and assistant")


def format_conversational_prompt(messages: list[dict], tokenizer: PreTrainedTokenizer) -> str:
    """Format a multi-turn chat prompt using the tokenizer's chat template."""
    _validate_chat_messages(messages)

    if getattr(tokenizer, "chat_template", None) is None:
        raise ValueError("Tokenizer does not define a chat_template, which is required for conversational prompts")

    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def truncate_prompt_for_model(
    prompt: str,
    tokenizer: PreTrainedTokenizer,
    max_length: Optional[int] = None,
    reserve_output_tokens: int = 50,
) -> str:
    """
    Truncate a prompt to fit within the model's context window.

    Args:
        prompt: Input prompt
        tokenizer: Model tokenizer
        max_length: Maximum sequence length (if None, uses model's max_length)
        reserve_output_tokens: Number of tokens to reserve for response

    Returns:
        Truncated prompt
    """
    if max_length is None:
        if hasattr(tokenizer, "model_max_length"):
            max_length = tokenizer.model_max_length
        else:
            max_length = 2048

    max_prompt_length = max_length - reserve_output_tokens
    if max_prompt_length <= 0:
        raise ValueError(
            f"reserve_output_tokens ({reserve_output_tokens}) must be smaller than max_length ({max_length})"
        )
    input_ids = tokenizer.encode(prompt, return_tensors="pt")[0]

    if len(input_ids) <= max_prompt_length:
        return prompt

    truncated_ids = input_ids[:max_prompt_length]
    truncated_prompt = tokenizer.decode(truncated_ids, skip_special_tokens=True)

    return truncated_prompt


def prepare_benchmark_prompts(
    config: BenchmarkConfig,
    tokenizer: PreTrainedTokenizer,
    max_input_length: Optional[int] = None,
    seed: int = 42,
) -> dict[str, list[str]]:
    """
    Prepare prompts for benchmarking, ensuring appropriate length and variety.
    Always returns all prompt categories for consistent benchmarking.

    Args:
        config: Benchmark configuration
        tokenizer: Model tokenizer
        max_input_length: Maximum input length (overrides model default if provided)
        seed: Random seed (kept for backwards compatibility)

    Returns:
        Dictionary with processed prompts by category (all categories included)
    """
    all_prompts = load_test_prompts(config)
    reserve_output_tokens = _get_config_value(config, "reserve_output_tokens", 50)

    processed_prompts = {}
    for category, prompts in all_prompts.items():
        truncated_prompts = []
        for prompt in prompts:
            if isinstance(prompt, list):
                prompt = format_conversational_prompt(prompt, tokenizer)
            truncated_prompts.append(
                truncate_prompt_for_model(
                    prompt,
                    tokenizer,
                    max_length=max_input_length,
                    reserve_output_tokens=reserve_output_tokens,
                )
            )

        processed_prompts[category] = truncated_prompts

    return processed_prompts
