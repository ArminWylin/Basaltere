"""Qwen4's dialect: the Qwen3-VL template, with Qwen4's own forced-call opener.

A `tool_choice: required` (any tool) opens `<tool_call>` alone, so the model picks the function; the opening used to
carry Qwen3's `<function=` prefix, which forced an unnamed function and broke multi-tool selection (#1697).
"""
from __future__ import annotations

from serve import frontend
from serve.models.qwen import Qwen


class Qwen4(Qwen):
    name = "qwen4"

    def forced_opening(self, name):
        if name is None:
            return frontend.CALL_START + "\n"
        return super().forced_opening(name)
