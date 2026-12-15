#!/usr/bin/env python3
"""Render tests/gemma4_chat_golden.json: Gemma 4's own chat template on a set of conversations.

Maintainer tool, run offline (it needs jinja2 and the template); CI never runs it. The template is
read from a Gemma 4 model folder (its chat_template.jinja, or tokenizer_config.json's chat_template:
a gguf_import folder has the GGUF's there) and rendered as transformers renders chat templates
(an immutable sandbox, trim_blocks, lstrip_blocks, loopcontrols). The file records each case's
input and the template's output, and the template's SHA-256; tests/test_gemma4_chat_template.py
holds openai_server.render_chat_gemma4 to them byte for byte.

Tool-call arguments are objects here: the template writes a JSON string's text as it is (its
string branch), and render_chat_gemma4 reads such a string back into an object first, which the
template's own comment advises; the test checks that difference on its own.

    python3 tools/make_gemma4_chat_golden.py --model ~/models/e4b
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent

WEATHER = {"type": "function", "function": {
    "name": "get_weather", "description": "Current weather in a city",
    "parameters": {"type": "object", "properties": {
        "city": {"type": "string", "description": "The city"},
        "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}},
        "required": ["city"]}}}
SHELL = {"type": "function", "function": {
    "name": "developer__shell", "description": "Run a shell command and return its output.",
    "parameters": {"type": "object", "properties": {
        "command": {"type": "string", "description": "the command"},
        "timeout": {"type": "integer", "description": "seconds", "nullable": True}},
        "required": ["command"]}}}
RICH = {"type": "function", "function": {
    "name": "save_report", "description": "Save a structured lab report",
    "parameters": {"type": "object", "properties": {
        "patient_id": {"type": "string"},
        "values": {"type": "array", "description": "the lab values",
                   "items": {"type": "object", "properties": {
                       "name": {"type": "string"}, "value": {"type": "number"},
                       "flag": {"type": "string", "enum": ["low", "normal", "high"]}},
                       "required": ["name", "value"]}},
        "tags": {"type": "array", "items": {"type": "string"}},
        "urgent": {"type": "boolean"},
        "meta": {"type": "object", "properties": {"source": {"type": "string"}}},
        "Zeta": {"description": "no type at all"}},
        "required": ["patient_id", "values"]}}}
NOPARAMS = {"type": "function", "function": {"name": "now", "description": "The time"}}

CASES = {
    "user": dict(messages=[{"role": "user", "content": "Ciao, come stai?"}]),
    "system_user": dict(messages=[{"role": "system", "content": "  Sei un assistente per medici.  "},
                                  {"role": "user", "content": "Riassumi il referto."}]),
    "developer_first": dict(messages=[{"role": "developer", "content": "Rispondi in italiano."},
                                      {"role": "user", "content": "Hi"}]),
    "multi_turn": dict(messages=[{"role": "user", "content": "Cos'è l'HbA1c?"},
                                 {"role": "assistant", "content": "  È l'emoglobina glicata.  "},
                                 {"role": "user", "content": "E il valore normale?"}]),
    "thinking": dict(messages=[{"role": "user", "content": "2+2?"}], enable_thinking=True),
    "thinking_system": dict(messages=[{"role": "system", "content": "Be brief."},
                                      {"role": "user", "content": "2+2?"}], enable_thinking=True),
    "past_thinking_stripped": dict(messages=[
        {"role": "user", "content": "q1"},
        {"role": "assistant", "content": "<|channel>thought\nreasoning here<channel|>The answer."},
        {"role": "user", "content": "q2"}]),
    "reasoning_content_after_last_user": dict(messages=[
        {"role": "user", "content": "q1"},
        {"role": "assistant", "content": "partial", "reasoning_content": "my thoughts"}],
        add_generation_prompt=False),
    "reasoning_content_before_last_user": dict(messages=[
        {"role": "user", "content": "q1"},
        {"role": "assistant", "content": "a1", "reasoning_content": "old thoughts"},
        {"role": "user", "content": "q2"}]),
    "tools_declared": dict(messages=[{"role": "user", "content": "Che tempo fa a Roma?"}],
                           tools=[WEATHER, SHELL]),
    "tools_rich_schema": dict(messages=[{"role": "user", "content": "save it"}], tools=[RICH, NOPARAMS]),
    "tools_with_system": dict(messages=[{"role": "system", "content": "You can call tools."},
                                        {"role": "user", "content": "ls"}], tools=[SHELL], enable_thinking=True),
    "tool_call_and_response": dict(messages=[
        {"role": "user", "content": "Che tempo fa a Roma?"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "call_1", "type": "function",
             "function": {"name": "get_weather", "arguments": {"city": "Roma", "unit": "celsius"}}}]},
        {"role": "tool", "tool_call_id": "call_1", "content": "18 gradi, sereno"}], tools=[WEATHER]),
    "tool_response_thinking": dict(messages=[
        {"role": "user", "content": "Che tempo fa a Roma?"},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "call_1", "type": "function",
             "function": {"name": "get_weather", "arguments": {"city": "Roma"}}}]},
        {"role": "tool", "tool_call_id": "call_1", "content": "18 gradi"}], tools=[WEATHER], enable_thinking=True),
    "tool_full_exchange": dict(messages=[
        {"role": "user", "content": "Che tempo fa a Roma e a Milano?"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "a", "type": "function", "function": {"name": "get_weather", "arguments": {"city": "Roma"}}},
            {"id": "b", "type": "function", "function": {"name": "get_weather", "arguments": {"city": "Milano"}}}]},
        {"role": "tool", "tool_call_id": "a", "content": "18"},
        {"role": "tool", "tool_call_id": "b", "content": [{"type": "text", "text": "12"}, {"type": "text", "text": " gradi"}]},
        {"role": "assistant", "content": "Roma 18, Milano 12."},
        {"role": "user", "content": "Grazie"}], tools=[WEATHER]),
    "tool_call_unanswered": dict(messages=[
        {"role": "user", "content": "ls"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "x", "type": "function",
             "function": {"name": "developer__shell", "arguments": {"command": "ls -la", "timeout": 30}}}]}],
        tools=[SHELL]),
    "tool_args_values": dict(messages=[
        {"role": "user", "content": "save"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "y", "type": "function", "function": {"name": "save_report", "arguments": {
                "patient_id": "A-1", "values": [{"name": "HbA1c", "value": 8.1, "flag": "high"},
                                                {"name": "Hb", "value": 11, "flag": None}],
                "tags": ["diabete", "controllo"], "urgent": False, "meta": {"source": "lab"}}}}]},
        {"role": "tool", "tool_call_id": "y", "content": "ok"}], tools=[RICH]),
    "tool_args_plain_string": dict(messages=[
        {"role": "user", "content": "now"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "z", "type": "function", "function": {"name": "now", "arguments": "zone:<|\"|>CET<|\"|>"}}]},
        {"role": "tool", "tool_call_id": "z", "content": "10:00"}], tools=[NOPARAMS]),
    "content_parts": dict(messages=[{"role": "user", "content": [
        {"type": "text", "text": "  Descrivi  "}, {"type": "image_url", "image_url": {"url": "x"}},
        {"type": "text", "text": " questo"}]}]),
    "assistant_continues": dict(messages=[
        {"role": "user", "content": "q"}, {"role": "assistant", "content": "first part"},
        {"role": "assistant", "content": "second part"}]),
    "no_generation_prompt": dict(messages=[{"role": "user", "content": "q"},
                                           {"role": "assistant", "content": "a"}], add_generation_prompt=False),
    "empty": dict(messages=[]),
}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", required=True, type=Path)
    ap.add_argument("--output", type=Path, default=HERE / "tests" / "gemma4_chat_golden.json")
    args = ap.parse_args()
    import jinja2
    from jinja2.sandbox import ImmutableSandboxedEnvironment
    path = args.model / "chat_template.jinja"
    template = path.read_text(encoding="utf-8") if path.exists() else \
        json.loads((args.model / "tokenizer_config.json").read_text(encoding="utf-8"))["chat_template"]

    def raise_exception(message):
        raise jinja2.exceptions.TemplateError(message)
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"])
    env.globals["raise_exception"] = raise_exception
    compiled = env.from_string(template)
    out = {"template_sha256": hashlib.sha256(template.encode("utf-8")).hexdigest(), "cases": {}}
    for name, case in CASES.items():
        kwargs = {"messages": case["messages"], "bos_token": "<bos>",
                  "add_generation_prompt": case.get("add_generation_prompt", True)}
        for key in ("tools", "enable_thinking"):
            if key in case:
                kwargs[key] = case[key]
        out["cases"][name] = {"input": case, "output": compiled.render(**kwargs)}
    args.output.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"{len(CASES)} cases -> {args.output}", file=sys.stderr)


if __name__ == "__main__":
    main()
