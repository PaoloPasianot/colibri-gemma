"""openai_server.render_chat_gemma4 against Gemma 4's own chat template, byte for byte, and
parse_gemma4_tool_calls on what the model writes.

The template's outputs are tests/gemma4_chat_golden.json (tools/make_gemma4_chat_golden.py renders
them with jinja2 from the release's template, offline); this test needs nothing but the stdlib."""
import json
import os
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import openai_server as srv  # noqa: E402

GOLDEN = json.loads((HERE / "gemma4_chat_golden.json").read_text(encoding="utf-8"))


class Gemma4ChatTemplateTest(unittest.TestCase):
    def test_every_case_is_the_templates_output(self):
        for name, case in GOLDEN["cases"].items():
            spec = case["input"]
            with self.subTest(case=name):
                got = srv.render_chat_gemma4(spec["messages"], spec.get("enable_thinking", False), None,
                                             spec.get("tools"), None, spec.get("add_generation_prompt", True))
                self.assertEqual(got, case["output"])

    def test_json_string_arguments_render_as_the_object(self):
        """An OpenAI client's JSON-string arguments render as the object's notation, the one the
        model wrote: the golden case with the object holds the bytes."""
        case = GOLDEN["cases"]["tool_args_values"]
        messages = json.loads(json.dumps(case["input"]["messages"]))
        call = messages[1]["tool_calls"][0]["function"]
        call["arguments"] = json.dumps(call["arguments"])
        got = srv.render_chat_gemma4(messages, False, None, case["input"]["tools"])
        self.assertEqual(got, case["output"])

    def test_the_dispatch_renders_gemma4(self):
        old = srv.ARCH
        try:
            srv.ARCH = "gemma4"
            case = GOLDEN["cases"]["tools_declared"]["input"]
            self.assertEqual(srv.render_chat_for_arch(case["messages"], False, None, case["tools"]),
                             GOLDEN["cases"]["tools_declared"]["output"])
            os.environ["COLI_GEMMA4_EMPTY_THOUGHT"] = "1"
            try:
                self.assertEqual(srv.render_chat_for_arch(case["messages"], False, None, case["tools"]),
                                 GOLDEN["cases"]["tools_declared"]["output"] + "<|channel>thought\n<channel|>")
            finally:
                del os.environ["COLI_GEMMA4_EMPTY_THOUGHT"]
        finally:
            srv.ARCH = old


class Gemma4ToolCallTest(unittest.TestCase):
    TOOLS = GOLDEN["cases"]["tools_rich_schema"]["input"]["tools"] + \
        GOLDEN["cases"]["tools_declared"]["input"]["tools"]

    def test_a_call_in_the_models_notation(self):
        reply = ('Controllo.<|tool_call>call:get_weather{city:<|"|>Roma, centro<|"|>,unit:<|"|>celsius<|"|>}'
                 '<tool_call|>')
        content, calls = srv.parse_gemma4_tool_calls(reply, self.TOOLS)
        self.assertEqual(content, "Controllo.")
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["function"]["name"], "get_weather")
        self.assertEqual(json.loads(calls[0]["function"]["arguments"]), {"city": "Roma, centro", "unit": "celsius"})

    def test_nested_values_and_two_calls(self):
        reply = ('<|tool_call>call:save_report{patient_id:<|"|>A-1<|"|>,values:[{flag:<|"|>high<|"|>,'
                 'name:<|"|>HbA1c<|"|>,value:8.1},{name:<|"|>Hb<|"|>,value:11}],urgent:false,meta:{source:null},'
                 'tags:[<|"|>a<|"|>,<|"|>b<|"|>]}<tool_call|><|tool_call>call:get_weather{city:<|"|>Milano<|"|>}<tool_call|>')
        content, calls = srv.parse_gemma4_tool_calls(reply, self.TOOLS)
        self.assertEqual(content, "")
        self.assertEqual([c["function"]["name"] for c in calls], ["save_report", "get_weather"])
        self.assertEqual(json.loads(calls[0]["function"]["arguments"]), {
            "patient_id": "A-1", "values": [{"flag": "high", "name": "HbA1c", "value": 8.1},
                                            {"name": "Hb", "value": 11}],
            "urgent": False, "meta": {"source": None}, "tags": ["a", "b"]})

    def test_the_rendered_history_round_trips(self):
        """What the parser makes of a call renders back to the call's own bytes."""
        golden = GOLDEN["cases"]["tool_args_values"]
        rendered = golden["output"]
        start = rendered.index(srv.GEMMA4_CALL_OPEN)
        end = rendered.index(srv.GEMMA4_CALL_CLOSE) + len(srv.GEMMA4_CALL_CLOSE)
        _, calls = srv.parse_gemma4_tool_calls(rendered[start:end], self.TOOLS)
        self.assertEqual(json.loads(calls[0]["function"]["arguments"]),
                         golden["input"]["messages"][1]["tool_calls"][0]["function"]["arguments"])

    def test_refusals_leave_text(self):
        for reply in ('<|tool_call>call:unknown_tool{a:1}<tool_call|>',
                      '<|tool_call>call:get_weather{city:<|"|>Roma}<tool_call|>',
                      '<|tool_call>call:get_weather{city:<|"|>Roma<|"|>}',
                      'no call at all'):
            with self.subTest(reply=reply):
                content, calls = srv.parse_gemma4_tool_calls(reply, self.TOOLS)
                self.assertEqual(calls, [])
                self.assertEqual(content, reply.strip())

    def test_a_call_inside_the_reasoning_ends_it(self):
        old = srv.ARCH
        try:
            srv.ARCH = "gemma4"
            reply = '<|channel>thought\nI will read it.<|tool_call>call:get_weather{city:<|"|>Roma<|"|>}<tool_call|>'
            thinking, answer, _ = srv._split_thinking(reply, False, False)
            self.assertEqual(thinking, "I will read it.")
            _, calls = srv.parse_gemma4_tool_calls(answer, self.TOOLS)
            self.assertEqual([c["function"]["name"] for c in calls], ["get_weather"])
            # in pieces, the markers split across them
            got_t, got_a = [], []
            split = srv._thinking_stream_split(got_t.append, got_a.append, initial_thinking=False)
            for i in range(0, len(reply), 3):
                split.feed(reply[i:i + 3])
            split.finish()
            self.assertEqual(("".join(got_t), "".join(got_a)), (thinking, answer))
        finally:
            srv.ARCH = old

    def test_the_empty_thought_after_the_cue(self):
        old = srv.ARCH
        os.environ["COLI_GEMMA4_EMPTY_THOUGHT"] = "1"
        try:
            srv.ARCH = "gemma4"
            for name in ("user", "tool_call_and_response"):
                case = GOLDEN["cases"][name]
                got = srv.render_chat_for_arch(case["input"]["messages"], False, None, case["input"].get("tools"))
                self.assertEqual(got, case["output"] + "<|channel>thought\n<channel|>")
            case = GOLDEN["cases"]["thinking"]
            self.assertEqual(srv.render_chat_for_arch(case["input"]["messages"], True, None), case["output"])
            case = GOLDEN["cases"]["tool_call_unanswered"]   # ends on <|tool_response>: the client's turn
            self.assertEqual(srv.render_chat_for_arch(case["input"]["messages"], False, None, case["input"]["tools"]),
                             case["output"])
        finally:
            srv.ARCH = old
            del os.environ["COLI_GEMMA4_EMPTY_THOUGHT"]

    def test_reasoning_split(self):
        old = srv.ARCH
        try:
            srv.ARCH = "gemma4"
            thinking, answer, _ = srv._split_thinking("<|channel>thought\nlet me see<channel|>The answer.", True, False)
            self.assertEqual((thinking, answer), ("let me see", "The answer."))
        finally:
            srv.ARCH = old


if __name__ == "__main__":
    unittest.main()
