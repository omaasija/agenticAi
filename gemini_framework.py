"""
gemini_framework.py — Gemini-powered ReAct agent framework.

Replaces the simulated LLM with real Gemini function calling.
Requires: pip install google-generativeai
Usage:  set GEMINI_API_KEY=your_key  (or pass api_key= to GeminiAgent)
"""

from __future__ import annotations
import json, re, os, time
from dataclasses import dataclass, field
from typing import Any

import google.generativeai as genai
from google.generativeai import protos


# ── Tool definition (same interface as agent_framework.Tool) ──

@dataclass
class Tool:
    name: str
    description: str
    input_schema: dict  # JSON-Schema dict
    output_schema: dict
    fn: callable
    timeout_s: float = 10.0
    cost_budget: float = 0.05
    is_idempotent: bool = False

    def call(self, args: dict) -> Any:
        return self.fn(args)


# ── Domain types ──────────────────────────────────────────────

@dataclass
class Observation:
    tool: str
    args: dict
    result: Any
    duration_ms: float

@dataclass
class Turn:
    index: int
    response: Any  # raw Gemini response content
    tool_calls: list[tuple[str, dict]]
    observations: list[Observation]
    text: str | None = None


# ── Gemini agent ──────────────────────────────────────────────

class GeminiAgent:
    """
    ReAct agent powered by Gemini function calling.
    """
    def __init__(self, tools: list[Tool], system: str = "",
                 model: str = "gemini-2.0-flash-001",
                 api_key: str | None = None, max_turns: int = 6,
                 verbose: bool = True):
        key = api_key or os.environ.get("GEMINI_API_KEY")
        if not key:
            raise ValueError("GEMINI_API_KEY not set. Pass api_key= or set env var.")
        genai.configure(api_key=key)

        self.tools = {t.name: t for t in tools}
        self.model_name = model
        self.system = system
        self.max_turns = max_turns
        self.verbose = verbose
        self.lm_call_count = 0

        # Build Gemini tool declarations
        self._gemini_tools = self._build_tools(tools)

    def _build_tools(self, tools: list[Tool]) -> list[dict]:
        declarations = []
        for t in tools:
            decl = {
                "name": t.name,
                "description": t.description,
                "parameters": t.input_schema,
            }
            declarations.append(decl)
        return [{"function_declarations": declarations}]

    def log(self, msg: str):
        if self.verbose:
            print(msg)

    def run(self, user_query: str) -> dict:
        """
        Run the agent loop with Gemini.
        Returns a dict with: response, turns, tool_calls_count, lm_calls, duration_ms.
        """
        start = time.time()
        self.lm_call_count = 0

        model = genai.GenerativeModel(
            self.model_name,
            system_instruction=self.system,
            tools=self._gemini_tools,
        )
        chat = model.start_chat(enable_automatic_function_calling=False)

        self.log(f"\n{'='*60}")
        self.log(f" USER: {user_query}")
        self.log(f"{'='*60}")

        turns = []
        total_tool_calls = 0
        final_response = None
        msg = user_query

        for turn_i in range(1, self.max_turns + 1):
            self.log(f"\n--- Turn {turn_i} ---")

            # ── Call Gemini ──
            self.lm_call_count += 1
            response = chat.send_message(msg)
            candidate = response.candidates[0]
            part = candidate.content.parts[0]

            tool_calls = []
            observations = []

            # ── Check for function call ──
            if hasattr(part, 'function_call') and part.function_call is not None:
                fc = part.function_call
                tool_name = fc.name
                args = {k: v for k, v in fc.args.items()}

                tool = self.tools.get(tool_name)
                if not tool:
                    self.log(f"  ERR: tool '{tool_name}' not found")
                    msg = f"Tool '{tool_name}' not found. Available: {list(self.tools.keys())}"
                    continue

                tool_calls.append((tool_name, args))
                self.log(f"  ACT: {tool_name}({json.dumps(args)})")

                # Execute
                t0 = time.time()
                result = tool.call(args)
                elapsed = (time.time() - t0) * 1000

                observations.append(Observation(
                    tool=tool_name, args=args, result=result,
                    duration_ms=round(elapsed, 1),
                ))
                total_tool_calls += 1
                self.log(f"  OBSERVE: {json.dumps(result) if isinstance(result, dict) else result}")

                # Send result back to Gemini
                resp_part = protos.Part(
                    function_response=protos.FunctionResponse(
                        name=tool_name,
                        response={"result": result},
                    )
                )
                self.lm_call_count += 1
                response = chat.send_message(
                    protos.Content(parts=[resp_part], role="user")
                )
                candidate = response.candidates[0]
                part = candidate.content.parts[0]

                # Check if Gemini now returns text (done) or another function call
                if hasattr(part, 'text') and part.text:
                    final_response = part.text
                    self.log(f"  RESPOND: {final_response}")
                    turns.append(Turn(
                        index=turn_i, response=response,
                        tool_calls=tool_calls, observations=observations,
                        text=final_response,
                    ))
                    break
                elif hasattr(part, 'function_call') and part.function_call:
                    # Continue loop — Gemini wants to call another tool
                    msg = protos.Content(parts=[part], role="model")
                    turns.append(Turn(
                        index=turn_i, response=response,
                        tool_calls=tool_calls, observations=observations,
                    ))
                    continue
                else:
                    final_response = response.text if hasattr(response, 'text') else str(response)
                    turns.append(Turn(
                        index=turn_i, response=response,
                        tool_calls=tool_calls, observations=observations,
                        text=final_response,
                    ))
                    break

            elif hasattr(part, 'text') and part.text:
                final_response = part.text
                self.log(f"  RESPOND: {final_response}")
                turns.append(Turn(
                    index=turn_i, response=response,
                    tool_calls=[], observations=[],
                    text=final_response,
                ))
                break
            else:
                self.log(f"  Unknown response part: {part}")
                break
        else:
            self.log(f"\n  [!] Max turns ({self.max_turns}) reached.")
            final_response = final_response or "(max turns reached)"

        duration = round((time.time() - start) * 1000, 1)

        self.log(f"\n{'-'*60}")
        self.log(f" FINAL: {final_response}")
        self.log(f" Turns: {len(turns)} | LM calls: {self.lm_call_count} | "
                 f"Tool calls: {total_tool_calls} | Duration: {duration}ms")
        self.log(f"{'-'*60}\n")

        return {
            "response": final_response,
            "turns": [
                {"index": t.index, "tool_calls": t.tool_calls,
                 "text": t.text}
                for t in turns
            ],
            "tool_calls_count": total_tool_calls,
            "lm_calls": self.lm_call_count,
            "duration_ms": duration,
        }


# ── query() convenience ──────────────────────────────────────

def query(tools: list[Tool], prompt: str, system: str = "",
          model: str = "gemini-2.0-flash-001",
          max_turns: int = 6, api_key: str | None = None) -> dict:
    agent = GeminiAgent(tools=tools, system=system, model=model,
                        max_turns=max_turns, api_key=api_key,
                        verbose=False)
    return agent.run(prompt)
