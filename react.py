import re
from llm import llm

HEADER = """You are the machine learning experimenter and asked to finish the given objective below. To accomplish the task, you have access to the following tools:

{tool_desc}

Use the following format:

Task: the input task you must solve
Thought: you should always think about what to do
Action: the action to take, should be one of [{tool_names}]
Action Input: the input to the action
Observation: the result of the action
... (this Thought/Action/Action Input/Observation can repeat N times)
Thought: I now know the final answer
Final Answer: the final answer to the original input question

"""


def run_react(tools, task, seed, max_steps=8):
    """tools: {name: (description, fn(str)->str)}. Returns (final_answer or None, transcript)."""
    desc = "\n".join(f'Name: "{n}"\nDescription: "{d}"' for n, (d, _) in tools.items())
    head = HEADER.format(tool_desc=desc, tool_names=", ".join(tools))
    scratch = ""
    for step in range(max_steps):
        prompt = head + f"Task: {task}\nThought:" + scratch
        text = llm(prompt, system="", json_mode=False, temperature=0.0,
                   seed=seed, stop=["Observation:"])
        if "Final Answer:" in text:
            return text.split("Final Answer:", 1)[1].strip(), scratch + text
        m = re.search(r"Action:\s*(.+?)\s*\nAction Input:\s*(.*)", text, re.S)
        if not m:
            obs = "Could not parse. Use the exact format: Action: <tool name> then Action Input: <input>."
        else:
            name, arg = m.group(1).strip(), m.group(2).strip()
            fn = tools.get(name, (None, None))[1]
            try:
                obs = fn(arg) if fn else f"Unknown tool {name!r}. Valid tools: {list(tools)}"
            except Exception as e:
                obs = f"Tool error: {e}"
        print(f"   [step {step}] action={m.group(1).strip() if m else None!r} -> {str(obs)[:120]}")
        scratch += text + f"\nObservation: {obs}\nThought:"
    return None, scratch