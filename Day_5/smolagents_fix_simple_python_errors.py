from smolagents import CodeAgent, TransformersModel, tool

@tool
def check_syntax(code: str) -> str:
    """
    Compiles Python source and reports the first syntax error, if any.

    Args:
        code: The Python source code to check.
    """
    try:
        compile(code, "<snippet>", "exec")
        return "OK: no syntax errors."
    except SyntaxError as e:
        line = (e.text or "").rstrip()
        caret = " " * ((e.offset or 1) - 1) + "^"
        return f"SyntaxError at line {e.lineno}: {e.msg}\n{line}\n{caret}"

@tool
def lint_code(code: str) -> str:
    """
    Runs pyflakes on Python source to find undefined names, unused imports and similar bugs.

    Args:
        code: The Python source code to lint.
    """
    import io
    from pyflakes.api import check
    from pyflakes.reporter import Reporter
    out, err = io.StringIO(), io.StringIO()
    n = check(code, "<snippet>", Reporter(out, err))
    return "OK: no lint warnings." if n == 0 else (out.getvalue() + err.getvalue()).strip()

model = TransformersModel(model_id="HuggingFaceTB/SmolLM3-3B",
                          temperature=0.2, max_new_tokens=1500, device_map="auto")
agent = CodeAgent(tools=[check_syntax, lint_code], model=model, max_steps=8)
agent.prompt_templates["system_prompt"] += "\n/no_think"

buggy = '''def area(r)
    return pi * r ** 2
print(area(3)
'''

fixed = agent.run(
    "The variable `snippet` holds buggy Python source. Fix it with minimal changes. "
    "After each edit, run check_syntax and lint_code on the new version. "
    "When both return OK, call final_answer with the corrected source.",
    additional_args={"snippet": buggy},
)
print(fixed)