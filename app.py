import os

import gradio as gr

from eval import generate_answer, load_model

CKPT_DIR = os.environ.get("CKPT_DIR", "runs")
MODELS = {
    "Scratchpad + random positions (best)": ("add_scratch_randpos_seed0", "scratch"),
    "Direct answer + random positions": ("add_plain_randpos_seed0", "plain"),
}
_cache = {}


def get_model(choice):
    name, fmt = MODELS[choice]
    if name not in _cache:
        _cache[name] = load_model(os.path.join(CKPT_DIR, f"{name}.pt"))[0]
    return _cache[name], fmt


def solve(a, b, choice):
    try:
        a, b = int(a), int(b)
    except (TypeError, ValueError):
        return "Enter two whole numbers.", ""
    if a < 0 or b < 0 or max(len(str(a)), len(str(b))) > 8:
        return "Use non-negative numbers with at most 8 digits.", ""

    model, fmt = get_model(choice)
    text, pred = generate_answer(model, a, b, fmt)

    # show each scratchpad step on its own line
    work = (
        text.rstrip("$").replace("|", "\n").replace(">", "\n→ answer: ")
        if fmt == "scratch"
        else text.rstrip("$")
    )

    n = max(len(str(a)), len(str(b)))
    note = (
        " (longer than anything seen in training: trained on 1–5 digits)"
        if n > 5
        else ""
    )
    verdict = "✓ correct" if pred == a + b else f"✗ wrong (true answer: {a + b})"
    return work, f"Model answer: {pred}  →  {verdict}{note}"

BEST, DIRECT = list(MODELS)

demo = gr.Interface(
    fn=solve,
    inputs=[
        gr.Textbox(label="a", value="357"),
        gr.Textbox(label="b", value="68"),
        gr.Radio(list(MODELS), value=BEST, label="Model"),
    ],
    outputs=[
        gr.Textbox(label="Model's work", lines=10),
        gr.Textbox(label="Result"),
    ],
    title="Does showing its work help a tiny transformer do math?",
    description="A 0.8M-parameter GPT trained from scratch on 1–5 digit addition. "
                "Try 6–8 digit numbers to see length generalization (and its failures).",
    examples=[
        ["357", "68", BEST],
        ["4999", "5001", BEST],
        ["123456", "654321", BEST],
        ["123456", "654321", DIRECT],
        ["99999999", "1", BEST],
    ],
    flagging_mode="never",
)

if __name__ == "__main__":
    demo.launch()
