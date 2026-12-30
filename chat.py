import argparse
import json
from pathlib import Path
import torch

from model import MiniGPT
from tokenizer_lib import ASSISTANT_TAG, END_TAG, USER_TAG, CharTokenizer

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def load_bundle(folder="my_mini_ai"):
    p = Path(folder)
    cfg = json.loads((p / "config.json").read_text(encoding="utf-8"))
    tok = CharTokenizer.load(p / "tokenizer.json")
    m = MiniGPT(cfg).to(DEVICE)
    try:
        sd = torch.load(p / "model.pt", map_location=DEVICE, weights_only=True)
    except TypeError:
        sd = torch.load(p / "model.pt", map_location=DEVICE)
    m.load_state_dict(sd)
    m.eval()
    return m, tok

def make_reply(msg, hist, m, tok, temp=0.65, top_k=35, top_p=0.9, rep=1.15, max_new=120):
    reserve = min(max_new, max(48, m.context_length // 2))
    budget = max(8, m.context_length - reserve)
    cur = tok.encode(f"{USER_TAG}{msg}{ASSISTANT_TAG}")
    if len(cur) >= budget:
        ids = cur[-budget:]
    else:
        past = []
        for u, a in reversed(hist):
            t = tok.encode(f"{USER_TAG}{u}{ASSISTANT_TAG}{a}{END_TAG}\n")
            if len(past) + len(t) + len(cur) <= budget:
                past = t + past
            else:
                break
        ids = past + cur
    inp = torch.tensor([ids], dtype=torch.long, device=DEVICE)
    allow = max(1, min(max_new, m.context_length - len(ids)))
    out = m.generate(inp, max_new_tokens=allow, temperature=temp, top_k=top_k, top_p=top_p, repetition_penalty=rep, stop_ids=[tok.end_id, tok.user_id])
    return tok.decode(out[0, len(ids):].tolist(), skip_special=True).strip() or "(empty - raise temperature)"

def run_cli(m, tok):
    s = {"temp": 0.65, "top_k": 35, "top_p": 0.9, "rep": 1.15, "max_new": 120}
    hist = []
    print(f"Chat ready on {DEVICE}. Commands: /reset | /temp 0.7 | /rep 1.2 | /exit\n")
    while True:
        try:
            u = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not u:
            continue
        if u == "/exit":
            break
        if u == "/reset":
            hist.clear(); print("[cleared]"); continue
        if u.startswith("/temp "):
            try: s["temp"] = max(0.0, float(u.split()[1])); print(f"[temp={s['temp']}]")
            except ValueError: print("[usage: /temp 0.7]")
            continue
        if u.startswith("/rep "):
            try: s["rep"] = max(1.0, float(u.split()[1])); print(f"[rep={s['rep']}]")
            except ValueError: print("[usage: /rep 1.2]")
            continue
        r = make_reply(u, hist, m, tok, **s)
        print(f"Bot: {r}\n")
        hist.append((u, r))

def run_ui(m, tok):
    try:
        import gradio as gr
    except ImportError:
        print("Gradio not installed. Run: !pip install -q gradio")
        return
    def render(h):
        return "*Write a message below to chat*" if not h else "\n\n---\n\n".join(f"**You:** {u}\n\n**Bot:** {a}" for u, a in h)
    def send(msg, h, temp, max_t):
        msg = (msg or "").strip()
        if not msg: return "", render(h), h
        h = h + [(msg, make_reply(msg, h, m, tok, temp=temp, max_new=int(max_t)))]
        return "", render(h), h
    with gr.Blocks(title="My Mini GPT") as demo:
        gr.Markdown("## Mini GPT (Trained From Scratch)")
        st = gr.State([])
        view = gr.Markdown(render([]))
        box = gr.Textbox(label="Message", placeholder="Type Arabic or English...")
        temp_s = gr.Slider(0.0, 1.5, value=0.65, step=0.05, label="Temperature")
        max_s = gr.Slider(16, max(48, m.context_length - 32), value=min(120, m.context_length // 2), step=4, label="Max Tokens")
        with gr.Row():
            gr.Button("Send", variant="primary").click(send, [box, st, temp_s, max_s], [box, view, st])
            gr.Button("Clear").click(lambda: ("", render([]), []), None, [box, view, st])
        box.submit(send, [box, st, temp_s, max_s], [box, view, st])
    demo.launch(share=True, debug=False)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ui", action="store_true")
    args = ap.parse_args()
    model, tok = load_bundle()
    run_ui(model, tok) if args.ui else run_cli(model, tok)
