import json
import re
from pathlib import Path

USER_TAG = "<|user|>"
ASSISTANT_TAG = "<|assistant|>"
END_TAG = "<|end|>"
SPECIAL_TOKENS = ["<|pad|>", "<|unk|>", USER_TAG, ASSISTANT_TAG, END_TAG]

class CharTokenizer:
    def __init__(self, itos, special_tokens=SPECIAL_TOKENS):
        self.special_tokens = list(special_tokens)
        self.special_set = set(self.special_tokens)
        self.itos = list(itos)
        self.stoi = {t: i for i, t in enumerate(self.itos)}
        escaped = "|".join(re.escape(t) for t in self.special_tokens)
        self._split_re = re.compile(f"({escaped})")
        self.pad_id = self.stoi["<|pad|>"]
        self.unk_id = self.stoi["<|unk|>"]
        self.user_id = self.stoi[USER_TAG]
        self.assistant_id = self.stoi[ASSISTANT_TAG]
        self.end_id = self.stoi[END_TAG]

    @property
    def vocab_size(self):
        return len(self.itos)

    @classmethod
    def fit(cls, text, special_tokens=SPECIAL_TOKENS):
        escaped = "|".join(re.escape(t) for t in special_tokens)
        split_re = re.compile(f"({escaped})")
        sset = set(special_tokens)
        chars = set()
        for part in split_re.split(text):
            if part and part not in sset:
                chars.update(part)
        return cls(list(special_tokens) + sorted(chars), special_tokens)

    def encode(self, text):
        ids = []
        for part in self._split_re.split(text):
            if not part:
                continue
            if part in self.special_set:
                ids.append(self.stoi[part])
            else:
                ids.extend(self.stoi.get(ch, self.unk_id) for ch in part)
        return ids

    def decode(self, ids, skip_special=False):
        out = []
        for idx in ids:
            tok = self.itos[int(idx)]
            if skip_special and tok in self.special_set:
                continue
            out.append(tok)
        return "".join(out)

    def save(self, path):
        data = {"itos": self.itos, "special_tokens": self.special_tokens}
        Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path):
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(d["itos"], d["special_tokens"])
