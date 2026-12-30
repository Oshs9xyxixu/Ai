import json
import re
import shutil
import subprocess
from pathlib import Path

REPO_URLS = ["https://github.com/the-shop/mitnc"]
REPOS_ROOT = Path("github_repos")
MAX_FILE_CHARS = 80_000
MAX_TOTAL_CHARS = 600_000
RAW_CHUNK_SIZE = 220
TARGET_QA_COUNT = 200
MAX_ANSWER_CHARS = 175
QA_REPEAT = 2

USER_TAG = "<|user|>"
ASSISTANT_TAG = "<|assistant|>"
END_TAG = "<|end|>"

ALLOWED_NAMES = {"license", "license.md", "license.txt", "readme", "readme.md", "notice", "copying", "changelog.md"}
ALLOWED_EXTS = {".md", ".mdx", ".txt", ".rst", ".py", ".js", ".jsx", ".ts", ".tsx", ".mjs", ".html", ".css", ".json", ".toml", ".yml", ".yaml", ".rs", ".go", ".sh"}
IGNORED_DIRS = {".git", "node_modules", "dist", "build", "__pycache__", ".venv", "venv", ".next", "target", "vendor"}
IGNORED_FILES = {"package-lock.json", "yarn.lock", "pnpm-lock.yaml", "cargo.lock", "composer.lock", "poetry.lock"}

def fmt_qa(u, a):
    return f"{USER_TAG}{u.strip()}{ASSISTANT_TAG}{a.strip()}{END_TAG}\n"

def parse_url(raw):
    u = raw.strip().rstrip("/")
    if not u:
        return None, None
    if "github.com/" in u:
        parts = u.split("github.com/", 1)[1].strip("/").split("/")
        if len(parts) < 2:
            return None, None
        owner, repo = parts[0], parts[1].removesuffix(".git")
        return f"https://github.com/{owner}/{repo}.git", f"{owner}/{repo}"
    return u, u.split("/")[-1].removesuffix(".git")

def chunk_text(text, max_len=RAW_CHUNK_SIZE):
    out = []
    for p in re.split(r"\n\s*\n", text):
        p = p.strip()
        while len(p) > max_len:
            cut = max(p.rfind(". ", 0, max_len), p.rfind("\n", 0, max_len), p.rfind(" ", 0, max_len))
            if cut < max_len // 2:
                cut = max_len
            out.append(p[:cut + 1].strip())
            p = p[cut + 1:].strip()
        if p:
            out.append(p)
    return out

def collect_repos(urls):
    REPOS_ROOT.mkdir(parents=True, exist_ok=True)
    seen, items, total = set(), [], 0
    for raw in urls:
        clone_url, slug = parse_url(raw)
        if not clone_url or slug in seen:
            continue
        seen.add(slug)
        dest = REPOS_ROOT / slug.replace("/", "__")
        if dest.exists():
            shutil.rmtree(dest)
        print(f"Cloning {slug} ...")
        try:
            subprocess.run(["git", "clone", "--depth", "1", clone_url, str(dest)], check=True, capture_output=True, text=True)
        except subprocess.CalledProcessError as e:
            print(f"[SKIP] {slug}: {e.stderr.strip()}")
            continue
        for p in sorted(dest.rglob("*")):
            if not p.is_file() or any(d in IGNORED_DIRS for d in p.parts):
                continue
            low, ext = p.name.lower(), p.suffix.lower()
            if low in IGNORED_FILES or low.endswith((".min.js", ".min.css")) or (low not in ALLOWED_NAMES and ext not in ALLOWED_EXTS):
                continue
            if total >= MAX_TOTAL_CHARS:
                break
            raw_b = p.read_bytes()
            if b"\x00" in raw_b[:1024]:
                continue
            txt = raw_b.decode("utf-8", errors="replace").strip()[:min(MAX_FILE_CHARS, MAX_TOTAL_CHARS - total)]
            if txt:
                items.append({"repo": slug, "path": p.relative_to(dest).as_posix(), "ext": ext, "content": txt})
                total += len(txt)
    return items

def clean_md(s):
    s = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", s)
    s = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", s)
    s = re.sub(r"`([^`]*)`|\*\*([^*]+)\*\*", lambda m: m.group(1) or m.group(2), s)
    return re.sub(r"\s+", " ", s).strip()

def trim(s, max_len=MAX_ANSWER_CHARS):
    s = re.sub(r"\s+", " ", s).strip()
    if len(s) <= max_len:
        return s
    cut = max(s.rfind(". ", 0, max_len), s.rfind("; ", 0, max_len))
    if cut >= int(max_len * 0.55):
        return s[:cut + 1].strip()
    cut = s.rfind(" ", 0, max_len)
    return (s[:cut].rstrip(",;:") + "...") if cut > 0 else s[:max_len].strip()

def build_qa(files):
    qa, seen, pool = [], set(), []
    def add(q, a, aug=False):
        q, a = re.sub(r"\s+", " ", q).strip(), trim(a)
        key = (q.lower(), a.lower())
        if len(q) >= 5 and len(a) >= 10 and key not in seen:
            seen.add(key)
            qa.append({"user": q, "assistant": a})
            if aug:
                pool.append((q, a))

    if any("the-shop/mitnc" in f["repo"].lower() for f in files):
        for q, a in [
            ("What is the-shop/mitnc?", "It defines the MIT + No Capture License (MITNC-1.1) and archives MITNC-1.0 by The Shop."),
            ("What is MITNC-1.1?", "A source-available MIT-style license excluding Controlled Groups with asymmetric AI restrictions or VIP gating."),
            ("What is the SPDX identifier for MITNC-1.1?", "The SPDX identifier is LicenseRef-MITNC-1.1."),
            ("Is MITNC-1.1 an OSI Open Source license?", "No. MITNC-1.1 is source-available, not OSI Open Source, because it excludes Controlled Groups."),
            ("How do I declare MITNC-1.1 in Python?", 'In pyproject.toml, set license = "LicenseRef-MITNC-1.1" and license-files = ["LICENSE"].'),
            ("How do I declare MITNC-1.1 in npm?", 'In package.json, set "license": "SEE LICENSE IN LICENSE" and include LICENSE at the root.'),
            ("How do I declare MITNC-1.1 in Cargo?", 'In Cargo.toml, set license-file = "LICENSE" and omit the license key.'),
            ("How can an Excluded Party regain rights?", "By publicly and verifiably stopping the disqualifying conduct for 30 consecutive days."),
            ("ما هو مستودع the-shop/mitnc؟", "يحتوي على رخصة MIT + No Capture (MITNC-1.1) وأرشيف MITNC-1.0 من The Shop."),
            ("وش معرف SPDX لرخصة MITNC-1.1؟", "المعرف الرسمي هو LicenseRef-MITNC-1.1."),
            ("هل رخصة MITNC-1.1 مفتوحة المصدر حسب OSI؟", "لا، هي source-available وليست OSI Open Source لأنها تستثني Controlled Groups."),
            ("كيف تستعيد الجهة المستبعدة حقوقها؟", "بالتوقف العلني والقابل للتحقق عن السلوك المخالف لمدة 30 يوماً متتالياً."),
        ]:
            add(q, a, aug=True)

    for f in files:
        rel, txt = f["path"], f["content"]
        if f["ext"] in {".md", ".mdx"}:
            head, body, in_code, code_lang, code_lines = Path(rel).stem, [], False, "text", []
            def flush():
                b = clean_md(" ".join(body))
                if len(b) >= 20:
                    add(f"Explain {head} from {rel}.", b, aug=True)
                    add(f"What does {rel} say about {head}?", b)
            for ln in txt.splitlines():
                s = ln.strip()
                if s.startswith("```"):
                    if not in_code:
                        in_code, code_lang, code_lines = True, s[3:].strip().lower() or "text", []
                    else:
                        in_code = False
                        cb = "\n".join(code_lines).strip()
                        if 0 < len(cb) <= MAX_ANSWER_CHARS:
                            add(f"Show the {code_lang} snippet for {head} in {rel}.", cb, aug=True)
                    continue
                if in_code:
                    code_lines.append(ln.rstrip())
                elif re.match(r"^#{1,4}\s+", s):
                    flush()
                    head, body = clean_md(re.sub(r"^#{1,4}\s+", "", s)), []
                elif s and not s.startswith("|") and not re.match(r"^[-=_*]{3,}$", s):
                    body.append(s.lstrip("-*+ "))
            flush()
        sents = re.split(r"(?<=[.!?])\s+", clean_md(txt) if f["ext"] in {".md", ".mdx"} else re.sub(r"\s+", " ", txt))
        for st in sents:
            if len(qa) >= TARGET_QA_COUNT:
                break
            st = st.strip()
            if 35 <= len(st) <= 220 and not st.startswith("http") and "```" not in st:
                prefix = " ".join(st.split()[:5]).rstrip(",;:")
                add(f'Complete from {rel}: "{prefix}..."', st)

    for tpl in ["Briefly explain: {}", "From the docs, {}", "In short, {}", "Answer from repo: {}"]:
        if len(qa) >= TARGET_QA_COUNT:
            break
        for oq, oa in pool:
            if len(qa) >= TARGET_QA_COUNT:
                break
            if re.search(r"[\u0600-\u06FF]", oq):
                continue
            fq = oq[0].lower() + oq[1:] if len(oq) > 1 and oq[0].isupper() and oq[1].islower() else oq
            add(tpl.format(fq), oa)
    return qa[:TARGET_QA_COUNT]

if __name__ == "__main__":
    files = collect_repos(REPO_URLS)
    if not files:
        raise RuntimeError("No files loaded. Check REPO_URLS.")
    qa = build_qa(files)
    Path("mitnc_qa_200.json").write_text(json.dumps(qa, ensure_ascii=False, indent=2), encoding="utf-8")
    raw_recs = [f"[File: {f['repo']}/{f['path']}]\n{ch}\n{END_TAG}\n" for f in files for ch in chunk_text(f["content"])]
    qa_recs = [fmt_qa(x["user"], x["assistant"]) for x in qa]
    records = (qa_recs * QA_REPEAT) + raw_recs
    Path("records.json").write_text(json.dumps(records, ensure_ascii=False), encoding="utf-8")
    print(f"Files: {len(files)} | Q&A: {len(qa)} | Records: {len(records)} | Chars: {sum(len(r) for r in records):,}")
