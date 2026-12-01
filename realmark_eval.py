#!/usr/bin/env python3
"""Intelligence evaluation for RealMark: tasks, graders, statistics and report comparison.

Four parts, all on the Python standard library (SymPy is used by the math grader only when it is installed):

1. Hot-KV multi-hop: short memos to splice into a lane's long context, and a question whose answer needs every
   memo. Three families: `vt4hop` (a 4-hop chain of variable bindings), `nolima3hop` (three documents joined by
   world knowledge, with no words shared between the question and the last two) and `ledger4hop` (a codename
   lookup, then integer arithmetic over ledger entries, with a voided entry and another division's entry).
2. Agent tools: a small agent on an in-memory file tree, from gr8's bench (`gr8bench/agent_tools.py`), with the
   tree's values drawn from a seed.
3. Eval packs: a JSONL or JSON file of prompts with graders (exact, math, gsm8k, gpqa, code, bfcl, json).
4. Wilson intervals, the exact McNemar test, the `intelligence_eval` summary and a comparison of two reports.

Nothing here sends a request itself. The caller gives a `chat_fn`:

    chat_fn(messages, tools=None, max_tokens=2048, stream=True) -> {
        "content", "reasoning_content", "tool_calls", "finish_reason",
        "prompt_tokens", "completion_tokens", "cached_tokens", "latency_s"}
"""
from __future__ import annotations

import ast
import concurrent.futures as cf
import copy
import hashlib
import json
import math
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
from decimal import Decimal, InvalidOperation
from pathlib import Path

# ---------------------------------------------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------------------------------------------


def wilson_ci(k: int, n: int, z: float = 1.959964) -> list[float]:
    """Wilson score interval for k passes of n, as percentages [low, high] to one decimal."""
    if n <= 0:
        return [0.0, 0.0]
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / denom
    return [round(100 * max(0.0, center - half), 1), round(100 * min(1.0, center + half), 1)]


def mcnemar_exact(a_only: int, b_only: int) -> float:
    """Exact two-sided McNemar p-value: a binomial test at 1/2 on the discordant pairs."""
    n = a_only + b_only
    if n == 0:
        return 1.0
    k = min(a_only, b_only)
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) * 0.5 ** n)


def _pct(k: int, n: int) -> float:
    return round(100.0 * k / n, 2) if n else 0.0


def _tally(items: list[dict]) -> dict:
    total = len(items)
    passed = sum(1 for it in items if it.get("passed"))
    return {"total": total, "passed": passed, "acc_pct": _pct(passed, total), "ci95": wilson_ci(passed, total),
            "truncated": sum(1 for it in items if it.get("truncated")),
            "thinking_truncated": sum(1 for it in items if it.get("thinking_truncated"))}


def _by_pillar(items: list[dict]) -> dict:
    groups: dict[str, list[dict]] = {}
    for it in items:
        groups.setdefault(str(it.get("pillar") or "default"), []).append(it)
    return {name: _tally(group) for name, group in groups.items()}


def truncation_flags(response: dict) -> tuple[bool, bool]:
    """-> (truncated, thinking_truncated). A reply cut at max_tokens with reasoning and/or no visible text was
    cut while thinking."""
    truncated = response.get("finish_reason") == "length"
    thinking = truncated and (bool(response.get("reasoning_content"))
                              or not (response.get("content") or "").strip())
    return truncated, thinking


# ---------------------------------------------------------------------------------------------------------------
# 1. Hot-KV multi-hop
# ---------------------------------------------------------------------------------------------------------------

HOTKV_FAMILIES = ("vt4hop", "nolima3hop", "ledger4hop")
HOTKV_DEPTHS = [round(0.10 + 0.05 * i, 2) for i in range(17)]   # 0.10 .. 0.90
HOTKV_ANSWER_LINE = "Give the final answer on its own line as ANSWER: <value>."

# (clue with no word of the entity, the entity). The model must know the bridge; the memos never state it.
NOLIMA_BRIDGES = [
    ("the Catalan city home to Antoni Gaudi's unfinished basilica", "Barcelona"),
    ("the capital city built where the Danube divides Buda and Pest", "Budapest"),
    ("the Japanese city where the 1997 international greenhouse-gas protocol was signed", "Kyoto"),
    ("the Andean citadel constructed by the Inca Empire above the Urubamba Valley", "Machu Picchu"),
    ("the Strait separating Spain from Morocco at the western entrance to the Mediterranean", "Gibraltar"),
    ("the chemical element with atomic number 79 prized for coinage", "gold"),
    ("the planet famous for the Cassini Division in its prominent ring system", "Saturn"),
    ("the ancient Egyptian library city founded by Alexander the Great on the Mediterranean", "Alexandria"),
    ("the Italian city renowned for its Grand Canal and Rialto Bridge", "Venice"),
    ("the Australian harbor landmark designed by Jorn Utzon with white sail-like shells", "Sydney"),
    ("the Nobel-winning physicist who formulated the photoelectric effect in 1905", "Einstein"),
    ("the playwright born in Stratford-upon-Avon who wrote Hamlet", "Shakespeare"),
    ("the river flowing through Cairo before forming a wide Mediterranean delta", "Nile"),
    ("the mountain range containing Mount Aconcagua along western South America", "Andes"),
    ("the Scandinavian capital where the Nobel Peace Prize is awarded each December", "Oslo"),
    ("the desert spanning northern Chile known as the driest non-polar region on Earth", "Atacama"),
]
RESEARCHERS = [
    "Dr. Aris Thorne", "Dr. Nadia Solis", "Prof. Henrik Lind", "Dr. Mei-Ling Zhou", "Dr. Tomas Vega",
    "Prof. Claire Beaumont", "Dr. Kofi Mensah", "Dr. Elena Petrova", "Dr. Samir Haddad", "Prof. Owen Gallagher",
    "Dr. Priya Nair", "Dr. Lukas Novak", "Dr. Tessa Van Dijk", "Prof. Mateo Roldan", "Dr. Hannah Kim",
    "Dr. Victor Almeida", "Dr. Julian Mercer", "Dr. Fiona Grant", "Prof. Dario Conti", "Dr. Ananya Rao",
    "Dr. Martin Schulz", "Dr. Carmen Ortiz", "Prof. Kenji Sato", "Dr. Rachel Bloom",
]
DIVISIONS = [
    "Helios Grid", "Boreal Freight", "Cobalt Marine", "Vesper Optics", "Meridian Rail", "Cascade Hydro",
    "Solstice Bio", "Aegis Thermal", "Polaris Telecom", "Veridian Mining", "Summit Avionics", "Tidal Robotics",
    "Apex Photonics", "Orchard Agri", "Quarry Materials", "Stratos Energy",
]
CODENAMES = [
    "Project Kestrel", "Project Lantern", "Project Granite", "Project Juniper", "Project Albatross",
    "Project Cinder", "Project Obsidian", "Project Halcyon", "Project Timberline", "Project Monolith",
    "Project Caliper", "Project Vellum", "Project Cypress", "Project Quartz", "Project Compass", "Project Bastion",
]
VAR_ROOTS = ["alpha", "beta", "gamma", "delta", "sigma", "omega", "kappa", "theta", "zeta", "lambda"]
TOKEN_LETTERS = "BCDFGHJKLMNPQRSTVWXZ"
BAY_LETTERS = "BCDFHKMPAEGJNRTW"


class _Pools:
    """One lane's supply of names and codes. Nothing is given out twice in a lane, so the items that share a
    lane's context cannot answer for each other."""

    def __init__(self, rng: random.Random) -> None:
        self.rng = rng
        self.lists: dict[str, list] = {}
        self.used: set[str] = set()

    def take(self, name: str, source: list):
        pool = self.lists.get(name)
        if not pool:
            pool = self.lists[name] = self.rng.sample(source, len(source))
        return pool.pop()

    def fresh(self, make) -> str:
        while True:
            value = make()
            if value not in self.used:
                self.used.add(value)
                return value

    def variable(self) -> str:
        return self.fresh(lambda: f"{self.rng.choice(VAR_ROOTS)}_{self.rng.randint(10, 99)}")

    def token(self) -> str:
        return self.fresh(lambda: "".join(self.rng.choice(TOKEN_LETTERS) for _ in range(2))
                          + str(self.rng.randint(10421, 98763)))

    def bay(self) -> str:
        return self.fresh(lambda: f"{self.rng.choice(BAY_LETTERS)}{self.rng.randint(12, 98)}")

    def seal(self) -> str:
        return self.fresh(lambda: f"DELTA-{self.rng.randint(11, 89)}")


def _vt4hop(p: _Pools) -> tuple[list[tuple[str, str]], str, str, str]:
    s1, s2, s3, s4 = (p.variable() for _ in range(4))
    d1, d2, d3, d4 = (p.variable() for _ in range(4))
    secret, decoy1, decoy2 = p.token(), p.token(), p.token()
    memos = [
        ("Registry Note", f"Initialize symbolic pointer: VAR {s4} = {secret}."),
        ("Registry Note", f"Bind symbolic pointer: VAR {s3} = VAR {s4}."),
        ("Registry Note", f"Bind symbolic pointer: VAR {s2} = VAR {s3}."),
        ("Registry Note", f"Bind symbolic pointer: VAR {s1} = VAR {s2}."),
        ("Registry Note", f"Initialize symbolic pointer: VAR {d4} = {decoy1}. Bind VAR {d3} = VAR {d4}."),
        ("Registry Note", f"Bind symbolic pointer: VAR {d2} = VAR {d3}. Bind VAR {d1} = VAR {d2}."),
        ("Registry Note", f"Deprecated backup pointer (ignore): VAR {s1}_bak = {decoy2}."),
    ]
    question = ("Archive memos tagged Registry Note are scattered earlier in this conversation. They bind symbolic "
                f"pointers. Trace the chain of bindings from VAR {s1} to its final value, and ignore deprecated "
                f"backup pointers. What is the final value of VAR {s1}? " + HOTKV_ANSWER_LINE)
    return memos, question, secret, "token"


def _nolima3hop(p: _Pools) -> tuple[list[tuple[str, str]], str, str, str]:
    (clue, entity), (decoy_clue, decoy_entity) = (p.take("bridge", NOLIMA_BRIDGES) for _ in range(2))
    researcher, decoy_researcher = p.take("researcher", RESEARCHERS), p.take("researcher", RESEARCHERS)
    seal, decoy_seal = p.seal(), p.seal()
    bay, decoy_bay, returns_bay = p.bay(), p.bay(), p.bay()
    memos = [
        ("Archival Dossier", f"{researcher} maintains a sealed specimen archive associated with {clue}."),
        ("Transit Manifest", f"The curatorial office linked to {entity} logged an outbound crate carrying seal "
                             f"code {seal}."),
        ("Routing Directive", f"All outbound crates stamped with seal code {seal} are automatically assigned to "
                              f"dispatch bay {bay}."),
        ("Archival Dossier", f"{decoy_researcher} maintains a sealed specimen archive associated with "
                             f"{decoy_clue}."),
        ("Transit Manifest", f"The curatorial office linked to {decoy_entity} logged an outbound crate carrying "
                             f"seal code {decoy_seal}."),
        ("Routing Directive", f"All outbound crates stamped with seal code {decoy_seal} are automatically assigned "
                              f"to dispatch bay {decoy_bay}. Unsealed returns go to bay {returns_bay}."),
    ]
    question = ("Archive memos (an archival dossier, a transit manifest and a routing directive) are scattered "
                "earlier in this conversation. Which dispatch bay code (for example X99) is assigned to the "
                f"outbound crate linked to {researcher}'s sealed specimen archive? " + HOTKV_ANSWER_LINE)
    return memos, question, bay, "entity"


def _ledger4hop(p: _Pools) -> tuple[list[tuple[str, str]], str, str, str]:
    division, decoy_division = p.take("division", DIVISIONS), p.take("division", DIVISIONS)
    code, decoy_code = p.take("codename", CODENAMES), p.take("codename", CODENAMES)
    rng = p.rng
    opening = rng.randint(420, 950) * 10
    q1, q2, q3 = rng.randint(115, 385) * 10, rng.randint(85, 290) * 10, rng.randint(140, 460) * 10
    voided, decoy_amount = rng.randint(200, 600) * 10, rng.randint(300, 700) * 10
    memos = [
        ("Governance Bulletin", f"Internal accounting codename mapping: {division} operates exclusively under "
                                f"{code} for all FY2025 reserve ledger entries."),
        ("Ledger Entry - Opening", f"{code} opened FY2025 with an audited reserve balance of +{opening} credits."),
        ("Ledger Entry - Q1 Credit", f"{code} received an approved Q1 transfer of +{q1} credits."),
        ("Ledger Entry - Q2 Debit", f"{code} disbursed an approved Q2 equipment charge of -{q2} credits."),
        ("Ledger Entry - Q3 Credit", f"{code} booked an approved Q3 rebate of +{q3} credits."),
        ("Ledger Entry - VOIDED", f"Proposed supplemental transfer of +{voided} credits for {code} was CANCELLED "
                                  "and must NOT be counted in the FY2025 balance."),
        ("Governance Bulletin", f"{decoy_division} operates under {decoy_code}. {decoy_code} opened FY2025 with "
                                f"+{decoy_amount} credits."),
    ]
    question = ("Archive memos (governance bulletins and ledger entries) are scattered earlier in this "
                "conversation. Find the codename of the division named here, take every approved FY2025 reserve "
                "ledger entry for that codename (leave out voided or cancelled entries and other divisions' "
                f"entries) and compute the net balance. What is the net FY2025 reserve balance of {division}, in "
                "credits, as an integer? " + HOTKV_ANSWER_LINE)
    return memos, question, str(opening + q1 - q2 + q3), "int"


_HOTKV_MAKERS = {"vt4hop": _vt4hop, "nolima3hop": _nolima3hop, "ledger4hop": _ledger4hop}


def make_hotkv_inserts(seed: int, lane: int, count: int = 2) -> list[dict]:
    """`count` multi-hop items for one lane, the same for the same (seed, lane).

    Each item: {id, pillar, family, inserts, question, answer, answer_type}. `inserts` is a list of
    (depth_frac, memo_text): depth_frac in 0.1..0.9 says how far into the context the memo belongs. A memo is one
    line of ASCII with no double quote or backslash, and it opens with `[Archive Memo ID | KIND]`, so it can sit
    inside any text or JSON string. Families rotate with the lane, so 3 lanes cover all three at count=1."""
    digest = hashlib.sha256(f"realmark-hotkv:{seed}:{lane}".encode()).digest()
    rng = random.Random(int.from_bytes(digest[:8], "big"))
    pools = _Pools(rng)
    items = []
    for k in range(count):
        family = HOTKV_FAMILIES[(lane + k) % len(HOTKV_FAMILIES)]
        memos, question, answer, answer_type = _HOTKV_MAKERS[family](pools)
        rng.shuffle(memos)   # a memo's ID must not give away its place in the chain
        depths = rng.sample(HOTKV_DEPTHS, len(memos))
        inserts = [(depth, f"[Archive Memo HK-{lane}-{k}-{j} | {kind}] {text}")
                   for j, (depth, (kind, text)) in enumerate(zip(depths, memos))]
        items.append({"id": f"hotkv_{family}_s{seed}_l{lane}_{k}", "pillar": "hotkv", "family": family,
                      "inserts": inserts, "question": question, "answer": answer, "answer_type": answer_type})
    return items


_HOTKV_PATTERNS = {"int": r"[-+]?\d[\d,]*", "token": r"\b[A-Za-z]{2}\d{5}\b", "entity": r"\b[A-Za-z]\d{2}\b"}


def _hotkv_norm(value: str) -> str:
    return re.sub(r"[\s,+]", "", value or "").upper().rstrip(".")


def grade_hotkv_answer(item: dict, text: str) -> tuple[bool, str]:
    """-> (passed, extracted). Reads the last \\boxed{...}, else the last `ANSWER:` line, else the last value of
    the answer's shape anywhere in the text."""
    text = text or ""
    pattern = _HOTKV_PATTERNS.get(item.get("answer_type"), r"\S+")
    stated = extract_last_boxed(text)
    if stated is None:
        lines = re.findall(r"ANSWER\s*[:=]\s*([^\n]*)", text, flags=re.IGNORECASE)
        stated = lines[-1] if lines else None
    if stated is not None:
        found = re.findall(pattern, stated)
        extracted = found[0] if found else stated.strip()[:80]
    else:
        found = re.findall(pattern, text)
        extracted = found[-1] if found else ""
    return _hotkv_norm(extracted) == _hotkv_norm(str(item.get("answer", ""))) and bool(extracted), extracted


# ---------------------------------------------------------------------------------------------------------------
# 2. Agent tools on a sandboxed file tree
# ---------------------------------------------------------------------------------------------------------------

REFUSED = "_rejected_by_server"
AGENT_MAX_TURNS = 12
AGENT_SYSTEM = "You operate on a small repository through the tools given. Use them; do not guess file contents."


def _tool(name: str, description: str, properties: dict, required: list[str]) -> dict:
    return {"type": "function", "function": {"name": name, "description": description, "parameters": {
        "type": "object", "properties": properties, "required": required}}}


AGENT_TOOLS = [
    _tool("list_dir", "List a directory's entries.", {"path": {"type": "string"}}, ["path"]),
    _tool("read_file", "Read a whole file.", {"path": {"type": "string"}}, ["path"]),
    _tool("search_files", "Search file contents under a directory with a regular expression; returns "
          "path:line:text matches.", {"pattern": {"type": "string"}, "path": {"type": "string"}}, ["pattern"]),
    _tool("write_file", "Create or replace a file.", {"path": {"type": "string"}, "content": {"type": "string"}},
          ["path", "content"]),
    _tool("finish", "End the task with a short answer.", {"answer": {"type": "string"}}, ["answer"]),
]
AGENT_TASK_NAMES = ("find-port", "fix-typo", "count-todos", "new-file", "read-then-answer")
_SEPARATORS = {"-": ("-", "hyphen", "dash"), "_": ("_", "underscore")}


def _norm_path(path) -> str:
    path = "/" + str(path or "/").strip().lstrip("./")
    return re.sub(r"/+", "/", path).rstrip("/") or "/"


class AgentSandbox:
    def __init__(self, files: dict[str, str]) -> None:
        self.files = copy.deepcopy(files)

    def list_dir(self, path: str) -> str:
        path = _norm_path(path)
        entries = set()
        for f in self.files:
            if f.startswith(path + "/") or path == "/":
                rest = f[len(path):].lstrip("/")
                entries.add(rest.split("/")[0] + ("/" if "/" in rest else ""))
        return "\n".join(sorted(entries)) or f"error: no such directory {path}"

    def read_file(self, path: str) -> str:
        return self.files.get(_norm_path(path), f"error: no such file {_norm_path(path)}")

    def search_files(self, pattern: str, path: str = "/") -> str:
        try:
            rx = re.compile(pattern)
        except re.error as e:
            return f"error: bad pattern: {e}"
        root = _norm_path(path)
        hits = [f"{f}:{i}:{line}" for f, text in sorted(self.files.items()) if f.startswith(root)
                for i, line in enumerate(text.splitlines(), 1) if rx.search(line)]
        return "\n".join(hits[:50]) or "no matches"

    def write_file(self, path: str, content: str) -> str:
        self.files[_norm_path(path)] = str(content)
        return f"wrote {len(str(content))} bytes to {_norm_path(path)}"


def make_agent_world(seed: int, variant: int = 0) -> dict:
    """The file tree and the facts the checks need, drawn from (seed, variant)."""
    digest = hashlib.sha256(f"realmark-agent:{seed}:{variant}".encode()).digest()
    rng = random.Random(int.from_bytes(digest[:8], "big"))
    prod_port = rng.choice([8443, 9443, 7443, 6443, 4443])
    dev_port = rng.choice([8080, 3000, 5000, 8000])
    staging_port = rng.choice([9090, 9191, 7070, 6060])
    prod_replicas = rng.randint(3, 6)
    staging_replicas = rng.choice([n for n in (2, 7, 8) if n != prod_replicas])
    db_host = rng.choice(["db", "pg-main", "inv-db", "store-db"])
    db_url = f"postgres://{db_host}:5432/inv"
    separator = rng.choice(sorted(_SEPARATORS))
    spots = ["graceful shutdown", "TLS", "cache", "retries", "metrics"]
    todos = rng.randint(2, 5)
    marks = {spot: (f"# TODO: {spot}" if i < todos else f"# done: {spot}") for i, spot in enumerate(spots)}
    files = {
        "/app/README.md": "# Inventory service\nRun `make serve`. Settings live in config/.\n",
        "/app/config/base.yaml": "service: inventory\nlog_level: info\n",
        "/app/config/prod.yaml": f"listen_port: {prod_port}\nreplicas: {prod_replicas}\ndatabse_url: {db_url}\n",
        "/app/config/dev.yaml": f"listen_port: {dev_port}\nreplicas: 1\ndatabse_url: postgres://localhost/inv\n",
        "/app/src/server.py": f"{marks['graceful shutdown']}\nimport config\n\ndef serve():\n    {marks['TLS']}\n"
                              f"    {marks['retries']}\n    pass\n",
        "/app/src/store.py": f"def get(item):\n    return None  {marks['cache']}\n\n{marks['metrics']}\n",
        "/app/src/util.py": f"def slug(s):\n    return s.lower().replace(' ', '{separator}')\n",
    }
    return {"files": files, "prod_port": prod_port, "staging_port": staging_port,
            "staging_replicas": staging_replicas, "db_url": db_url, "todos": todos, "separator": separator}


def _agent_task(name: str, world: dict):
    """-> (prompt, check(sandbox, finish_answer) -> bool)."""
    files = world["files"]
    if name == "find-port":
        return ("Which port does the production config listen on? Write just the number to /app/answer.txt, "
                "then finish.", lambda s, a: s.files.get("/app/answer.txt", "").strip() == str(world["prod_port"]))
    if name == "fix-typo":
        return ("The key `databse_url` is misspelled in every config file under /app/config. Fix it to "
                "`database_url` without changing anything else, then finish.",
                lambda s, a: all(s.files.get(f) == files[f].replace("databse_url", "database_url")
                                 for f in files if f.startswith("/app/config/")))
    if name == "count-todos":
        return ("How many TODO comments are there in /app/src? Finish with the number.",
                lambda s, a: re.search(rf"\b{world['todos']}\b", a or "") is not None)
    if name == "new-file":
        def check(s, a):
            text = s.files.get("/app/config/staging.yaml", "")
            return (f"listen_port: {world['staging_port']}" in text
                    and f"replicas: {world['staging_replicas']}" in text and world["db_url"] in text)
        return (f"Create /app/config/staging.yaml copying prod.yaml but with listen_port {world['staging_port']} "
                f"and {world['staging_replicas']} replicas. Then finish.", check)
    if name == "read-then-answer":
        words = _SEPARATORS[world["separator"]]
        return ("What does slug() in /app/src/util.py do to spaces? Finish with a one-line answer.",
                lambda s, a: any(w in (a or "").lower() for w in words))
    raise ValueError(f"no agent task named {name}")


def _run_agent_task(chat_fn, name: str, world: dict, max_tokens: int, stream: bool) -> dict:
    prompt, check = _agent_task(name, world)
    box, answer = AgentSandbox(world["files"]), None
    stats = {"calls": 0, "refused": 0, "unknown": 0, "bad_args": 0}
    out = {"finish_reason": None, "truncated": False, "thinking_truncated": False, "turns": 0, "latency_s": 0.0,
           "error": None}
    messages = [{"role": "system", "content": AGENT_SYSTEM}, {"role": "user", "content": prompt}]
    try:
        for _ in range(AGENT_MAX_TURNS):
            out["turns"] += 1
            reply = chat_fn(messages, tools=AGENT_TOOLS, max_tokens=max_tokens, stream=stream) or {}
            out["latency_s"] += float(reply.get("latency_s") or 0.0)
            out["finish_reason"] = reply.get("finish_reason")
            truncated, thinking = truncation_flags(reply)
            out["truncated"], out["thinking_truncated"] = out["truncated"] or truncated, \
                out["thinking_truncated"] or thinking
            calls = reply.get("tool_calls") or []
            message = {"role": "assistant", "content": reply.get("content") or ""}
            if calls:
                message["tool_calls"] = calls
            messages.append(message)
            if not calls:
                # A plain reply ends the task; it counts as the answer.
                answer = reply.get("content") or ""
                break
            for call in calls:
                stats["calls"] += 1
                fn = call.get("function") or {}
                tool_name, raw = fn.get("name") or "", fn.get("arguments")
                try:
                    args = raw if isinstance(raw, dict) else json.loads(raw or "{}")
                    if not isinstance(args, dict):
                        raise ValueError("arguments are not an object")
                except ValueError:
                    stats["bad_args"] += 1
                    result = "error: arguments are not valid JSON"
                else:
                    if REFUSED in args:
                        stats["refused"] += 1
                        result = f"error: {args[REFUSED]}"
                    elif tool_name == "finish":
                        answer = str(args.get("answer", ""))
                        result = "done"
                    elif tool_name in ("list_dir", "read_file", "search_files", "write_file"):
                        try:
                            result = getattr(box, tool_name)(**args)
                        except TypeError as e:
                            stats["bad_args"] += 1
                            result = f"error: {e}"
                    else:
                        stats["unknown"] += 1
                        result = f"error: no tool named {tool_name}"
                messages.append({"role": "tool", "tool_call_id": call.get("id") or "", "content": str(result)})
            if answer is not None:
                break
        passed = bool(check(box, answer))
    except Exception as e:   # a failed request fails the task; the other tasks go on
        passed, out["error"] = False, repr(e)[:300]
    out["latency_s"] = round(out["latency_s"], 3)
    return {"passed": passed, **out, "detail": {**stats, "answer": None if answer is None else answer[:200]}}


def run_agent_tools(chat_fn, seed: int = 42, concurrency: int = 4, max_tokens: int = 2048, stream: bool = True,
                    task_count: int = 5) -> dict:
    """Run `task_count` agent tasks (the five kinds in turn, each round on a new tree) with `concurrency` at once."""
    started = time.perf_counter()
    plan = [(AGENT_TASK_NAMES[i % len(AGENT_TASK_NAMES)], i // len(AGENT_TASK_NAMES)) for i in range(task_count)]

    def one(entry):
        name, variant = entry
        result = _run_agent_task(chat_fn, name, make_agent_world(seed, variant), max_tokens, stream)
        return {"id": f"agent_tools/{name}/{variant}", "pillar": "agent_tools", **result}

    with cf.ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
        items = list(pool.map(one, plan))
    return {"pillar": "agent_tools", **_tally(items), "errors": sum(1 for it in items if it["error"]),
            "wall_seconds": round(time.perf_counter() - started, 3), "items": items}


# ---------------------------------------------------------------------------------------------------------------
# 3. Graders (the math, GSM8K and GPQA logic follows ink2-w4a4-evals/scripts/eval_graders.py)
# ---------------------------------------------------------------------------------------------------------------


def extract_last_boxed(text: str) -> str | None:
    """The contents of the last \\boxed{...} or \\fbox{...}, with nested braces kept."""
    if not text:
        return None
    idx = max(text.rfind("\\boxed{"), text.rfind("\\fbox{"))
    if idx == -1:
        return None
    start = text.find("{", idx)
    depth = 0
    for i in range(start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return text[start + 1:i].strip()
    return None


def _braced(s: str, start: int) -> int:
    """s[start] is just after an opening brace; -> the index just after its closing brace."""
    depth, i = 1, start
    while i < len(s) and depth > 0:
        depth += (s[i] == "{") - (s[i] == "}")
        i += 1
    return i


def _unwrap_cmd(s: str, cmd: str) -> str:
    while cmd + "{" in s:
        pos = s.find(cmd + "{")
        st = pos + len(cmd) + 1
        i = _braced(s, st)
        s = s[:pos] + s[st:i - 1] + s[i:]
    return s


def _strip_trailing_units(s: str) -> str:
    s = re.sub(r"\^\{\s*\\(?:text|mathrm|mbox)\{(?:st|nd|rd|th)\}\s*\}", "", s.strip())
    while True:
        m = re.search(r"\\(?:text|mbox|mathrm)\{[A-Za-z0-9\s/\-\.\^]+\}(?:\s*\^\s*\{?\d+\}?)?\s*$", s)
        if not m or not s[:m.start()].strip():
            return s
        s = s[:m.start()].strip()


def normalize_math_str(s: str | None) -> str:
    if s is None:
        return ""
    s = s.strip().replace("\n", " ").replace("{,}", ",")
    s = re.sub(r"\\\\\s*\[[^\]]*\]", r"\\\\", s)
    for tok in ("\\!", "\\,", "\\;", "\\:", "\\quad", "\\qquad"):
        s = s.replace(tok, "")
    s = re.sub(r"(?<!\\)\\ ", "", s)
    s = s.replace("\\left", "").replace("\\right", "")
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = s.replace("\\cdot", "*").replace("\\times", "*")
    s = s.replace("\\le", "\\leq").replace("\\ge", "\\geq")
    s = s.replace("\\leqq", "<=").replace("\\geqq", ">=").replace("\\leq", "<=").replace("\\geq", ">=")
    s = s.replace("\\$", "").replace("$", "").replace("\\%", "%").strip()
    s = _strip_trailing_units(s)
    for cmd in ("\\text", "\\mathrm", "\\mathbf", "\\textbf", "\\mbox"):
        s = _unwrap_cmd(s, cmd)
    s = re.sub(r"\\(?:mathbf|mathrm|text)\s+([A-Za-z])", r"\1", s)
    s = s.rstrip(".")
    s = re.sub(r"\\frac\s*([0-9a-zA-Z])\s*\{", r"\\frac{\1}{", s)
    s = re.sub(r"\\frac\s*(\{[^{}]*\})\s*([0-9a-zA-Z])", r"\\frac\1{\2}", s)
    s = re.sub(r"\\frac\s*([0-9a-zA-Z])\s*([0-9a-zA-Z])", r"\\frac{\1}{\2}", s)
    s = re.sub(r"\\sqrt\s*([0-9a-zA-Z])", r"\\sqrt{\1}", s)
    s = re.sub(r"_\{([0-9a-zA-Z])\}", r"_\1", s)
    s = s.replace("^\\circ", "").replace("^{\\circ}", "").replace("\\circ", "").replace("°", "")
    prev = None
    while prev != s:
        prev = s
        s = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", s)
    return re.sub(r"\s+", "", s)


def _latex_to_python(expr: str) -> str | None:
    """A normalized LaTeX answer as a Python arithmetic expression, or None when it is empty."""
    s = normalize_math_str(expr).rstrip("%")
    if not s:
        return None
    while "\\frac{" in s:
        pos = s.find("\\frac{")
        i = _braced(s, pos + 6)
        if i >= len(s) or s[i] != "{":
            return None
        j = _braced(s, i + 1)
        s = s[:pos] + f"(({s[pos + 6:i - 1]})/({s[i + 1:j - 1]}))" + s[j:]
    while "\\sqrt{" in s:
        pos = s.find("\\sqrt{")
        i = _braced(s, pos + 6)
        s = s[:pos] + f"sqrt({s[pos + 6:i - 1]})" + s[i:]
    s = s.replace("\\pi", "pi").replace("\\infty", "oo").replace("^", "**").replace("{", "(").replace("}", ")")
    s = re.sub(r"(\d)(pi|sqrt|[a-zA-Z]|\()", r"\1*\2", s)
    return re.sub(r"(\))(\d|pi|sqrt|[a-zA-Z]|\()", r"\1*\2", s)


def _numeric_value(expr: str) -> float | None:
    """The value of a closed-form answer (numbers, + - * / **, sqrt, pi), or None when it has anything else."""
    py = _latex_to_python(expr)
    if py is None or len(py) > 200:
        return None

    def walk(node) -> float:
        if isinstance(node, ast.Expression):
            return walk(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return float(node.value)
        if isinstance(node, ast.Name) and node.id == "pi":
            return math.pi
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            return -walk(node.operand) if isinstance(node.op, ast.USub) else walk(node.operand)
        if isinstance(node, ast.BinOp):
            a, b = walk(node.left), walk(node.right)
            if isinstance(node.op, ast.Add):
                return a + b
            if isinstance(node.op, ast.Sub):
                return a - b
            if isinstance(node.op, ast.Mult):
                return a * b
            if isinstance(node.op, ast.Div):
                return a / b
            if isinstance(node.op, ast.Pow) and abs(b) <= 64 and abs(a) <= 1e6:
                return a ** b
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "sqrt" \
                and len(node.args) == 1 and not node.keywords:
            return math.sqrt(walk(node.args[0]))
        raise ValueError("not a closed-form number")

    try:
        value = walk(ast.parse(py, mode="eval"))
    except (SyntaxError, ValueError, ZeroDivisionError, OverflowError, TypeError, RecursionError):
        return None
    return value if isinstance(value, float) and math.isfinite(value) else None


_SYMPY: list = []


def _sympy():
    """The sympy module, or None when it is not installed. Imported on first use."""
    if not _SYMPY:
        try:
            import sympy
            _SYMPY.append(sympy)
        except Exception:
            _SYMPY.append(None)
    return _SYMPY[0]


def _sympy_equal(p: str, g: str) -> bool:
    sympy = _sympy()
    if sympy is None:
        return False
    names = {"pi": sympy.pi, "sqrt": sympy.sqrt, "oo": sympy.oo, "i": sympy.I, "I": sympy.I}
    try:
        ep, eg = (sympy.sympify(_latex_to_python(x), locals=names) for x in (p, g))
    except Exception:
        return False
    try:
        if sympy.simplify(ep - eg) == 0:
            return True
    except Exception:
        pass
    try:
        vp, vg = complex(ep.evalf()), complex(eg.evalf())
        return abs(vp - vg) <= 1e-6 * max(1.0, abs(vg))
    except Exception:
        return False


def _parse_matrix(s: str) -> list[list[str]] | None:
    m = re.fullmatch(r"\\begin\{[pbvBV]?matrix\}(.*)\\end\{[pbvBV]?matrix\}", s)
    return [r.split("&") for r in m.group(1).split("\\\\") if r != ""] if m else None


def _ineq_to_interval(s: str) -> str | None:
    m = re.fullmatch(r"([^<>]+)(<=|<)(?:\\[a-zA-Z]+|[a-zA-Z])(<=|<)([^<>]+)", s)
    if not m:
        return None
    lo, op1, op2, hi = m.groups()
    return f"{'[' if op1 == '<=' else '('}{lo},{hi}{']' if op2 == '<=' else ')'}"


def _expand_pm_list(s: str) -> list[str] | None:
    if s.startswith("\\{") and s.endswith("\\}"):
        inner = s[2:-2]
    elif (s[:1] in "([" and s[-1:] in ")]") or "\\begin{" in s or not ("," in s or "\\pm" in s):
        return None
    else:
        inner = s
    out = []
    for part in (x for x in inner.split(",") if x):
        if "\\pm" in part:
            lhs, rhs = part.split("\\pm", 1)
            out += [f"{lhs}+{rhs}" if lhs else rhs, f"{lhs}-{rhs}" if lhs else f"-{rhs}"]
        else:
            out.append(part)
    return out if len(out) >= 2 else None


def _strip_leading_lhs(s: str) -> str:
    m = re.match(r"^(?:\\[a-zA-Z]+|[A-Za-z](?:_[0-9A-Za-z]+)?)(?:=|\\in)(.+)$", s)
    return m.group(1) if m else s


def math_equiv(pred: str | None, gold: str, _depth: int = 0) -> bool:
    """Whether two LaTeX answers are the same: as normalized text, as intervals, matrices, tuples or root sets,
    as numbers, and with SymPy when it is installed."""
    if pred is None or _depth > 6:
        return False
    p, g = normalize_math_str(pred), normalize_math_str(gold)
    if not p:
        return False
    if p == g or p.rstrip("%") == g.rstrip("%"):
        return True
    p2, g2 = _strip_leading_lhs(p), _strip_leading_lhs(g)
    if p2 != p or g2 != g:
        if p2 == g2:
            return True
        p, g = p2, g2
    same = lambda a, b: math_equiv(a, b, _depth + 1)   # noqa: E731
    pi, gi = _ineq_to_interval(p), _ineq_to_interval(g)
    if (pi is not None and same(pi, g)) or (gi is not None and same(p, gi)):
        return True
    mp, mg = _parse_matrix(p), _parse_matrix(g)
    if mp is not None and mg is not None:
        return (len(mp) == len(mg) and all(len(rp) == len(rg) for rp, rg in zip(mp, mg))
                and all(same(x, y) for rp, rg in zip(mp, mg) for x, y in zip(rp, rg)))
    if len(p) >= 3 and len(g) >= 3 and p[0] == g[0] and p[-1] == g[-1] and p[0] in "([" and p[-1] in ")]":
        ps, gs = p[1:-1].split(","), g[1:-1].split(",")
        if len(ps) == len(gs) and len(ps) > 1 and all(same(x, y) for x, y in zip(ps, gs)):
            return True
    sp, sg = _expand_pm_list(p), _expand_pm_list(g)
    if sp is not None and sg is not None and len(sp) == len(sg):
        left = list(sg)
        for xp in sp:
            match = next((xg for xg in left if same(xp, xg)), None)
            if match is None:
                break
            left.remove(match)
        else:
            return True
    vp, vg = _numeric_value(p), _numeric_value(g)
    if vp is not None and vg is not None:
        return abs(vp - vg) <= 1e-6 * max(1.0, abs(vg))
    return _sympy_equal(p, g)


def extract_math_answer(text: str) -> str | None:
    boxed = extract_last_boxed(text)
    if boxed is not None:
        return boxed
    for pattern in (r"####\s*(.+)", r"(?:final answer(?: is)?|answer is)[:\s]+([^\n.]+)"):
        m = re.findall(pattern, text or "", flags=re.IGNORECASE)
        if m:
            return m[-1].strip()
    return None


def extract_gsm8k_answer(text: str) -> str | None:
    boxed = extract_last_boxed(text)
    if boxed is not None:
        return boxed
    for pattern in (r"####\s*([-+]?[\d,]+(?:\.\d+)?)", r"[-+]?\d[\d,]*(?:\.\d+)?"):
        m = re.findall(pattern, text or "")
        if m:
            return m[-1].strip()
    return None


def gsm8k_equiv(pred: str | None, gold: str) -> bool:
    if pred is None:
        return False

    def to_decimal(x: str) -> Decimal | None:
        m = re.search(r"[-+]?\d+(?:\.\d+)?", normalize_math_str(x).replace(",", "").rstrip("%"))
        try:
            return Decimal(m.group(0)) if m else None
        except InvalidOperation:
            return None

    dp, dg = to_decimal(pred), to_decimal(str(gold).split("####")[-1])
    if dp is not None and dg is not None:
        return abs(dp - dg) <= Decimal("1e-6")
    return math_equiv(pred, gold)


def extract_gpqa_answer(text: str) -> str | None:
    boxed = extract_last_boxed(text)
    if boxed is not None:
        m = re.search(r"\b([A-D])\b", boxed.upper()) or re.search(r"([A-D])", boxed.upper())
        if m:
            return m.group(1)
    for pattern in (r"(?:final answer|answer is|answer:)\s*\(?([A-D])\)?", r"\(([A-D])\)\s*$", r"\b([A-D])\b\s*$"):
        m = re.findall(pattern, (text or "").strip(), flags=re.IGNORECASE | re.MULTILINE)
        if m:
            return m[-1].upper()
    return None


def _exact_norm(value) -> str:
    return re.sub(r"\s+", " ", str(value)).strip().strip(".").strip().casefold()


def _extract_exact(text: str) -> str:
    boxed = extract_last_boxed(text)
    if boxed is not None:
        return boxed
    lines = re.findall(r"ANSWER\s*[:=]\s*([^\n]*)", text or "", flags=re.IGNORECASE)
    if lines:
        return lines[-1].strip()
    return (text or "").strip()


def _grade_exact(item: dict, content: str) -> tuple[bool, str]:
    extracted = _extract_exact(content)
    gold = _exact_norm(item.get("answer"))
    if _exact_norm(extracted) == gold:
        return True, extracted
    last_line = ([ln for ln in (content or "").splitlines() if ln.strip()] or [""])[-1]
    return _exact_norm(last_line) == gold, extracted[:200]


# -- code -------------------------------------------------------------------------------------------------------

_UNSHARE: list = []


def sandbox_prefix() -> list[str]:
    """['unshare', '-rn'] where the kernel lets this user make a network namespace, else []."""
    if not _UNSHARE:
        prefix = []
        if shutil.which("unshare"):
            try:
                if subprocess.run(["unshare", "-rn", "true"], capture_output=True, timeout=10).returncode == 0:
                    prefix = ["unshare", "-rn"]
            except (subprocess.TimeoutExpired, OSError):
                pass
        _UNSHARE.append(prefix)
    return _UNSHARE[0]


def extract_python_code(text: str, prompt: str = "", entry_point: str | None = None) -> str:
    """The program in a reply: the fenced block that defines `entry_point` (else the last block, else the whole
    reply). A reply that holds only a function body is put under the prompt's signature."""
    if not text:
        return prompt
    blocks = re.findall(r"```(?:python|py)?[ \t]*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if blocks:
        code = next((b for b in reversed(blocks) if entry_point and f"def {entry_point}" in b), blocks[-1])
    else:
        code = text
    code = code.strip("\r\n")
    if not entry_point or not prompt:
        return code + "\n"
    if re.search(rf"^\s*def\s+{re.escape(entry_point)}\s*\(", code, flags=re.MULTILINE):
        m = re.search(rf"^def\s+{re.escape(entry_point)}\s*\(", prompt, flags=re.MULTILINE)
        header = prompt[:m.start()] if m else ""
        return (header + "\n" if header.strip() else "") + code + "\n"
    lines = code.splitlines()
    if lines and not lines[0].startswith((" ", "\t")):
        lines = ["    " + ln if ln.strip() else ln for ln in lines]
    return prompt + "\n".join(lines) + "\n"


def _run_python(source: str, stdin: str = "", timeout: float = 5.0) -> tuple[bool, str, str]:
    """Run a program in its own process and directory, with no network where `unshare -rn` works.
    -> (exit code 0, stdout, a short error)."""
    work = Path(tempfile.mkdtemp(prefix="realmark-code-"))
    try:
        (work / "solution.py").write_text(source)
        try:
            p = subprocess.run(sandbox_prefix() + [sys.executable, "-I", str(work / "solution.py")], input=stdin,
                               text=True, capture_output=True, timeout=timeout, cwd=work)
        except subprocess.TimeoutExpired:
            return False, "", "timeout"
        error = "" if p.returncode == 0 else (p.stderr.strip().splitlines() or [f"exit {p.returncode}"])[-1][:200]
        return p.returncode == 0, p.stdout, error
    finally:
        shutil.rmtree(work, ignore_errors=True)


def _grade_code(item: dict, content: str) -> tuple[bool, str]:
    """meta.test (+ meta.entry_point, HumanEval's shape: the test defines check(candidate)), or meta.tests as a
    list of {input, output} run through stdin and stdout. Without meta.test, `answer` is the test program."""
    meta = item.get("meta") or {}
    entry, timeout = meta.get("entry_point"), float(meta.get("timeout") or 5.0)
    code = extract_python_code(content, meta.get("prompt") or "", entry)
    cases = meta.get("tests")
    if isinstance(cases, str):
        cases = json.loads(cases)
    if cases:
        for i, case in enumerate(cases):
            ok, out, error = _run_python(code, str(case.get("input", "")), timeout)
            if not ok:
                return False, f"case {i}: {error}"
            if out.split() != str(case.get("output", "")).split():
                return False, f"case {i}: wrong output"
        return True, f"{len(cases)} cases passed"
    test = meta.get("test") or item.get("answer")
    if not test:
        return False, "no test"
    program = code + "\n\n" + str(test) + "\n"
    if entry and re.search(r"^def check\(", str(test), flags=re.MULTILINE):
        program += f"\ncheck({entry})\n"
    ok, _, error = _run_python(program, "", timeout)
    return ok, "passed" if ok else error


# -- JSON and function calls ------------------------------------------------------------------------------------


def extract_json(text: str):
    """The JSON value in a reply: the whole reply, a fenced block, or the first object or array that parses.
    -> the value, or None."""
    text = (text or "").strip()
    candidates = [text] + re.findall(r"```(?:json)?[ \t]*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    for candidate in candidates:
        try:
            return json.loads(candidate)
        except ValueError:
            pass
    decoder = json.JSONDecoder()
    for m in re.finditer(r"[\[{]", text):
        try:
            return decoder.raw_decode(text, m.start())[0]
        except ValueError:
            pass
    return None


def _json_equal(a, b) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return a is b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-9)
    if isinstance(a, str) and isinstance(b, str):
        return a.strip().casefold() == b.strip().casefold()
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_json_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_json_equal(a[k], b[k]) for k in a)
    return a == b


def _as_calls(value) -> list[dict] | None:
    """A model's or a pack's function calls as [{name, arguments}]. Reads OpenAI tool_calls, {name, arguments},
    and BFCL's {name: {arguments}}."""
    if isinstance(value, str):
        value = extract_json(value)
    if isinstance(value, dict):
        value = value.get("tool_calls") if isinstance(value.get("tool_calls"), list) else [value]
    if not isinstance(value, list):
        return None
    calls = []
    for entry in value:
        if not isinstance(entry, dict):
            return None
        fn = entry.get("function") if isinstance(entry.get("function"), dict) else entry
        if "name" in fn:
            name, args = fn["name"], fn.get("arguments", fn.get("parameters", {}))
        elif len(entry) == 1:
            (name, args), = entry.items()
        else:
            return None
        if isinstance(args, str):
            try:
                args = json.loads(args or "{}")
            except ValueError:
                return None
        calls.append({"name": str(name), "arguments": args if isinstance(args, dict) else {}})
    return calls


def _grade_bfcl(item: dict, content: str) -> tuple[bool, str]:
    """The reply's calls against the pack's: the same functions in the same order, and every argument the pack
    gives has an equal value in the reply. (Not Gorilla's end-state checker, which needs its repository.)"""
    want, got = _as_calls(item.get("answer")), _as_calls(content)
    shown = json.dumps(got)[:200] if got is not None else "no calls found"
    if want is None or got is None or len(want) != len(got):
        return False, shown
    for w, g in zip(want, got):
        if w["name"] != g["name"] or any(k not in g["arguments"] or not _json_equal(v, g["arguments"][k])
                                         for k, v in w["arguments"].items()):
            return False, shown
    return True, shown


def _grade_json(item: dict, content: str) -> tuple[bool, str]:
    want, got = item.get("answer"), extract_json(content)
    if isinstance(want, str):
        try:
            want = json.loads(want)
        except ValueError:
            pass
    return got is not None and _json_equal(want, got), json.dumps(got)[:200]


def _grade_math(item: dict, content: str) -> tuple[bool, str]:
    extracted = extract_math_answer(content)
    return math_equiv(extracted, str(item.get("answer", ""))), extracted or ""


def _grade_gsm8k(item: dict, content: str) -> tuple[bool, str]:
    extracted = extract_gsm8k_answer(content)
    return gsm8k_equiv(extracted, str(item.get("answer", ""))), extracted or ""


def _grade_gpqa(item: dict, content: str) -> tuple[bool, str]:
    extracted = extract_gpqa_answer(content)
    gold = re.sub(r"[^A-D]", "", str(item.get("answer", "")).upper())[:1]
    return bool(gold) and extracted == gold, extracted or ""


GRADERS = {"exact": _grade_exact, "math": _grade_math, "gsm8k": _grade_gsm8k, "gpqa": _grade_gpqa,
           "code": _grade_code, "bfcl": _grade_bfcl, "json": _grade_json}
# A pillar or bench name that holds one of these picks the grader when the item names none. First match wins.
_GRADER_HINTS = (("gsm8k", "gsm8k"), ("gpqa", "gpqa"), ("bfcl", "bfcl"), ("humaneval", "code"), ("lcb", "code"),
                 ("code", "code"), ("math", "math"), ("aime", "math"), ("json", "json"))


def grader_for(item: dict) -> str:
    named = str(item.get("grader") or "").lower()
    if named in GRADERS:
        return named
    label = f"{item.get('pillar') or ''} {item.get('bench') or ''}".lower()
    return next((grader for hint, grader in _GRADER_HINTS if hint in label), "exact")


def grade_item(item: dict, content: str, reasoning: str = "") -> tuple[bool, str]:
    """-> (passed, extracted). Grades the visible reply. A reply with no visible text fails: an answer that sits
    only in the reasoning was not given."""
    content = content or ""
    if not content.strip():
        return False, ""
    try:
        passed, extracted = GRADERS[grader_for(item)](item, content)
    except Exception as e:   # a grader that cannot read the reply fails the item, not the run
        return False, f"grader error: {e!r}"[:200]
    return bool(passed), str(extracted)


# ---------------------------------------------------------------------------------------------------------------
# 3b. Eval packs
# ---------------------------------------------------------------------------------------------------------------


def load_eval_pack(path: str) -> dict:
    """Read a pack. JSONL: one item a line. JSON: {name, items} or a list of items.
    Item keys: id, pillar (or bench), prompt (or prompt_text), and optionally answer, meta, grader, system.
    -> {name, sha256, items}; each item {id, pillar, prompt, answer, meta, grader} (+ system when given)."""
    source = Path(path)
    data = source.read_bytes()
    text = data.decode("utf-8")
    name, rows = source.stem, None
    try:
        whole = json.loads(text)
    except ValueError:
        whole = None
    if isinstance(whole, dict) and isinstance(whole.get("items"), list):
        name, rows = str(whole.get("name") or name), whole["items"]
    elif isinstance(whole, list):
        rows = whole
    else:
        rows = [json.loads(line) for line in text.splitlines() if line.strip()]
    items, seen = [], set()
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError(f"{path}: item {index} is not an object")
        prompt = row.get("prompt", row.get("prompt_text"))
        if not isinstance(prompt, str) or not prompt:
            raise ValueError(f"{path}: item {index} has no prompt")
        item_id = str(row.get("id", index))
        if item_id in seen:
            raise ValueError(f"{path}: id {item_id} appears twice")
        seen.add(item_id)
        item = {"id": item_id, "pillar": str(row.get("pillar") or row.get("bench") or "default"),
                "prompt": prompt, "answer": row.get("answer"), "meta": row.get("meta") or {}}
        item["grader"] = grader_for({**item, "grader": row.get("grader"), "bench": row.get("bench")})
        if row.get("system"):
            item["system"] = str(row["system"])
        items.append(item)
    return {"name": name, "sha256": hashlib.sha256(data).hexdigest(), "items": items}


def run_eval_pack(chat_fn, pack: dict, concurrency: int = 4, max_tokens: int = 6144) -> dict:
    """Ask every item of a pack, `concurrency` at once, and grade the replies. An item's meta may give `tools`
    and `max_tokens`. A reply that holds only tool calls is graded on them, as a JSON list."""
    started = time.perf_counter()

    def one(item: dict) -> dict:
        meta = item.get("meta") or {}
        out = {"id": item["id"], "pillar": item.get("pillar") or "default", "passed": False, "extracted": "",
               "finish_reason": None, "truncated": False, "thinking_truncated": False, "latency_s": None,
               "prompt_tokens": None, "completion_tokens": None, "error": None}
        messages = ([{"role": "system", "content": item["system"]}] if item.get("system") else []) \
            + [{"role": "user", "content": item["prompt"]}]
        try:
            reply = chat_fn(messages, tools=meta.get("tools") or None,
                            max_tokens=int(meta.get("max_tokens") or max_tokens), stream=True) or {}
        except Exception as e:
            out["error"] = repr(e)[:300]
            return out
        content = reply.get("content") or ""
        if not content.strip() and reply.get("tool_calls"):
            content = json.dumps([{"name": (c.get("function") or {}).get("name"),
                                   "arguments": (c.get("function") or {}).get("arguments")}
                                  for c in reply["tool_calls"]])
        out["truncated"], out["thinking_truncated"] = truncation_flags(reply)
        out["passed"], out["extracted"] = grade_item(item, content, reply.get("reasoning_content") or "")
        out["extracted"] = out["extracted"][:200]
        for key in ("finish_reason", "latency_s", "prompt_tokens", "completion_tokens"):
            out[key] = reply.get(key)
        return out

    with cf.ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
        items = list(pool.map(one, pack.get("items", [])))
    return {"name": pack.get("name"), "sha256": pack.get("sha256"), **_tally(items),
            "errors": sum(1 for it in items if it["error"]),
            "wall_seconds": round(time.perf_counter() - started, 3), "pillars": _by_pillar(items), "items": items}


# ---------------------------------------------------------------------------------------------------------------
# 4. Summary and comparison
# ---------------------------------------------------------------------------------------------------------------


def summarize_intelligence_eval(hotkv_items: list[dict], agent_tools_res: dict | None, pack_res: dict | None,
                                wall_seconds: float, mode: str, pack_meta: dict | None = None) -> dict:
    """The value of report['intelligence_eval']. `hotkv_items` are graded Hot-KV items (each with `passed`, and
    `truncated`, `thinking_truncated`, `error` where known); they form the pillar `hotkv`."""
    items = [{**it, "pillar": "hotkv"} for it in hotkv_items or []]
    items += [{**it, "pillar": it.get("pillar") or "agent_tools"} for it in (agent_tools_res or {}).get("items", [])]
    items += [{**it, "pillar": it.get("pillar") or "default"} for it in (pack_res or {}).get("items", [])]
    for it in items:
        it.pop("inserts", None)   # the memos are in the lane's context already
    meta = pack_meta or pack_res or {}
    tally = _tally(items)
    return {"mode": mode, "pack_name": meta.get("name"), "pack_sha256": meta.get("sha256"), **tally,
            "trunc_rate_pct": _pct(tally["truncated"], tally["total"]),
            "thinking_trunc_rate_pct": _pct(tally["thinking_truncated"], tally["total"]),
            "errors": sum(1 for it in items if it.get("error")), "wall_seconds": round(float(wall_seconds), 3),
            "pillars": _by_pillar(items), "items": items}


def _number(value) -> float | None:
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def _numeric_leaves(value, prefix: str = "") -> dict[str, float]:
    if _number(value) is not None:
        return {prefix or "value": float(value)}
    out = {}
    if isinstance(value, dict):
        for key, inner in value.items():
            out.update(_numeric_leaves(inner, f"{prefix}.{key}" if prefix else str(key)))
    return out


def _metric_rows(name: str, a, b) -> list[dict]:
    left, right = _numeric_leaves(a, name), _numeric_leaves(b, name)
    rows = []
    for key in [k for k in left if k in right]:
        delta = right[key] - left[key]
        rows.append({"metric": key, "a": left[key], "b": right[key], "delta": delta,
                     "delta_pct": round(100 * delta / left[key], 2) if left[key] else None})
    return rows


def _paired(a: dict[str, bool], b: dict[str, bool]) -> dict:
    ids = sorted(set(a) & set(b))
    a_only = sum(1 for i in ids if a[i] and not b[i])
    b_only = sum(1 for i in ids if b[i] and not a[i])
    pa, pb = sum(1 for i in ids if a[i]), sum(1 for i in ids if b[i])
    return {"n": len(ids), "a_passed": pa, "b_passed": pb, "a_acc_pct": _pct(pa, len(ids)),
            "b_acc_pct": _pct(pb, len(ids)), "delta_pp": round(_pct(pb, len(ids)) - _pct(pa, len(ids)), 2),
            "a_only": a_only, "b_only": b_only, "p_value": mcnemar_exact(a_only, b_only)}


def compare_reports(report_a: dict, report_b: dict) -> dict:
    """Report B against report A. Speed: `geometric_mean_score`, and every number under `cold_prefill` and
    `mixed_load` that both reports hold (a number, or a dict of numbers at any depth). Intelligence: on the item
    ids both reports hold, overall and for each pillar, the accuracy of each, the change in points and the exact
    McNemar p-value. `delta` is B minus A everywhere."""
    speed = []
    for name in ("geometric_mean_score", "cold_prefill", "mixed_load"):
        speed += _metric_rows(name, report_a.get(name), report_b.get(name))
    ia, ib = report_a.get("intelligence_eval") or {}, report_b.get("intelligence_eval") or {}
    intelligence = None
    if ia.get("items") and ib.get("items"):
        pa = {str(it["id"]): bool(it.get("passed")) for it in ia["items"]}
        pb = {str(it["id"]): bool(it.get("passed")) for it in ib["items"]}
        pillar_of = {str(it["id"]): str(it.get("pillar") or "default") for it in ib["items"] + ia["items"]}
        common = set(pa) & set(pb)
        pillars = {}
        for pillar in sorted({pillar_of[i] for i in common}):
            ids = {i for i in common if pillar_of[i] == pillar}
            pillars[pillar] = _paired({i: pa[i] for i in ids}, {i: pb[i] for i in ids})
        intelligence = {"overall": _paired(pa, pb), "pillars": pillars,
                        "a_items": len(pa), "b_items": len(pb), "same_pack": ia.get("pack_sha256") == ib.get("pack_sha256"),
                        "a_thinking_trunc_rate_pct": ia.get("thinking_trunc_rate_pct"),
                        "b_thinking_trunc_rate_pct": ib.get("thinking_trunc_rate_pct")}
    return {"a": {"model": report_a.get("model"), "version": report_a.get("version")},
            "b": {"model": report_b.get("model"), "version": report_b.get("version")},
            "speed": speed, "intelligence": intelligence}


def format_compare_table(cmp: dict) -> str:
    """`compare_reports`' result as plain-text tables."""
    def fmt(value) -> str:
        if value is None:
            return "-"
        return f"{value:,.1f}" if isinstance(value, float) else str(value)

    def table(header: list[str], rows: list[list[str]]) -> list[str]:
        widths = [max(len(str(r[i])) for r in [header] + rows) for i in range(len(header))]
        line = lambda r: "  ".join(str(c).ljust(w) if i == 0 else str(c).rjust(w)   # noqa: E731
                                   for i, (c, w) in enumerate(zip(r, widths))).rstrip()
        return [line(header), "  ".join("-" * w for w in widths)] + [line(r) for r in rows]

    out = [f"A: {cmp['a'].get('model') or '?'}    B: {cmp['b'].get('model') or '?'}", ""]
    if cmp.get("speed"):
        rows = [[r["metric"], fmt(r["a"]), fmt(r["b"]), f"{r['delta']:+,.1f}",
                 "-" if r["delta_pct"] is None else f"{r['delta_pct']:+.1f}%"] for r in cmp["speed"]]
        out += table(["Speed", "A", "B", "B-A", "%"], rows) + [""]
    else:
        out += ["Speed: no metric in both reports.", ""]
    intel = cmp.get("intelligence")
    if intel:
        rows = [[name, str(r["n"]), f"{r['a_acc_pct']:.1f}%", f"{r['b_acc_pct']:.1f}%", f"{r['delta_pp']:+.1f}",
                 str(r["a_only"]), str(r["b_only"]), f"{r['p_value']:.4f}"]
                for name, r in [("ALL", intel["overall"])] + list(intel["pillars"].items())]
        out += table(["Intelligence", "n", "A", "B", "B-A pp", "A only", "B only", "McNemar p"], rows)
        if not intel["same_pack"]:
            out += ["", "The two reports name different eval packs; only the ids in both are compared."]
    else:
        out += ["Intelligence: not in both reports."]
    return "\n".join(out)
