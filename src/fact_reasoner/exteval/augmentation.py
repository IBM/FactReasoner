"""Conservative projection and graph operations for the Figure 3a intervention."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
import re

from fact_reasoner.lcs.incompatibility import IncompatibilityError

ACCEPTED = {"logical_incompatibility", "contextual_incompatibility"}
CONFLICTS = {"contradiction", "exclusive"}


def normalize(text):
    return " ".join(text.split())


def atom_spans(text, atoms):
    """Locate atoms in their declared order, retaining repeated occurrences.

    Whitespace normalization is permitted; other changes are not. Failure to
    locate any atom invalidates the mapping, rather than shifting repeated atoms.
    """
    def word(token):
        return bool(re.fullmatch(r"\w+", token))

    spans, cursor = [], 0
    for atom in atoms:
        tokens = re.findall(r"\w+|[^\w\s]", atom["text"])
        pattern = ""
        for i, token in enumerate(tokens):
            if i:
                pattern += r"\s+" if word(tokens[i - 1]) and word(token) else r"\s*"
            pattern += (r"(?<!\w)" + re.escape(token) + r"(?!\w)") if word(token) else re.escape(token)
        if not pattern:
            raise ValueError("Empty atom")
        match = re.compile(pattern).search(text, cursor)
        if not match:
            raise ValueError(f"Cannot locate atom {atom['id']}")
        spans.append({"id": atom["id"], "start": match.start(), "end": match.end(), "quote": match.group()})
        cursor = match.end()
    return spans


def map_candidate(candidate, spans):
    endpoints = []
    for side in ("left", "right"):
        target = candidate[side]
        choices = [s for s in spans if s["start"] <= target["start"] < target["end"] <= s["end"]]
        if len(choices) != 1:
            return None, "unmapped_or_cross_atom"
        endpoints.append(choices[0])
    if endpoints[0]["id"] == endpoints[1]["id"]:
        return None, "same_atom"
    return endpoints, None


def joint_verdict(span_verdict, bridge_verdict):
    if span_verdict not in ACCEPTED or bridge_verdict not in ACCEPTED:
        return None
    return ("logical_incompatibility" if span_verdict == bridge_verdict == "logical_incompatibility"
            else "contextual_incompatibility")


def integrate(original, edges, arm, weight=0.72):
    """Retain all original factors for augmentation; never increase duplicates."""
    if arm == "original":
        return [list(r) for r in original]
    if arm not in ("augment_strict", "augment_combined", "replace_strict", "replace_combined"):
        raise ValueError("Unknown graph arm")
    graph = [list(r) for r in original if not arm.startswith("replace") or r[2] not in CONFLICTS]
    occupied = {tuple(sorted(r[:2])) for r in graph if r[2] in CONFLICTS}
    for edge in edges:
        if edge["verdict"] not in ACCEPTED:
            raise ValueError("Unaccepted projection cannot be a factor")
        if arm.endswith("strict") and edge["verdict"] != "logical_incompatibility":
            continue
        pair = tuple(sorted((edge["source"], edge["target"])))
        if pair[0] == pair[1]:
            raise ValueError("No self-conflict factors")
        if pair not in occupied:
            graph.append([*pair, "contradiction", weight])
            occupied.add(pair)
    return graph


def embedding(before_atoms, after_atoms, inserted):
    """The existing insertion design must differ by exactly the specified atom."""
    remaining = [a for a in after_atoms if a["id"] not in inserted]
    if len(inserted) != 1 or len(remaining) != len(before_atoms):
        raise ValueError("Pair is not a single-atom insertion")
    if any(normalize(a["text"]) != normalize(b["text"]) for a, b in zip(before_atoms, remaining)):
        raise ValueError("Common atom texts changed")
    return {int(a["id"][1:]): int(b["id"][1:]) for a, b in zip(before_atoms, remaining)}


def fixed_background(before, after, mapping, inserted):
    return [[mapping[s], mapping[t], k, p] for s, t, k, p in before] + [
        list(r) for r in after if r[0] in inserted or r[1] in inserted]


class BudgetStop(Exception):
    """No API dispatch is allowed after the approved cap is reached."""


class RunBudget:
    """Durable conservative reservations, including interrupted/unknown calls."""

    def __init__(self, path, *, call_cap=6000, token_cap=15_000_000):
        self.path = Path(path)
        self.lock = asyncio.Lock()
        self.state = json.loads(self.path.read_text()) if self.path.exists() else {
            "call_cap": call_cap, "token_cap": token_cap, "attempts": 0,
            "accounted_tokens": 0, "reported_tokens": 0, "inflight": {}, "finished": 0,
        }
        if self.state["call_cap"] != call_cap or self.state["token_cap"] != token_cap:
            raise ValueError("Approved budget changed")

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.state, indent=2) + "\n")
        tmp.replace(self.path)

    async def reserve(self, prompt, completion_limit=4096):
        # UTF-8 bytes conservatively bound byte-tokenized prompt length; include
        # headroom for message framing. Unknown calls retain this full charge.
        tokens = len(prompt.encode()) + completion_limit + 1024
        async with self.lock:
            if (self.state["attempts"] >= self.state["call_cap"] or
                    self.state["accounted_tokens"] + tokens > self.state["token_cap"]):
                raise BudgetStop("Approved call/token budget cannot cover another reservation")
            self.state["attempts"] += 1
            uid = str(self.state["attempts"])
            self.state["accounted_tokens"] += tokens
            self.state["inflight"][uid] = tokens
            self.save()
            return uid

    async def finish(self, uid, usage=None):
        async with self.lock:
            reserved = self.state["inflight"].pop(uid)
            valid = (isinstance(usage, dict) and all(type(usage.get(k)) is int and usage[k] >= 0
                     for k in ("prompt_tokens", "completion_tokens")))
            actual = usage["prompt_tokens"] + usage["completion_tokens"] if valid else reserved
            self.state["accounted_tokens"] += actual - reserved
            if valid:
                self.state["reported_tokens"] += actual
            self.state["finished"] += 1
            self.save()
            if actual > reserved:
                raise IncompatibilityError("Usage exceeded conservative token reservation; stop run")
