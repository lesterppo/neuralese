"""Typed grammar for Neuralese v2: a general-purpose AI-to-AI protocol.

Design centre: real agent work (delegation, tool calls/results, state sync,
planning, error/repair, uncertainty/provenance, multi-agent coordination,
context handoff between heterogeneous agents). The referential game / maze
are historical diagnostics only, not the product surface.

Honest labelling: this grammar and the codec built on it are RULE-BASED
(a shared spec/codebook, like a wire protocol). That is not emergence.
Learned components live in learned.py and are measured separately.
"""
from __future__ import annotations
import hashlib, json
from dataclasses import dataclass, field, asdict

CODEBOOK_VERSION = 1
WIRE_VERSION = 1
RESIDUAL_DIM = 8

ACTS = ["assert", "request", "delegate", "report", "repair", "query"]

# Shared codebook registries (slot -> ordered vocabulary). Token = index+1;
# 0 = absent/none-slot marker is NOT used: "none" is an explicit value where
# meaningful, and unknown values travel as escaped strings (see codec.py),
# so two agents that never trained together can still interoperate from the
# spec alone, and an older codebook degrades to string-table mode, not failure.
REGISTRIES = {
    "actor": ["planner", "executor", "reviewer", "tool_agent", "human",
              "llm", "small_model", "coordinator"],
    "tool": ["none", "search", "code_exec", "file_read", "file_write",
             "http_get", "delegate", "shell", "database", "calendar",
             "email", "browser"],
    "object": ["task", "plan", "result", "error", "state", "context",
               "file", "query", "hypothesis", "evidence", "schedule",
               "message"],
    "constraint": ["none", "read_only", "no_network", "budget_low",
                   "deadline_hard", "human_approval", "sandbox",
                   "exact_format"],
    "provenance": ["none", "self", "tool_output", "peer_agent", "human",
                   "memory", "web", "sensor"],
}
SLOT_ORDER = ["actor", "tool", "object", "constraint", "provenance"]


def codebook_hash(registries=None) -> str:
    reg = registries or REGISTRIES
    blob = json.dumps({"v": CODEBOOK_VERSION, "acts": ACTS, "reg": reg},
                      sort_keys=True).encode()
    return hashlib.sha256(blob).hexdigest()[:16]


@dataclass
class Message:
    """One typed Neuralese message.

    uncertainty: 0..1, quantized to 1/255 steps on the wire.
    deadline_min: minutes from send, or None.
    payload: optional free-text fallback / novel content. Text still wins
             for open-ended content; payload carries it verbatim.
    residual: optional continuous vector (len RESIDUAL_DIM, values in
              [-1, 1], int8-quantized on the wire). If None at encode time
              a deterministic hash-projection residual is derived.
    priority: 0..3.
    """
    act: str
    actor: str = "llm"
    tool: str = "none"
    object: str = "task"
    constraint: str = "none"
    provenance: str = "self"
    uncertainty: float = 0.0
    deadline_min: int | None = None
    payload: str | None = None
    residual: tuple | None = None
    priority: int = 0

    def validate(self) -> list[str]:
        errs = []
        if self.act not in ACTS:
            errs.append(f"act {self.act!r} not in {ACTS}")
        for slot in SLOT_ORDER:
            v = getattr(self, slot)
            if not isinstance(v, str) or not v:
                errs.append(f"{slot} must be a non-empty string")
            elif len(v.encode()) > 255:
                errs.append(f"{slot} too long (>255 bytes)")
        if not (0.0 <= self.uncertainty <= 1.0):
            errs.append("uncertainty must be in [0,1]")
        if self.deadline_min is not None and self.deadline_min < 0:
            errs.append("deadline_min must be >= 0 or None")
        if not (0 <= self.priority <= 3):
            errs.append("priority must be 0..3")
        if self.residual is not None:
            if len(self.residual) != RESIDUAL_DIM:
                errs.append(f"residual must have dim {RESIDUAL_DIM}")
            elif any(not (-1.0 <= float(x) <= 1.0) for x in self.residual):
                errs.append("residual values must be in [-1,1]")
        return errs

    def require_valid(self):
        errs = self.validate()
        if errs:
            raise ValueError("; ".join(errs))
        return self

    def quantized(self) -> "Message":
        """The exact form that survives a wire round-trip."""
        d = asdict(self)
        d["uncertainty"] = round(self.uncertainty * 255) / 255
        if self.residual is not None:
            d["residual"] = tuple(round(float(x) * 127) / 127
                                   for x in self.residual)
        return Message(**d)

    def to_dict(self) -> dict:
        d = asdict(self)
        if d["residual"] is not None:
            d["residual"] = list(d["residual"])
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Message":
        d = dict(d)
        if d.get("residual") is not None:
            d["residual"] = tuple(d["residual"])
        return cls(**d).require_valid()

    def to_json(self) -> str:
        """Equivalent JSON text (the text baseline / fallback form)."""
        d = {k: v for k, v in self.to_dict().items()
             if v is not None and k != "residual"}
        return json.dumps(d, separators=(",", ":"), sort_keys=True)

    def to_human(self) -> str:
        """Human-readable fallback rendering."""
        s = (f"[{self.act.upper()}] actor={self.actor} tool={self.tool} "
             f"object={self.object} constraint={self.constraint} "
             f"provenance={self.provenance} "
             f"uncertainty={self.uncertainty:.2f} priority={self.priority}")
        if self.deadline_min is not None:
            s += f" deadline={self.deadline_min}min"
        if self.payload:
            s += f" payload={self.payload!r}"
        return s
