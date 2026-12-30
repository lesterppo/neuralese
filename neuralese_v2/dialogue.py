"""Broadcast + entropy/uncertainty-triggered repair dialogue.

Channel model for the repair simulation (stated, not hidden): each
transmission independently suffers a random byte corruption with
probability `corrupt_p`. CRC16 detects corruption (proven separately:
100% of single-bit flips rejected). A receiver that cannot decode, or
whose decoded uncertainty exceeds a threshold, replies with a REPAIR
speech act; the sender resends (round 2: 3 copies, first CRC-valid copy
wins). Recovery is measured over initially-failed decodes.
"""
from __future__ import annotations
import numpy as np
from .grammar import Message
from . import codec
from .interop import Capabilities, negotiate, send, receive


def should_repair(decoded: Message | None, decode_failed: bool,
                  uncertainty_threshold: float = 0.7) -> bool:
    """Entropy/uncertainty trigger: repair if undecodable or too unsure."""
    if decode_failed or decoded is None:
        return True
    return decoded.uncertainty > uncertainty_threshold


def repair_request(original_act: str = "delegate") -> Message:
    return Message(act="repair", actor="executor", object="message",
                   constraint="exact_format", provenance="peer_agent",
                   uncertainty=1.0,
                   payload=f"resend:{original_act}")


def broadcast(msg: Message, receivers: list[Capabilities],
              sender_caps: Capabilities | None = None) -> list[dict]:
    """One message to N heterogeneous receivers; per-receiver profile,
    wire bits, and whether the decoded slots match exactly."""
    sender_caps = sender_caps or Capabilities(agent="sender")
    out = []
    for rcv in receivers:
        profile = negotiate(sender_caps, rcv)
        wire = send(msg, profile)
        dec = receive(wire)
        exact = all(getattr(dec, s) == getattr(msg, s) for s in
                    ["act", "actor", "tool", "object", "constraint",
                     "provenance"]) and dec.payload == msg.payload
        out.append({"receiver": rcv.agent, "mode": profile.mode,
                    "bits": len(wire) * 8, "exact": exact,
                    "decoded": dec.to_human()})
    return out


def _corrupt(buf: bytes, rng) -> bytes:
    b = bytearray(buf)
    i = int(rng.integers(0, len(b)))
    b[i] ^= 1 << int(rng.integers(0, 8))
    return bytes(b)


def simulate_repair(n: int = 2000, corrupt_p: float = 0.3,
                    seed: int = 0, max_rounds: int = 2) -> dict:
    rng = np.random.default_rng(seed)
    acts = ["delegate", "request", "report", "assert"]
    tools = ["search", "code_exec", "file_read", "http_get"]
    initially_wrong = recovered = rounds_used = 0
    for i in range(n):
        msg = Message(act=acts[i % 4], actor="planner",
                      tool=tools[i % 4], object="task",
                      constraint="read_only", provenance="self",
                      uncertainty=0.2, deadline_min=30)
        wire = codec.encode(msg)
        first = _corrupt(wire, rng) if rng.random() < corrupt_p else wire
        try:
            dec = codec.decode(first)
            failed = dec.object != msg.object or dec.tool != msg.tool
        except ValueError:
            dec, failed = None, True
        if not should_repair(dec, failed):
            continue
        initially_wrong += 1
        # Repair dialogue: <= max_rounds resend rounds. Round r sends
        # r+1 copies (redundancy grows); first CRC-valid copy wins.
        ok = False
        for rnd in range(1, max_rounds + 1):
            rounds_used += 1
            for _ in range(rnd + 1):
                attempt = _corrupt(wire, rng) \
                    if rng.random() < corrupt_p else wire
                try:
                    dec = codec.decode(attempt)
                    if dec.tool == msg.tool and dec.act == msg.act:
                        ok = True
                        break
                except ValueError:
                    continue
            if ok:
                break
        recovered += int(ok)
    return {"n": n, "corrupt_p": corrupt_p,
            "initially_wrong": initially_wrong,
            "recovered": recovered,
            "recovery_rate": (recovered / initially_wrong
                              if initially_wrong else 1.0),
            "mean_repair_rounds": (rounds_used / initially_wrong
                                   if initially_wrong else 0.0)}
