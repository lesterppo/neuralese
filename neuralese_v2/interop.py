"""Interoperability profile: bootstrap between agents never trained together.

Two agents that share only this spec negotiate a profile from declared
capabilities (wire versions, codebook hash, residual dim, text fallback).
Outcomes, best to worst:
  native        same wire version + same codebook -> codebook tokens
  string_table  same wire version, different/older codebook -> every slot
                value escaped as a string; still exact, slightly larger
  text          no common wire version (or peer has no Neuralese) ->
                JSON text fallback; exact for typed slots, largest
No shared training is involved in any mode: this is spec negotiation,
the same way two HTTP implementations interoperate.
"""
from __future__ import annotations
from dataclasses import dataclass, asdict
from .grammar import CODEBOOK_VERSION, RESIDUAL_DIM, WIRE_VERSION, \
    codebook_hash, Message
from . import codec


@dataclass
class Capabilities:
    agent: str = "agent"
    wire_versions: tuple = (WIRE_VERSION,)
    codebook_version: int = CODEBOOK_VERSION
    codebook_hash: str = ""
    residual_dim: int = RESIDUAL_DIM
    text_fallback: bool = True

    def __post_init__(self):
        if not self.codebook_hash:
            self.codebook_hash = codebook_hash()
        self.wire_versions = tuple(self.wire_versions)

    def to_dict(self):
        d = asdict(self); d["wire_versions"] = list(self.wire_versions)
        return d

    @classmethod
    def from_dict(cls, d):
        return cls(**d)


@dataclass
class Profile:
    mode: str            # native | string_table | text
    wire_version: int | None
    include_residual: bool
    reason: str

    def to_dict(self):
        return asdict(self)


def negotiate(local: Capabilities, peer: Capabilities) -> Profile:
    common = sorted(set(local.wire_versions) & set(peer.wire_versions))
    if not common:
        if local.text_fallback and peer.text_fallback:
            return Profile("text", None, False,
                           "no common wire version; JSON text fallback")
        raise ValueError("no common wire version and no text fallback")
    ver = common[-1]
    residual = local.residual_dim == peer.residual_dim == RESIDUAL_DIM
    if local.codebook_hash == peer.codebook_hash:
        return Profile("native", ver, residual,
                       "same wire version and codebook hash")
    return Profile("string_table", ver, residual,
                   "codebook mismatch; slot values sent as strings")


def send(msg: Message, profile: Profile) -> bytes:
    if profile.mode == "text":
        return codec.encode_text_fallback(msg)
    return codec.encode(msg, string_table=(profile.mode == "string_table"),
                        include_residual=profile.include_residual)


def receive(buf: bytes) -> Message:
    return codec.decode_any(buf)
