"""Neuralese v2 — general-purpose AI-to-AI communication protocol.

Typed grammar + hybrid codec (discrete codebook tokens + continuous
residual) + version/codebook negotiation with text fallback + repair
dialogue + learned-component benchmarks. Rule-based parts are protocol
engineering, not emergence; learned parts are measured in learned.py.
"""
from .grammar import Message, ACTS, REGISTRIES, codebook_hash
from .codec import encode, decode, decode_any, encode_text_fallback
from .interop import Capabilities, Profile, negotiate, send, receive
from .dialogue import broadcast, simulate_repair, should_repair

__version__ = "2.0.0"
__all__ = ["Message", "ACTS", "REGISTRIES", "codebook_hash", "encode",
           "decode", "decode_any", "encode_text_fallback", "Capabilities",
           "Profile", "negotiate", "send", "receive", "broadcast",
           "simulate_repair", "should_repair"]
