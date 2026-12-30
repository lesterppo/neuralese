"""Hybrid codec: discrete codebook tokens + continuous residual vector.

Wire format v1 (all integers big-endian / LEB128 varint):
  magic 'NL' | version u8 | flags u8 | act u8 (low nibble act index,
  high 2 bits priority) | slot tokens x5 (u8 codebook token, or 0xFF
  escape + u8 len + utf8 string) | uncertainty u8 | deadline varint
  (0 = none, else minutes+1) | residual 8 x int8 (if flag) |
  payload varint-len + utf8 (if flag) | CRC16-CCITT u16 over all prior.

Flags: bit0 has_payload, bit1 has_residual, bit2 string_table_mode
(all slot values escaped as strings; used when peer codebook differs).

Rule-based by construction: exactness here is protocol engineering,
not emergence. Learned parts are in learned.py.
"""
from __future__ import annotations
import hashlib, json
from .grammar import (ACTS, REGISTRIES, SLOT_ORDER, RESIDUAL_DIM,
                      WIRE_VERSION, Message)

MAGIC = b"NL"
ESCAPE = 0xFF


def crc16(data: bytes, poly=0x1021, init=0xFFFF) -> int:
    crc = init
    for b in data:
        crc ^= b << 8
        for _ in range(8):
            crc = ((crc << 1) ^ poly) & 0xFFFF if crc & 0x8000 \
                else (crc << 1) & 0xFFFF
    return crc


def _varint(n: int) -> bytes:
    out = bytearray()
    while True:
        b = n & 0x7F
        n >>= 7
        if n:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def _read_varint(buf: bytes, pos: int):
    n = shift = 0
    while True:
        if pos >= len(buf):
            raise ValueError("truncated varint")
        b = buf[pos]; pos += 1
        n |= (b & 0x7F) << shift
        if not (b & 0x80):
            return n, pos
        shift += 7
        if shift > 63:
            raise ValueError("varint too long")


def derive_residual(msg: Message) -> tuple:
    """Deterministic hash-projection residual for messages without one.

    Gives receivers a continuous similarity signal (nearby messages with
    shared slots get correlated residuals only through shared hash input;
    this is a constructed projection, not a learned embedding)."""
    h = hashlib.sha256(msg.to_json().encode()).digest()
    return tuple((h[i] - 127.5) / 127.5 for i in range(RESIDUAL_DIM))


def encode(msg: Message, string_table: bool = False,
           include_residual: bool = True) -> bytes:
    msg.require_valid()
    flags = 0
    if msg.payload is not None:
        flags |= 1
    if include_residual:
        flags |= 2
    if string_table:
        flags |= 4
    out = bytearray(MAGIC)
    out.append(WIRE_VERSION)
    out.append(flags)
    out.append(ACTS.index(msg.act) | (msg.priority << 4))
    for slot in SLOT_ORDER:
        v = getattr(msg, slot)
        vocab = REGISTRIES[slot]
        if not string_table and v in vocab:
            out.append(vocab.index(v) + 1)
        else:
            raw = v.encode()
            out.append(ESCAPE); out.append(len(raw)); out += raw
    out.append(round(msg.uncertainty * 255))
    out += _varint(0 if msg.deadline_min is None else msg.deadline_min + 1)
    if include_residual:
        res = msg.residual if msg.residual is not None \
            else derive_residual(msg)
        for x in res:
            out.append(round(float(x) * 127) & 0xFF)
    if msg.payload is not None:
        raw = msg.payload.encode()
        out += _varint(len(raw)); out += raw
    out += crc16(bytes(out)).to_bytes(2, "big")
    return bytes(out)


def decode(buf: bytes) -> Message:
    if len(buf) < 2 + 1 + 1 + 1 + 5 + 1 + 1 + 2:
        raise ValueError("message too short")
    if buf[:2] != MAGIC:
        raise ValueError("bad magic (not Neuralese wire format)")
    body, check = buf[:-2], int.from_bytes(buf[-2:], "big")
    if crc16(body) != check:
        raise ValueError("checksum mismatch")
    pos = 2
    version = buf[pos]; pos += 1
    if version != WIRE_VERSION:
        raise ValueError(f"unsupported wire version {version}")
    flags = buf[pos]; pos += 1
    act_byte = buf[pos]; pos += 1
    act_idx, priority = act_byte & 0x0F, (act_byte >> 4) & 0x03
    if act_idx >= len(ACTS):
        raise ValueError("bad act index")
    slots = {}
    for slot in SLOT_ORDER:
        if pos >= len(body):
            raise ValueError("truncated slot")
        tok = buf[pos]; pos += 1
        if tok == ESCAPE:
            ln = buf[pos]; pos += 1
            slots[slot] = buf[pos:pos + ln].decode()
            if len(slots[slot].encode()) != ln:
                raise ValueError("truncated escaped string")
            pos += ln
        else:
            vocab = REGISTRIES[slot]
            if not (1 <= tok <= len(vocab)):
                raise ValueError(f"bad {slot} token {tok}")
            slots[slot] = vocab[tok - 1]
    uncertainty = buf[pos] / 255; pos += 1
    dl, pos = _read_varint(buf, pos)
    deadline = None if dl == 0 else dl - 1
    residual = None
    if flags & 2:
        raw = buf[pos:pos + RESIDUAL_DIM]; pos += RESIDUAL_DIM
        if len(raw) != RESIDUAL_DIM:
            raise ValueError("truncated residual")
        residual = tuple((b - 256 if b > 127 else b) / 127 for b in raw)
    payload = None
    if flags & 1:
        ln, pos = _read_varint(buf, pos)
        payload = buf[pos:pos + ln].decode()
        if len(payload.encode()) != ln:
            raise ValueError("truncated payload")
        pos += ln
    if pos != len(body):
        raise ValueError("trailing bytes")
    return Message(act=ACTS[act_idx], priority=priority,
                   uncertainty=uncertainty, deadline_min=deadline,
                   payload=payload, residual=residual, **slots).require_valid()


def encode_text_fallback(msg: Message) -> bytes:
    """Fallback for peers with no Neuralese support: plain JSON text."""
    return msg.to_json().encode()


def decode_any(buf: bytes) -> Message:
    """Accept wire format or JSON text fallback (interop entry point)."""
    if buf[:2] == MAGIC:
        return decode(buf)
    return Message.from_dict(json.loads(buf.decode()))
