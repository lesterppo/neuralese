"""CLI any agent can adopt: encode / decode / validate / negotiate /
demo / bench. JSON in, JSON out (except demo/human rendering).

Examples:
  echo '{"act":"delegate","tool":"search","object":"task","deadline_min":30}' \
    | python3 -m neuralese_v2 encode
  python3 -m neuralese_v2 decode --hex <hex from encode>
  python3 -m neuralese_v2 validate --json '{"act":"query","object":"evidence"}'
  python3 -m neuralese_v2 negotiate --peer '{"agent":"old","codebook_hash":"x"}'
  python3 -m neuralese_v2 demo
  python3 -m neuralese_v2 bench --quick
"""
from __future__ import annotations
import argparse, base64, json, sys
from .grammar import Message, codebook_hash, CODEBOOK_VERSION, WIRE_VERSION
from . import codec
from .interop import Capabilities, negotiate, send, receive
from .dialogue import broadcast


def _load_msg(args) -> Message:
    raw = args.json if getattr(args, "json", None) else sys.stdin.read()
    return Message.from_dict(json.loads(raw))


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="neuralese_v2",
                                description="Neuralese v2 AI-to-AI protocol")
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("encode", "validate", "human"):
        s = sub.add_parser(name); s.add_argument("--json")
        if name == "encode":
            s.add_argument("--string-table", action="store_true")
            s.add_argument("--no-residual", action="store_true")
    s = sub.add_parser("decode")
    s.add_argument("--hex"); s.add_argument("--base64")
    s = sub.add_parser("negotiate")
    s.add_argument("--peer", required=True,
                   help="peer capabilities JSON")
    s.add_argument("--json", help="optional message JSON to send")
    s = sub.add_parser("caps")
    sub.add_parser("demo")
    s = sub.add_parser("bench"); s.add_argument("--quick", action="store_true")
    args = p.parse_args(argv)

    if args.cmd == "encode":
        msg = _load_msg(args)
        wire = codec.encode(msg, string_table=args.string_table,
                            include_residual=not args.no_residual)
        print(json.dumps({"hex": wire.hex(),
                          "base64": base64.b64encode(wire).decode(),
                          "bits": len(wire) * 8,
                          "json_bits": len(msg.to_json().encode()) * 8,
                          "human": msg.to_human()}))
    elif args.cmd == "decode":
        wire = bytes.fromhex(args.hex) if args.hex \
            else base64.b64decode(args.base64)
        msg = receive(wire)
        print(json.dumps({"message": msg.to_dict(),
                          "human": msg.to_human()}))
    elif args.cmd == "validate":
        raw = args.json if args.json else sys.stdin.read()
        try:
            msg = Message.from_dict(json.loads(raw))
            print(json.dumps({"valid": True, "human": msg.to_human()}))
        except Exception as e:  # noqa: BLE001 - CLI reports, not crashes
            print(json.dumps({"valid": False, "error": str(e)}))
            return 1
    elif args.cmd == "human":
        print(_load_msg(args).to_human())
    elif args.cmd == "caps":
        print(json.dumps(Capabilities(agent="self").to_dict()))
    elif args.cmd == "negotiate":
        peer = Capabilities.from_dict(json.loads(args.peer))
        profile = negotiate(Capabilities(agent="self"), peer)
        out = {"profile": profile.to_dict()}
        if args.json:
            msg = Message.from_dict(json.loads(args.json))
            wire = send(msg, profile)
            out.update({"bits": len(wire) * 8,
                        "hex": wire.hex() if profile.mode != "text" else None,
                        "text": wire.decode() if profile.mode == "text"
                        else None,
                        "roundtrip_exact":
                        receive(wire).to_human() == msg.to_human()})
        print(json.dumps(out))
    elif args.cmd == "demo":
        msg = Message(act="delegate", actor="planner", tool="search",
                      object="task", constraint="read_only",
                      provenance="self", uncertainty=0.1, deadline_min=30,
                      priority=2)
        wire = codec.encode(msg)
        print("message :", msg.to_human())
        print("wire    :", wire.hex(), f"({len(wire)*8} bits vs "
              f"{len(msg.to_json().encode())*8} JSON bits)")
        print("decoded :", codec.decode(wire).to_human())
        peers = [Capabilities(agent="same_spec_llm"),
                 Capabilities(agent="older_codebook_small_model",
                              codebook_hash="deadbeefdeadbeef"),
                 Capabilities(agent="text_only_tool", wire_versions=())]
        for row in broadcast(msg, peers):
            print(f"broadcast -> {row['receiver']}: mode={row['mode']} "
                  f"bits={row['bits']} exact={row['exact']}")
        print(f"codebook v{CODEBOOK_VERSION} hash={codebook_hash()} "
              f"wire v{WIRE_VERSION}")
    elif args.cmd == "bench":
        from .benchmarks import run_all
        print(json.dumps(run_all(quick=args.quick), indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
