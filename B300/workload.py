"""Freeze a controlled, fixed-length request stream before starting the server.

Token IDs are reversible. Keep the generated JSONL on private storage. Each
request contains a single chat template. Pack adjacent same-domain bodies in
source order as needed and crop the last body to fit. Inputs can repeat when
the source wraps. Report their actual cardinality, not just the request count.
"""
import argparse
import hashlib
import json
import os
import tempfile
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "OEPLB" / "benchmarks"
SOURCES = {
    "prover": "comprehensive_grid/L256_O1_realprover_n8192.jsonl",
    "book": "bookcorpus_grid/medium_short.jsonl",
}
INSTRUCTIONS = {
    "prover": "Please provide a proof.",
    "book": "Continue the story in a natural way.",
}
RECIPE = "native-chat-body-pack-v2"


def encode(obj):
    return json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()


def digest(obj):
    return hashlib.sha256(encode(obj)).hexdigest()


def scenario_order(scenario, count):
    if count < 1 or scenario not in (*SOURCES, "switch", "prover_book"):
        raise ValueError("invalid scenario or request count")
    if scenario == "prover_book":
        if count % 2:
            raise ValueError("prover_book needs two equal segments")
        for i in range(count):
            yield (0, "prover") if i < count // 2 else (1, "book")
        return
    if scenario == "switch" and count % 4:
        raise ValueError("switch needs four equal segments")
    for i in range(count):
        phase = i // (count // 4) if scenario == "switch" else 0
        domain = ("prover", "book")[phase % 2] if scenario == "switch" else scenario
        yield phase, domain


def chat_frame(tokenizer, domain, prefix, end):
    """Replace the source wrapper with the target checkpoint's native template."""
    if not hasattr(tokenizer, "apply_chat_template"):
        # For the minimal offline tokenizer fixture only. A real tokenizer
        # that exposes a missing or broken template must fail explicitly.
        return prefix, end
    system = prefix.removesuffix("<|im_start|>user\n")
    messages = []
    if system:
        begin, close = "<|im_start|>system\n", "<|im_end|>\n"
        if not (system.startswith(begin) and system.endswith(close)):
            raise ValueError(f"unexpected {domain} system message")
        messages.append({"role": "system", "content": system[len(begin):-len(close)]})
    marker = "AERO_BODY_61bc28de541a"
    messages.append({"role": "user", "content": marker + "\n\n" + INSTRUCTIONS[domain]})
    rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    if not isinstance(rendered, str) or rendered.count(marker) != 1:
        raise ValueError(f"cannot isolate {domain} body in the target chat template")
    return rendered.split(marker)


def packed_inputs(domain, tokenizer, length, base=ROOT):
    """Consume each source row once per cycle, with no shared state across domains."""
    path = base / SOURCES[domain]
    user = "<|im_start|>user\n"
    end = "\n\n" + INSTRUCTIONS[domain] + "<|im_end|>\n<|im_start|>assistant\n"
    bodies = []
    with path.open(encoding="utf-8") as source:
        for line_no, line in enumerate(source, 1):
            text = json.loads(line)["prompt"]
            system, sep, body = text.partition(user)
            if not sep or not body.endswith(end) or not body[:-len(end)].strip():
                raise ValueError(f"unexpected {domain} chat template at line {line_no}")
            if not bodies:
                prefix = system + user
            if system + user != prefix or any(tag in body[:-len(end)]
                                               for tag in ("<|im_start|>", "<|im_end|>")):
                raise ValueError(f"inconsistent {domain} template at line {line_no}")
            bodies.append(body[:-len(end)])
    if not bodies:
        raise ValueError(f"empty source: {domain}")

    def ids(text):
        return tokenizer.encode(text, add_special_tokens=False)

    @lru_cache(maxsize=len(bodies))
    def tokens(row):
        result = ids(bodies[row])
        if not result:
            raise ValueError(f"empty tokenization in {domain}")
        return result

    # Only crop the body. Keep the model's BOS, task instruction and
    # assistant generation prefix intact, with no second automatic BOS.
    prefix, end = chat_frame(tokenizer, domain, prefix, end)
    start, finish, join = ids(prefix), ids(end), ids("\n\n")
    budget = length - len(start) - len(finish)
    if budget < 1:
        raise ValueError(f"input length too small for the {domain} chat template")
    cursor = 0
    while True:
        first = cursor
        body = []
        while len(body) < budget:
            if body:
                if len(body) + len(join) >= budget:
                    body.extend(join)
                    break
                body.extend(join)
            body.extend(tokens(cursor % len(bodies)))
            cursor += 1
        yield start + body[:budget] + finish, first % len(bodies), cursor - first, first // len(bodies)


def build(tokenizer, scenario, count, input_len, output_len, out, base=ROOT):
    if min(count, input_len, output_len) < 1:
        raise ValueError("counts and lengths must be positive")
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        raise FileExistsError(f"reuse the frozen stream or choose a new output: {out}")
    streams, sources, unique = {}, {}, set()
    with tempfile.NamedTemporaryFile(dir=out.parent, delete=False) as tmp:
        try:
            for index, (phase, domain) in enumerate(scenario_order(scenario, count)):
                if domain not in streams:
                    streams[domain] = packed_inputs(domain, tokenizer, input_len, base)
                    sources[domain] = dict(source=SOURCES[domain], rows_used=0, requests=0,
                                           sha256=hashlib.sha256((base / SOURCES[domain]).read_bytes()).hexdigest())
                ids, first, used, cycle = next(streams[domain])
                sources[domain]["rows_used"] += used
                sources[domain]["requests"] += 1
                fingerprint = digest(ids)
                unique.add(fingerprint)
                row = dict(index=index, phase=phase, domain=domain, scenario=scenario,
                           count=count, input_len=input_len, output_len=output_len,
                           recipe=RECIPE, source_start=first, source_rows=used, source_cycle=cycle,
                           input_sha256=fingerprint, input_ids=ids)
                tmp.write(encode(row) + b"\n")
            tmp.flush()
            os.replace(tmp.name, out)
        finally:
            Path(tmp.name).unlink(missing_ok=True)
    return dict(recipe=RECIPE, scenario=scenario, count=count, input_len=input_len,
                output_len=output_len, unique_inputs=len(unique), repeated_inputs=count-len(unique),
                sources=sources)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="local target model/tokenizer directory")
    parser.add_argument("--scenario", choices=(*SOURCES, "switch", "prover_book"), required=True)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--input-len", type=int, required=True)
    parser.add_argument("--output-len", type=int, required=True)
    parser.add_argument("--out", required=True, help="new private JSONL path")
    args = parser.parse_args()
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True, trust_remote_code=False)
    print(json.dumps(build(tokenizer, args.scenario, args.count, args.input_len,
                           args.output_len, args.out), indent=2))


if __name__ == "__main__":
    main()
