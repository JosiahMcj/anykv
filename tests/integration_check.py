"""Real-model checks against stock mlx_lm. Usage:

    python tests/integration_check.py MODEL [--draft DRAFT] [--context N] [--kv-dir DIR]

1. verify: greedy output with K/V forced onto the SSD == stock mlx_lm.
2. multi-turn: turn 2 reusing the cache == a fresh run of the whole conversation.
3. bookkeeping: the session's held tokens == what the cache really holds.
4. (--draft) speculative decoding with the SSD cache == stock greedy output.
Exit code 0 only if everything matches.
"""

import argparse
import sys
import types

import mlx.core as mx

from anykv import runtime
from anykv.cli import Session, encode_chat, make_config, stock_generate, synthetic_doc, user_message
from anykv.diskkv import DiskKVConfig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--draft")
    ap.add_argument("--context", type=int, default=3000)
    ap.add_argument("--tokens", type=int, default=40)
    ap.add_argument("--kv-dir", default="/tmp/anykv-check")
    a = ap.parse_args()

    ok = True
    model, tok = runtime.load(a.model)
    per_tok, n_disk, n_layers, full_return = runtime.probe(model, DiskKVConfig(kv_dir=a.kv_dir))
    args = types.SimpleNamespace(kv_ram_gb=0.0, tail=128, block=64, sparse=0, os_cache=False, kv_dir=a.kv_dir,
                                 prefill_step=1024, max_context=1 << 20, full_return=full_return)
    cfg = make_config(args, per_tok, n_disk)
    print(f"[{a.model}] {n_disk}/{n_layers} layers on SSD, {per_tok / 1024:.1f} KiB/token"
          f"{', full-K/V mode' if full_return else ''}")

    doc = synthetic_doc(tok, a.context)
    msgs = [{"role": "user", "content": user_message(doc, "What is the vault access code? Answer in one short sentence.")}]
    t1 = encode_chat(tok, msgs)

    # 1. verify
    ref, _ = stock_generate(model, tok, t1, a.tokens, args.prefill_step)
    sess = Session(model, tok, cfg, per_tok, args)
    _, got, st = sess.generate(t1, a.tokens)
    same = ref == got
    ok &= same
    print(f"  verify (SSD {st['disk_gib'] * 1024:.0f} MiB written): {'PASS' if same else 'FAIL'}  {tok.decode(got)!r}")

    # 3. bookkeeping after turn 1
    dk = runtime.disk_caches(sess.caches)[0]
    book = len(sess.held) == dk.offset and sess.held == (t1 + got)[: dk.offset]
    ok &= book
    print(f"  bookkeeping: held {len(sess.held)} tokens, cache offset {dk.offset}: {'PASS' if book else 'FAIL'}")

    # 2. multi-turn: reuse vs fresh
    msgs2 = msgs + [{"role": "assistant", "content": tok.decode(got, skip_special_tokens=True).strip()},
                    {"role": "user", "content": "Now repeat only the code, nothing else."}]
    t2 = encode_chat(tok, msgs2)
    _, reuse, st2 = sess.generate(t2, a.tokens)
    sess.reset()
    fresh_ref, _ = stock_generate(model, tok, t2, a.tokens, args.prefill_step)
    mt = reuse == fresh_ref
    ok &= mt
    print(f"  multi-turn (reused {st2['prompt_tokens'] - st2['new_prompt_tokens']} cached tokens, "
          f"{st2['new_prompt_tokens']} new): {'PASS' if mt else 'FAIL'}  {tok.decode(reuse)!r}")

    # 4. speculative decoding
    if a.draft:
        from mlx_lm import load as mlx_load

        draft, _ = mlx_load(a.draft)
        from anykv.diskkv import AnyKVError

        dsess = Session(model, tok, cfg, per_tok, args, draft)
        try:
            _, sgot, sst = dsess.generate(t1, a.tokens)
        except AnyKVError as e:
            print(f"  speculative: refused as designed ({e})")
        else:
            sp = sgot == ref
            ok &= sp
            print(f"  speculative ({a.draft}): {'PASS' if sp else 'FAIL'}  {sst['gen_tps']:.1f} tok/s  {tok.decode(sgot)!r}")
            # turn 2 with the draft, reusing both caches
            _, sgot2, sst2 = dsess.generate(t2, a.tokens)
            sp2 = sgot2 == fresh_ref
            ok &= sp2
            print(f"  speculative multi-turn (reused {sst2['prompt_tokens'] - sst2['new_prompt_tokens']}): "
                  f"{'PASS' if sp2 else 'FAIL'}  {tok.decode(sgot2)!r}")
        dsess.reset()

    print(f"  RESULT: {'ALL PASS' if ok else 'FAILURES'}")
    mx.clear_cache()
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
