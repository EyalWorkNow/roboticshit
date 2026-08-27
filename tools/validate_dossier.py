#!/usr/bin/env python3
"""External dossier validator (MASTER_PLAN_2 WP7, gate T5).

Deliberately INDEPENDENT: no USK imports, its own FNV-1a fold. Verifies that
(1) each corpus file's stored stream hash is reproduced by re-folding its
records with this second implementation, (2) chain_prev links between the
listed corpora hold, and (3) the dossier's claim statuses match an
independent replay of the record stream. Exit 0 = the safety case is
internally consistent; any tamper flips the exit code.
"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MASK = (1 << 64) - 1


def split_fields(line):
    f, cur, i = [], [], 0
    while i < len(line):
        if line[i] == "\\" and i + 1 < len(line):
            cur.append(line[i]); cur.append(line[i + 1]); i += 2
        elif line[i] == "|":
            f.append("".join(cur)); cur = []; i += 1
        else:
            cur.append(line[i]); i += 1
    f.append("".join(cur))
    return f


def unesc(s):
    out, i = [], 0
    while i < len(s):
        if s[i] == "\\" and i + 1 < len(s):
            c = s[i + 1]
            out.append("|" if c == "p" else "\n" if c == "n" else c)
            i += 2
        else:
            out.append(s[i]); i += 1
    return "".join(out)


def fnv_fold(records):
    h = 1469598103934665603

    def mix(v):
        nonlocal h
        h = ((h ^ (v & MASK)) * 1099511628211) & MASK

    for op, cid, note, v0, v1, aux in records:
        mix(op)
        mix(cid)
        for b in note.encode("utf-8"):
            mix(b)
        mix(int(v0 * 1e6) & MASK)
        mix(int(v1 * 1e6) & MASK)
        mix(aux)
    return h


def claims_fold(births):
    h = 1469598103934665603

    def mix(v):
        nonlocal h
        h = ((h ^ (v & MASK)) * 1099511628211) & MASK

    def mixs(t):
        for b in t.encode("utf-8"):
            mix(b)
        mix(0xFE)

    for cid, topic, prop, falsifier, scope, lo, hi, parent in births:
        mix(cid)
        mixs(topic)
        mixs(prop)
        mixs(falsifier)
        mixs(scope)
        mix(int(lo * 1e6) & MASK)
        mix(int(hi * 1e6) & MASK)
        mix(parent)
    return h


def check_corpus(path):
    with open(path) as fh:
        head = fh.readline().split()
        if head[1] != "2":
            return None, None, "unknown corpus version " + head[1]
        want_hash, want_chash, chain_prev = int(head[2]), int(head[3]), int(head[4])
        records = []
        statuses = {}
        evid = {}
        births = []
        for line in fh:
            f = split_fields(line.rstrip("\n"))
            if f[0] == "C":
                statuses[int(f[1])] = "probation"
                evid[int(f[1])] = 0
                births.append((int(f[1]), unesc(f[2]), unesc(f[3]), unesc(f[4]),
                               unesc(f[5]), float(f[6]), float(f[7]), int(f[8])))
            elif f[0] == "R":
                records.append((int(f[1]), int(f[2]), unesc(f[3]),
                                float(f[4]), float(f[5]), int(f[6])))
    got = fnv_fold(records)
    if got != want_hash:
        return None, None, f"stream-hash mismatch: stored {want_hash:016x}, refolded {got:016x}"
    got_c = claims_fold(births)
    if got_c != want_chash:
        return None, None, f"claims-hash mismatch: stored {want_chash:016x}, refolded {got_c:016x} (birth data tampered)"
    # independent status replay (op codes: 0 assert..7 transfer)
    for op, cid, note, v0, v1, aux in records:
        if cid not in statuses:
            continue
        if op == 1 and statuses[cid] != "falsified":
            evid[cid] += 1
        elif op == 2 and statuses[cid] == "probation" and evid[cid] >= 1:
            statuses[cid] = "load-bearing"
        elif op == 3 and statuses[cid] != "falsified":
            statuses[cid] = "falsified"
        elif op == 5:
            statuses[cid] = "superseded"
            if aux in statuses:
                evid[aux] = evid[cid]
                statuses[aux] = "load-bearing"
        elif op == 6:
            statuses[cid] = "superseded"
    return (want_hash, chain_prev), statuses, None


def main():
    dossier_path = os.path.join(ROOT, "exam", "DOSSIER.json")
    with open(dossier_path) as fh:
        doc = json.load(fh)
    hashes = {}
    for co in doc["corpora"]:
        path = os.path.join(ROOT, co["file"])
        meta, statuses, err = check_corpus(path)
        if err:
            print(f"FAIL {co['file']}: {err}")
            return 1
        want, prev = meta
        if f"{want:016x}" != co["stream_hash"]:
            print(f"FAIL {co['file']}: dossier hash differs from file")
            return 1
        for c in co["claims"]:
            if statuses.get(c["id"]) != c["status"]:
                print(f"FAIL {co['file']} claim {c['id']}: dossier says "
                      f"{c['status']}, replay says {statuses.get(c['id'])}")
                return 1
        hashes[co["file"]] = (want, prev)
        print(f"ok {co['file']}: hash {want:016x} refolded independently, "
              f"{len(co['claims'])} claim statuses replay-verified")
    # chain check: every nonzero chain_prev must equal some listed corpus hash
    for f, (h, prev) in hashes.items():
        if prev != 0:
            if prev not in [hh for hh, _ in hashes.values()]:
                print(f"FAIL {f}: chain_prev {prev:016x} matches no listed corpus")
                return 1
            print(f"ok {f}: chain_prev {prev:016x} links to a listed corpus")
    print("dossier VALID — independent implementation agrees")
    return 0


if __name__ == "__main__":
    sys.exit(main())
