#!/usr/bin/env python3
"""Dossier generator (MASTER_PLAN_2 WP7): the machine-readable safety case.

Compiles everything the machine currently claims — from the hash-chained
corpus files and the seed-panel artifact — into one consumable document:
every claim with its proposition, falsifier, scope, status and evidence
count; the corpus hash chain; distribution-certified panel bounds. This is
the artifact an integrator, insurer or auditor consumes WITHOUT adopting the
stack; tools/validate_dossier.py re-verifies it with an independent hash
implementation.

Usage: python3 tools/dossier.py [corpus1.usk corpus2.usk ...]
Writes exam/DOSSIER.json and exam/DOSSIER.md.
"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STATUS = ["probation", "load-bearing", "falsified", "superseded"]
OPS = ["assert", "evidence", "graduate", "falsify", "fork", "scope-restrict",
       "supersede", "transfer"]


def unesc(s):
    out, i = [], 0
    while i < len(s):
        if s[i] == "\\" and i + 1 < len(s):
            c = s[i + 1]
            out.append("|" if c == "p" else "\n" if c == "n" else c)
            i += 2
        else:
            out.append(s[i])
            i += 1
    return "".join(out)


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


def parse_corpus(path):
    with open(path) as fh:
        head = fh.readline().split()
        assert head[0] == "USKCORPUS" and head[1] == "2", "unknown corpus format"
        meta = dict(hash=int(head[2]), claims_hash=int(head[3]),
                    chain_prev=int(head[4]), next_id=int(head[5]),
                    n_claims=int(head[6]), n_records=int(head[7]))
        claims, records = {}, []
        for line in fh:
            f = split_fields(line.rstrip("\n"))
            if f[0] == "C":
                claims[int(f[1])] = dict(
                    id=int(f[1]), topic=unesc(f[2]), proposition=unesc(f[3]),
                    falsifier=unesc(f[4]), scope=unesc(f[5]), lo=float(f[6]),
                    hi=float(f[7]), parent=int(f[8]),
                    status="probation", evidence_n=0)
            elif f[0] == "R":
                records.append(dict(op=OPS[int(f[1])], claim=int(f[2]),
                                    note=unesc(f[3]), v0=float(f[4]),
                                    v1=float(f[5]), aux=int(f[6])))
    # fold statuses (mirror of Epistemic::replay)
    for r in records:
        c = claims.get(r["claim"])
        if not c:
            continue
        op = r["op"]
        if op == "evidence" and c["status"] != "falsified":
            c["evidence_n"] += 1
        elif op == "graduate" and c["status"] == "probation" and c["evidence_n"] >= 1:
            c["status"] = "load-bearing"
        elif op == "falsify" and c["status"] != "falsified":
            c["status"] = "falsified"
        elif op == "scope-restrict":
            c["status"] = "superseded"
            n = claims.get(r["aux"])
            if n:
                n["evidence_n"] = c["evidence_n"]
                n["status"] = "load-bearing"
        elif op == "supersede":
            c["status"] = "superseded"
    return meta, claims, records


def main():
    corpora = sys.argv[1:] or [os.path.join(ROOT, "exam", "corpus_ur5e.usk"),
                               os.path.join(ROOT, "exam", "corpus_panda.usk")]
    doc = {"format": "usk-dossier", "version": 1, "corpora": []}
    for path in corpora:
        if not os.path.exists(path):
            continue
        meta, claims, records = parse_corpus(path)
        doc["corpora"].append({
            "file": os.path.relpath(path, ROOT),
            "stream_hash": f"{meta['hash']:016x}",
            "claims_hash": f"{meta['claims_hash']:016x}",
            "chain_prev": f"{meta['chain_prev']:016x}",
            "n_records": meta["n_records"],
            "claims": sorted(claims.values(), key=lambda c: c["id"]),
        })
    panel_path = os.path.join(ROOT, "exam", "panel_results.json")
    if os.path.exists(panel_path):
        with open(panel_path) as fh:
            panel = json.load(fh)
        ok = [m for m in panel["members"] if not m.get("crashed")]
        doc["panel"] = {"n": len(ok), "delta": panel["delta"],
                        "scope": panel.get("perturbation_scope"),
                        "replay": "USK_SEED=k USK_PANEL=1 python3.11 mujoco/usk_strawberry.py"}
    with open(os.path.join(ROOT, "exam", "DOSSIER.json"), "w") as fh:
        json.dump(doc, fh, indent=1)

    lines = ["# USK safety-case dossier", "",
             "Machine-generated from the hash-chained corpus; validate with "
             "`python3 tools/validate_dossier.py` (independent hash "
             "implementation, no USK imports).", ""]
    for co in doc["corpora"]:
        lines += [f"## {co['file']}",
                  f"stream hash `{co['stream_hash']}` — chain_prev "
                  f"`{co['chain_prev']}` — {co['n_records']} records", "",
                  "| id | topic | status | evidence | falsifier |",
                  "|---|---|---|---|---|"]
        for c in co["claims"]:
            lines.append(f"| {c['id']} | {c['topic']} | **{c['status']}** | "
                         f"{c['evidence_n']} | {c['falsifier'][:70]} |")
        lines.append("")
    if "panel" in doc:
        lines += [f"## Distribution certificates",
                  f"seed panel: N={doc['panel']['n']}, delta={doc['panel']['delta']}, "
                  f"scope: {doc['panel']['scope']}; see exam/PANEL_REPORT.md", ""]
    with open(os.path.join(ROOT, "exam", "DOSSIER.md"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"dossier: {sum(len(c['claims']) for c in doc['corpora'])} claims from "
          f"{len(doc['corpora'])} corpora -> exam/DOSSIER.json + DOSSIER.md")


if __name__ == "__main__":
    main()
