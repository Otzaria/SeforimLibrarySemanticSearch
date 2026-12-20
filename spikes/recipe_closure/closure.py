"""Measure, and optionally extract, the transitive closure of Rust items that some roots reach.

Line-based and meant for rustfmt-formatted files: a top-level item starts at column 0 (after its
attributes and doc comments) and ends at the next column-0 `}` / `};` / `];`, or at its own `;`.
Methods inside an `impl` block are items of their own, reached by name; an impl's header and
closing line come along with any method that is reached. `#[cfg(test)]` items and test modules are
skipped. Reachability is by identifier: an item is reached when a reached item's text names it.

usage: python closure.py <file.rs> <root> [<root> ...] [--extract out.rs]
"""

import re
import sys

ITEM = re.compile(r"^(pub(\([^)]*\))? )?(const fn|unsafe fn|fn|const|static|struct|enum|impl|type|trait|macro_rules!)\b")
METHOD = re.compile(r"^    (pub(\([^)]*\))? )?(const fn|fn|const|type) ([A-Za-z_][A-Za-z0-9_]*)")
IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
NAME = re.compile(r"^(?:pub(?:\([^)]*\))? )?(?:const fn|unsafe fn|fn|const|static|struct|enum|type|trait|macro_rules!)\s*([A-Za-z_][A-Za-z0-9_]*)")


def parse(path):
    lines = open(path, encoding="utf-8").read().split("\n")
    items, i, pending = [], 0, []
    while i < len(lines):
        line = lines[i]
        if line.startswith(("#[", "///")):
            pending.append(i)
            i += 1
            continue
        if re.match(r"^(pub(\([^)]*\))? )?mod \w+ \{", line) or re.match(r"^mod tests", line):
            j = i + 1
            while j < len(lines) and lines[j] != "}":
                j += 1
            i, pending = j + 1, []
            continue
        if ITEM.match(line):
            start = pending[0] if pending else i
            attrs = "\n".join(lines[j] for j in pending)
            stripped = re.sub(r'r#*"[^"]*"#*|"(?:[^"\\]|\\.)*"', '""', line)
            balance = sum(stripped.count(c) for c in "([{") - sum(stripped.count(c) for c in ")]}")
            if line.rstrip().endswith(";") and balance == 0:
                end = i
            else:
                j = i + 1
                while j < len(lines) and lines[j] not in ("}", "};", "];", ");", "});"):
                    j += 1
                end = j
            test = "cfg(test)" in attrs or "cfg(all(test" in attrs
            m = NAME.match(line)
            items.append({"start": start, "head": i, "end": end, "test": test,
                          "impl": bool(re.match(r"^impl\b|^impl<", line)),
                          "name": m.group(1) if m else None, "text": lines[start:end + 1]})
            i, pending = end + 1, []
            continue
        pending = []
        i += 1
    for it in items:
        if not it["impl"]:
            continue
        body, h = it["text"], it["head"] - it["start"]
        t = re.findall(r"impl(?:<[^>]*>)?\s+(?:[\w:<>, ']+\s+for\s+)?([A-Za-z_]\w*)", body[h])
        it["target"] = t[0] if t else None
        it["header"], it["footer"] = body[:h + 1], [body[-1]]
        it["is_trait_impl"] = " for " in body[h]
        methods, k, pend = [], h + 1, []
        while k < len(body) - 1:
            if body[k].startswith(("    #[", "    ///")):
                pend.append(k)
                k += 1
                continue
            m = METHOD.match(body[k])
            if m:
                s = pend[0] if pend else k
                attrs = "\n".join(body[x] for x in pend)
                e = k
                if not body[k].rstrip().endswith(";"):
                    e = k + 1
                    while e < len(body) - 1 and body[e] != "    }":
                        e += 1
                methods.append({"name": m.group(4), "text": body[s:e + 1],
                                "test": "cfg(test)" in attrs or "cfg(all(test" in attrs})
                k, pend = e + 1, []
                continue
            pend = []
            k += 1
        it["methods"] = methods
    return items, len(lines)


def code_lines(text):
    return sum(1 for l in text if l.strip() and not l.strip().startswith("//"))


def main():
    args = sys.argv[1:]
    extract = None
    if "--extract" in args:
        k = args.index("--extract")
        extract, args = args[k + 1], args[:k] + args[k + 2:]
    path, roots = args[0], args[1:]
    items, total = parse(path)
    defs = {}
    for it in items:
        if it["test"]:
            continue
        if it["impl"]:
            for m in it["methods"]:
                if not m["test"]:
                    defs.setdefault(m["name"], []).append((it, m))
        elif it["name"]:
            defs.setdefault(it["name"], []).append((it, None))
    reached, queue, used = set(), list(roots), {}

    def visit(text):
        # Code only: comments name things without using them. String literals stay, since
        # format strings name their arguments inline (`{B}`).
        code = "\n".join(l.split("//")[0] if not l.lstrip().startswith("r") else l for l in text)
        for tok in set(IDENT.findall(code)):
            if tok in defs and tok not in reached:
                queue.append(tok)

    while True:
        while queue:
            n = queue.pop()
            if n in reached or n not in defs:
                continue
            reached.add(n)
            for it, m in defs[n]:
                if m:
                    used.setdefault(id(it), set()).add(m["name"])
                    visit(it["header"])
                    visit(m["text"])
                else:
                    visit(it["text"])
        # Trait impls (Default, Display, From...) of reached types come along whole.
        grew = False
        for it in items:
            if it["impl"] and not it["test"] and it["is_trait_impl"] and it["target"] in reached and id(it) not in used:
                used[id(it)] = {m["name"] for m in it["methods"]}
                visit(it["header"])
                for m in it["methods"]:
                    visit(m["text"])
                grew = True
        if not grew and not queue:
            break
    out = []
    for it in items:
        if it["test"]:
            continue
        if it["impl"]:
            if id(it) in used:
                out += it["header"]
                for m in it["methods"]:
                    if m["name"] in used[id(it)] and not m["test"]:
                        out += m["text"]
                out += it["footer"] + [""]
        elif it["name"] in reached:
            out += it["text"] + [""]
    print(f"{path.split('/')[-1]}: roots={','.join(roots)} items={len(reached)} lines={len(out)} code_lines={code_lines(out)} file_lines={total}")
    if extract:
        open(extract, "w").write("\n".join(out))


main()
