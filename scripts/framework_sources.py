"""Resolve Python source symbols without importing or executing framework code."""
import argparse
import ast
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import difflib
from functools import cache
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
from urllib.request import Request, urlopen

PINS = Path("docs/sources.json")
LOCK = Path("docs/source-symbols.json")
ROOTS = {"ascend": "vllm_ascend", "vllm": "vllm", "sglang": "python/sglang/srt"}
PAIR = ".github/vllm-main-verified.commit"


def digest(data):
    return sha256(data).hexdigest()


@cache
def symbols(data):
    # Keep duplicate definitions ambiguous, e.g. conditional builds with two forward methods.
    result = {}
    def visit(node, prefix=""):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                name = prefix + child.name
                start = min([child.lineno, *(d.lineno for d in child.decorator_list)])
                result.setdefault(name, []).append((start, child.end_lineno))
                visit(child, name + ".")
            else:
                visit(child, prefix)
    visit(ast.parse(data))
    return result


def resolve(data, symbol, focus=None):
    lines = data.split(b"\n")
    bounds = []
    for name in symbol.split(".."):
        options = symbols(data).get(name, [])
        if len(options) != 1:
            raise ValueError(f"{name} resolves to {len(options)} definitions")
        bounds.append(options[0])
    start, end = bounds[0][0], bounds[-1][1]
    if not 1 <= start <= end:
        raise ValueError(f"Invalid range for {symbol}")
    fingerprint = digest(b"\n".join(lines[start-1:end]))
    if focus:
        if len(focus) != 2 or any(type(i) is not int for i in focus):
            raise ValueError("focus requires two integer offsets")
        lo, hi = [start + offset for offset in focus]
        if not start <= lo <= hi <= end:
            raise ValueError(f"{symbol} lost the selected branch")
        start, end = lo, hi
    return {"lines": [start, end], "sha256": fingerprint}



def request(url):
    with urlopen(Request(url, headers={"User-Agent": "InsideLLM-source-check"}), timeout=40) as response:
        return response.read()


def repo(pin):
    return pin["url"].removeprefix("https://github.com/")


def fetch(backend, pin, rev, path):
    if not re.fullmatch(r"[0-9a-f]{40}", rev) or ".." in path or not re.fullmatch(r"[\w.][\w./-]*", path):
        raise ValueError(f"Invalid revision or path: {rev} {path}")
    target = Path(".cache/frameworks") / backend / rev / path
    if not target.exists():
        data = request(f"https://raw.githubusercontent.com/{repo(pin)}/{rev}/{path}")
        target.parent.mkdir(exist_ok=True, parents=True)
        target.write_bytes(data)
    return target.read_bytes()


def candidate(pin):
    url = "https://api.github.com/repos/" + repo(pin)
    if "pull" in pin:
        pr = json.loads(request(f"{url}/pulls/{pin['pull']}"))
        print(f"PR #{pin['pull']} {pr['state']}, merged={pr['merged']}")
        return pr["head"]["sha"]
    return json.loads(request(url + "/commits/main"))["sha"]


def relocate(old, new, start, end):
    """Only carry a hand-selected snippet across revisions when its text is unique."""
    before, after = old.split(b"\n"), new.split(b"\n")
    if not 1 <= start <= end <= len(before):
        raise ValueError("old range out of bounds")
    if old == new:
        return start, end
    snippet = before[start-1:end]
    matches = [i for i, line in enumerate(after) if line == snippet[0] and after[i:i+len(snippet)] == snippet]
    if len(matches) != 1:
        raise ValueError("snippet changed or ambiguous")
    return matches[0]+1, matches[0]+len(snippet)


def inspect_symbol(old, new, item):
    symbol = item["symbol"]
    focus = item.get("focus")
    current = resolve(old, symbol, focus)
    if any(item.get(k) != v for k, v in current.items()):
        raise ValueError("stale symbol digest or range")
    updated = resolve(new, symbol)
    changed = updated["sha256"] != current["sha256"]
    if focus and changed:
        # Do not carry offsets into modified functions without checking the actual snippet.
        lo, hi = relocate(old, new, *current["lines"])
        start = updated["lines"][0]
        focus = [lo-start, hi-start]
    if focus:
        updated = {**resolve(new, symbol, focus), "focus": focus}
    status = "changed" if changed else "moved" if current["lines"] != updated["lines"] else "same"
    return status, {**item, **updated}


def check(backend, args, metadata, lock):
    pin = metadata["sources"][backend]
    index = lock[backend]
    rev = pin["revision"]
    if index["revision"] != rev:
        raise ValueError(f"{backend}: revision mismatch")
    new_rev = rev if args.action == "check" else args.revision or candidate(pin)
    print(f"{backend}  {rev} → {new_rev}", flush=True)
    root = ROOTS[backend] + "/"
    remap = dict(args.remap)
    files = {root + item["file"] for item in index["symbols"].values()}
    new_files = {root + remap.get(key, item)["file"] for key, item in index["symbols"].items()}
    for key, item in remap.items():
        if set(item) - {"symbol", "file", "focus"} or not re.fullmatch(r"[A-Za-z0-9_/]+\.py", item["file"]):
            raise ValueError(f"invalid replacement for {key}")
        if not key.startswith("doc:"):
            new_files.add(root + item["file"])
    if backend == "ascend":
        files.add(PAIR)
        new_files.add(PAIR)
    docs = {}
    prefix = pin["url"] + "/blob/" + rev + "/"
    pattern = re.compile(re.escape(prefix) + r"([\w./-]+\.py)(?:#L(\d+)(?:-L(\d+))?)?")
    for doc in [Path("README.md"), *Path("docs").glob("*.md")]:
        text = doc.read_text(encoding="utf-8")
        if prefix in text:
            docs[doc] = text
            for match in pattern.finditer(text):
                files.add(match[1])
                override = remap.get("doc:" + match[0][len(prefix):])
                new_files.add(override["file"] if override else match[1])
    errors = []
    data = {}

    def load(path):
        try:
            old = fetch(backend, pin, rev, path) if path in files else None
            if old is not None and path != PAIR and digest(old) != pin["sha256"].get(path):
                raise ValueError("locked file digest mismatch")
            new = fetch(backend, pin, new_rev, path) if path in new_files else None
            return old, new
        except (OSError, ValueError) as error:
            errors.append(f"{path}: {error}")

    with ThreadPoolExecutor(max_workers=6) as pool:
        paths = sorted(files | new_files)
        for path, pair in zip(paths, pool.map(load, paths)):
            if pair:
                data[path] = pair
    stats = Counter()
    for key in remap:
        if not key.startswith("doc:"):
            index["symbols"].setdefault(key, None)
    for key, item in index["symbols"].items():
        path = root + remap.get(key, item)["file"]
        if path not in data:
            errors.append(f"{key}: missing file {path}")
            continue
        old, new = data[path]
        try:
            if key in remap:
                rule = remap.pop(key)
                status = "changed"
                updated = {**rule, **resolve(new, rule["symbol"], rule.get("focus"))}
            else:
                status, updated = inspect_symbol(old, new, item)
            stats[status] += 1
            if status != "same":
                a, b = updated["lines"]
                print(f"  {status}  {key}  {pin['url']}/blob/{new_rev}/{path}#L{a}-L{b}")
            if status == "changed" and args.patch and item and old and item["file"] == updated["file"]:
                lo, hi = item["lines"]
                print("\n".join(difflib.unified_diff(
                    old.decode().splitlines()[lo-1:hi], new.decode().splitlines()[a-1:b],
                    fromfile=key, tofile=key, lineterm="")))
            index["symbols"][key] = updated
        except (ValueError, SyntaxError) as error:
            errors.append(f"{path} {key}: {error}")

    used = set()

    def rewrite(match):
        path, lo, hi = match.groups()
        if path not in data:
            return match[0]
        key = "doc:" + match[0][len(prefix):]
        base = pin["url"] + "/blob/" + new_rev + "/"
        if key in remap:
            rule = remap[key]
            start, end = resolve(data[rule["file"]][1], rule["symbol"], rule.get("focus"))["lines"]
            used.add(key)
            return base + rule["file"] + f"#L{start}-L{end}"
        href = base + path
        if not lo:
            return href
        try:
            start, end = relocate(*data[path], int(lo), int(hi or lo))
            return href + f"#L{start}" + (f"-L{end}" if hi else "")
        except ValueError as error:
            errors.append(f"documentation {match[0]}: {error}")
            return match[0]

    rewrites = {doc: pattern.sub(rewrite, text) for doc, text in docs.items()}
    errors.extend("unused remap " + key for key in remap.keys() - used)
    if backend == "ascend" and PAIR in data:
        old, new = [x.decode().strip() for x in data[PAIR]]
        if pin["verifiedVllm"] != old or not re.fullmatch("[0-9a-f]{40}", new):
            errors.append("invalid upstream vLLM compatibility reference")
        if old != new:
            stats["dependency"] += 1
            print(f"  upstream vLLM reference changed: {old} → {new}")
    print(f"  {len(files)} files, {stats['same']} unchanged, {stats['moved']} relocated, "
          f"{stats['changed']} changed, {len(errors)} unresolved")
    for error in errors:
        print("  !", error)
    if errors:
        return False
    needs_review = stats["changed"] or stats["dependency"] or used
    if args.action == "update" and not args.dry_run:
        if "pull" in pin and new_rev != rev and new_rev != candidate(pin):
            raise ValueError("SGLang revision must match the tracked PR head")
        if needs_review and not args.reviewed:
            print("Review the changes before applying with --reviewed.")
            return False
        if backend == "ascend":
            pin["verifiedVllm"] = data[PAIR][1].decode().strip()
        pin["revision"] = index["revision"] = new_rev
        pin["sha256"] = {path: digest(data[path][1]) for path in sorted(new_files) if path != PAIR}
        rewrites[LOCK] = json.dumps(lock, ensure_ascii=False, indent=2) + "\n"
        rewrites[PINS] = json.dumps(metadata, ensure_ascii=False, indent=2) + "\n"
        for file, text in rewrites.items():
            if text != file.read_text(encoding="utf-8"):
                temp = file.with_suffix(file.suffix + ".tmp")
                temp.write_text(text, encoding="utf-8")
                temp.replace(file)
        print("Updated source locks and documentation. Run pnpm check.")
    return True


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=["check", "diff", "update"])
    cli.add_argument("backend", nargs="?", choices=list(ROOTS))
    cli.add_argument("--revision", help="exact candidate commit (40 hex characters)")
    cli.add_argument("--dry-run", action="store_true")
    cli.add_argument("--remap", type=Path, help="JSON with reviewed file/symbol replacements")
    cli.add_argument("--reviewed", action="store_true")
    cli.add_argument("--patch", action="store_true")
    args = cli.parse_args()
    if args.revision and (not args.backend or args.action == "check"):
        cli.error("--revision needs one diff/update backend")
    if args.action == "update" and (not args.backend or not (args.dry_run or args.revision)):
        cli.error("update requires one backend and either --dry-run or --revision SHA")
    if args.remap and not args.revision:
        cli.error("--remap requires an explicit candidate revision")
    args.remap = json.loads(args.remap.read_text(encoding="utf-8")) if args.remap else {}
    metadata = json.loads(PINS.read_text(encoding="utf-8"))
    lock = json.loads(LOCK.read_text(encoding="utf-8"))
    ok = True
    for backend in [args.backend] if args.backend else ROOTS:
        try:
            ok &= check(backend, args, metadata, lock)
        except (ValueError, OSError, SyntaxError, KeyError, TypeError) as error:
            print(f"{backend}: {error}", file=sys.stderr)
            ok = False
    pair = metadata["sources"]["ascend"]["verifiedVllm"]
    if pair != metadata["sources"]["vllm"]["revision"]:
        print(f"Ascend upstream verified vLLM {pair} differs from selected vLLM. Pair unverified.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
