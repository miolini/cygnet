#!/usr/bin/env python3
r"""Strip Forth line (\ ...) and paren ( ... ) comments and collapse whitespace for compact deployment."""
import os
import re
import sys

def minify_forth(src: str) -> str:
    out_lines = []
    for line in src.splitlines():
        # Strip '\ ...' line comments
        m = re.search(r'(?:^|\s)\\(?:\s|$)', line)
        if m:
            line = line[:m.start()]
        out_lines.append(line)
    text = " ".join(out_lines)
    # Strip '( ... )' stack-effect comments (Forth syntax requires space after '(')
    text = re.sub(r'(?:^|\s)\(\s[^)]*\)', ' ', text)
    # Collapse all runs of whitespace to single spaces
    text = re.sub(r'\s+', ' ', text).strip()
    return text + "\n"

def main():
    if len(sys.argv) != 3:
        print("usage: minify_forth.py IN.fs OUT.fs", file=sys.stderr)
        sys.exit(2)
    with open(sys.argv[1], "r") as f:
        raw = f.read()
    mini = minify_forth(raw)
    os.makedirs(os.path.dirname(os.path.abspath(sys.argv[2])), exist_ok=True)
    with open(sys.argv[2], "w") as f:
        f.write(mini)
    print(f"Minified {sys.argv[1]}: {len(raw):,} B -> {len(mini):,} B ({100.0*(len(raw)-len(mini))/len(raw):.1f}% smaller)")

if __name__ == "__main__":
    main()
