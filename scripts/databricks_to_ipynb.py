"""
Turn Databricks "source" notebooks (.py with '# COMMAND ----------' between cells) into Jupyter .ipynb files.

  python scripts/databricks_to_ipynb.py notebooks/03e_lax_only_models.py   # one file
  python scripts/databricks_to_ipynb.py notebooks notebooks/appendix        # every .py in these folders

'# MAGIC %md' cells become markdown cells; everything else becomes a code cell.
The .ipynb has no outputs (they ran in Databricks). For saved outputs, see run_exports/*.html.
Needs: pip install nbformat
"""
import os
import sys

import nbformat

SEP = "# COMMAND ----------"


def convert(path):
    with open(path, encoding="utf-8") as f:
        text = f.read()
    lines = text.splitlines()
    if lines and lines[0].startswith("# Databricks notebook source"):
        lines = lines[1:]
    chunks, cur = [], []
    for ln in lines:
        if ln.strip() == SEP:
            chunks.append(cur)
            cur = []
        else:
            cur.append(ln)
    chunks.append(cur)

    nb = nbformat.v4.new_notebook()
    nb.metadata["language_info"] = {"name": "python"}
    for ch in chunks:
        while ch and not ch[0].strip():
            ch = ch[1:]
        while ch and not ch[-1].strip():
            ch = ch[:-1]
        if not ch:
            continue
        if ch[0].startswith("# MAGIC %md"):
            md = []
            for ln in ch:
                body = ln[len("# MAGIC"):] if ln.startswith("# MAGIC") else ln
                body = body[1:] if body.startswith(" ") else body
                md.append(body)
            md[0] = md[0].replace("%md", "", 1).lstrip()
            if not md[0]:
                md = md[1:]
            nb.cells.append(nbformat.v4.new_markdown_cell("\n".join(md)))
        else:
            nb.cells.append(nbformat.v4.new_code_cell("\n".join(ch)))
    out = os.path.splitext(path)[0] + ".ipynb"
    nbformat.write(nb, out)
    return out, len(nb.cells)


def main(args):
    files = []
    for a in args:
        if os.path.isdir(a):
            files += sorted(os.path.join(a, f) for f in os.listdir(a) if f.endswith(".py"))
        else:
            files.append(a)
    for f in files:
        out, n = convert(f)
        print(f"{f} -> {out} ({n} cells)")


if __name__ == "__main__":
    main(sys.argv[1:] or ["notebooks", "notebooks/appendix"])
