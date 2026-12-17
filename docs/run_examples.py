"""Run the Python code blocks of tutorial pages and write their outputs into the pages.

Each ``.. code-block:: python`` block of a page is run in order, in one namespace,
like the cells of a notebook. What a block prints (and the value of a trailing
expression, as an interactive session would show it) is written into a
``.. code-block:: none`` block following it, replacing any output already there.
Figures shown with ``plt.show()`` are saved to ``images/<page>_<n>.png`` and
added (or refreshed) as ``.. image::`` directives after the block's output.

Pages are run from a data directory, so tutorial downloads are cached between
runs. Set ``RINND_DOCS_DATA`` to choose it (default ``docs/_data``).

Usage::

    python run_examples.py how_to_use_rinnd.rst [more.rst ...]
"""
import argparse
import ast
import contextlib
import io
import os
import re
import sys
import time
from pathlib import Path

DOCS = Path(__file__).resolve().parent
IMAGES = DOCS / "images"
WIDTH = 88

CODE = re.compile(r"^\.\. code-block:: python\s*$")
OUTPUT = re.compile(r"^\.\. code-block:: none\s*$")
IMAGE = re.compile(r"^\.\. image:: images/(\S+)\s*$")


def block_end(lines, start):
    """Index just past the indented body of the directive at ``start``."""
    i = start + 1
    while i < len(lines) and (not lines[i].strip() or lines[i].startswith(" ")):
        i += 1
    while i > start + 1 and not lines[i - 1].strip():
        i -= 1
    return i


def body(lines, start, end):
    text = [line[4:] if line.startswith("    ") else line.strip() for line in lines[start + 1 : end]]
    while text and not text[0].strip():
        text.pop(0)
    return "\n".join(text)


def next_directive(lines, i):
    while i < len(lines) and not lines[i].strip():
        i += 1
    return i


def run_block(source, namespace, figures):
    tree = ast.parse(source)
    tail = None
    if tree.body and isinstance(tree.body[-1], ast.Expr):
        tail = ast.Expression(tree.body.pop().value)
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        exec(compile(tree, "<block>", "exec"), namespace)
        if tail is not None:
            value = eval(compile(tail, "<block>", "eval"), namespace)
            if value is not None:
                print(repr(value))
    return out.getvalue().rstrip("\n"), figures[:]


def run_page(path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    lines = path.read_text().split("\n")
    stem = path.stem
    namespace = {"__name__": "__main__"}
    figures = []
    counter = {"n": 0}

    def show(*args, **kwargs):
        counter["n"] += 1
        name = f"{stem}_{counter['n']}.png"
        plt.gcf().savefig(IMAGES / name, dpi=100, bbox_inches="tight")
        plt.close("all")
        figures.append(name)

    plt.show = show
    out_lines = []
    i = 0
    n_blocks = 0
    while i < len(lines):
        if not CODE.match(lines[i]):
            out_lines.append(lines[i])
            i += 1
            continue
        end = block_end(lines, i)
        source = body(lines, i, end)
        out_lines.extend(lines[i:end])
        n_blocks += 1
        figures.clear()
        started = time.perf_counter()
        output, shown = run_block(source, namespace, figures)
        print(f"  block {n_blocks}: {time.perf_counter() - started:.1f}s", file=sys.stderr)

        # drop the old output and images that follow this block
        j = end
        k = next_directive(lines, end)
        if k < len(lines) and OUTPUT.match(lines[k]):
            j = block_end(lines, k)
            k = next_directive(lines, j)
        while k < len(lines) and IMAGE.match(lines[k]):
            j = block_end(lines, k)
            k = next_directive(lines, j)
        if output:
            out_lines += ["", ".. code-block:: none", ""]
            out_lines += ["    " + line if line else "" for line in output.split("\n")]
        for name in shown:
            out_lines += ["", f".. image:: images/{name}", "   :width: 600", f"   :alt: {stem} figure"]
        i = j
    path.write_text("\n".join(out_lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("pages", nargs="+", type=Path)
    args = parser.parse_args()
    IMAGES.mkdir(exist_ok=True)
    data = Path(os.environ.get("RINND_DOCS_DATA", DOCS / "_data")).resolve()
    data.mkdir(parents=True, exist_ok=True)
    pages = [page.resolve() for page in args.pages]
    os.chdir(data)
    for page in pages:
        print(page.name, file=sys.stderr)
        run_page(page)


if __name__ == "__main__":
    main()
