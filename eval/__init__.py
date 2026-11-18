"""Evaluation line (protocol §5, §6, §8, §11).

This file makes `eval/` a package, so every eval module is imported as `eval.<name>` and never
clashes with `prep/common.py`. Every script and test puts the repo root on sys.path and then does
`from eval import common as C` (the convention is in eval/INTERFACES.md). A bare `import common`
is not allowed anywhere in eval/ or analysis/.

`eval/vartrack.py` belongs to the earlier KV-sharing plan and is not part of this package's API.
"""
