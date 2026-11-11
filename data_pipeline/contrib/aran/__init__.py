"""Team source pinned from aran e8aed1654f84e2c830941634cc13a36ff3bfe52c.

The split module's torchvision import is delayed until main() so the pure
selection functions can run without model dependencies or data downloads.
The six reused selection/validation functions retain their original AST.
"""

