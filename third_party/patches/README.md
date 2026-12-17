# Pinned dependencies and local patches

SAM uses our public fork of SAM 3.1; LingBot uses its official repository.
`../dependencies.json` records
their exact base commits and ordered patches. Run from the repository root:

```bash
python3 scripts/setup_third_party.py
python3 scripts/setup_third_party.py --check
```

The setup command initializes missing submodules, applies patches, and verifies
the resulting tracked source tree. It can be rerun. Unexpected commits, staged
changes, or conflicting local edits cause it to stop rather than overwrite work.
The verification command does not change the checkout (temporary Git objects may
be created while computing the expected tree).

## SAM3

Pinned: [weikaih04/sam3_for_wildtrack3d](https://github.com/weikaih04/sam3_for_wildtrack3d) at `311fe7ed4c74156a2ab81504422564b548886fb3`. It is
official SAM 3.1 (`20dba30a35a497606b06cf241f5b5605ea10e77e`) with the tracker training package under `training/` and
the integration changes already applied, so no patch is applied at setup. The files under `sam3/` here are kept as a
record of what the integration changed.
