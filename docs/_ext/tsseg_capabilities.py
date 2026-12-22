"""Capability tables of the tsseg detectors.

Sphinx extension providing the ``tsseg-capabilities`` directive of the
detector selection guide. Its argument names the table:

* ``cpd``: offline change point detectors;
* ``online``: online (streaming) detectors;
* ``sd``: state detectors.

What a detector accepts (channels, unsupervised or guided mode and the
constructor parameter that guides it, online memory, optional extra) is read
from its tags and constructor at build time, so the tables follow the code.
Display names, pages and time complexities come from the taxonomy
(``tsseg_taxonomy.METHODS``), the TSB-SEG pools from the README of the
benchmark. Deprecated detectors are left out and named under their table.

The build warns, hence fails under ``-W``, when a public detector is missing
from the taxonomy (it would appear in no table), when a detector listed as
deprecated is no longer public, or when a complexity cannot be rendered.
"""

from __future__ import annotations

import inspect

from sphinx.application import Sphinx
from sphinx.util import logging
from sphinx.util.docutils import SphinxDirective
from tsseg_taxonomy import (
    _CX_TOKEN,
    EXCLUDED,
    METHODS,
    TSB_SEG,
    TYPICAL,
    _extras_of,
    _tags,
)

logger = logging.getLogger(__name__)

# Public detectors deprecated in favour of others: not listed, only named.
# Empty since the 0.6.0 removals (HMMDetector, KCPDDetector, PatssDetector).
DEPRECATED: set[str] = set()

# Extended-scope pool of TSB-SEG (methods that cannot run on every series of
# the benchmark); the other detectors of ``TSB_SEG`` form its main pool.
TSB_SEG_EXTENDED = {"BOCD", "E-Agglo", "tGLAD", "TS-CP2", "Hidalgo"}

TABLES = {
    "cpd": "offline change point detectors",
    "online": "online detectors",
    "sd": "state detectors",
}


def complexity_tex(expr: str) -> str:
    """``"n_CP dn^2"`` -> ``O(n_{\\mathrm{CP}}\\,dn^{2})`` (LaTeX)."""
    tokens = _CX_TOKEN.findall(expr)
    if "".join(tokens) != expr:
        raise ValueError(f"cannot render the complexity {expr!r}")
    out = []
    for tok in tokens:
        if tok in ("n_CP", "n_S"):
            out.append(rf"n_{{\mathrm{{{tok[2:]}}}}}")
        elif tok == "log":
            out.append(r"\log ")
        elif tok.startswith("^"):
            out.append(f"^{{{tok[1:]}}}")
        elif tok == "l":
            out.append(r"\ell ")
        elif tok.isspace():
            out.append(r"\,")
        elif tok == "+":
            out.append(" + ")
        else:
            out.append(tok)
    # A space is a thin space, except where LaTeX already puts one
    tex = "".join(out).replace(r"\, + \,", " + ").replace(r"\log \,", r"\log ")
    return "O(" + tex + ")"


def _guided_by(cls, tags: dict) -> str:
    """Constructor parameters that take the number of change points or states."""
    if not tags["guided"]:
        return "no"
    from tsseg.algorithms.utils import SUPERVISION_PARAMS

    names = [
        name
        for name in inspect.signature(cls.__init__).parameters
        if name in SUPERVISION_PARAMS
    ]
    return ", ".join(f"``{name}``" for name in names) or "yes"


def _install(deps: list[str]) -> str:
    """``tsseg[extra,...]`` installing ``deps``, or ``core``."""
    from tsseg.algorithms._dependencies import EXTRAS

    extras = _extras_of(deps, EXTRAS)
    return f"``tsseg[{','.join(extras)}]``" if extras else "core"


def _channels(tags: dict) -> str:
    if tags["uni"] and tags["mv"]:
        return "uni, multi"
    return "uni" if tags["uni"] else "multi"


def _table_of(tags: dict) -> str:
    return "online" if tags["online"] else tags["task"]


def collect(
    docname: str, warn: bool = True
) -> tuple[dict[str, list[dict]], dict[str, list[str]]]:
    """Rows of every table, and the deprecated detectors each would hold.

    ``warn=False`` skips the consistency warnings (emitted once per page).
    """
    import tsseg.algorithms as algorithms

    public = set(algorithms.__all__)
    for name in sorted(DEPRECATED - public) if warn else ():
        logger.warning(
            "tsseg-capabilities: %s is listed as deprecated but is not public "
            "in tsseg.algorithms (docs/_ext/tsseg_capabilities.py)",
            name,
            location=(docname, None),
        )
    specs = {spec["cls"]: spec for spec in METHODS}
    rows = {key: [] for key in TABLES}
    deprecated = {key: [] for key in TABLES}
    for name in sorted(public - set(EXCLUDED)):
        cls = getattr(algorithms, name)
        tags = _tags(cls)
        table = _table_of(tags)
        if name in DEPRECATED:
            deprecated[table].append(name)
            continue
        spec = specs.get(name)
        if spec is None:
            if not warn:
                continue
            logger.warning(
                "tsseg-capabilities: %s is public but not in the taxonomy "
                "(docs/_ext/tsseg_taxonomy.py), so in no capability table",
                name,
                location=(docname, None),
            )
            continue
        cx = None
        if spec["cx"]:
            try:
                cx = complexity_tex(spec["cx"])
            except ValueError as err:
                if warn:
                    logger.warning(
                        "tsseg-capabilities: %s: %s",
                        name,
                        err,
                        location=(docname, None),
                    )
        bench = "–"
        if spec["name"] in TSB_SEG:
            bench = "extended" if spec["name"] in TSB_SEG_EXTENDED else "main"
        rows[table].append(
            {
                "name": spec["name"],
                "cls": name,
                "page": spec["page"],
                "channels": _channels(tags),
                "unsup": "yes" if tags["unsup"] else "no",
                "guided": _guided_by(cls, tags),
                "memory": cls.get_class_tag("online:memory", None) or "–",
                "install": _install(tags["deps"]),
                "time": (
                    f":math:`{cx}`" + (" [#typ]_" if spec["name"] in TYPICAL else "")
                    if cx
                    else "–"
                ),
                "bench": bench,
            }
        )
    for table in rows.values():
        table.sort(key=lambda row: row["name"].casefold())
    return rows, deprecated


def table_rst(table: str, rows: list[dict], deprecated: list[str]) -> str:
    """reStructuredText of one capability table."""
    if table == "online":
        header = ["Detector", "Class", "Channels", "Memory", "Install", "Time"]
        keys = ["channels", "memory", "install", "time"]
    else:
        header = ["Detector", "Class", "Channels", "Unsupervised", "Guided by"]
        header += ["Install", "Time", "TSB-SEG"]
        keys = ["channels", "unsup", "guided", "install", "time", "bench"]
    lines = [
        ".. list-table::",
        "   :header-rows: 1",
        "   :class: tsseg-capabilities",
        "",
        "   * - " + "\n     - ".join(header),
    ]
    for row in rows:
        cells = [f":doc:`{row['name']} </detectors/{row['page']}>`"]
        cells += [f"``{row['cls']}``"] + [row[key] for key in keys]
        lines.append("   * - " + "\n     - ".join(cells))
    if deprecated:
        names = ", ".join(f"``{name}``" for name in deprecated)
        lines += ["", f"Deprecated, so not listed: {names}."]
    if table != "online" and any("[#typ]_" in row["time"] for row in rows):
        lines += ["", ".. [#typ] Typical case; quadratic in *n* at worst."]
    return "\n".join(lines)


class CapabilitiesDirective(SphinxDirective):
    has_content = False
    required_arguments = 1  # cpd, online or sd

    def run(self):
        table = self.arguments[0]
        if table not in TABLES:
            raise self.error(
                f"tsseg-capabilities: unknown table {table!r}, "
                f"expected one of {', '.join(TABLES)}"
            )
        # The consistency checks concern every table: run them with the first
        rows, deprecated = collect(self.env.docname, warn=table == "cpd")
        return self.parse_text_to_nodes(
            table_rst(table, rows[table], deprecated[table])
        )


def setup(app: Sphinx):
    app.add_directive("tsseg-capabilities", CapabilitiesDirective)
    return {"version": "1.0", "parallel_read_safe": True, "parallel_write_safe": True}
