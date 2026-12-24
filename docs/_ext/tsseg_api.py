# SPDX-License-Identifier: AGPL-3.0-only
"""Sphinx extension behind the API reference (``docs/api``).

``.. tsseg-detectors:: <group>`` lists the public detectors of a group with the
first line of their docstring, each linked to its page. The build warns, hence
fails in CI, when a public class or function of ``MODULES`` has no entry in the
documentation. Properties already listed in the "Attributes" section of their
class are not described twice.
"""

from __future__ import annotations

import importlib
import inspect
import re

from docutils.statemachine import StringList
from sphinx.ext.autosummary import Autosummary
from sphinx.util import logging

logger = logging.getLogger(__name__)

MODULES = (
    "tsseg",
    "tsseg.algorithms",
    "tsseg.algorithms.base",
    "tsseg.algorithms.base_online",
    "tsseg.algorithms.param_schema",
    "tsseg.algorithms.utils",
    "tsseg.data.datasets",
    "tsseg.data.synthetic",
    "tsseg.metrics",
    "tsseg.plotting",
    "tsseg.testing",
)

GROUPS = ("change_point_detection", "state_detection", "online")


def _group(cls) -> str:
    if cls.get_class_tag("capability:online"):
        return "online"
    return cls.get_class_tag("detector_type")


class DetectorsDirective(Autosummary):
    """``.. tsseg-detectors:: <group>``, one of :data:`GROUPS`."""

    required_arguments = 1
    has_content = False
    option_spec = {}

    def run(self):
        import tsseg.algorithms as algorithms

        group = self.arguments[0]
        if group not in GROUPS:
            raise self.error(f"unknown group {group!r}: {GROUPS}")
        names = [
            f"~tsseg.algorithms.{name}"
            for name in sorted(algorithms.__all__, key=str.casefold)
            if _group(getattr(algorithms, name)) == group
        ]
        self.options["nosignatures"] = True
        self.content = StringList(names, source=self.get_source_info()[0])
        return super().run()


def public_names(module_name: str) -> list[str]:
    """``__all__``, or the public functions and classes the module defines."""
    module = importlib.import_module(module_name)
    if hasattr(module, "__all__"):
        return list(module.__all__)
    return [
        name
        for name, obj in vars(module).items()
        if not name.startswith("_")
        and (inspect.isclass(obj) or inspect.isfunction(obj))
        and obj.__module__ == module_name
    ]


def check_entries(app, env) -> None:
    """Warn about the public names without an entry."""
    documented = env.get_domain("py").objects
    for module_name in MODULES:
        module = importlib.import_module(module_name)
        for name in public_names(module_name):
            origin = getattr(getattr(module, name), "__module__", module_name)
            if not {f"{module_name}.{name}", f"{origin}.{name}"} & documented.keys():
                logger.warning(
                    "tsseg-api: %s.%s is public but has no entry in the "
                    "documentation (docs/api, docs/detectors)",
                    module_name,
                    name,
                )


def skip_listed_property(app, what, name, obj, skip, options):
    """Skip a property that the docstring of its class lists already."""
    if not isinstance(obj, property):
        return None
    module = importlib.import_module(obj.fget.__module__)
    owner = getattr(module, obj.fget.__qualname__.split(".")[0], None)
    listed = re.search(rf"^\s*{re.escape(name)} :", owner.__doc__ or "", re.MULTILINE)
    return True if listed else None


def setup(app):
    app.add_directive("tsseg-detectors", DetectorsDirective)
    app.connect("autodoc-skip-member", skip_listed_property)
    app.connect("env-check-consistency", check_entries)
    return {"version": "1.0", "parallel_read_safe": True, "parallel_write_safe": True}
