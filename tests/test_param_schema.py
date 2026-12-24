# SPDX-License-Identifier: AGPL-3.0-only
"""Tests for the declarative parameter constraint system.

Covers:
  * Individual constraint classes (Interval, StrOptions, Options, etc.)
  * Cross-parameter constraints (MutuallyExclusive, DependsOn, etc.)
  * Data-dependent constraints (DataDependent)
  * Schema resolution via MRO
  * validate_params() on real detector instances
  * get_ui_hints() output structure
  * Consistency: schema keys match __init__ parameters
"""

from __future__ import annotations

import importlib
import inspect

import numpy as np
import pytest

from tsseg.algorithms import param_schema as _ps_mod
from tsseg.algorithms.base import BaseSegmenter

Closed = _ps_mod.Closed
ConditionalRequired = _ps_mod.ConditionalRequired
DataDependent = _ps_mod.DataDependent
DependsOn = _ps_mod.DependsOn
HasType = _ps_mod.HasType
Interval = _ps_mod.Interval
MutuallyExclusive = _ps_mod.MutuallyExclusive
Options = _ps_mod.Options
ParamDef = _ps_mod.ParamDef
StrOptions = _ps_mod.StrOptions
get_parameter_schema = _ps_mod.get_parameter_schema
get_ui_hints = _ps_mod.get_ui_hints
validate_params = _ps_mod.validate_params
CROSS_CONSTRAINTS_KEY = _ps_mod.CROSS_CONSTRAINTS_KEY


def _can_import(module_name: str) -> bool:
    """Return True if *module_name* can be imported."""
    try:
        __import__(module_name)
        return True
    except ImportError:
        return False


def _load_detector(subpkg: str, filename: str, classname: str):
    """Return *classname* from ``tsseg.algorithms.<subpkg>.<filename>``.

    Every detector module imports without its optional dependencies, so the
    regular import system is enough. Loading modules by file path used to
    register a bare ``tsseg.algorithms`` package in ``sys.modules`` (its
    ``__init__.py`` never ran): test files collected after this one then
    found no ``__all__`` and no detector in it.
    """
    module = importlib.import_module(f"tsseg.algorithms.{subpkg}.{filename}")
    return getattr(module, classname)


def _exported_detector_names() -> list[str]:
    """Names of the detector classes of ``tsseg.algorithms.__all__``."""
    import tsseg.algorithms as algorithms

    names = []
    for name in algorithms.__all__:
        obj = getattr(algorithms, name)
        if isinstance(obj, type) and issubclass(obj, BaseSegmenter):
            names.append(name)
    return names


# Eagerly load the three core detectors that have no heavy deps.
BinSegDetector = _load_detector("binseg", "detector", "BinSegDetector")
PeltDetector = _load_detector("pelt", "detector", "PeltDetector")
BOCDDetector = _load_detector("bocd", "detector", "BOCDDetector")

# Wave-2 detectors (no heavy deps either).
AmocDetector = _load_detector("amoc", "detector", "AmocDetector")
AutoPlaitDetector = _load_detector("autoplait", "detector", "AutoPlaitDetector")
BottomUpDetector = _load_detector("bottomup", "detector", "BottomUpDetector")
ClaspDetector = _load_detector("clap", "clasp_detector", "ClaspDetector")
DynpDetector = _load_detector("dynp", "detector", "DynpDetector")
EspressoDetector = _load_detector("espresso", "detector", "EspressoDetector")
GreedyGaussianDetector = _load_detector("ggs", "detector", "GreedyGaussianDetector")

# Wave-3 detectors (no heavy deps: igts, random, window).
InformationGainDetector = _load_detector("igts", "detector", "InformationGainDetector")
RandomDetector = _load_detector("random", "detector", "RandomDetector")
WindowDetector = _load_detector("window", "detector", "WindowDetector")

# ======================================================================
# Unit tests — Interval
# ======================================================================


class TestInterval:
    def test_closed_both(self):
        c = Interval(int, 1, 10, Closed.BOTH)
        assert c.validate(1, "x") is None
        assert c.validate(10, "x") is None
        assert c.validate(5, "x") is None
        assert c.validate(0, "x") is not None
        assert c.validate(11, "x") is not None

    def test_closed_neither(self):
        c = Interval(float, 0, 1, Closed.NEITHER)
        assert c.validate(0.5, "x") is None
        assert c.validate(0, "x") is not None  # > 0 required
        assert c.validate(1, "x") is not None  # < 1 required

    def test_closed_left(self):
        c = Interval(int, 0, None, Closed.LEFT)
        assert c.validate(0, "x") is None
        assert c.validate(999, "x") is None
        assert c.validate(-1, "x") is not None

    def test_closed_right(self):
        c = Interval(int, None, 100, Closed.RIGHT)
        assert c.validate(-999, "x") is None
        assert c.validate(100, "x") is None
        assert c.validate(101, "x") is not None

    def test_unbounded(self):
        c = Interval(float, None, None)
        assert c.validate(-1e18, "x") is None
        assert c.validate(1e18, "x") is None

    @pytest.mark.parametrize("value", ["3", [3], 3 + 0j])
    def test_value_without_an_order_is_rejected(self, value):
        message = Interval(float, 0, None, Closed.LEFT).validate(value, "rate")
        assert message == f"rate must be numeric, got {type(value).__name__}"

    def test_none_passthrough(self):
        c = Interval(int, 1, 10, Closed.BOTH)
        assert c.validate(None, "x") is None  # None handled by Options

    def test_type_check_int(self):
        c = Interval(int, 1, 10, Closed.BOTH)
        assert c.validate(3.5, "x") is not None  # must be int

    @pytest.mark.parametrize("nan", [float("nan"), np.float64("nan")])
    def test_nan_is_rejected(self, nan):
        for c in (
            Interval(float, 0, None, Closed.NEITHER),
            Interval(float, None, None, Closed.NEITHER),
        ):
            assert c.validate(nan, "x") == "x must not be NaN"
            assert c.validate(float("inf"), "x") is None

    def test_str_representation(self):
        c = Interval(int, 1, 10, Closed.BOTH)
        assert str(c) == "[1, 10]"
        c2 = Interval(float, 0, 1, Closed.NEITHER)
        assert str(c2) == "(0, 1)"


# ======================================================================
# Unit tests — StrOptions
# ======================================================================


class TestStrOptions:
    def test_valid(self):
        c = StrOptions({"l1", "l2", "rbf"})
        assert c.validate("l2", "x") is None

    def test_invalid(self):
        c = StrOptions({"l1", "l2"})
        assert c.validate("rbf", "x") is not None

    def test_none_passthrough(self):
        c = StrOptions({"a", "b"})
        assert c.validate(None, "x") is None


# ======================================================================
# Unit tests — Options
# ======================================================================


class TestOptions:
    def test_none_sentinel(self):
        c = Options(int, {None})
        assert c.validate(None, "x") is None
        assert c.validate(5, "x") is None
        assert c.validate("foo", "x") is not None

    def test_multi_type(self):
        c = Options((str, int), set())
        assert c.validate("foo", "x") is None
        assert c.validate(5, "x") is None
        assert c.validate(3.14, "x") is not None


# ======================================================================
# Unit tests — HasType
# ======================================================================


class TestHasType:
    def test_valid(self):
        c = HasType((dict,))
        assert c.validate({"a": 1}, "x") is None
        assert c.validate(None, "x") is None  # None passthrough

    def test_invalid(self):
        c = HasType((dict,))
        assert c.validate([1, 2], "x") is not None


# ======================================================================
# Unit tests — MutuallyExclusive
# ======================================================================


class TestMutuallyExclusive:
    def test_one_set(self):
        c = MutuallyExclusive(["a", "b", "c"], required_count=1)
        assert c.validate({"a": 5, "b": None, "c": None}) is None

    def test_none_set(self):
        c = MutuallyExclusive(["a", "b", "c"], required_count=1)
        assert c.validate({"a": None, "b": None, "c": None}) is not None

    def test_two_set(self):
        c = MutuallyExclusive(["a", "b"], optional=True)
        assert c.validate({"a": None, "b": None}) is None
        assert c.validate({"a": 1, "b": None}) is None
        assert "At most 1" in c.validate({"a": 1, "b": 2})
        c = MutuallyExclusive(["a", "b"], required_count=1)
        assert c.validate({"a": 1, "b": 2}) is not None


# ======================================================================
# Unit tests — DependsOn
# ======================================================================


class TestDependsOn:
    def test_satisfied(self):
        c = DependsOn("stride <= window_size", "stride must be <= window_size")
        assert c.validate({"stride": 1, "window_size": 10}) is None

    def test_violated(self):
        c = DependsOn("stride <= window_size", "stride must be <= window_size")
        assert c.validate({"stride": 20, "window_size": 10}) is not None


# ======================================================================
# Unit tests — ConditionalRequired
# ======================================================================


class TestConditionalRequired:
    def test_condition_met_param_present(self):
        c = ConditionalRequired("n_change_points", "semi_supervised == True")
        assert c.validate({"semi_supervised": True, "n_change_points": 3}) is None

    def test_condition_met_param_missing(self):
        c = ConditionalRequired("n_change_points", "semi_supervised == True")
        assert (
            c.validate({"semi_supervised": True, "n_change_points": None}) is not None
        )

    def test_condition_not_met(self):
        c = ConditionalRequired("n_change_points", "semi_supervised == True")
        assert c.validate({"semi_supervised": False, "n_change_points": None}) is None


# ======================================================================
# Unit tests — DataDependent
# ======================================================================


class TestDataDependent:
    def test_no_ctx(self):
        c = DataDependent("window_size < n_samples")
        assert c.validate({"window_size": 100}, data_ctx=None) is None

    def test_satisfied(self):
        c = DataDependent("window_size < n_samples")
        assert c.validate({"window_size": 100}, data_ctx={"n_samples": 200}) is None

    def test_violated(self):
        c = DataDependent("window_size < n_samples", "window_size too large")
        err = c.validate({"window_size": 300}, data_ctx={"n_samples": 200})
        assert err is not None
        assert "window_size too large" in err

    def test_resolve_bound_simple(self):
        c = DataDependent("window_size < n_samples")
        assert c.resolve_bound("window_size", {"n_samples": 500}) == 499

    def test_resolve_bound_offset(self):
        c = DataDependent("n_cps < n_samples - 1")
        assert c.resolve_bound("n_cps", {"n_samples": 100}) == 98

    @pytest.mark.parametrize("comparison", ["<", "<="])
    @pytest.mark.parametrize(
        "size", ["n_samples", "n_samples - 3", "n_samples / 7", "n_samples // 7"]
    )
    @pytest.mark.parametrize("value", ["w", "w * 3"])
    def test_resolved_bound_is_the_largest_valid_integer(self, value, comparison, size):
        c = DataDependent(f"{value} {comparison} {size}")
        for n_samples in range(98, 120):
            ctx = {"n_samples": n_samples}
            bound = c.resolve_bound("w", ctx)
            assert c.validate({"w": bound}, ctx) is None
            assert c.validate({"w": bound + 1}, ctx) is not None

    def test_resolve_bound_division(self):
        c = DataDependent("n_segments <= n_samples // window_size")
        # This pattern doesn't match param "n_segments" directly (window_size isn't in data)
        # so it returns None
        assert c.resolve_bound("n_segments", {"n_samples": 100}) is None

    @pytest.mark.parametrize(
        ("expr", "largest"),
        [
            ("w <= n_samples", 100),
            ("w <= n_samples - 3", 97),
            ("w <= n_samples // 3", 33),
            ("w * 3 <= n_samples", 33),
            ("w * 3 <= n_samples - 2", 32),
        ],
    )
    def test_resolved_bound_is_the_largest_valid_value(self, expr, largest):
        c = DataDependent(expr)
        ctx = {"n_samples": 100}
        assert c.resolve_bound("w", ctx) == largest
        assert c.validate({"w": largest}, ctx) is None
        assert c.validate({"w": largest + 1}, ctx) is not None
        # No bound for another parameter, nor without the length of the data.
        assert c.resolve_bound("width", ctx) is None
        assert c.resolve_bound("w", {"n_channels": 2}) is None


@pytest.mark.parametrize(
    "check",
    [
        lambda: DependsOn("w * 2 <= size").validate({"w": 5}),
        lambda: ConditionalRequired("w", "mode == 'guided'").validate({"w": None}),
        lambda: DataDependent("w < n_samples").validate({"w": 5}, {"n_channels": 1}),
        lambda: DataDependent("w < n_samples").validate({"w": None}, {"n_samples": 9}),
    ],
    ids=["depends-on", "conditional", "unknown-length", "none-value"],
)
def test_expression_that_cannot_be_evaluated_is_skipped(check):
    """A stream has no length: the constraints on ``n_samples`` do not apply."""
    assert check() is None


# ======================================================================
# Unit tests — ParamDef
# ======================================================================


class TestParamDef:
    def test_nullable_none(self):
        p = ParamDef(constraint=Interval(int, 1, 10, Closed.BOTH), nullable=True)
        assert p.validate(None, "x") is None

    def test_non_nullable_none(self):
        p = ParamDef(constraint=Interval(int, 1, 10, Closed.BOTH), nullable=False)
        assert p.validate(None, "x") is not None

    def test_options_sentinel_none(self):
        p = ParamDef(constraint=Options(int, {None}))
        assert p.validate(None, "x") is None

    def test_no_constraint(self):
        p = ParamDef(description="anything goes")
        assert p.validate(42, "x") is None
        assert p.validate("foo", "x") is None

    def test_or_semantics_list(self):
        p = ParamDef(
            constraint=[
                StrOptions({"suss", "fft", "acf"}),
                Interval(int, 4, None, Closed.LEFT),
            ]
        )
        assert p.validate("suss", "x") is None
        assert p.validate(10, "x") is None
        assert p.validate(2, "x") is not None  # too small int, not a valid string
        assert p.validate(3.5, "x") is not None


# ======================================================================
# Schema resolution
# ======================================================================


class TestSchemaResolution:
    """Verify that schema keys are a subset of __init__ parameter names."""

    def test_empty_schema(self):
        schema = get_parameter_schema(BaseSegmenter)
        assert schema == {} or all(k == CROSS_CONSTRAINTS_KEY for k in schema)

    def test_binseg_schema(self):
        schema = get_parameter_schema(BinSegDetector)
        assert "n_cps" in schema
        assert "model" in schema
        assert "min_size" in schema
        assert CROSS_CONSTRAINTS_KEY in schema

    def test_pelt_schema(self):
        schema = get_parameter_schema(PeltDetector)
        assert "model" in schema
        assert "penalty" in schema

    def test_bocd_schema(self):
        schema = get_parameter_schema(BOCDDetector)
        assert "hazard_lambda" in schema
        assert "kappa" in schema

    def test_clap_schema(self):
        ClapDetector = _load_detector("clap", "clap_detector", "ClapDetector")
        schema = get_parameter_schema(ClapDetector)
        assert "window_size" in schema
        assert "classifier" in schema

    @pytest.mark.skipif(not _can_import("torch"), reason="torch not installed")
    def test_tire_schema(self):
        TireDetector = _load_detector("tire", "detector", "TireDetector")
        schema = get_parameter_schema(TireDetector)
        assert "window_size" in schema
        assert "stride" in schema
        assert CROSS_CONSTRAINTS_KEY in schema

    @pytest.mark.skipif(not _can_import("torch"), reason="torch not installed")
    def test_e2usd_schema(self):
        E2USDDetector = _load_detector("e2usd", "detector", "E2USDDetector")
        schema = get_parameter_schema(E2USDDetector)
        assert "window_size" in schema
        assert "step" in schema

    def test_ticc_schema(self):
        TiccDetector = _load_detector("ticc", "detector", "TiccDetector")
        schema = get_parameter_schema(TiccDetector)
        assert "window_size" in schema
        assert "n_states" in schema

    @pytest.mark.skipif(not _can_import("stumpy"), reason="stumpy not installed")
    def test_fluss_schema(self):
        FLUSSDetector = _load_detector("fluss", "detector", "FLUSSDetector")
        schema = get_parameter_schema(FLUSSDetector)
        assert "window_size" in schema
        assert "n_segments" in schema

    # --- Wave 2 ---

    def test_amoc_schema(self):
        schema = get_parameter_schema(AmocDetector)
        assert "min_size" in schema
        assert CROSS_CONSTRAINTS_KEY in schema

    def test_autoplait_schema(self):
        schema = get_parameter_schema(AutoPlaitDetector)
        assert "n_cps" in schema

    def test_bottomup_schema(self):
        schema = get_parameter_schema(BottomUpDetector)
        assert "n_cps" in schema
        assert "model" in schema
        assert CROSS_CONSTRAINTS_KEY in schema

    def test_clasp_schema(self):
        schema = get_parameter_schema(ClaspDetector)
        assert "n_segments" in schema
        assert "distance" in schema
        assert "validation" in schema

    def test_dynp_schema(self):
        schema = get_parameter_schema(DynpDetector)
        assert "n_cps" in schema
        assert "model" in schema

    def test_eagglo_schema(self):
        EAggloDetector = _load_detector("eagglo", "detector", "EAggloDetector")
        schema = get_parameter_schema(EAggloDetector)
        assert "alpha" in schema
        assert "penalty" in schema

    def test_espresso_schema(self):
        schema = get_parameter_schema(EspressoDetector)
        assert "window_size" in schema
        assert "chain_len" in schema
        assert "n_segments" in schema

    def test_ggs_schema(self):
        schema = get_parameter_schema(GreedyGaussianDetector)
        assert "k_max" in schema
        assert "lamb" in schema

    def test_hidalgo_schema(self):
        HidalgoDetector = _load_detector("hidalgo", "detector", "HidalgoDetector")
        schema = get_parameter_schema(HidalgoDetector)
        assert "K_states" in schema
        assert "zeta" in schema
        assert "burn_in" in schema

    # --- Wave 3 ---

    def test_igts_schema(self):
        schema = get_parameter_schema(InformationGainDetector)
        assert "k_max" in schema
        assert "step" in schema

    @pytest.mark.skipif(not _can_import("prophet"), reason="prophet not installed")
    def test_prophet_schema(self):
        ProphetDetector = _load_detector("prophet", "detector", "ProphetDetector")
        schema = get_parameter_schema(ProphetDetector)
        assert "n_changepoints" in schema
        assert "multivariate_strategy" in schema
        assert "tolerance" in schema

    def test_random_schema(self):
        schema = get_parameter_schema(RandomDetector)
        assert "semi_supervised" in schema
        assert "n_change_points" in schema
        assert "n_states" in schema
        assert CROSS_CONSTRAINTS_KEY in schema

    @pytest.mark.skipif(not _can_import("torch"), reason="torch not installed")
    def test_tglad_schema(self):
        TGLADDetector = _load_detector("tglad", "detector", "TGLADDetector")
        schema = get_parameter_schema(TGLADDetector)
        assert "window_size" in schema
        assert "threshold" in schema
        assert "glad_iterations" in schema
        assert CROSS_CONSTRAINTS_KEY in schema

    @pytest.mark.skipif(not _can_import("torch"), reason="torch not installed")
    def test_time2state_schema(self):
        Time2StateDetector = _load_detector(
            "time2state", "detector", "Time2StateDetector"
        )
        schema = get_parameter_schema(Time2StateDetector)
        assert "window_size" in schema
        assert "n_states" in schema
        assert "depth" in schema
        assert CROSS_CONSTRAINTS_KEY in schema

    @pytest.mark.skipif(
        not _can_import("tensorflow"), reason="tensorflow not installed"
    )
    def test_tscp2_schema(self):
        TSCP2Detector = _load_detector("tscp2", "detector", "TSCP2Detector")
        schema = get_parameter_schema(TSCP2Detector)
        assert "window_size" in schema
        assert "loss" in schema
        assert "similarity" in schema
        assert CROSS_CONSTRAINTS_KEY in schema

    def test_window_schema(self):
        schema = get_parameter_schema(WindowDetector)
        assert "width" in schema
        assert "n_cps" in schema
        assert "model" in schema
        assert CROSS_CONSTRAINTS_KEY in schema


# ======================================================================
# validate_params() on real detectors
# ======================================================================


class TestValidateParams:
    """Test validation on real detector instances with valid and invalid params."""

    def test_binseg_valid(self):
        det = BinSegDetector(n_cps=3, model="l2", min_size=2)
        errors = validate_params(det)
        assert errors == []

    def test_binseg_invalid_model(self):
        det = BinSegDetector(n_cps=3, model="invalid", min_size=2)
        errors = validate_params(det)
        assert any("model" in e for e in errors)

    def test_binseg_mutual_exclusion(self):
        det = BinSegDetector(n_cps=3)
        # Manually set penalty to trigger mutual exclusion
        det.penalty = 10.0
        errors = validate_params(det)
        assert any("At most 1" in e for e in errors)

    def test_pelt_valid(self):
        det = PeltDetector(model="rbf", penalty=5.0)
        errors = validate_params(det)
        assert errors == []

    def test_pelt_invalid_penalty(self):
        det = PeltDetector(penalty=5.0)
        det.penalty = -1.0  # force invalid
        errors = validate_params(det)
        assert any("penalty" in e for e in errors)

    def test_bocd_valid(self):
        det = BOCDDetector(hazard_lambda=100, kappa=1.0, alpha=1.0, beta=1.0)
        errors = validate_params(det)
        assert errors == []

    def test_bocd_invalid_kappa(self):
        det = BOCDDetector(kappa=1.0)
        det.kappa = 0.0  # must be > 0
        errors = validate_params(det)
        assert any("kappa" in e for e in errors)

    def test_bocd_data_dependent(self):
        det = BOCDDetector(min_distance=500)
        errors = validate_params(det, data_ctx={"n_samples": 100, "n_channels": 1})
        assert any("min_distance" in e for e in errors)

    def test_ticc_valid(self):
        TiccDetector = _load_detector("ticc", "detector", "TiccDetector")
        det = TiccDetector(window_size=5, n_states=3)
        errors = validate_params(det)
        assert errors == []

    @pytest.mark.skipif(not _can_import("torch"), reason="torch not installed")
    def test_e2usd_depends_on(self):
        E2USDDetector = _load_detector("e2usd", "detector", "E2USDDetector")
        det = E2USDDetector(window_size=50, step=100)
        errors = validate_params(det)
        assert any("step" in e.lower() for e in errors)

    @pytest.mark.skipif(not _can_import("stumpy"), reason="stumpy not installed")
    def test_fluss_valid(self):
        FLUSSDetector = _load_detector("fluss", "detector", "FLUSSDetector")
        det = FLUSSDetector(window_size=10, n_segments=2)
        errors = validate_params(det)
        assert errors == []

    @pytest.mark.skipif(not _can_import("stumpy"), reason="stumpy not installed")
    def test_fluss_data_dependent(self):
        FLUSSDetector = _load_detector("fluss", "detector", "FLUSSDetector")
        det = FLUSSDetector(window_size=500, n_segments=2)
        errors = validate_params(det, data_ctx={"n_samples": 100, "n_channels": 1})
        assert any("window_size" in e for e in errors)

    # --- Wave 3 ---

    def test_igts_valid(self):
        det = InformationGainDetector(k_max=5, step=3)
        errors = validate_params(det)
        assert errors == []

    def test_igts_invalid_k_max(self):
        det = InformationGainDetector(k_max=5)
        det.k_max = -1
        errors = validate_params(det)
        assert any("k_max" in e for e in errors)

    def test_random_valid(self):
        det = RandomDetector(semi_supervised=True, n_change_points=3, n_states=2)
        errors = validate_params(det)
        assert errors == []

    def test_random_conditional_required(self):
        det = RandomDetector()
        det.semi_supervised = True
        det.n_change_points = None
        errors = validate_params(det)
        assert any("n_change_points" in e for e in errors)

    def test_window_valid(self):
        det = WindowDetector(width=50, n_cps=3)
        errors = validate_params(det)
        assert errors == []

    def test_window_invalid_model(self):
        det = WindowDetector(n_cps=3)
        det.model = "invalid"
        errors = validate_params(det)
        assert any("model" in e for e in errors)

    def test_window_mutual_exclusion(self):
        det = WindowDetector(n_cps=3)
        det.pen = 10.0  # force both to be set
        errors = validate_params(det)
        assert any("At most 1" in e for e in errors)


# ======================================================================
# get_ui_hints()
# ======================================================================


class TestUIHints:
    def test_binseg_hints(self):
        hints = get_ui_hints(BinSegDetector)
        assert "model" in hints
        assert "choices" in hints["model"]
        assert "l2" in hints["model"]["choices"]
        assert hints["n_cps"]["nullable"]

    @pytest.mark.skipif(not _can_import("torch"), reason="torch not installed")
    def test_tire_hints_with_data(self):
        TireDetector = _load_detector("tire", "detector", "TireDetector")
        hints = get_ui_hints(TireDetector, data_ctx={"n_samples": 200, "n_channels": 1})
        assert hints["window_size"]["min"] == 4
        # window_size < n_samples: the largest valid value
        assert hints["window_size"]["max"] == 199

    def test_bocd_hints(self):
        hints = get_ui_hints(BOCDDetector)
        assert hints["kappa"]["min"] == 0  # low bound
        assert hints["multivariate_strategy"]["choices"] == [
            "ensembling",
            "l2",
            "native",
        ]

    @pytest.mark.skipif(not _can_import("torch"), reason="torch not installed")
    def test_e2usd_groups(self):
        E2USDDetector = _load_detector("e2usd", "detector", "E2USDDetector")
        hints = get_ui_hints(E2USDDetector)
        groups = {h.get("group", "") for h in hints.values()}
        assert "windowing" in groups
        assert "training" in groups
        assert "architecture" in groups

    def test_no_schema_returns_empty(self):
        """A class without _parameter_schema should yield empty hints."""

        class _Bare:
            pass

        hints = get_ui_hints(_Bare)
        assert hints == {}

    def test_types_defaults_and_bounds_of_a_custom_schema(self):
        class _Custom(BaseSegmenter):
            _parameter_schema = {
                "flag": ParamDef(),
                "count": ParamDef(),
                "rate": ParamDef(),
                "mode": ParamDef(),
                "callback": ParamDef(nullable=True),
                "seed": ParamDef(constraint=Options((int, str), {None})),
                "width": ParamDef(constraint=Interval(int, 1, 20, Closed.BOTH)),
                "size": ParamDef(constraint=Interval(int, 1, 500, Closed.BOTH)),
                CROSS_CONSTRAINTS_KEY: [
                    MutuallyExclusive(["count", "rate"]),
                    DataDependent("width <= n_samples"),
                    DataDependent("size <= n_samples"),
                ],
            }

            def __init__(
                self, size, flag=True, count=3, rate=0.5, mode="a", callback=None
            ):
                pass

        hints = get_ui_hints(_Custom, {"n_samples": 100})
        # Without a constraint, the type comes from the default value.
        types = {name: hint["type"] for name, hint in hints.items()}
        assert types == {
            "flag": "bool",
            "count": "int",
            "rate": "float",
            "mode": "str",
            "callback": "any",
            "seed": "int|str",
            "width": "int",
            "size": "int",
        }
        assert {n for n, hint in hints.items() if hint["nullable"]} == {
            "callback",
            "seed",
        }
        assert hints["count"]["default"] == 3
        assert hints["size"]["default"] is None
        # The data tighten a declared maximum and never relax it.
        assert (hints["width"]["max"], hints["size"]["max"]) == (20, 100)
        assert get_ui_hints(_Custom)["size"]["max"] == 500

    @pytest.mark.parametrize("name", _exported_detector_names())
    def test_maximum_taken_from_the_data_is_valid(self, name):
        """An interface that clamps a value to ``max`` gets a valid value."""
        import tsseg.algorithms as algorithms

        cls = getattr(algorithms, name)
        ctx = {"n_samples": 101, "n_channels": 2}
        hints = get_ui_hints(cls, data_ctx=ctx)
        defaults = {pname: hint["default"] for pname, hint in hints.items()}
        for constraint in get_parameter_schema(cls).get(CROSS_CONSTRAINTS_KEY, []):
            if not isinstance(constraint, DataDependent):
                continue
            for pname in hints:
                if constraint.resolve_bound(pname, ctx) is not None:
                    values = {**defaults, pname: hints[pname]["max"]}
                    assert constraint.validate(values, ctx) is None, pname

    @pytest.mark.parametrize("name", _exported_detector_names())
    def test_every_detector_schema_gives_ui_hints(self, name):
        """Every exported detector describes its parameters to a UI.

        ``HasType`` takes a tuple of types: ``HasType(bool)`` validated values
        but made ``get_ui_hints`` fail with ``TypeError``.
        """
        import tsseg.algorithms as algorithms

        cls = getattr(algorithms, name)
        hints = get_ui_hints(cls, data_ctx={"n_samples": 500, "n_channels": 2})
        schema = get_parameter_schema(cls)
        for pname, pdef in schema.items():
            if pname == CROSS_CONSTRAINTS_KEY:
                continue
            constraints = pdef.constraint
            if not isinstance(constraints, (list, tuple)):
                constraints = [constraints]
            for constraint in constraints:
                if isinstance(constraint, HasType):
                    assert isinstance(constraint.types, tuple), f"{name}.{pname}"
                    assert hints[pname]["type"] == "|".join(
                        t.__name__ for t in constraint.types
                    )


# ======================================================================
# Consistency: schema keys match __init__ params
# ======================================================================

_PILOT_DETECTORS = []


def _get_pilot_detectors():
    """Lazily load pilot detectors to avoid import errors at collection time."""
    global _PILOT_DETECTORS
    if _PILOT_DETECTORS:
        return _PILOT_DETECTORS
    detectors = [
        BinSegDetector,
        PeltDetector,
        BOCDDetector,
        AmocDetector,
        AutoPlaitDetector,
        BottomUpDetector,
        ClaspDetector,
        DynpDetector,
        EspressoDetector,
        GreedyGaussianDetector,
    ]
    try:
        detectors.append(_load_detector("clap", "clap_detector", "ClapDetector"))
    except Exception:
        pass
    if _can_import("torch"):
        try:
            detectors.append(_load_detector("tire", "detector", "TireDetector"))
        except Exception:
            pass
        try:
            detectors.append(_load_detector("e2usd", "detector", "E2USDDetector"))
        except Exception:
            pass
    try:
        detectors.append(_load_detector("fluss", "detector", "FLUSSDetector"))
    except Exception:
        pass
    try:
        detectors.append(_load_detector("ticc", "detector", "TiccDetector"))
    except Exception:
        pass
    try:
        detectors.append(_load_detector("eagglo", "detector", "EAggloDetector"))
    except Exception:
        pass
    try:
        detectors.append(_load_detector("hidalgo", "detector", "HidalgoDetector"))
    except Exception:
        pass
    # Wave-3 detectors
    detectors.extend(
        [
            InformationGainDetector,
            RandomDetector,
            WindowDetector,
        ]
    )
    if _can_import("prophet"):
        try:
            detectors.append(_load_detector("prophet", "detector", "ProphetDetector"))
        except Exception:
            pass
    if _can_import("torch"):
        try:
            detectors.append(_load_detector("tglad", "detector", "TGLADDetector"))
        except Exception:
            pass
        try:
            detectors.append(
                _load_detector("time2state", "detector", "Time2StateDetector")
            )
        except Exception:
            pass
    if _can_import("tensorflow"):
        try:
            detectors.append(_load_detector("tscp2", "detector", "TSCP2Detector"))
        except Exception:
            pass
    _PILOT_DETECTORS = detectors
    return _PILOT_DETECTORS


class TestSchemaConsistency:
    """Verify that schema keys are a subset of __init__ parameter names."""

    def test_schema_keys_match_init(self):
        for cls in _get_pilot_detectors():
            schema = get_parameter_schema(cls)
            sig = inspect.signature(cls.__init__)
            init_params = {p.name for p in sig.parameters.values() if p.name != "self"}
            schema_params = {k for k in schema if k != CROSS_CONSTRAINTS_KEY}
            extra = schema_params - init_params
            assert extra == set(), (
                f"{cls.__name__}: schema declares params not in __init__: {extra}"
            )

    def test_get_test_params_passes_validation(self):
        """For each pilot, _get_test_params() should produce a valid instance."""
        for cls in _get_pilot_detectors():
            if not hasattr(cls, "_get_test_params"):
                continue
            test_params = cls._get_test_params()
            if isinstance(test_params, list):
                test_params = test_params[0]
            # Some pilots import their optional dependency in the constructor
            # (FLUSS: stumpy). Any other error is a wrong parameter set.
            try:
                instance = cls(**test_params)
            except ImportError:
                continue
            errors = validate_params(instance)
            assert errors == [], (
                f"{cls.__name__}._get_test_params() fails validation: {errors}"
            )


# ======================================================================
# Integration: validation triggered in fit()
# ======================================================================


class TestFitValidation:
    def test_nan_parameter_is_reported(self):
        """BinSeg used to return no change point, whatever the data."""
        X = np.repeat([0.0, 5.0], 40)
        with pytest.raises(ValueError, match="penalty must not be NaN"):
            BinSegDetector(penalty=float("nan")).fit_predict(X)

    """Verify that BaseSegmenter.fit() triggers param validation."""

    def test_pelt_fit_valid(self):
        det = PeltDetector(model="l2", penalty=10.0, min_size=2)
        X = np.random.randn(200, 1)
        # Should not raise
        det.fit(X, axis=0)

    def test_pelt_fit_data_dependent_violation(self):
        det = PeltDetector(model="l2", penalty=10.0, min_size=50)
        X = np.random.randn(20, 1)  # only 20 samples, min_size*2=100 > 20
        with pytest.raises(ValueError, match="parameter validation failed"):
            det.fit(X, axis=0)

    def test_bocd_predict_validates(self):
        """BOCD has fit_is_empty=True, so validation runs in predict."""
        det = BOCDDetector(min_distance=500)
        X = np.random.randn(100, 1)
        with pytest.raises(ValueError, match="parameter validation failed"):
            det.predict(X, axis=0)


# ======================================================================
# Side effects of this module on the import system
# ======================================================================


class TestModuleImports:
    """This module must leave the real packages in ``sys.modules``."""

    def test_algorithms_package_is_the_real_one(self):
        """Test files collected after this one read ``tsseg.algorithms``.

        A bare package registered in ``sys.modules`` without running its
        ``__init__.py`` has no ``__all__`` and no detector, so every test
        file importing ``tsseg.algorithms`` after this one failed to collect.
        """
        import tsseg.algorithms as algorithms

        assert "BinSegDetector" in algorithms.__all__
        assert algorithms.BinSegDetector is BinSegDetector
        assert algorithms.PeltDetector is PeltDetector
