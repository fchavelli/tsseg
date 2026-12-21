from .amoc.detector import AmocDetector
from .autoplait.detector import AutoPlaitDetector
from .bagel.detector import BagelDetector
from .binseg.detector import BinSegDetector
from .bocd.detector import BOCDDetector
from .bocd.online import BOCDOnlineDetector
from .bocpdms.detector import BOCPDMSDetector
from .bottomup.detector import BottomUpDetector
from .cachalot.detector import CachalotDetector
from .changefinder.detector import ChangeFinderDetector
from .changefinder.online import ChangeFinderOnlineDetector
from .dynp.detector import DynpDetector
from .espresso.detector import EspressoDetector
from .fluss.detector import FLUSSDetector
from .fluss.online import FLOSSDetector
from .focus.detector import FOCuSDetector
from .focus.nonparametric import NPFOCuSDetector
from .gaussian_hmm.detector import GaussianHMMDetector
from .ggs.detector import GreedyGaussianDetector
from .gridcp.detector import GridCPDetector
from .hdp_hsmm.detector import HdpHsmmDetector
from .hidalgo.detector import HidalgoDetector
from .hmm.detector import HMMDetector
from .icid.detector import ICIDDetector
from .igts.detector import InformationGainDetector
from .kcpd.detector import KCPDDetector
from .l1tf.detector import TrendFilteringDetector
from .laplacian.detector import LaplacianDetector
from .mosum.detector import MOSUMDetector
from .mssa.detector import MSSADetector
from .newma.detector import NEWMADetector
from .ocd.detector import OCDDetector
from .patss.detector import PatssDetector
from .pelt.detector import PeltDetector
from .random.detector import RandomDetector
from .rulsif.detector import RuLSIFDetector
from .seeded_binseg.detector import SeededBinSegDetector
from .sst.detector import SSTDetector
from .ticc.detector import TiccDetector
from .window.detector import WindowDetector

# --- Lazy imports for detectors with heavy optional dependencies ---
# Avoids requiring torch / tensorflow / prophet / numba just to ``import tsseg.algorithms``
_LAZY_IMPORTS = {
    # Numba-compiled (tsseg[accelerators])
    "ClapDetector": (".clap.clap_detector", "ClapDetector"),
    "ClaspDetector": (".clap.clasp_detector", "ClaspDetector"),
    "ClaSSDetector": (".class_streaming.detector", "ClaSSDetector"),
    "EAggloDetector": (".eagglo.detector", "EAggloDetector"),
    # Rbeast (tsseg[beast])
    "BeastDetector": (".beast.detector", "BeastDetector"),
    # changeforest (tsseg[changeforest])
    "ChangeForestDetector": (".changeforest.detector", "ChangeForestDetector"),
    # PyTorch-based
    "E2USDDetector": (".e2usd.detector", "E2USDDetector"),
    "KLCPDDetector": (".klcpd.detector", "KLCPDDetector"),
    "TGLADDetector": (".tglad.detector", "TGLADDetector"),
    "Time2StateDetector": (".time2state.detector", "Time2StateDetector"),
    "TireDetector": (".tire.detector", "TireDetector"),
    # TensorFlow-based
    "TSCP2Detector": (".tscp2.detector", "TSCP2Detector"),
    "SNLDSDetector": (".snlds.detector", "SNLDSDetector"),
    # Prophet
    "ProphetDetector": (".prophet.detector", "ProphetDetector"),
}


def __getattr__(name: str):
    if name in _LAZY_IMPORTS:
        module_path, attr = _LAZY_IMPORTS[name]
        import importlib

        mod = importlib.import_module(module_path, __name__)
        value = getattr(mod, attr)
        globals()[name] = value  # cache for subsequent accesses
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "AmocDetector",
    "AutoPlaitDetector",
    "BagelDetector",
    "BeastDetector",
    "BinSegDetector",
    "BOCDDetector",
    "BOCDOnlineDetector",
    "BOCPDMSDetector",
    "BottomUpDetector",
    "ChangeFinderDetector",
    "ChangeFinderOnlineDetector",
    "ChangeForestDetector",
    "ClapDetector",
    "ClaspDetector",
    "ClaSSDetector",
    "DynpDetector",
    "E2USDDetector",
    "EAggloDetector",
    "EspressoDetector",
    "FLOSSDetector",
    "FOCuSDetector",
    "FLUSSDetector",
    "GaussianHMMDetector",
    "GreedyGaussianDetector",
    "GridCPDetector",
    "HdpHsmmDetector",
    "HidalgoDetector",
    "HMMDetector",
    "ICIDDetector",
    "InformationGainDetector",
    "KCPDDetector",
    "KLCPDDetector",
    "TrendFilteringDetector",
    "LaplacianDetector",
    "MOSUMDetector",
    "MSSADetector",
    "NEWMADetector",
    "NPFOCuSDetector",
    "OCDDetector",
    "PatssDetector",
    "PeltDetector",
    "ProphetDetector",
    "RandomDetector",
    "SeededBinSegDetector",
    "RuLSIFDetector",
    "SNLDSDetector",
    "SSTDetector",
    "TGLADDetector",
    "TiccDetector",
    "Time2StateDetector",
    "TireDetector",
    "TSCP2Detector",
    "CachalotDetector",
    "WindowDetector",
]
