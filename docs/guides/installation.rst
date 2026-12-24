Installation
============

From PyPI:

.. code-block:: bash

   pip install "tsseg[accelerators]"

This includes Numba, which five detectors need and which makes others much
faster. ``pip install tsseg`` leaves it out: most detectors still work, but some
are slow. Detectors built on heavier libraries need another extra, for instance
``pip install "tsseg[torch]"``, or all of them at once with
``pip install "tsseg[all]"``.

Platform coverage
-----------------

The wheel contains platform-independent Python code and data. Installing it
also requires compatible builds of NumPy, pandas, SciPy, scikit-learn
and statsmodels. The installed-package CI matrix exercises the wheel and
source distribution with the following CPython versions and core dependencies.

.. list-table::
   :header-rows: 1

   * - Runner
     - CPython
     - Dependencies
   * - Linux
     - 3.10 through 3.14
     - Current and minimum CI profiles
   * - Windows and macOS
     - 3.10 and 3.14
     - Current profile

The current profile uses pip's compatible releases. The minimum profile
selects older core versions for each Python range through CI constraints.
The published core requirements are unversioned.
Optional extras have their own Python and platform availability.

Optional extras
---------------

.. list-table::
   :header-rows: 1
   :widths: 22 30 48

   * - Extra
     - Adds
     - For
   * - ``tsseg[accelerators]``
     - Numba
     - AutoPlait, CLaP, ClaSP, ClaSS and E-Agglo (required); Gaussian HMM, HDP-HSMM, PELT, DynP, BinSeg, BottomUp, Window and Seeded BinSeg (speed-up)
   * - ``tsseg[aeon]``
     - aeon's time series classifiers
     - ``ClapDetector``
   * - ``tsseg[torch]``
     - PyTorch
     - ``TireDetector``, ``Time2StateDetector``, ``E2USDDetector``,
       ``KLCPDDetector``, ``TGLADDetector``
   * - ``tsseg[tscp2]``
     - TensorFlow, TCN layer
     - ``TSCP2Detector``
   * - ``tsseg[snlds]``
     - TensorFlow, TensorFlow Probability
     - ``SNLDSDetector``
   * - ``tsseg[prophet]``
     - Prophet
     - ``ProphetDetector``
   * - ``tsseg[beast]``
     - Rbeast
     - ``BeastDetector``
   * - ``tsseg[changeforest]``
     - changeforest
     - ``ChangeForestDetector``
   * - ``tsseg[fluss]``
     - stumpy
     - ``FLUSSDetector``, ``FLOSSDetector``
   * - ``tsseg[l1tf]``
     - OSQP
     - ``TrendFilteringDetector``
   * - ``tsseg[plot]``
     - Matplotlib
     - :func:`tsseg.plotting.plot_segmentation`
   * - ``tsseg[docs]``
     - Sphinx toolchain
     - building the documentation
   * - ``tsseg[all]``
     - everything above
     -

``tsseg[accelerators]`` installs Numba. Cython is not needed by tsseg;
install it separately if another package or a manual source build needs it.
Other dependencies can still install Cython for their own requirements.

On Python 3.14, ``tsseg[all]`` leaves out ``tsseg[tscp2]`` and
``tsseg[snlds]``: TensorFlow has no stable release for it yet, nor tf-keras any
release, so ``TSCP2Detector`` and ``SNLDSDetector`` need Python 3.10 to 3.13 for
now. On Linux, ``torch`` from PyPI comes with the CUDA libraries; without a GPU,
install its CPU build first, as the CI does:
``pip install torch --index-url https://download.pytorch.org/whl/cpu``.

Every detector imports without its extra: ``from tsseg.algorithms import *``
works on a bare ``pip install tsseg``. Constructing a detector whose
dependencies are missing raises ``ModuleNotFoundError`` with the extra to
install, e.g. ``ClapDetector requires numba, aeon: pip install
"tsseg[accelerators,aeon]"``. The modules a detector needs are listed in its
``python_dependencies`` tag (``ClapDetector.get_class_tag("python_dependencies")``),
and the :doc:`taxonomy <../taxonomy>` can filter the detectors that need no
extra.

From source
-----------

In a virtual environment:

.. code-block:: bash

   git clone https://github.com/fchavelli/tsseg.git
   cd tsseg
   python -m venv .venv
   source .venv/bin/activate      # Windows: .venv\Scripts\activate
   pip install -e ".[all,dev]"

``make install`` does the same in ``.venv`` (``make help`` lists its options,
such as ``EXTRAS=dev,torch``, ``VENV_PYTHON=python3.12`` or
``TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu``).

With conda, ``make install-conda`` creates the ``tsseg-env`` environment from
``environment.yml`` and installs tsseg in it (it needs ``conda`` in your
``PATH``, or set in a ``.env`` file, see ``.env.example``):

.. code-block:: bash

   make install-conda
   conda activate tsseg-env

Without TensorFlow
------------------

Only ``TSCP2Detector`` (``tsseg[tscp2]``) and ``SNLDSDetector``
(``tsseg[snlds]``) need TensorFlow. If it causes trouble on your platform, skip
``[all]`` and pick the extras you need:

.. code-block:: bash

   pip install -e ".[torch,prophet,aeon,accelerators]"
