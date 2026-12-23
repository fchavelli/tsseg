Hyperparameter schemas
======================

A detector declares the type, the bounds and the meaning of its constructor
parameters in ``_parameter_schema``. ``fit`` checks them against the data and
raises ``ValueError`` with every problem found; an application can read them to
build its controls.

.. code-block:: python

   from tsseg.algorithms import PeltDetector
   from tsseg.algorithms.param_schema import get_ui_hints

   schema = PeltDetector.get_parameter_schema()
   print(schema["penalty"].description)
   hints = get_ui_hints(PeltDetector)

Reading and checking a schema
-----------------------------

.. currentmodule:: tsseg.algorithms.param_schema

.. autofunction:: get_parameter_schema

.. autofunction:: validate_params

.. autofunction:: get_ui_hints

Declaring a parameter
---------------------

.. autoclass:: ParamDef
   :members:

.. autoclass:: Interval
   :members:

.. autoclass:: Closed
   :members:
   :undoc-members:

.. autoclass:: StrOptions
   :members:

.. autoclass:: Options
   :members:

.. autoclass:: HasType
   :members:

Constraints between parameters
------------------------------

These are listed under the key
:data:`~tsseg.algorithms.param_schema.CROSS_CONSTRAINTS_KEY` of the schema.

.. autodata:: CROSS_CONSTRAINTS_KEY

.. autoclass:: MutuallyExclusive
   :members:

.. autoclass:: ConditionalRequired
   :members:

.. autoclass:: DependsOn
   :members:

.. autoclass:: DataDependent
   :members:
