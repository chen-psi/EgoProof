"""Question-bank tool: loads and validates a bank, plans its requests, parses interval answers.

These are the functions the runner and the scorer call, taken from the ``Evaluation_Tool``
directory that question packages used to carry. A package that still has that directory is
read with its own copy (``benchmark.questions_release.release_tools``); a package of data
files only is read with this one. ``core.SCHEMA`` names the question schema it accepts.
"""
