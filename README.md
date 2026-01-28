# Dille 🍃

[![CI](https://github.com/wmeijer221/data-informed-linting/actions/workflows/ci.yml/badge.svg)](https://github.com/wmeijer221/data-informed-linting/actions/workflows/ci.yml)
[![GitHub release](https://img.shields.io/badge/Release-0.9.0-8A2BE2)](https://github.com/wmeijer221/data-informed-linting/releases/tag/0.9.0)
[![Project size](https://img.shields.io/badge/Project_size-6289_LOC,_4387_SLOC-146ab5)](https://github.com/wmeijer221/data-informed-linting/blob/main/misc/project_complexity/complexity_over_time.pdf)
[![Maintainability index](https://img.shields.io/badge/Maintainability-A_(69.4_±_18.7)-44cc11)](https://github.com/wmeijer221/data-informed-linting/blob/main/misc/project_complexity/complexity_over_time.pdf)

Dille is a software linter for machine learning and statistics software, enriching static code analysis with properties acquired from the scripts' datasets; also known as _"Data-Informed Linting"_.


## Rules and guarantees

Here is a brief overview of the types of rules and guarantees considered by Dille.

### Rule and guarantee hierarchy

Generally speaking, Dille implements the following rule-hierarchy, such that top-level bullets specify a rule, and sub-bullets specify prerequisites for that rule to be relevant.
Essentially, we implement a taxonomy of with three dimensions: 1) a data rule vs. a hyperparameter rule (2 options), 2) which is (ir)relevant based on another data property, hyperparameter setting, or is independent of those (3 options), 3) which is defined in the method itself, the called object's constructor, or some previous method called on the same object; this can also be not applicable when the rule is independent in dimension 2 (4 options).

- The input data must (NOT) have property `X1` (e.g., `PDG008`; not yet implemented)
    - ... if hyperparameter `y1` is (NOT) set to `p1` ()
        - ... in the called method (e.g., `SKRFF004`).
        - ... in the called object's constructor (e.g., `SKSVF000`).
        - ... in a previous method call on the called object (e.g., ...).
    - ... if the data has property `X2`
        - ... in the called method (e.g., ...).
        - ... in the called object's constructor (e.g., ...).
        - ... in a previous method call on the called object (e.g., `SKSSF006`).
    - ... always (e.g., `PDPDF004`).
- The method's hyperparameter `y1` must (NOT) be set to `p1`
    - ... if hyperparameter `y2` is (NOT) set to `p2`
        - ... in the called method.
        - ... in the called object's constructor.
        - ... in a previous method call on the called object (e.g., `fit`).
    - ... if the data has property `X2`
        - ... in the called method.
        - (... in the called object's constructor?)
        - ... in a previous method call on the called object.
    - ... always (e.g., `PDPDF000`).

Guarantees more or less follow the same conceptual structure, such that they can be given depending on previous data properties or hyperparameter settings.
The only key difference is that some properties take a data dependency a step further, such that previous properties are integral to calculating the guaranteed properties.
For example, the guarantees by `sklearn.preprocessing.StandardScaler.transform` (e.g., `SKRFG002`) uses the mean of the data inputted into the `fit` method to calculate the mean of the output.

### Rule and guarantee IDs

Internally, each rule and guarantee is marked with an 8-character unique ID; for example: `SKSVF007`.
These are split into three parts, using four, one, and three characters, respectively.
The first four characters `SKSV` indicate the library (and method) which the rule is part of (e.g., `pandas`, or `sklearn.svm.SVC`).
The next character `F` indicates the type of rule / guarantee, using `F` to indicate a rule that evaluates functional correctness, `P` for performance considerations, and `G` for a guarantee.
The final three characters `007` are a number.

We use these IDs with respect to violated Pylint rules as well, however, complement them with their respective rule name, and translate them to lower-case.
For example, when Dille rule `SKSVF007` is violated, it will display as `sksvf007-data-has-equal-ranges` in the linter's analysis results.
