"""
Core formula utilities used across the generator.

This module defines the surface syntax for logical formulas and provides
helpers to inspect and transform them. Formulas are represented as plain
strings with a small, fixed set of operators and tokens:

- Operators: implication `->`, conjunction `&`, disjunction `v`, negation `¬`.
- Proof symbol: `⊢`.
- Contradiction symbol: `#F#`.
- Predicates are written inside braces: `{A}`, `{P}`, `{AB}` ... (zero-ary),
  or followed by a term to form a PAS (Predicate-Argument String) like
  `{A}{a}` or `{P}x`.
- Constants are also in braces: `{a}`, `{b}`, ...
- Variables are single letters: `x`, `y`, `z`.
- Quantifiers use a compact prefix form in strings:
  - Universal: `(<var>)` as a marker inside a formula string.
  - Existential: `(E<var>)` as a marker.
  - Intro markers that can appear in generated/translated text: `(<var>): `
    or `(E<var>): `; these are removable via `strip_quantifier`.

Key concepts provided here:
- `Formula`: lightweight wrapper around the string rep plus optional
  natural-language translation metadata.
- Finders: extract predicates, constants, variables, PASs, and quantifiers.
- Structural helpers: `premise`, `conclusion`, parenthesis handling.
- Normalizers: `eliminate_double_negation`, `eliminate_total_negation`.
- Constructors: `negate` that safely adds `¬` with minimal parentheses.

Behavior must remain unchanged; comments/docstrings clarify intent.
"""

import re
from typing import List, Optional
from functools import lru_cache
from FLD_generator.settings import DEFAULT_CACHE_SIZE

from FLD_generator.exception import FormalLogicExceptionBase
import line_profiling


# Core operator/special tokens used in the string representation
IMPLICATION = '->'
CONJUNCTION = '&'
DISJUNCTION = 'v'
NEGATION = '¬'
DERIVE = '⊢'
CONTRADICTION = '#F#'

# Available predicate symbol alphabet (used to synthesize tokens like {A}, {AB})
_PREDICATE_ALPHABETS = [
    'A', 'B', 'C', 'D', 'E',
    'F', 'G', 'H', 'I', 'J',
    'K', 'L', 'M', 'N', 'O',
    'P', 'Q', 'R', 'S', 'T', 'U',
]
PREDICATES = [
    f'{{{char}}}'
    for char in _PREDICATE_ALPHABETS
] + [
    f'{{{char0}{char1}}}'
    for char0 in _PREDICATE_ALPHABETS
    for char1 in _PREDICATE_ALPHABETS
][:200]
_PREDICATE_REGEXP = re.compile('|'.join(PREDICATES))

# XXX: do not use 'v', which is reserved for OR.
# XXX: The number of symbols of constants must be similar to that of predicates
# to make sure that when we sample symbols from constants + predicates, it is unique.
# for example we sample symbols in distractors.UnkownPASDistractor or distractors.SameFormUnkownInterprandsDistractor
# Available constant symbol alphabet (used to synthesize tokens like {a}, {ab})
_CONSTANT_ALPHABETS = [
    'a', 'b', 'c', 'd', 'e',
    'f', 'g', 'h', 'i', 'j',
    'k', 'l', 'm', 'n', 'o',
    'p', 'q', 'r', 's', 't', 'u',
]
CONSTANTS = [
    f'{{{char}}}'
    for char in _CONSTANT_ALPHABETS
] + [
    f'{{{char0}{char1}}}'
    for char0 in _CONSTANT_ALPHABETS
    for char1 in _CONSTANT_ALPHABETS
][:200]
# CONSTANTS = [
#     '{a}', '{b}', '{c}', '{d}', '{e}',
#     '{f}', '{g}', '{h}', '{i}', '{j}',
#     '{k}', '{l}', '{m}', '{n}', '{o}',
#     '{p}', '{q}', '{r}', '{s}', '{t}', '{u}',
# ]  # do not use 'v' = OR


_CONSTANT_REGEXP = re.compile('|'.join(CONSTANTS))

# A tiny fixed set of variables. Avoid using 'v' to prevent confusion with OR.
VARIABLES = ['x', 'y', 'z']  # do not use 'v' = OR
_VARIABLE_REGEXP = re.compile('|'.join(VARIABLES))

# PAS (Predicate-Argument String) patterns used for quick scanning.
PASs = [
    f'{pred}{arg}'
    for pred in PREDICATES
    for arg in CONSTANTS + VARIABLES + ['']
]
_PAS_REGEXP = re.compile('|'.join(PASs))

_UNARY_PAS_REGEXPs = {
    f'{pred}': re.compile(
        '|'.join([
            f'{pred}{arg}'
            for arg in CONSTANTS + VARIABLES
        ])
    )
    for pred in PREDICATES
}

# Quantifier markers that may occur inside reps.
_UNIVERSAL_QUENTIFIER_REGEXP = re.compile(
    '|'.join([f'\({variable}\)' for variable in VARIABLES])
)

_EXISTENTIAL_QUENTIFIER_REGEXP = re.compile(
    '|'.join([f'\(E{variable}\)' for variable in VARIABLES])
)

# Markers used by some translations to denote quantifier introduction at
# the surface: "(x): " or "(Ex): ". These prefixes can be stripped.
_QUANTIFIER_INTRO_REGEXP = re.compile(
    '|'.join([f'\({variable}\): ' for variable in VARIABLES]
             + [f'\(E{variable}\): ' for variable in VARIABLES])
)


class ContradictionNegationError(FormalLogicExceptionBase):
    pass


class Formula:
    """Immutable-style wrapper around a formula string.

    The `rep` field is the canonical string representation. Two optional
    fields are used by the translation layer:
    - `translation`: a natural-language rendering associated with this formula.
    - `translation_name`: which translation template was used.

    Instances are lightweight and frequently created/copied.
    """

    def __init__(self,
                 formula_str: str,
                 translation: Optional[str] = None,
                 translation_name: Optional[str] = None):
        self._formula_str = formula_str
        self.translation = translation
        self.translation_name = translation_name

    @property
    def rep(self) -> str:
        return self._formula_str

    def __str__(self) -> str:
        transl_repr = '"' + self.translation + '"' if self.translation is not None else 'None'
        return f'Formula("{self._formula_str}", transl={transl_repr})'

    def __repr__(self) -> str:
        return self.__str__()

    @property
    def premise(self) -> Optional['Formula']:
        """Return the premise part if this formula is an implication.

        For a chain like "A -> B -> C", the premise is everything before the
        last arrow, i.e., "A -> B".
        """
        if self.rep.find(IMPLICATION) < 0:
            return None
        else:
            return Formula(f' {IMPLICATION} '.join(self.rep.split(f' {IMPLICATION} ')[:-1]))

    @property
    def conclusion(self) -> Optional['Formula']:
        """Return the conclusion part if this is an implication.

        For "A -> B -> C", the conclusion is the tail after the last arrow,
        i.e., "C".
        """
        if self.rep.find(IMPLICATION) < 0:
            return None
        else:
            return Formula(self.rep.split(f' {IMPLICATION} ')[-1])

    @property
    def quantifiers(self) -> List[str]:
        return self.existential_quantifiers + self.universal_quantifiers

    @property
    def existential_quantifiers(self) -> List[str]:
        return _EXISTENTIAL_QUENTIFIER_REGEXP.findall(self.rep)

    @property
    def universal_quantifiers(self) -> List[str]:
        return _UNIVERSAL_QUENTIFIER_REGEXP.findall(self.rep)

    @property
    def wo_quantifier(self) -> 'Formula':
        """Return a new formula with quantifier-intro prefixes removed."""
        return Formula(strip_quantifier(self.rep))

    @property
    def predicates(self) -> List['Formula']:
        """All predicate tokens (zero-ary or unary) that appear in the string."""
        return [Formula(rep) for rep in self._find(_PREDICATE_REGEXP)]

    @property
    def zeroary_predicates(self) -> List['Formula']:
        """Predicates that appear without an attached term (no argument)."""
        unary_predicate_reps = {predicate.rep for predicate in self.unary_predicates}
        return [predicate for predicate in self.predicates
                if predicate.rep not in unary_predicate_reps]
        # return [predicate for predicate in self.predicates
        #         if all((f'{predicate.rep}{argument}' not in self.rep for argument in VARIABLES + CONSTANTS))]

    @property
    def unary_predicates(self) -> List['Formula']:
        """Predicates that appear with a single term (variable or constant)."""
        return [predicate for predicate in self.predicates
                if _UNARY_PAS_REGEXPs[predicate.rep].search(self.rep)]

    @property
    def constants(self) -> List['Formula']:
        """All constant tokens `{a}`, `{b}`, ... that appear in the string."""
        return [Formula(rep) for rep in self._find(_CONSTANT_REGEXP)]

    @property
    def interprands(self) -> List['Formula']:
        """Shorthand for tokens that get interpreted (predicates + constants)."""
        return self.predicates + self.constants

    @property
    def variables(self) -> List['Formula']:
        """All variable tokens (`x`, `y`, `z`) that appear in the string."""
        return [Formula(rep) for rep in self._find(_VARIABLE_REGEXP)]

    @property
    def existential_variables(self) -> List['Formula']:
        return [Formula(rep[2:-1]) for rep in self._find(_EXISTENTIAL_QUENTIFIER_REGEXP)]

    @property
    def universal_variables(self) -> List['Formula']:
        return [Formula(rep[1:-1]) for rep in self._find(_UNIVERSAL_QUENTIFIER_REGEXP)]

    @property
    def PASs(self) -> List['Formula']:
        """All PAS occurrences (predicate optionally followed by a term)."""
        return [Formula(rep) for rep in self._find(_PAS_REGEXP)]

    @property
    def zeroary_PASs(self) -> List['Formula']:
        return self.zeroary_predicates

    @property
    def unary_PASs(self) -> List['Formula']:
        return [PAS for PAS in self.PASs
                if PAS not in self.zeroary_predicates]

    @property
    def interprand_PASs(self) -> List['Formula']:
        return [PAS for PAS in self.PASs
                if len(PAS.variables) == 0]

    @property
    def zeroary_interprand_PASs(self) -> List['Formula']:
        return self.zeroary_predicates

    @property
    def unary_interprand_PASs(self) -> List['Formula']:
        return [PAS for PAS in self.unary_PASs
                if len(PAS.variables) == 0]

    def _find(self, regexp) -> List[str]:
        """Deduplicated, sorted matches of a compiled regexp against `rep`."""
        return sorted(set(regexp.findall(self.rep)))


def eliminate_total_negation(formula: Formula) -> Formula:
    """Remove exactly one leading negation if it is a true outer negation.

    This tries to peel a single outer `¬` while keeping the structure valid,
    being conservative around parenthesis to avoid changing meaning. For
    example, it avoids turning `¬A & B` into `A & B` by mistake.
    """
    rep = formula.rep
    if not rep.startswith(NEGATION):
        return formula

    formula_wo_negation = Formula(rep[1:])
    if _require_outer_brace(formula_wo_negation):
        # the formula should have been something like "¬{A} & {B}",
        # and we have wrongly elimineated ¬ of ¬{A}
        return formula
    else:
        formula_wo_brace = remove_outer_brace(formula_wo_negation)
        if _require_outer_brace(formula_wo_brace):
            return formula_wo_negation
        else:
            return formula_wo_brace


def eliminate_double_negation(formula: Formula) -> Formula:
    """Eliminate every occurrence of consecutive `¬¬` in the entire string.

    In classical logic, `¬¬P` is equivalent to `P`. This is used as a
    normalization step (e.g., after negating already-negated formulas).
    """
    return Formula(re.sub(f'{NEGATION}{NEGATION}', '', formula.rep))


def negate(formula: Formula,
           require_brace_for_single_predicate=False,
           require_brace_for_negated_formula=False) -> Formula:
    """Return a new formula `¬φ`, adding parentheses only when needed.

    The brace requirement flags allow callers to force wrapping for
    single-predicate or already-negated inputs to preserve intended grouping.
    Negating the explicit contradiction token is disallowed and raises.
    """
    if is_contradiction_symbol(formula):
        raise ContradictionNegationError(f'Contradiction {CONTRADICTION} can not be negated.')

    if _require_outer_brace(formula,
                            require_for_single_predicate=require_brace_for_single_predicate,
                            require_for_negated_formula=require_brace_for_negated_formula):
        return Formula(NEGATION + '(' + formula.rep + ')')
    else:
        return Formula(NEGATION + formula.rep)


def _require_outer_brace(formula: Formula,
                         require_for_single_predicate=False,
                         require_for_negated_formula=False) -> bool:
    """Heuristic: does `formula` need outer parentheses when negated?

    - Do not require braces for a lone PAS (e.g., `{A}` or `{A}{a}`) unless
      the caller insists.
    - If the formula is already negated, recurse on the inner part so we only
      wrap when the inner structure itself requires it.
    - Otherwise, require braces when the top-level is not already parenthesized.
    """
    if not require_for_single_predicate\
            and len(formula.PASs) == 1 and formula.rep == formula.PASs[0].rep:
        # "{A}"
        # "{A}{a}'
        return False

    elif not require_for_negated_formula and formula.rep.startswith(NEGATION):
        # "¬({A} v {B})" vs "¬{A} & {B}"
        return _require_outer_brace(Formula(formula.rep.lstrip(NEGATION)),
                                    require_for_single_predicate=require_for_single_predicate,
                                    require_for_negated_formula=require_for_negated_formula)

    else:
        return not is_wrapped_by_outer_brace(formula)


def remove_outer_brace(formula: Formula) -> Formula:
    """Strip one pair of outer parentheses if present; otherwise return input."""
    if is_wrapped_by_outer_brace(formula):
        return Formula(formula.rep[1:-1])
    else:
        return formula


def is_wrapped_by_outer_brace(formula: Formula) -> bool:
    """Check whether the entire string is enclosed by one matching `( … )`.

    This walks the string once, tracking parenthesis depth and ensuring the
    closing paren that returns to depth 0 is the last character.
    """
    if not formula.rep.startswith('('):
        return False

    level = 0
    for i_char, char in enumerate(formula.rep):
        if i_char == 0:
            level += 1
            continue

        if char == '(':
            level += 1
        elif char == ')':
            level -= 1

        is_final_char = i_char == len(formula.rep) - 1

        if level == 0 and not is_final_char:
            # "({A} & {B}) & C"
            return False

        if is_final_char:
            if level == 0:
                # "({A} & {B})"
                return True
            else:
                raise ValueError(f'formula {formula.rep} has unbalanced braces ().')

    raise Exception('The program must not pass here.')


def is_contradiction_symbol(formula: Formula) -> bool:
    """Return True if the formula is exactly the contradiction token `#F#`."""
    return formula.rep == CONTRADICTION


def has_contradiction_symbol(formula: Formula) -> bool:
    """Return True if the contradiction token occurs anywhere in the string."""
    return formula.rep.find(CONTRADICTION) >= 0


@lru_cache(maxsize=DEFAULT_CACHE_SIZE)
def strip_quantifier(rep: str) -> str:
    """Remove quantifier-introduction prefixes like `(x): ` or `(Ex): `.

    This is a cheap, cached text normalization step used when comparing or
    matching formulas irrespective of such surface markers.
    """
    return _QUANTIFIER_INTRO_REGEXP.sub('', rep)
