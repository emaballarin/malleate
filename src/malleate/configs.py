"""Read simulation inputs into dataclasses, and turn those into JSON or text again.

The file that a simulator ran is kept byte for byte with `rawstore.write_file`. The
classes here are a view of it, to query, compare and edit: `parse(render(x)) == x`.
"""

import re
from collections.abc import Callable
from collections.abc import Iterable
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Literal

import msgspec
import numpy as np


def squash(key: str) -> str:
    """Reduce an MDP key to what GROMACS compares: no case, no hyphen, no underscore."""
    return re.sub(r"[-_]", "", key).lower()


def spelling(key: str) -> str:
    """Return an MDP key as it is kept here: lower case, with hyphens."""
    return key.strip().lower().replace("_", "-")


@dataclass(frozen=True, slots=True)
class Mdp:
    """GROMACS run parameters. Values stay text; what a file leaves out is not here.

    `gmx grompp -po mdout.mdp` writes every parameter, with defaults and current names.
    """

    options: dict[str, str]
    kind: Literal["mdp"] = "mdp"

    def __post_init__(self) -> None:
        """Refuse what grompp refuses, and what one line cannot hold."""
        seen = set()
        for key, value in self.options.items():
            if not key.strip() or not value.strip() or re.search(r"[=;\n]", key):
                raise ValueError(f"not an MDP option: {key!r} = {value!r}")
            if (key, value) != (spelling(key), value.strip()):
                raise ValueError(f"{key!r} = {value!r}: write {spelling(key)!r} = {value.strip()!r}")
            if re.search(r"[;\n]", value):
                raise ValueError(f"{key}: an MDP value cannot hold {value!r}")
            if squash(key) in seen:
                raise ValueError(f"{key} is defined twice")
            seen.add(squash(key))

    @classmethod
    def parse(cls, text: str) -> Mdp:
        """Read `key = value` lines; leave out empty values, which mean the default."""
        pairs = []
        for number, line in enumerate(text.split("\n"), 1):
            if not (line := line.partition(";")[0].strip()):
                continue
            key, equals, value = (part.strip() for part in line.partition("="))
            if not equals or not key:
                raise ValueError(f"line {number} is not `key = value`: {line!r}")
            if value:
                pairs.append((spelling(key), value))
        options = dict(pairs)
        if len(options) < len(pairs):
            keys = [k for k, _ in pairs]
            raise ValueError(f"defined twice: { ({k for k in keys if keys.count(k) > 1}) }")
        return cls(options)

    def render(self) -> str:
        """Write the options as MDP text."""
        return "".join(f"{k} = {v}\n" for k, v in self.options.items())

    def __getitem__(self, key: str) -> str:
        """Look an option up in any spelling that GROMACS accepts."""
        for name, value in self.options.items():
            if squash(name) == squash(key):
                return value
        raise KeyError(f"{key} is not in the file: its default applies, see mdout.mdp")

    def number(self, key: str) -> float:
        """Return an option as a number."""
        return float(self[key])


@dataclass(frozen=True, slots=True)
class Action:
    """One PLUMED directive: `label: NAME KEY=value FLAG`."""

    name: str
    label: str | None
    options: dict[str, str]
    flags: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class Plumed:
    """A PLUMED input: its actions, whose order matters. Includes are not followed."""

    actions: tuple[Action, ...]
    kind: Literal["plumed"] = "plumed"

    @classmethod
    def parse(cls, text: str) -> Plumed:
        """Read the file as PLUMED does, without knowing the keywords of any action."""
        return cls(tuple(read_actions(text)))

    def __post_init__(self) -> None:
        """Refuse actions that PLUMED would read as others, once written."""
        for action in self.actions:
            if [*read_actions(render_action(action))] != [action]:
                raise ValueError(f"PLUMED cannot read this back as it is: {action}")

    def render(self) -> str:
        """Write one action per line."""
        return "".join(f"{render_action(a)}\n" for a in self.actions)

    def strides(self) -> dict[str, int]:
        """Return how many MD steps apart each PRINT writes, by file."""
        prints = [a.options for a in self.actions if a.name == "PRINT" and a.options]
        return {o["FILE"]: int(o.get("STRIDE", 1)) for o in prints if "FILE" in o}


def plumed_words(line: str, depth: int) -> tuple[list[str], int]:
    """Split at blanks outside braces, and drop the outermost braces."""
    words, word = [], ""
    for c in line:
        depth -= c == "}"
        if depth < 0:
            raise ValueError(f"extra closing brace in {line!r}")
        if depth or c not in " \t{}":
            word += c
        elif c in " \t" and word:
            words.append(word)
            word = ""
        depth += c == "{"
    return words + [word] * bool(word), depth


def plumed_lines(text: str) -> Iterator[list[str]]:
    """Join `...` blocks and braces that span lines; yield the words of each action."""
    words, depth, inside = [], 0, False
    for line in text.split("\n"):  # and at no other character, as PLUMED does
        if not (line := line.partition("#")[0].strip()):
            continue
        joins = depth > 0
        new, depth = plumed_words(line, depth)
        if inside and new and new[0] == "...":
            if len(new) > 2 or new[1:] not in ([], words[:1]):
                raise ValueError(f"{line!r} does not close {' '.join(words[:2])!r}")
            inside, new = False, []
        elif new and new[-1] == "...":
            inside, new = True, new[:-1]
        if joins and new:
            words[-1] += " " + new.pop(0)
        words += new
        if not inside:
            if depth:
                raise ValueError(f"unclosed brace: {line!r}")
            yield words
            words = []
    if depth:
        raise ValueError("unclosed brace at the end of the file")
    if words:
        yield words


def read_actions(text: str) -> Iterator[Action]:
    """Yield the actions of an input, up to `ENDPLUMED`."""
    for words in plumed_lines(text):
        action = make_action(words)
        if action.name == "ENDPLUMED":
            return
        yield action


def make_action(words: list[str]) -> Action:
    """Name the parts of one action; names and keywords ignore case."""
    label = None
    if words[0].endswith(":") and len(words) > 1:
        label, words = words[0][:-1], words[1:]
    options, flags = {}, []
    for word in words[1:]:
        key, equals, value = word.partition("=")
        if not equals:
            flags.append(word if re.search(r"[\s{}]", word) else word.upper())
        elif key.upper() in options:
            raise ValueError(f"{words[0]}: {key} is given twice")
        else:
            options[key.upper()] = value
    if "LABEL" in options:
        if label is not None:
            raise ValueError(f"{words[0]} has two labels")
        label = options.pop("LABEL")
    return Action(words[0].upper(), label, options, tuple(flags))


def render_action(action: Action) -> str:
    """Write one action on one line, with braces where a value needs them."""
    words = [f"{action.label}:"] if action.label else []
    words.append(action.name)
    for key, value in action.options.items():
        braces = re.search(r"[\s{}]", value)
        words.append(f"{key}={{{value}}}" if braces else f"{key}={value}")
    words += [f"{{{f}}}" if re.search(r"[\s{}]", f) else f for f in action.flags]
    return " ".join(words)


@dataclass(frozen=True, slots=True)
class Splits:
    """Which replicas train, tune and test a model. No replica may serve twice."""

    train: tuple[str, ...]
    eval: tuple[str, ...]
    test: tuple[str, ...]
    kind: Literal["splits"] = "splits"

    def __post_init__(self) -> None:
        """Refuse an empty training set and any replica listed twice."""
        names = [*self.train, *self.eval, *self.test]
        if not self.train:
            raise ValueError("no training replicas")
        if twice := sorted({n for n in names if names.count(n) > 1}):
            raise ValueError(f"listed twice: {twice}")


def draw_splits(
    replicas: Iterable[str],
    rng: np.random.Generator,
    *,
    eval: float,
    test: float,
    family: Callable[[str], str] = str,
) -> Splits:
    """Divide replicas at random, keeping those of one family in one set.

    `eval` and `test` are fractions of the families, and each gets at least one unless it
    is 0. `family` names what replicas share: the run that pieces were cut from, the
    molecule, the station. By default each replica stands alone.
    """
    families: dict[str, list[str]] = {}
    for name in sorted(set(replicas)):
        families.setdefault(family(name), []).append(name)
    if not (0 <= eval < 1 and 0 <= test < 1 and eval + test < 1):
        raise ValueError(f"eval={eval} and test={test} must be fractions that leave some for training")
    sizes = [max(1, round(f * len(families))) if f else 0 for f in (eval, test)]
    if sum(sizes) >= len(families):
        raise ValueError(f"{len(families)} families do not fill the three sets")
    order = [[*families.values()][i] for i in rng.permutation(len(families))]
    parts = order[: sizes[0]], order[sizes[0] : sum(sizes)], order[sum(sizes) :]
    chosen = [tuple(sorted(name for names in part for name in names)) for part in parts]
    return Splits(train=chosen[2], eval=chosen[0], test=chosen[1])


KINDS = {"mdp": Mdp, "plumed": Plumed, "splits": Splits}


def to_json(config: Mdp | Plumed | Splits) -> bytes:
    """Write a configuration as indented JSON."""
    return msgspec.json.format(msgspec.json.encode(config), indent=2) + b"\n"


def from_json(text: bytes | str) -> Mdp | Plumed | Splits:
    """Read a configuration, refusing wrong types and unknown or missing fields."""
    data = msgspec.json.decode(text)
    if not isinstance(data, dict) or data.get("kind") not in KINDS:
        raise ValueError(f"`kind` must be one of {sorted(KINDS)}")
    config = msgspec.convert(data, KINDS[data["kind"]])
    if msgspec.json.decode(msgspec.json.encode(config)) != data:
        raise ValueError(f"unknown or missing fields in this {data['kind']}")
    return config
