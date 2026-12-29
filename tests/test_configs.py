"""Check that simulation inputs are read as their programs read them."""

import json
from pathlib import Path

import pytest

from malleate.configs import Action
from malleate.configs import from_json
from malleate.configs import Mdp
from malleate.configs import Plumed
from malleate.configs import Splits
from malleate.configs import to_json

RUN = Path(__file__).parents[1] / "reference"


@pytest.mark.parametrize(
    "config",
    [
        Mdp.parse((RUN / "md.mdp").read_text()),
        Mdp.parse((RUN / "mdout.mdp").read_text()),
        Plumed.parse((RUN / "plumed.dat").read_text()),
        Splits(("a", "b"), ("c",), ()),
    ],
    ids=["mdp", "mdout", "plumed", "splits"],
)
def test_json_and_text_round_trips(config) -> None:
    """Dataclass, JSON and text carry the same content."""
    assert from_json(to_json(config)) == config
    if not isinstance(config, Splits):
        assert type(config).parse(config.render()) == config


def test_mdp_values_and_spellings() -> None:
    """Any spelling finds an option; empty ones are absent, and later `=` are kept."""
    mdp = Mdp.parse((RUN / "md.mdp").read_text())
    assert mdp["title"] == "water, a = b"
    assert mdp["NstXout_Compressed"] == mdp["nstxoutcompressed"] == "50"
    assert mdp["tc-grps"] == "System" and mdp.number("dt") == 0.002
    with pytest.raises(KeyError, match="default applies"):
        mdp["define"]


@pytest.mark.parametrize(
    ("text", "error"),
    [
        ("dt = 1\ndt = 1", "twice"),
        ("ref_t = 1\nref-t = 2", "twice"),
        ("tau_t = 1\nTAUT = 2", "twice"),
        ("dt 0.002", "not `key = value`"),
        ("= 3", "not `key = value`"),
    ],
)
def test_bad_mdp_is_refused(text: str, error: str) -> None:
    """What grompp calls an error is one here."""
    with pytest.raises(ValueError, match=error):
        Mdp.parse(text)


@pytest.mark.parametrize("options", [{"dt": "1 ; 2"}, {"dt": ""}, {"a=b": "1"}, {"dt": "1\nx = 2"}])
def test_mdp_cannot_hold_what_text_cannot(options: dict) -> None:
    """An edited configuration cannot turn into other options when written."""
    with pytest.raises(ValueError, match="MDP"):
        Mdp(options)


def test_plumed_forms_are_equal() -> None:
    """Labels, blocks, braces, case and comments are only ways to write an action."""
    want = (
        Action("DISTANCE", "d", {"ATOMS": "1,2", "S": "{R A} B=1"}, ("NOPBC",)),
        Action("PRINT", None, {"ARG": "d", "FILE": "X"}, ()),
    )
    tail = "PRINT ARG=d FILE=X"
    for head in (
        "d: DISTANCE ATOMS=1,2 S={{R A} B=1} NOPBC",
        "distance atoms=1,2 NOPBC label=d s={{R A} B=1}  # note",
        "DISTANCE ...\n ATOMS=1,2 LABEL=d\n\n S={{R A}\n B=1} #\nNOPBC\n... DISTANCE",
        "d: DISTANCE ATOMS=1,2 ...\n\tS={{R A} B=1} NOPBC\n...",
    ):
        read = Plumed.parse(f"{head}\n{tail}\nENDPLUMED\nnot {{ read").actions
        assert (read[0].name, read[0].label) == ("DISTANCE", "d")
        assert (read[0].options, read[0].flags) == (want[0].options, want[0].flags)
        assert read[1] == want[1]
        assert Plumed.parse(Plumed(read).render()).actions == read


@pytest.mark.parametrize(
    ("text", "error"),
    [
        ("a: B C={1\n2}", "unclosed brace"),
        ("a: B C=1}", "extra closing"),
        ("B ...\nC={1\n", "unclosed brace"),
        ("B ...\nC=1\n... D", "does not close"),
        ("a: B C=1 c=2", "given twice"),
        ("a: B LABEL=b", "two labels"),
    ],
)
def test_bad_plumed_is_refused(text: str, error: str) -> None:
    """Text that PLUMED cannot read raises."""
    with pytest.raises(ValueError, match=error):
        Plumed.parse(text)


def test_output_strides() -> None:
    """The input says how often each file is written."""
    plumed = Plumed.parse((RUN / "plumed.dat").read_text())
    assert plumed.strides() == {"COLVAR": 10}
    assert Plumed.parse("PRINT ARG=x FILE=A\nPRINT ARG=x").strides() == {"A": 1}


def test_json_is_strict() -> None:
    """Unknown, missing and mistyped fields raise instead of being dropped."""
    good = json.loads(to_json(Mdp({"dt": "0.002"})))
    for bad in (
        good | {"option": {}},
        {"kind": "mdp"},
        good | {"options": {"dt": 0.002}},
        good | {"options": {"dt": "1", "DT": "2"}},
        good | {"kind": "yaml"},
        [good],
    ):
        with pytest.raises(ValueError):
            from_json(json.dumps(bad))


def test_splits_do_not_overlap() -> None:
    """A replica serves one purpose, once."""
    for lists in ((("a",), ("a",), ()), (("a", "a"), (), ()), ((), ("a",), ())):
        with pytest.raises(ValueError, match="twice|no training"):
            Splits(*lists)
