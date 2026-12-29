"""Check that simulation inputs are read as their programs read them."""

import json
from pathlib import Path

import numpy as np
import pytest

from malleate.configs import Action
from malleate.configs import draw_splits
from malleate.configs import from_json
from malleate.configs import Mdp
from malleate.configs import Plumed
from malleate.configs import Splits
from malleate.configs import to_json

RUN = Path(__file__).parents[1] / "reference"


@pytest.mark.parametrize(
    "make",
    [
        lambda: Mdp.parse((RUN / "md.mdp").read_text()),
        lambda: Mdp.parse((RUN / "mdout.mdp").read_text()),
        lambda: Plumed.parse((RUN / "plumed.dat").read_text()),
        lambda: Splits(("a", "b"), ("c",), ()),
    ],
    ids=["mdp", "mdout", "plumed", "splits"],
)
def test_json_and_text_round_trips(make) -> None:
    """Dataclass, JSON and text carry the same content."""
    config = make()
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


def test_families_are_never_divided() -> None:
    """Pieces of one run stay together, everything is used once, and only the seed decides."""
    names = [f"run{k:02d}-{piece}" for k in range(20) for piece in range(1 + k % 3)]

    def draw(seed: int, order: list[str]) -> Splits:
        """Draw 4 families for eval and 2 for test."""
        rng = np.random.default_rng(seed)
        return draw_splits(order, rng, eval=0.18, test=0.12, family=lambda name: name.split("-")[0])

    found = draw(0, names)
    parts = found.train, found.eval, found.test
    assert sorted(n for part in parts for n in part) == sorted(names)
    families = [{n.split("-")[0] for n in part} for part in parts]
    assert [len(f) for f in families] == [14, 4, 2] and not families[0] & families[1] and not families[1] & families[2]
    assert not families[0] & families[2]
    assert draw(0, names[::-1]) == found and len({draw(seed, names) for seed in range(8)}) == 8


@pytest.mark.parametrize(("count", "eval", "test"), [(2, 0.1, 0.1), (10, 0.6, 0.5), (10, 1.0, 0), (10, -0.1, 0)])
def test_splits_that_leave_no_training_set_are_refused(count: int, eval: float, test: float) -> None:
    """Every set asked for gets a family, and training is one of them."""
    with pytest.raises(ValueError, match="train|do not fill"):
        draw_splits(map(str, range(count)), np.random.default_rng(0), eval=eval, test=test)


def test_only_a_newline_ends_a_line() -> None:
    """GROMACS and PLUMED do not stop a comment at a form feed or an exotic line separator."""
    for mark in "\f\x85\u2028":
        assert Mdp.parse(f"dt = 1 ; note{mark}nstlog = 7\n").options == {"dt": "1"}
        assert len(Plumed.parse(f"a: CONSTANT VALUES=1 # note{mark}b: CONSTANT VALUES=2\n").actions) == 1
    assert Mdp.parse("dt = 1\r\nnstlog = 7\r\n").options == {"dt": "1", "nstlog": "7"}


@pytest.mark.parametrize(
    "make",
    [
        lambda: Mdp({"Ref_t": "300"}),
        lambda: Mdp({"dt": "1\r"}),
        lambda: Plumed((Action("PRINT", None, {"FILE": "a#b"}, ()),)),
        lambda: Plumed((Action("print", None, {}, ()),)),
        lambda: Plumed((Action("ENDPLUMED", None, {}, ()),)),
        lambda: Plumed((Action("PRINT", None, {"ARG": "a}"}, ()),)),
    ],
)
def test_what_would_not_read_back_is_refused(make) -> None:
    """An edited configuration means the same once written, or does not exist."""
    with pytest.raises(ValueError):
        make()


def test_flags_ignore_case() -> None:
    """`nopbc` and `NOPBC` are one flag, as names and keywords are."""
    assert Plumed.parse("d: distance atoms=1,2 nopbc") == Plumed.parse("d: DISTANCE ATOMS=1,2 NOPBC")


def test_one_option_in_two_spellings_is_a_duplicate() -> None:
    """GROMACS drops hyphens before it compares, so `ref-t` and `reft` are one option."""
    for make in (lambda: Mdp({"reft": "300", "ref-t": "310"}), lambda: Mdp.parse("reft = 300\nref-t = 310\n")):
        with pytest.raises(ValueError, match="twice"):
            make()
