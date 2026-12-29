"""Check COLVAR files in both directions."""

import gzip
import math
from pathlib import Path

import numpy as np
import pytest
import zarr
from zarr.storage import MemoryStore

from malleate.colvar import colvar_to_raw
from malleate.colvar import number
from malleate.colvar import raw_to_colvar
from malleate.colvar import read_colvar
from malleate.rawstore import new_replica
from malleate.rawstore import verify
from malleate.rawstore import write_array
from malleate.windowpack import build_pack
from malleate.windowpack import pack_to_raw
from malleate.windowpack import Windows

FILE = Path(__file__).parents[1] / "reference/COLVAR"
HEAD = "#! FIELDS time a phi\n#! SET min_phi -pi\n#! SET max_phi pi\n"


def rows(first: int, last: int, shift: float = 0.0) -> str:
    """Return rows from step `first` to `last`, two steps per ps."""
    return "".join(f" {i / 2:f} {i + shift:f} 1.0\n" for i in range(first, last + 1))


def load(tmp_path: Path, text: str | bytes, **options) -> zarr.Group:
    """Import a file with the given contents into a replica of 0.5 ps per step."""
    source = tmp_path / "C"
    source.write_bytes(text.encode() if isinstance(text, str) else text)
    with new_replica(MemoryStore(), "r", dt=0.5, dt_unit="ps") as replica:
        return colvar_to_raw(source, replica, **options)


def test_reference_file(tmp_path: Path) -> None:
    """Every column equals NumPy's reading, and the periodic one knows its range."""
    with new_replica(tmp_path / "raw", "r", dt=0.01, dt_unit="ps") as replica:
        group = colvar_to_raw(FILE, replica, attributes={"d1": {"units": "nm"}})
    want = np.loadtxt(FILE)
    for i, name in enumerate(["d1", "d2.x", "phi", "c", "r.bias"], 1):
        np.testing.assert_array_equal(group[name][:], want[:, i])
    assert (group.attrs["every"], group.attrs["offset"]) == (2, 0)
    assert group["phi"].attrs["range"] == [-math.pi, math.pi]
    assert group["phi"].attrs["reduce"] == "circular"
    assert group["d1"].attrs["units"] == "nm" and "range" not in group["d1"].attrs


@pytest.mark.parametrize(
    "change",
    [
        lambda s: s.replace(" ", "   \t"),
        lambda s: s.replace("\n ", "\n"),
        lambda s: s.replace("\n", " \n"),
        lambda s: s.replace("\n", "\r\n"),
        lambda s: s.replace("\n 1.0", "\n\n# note\n 1.0"),
        lambda s: "# note\n" + s,
        lambda s: gzip.compress(s.encode()),
    ],
    ids=["wide", "flush", "trailing", "crlf", "comments", "first", "gzip"],
)
def test_layout_does_not_matter(tmp_path: Path, change) -> None:
    """Blanks, line ends, comments and compression change nothing."""
    group = load(tmp_path, change(HEAD + rows(0, 5)))
    np.testing.assert_array_equal(group["a"][:], np.arange(6.0))


def test_restart_keeps_the_later_rows(tmp_path: Path) -> None:
    """A restart repeats rows since its checkpoint; the run that went on wins."""
    text = HEAD + rows(0, 5) + HEAD + rows(3, 8, shift=0.25) + HEAD
    group = load(tmp_path, text)
    want = [0, 1, 2, 3.25, 4.25, 5.25, 6.25, 7.25, 8.25]
    np.testing.assert_array_equal(group["a"][:], want)


def test_unfinished_last_line_is_dropped(tmp_path: Path) -> None:
    """A killed run leaves half a number, which would read as a whole one."""
    text = HEAD + rows(0, 3)
    with pytest.warns(UserWarning, match="unfinished last line"):
        group = load(tmp_path, text + " 2.000000 4.000000 1.")
    np.testing.assert_array_equal(group["a"][:], np.arange(4.0))


@pytest.mark.parametrize(
    ("text", "error"),
    [
        (rows(0, 3), "does not start with"),
        (HEAD + rows(0, 2) + rows(4, 6), "time 3 is 1 ps after"),
        (HEAD + rows(0, 3) + rows(3, 6), "time 4 is 0 ps after"),
        (HEAD + rows(0, 3) + rows(2, 6), "time 4 is -0.5 ps after"),
        (HEAD + rows(0, 3) + HEAD + rows(5, 6), "time 4 is 1 ps after"),
        (HEAD + " 0.0 1.0 1.0\n 0.2 1.0 1.0\n", "0.2 ps after t0, is not a step"),
        (HEAD + rows(0, 0), "at least two times"),
        (HEAD + rows(0, 3) + " 2.0 1.0\n", "number of columns changed"),
        (HEAD + rows(0, 3) + " 2.0 1.0 1.0 1.0\n", "number of columns changed"),
        (HEAD + rows(0, 3) + " 2.0 one 1.0\n", "could not convert"),
        (HEAD.replace("phi\n", "phi b\n", 1) + rows(0, 3), "3 columns, not 4"),
        (HEAD + rows(0, 3) + HEAD.replace("pi", "3") + rows(4, 5), "header changes"),
        (HEAD.replace("a phi", "a a") + rows(0, 3), "distinct columns"),
        (HEAD.replace("time", "t") + rows(0, 3), "expected `time`"),
        (HEAD + "#! SET max_phi 3\n" + rows(0, 3), "changes within"),
    ],
)
def test_bad_files_are_refused(tmp_path: Path, text: str, error: str) -> None:
    """Gaps, repeats without a restart, and broken rows or headers raise."""
    with pytest.raises(ValueError, match=error):
        load(tmp_path, text)


def test_numbers() -> None:
    """Domains may be written as multiples of pi."""
    for text, want in {"-pi": -1, "PI": 1, "+pi": 1, "2pi": 2, "-0.5*pi": -0.5}.items():
        assert number(text) == want * math.pi
    assert number("-1.5e-3") == -0.0015
    with pytest.raises(ValueError):
        number("pi/2")


def test_columns_can_share_a_variable(tmp_path: Path) -> None:
    """Chosen columns become channels; periodic and other ones do not mix."""
    group = load(tmp_path, HEAD + rows(0, 3), variables={"x": ["phi"], "y": "a"})
    assert group["x"].shape == (4, 1) and group["y"].shape == (4,)
    assert group["x"].attrs["range"] == [[-math.pi], [math.pi]]
    assert sorted(group.array_keys()) == ["x", "y"]
    with pytest.raises(KeyError, match="min_a"):
        load(tmp_path, HEAD + rows(0, 3), variables={"x": ["a", "phi"]})


def test_there_and_back(tmp_path: Path) -> None:
    """COLVAR to raw to COLVAR keeps the readings; the way back again, the seals."""
    seals = []
    source = FILE
    for i in range(2):
        with new_replica(tmp_path / f"raw{i}", "r", dt=0.02, dt_unit="ps") as replica:
            group = colvar_to_raw(source, replica)
        names = sorted(group.array_keys())
        seals.append([group[n].attrs["sha256"] for n in names])
        source = tmp_path / f"COLVAR{i}"
        raw_to_colvar(replica, source, [f"colvar/{n}" for n in names])
    assert seals[0] == seals[1]
    one, two = read_colvar(FILE), read_colvar(source)
    assert one.constants == two.constants and set(one.fields) == set(two.fields)
    for field in one.fields:
        np.testing.assert_array_equal(one[field], two[field])


def test_any_variable_can_be_written(tmp_path: Path, monkeypatch) -> None:
    """FP32 channels, gaps, integers, an offset clock and another unit all survive."""
    monkeypatch.setattr("malleate.colvar.BLOCK", 500)
    rng = np.random.default_rng(0)
    x = rng.normal(size=(50, 2, 3)).astype("f4") * 10.0 ** rng.integers(-9, 9, (50, 2, 3))
    x, ok = x.astype("f4"), rng.random((50, 2)) > 0.2
    x[~ok] = np.nan
    ring = {"range": [0, [90.0, 180.5]], "reduce": "circular"}
    with new_replica(tmp_path / "raw", "r", dt=2.0, dt_unit="fs", t0=1000) as replica:
        group = replica.create_group("g", attributes={"every": 5, "offset": 10})
        write_array(group, "x", x)
        write_array(group, "x_ok", ok)
        write_array(group, "n", np.arange(50) * 10**15)
        write_array(group, "angle", np.abs(x[:, 0, :2]) * 0 + 1.5, **ring, fields=["u", "v"])
        write_array(group, "angle_ok", ok[:, 0])
    raw_to_colvar(replica, tmp_path / "C", ["g/x", "g/n", "g/angle"])
    text = (tmp_path / "C").read_text()
    assert " NAN" in text and "nan" not in text.replace("NAN", "")
    assert "NaN" not in text  # PLUMED reads NAN only
    got = read_colvar(tmp_path / "C")
    names = [f"x.{i}.{j}" for i in range(2) for j in range(3)]
    assert got.fields == ("time", *names, "n", "u", "v")
    np.testing.assert_array_equal(got.values[:, 1:7].astype("f4"), x.reshape(50, 6))
    np.testing.assert_array_equal(got["n"], np.arange(50) * 1e15)
    np.testing.assert_array_equal(got["time"][:3], [1.02, 1.03, 1.04])
    assert got.constants == {
        "min_u": "0.0",
        "max_u": "90.0",
        "min_v": "0.0",
        "max_v": "180.5",
    }


def test_bad_exports_leave_no_file(tmp_path: Path) -> None:
    """Mixed clocks, clashing names, unmarked gaps and damage leave no file behind."""
    with new_replica(tmp_path / "raw", "r", dt=1, dt_unit="ps") as replica:
        fast = replica.create_group("fast")
        slow = replica.create_group("slow", attributes={"every": 2})
        for group in (fast, slow):
            write_array(group, "x", np.ones(9))
        write_array(fast, "nan", np.full(9, np.nan))
        write_array(fast, "two words", np.ones(9))
        write_array(fast, "bad", np.arange(9.0))
    zarr.open_group(tmp_path / "raw")["r/fast/bad"][3] = 7
    for names, error in (
        (["fast/x", "slow/x"], "share a clock"),
        (["fast/x", "fast/x"], "distinct"),
        (["fast/two words"], "without blanks"),
        (["fast/nan"], "not finite"),
        (["fast/bad"], "differ from what was sealed"),
    ):
        with pytest.raises(ValueError, match=error):
            raw_to_colvar(replica, tmp_path / "C", names)
    assert not list(tmp_path.glob("C*"))
    raw_to_colvar(replica, tmp_path / "C", ["fast/x"])
    with pytest.raises(FileExistsError):
        raw_to_colvar(replica, tmp_path / "C", ["fast/x"])


def test_pack_without_a_store_on_disk_and_back_to_text(tmp_path: Path) -> None:
    """COLVAR to safetensors and safetensors to COLVAR go through a store in memory."""
    raw = zarr.open_group(MemoryStore(), mode="a")
    with new_replica(raw, "r", dt=0.02, dt_unit="ps") as replica:
        colvar_to_raw(FILE, replica, attributes={"d1": {"reduce": "mean"}})
    pack = build_pack(raw, tmp_path, ["colvar/d1", "colvar/phi"], every=5, average=5)
    batch = Windows(pack, ["r"], n=2, lag=5)[[3]]
    want = np.loadtxt(FILE)[15:25, 1].reshape(2, 5).mean(1)
    np.testing.assert_allclose(batch.x["colvar/d1"][0], want, rtol=1e-6)

    back = zarr.open_group(MemoryStore(), mode="a")
    pack_to_raw(pack, back)
    assert verify(back) == {}
    raw_to_colvar(back["r"], tmp_path / "C", ["colvar/d1", "colvar/phi"])
    table = read_colvar(tmp_path / "C")
    assert table["time"][:3].tolist() == [0.0, 0.1, 0.2]
    np.testing.assert_allclose(table["d1"][3:5], want, rtol=1e-6)


def test_gaps_go_out_and_come_back(tmp_path: Path) -> None:
    """Missing integers and flags are NAN in the file, and gaps with the same seals after a round trip."""
    ok = np.array([True, True, False, True])
    with new_replica(tmp_path / "raw", "r", dt=0.5, dt_unit="ps") as replica:
        group = replica.create_group("colvar")
        for name, x in {"n": np.array([7, 8, 0, 5]), "x": np.array([0.1, 0.2, np.nan, 0.4]), "up": ok}.items():
            write_array(group, name, x)
            write_array(group, f"{name}_ok", ok)
        write_array(group, "flag", ok)
    raw_to_colvar(replica, tmp_path / "C", [f"colvar/{k}" for k in ("n", "x", "up", "flag")])
    rows = [line.split() for line in (tmp_path / "C").read_text().splitlines() if line[0] != "#"]
    assert rows[2] == ["1.0", "NAN", "NAN", "NAN", "0"] and rows[0][1:] == ["7.0", "0.1", "1.0", "1"]
    with new_replica(tmp_path / "raw", "back", dt=0.5, dt_unit="ps") as back:
        colvar_to_raw(tmp_path / "C", back)
    for name in ("x", "x_ok"):
        assert back["colvar"][name].attrs["sha256"] == replica["colvar"][name].attrs["sha256"]
    assert "flag_ok" not in back["colvar"]


def test_a_diverged_result_is_not_a_gap(tmp_path: Path) -> None:
    """PLUMED writes `nan` in small letters: it stays, unmasked, and stops a pack."""
    group = load(tmp_path, HEAD + " 0.0 1 1\n 0.5 nan 1\n 1.0 2 1\n")
    assert np.isnan(group["a"][1]) and "a_ok" not in group
    group = load(tmp_path, HEAD + " 0.0 1 1\n 0.5 inf 1\n 1.0 2 1\n")  # as from a division by zero
    assert np.isinf(group["a"][1]) and "a_ok" not in group


def test_a_killed_run_that_went_on(tmp_path: Path) -> None:
    """PLUMED appends its header to the half line: the half goes, and the later rows are kept."""
    cut = HEAD + rows(0, 5) + " 3.000000 6.0000" + HEAD + rows(4, 9, shift=0.5)
    with pytest.warns(UserWarning, match="cut short"):
        group = load(tmp_path, cut)
    np.testing.assert_array_equal(group["a"][:], [0, 1, 2, 3, *(np.arange(4, 10) + 0.5)])


def test_gaps_are_told_value_by_value(tmp_path: Path) -> None:
    """A diverged value elsewhere does not turn gaps into readings, nor a gap a diverged value."""
    text = HEAD + " 0.0 1 1\n 0.5 NAN 1\n" + HEAD + " 1.0 3 nan\n 1.5 4 1\n"
    group = load(tmp_path, text)
    assert group["a_ok"][:].tolist() == [True, False, True, True]
    assert "phi_ok" not in group and np.isnan(group["phi"][2])
    with pytest.raises(ValueError, match="1 readings are not finite, first at step 2"):
        load(tmp_path, text + " 2.0 5 NAN\n")
