"""Let the real programs judge: GROMACS, PLUMED, LeRobot and others, if installed."""

import math
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import zarr

from malleate.colvar import raw_to_colvar
from malleate.colvar import read_colvar
from malleate.configs import from_json
from malleate.configs import Mdp
from malleate.configs import Plumed
from malleate.configs import squash
from malleate.configs import to_json
from malleate.episodes import lerobot_to_raw
from malleate.episodes import read_lerobot
from malleate.hdf5 import hdf5_to_raw
from malleate.rawstore import new_replica
from malleate.rawstore import read_file
from malleate.rawstore import write_array
from malleate.rawstore import write_file
from malleate.trajectory import raw_to_xtc
from malleate.trajectory import trajectory_to_raw

RUN = Path(__file__).parents[1] / "reference"
needs = {tool: pytest.mark.skipif(shutil.which(tool) is None, reason=f"no {tool}") for tool in ("gmx", "plumed")}


def grompp(folder: Path, text: str) -> dict[str, str] | None:
    """Return every parameter that grompp resolves from this text, or None."""
    (folder / "in.mdp").write_text(text)
    command = ["gmx", "-nobackup", "grompp", "-f", "in.mdp", "-maxwarn", "2"]
    for flag, name in (("-c", "conf.gro"), ("-p", "topol.top")):
        command += [flag, RUN / name]
    run = subprocess.run(command, cwd=folder, capture_output=True, check=False)
    if run.returncode:
        return None
    lines = (folder / "mdout.mdp").read_text().splitlines()
    pairs = [line.partition("=") for line in lines if "=" in line and line[0] != ";"]
    found = {squash(key.strip()): value.strip() for key, _, value in pairs}
    found.pop("genseed")  # drawn anew each time
    return found


def driver(folder: Path, text: str, *options: str) -> Path | None:
    """Run PLUMED on this input, and return its COLVAR file, or None."""
    (folder / "in.dat").write_text(text)
    (folder / "COLVAR").unlink(missing_ok=True)
    command = ["plumed", "driver", "--plumed", "in.dat", *options]
    run = subprocess.run(command, cwd=folder, capture_output=True, check=False)
    return None if run.returncode else folder / "COLVAR"


@needs["gmx"]
def test_grompp_sees_the_same_parameters(tmp_path: Path) -> None:
    """The original file and what comes back from JSON resolve identically."""
    text = (RUN / "md.mdp").read_text()
    again = from_json(to_json(Mdp.parse(text))).render()
    want = grompp(tmp_path, text)
    assert again != text and want is not None and grompp(tmp_path, again) == want


@needs["gmx"]
@pytest.mark.parametrize(
    ("line", "fine"),
    [
        ("dt = 0.001", False),
        ("DT = 0.001", False),
        ("REF_T = 300", False),
        ("ref t 300", False),
        ("= 1", False),
        ("nstlog =", True),
        ("nst_log = 7 ; = 8", True),
        ("userint1 = 3", True),
    ],
)
def test_grompp_agrees_on_what_is_valid(tmp_path: Path, line: str, fine: bool) -> None:
    """Lines that grompp refuses raise, and lines that it takes do not."""
    text = (RUN / "md.mdp").read_text() + line + "\n"
    assert (grompp(tmp_path, text) is not None) == fine
    if fine:
        assert grompp(tmp_path, Mdp.parse(text).render()) == grompp(tmp_path, text)
    else:
        with pytest.raises(ValueError):
            Mdp.parse(text)


@needs["gmx"]
def test_parameters_come_out_of_a_tpr(tmp_path: Path) -> None:
    """`gmx dump` gives the parameters of a run whose .mdp is lost."""
    with new_replica(tmp_path / "raw", "a", dt=1, dt_unit="ps") as replica:
        write_file(replica, RUN / "md.tpr")
    kept = zarr.open_group(tmp_path / "raw", mode="r")["a/md.tpr"]
    (tmp_path / "run.tpr").write_bytes(read_file(kept))
    command = ["gmx", "dump", "-s", "run.tpr", "-om", "run.mdp"]
    subprocess.run(command, cwd=tmp_path, capture_output=True, check=True)
    lines = (tmp_path / "run.mdp").read_text().splitlines()
    mdp = Mdp.parse("\n".join(line for line in lines if "=" in line))
    wrote = Mdp.parse((RUN / "md.mdp").read_text())
    for key in ("dt", "nsteps", "nstxout-compressed", "ref-t", "rcoulomb"):
        assert mdp.number(key) == pytest.approx(wrote.number(key), rel=1e-6)


@needs["plumed"]
def test_plumed_computes_the_same(tmp_path: Path) -> None:
    """The original input and what comes back from JSON give the same output."""
    options = ("--mf_xtc", str(RUN / "md.xtc"), "--timestep", "0.1")
    text = (RUN / "plumed.dat").read_text()
    again = from_json(to_json(Plumed.parse(text))).render()
    one = driver(tmp_path, text, *options).read_bytes()
    assert again != text and driver(tmp_path, again, *options).read_bytes() == one
    assert len(read_colvar(tmp_path / "COLVAR").values) == 21


@needs["plumed"]
@pytest.mark.parametrize(
    ("text", "fine"),
    [
        ("a: CONSTANT VALUES={1\n2}", False),
        ("a: CONSTANT ...\nVALUES={1\n}\n...", True),
        ("a: constant values=1", True),
        ("CONSTANT values=1 label=a", True),
        ("CONSTANT ...\nVALUES=1 LABEL=a\n... CONSTANT", True),
        ("CONSTANT ...\nVALUES=1 LABEL=a\n... PRINT", False),
        ("a: CONSTANT VALUES=1}", False),
        ("a: CONSTANT VALUES=1 values=2", False),
        ("a: CONSTANT VALUES=1 # {", True),
    ],
)
def test_plumed_agrees_on_what_is_valid(tmp_path: Path, text: str, fine: bool) -> None:
    """Inputs that PLUMED refuses for their form raise, and others do not."""
    text += "\nPRINT ARG=a FILE=COLVAR\n"
    (tmp_path / "t").write_text("#! FIELDS time x\n0 1\n1 1\n")
    options = ("--noatoms", "--timestep", "1")
    text = "x: READ FILE=t VALUES=x\n" + text
    assert (driver(tmp_path, text, *options) is not None) == fine
    if fine:
        again = Plumed.parse(text).render()
        want = (tmp_path / "COLVAR").read_bytes()
        assert driver(tmp_path, again, *options).read_bytes() == want
    else:
        with pytest.raises(ValueError):
            Plumed.parse(text)


@pytest.fixture
def exported(tmp_path: Path) -> tuple[Path, np.ndarray, np.ndarray]:
    """Write FP32 and FP64 columns with a gap, and return the file and its values."""
    rng = np.random.default_rng(0)
    x = rng.normal(size=20).astype("f4")
    phi = rng.uniform(-math.pi, math.pi, 20)
    ok = np.arange(20) != 7
    x[~ok] = np.nan
    with new_replica(tmp_path / "raw", "r", dt=0.1, dt_unit="ps") as replica:
        group = replica.create_group("g")
        write_array(group, "x", x)
        write_array(group, "x_ok", ok)
        write_array(group, "phi", phi, range=[-math.pi, math.pi])
    raw_to_colvar(replica, tmp_path / "OUT", ["g/x", "g/phi"])
    return tmp_path / "OUT", x, phi


@needs["plumed"]
def test_plumed_reads_our_colvar(tmp_path: Path, exported) -> None:
    """PLUMED reads every value, the gap as not a number, and the domain.

    It wraps periodic values itself, which costs them a few last digits.
    """
    _, x, phi = exported
    text = "x: READ FILE=OUT VALUES=x\nphi: READ FILE=OUT VALUES=phi\nPRINT ARG=x,phi FILE=COLVAR FMT=%.17g\n"
    path = driver(tmp_path, text, "--noatoms", "--timestep", "0.1")
    lines = path.read_text().splitlines()
    assert lines[1:3] == ["#! SET min_phi -pi", "#! SET max_phi pi"]
    got = np.loadtxt(path)
    np.testing.assert_array_equal(got[:, 1].astype("f4"), x)
    np.testing.assert_allclose(got[:, 2], phi, rtol=0, atol=1e-12)


def test_mlcolvar_reads_our_colvar(exported) -> None:
    """The loader of mlcolvar gives the same numbers."""
    io = pytest.importorskip("mlcolvar.utils.io")
    path, x, phi = exported
    frame = io.load_dataframe([str(path)])
    np.testing.assert_array_equal(frame["x"].to_numpy(dtype="f8").astype("f4"), x)
    np.testing.assert_array_equal(frame["phi"].to_numpy(dtype="f8"), phi)
    np.testing.assert_allclose(frame["time"].to_numpy(), np.arange(20) * 0.1)


@pytest.fixture
def returned(tmp_path: Path) -> tuple[Path, Path, zarr.Group]:
    """Import the reference trajectory, and write it out again."""
    with new_replica(tmp_path / "raw", "r", dt=0.1, dt_unit="ps") as replica:
        source = RUN / "md.xtc"
        trajectory_to_raw(RUN / "md.tpr", source, replica, selection="all")
    return *raw_to_xtc(replica, tmp_path / "back.xtc", timestep=0.002), replica


@needs["gmx"]
def test_gromacs_reads_our_xtc(returned) -> None:
    """`gmx check` finds the frames, and `gmx dump` the steps, times and positions."""
    _, trajectory, replica = returned

    def gmx(tool: str) -> subprocess.CompletedProcess:
        """Run a GROMACS tool on the file."""
        command = ["gmx", tool, "-f", trajectory]
        return subprocess.run(command, capture_output=True, text=True, check=True)

    seen = gmx("check").stderr
    assert re.search(r"^Coords +201 +0\.1$", seen, re.MULTILINE)
    assert re.search(r"^Box +201 +0\.1$", seen, re.MULTILINE)
    text = gmx("dump").stdout
    heads = re.findall(r"step= +(\d+) +time=(\S+)", text)
    assert [int(step) for step, _ in heads] == list(range(0, 10001, 50))
    times = [float(time) for _, time in heads]
    np.testing.assert_allclose(times, np.arange(201) * 0.1, atol=1e-5)
    rows = re.findall(r"\bx\[ *\d+\]=\{(.*)\}", text)
    x = np.array([row.split(",") for row in rows], "f8").reshape(201, -1, 3)
    want = replica["particles/positions"][:]
    np.testing.assert_allclose(x, want, atol=0.00051)


@needs["gmx"]
def test_gromacs_reads_a_finer_xtc(tmp_path: Path) -> None:
    """At a precision of 100,000, `gmx dump` prints positions a hundred times closer than an .xtc has by default."""
    with new_replica(tmp_path / "raw", "a", dt=0.02, dt_unit="ps") as replica:
        trajectory_to_raw(RUN / "md.tpr", RUN / "md.trr", replica, selection="all")
    trajectory = raw_to_xtc(replica, tmp_path / "fine.xtc", precision=1e5)[1]
    text = subprocess.run(["gmx", "dump", "-f", trajectory], capture_output=True, text=True, check=True).stdout
    assert set(re.findall(r"prec= *(\S+)", text)) == {"100000"}
    want = replica["particles/positions"][:]
    x = np.array([row.split(",") for row in re.findall(r"\bx\[ *\d+\]=\{(.*)\}", text)], "f8").reshape(want.shape)
    np.testing.assert_allclose(x, want, atol=1.1e-5)  # it prints 6 digits


@needs["gmx"]
def test_grompp_takes_our_gro(tmp_path: Path, returned) -> None:
    """GROMACS prepares a run from our structure, and every atom name matches."""
    structure, *_ = returned
    command = ["gmx", "-nobackup", "grompp", "-f", RUN / "md.mdp", "-c", structure]
    command += ["-p", RUN / "topol.top", "-maxwarn", "2"]
    run = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True, check=True)
    assert "non-matching" not in run.stderr + run.stdout


@needs["plumed"]
def test_plumed_computes_the_same_from_our_xtc(tmp_path: Path, returned) -> None:
    """Variables computed from what came back equal those from the original file."""
    text = (RUN / "plumed.dat").read_text().replace("STRIDE=10", "STRIDE=1")
    found = []
    for trajectory in (RUN / "md.xtc", returned[1]):
        options = ("--mf_xtc", str(trajectory), "--timestep", "0.1")
        found.append(read_colvar(driver(tmp_path, text, *options)))
    assert len(found[0].values) == 201
    for name, error in (("d1", 2e-3), ("d2.x", 2e-3), ("c", 0.05)):
        np.testing.assert_allclose(found[1][name], found[0][name], atol=error)


def test_the_kept_files_are_the_originals(tmp_path: Path) -> None:
    """What goes back to the simulator is the file itself, byte for byte."""
    names = ["md.mdp", "plumed.dat", "md.tpr", "conf.gro", "topol.top"]
    with new_replica(tmp_path / "raw", "a", dt=1, dt_unit="ps") as replica:
        inputs = replica.create_group("inputs")
        for name in names:
            write_file(inputs, RUN / name)
    kept = zarr.open_group(tmp_path / "raw", mode="r")["a/inputs"]
    assert sorted(kept.array_keys()) == sorted(names)
    for name in names:
        assert read_file(kept[name]) == (RUN / name).read_bytes()
    assert re.search("Tcoupl", read_file(kept["md.mdp"]).decode())


def test_lerobot_reads_the_same(tmp_path: Path) -> None:
    """Each frame that LeRobot returns equals the one in raw."""
    lerobot = pytest.importorskip("lerobot.datasets.lerobot_dataset")
    root = shutil.copytree(RUN / "lerobot", tmp_path / "sample")
    theirs = lerobot.LeRobotDataset("local/sample", root=root).hf_dataset
    theirs = theirs.with_format(None)  # as tensors, FP64 would come back as FP32
    data, start = read_lerobot(root), 0
    assert len(theirs) == sum(e.length for e in data.episodes.values()) == 63
    for episode, found in data.episodes.items():
        clock = {"dt": data.dt, "dt_unit": "s"}
        with new_replica(tmp_path / "raw", f"{episode}", **clock) as replica:
            frames = lerobot_to_raw(data, episode, replica)
        rows = theirs[start : start + found.length]
        assert {int(i) for i in rows["episode_index"]} == {episode}
        for name in frames.array_keys():
            stacked = np.stack([np.asarray(v) for v in rows[name]])
            np.testing.assert_array_equal(frames[name][:], stacked)
        start += found.length


def test_a_saved_mujoco_run(tmp_path: Path) -> None:
    """A run long enough for MuJoCo's own clock to drift is taken as regular."""
    mujoco, h5py = (pytest.importorskip(m) for m in ("mujoco", "h5py"))
    body = '<body><joint axis="0 1 0"/><geom size=".1" pos="0 0 -1"/></body>'
    model = mujoco.MjModel.from_xml_string(f'<mujoco><option timestep="0.002"/><worldbody>{body}</worldbody></mujoco>')
    state, steps = mujoco.MjData(model), 100_000
    state.qpos[0] = 1
    kept = {k: np.empty((steps, n)) for k, n in (("time", 0), ("qpos", 1), ("qvel", 1))}
    kept["time"] = np.empty(steps)
    for i in range(steps):
        for name, x in kept.items():
            x[i] = getattr(state, name)
        mujoco.mj_step(model, state)
    with h5py.File(tmp_path / "run.h5", "w") as f:
        for name, x in kept.items():
            f[name] = x
    clock = {"dt": model.opt.timestep, "dt_unit": "s"}
    with (
        h5py.File(tmp_path / "run.h5") as f,
        new_replica(tmp_path / "raw", "a", **clock) as replica,
    ):
        hdf5_to_raw(f, replica, {"qpos": "qpos", "qvel": "qvel"}, time="time")
    assert replica["signals"].attrs.asdict() == {"every": 1, "offset": 0}
    np.testing.assert_array_equal(replica["signals/qpos"][:], kept["qpos"])
