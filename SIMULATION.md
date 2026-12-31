# Simulation data: GROMACS, PLUMED and the rest

31/12/2026. How the files of an atomistic simulation enter and leave the array-data formats of `SPECIFICATION.md`. The rules were checked against the source of GROMACS and PLUMED, and against the programs themselves (GROMACS 2026.3 and 2026.4, PLUMED 2.10.3, mlcolvar 1.3.1). OpenMM runs go into raw as they are computed: `DATASETS.md`.

**In one line:** the files that defined a run are kept byte for byte, its outputs become arrays on one clock, and data leaves as a PLUMED COLVAR file (variables) or an `.xtc` file (atoms).

## 1. What each file is for

| File | Role | What happens to it |
|---|---|---|
| `.mdp`, `mdout.mdp` | Configuration | Kept as is. Read into `Mdp`, and JSON |
| `plumed*.dat` | Configuration | Kept as is. Read into `Plumed`, and JSON |
| `.tpr` | Everything GROMACS ran: topology, parameters, start | Kept as is. Atoms and bonds read for the trajectory |
| `COLVAR*` | Data: variables over time | To raw and back, `malleate.colvar` |
| `.xtc`, `.trr` | Data: atoms over time | To raw, and back as `.xtc`, `malleate.trajectory` |
| `.gro`, `.pdb` | One structure | No use as input. Keep it if the run needs it. A `.gro` is written beside an exported `.xtc` |
| `.top`, `.itp` | Topology as text | The same: the `.tpr` holds the compiled result |
| `.rtp`, `.hdb`, `.tdb`, `.r2b`, `.arn`, `.atp`, `.vsd`, `watermodels.dat` | Databases of `gmx pdb2gmx` | Ignored |

"Kept as is" means a sealed array of bytes inside the replica: `write_file(group, path)`, and `read_file(array)` to get the file back. It works for any small file that is not empty, so nothing needs a parser just to be preserved.

**Keep both the `.tpr` and `mdout.mdp`.** A run whose input leaves the random seeds open draws them, and each is recorded in one place only: the thermostat's in the `.tpr`, that of the initial velocities in `mdout.mdp`.

## 2. One run, one replica

All outputs of a run go into one replica, on one clock. Positions and collective variables then meet in the same windows.

```python
import math
from pathlib import Path

from malleate.colvar import colvar_to_raw
from malleate.configs import Mdp, Plumed
from malleate.rawstore import new_replica, write_file
from malleate.trajectory import trajectory_to_raw

run = Path("reference")
mdp = Mdp.parse((run / "md.mdp").read_text())
plumed = Plumed.parse((run / "plumed.dat").read_text())
step = mdp.number("dt")  # ps
every = math.gcd(int(mdp["nstxout-compressed"]), plumed.strides()["COLVAR"])

with new_replica("raw.zarr", "water1", dt=every * step, dt_unit="ps") as replica:
    inputs = replica.create_group("inputs")
    for name in ("md.mdp", "mdout.mdp", "plumed.dat", "md.tpr"):
        write_file(inputs, run / name)
    trajectory_to_raw(run / "md.tpr", run / "md.xtc", replica, selection="all", timestep=step)
    colvar_to_raw(run / "COLVAR", replica, attributes={"d1": {"units": "nm"}})
```

```
water1/                    dt 0.02, dt_unit ps
  inputs/                  md.mdp  mdout.mdp  plumed.dat  md.tpr   (bytes)
  particles/               every 5: positions, box
  colvar/                  every 1: d1, d2.x, phi, c, r.bias
  topology/                bonds, masses, charges, resids
```

- **The base step** is the longest one that all outputs share. The configurations give it, as above. Each importer places its file on that clock and refuses a file that does not fit, so a wrong `dt` cannot pass. The exception is a trajectory whose FP32 times are too coarse to tell, late in a long run: pass `timestep`.
- **A run that does not start at time 0** needs `t0=`, the time of step 0.
- **Straight to safetensors** means a raw store in memory: pass `zarr.open_group(zarr.storage.MemoryStore(), mode="a")` in place of the path, then `build_pack`. There is no second route, because the checks live in the first.
- **Splits** stay lists of replicas (`Splits`, section 2 of `SPECIFICATION.md`). Runs that continue one another belong to the same list: `new_replica(..., continues="run-0")` notes it, and `families` goes by that.
- **Biased runs** do not sample the unbiased dynamics. Import the bias columns, such as `r.bias`, and do not mix biased and unbiased runs by accident.

**The alignment is physical, not assumed.** In the reference run, a distance computed from the stored positions agrees with the one that PLUMED printed at the same step within 0.0011 nm for the `.xtc`, which is its rounding, and in all six printed decimals for the `.trr`. One frame off, they differ by up to 0.156 and 0.198 nm.

## 3. Configurations

**The kept file is the truth.** It goes back to the simulator unchanged. The dataclasses are a view of it, for three uses: querying, comparing, and editing.

```python
from malleate.configs import from_json, to_json

text = to_json(plumed)  # bytes, indented JSON
assert from_json(text) == plumed  # strict: unknown, missing or mistyped fields raise
Path("plumed2.dat").write_text(plumed.render())  # for an edited copy
```

| Class | Fields | JSON |
|---|---|---|
| `Mdp` | `options: dict[str, str]` | `{"options": {"dt": "0.002", ...}, "kind": "mdp"}` |
| `Plumed` | `actions: tuple[Action, ...]` | `{"actions": [...], "kind": "plumed"}` |
| `Action` | `name`, `label`, `options: dict[str, str]`, `flags` | `{"name": "TORSION", "label": "phi", "options": {"ATOMS": "1,4,7,10"}, "flags": []}` |
| `Splits` | `train`, `eval`, `test` | `{"train": [...], "eval": [...], "test": [...], "kind": "splits"}` |

- **Frozen standard dataclasses**, converted by `msgspec`, which Zarr already installs.
- **Values stay text.** Their types are known only to the program that reads them. `Mdp.number` converts on request.
- **Two guarantees**, both tested: `parse(render(x)) == x`, and the simulator sees no difference. `grompp` resolves the same parameters from the original file and from the one that went through JSON, and PLUMED writes the same output, byte for byte.
- **A new format** needs a frozen dataclass with a `kind`, `parse` and `render`, and one entry in `KINDS`.

### MDP

[Options](https://manual.gromacs.org/current/user-guide/mdp-options.html); parser in [`readinp.cpp`](https://github.com/gromacs/gromacs/blob/v2026.3/src/gromacs/fileio/readinp.cpp).

- `key = value`, with comments after `;`. Everything after the first `=` is the value.
- Keys ignore case, `-` and `_`: `Tcoupl`, `t-coupl` and `tcoupl` are one option. JSON keeps the lower-case spelling with `-`.
- **A key given twice is an error**, in any spelling. The last one does not win.
- An `Mdp` built or edited by hand holds keys in that spelling, and values without blanks around them.
- An empty value means the default, and is left out. So are options that the file never mentions: for the full set, read `mdout.mdp`.
- If only the `.tpr` survives: `gmx dump -s run.tpr -om run.mdp`, then parse the lines that contain `=`.

### PLUMED input

[Syntax](https://www.plumed.org/doc-v2.10/user-doc/html/_syntax.html); parser in [`Tools.cpp`](https://github.com/plumed/plumed2/blob/v2.10.3/src/tools/Tools.cpp).

- One action per line: `label: ACTION KEY=value FLAG`, or `LABEL=` as a keyword. Names, keywords and flags ignore case, and are kept in capitals. `#` starts a comment, and nothing after `ENDPLUMED` is read.
- `ACTION ...` opens a block that ends at a line starting with `...`.
- Braces protect blanks, `SWITCH={RATIONAL R_0=0.35}`, and may span lines only inside such a block.
- An action that PLUMED would read back as another, such as one with `#` in a value, cannot be built.
- The parser knows the form of the language, not the keywords of any action. It therefore reads custom actions such as `PYTORCH_MODEL_BIAS` too.
- `INCLUDE` is kept as an action and not followed. Keep the included files as well, and the models or reference structures that keywords point to.

## 4. Data

### COLVAR

The definition is PLUMED's own reader, [`IFile.cpp`](https://github.com/plumed/plumed2/blob/v2.10.3/src/tools/IFile.cpp).

| In the file | In raw |
|---|---|
| `#! FIELDS time a b` | One variable per column, FP64, shape `(time,)`, in the group `colvar` |
| `time`, in ps | `every` and `offset` of the group; not stored. If the input has `UNITS TIME=...`, pass `time_unit` |
| `#! SET min_phi -pi`, `max_phi pi` | `range=[-π, π]` and `reduce="circular"` |
| Units | Not in the file. Pass them in `attributes` |

- **Many columns, one array:** `variables={"descriptors": ["d1", "d2"]}` gives shape `(time, 2)`, with the names in `fields`. Periodic and other columns cannot share one.
- **Restarts.** A restarted run repeats the header, and the rows since its checkpoint: one duplicated row even after a clean stop. The later rows are kept. A repeat without a new header is refused.
- **A line cut short** is dropped with a warning. A killed run leaves half a number at the end of the file, which would read as a whole one, and PLUMED appends the header of the run that goes on to that same line.
- **`NAN` in capitals** is a gap, as `raw_to_colvar` writes it, value by value. PLUMED's own `nan` and `inf` are kept as they are, without a mask, and stop a pack. A variable that has both gaps and such values is refused.
- **Refused:** missing or irregular times, rows with too few or too many columns, a header that changes. Files of the same grammar without a regular clock, such as OPES kernels, therefore do not pass.
- **Averaging:** other columns get no `reduce`. Declare it where a mean makes sense.

### Trajectories

`trajectory_to_raw` reads `.xtc` and `.trr` with [MDAnalysis](https://docs.mdanalysis.org/), and atoms and bonds from the `.tpr`. It writes `particles/positions` and `particles/box` in nm. `velocities` (nm/ps) and `forces` (kJ/(mol nm)) follow if every frame has them; a file in which only some do is refused.

- **Laboratory frame.** Nothing is centred or rotated.
- **Whole and continuous.** In every frame, each molecule is made whole, bond by bond, also if it is longer than the box. It then takes the periodic image nearest to its place in the frame before, by the mean of all its atoms, selected or not. So a molecule that crosses the box moves on in one piece, however much it turns or changes shape. Every bond is checked in every frame.
- **Nearest in distance,** in boxes of any shape. Rounding box fractions finds the nearest image in a rectangular box only: in a rhombic dodecahedron it is wrong for 29% of random moves, and a step of 1.80 nm in a box of 5 nm was stored as 3.94 nm. The search was compared with brute force in 43 boxes (`checks/results/lattice.txt`).
- **Virtual sites** without a bond, such as the fourth of a TIP4P water, belong to the first bonded atom of their residue.
- **Other topologies than a `.tpr`** work if they list all bonds, also those between residues. A PDB file usually does not. It is refused, if there is a box, when a selected residue of several atoms has no bond at all. **Bonds that are missing between residues go unnoticed,** and so do those of beads, one per residue: each piece is then followed by itself, and may end up in another image than its neighbour.
- **Only whole box vectors are added.** Values that need none keep their bits. Wrapping the positions gives the file's own back if all its atoms lay in the box, which a file does not promise: in the reference run, 2% do not. MDAnalysis's `NoJump` finds the same images, but changes the last digits of 32.5% of the values in the reference run, against none here. That also compresses worse: 5.66 against 5.18 bytes per atom per frame.
- **Limit: half a box between two frames.** A frame of an `.xtc` or `.trr` file holds positions and the box, but not how often a molecule has crossed it, and GROMACS puts positions back into the box as it runs: in a gas whose atoms had travelled up to 40 nm, all of them lay between -0.09 and 4.10 nm in a box of 4 nm (`checks/results/crossings.txt`). So the file tells a move only up to whole box vectors, and the nearest image is taken. That is the likeliest one, and the wrong one if the molecule really went more than half way to a neighbouring image.
- **What a mistake does to the data.** Nothing looks odd. A molecule that went 0.6 box lengths one way is stored as having gone 0.4 the other way, and lies a whole box vector off from then on, unless a later mistake happens to undo it.
  - **Still right:** its place in the box, its shape, and every distance, angle and torsion within it; distances to other molecules by nearest image; the box, velocities and forces; and what PLUMED computed during the run.
  - **Wrong:** that displacement and every one that spans it, so also diffusion and velocities taken from positions; and distances to other molecules taken from the stored positions as they are.
  - **`verify` finds nothing,** since a seal covers what was stored. The simulation itself is not affected. Only a file with more frames of the same run puts the data right: import that one.
- **GROMACS's own tools have the same limit,** because they read the same file. `gmx trjconv -pbc nojump` took the same images in more than 99.8% of the values. With 12% of the moves wrong, `gmx msd` gave a diffusion coefficient of 74 instead of 114 (10⁻⁵ cm²/s).
- **How many were mistaken** is estimated in the attribute `expected_wrong_moves`, and from 1 on a warning says so. The estimate takes the moves of a molecule for normally distributed. Where they are, it was right within a quarter while fewer than 5% were wrong, also in the plane of a membrane, in a pore, and with bound molecules among free ones (`checks/results/wandering.txt`). **For real molecules it is too low,** because they go far a little more often than that, and the rarer the mistakes, the more it is: in GROMACS runs with known paths, water had 8 to 12 times as many as expected where 0.02% of the moves were wrong, 1.6 to 1.7 times at 0.3%, and 1.1 times from 1% on; a gas had 1.3 to 1.9 times as many (`checks/results/crossings.txt`). Read it as a lower bound.
- **What it misses:** molecules that are bound for a part of the time. Their long rests hide the few large moves: of 1,000 molecules that were free for a tenth of the time, 98 moves went wrong, and none was expected. Think of ions, ligands that unbind, and water in pockets. In runs of up to 400 frames it also misses a few molecules that move among many of the same size at rest, since only longer runs are judged molecule by molecule.
- **So look at `furthest_move` too,** the largest move that was stored, in lengths of the shortest box vector. No average hides it, and most wrong moves went only just too far, so they are stored as moves of about half a box. In those runs it was 0.33 or less where no move was wrong, and 0.57 or more where any was. Near 0.5 or above, distrust displacements over time.
- **Frames close enough** make mistakes rare. With a move per axis of 0.06 of the shortest box vector $L$, none of 1.4 million was wrong. At 0.1 $L$ it would be a few in a million for normally distributed moves, but was 20 in the gas, and 20 to 180 in water in a small box. So save at least every $(0.1 L)^2 / 2D$, and every $(0.06 L)^2 / 2D$ where displacements matter. In the adenylate kinase run, with $L$ = 8 nm, that is 94 and 34 ps for water, some 6 and 2 ns for the protein. Saved every 100 ps, 0.7 of its 99,756 moves of water are expected to be wrong, so rather two or three, and none of the protein. OpenMM hands out continuous positions, so `openmm_to_raw` has no such limit.
- **Constant pressure:** an atom $k$ boxes away from the first one inherits $k$ times the fluctuation of the box length. This [distorts diffusion in long runs](https://doi.org/10.1021/acs.jctc.3c00308), and not internal coordinates. Raw keeps the reversible form; another scheme can be computed from it and the box.
- **Chains** keep the arrangement of the first frame, which may put them in different images.
- **A deformed box** may be described by other vectors from one frame to the next, and nothing moves for it, as long as no vector leans by more than half of another between two frames. A box that shrinks or grows, by whatever factor, keeps its vectors, and molecules move with it.
- **The box** comes from MDAnalysis, which rebuilds it from lengths and angles: it is within 5e-7 nm of the file's. One that is not lower triangular would be stored rotated; GROMACS writes none.
- **No box,** as for a molecule in vacuum: positions are taken as they are, and `box` is absent.
- **Exact times.** These files store times in FP32, which is too coarse for a fine clock after a while. Pass `timestep`, the MD step, to compute them from the step numbers, checked against the file. Step 0 need not be at time 0 (`tinit`): the time that the file gives it is used if it is a whole number of steps, which FP32 tells up to some 4 ns at 2 fs. Later, pass it as `t0` of the replica.
- **Distances in `selection`** are in nm here, unlike elsewhere in MDAnalysis: `around 0.5 protein`.
- **MDAnalysis writes** a hidden `.NAME_offsets.npz` beside each trajectory that it opens, if it may.

Size on disk, in bytes per atom per frame, from an adenylate kinase run (47,681 atoms, 93% water):

| | Whole system | Protein only |
|---|---|---|
| Uncompressed FP32 | 12.00 | 12.00 |
| Zarr, default codec | 9.08 (2.62× XTC) | 8.49 (2.21×) |
| Zarr, byte shuffle and Zstd | 8.61 (2.49×) | 8.59 (2.24×) |
| **Zarr, FP32 and `PCodec`** | **4.28 (1.24×)** | **3.62 (0.95×)** |
| XTC | 3.46 | 3.83 |

These are positions as the `.xtc` holds them. Making them continuous costs space where many atoms cross: in the reference run, all water, 5.18 against 4.11 bytes.

- **Rounding is harmless in size,** but not for the torsions of small molecules. At GROMACS's default the error of an `.xtc` is 0.000289 nm RMS, exactly 0.001/√12, and FP64 adds nothing. That moves a backbone torsion by 0.3 to 0.5° RMS, and now and then by more than 1°. Where that matters, set `compressed-x-precision = 100000` in the `.mdp`, for a hundredth of it and, in a molecule of 22 atoms, a third more space, or record with OpenMM, which rounds nothing.
- **The attribute `precision`** of positions from an `.xtc` says how they were rounded, in units per nm: 1000 by default. In a file of several it is the lowest. Positions from a `.trr`, or of up to 9 atoms, are not rounded, and have none.
- **Water is often stripped** from the `.xtc` but not from the `.tpr`. Matching them needs a reduced topology (`gmx convert-tpr`).
- **Velocities cannot be recovered by differencing.** Frames are typically 1 to 100 ps apart, while the fastest bonds vibrate in about 10 fs.
- **Short lags are biased.** Positions of the protein alone are a projection of the full state, so they carry memory. It fades as the lag grows.

## 5. The way out

Two formats hand data, or a model's output, to simulation people. They divide the work:

| | Holds | Loses | For |
|---|---|---|---|
| **COLVAR** | Any variable over time, as named columns, with periodic ranges | Units and other attributes. Numbers read back exactly | Collective variables, descriptors, predictions of them |
| **`.xtc`**, with a `.gro` | Positions, box | Digits beyond 0.001 nm, or a finer `precision`, and every other variable | Atoms: viewers, analysis, PLUMED |

- **COLVAR first,** for three reasons. These people already load it: the surveyed archive holds 16 such files. It fits: its periodic domain is our `range`. And its grammar is three rules, checked against PLUMED itself.
- **`.xtc` for atoms,** although it was not among the surveyed files. COLVAR is text and suits up to some hundreds of columns. Every tool of the field reads `.xtc`.
- **Not `.gro` or `.pdb` with many frames:** the same rounding or the loss of time, as text. **Not `.tpr`:** it describes a run, and only GROMACS writes it.

Both exports check the seals while writing, refuse to overwrite, and leave no file if they fail. From a pack, go through `pack_to_raw(pack, store)`, into a store in memory or on disk.

### COLVAR

```python
from malleate.colvar import raw_to_colvar

raw_to_colvar(replica, "OUT", ["colvar/d1", "colvar/phi"])
```

- **Variables must share a clock.** Otherwise build a pack on a common one.
- **Columns** are named after `fields`, or `positions.0.2` for atom 0, component 2.
- **Numbers** are the shortest text that reads back to the same bits. Integers beyond 2^53 are exact in the text too, but PLUMED and `read_colvar` read FP64. True and false become 1 and 0. Times are in ps, whatever the replica's unit.
- **Gaps become `NAN`,** in capitals, also in integers: PLUMED cannot read the `nan` that it writes itself. A value that is not finite and not masked is refused.
- **The cost is size:** text takes 2.6 times the space of FP32.

### `.xtc`

```python
from malleate.trajectory import raw_to_xtc

raw_to_xtc(replica, "out.xtc", timestep=step)  # writes out.gro and out.xtc
```

- **The `.gro` file** holds the first frame and names the atoms, which an `.xtc` cannot. Viewers need the pair, above all when only a selection was imported. It is left out if the replica's topology does not describe these atoms.
- **Any positions in nm** can be written: `positions="model/positions"` for a prediction. A `box` beside them is used; without one, the file has none.
- **Rounding** is at most 0.0005 nm per component, plus that of FP32, which adds 0.00005 near 999 nm. It happens once. Importing the result and writing it again gives the same bytes.
- **`precision=100_000`** rounds to 0.00001 nm instead. Any number of units per nm up to 1,000,000 will do, and every reader takes it from the file. For alanine dipeptide, 1000, 100,000 and 1,000,000 take 7.8, 10.3 and 11.6 bytes per atom per frame, of the 12 of FP32. The `.gro` keeps its 0.001 nm.
- **Molecules stay whole and continuous,** so they may leave the box. `gmx trjconv -pbc mol` puts them back for viewing.
- **Frames carry their time** in ps, as FP32, and a step number: of the MD run if `timestep` is given, else of the replica.
- **Refused:** gaps, values that are not finite, units other than nm, also of the box, and anything beyond 999 nm, where a `.gro` has no room.
- **Refused as well: frames in which every atom is far from the one before it,** by more than 2,600,000 units: 2,600 nm at a precision of 1000, but 2.6 nm at 1,000,000, as for ions, or for one atom per residue in another order than that of the chain. MDAnalysis, which writes the file, garbles them without an error, by thousands of nm. GROMACS does not, and what it wrote is read rightly (`checks/results/xtc_limits.txt`). A finer precision than 1,000,000 would not fit into the format's 32 bits, and end the process.
- **Left out:** velocities, forces and every other variable.

The referees agree. `gmx check` and `gmx dump` read the steps, times and positions that were written. `grompp` prepares a run from the `.gro`, with every atom name matching. PLUMED computes the same variables from the returned trajectory as from the original.

### Speed

**COLVAR reading uses NumPy, writing uses Polars**, because that is what the timings say (MiB/s, one thread, 400,000 rows × 20 columns):

| | NumPy | pandas | Polars | This module |
|---|---|---|---|---|
| Read, PLUMED's default layout | 209 | 217 | 469 | 133 |
| Read, padded columns | 251 | 221 | needs cleaning first | 169 |
| Write FP64, exact | 22 | | | 148 |

This module spends the rest of its reading time on finding restarts. Polars is the fastest reader, but only for one layout. Cleaning the text for it cost more than NumPy's whole read, and a short row became nulls instead of an error. For files of many GiB in the default layout it would be worth a second path.

Trajectories of 663 atoms, one process, on a laptop in use: 1548 frames per second in, 15144 out (`checks/results/jumps.txt`).

## 6. Left alone

- **`.edr`** (energies): not in the surveyed files. PLUMED can print an energy into COLVAR.
- **`.top`, `.itp`, structures:** no parser. A program that needs them reads the kept file. If a force field must be loaded in Python, the survey found OpenMM correct and ParmEd wrong by 80 kJ/mol on this one.
- **HILLS, KERNELS, STATE** and other PLUMED files with the same grammar: `read_colvar` reads those with a `time` column, but only regular ones become variables.
