#!/usr/bin/env bash
# Rebuild the reference run: 221 waters at constant pressure, with PLUMED attached.
# Needs gmx (2025 or later) and libplumedKernel.so. Results differ in detail each time.
set -euo pipefail
cd "$(dirname "$0")"
export PLUMED_KERNEL="${PLUMED_KERNEL:?path to libplumedKernel.so}"
printf '%s\n' '#include "oplsaa.ff/forcefield.itp"' '#include "oplsaa.ff/spce.itp"' \
  '[ system ]' 'water' '[ molecules ]' > topol.top
work="$(mktemp -d)"
gmx -nobackup solvate -cs spc216.gro -box 2 2 2 -o "$work/w.gro" -p topol.top
printf '%s\n' 'integrator = steep' 'nsteps = 200' 'rcoulomb = 0.8' 'rvdw = 0.8' > "$work/min.mdp"
gmx -nobackup grompp -f "$work/min.mdp" -c "$work/w.gro" -p topol.top -o "$work/min.tpr" -po "$work/x.mdp" -maxwarn 1
gmx -nobackup mdrun -s "$work/min.tpr" -c conf.gro -o "$work/min.trr" -e "$work/min.edr" -g "$work/min.log" -nt 2
gmx -nobackup grompp -f md.mdp -c conf.gro -p topol.top -o md.tpr -po mdout.mdp -maxwarn 2
gmx -nobackup mdrun -s md.tpr -x md.xtc -o md.trr -c "$work/md.gro" -e "$work/md.edr" -g "$work/md.log" -cpo "$work/md.cpt" -nt 2 -plumed plumed.dat
rm -f PLUMED.OUT step*.pdb
