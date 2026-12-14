# Charge and stationarity targets

For charge labels, choose `model=qeq task/outputs=energy_force_charge`.
The target is `atomic_charge` in elementary charges. The existing
`energy_force_residual` preset still selects the residual-force penalty.

## Torch point-charge option

For a stationarity penalty on fully periodic training data, use the
`qeq_stationarity` model. It expects a complete, precomputed neighbor
list. Converge the real-space cutoff for your system. The example uses
13.2 Å with the default Ewald screening parameter of 0.4 per Å.

```sh
curator-train model=qeq_stationarity data.datapath=training.traj \
  data.cutoff=13.2 task/outputs=energy_force_charge_residual
```

Use `task/outputs=energy_force_chemical_potential_residual` for training
without charge labels. Set `+task.loss_weights.chemical_potential_residual`
to control the penalty weight. Charges are projected to the requested
per-system total (zero by default) using inverse hardness weights. Each
chemical potential is compared with the mean of its own structure. The
loss divides the residual by the energy scale and averages its square
over active atoms. Padding and masked replicas do not contribute.

The point-charge Ewald term includes a uniform neutralizing background
in this preset. `GlobalRescaleShift` adds the physical QEq energy and
the fixed-charge Ewald force to the short-range predictions. The force
holds predicted charges fixed, so away from charge stationarity it can
differ from the negative derivative of the full predicted energy.
This preset supports energy, forces, charges and the scalar penalty.
The JAX `qeq` model uses its own Gaussian charge solver and rejects the
Torch stationarity option.
