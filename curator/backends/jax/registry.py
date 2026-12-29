"""Allowed Curator model selectors. Importing this module needs neither Torch nor JAX."""

TARGETS = {
    "curator.model.Painn": "painn",
    "curator.model.MACE": "mace",
    "curator.model.Nequip": "nequip",
    "curator.model.dpa4c.DPA4C": "dpa4c",
    "curator.model.mtp.MTP": "mtp",
    "curator.model.nep.NEP": "nep",
    "curator.model.AllegroRepresentation": "allegro",
    "curator.model.ESENRepresentation": "esen",
}


def model_name(model):
    target = model["representation"].get("_target_", "curator.model.Painn")
    if target not in TARGETS:
        raise ValueError(f"Unsupported JAX model.representation {target!r}")
    modules = model.get("output_modules", [])
    for module in modules.values() if isinstance(modules, dict) else modules:
        if module.get("_target_") == "curator.layer.ChargeEquilibration":
            if TARGETS[target] != "painn":
                raise ValueError("JAX model=qeq requires the PaiNN representation")
            return "qeq"
    return TARGETS[target]
