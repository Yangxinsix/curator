from ase.calculators.calculator import Calculator, all_changes
from curator.data import AseDataReader, Transform
from curator.utils import load_models
from curator.data.torch_neighbors import prepared_graph
from curator.simulate._neighbors import torch_graphs, torch_inputs
from curator.layer import find_layer_by_name_recursive
from curator.model import EnsembleModel
from curator.model.adapter import ASECalculatorAdapter
import ase
import numpy as np
import torch
from typing import Optional, List, Union

class MLCalculator(Calculator):
    """Adapt a potential to ASE, selecting a live neighbor backend.

    With the default graph builder, neighbor_backend="auto" uses native CUDA
    for a supported CUDA model and CPU elsewhere. A custom graph transform
    remains authoritative. Use "cpu" or "cuda" to request a specific builder.
    """
    implemented_properties = ["energy", "forces", "stress"]
    def __init__(
        self,
        model: Union[torch.nn.Module, List[str], str, List[torch.nn.Module]],
        cutoff: Optional[float] = None,
        compute_neighbor_list: bool = True,
        transforms: Optional[List[Transform]] = None,
        energy_scale: float = 1.0,
        forces_scale: float = 1.0,
        stress_scale: float = 1.0,
        device=None,
        neighbor_backend: str = "auto",
        **kwargs
    ) -> None:
        super().__init__(**kwargs)
        model_like = load_models(model, device=device)
        self.model = EnsembleModel(model_like) if len(model_like) > 1 else model_like[0]
        self.model.eval()
        parameter = next(self.model.parameters(), None)
        self.model_device = parameter.device if parameter is not None else torch.device(device or "cpu")
        # ASE-backed providers build their own graphs directly from the atoms.
        if isinstance(self.model, ASECalculatorAdapter):
            compute_neighbor_list = False
            if cutoff is None:
                cutoff = self.model.representation.cutoff
        if cutoff is None:
            cutoff = find_layer_by_name_recursive(self.model, "cutoff")
        if cutoff is None:
            cutoff = find_layer_by_name_recursive(self.model, "r_max")
        if compute_neighbor_list and cutoff is None:
            raise ValueError("Set cutoff explicitly for a model without cutoff or r_max.")
        transforms = list(transforms or ())
        self._neighbors, self._device_neighbors = torch_graphs(
            self.model, self.model_device, cutoff, neighbor_backend,
            compute=compute_neighbor_list, transforms=transforms,
        )
        self.ase_data_reader = AseDataReader(
            float(cutoff) if cutoff is not None else None,
            compute_neighbor_list=False,
            transforms=transforms,
            default_dtype=(parameter.dtype if parameter is not None and parameter.is_floating_point()
                           else torch.get_default_dtype()),
        )
        self.energy_scale = energy_scale
        self.forces_scale = forces_scale
        self.stress_scale = stress_scale

    def _convert_to_cpu(self, tensor):
        tensor = tensor.detach().cpu()
        if tensor.ndimension() == 0:
            return tensor.item()
        elif tensor.numel() == 1:
            return tensor.item()
        else:
            return tensor.squeeze().numpy()

    def _process_results(self, results):
        processed_results = {}
        for key, value in results.items():
            if isinstance(value, torch.Tensor):
                processed_results[key] = self._convert_to_cpu(value)
            elif isinstance(value, dict):
                processed_results[key] = self._process_results(value)
            else:
                processed_results[key] = value
        return processed_results

    def calculate(
            self, 
            atoms: ase.Atoms =None, 
            properties: list = ["energy", "forces", "stress"], 
            system_changes: list = all_changes,
            ) -> None:
        """
        Calculate atomic properties using ML model.
        Args:
            atoms (ase.Atoms): ASE atoms object.
            properties (list of str): do not use this, no functionality
            system_changes (list of str): List of changes for ASE.
        """
        # First call original calculator to set atoms attribute
        # (see https://wiki.fysik.dtu.dk/ase/_modules/ase/calculators/calculator.html#Calculator)
        if atoms is not None:
            self.atoms = atoms.copy()
        self.results = {}

        # Convert atoms to model inputs
        model_inputs = self.ase_data_reader(self.atoms)
        model_inputs = torch_inputs(model_inputs, self.model_device, self._neighbors, self._device_neighbors)
        with prepared_graph(model_inputs):
            outputs = self.model(model_inputs)
        self.results = self._process_results(outputs)

        # calculate stress if get virial
        if "virial" in self.results and "stress" not in self.results:
            self.results["stress"] = - self.results["virial"] / self.atoms.get_volume()

        # Convert outputs to calculator format
        if "energy" in self.results:
            self.results["energy"] *= self.energy_scale
        if "forces" in self.results:
            self.results["forces"] = self.results["forces"].reshape(-1, 3) * self.forces_scale
        if "stress" in self.results:
            self.results["stress"] *= self.stress_scale

class EnsembleCalculator(Calculator):
    """ Ensemble calulator for ML models used for ASE applications """
    implemented_properties = ["energy", "forces", "stress"]

    def __init__(
        self,
        models: list,
        cutoff: Optional[float] = None,
        energy_scale: int =1.0,
        forces_scale: int =1.0,
#        stress_scale=1.0,
        **kwargs
    ) -> None:
        super().__init__(**kwargs)
        """ Provide a list of ML models to calculate various atomic properties using ASE.

        Args:
            models (list): list of ML models 
            cutoff (float): cutoff radius
            energy_scale (float, optional): energy scale. Defaults to 1.0.
            forces_scale (float, optional): forces scale. Defaults to 1.0.
        
        """
        self.models = models
        if hasattr(models[0], 'parameters'):
            self.model_device = next(models[0].parameters()).device
        else:
            self.model_device = models[0]['device']
        self.ase_data_reader = AseDataReader(cutoff if cutoff is not None else models[0].representation.cutoff)
        self.energy_scale = energy_scale
        self.forces_scale = forces_scale
#        self.stress_scale = stress_scale

    def calculate(
            self, 
            atoms=None, 
            properties: list =["energy"], 
            system_changes: list =all_changes):
        """
        Args:
            atoms (ase.Atoms): ASE atoms object.
            properties (list of str): do not use this, no functionality
            system_changes (list of str): List of changes for ASE.
        """
        # First call original calculator to set atoms attribute
        # (see https://wiki.fysik.dtu.dk/ase/_modules/ase/calculators/calculator.html#Calculator)
        if atoms is not None:
            self.atoms = atoms.copy()       

        # Convert atoms to model inputs
        model_inputs = self.ase_data_reader(self.atoms)
        model_inputs = {
            k: v.to(self.model_device) for (k, v) in model_inputs.items()
        }

        # Run models
        predictions = {'energy': [], 'forces': []}
        for model in self.models:
            model_results = model(model_inputs)
            predictions['energy'].append(model_results["energy"][0].detach().cpu().numpy().item() * self.energy_scale)
            predictions['forces'].append(model_results["forces"].detach().cpu().numpy() * self.forces_scale)

        # Convert outputs to calculator format
        results = {"energy": np.mean(predictions['energy'])}
        results["forces"] = np.mean(np.stack(predictions['forces']), axis=0)

        # Calculate ensemble variance
        ensemble = {
            'energy_var': np.var(predictions['energy']),
            'forces_var': np.var(np.stack(predictions['forces']), axis=0),
            'forces_l2_var': np.var(np.linalg.norm(predictions['forces'], axis=2), axis=0),
        }

        # Save ensemble results
        results['ensemble'] = ensemble

        self.results = results
