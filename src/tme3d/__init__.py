"""tme3d: 3D histology of the tumour microenvironment.

Serial sections (multiplex immunofluorescence or probability maps) are aligned into a 3D
volume, tumour/immune/vessel compartments are segmented, and spatial TME features are
measured in true 3D (immune infiltration depth, inflamed / excluded / desert phenotype,
vessel proximity, tertiary-lymphoid-structure-like immune clusters), together with how
often a single 2D section would have misclassified the phenotype.
"""
from .io import load_stack, parse_channels
from .register import register_stack
from .segment import segment_compartment, detect_cells
from .features import tme_features, infiltration_profile, classify_phenotype
from .pipeline import run_sample
from .synthetic import make_synthetic_sample

__all__ = ["load_stack", "parse_channels", "register_stack", "segment_compartment", "detect_cells",
           "tme_features", "infiltration_profile", "classify_phenotype", "run_sample",
           "make_synthetic_sample"]
__version__ = "0.2.0"
