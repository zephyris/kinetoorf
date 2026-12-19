"""kinetoorf: Probabilistic gene annotation and mRNA boundary prediction for kinetoplastid genomes."""

from kinetoorf.api import AnnotationResult, annotate_genome

__version__ = "1.0.0"
__all__ = ["AnnotationResult", "annotate_genome", "__version__"]
