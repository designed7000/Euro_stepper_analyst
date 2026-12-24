"""The registered analysis modules: one line for each module."""

from esa.modules.contract import Module
from esa.modules.shot_dna.module import ShotDna

MODULES: list[Module] = [ShotDna()]
