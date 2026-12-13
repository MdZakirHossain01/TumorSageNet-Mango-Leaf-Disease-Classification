"""TumorSageNet reproduction package.

Reproducible implementation and scientific audit of Ghosh et al.,
"TumorSageNet CNN hybrid architecture enables accurate detection of mango
leaf pathologies", Scientific Reports 16, 11033 (2026),
https://doi.org/10.1038/s41598-026-40944-2.

Nothing in this package contains or generates the paper's reported numbers.
Published values live in ``references/`` and are only ever compared, never
copied into measured outputs.
"""

__version__ = "0.1.0"

PAPER_DOI = "10.1038/s41598-026-40944-2"
PAPER_AUTHORS = (
    "Hritwik Ghosh",
    "Irfan Sadiq Rahat",
    "Md Zakir Hossain",
    "Md. Mintajur Rahman Emon",
    "Shashi Kant",
    "Md. Maniruzzaman",
)

__all__ = ["__version__", "PAPER_DOI", "PAPER_AUTHORS"]
