from .base_pool import BaseOperatorPool


class OperatorPoolCEO(BaseOperatorPool):
    """The pool used in ceo-adapt-vqe."""

    def __init__(self, hamiltonian):
        super().__init__(hamiltonian)
        """ Devrait faire quelque chose avec le hamitlonien impliquant les operateurs. """
