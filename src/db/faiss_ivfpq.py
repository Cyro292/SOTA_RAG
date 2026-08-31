"""Persistent approximate-search FAISS IVF-PQ database."""

from typing import Any

from .faiss import FaissDatabase


class FaissIVFPQDatabase(FaissDatabase):
    """Search vectors approximately with an IVF product-quantization index."""

    def __init__(
        self,
        path: str,
        name: str,
        nlist: int,
        m: int,
        nbits: int,
        nprobe: int,
    ) -> None:
        if min(nlist, m, nbits, nprobe) <= 0:
            raise ValueError("IVF-PQ parameters must be positive")
        self.nlist = nlist
        self.m = m
        self.nbits = nbits
        self.nprobe = nprobe
        super().__init__(path, name)

    def _build_index(self, matrix: Any) -> Any:
        dimensions = int(matrix.shape[1])
        if dimensions % self.m != 0:
            raise ValueError("vector dimensions must be divisible by the PQ subquantizers")

        vector_count = int(matrix.shape[0])
        effective_nlist = min(self.nlist, vector_count)
        minimum_training_size = 39 * max(effective_nlist, 2**self.nbits)
        if vector_count >= minimum_training_size:
            training = matrix[:minimum_training_size]
        else:
            repetitions = (minimum_training_size + vector_count - 1) // vector_count
            training = self._numpy.tile(matrix, (repetitions, 1))[:minimum_training_size]

        quantizer = self._faiss.IndexFlatIP(dimensions)
        index = self._faiss.IndexIVFPQ(
            quantizer,
            dimensions,
            effective_nlist,
            self.m,
            self.nbits,
            self._faiss.METRIC_INNER_PRODUCT,
        )
        index.train(training)
        index.add(matrix)
        index.nprobe = min(self.nprobe, effective_nlist)
        return index
