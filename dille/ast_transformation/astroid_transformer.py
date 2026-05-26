from typing import Type, Tuple
from collections.abc import Sequence, Callable

from astroid.nodes import NodeNG


TransformerMethod = Callable[[NodeNG], NodeNG]
TransformerRegistration = Tuple[Type[NodeNG], TransformerMethod]


class AstroidTransformer:
    def get_registrations(self) -> Sequence[TransformerRegistration]:
        raise NotImplementedError()
