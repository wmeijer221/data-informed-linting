from typing import Type, Tuple, TypeAlias, Union
from collections.abc import Sequence, Callable

from astroid.nodes import NodeNG


NodeNGType: TypeAlias = Type[NodeNG]
TransformerMethod: TypeAlias = Callable[[NodeNG], NodeNG]
TransformerRegistration = Tuple[Union[NodeNGType, Union[NodeNGType]], TransformerMethod]


class AstroidTransformer:
    def get_registrations(self) -> Sequence[TransformerRegistration]:
        raise NotImplementedError()
