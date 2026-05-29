from typing import Type, Tuple, TypeAlias, Union, Optional
from collections.abc import Iterable, Callable
import logging

from astroid.nodes import NodeNG

logger = logging.getLogger(__name__)


NodeNGType: TypeAlias = Type[NodeNG]
TransformerMethod: TypeAlias = Callable[[NodeNG], NodeNG]
TransformerRegistration = Tuple[Union[NodeNGType, Union[NodeNGType]], TransformerMethod]


class AstroidTransformer:
    def __init__(self):
        self.__additional_transformer_callback: Optional[Callable[[TransformerRegistration], None]] = None

    def get_registrations(self) -> Iterable[TransformerRegistration]:
        raise NotImplementedError()

    def set_register_additional_transformer_callback(self, callback: Callable[[TransformerRegistration], None]):
        self.__additional_transformer_callback = callback

    def _register_additional_transformer(self, registration: TransformerRegistration):
        """Allows you to register addtional transformations on the fly."""
        if self.__additional_transformer_callback is None:
            raise ValueError("Cannot add transformer when `_additional_transformer_callback` is not set.")
        logger.info(f"Adding additional transformer registration: '{registration}'.")
        self.__additional_transformer_callback(registration)
