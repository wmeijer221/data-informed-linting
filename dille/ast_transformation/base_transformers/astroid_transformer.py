from typing import Type, Optional, Set
from collections.abc import Iterable, Callable
import logging

from astroid.nodes import NodeNG

from dille.ast_transformation.types import TransformerRegistration

logger = logging.getLogger(__name__)


class AstroidTransformer:
    def __init__(self, *args, **kwargs):
        self.__additional_transformer_callback: Optional[Callable[[TransformerRegistration], None]] = None
        self.__additional_transformation_types: Set[Type[NodeNG]] = set()

    def get_initial_registrations(self) -> Iterable[TransformerRegistration]:
        raise NotImplementedError()

    def set_register_additional_transformer_callback(self, callback: Callable[[TransformerRegistration], None]):
        self.__additional_transformer_callback = callback

    def _register_additional_transformer(self, registration: TransformerRegistration) -> bool:
        """
        Allows you to register one additional transformation for a specified node type.
        Returns True if the transformation was added, and False otherwise.
        """
        # TODO: Improve uniqueness identification; currently, it's based on type,
        # but it could be based on type + callback.
        if self.__additional_transformer_callback is None:
            raise ValueError("Cannot add transformer when `_additional_transformer_callback` is not set.")
        NodeNGType = registration[0]
        if NodeNGType not in self.__additional_transformation_types:
            # Adds the registration if the type wasn't registered before.
            self.__additional_transformation_types.add(NodeNGType)
            logger.info(f"Adding additional transformer registration: '{registration}'.")
            self.__additional_transformer_callback(registration)
            return True
        return False
