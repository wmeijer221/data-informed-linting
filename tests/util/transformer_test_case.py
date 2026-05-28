from typing import Type, Union, get_args, get_origin as get_origin_type

import astroid
import astroid.nodes as nodes

from functools import partial


class TransformerTestCase:
    def _apply_transform(self, source: str, transformer) -> str:
        """Helper to transform source code using a specific transformer."""
        module = astroid.parse(source, apply_transforms=False)

        # Manually register transforms for the duration of the test
        registrations = transformer.get_registrations()

        # We wrap the callbacks to pass the node as a keyword argument 'node',
        # because the trace_new_nodes decorator explicitly requires it.
        def wrapped_callback(cb, node):
            result = cb(node=node)
            return result

        registered = list()
        for ConcreteNodeNGType, callback in registrations:
            if isinstance(ConcreteNodeNGType, Type) and issubclass(ConcreteNodeNGType, nodes.NodeNG):
                _cb = partial(wrapped_callback, callback)
                astroid.MANAGER.register_transform(ConcreteNodeNGType, _cb)
                registered.append((ConcreteNodeNGType, _cb))
            else:
                # Registers unions of types.
                origin_type = get_origin_type(ConcreteNodeNGType)
                if not (origin_type is Union or str(origin_type) == "<node: Union>"):
                    raise ValueError(f"Expected Union[Type[NodeNG]], received {origin_type}")
                unified_types = get_args(ConcreteNodeNGType)
                for InnerConcreteNodeNGType in unified_types:
                    if not issubclass(InnerConcreteNodeNGType, nodes.NodeNG):
                        raise ValueError(f"Expected Type[NodeNG], received {InnerConcreteNodeNGType}")

                    _cb = partial(wrapped_callback, callback)
                    astroid.MANAGER.register_transform(InnerConcreteNodeNGType, _cb)
                    registered.append((InnerConcreteNodeNGType, _cb))

        # for node_type, callback in registrations:
        #     _cb = partial(wrapped_callback, callback)
        #     astroid.MANAGER.register_transform(node_type, _cb)
        #     registered.append((node_type, _cb))

        try:
            # Trigger the transformation
            module = astroid.MANAGER.visit_transforms(module)
            transformed_source = module.as_string()
            return transformed_source
        finally:
            # Clean up registrations to avoid affecting other tests
            for node_type, callback in registered:
                astroid.MANAGER.unregister_transform(node_type, callback)
