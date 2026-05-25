import astroid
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
        for node_type, callback in registrations:
            _cb = partial(wrapped_callback, callback)
            astroid.MANAGER.register_transform(node_type, _cb)
            registered.append((node_type, _cb))

        try:
            # Trigger the transformation
            module = astroid.MANAGER.visit_transforms(module)
            transformed_source = module.as_string()
            return transformed_source
        finally:
            # Clean up registrations to avoid affecting other tests
            for node_type, callback in registered:
                astroid.MANAGER.unregister_transform(node_type, callback)
