IS_GENERATOR_FLAG = "_is_data_generator"
GENERATOR_DATASET_NAME = "_generated_dataset_name"
GENERATOR_DATASET_FILE_NAME = "_generated_dataset_file_name"


def is_data_generator(dataset_name: str, dataset_file_name: str | None = None):
    """
    Decorator for data generator functions. Used to automatically detect
    these functions and call them on-demand.

    Parameters
    ----------
    dataset_name : str
        Name for the dataset produced by the generator.
        This must be different from other generators.

    dataset_file_name : str
        A filename (without path) where the dataset may be saved.
        This can be used by data management tooling to verify
        whether the generated dataset already exists.

    Returns
    -------
    Callable
        A decorated function with additional attributes for identification
        and metadata.
    """
    if dataset_file_name is None:
        dataset_file_name = f"{dataset_name}.csv"

    def decorator(func):
        setattr(func, IS_GENERATOR_FLAG, True)
        setattr(func, GENERATOR_DATASET_NAME, dataset_name)
        setattr(func, GENERATOR_DATASET_FILE_NAME, dataset_file_name)
        return func

    return decorator
