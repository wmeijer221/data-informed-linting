import pytest

from dille.exceptions.safe import safe, set_global_run_safe, create_shared_log_file, get_shared_log_file
from dille.exceptions import DilleException


def test_safe():
    set_global_run_safe(True)
    try:
        result = __generally_angry_method()
        assert result is None
    except DilleException:
        assert False, "This should not raise an exception"


def test_unsafe():
    set_global_run_safe(False)
    try:
        __generally_angry_method()
        assert False, "This should throw an exception"
    except DilleException:
        pass


@pytest.mark.order(1)
def test_write_to_automatically_created_file():
    @safe
    def __my_angry_method():
        raise DilleException('test_write_to_automatically_created_file')

    set_global_run_safe(True)
    __my_angry_method()
    log_file = get_shared_log_file()
    with open(log_file.name, 'r') as log_file:
        contents = log_file.read()
    assert len(contents) > 0
    assert "raise DilleException('test_write_to_automatically_created_file')" in contents
    return log_file.name


@pytest.mark.order(2)
def test_write_to_self_created_file():
    @safe
    def __my_angry_method():
        raise DilleException('test_write_to_self_created_file')

    auto_name = test_write_to_automatically_created_file()

    set_global_run_safe(True)
    log_file = create_shared_log_file()
    assert auto_name != log_file.name, 'Expected different name for manually created log.'
    with open(log_file.name, 'r') as log_file:
        contents = log_file.read()
    assert len(contents) == 0, 'Expected new log file to be empty.'
    __my_angry_method()
    with open(log_file.name, 'r') as log_file:
        contents = log_file.read()
    assert len(contents) > 0
    assert "raise DilleException('test_write_to_self_created_file')" in contents



@safe
def __generally_angry_method():
    raise DilleException('Test exception')
