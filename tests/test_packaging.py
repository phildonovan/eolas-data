import pathlib

import eolas_data


def test_py_typed_marker_ships_with_the_package():
    assert (pathlib.Path(eolas_data.__file__).parent / "py.typed").is_file()
