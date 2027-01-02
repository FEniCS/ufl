__authors__ = "Martin Sandve Alnæs"
__date__ = "2008-09-28 -- 2008-09-28"

import os
from glob import glob

import pytest

from ufl.algorithms import load_ufl_file, read_ufl_file, validate_form

demodir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "demo"))


@pytest.mark.parametrize("filename", sorted(glob(os.path.join(demodir, "*.py"))))
def test_demo_files(filename):
    "Check each form in each file with validate_form."
    data = load_ufl_file(filename)
    for form in data.forms:
        validate_form(form)


@pytest.mark.parametrize("coding_line", ["# -*- coding: latin-1 -*-", "# coding: latin-1"])
@pytest.mark.parametrize("position", [0, 1])
def test_coding_line_is_honoured(tmp_path, coding_line, position):
    "Decode a file with the encoding that one of its first two lines declares."
    lines = ["# A form file", 'name = "Alnæs"']
    lines.insert(position, coding_line)
    filename = tmp_path / "form.py"
    filename.write_bytes("\n".join(lines).encode("latin-1"))

    # The coding line is dropped
    del lines[position]
    assert read_ufl_file(filename) == "\n".join(lines)


def test_default_encoding_is_utf8(tmp_path):
    code = '# A form file\nname = "Alnæs"\n'
    filename = tmp_path / "form.py"
    filename.write_bytes(code.encode("utf-8"))
    assert read_ufl_file(filename) == code
