"""ASCII <-> PNG sprite conversion."""
import numpy as np
import pytest
from PIL import Image

from formalship.common import spritetool
from formalship.common.sprites import palette, palette_chars, sprites


def test_palette_characters_are_unique():
    assert len(palette_chars()) == len(palette())


@pytest.mark.parametrize("name", sorted(sprites()))
def test_dump_then_parse_reproduces_the_sprite(name):
    art = spritetool.to_ascii(sprites()[name])
    assert np.array_equal(spritetool.from_ascii(art), sprites()[name])


def test_comments_and_blank_lines_are_ignored():
    art = "// a 2x2 sprite\n\nK.\n.W\n"
    assert spritetool.from_ascii(art).shape == (2, 2, 4)


def test_dot_is_transparent():
    assert spritetool.from_ascii("K.\n..")[0, 1, 3] == 0


def test_letter_maps_to_its_palette_colour():
    assert tuple(spritetool.from_ascii("r.\n..")[0, 0, :3]) == palette()["red"]


@pytest.mark.parametrize("art, message", [
    ("KK\nK\n", "row 2 has 1 pixels"),
    ("K?\nKK\n", "'\\?' is not a palette character"),
    ("// nothing\n", "no pixel rows"),
], ids=["ragged row", "unknown character", "empty"])
def test_bad_ascii_is_rejected(art, message):
    with pytest.raises(ValueError, match=message):
        spritetool.from_ascii(art)


def test_off_palette_pixel_cannot_be_dumped():
    rgba = np.zeros((2, 2, 4), dtype=np.uint8)
    rgba[0, 0] = (1, 2, 3, 255)
    with pytest.raises(ValueError, match="not in palette.gpl"):
        spritetool.to_ascii(rgba)


def test_write_command_saves_a_png(tmp_path):
    art = tmp_path / "art.txt"
    art.write_text("Kr\n.W\n")
    spritetool.main(["--dir", str(tmp_path), "write", "thing", str(art)])
    saved = np.asarray(Image.open(tmp_path / "thing.png").convert("RGBA"))
    assert np.array_equal(saved, spritetool.from_ascii(art.read_text()))


def test_write_command_exits_on_bad_art(tmp_path, capsys):
    art = tmp_path / "art.txt"
    art.write_text("K?\nKK\n")
    with pytest.raises(SystemExit):
        spritetool.main(["--dir", str(tmp_path), "write", "thing", str(art)])
    assert "not a palette character" in capsys.readouterr().err


def test_sheet_command_draws_every_sprite(tmp_path):
    out = tmp_path / "sub" / "sheet.png"
    spritetool.main(["sheet", "--out", str(out)])
    with Image.open(out) as img:
        assert img.width > 1000
