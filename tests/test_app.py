import datetime
import gc
import io
import os
import struct
import tempfile
import threading
import time
import weakref
from types import SimpleNamespace

import httpx
import numpy as np
import pytest
from gradio_client import Client, handle_file
from PIL import Image, ImageCms, ImageDraw, ImageFont, ImageOps

import app


def _status_text(html_obj):
    value = getattr(html_obj, "value", None)
    if value is None:
        constructor = getattr(html_obj, "constructor_args", None)
        if isinstance(constructor, dict):
            value = constructor.get("value")
        elif isinstance(constructor, (list, tuple)) and constructor:
            value = constructor[0]
    if value is None:
        value = str(html_obj)
    return str(value)


def _solid_image(size=(64, 48), color=(20, 80, 180)):
    img = Image.new("RGB", size, color)
    draw = ImageDraw.Draw(img)
    draw.rectangle([8, 8, 28, 28], fill=(255, 40, 40))
    return img


def _editor(img, layers=None):
    return {"background": img, "layers": layers or []}


def _brush_layer(size, box=(8, 8, 28, 28)):
    layer = Image.new("RGBA", size, (0, 0, 0, 0))
    ImageDraw.Draw(layer).rectangle(box, fill=(255, 0, 0, 255))
    return layer


def test_privacy_copy_differs_on_space_and_locally():
    local = app.privacy_notice_html(on_space=False)
    space = app.privacy_notice_html(on_space=True)
    assert "this computer" in local.lower()
    assert "another service" in local.lower()
    assert "hugging face" in space.lower()
    assert "not sent to any other service" in space.lower()
    assert "your own machine" not in space.lower()
    assert "new png" in local.lower() and "new png" in space.lower()
    assert "hugging face" in app.processing_location_line(on_space=True).lower()
    assert "this computer" in app.processing_location_line(on_space=False).lower()
    if not os.environ.get("SPACE_ID"):
        assert "this computer" in app.privacy_notice_html().lower()


def test_blocks_construct():
    assert app.demo is not None
    assert getattr(app.demo, "title", None) == "Blur Tool"
    assert app.demo.launch is app.launch_with_limits
    assert os.path.isdir(app.OUTPUT_DIR)
    assert os.path.basename(app.OUTPUT_DIR).startswith("blur-tool-outputs-")
    assert app._sweeper_thread is not None and app._sweeper_thread.is_alive()


def test_pack_marks_roundtrip():
    mask = np.zeros((40, 30), dtype=np.uint8)
    mask[2:10, 3:12] = 1
    packed = app.pack_marks(mask)
    restored = app.unpack_marks(packed, expected_shape=(40, 30))
    assert restored is not None
    assert np.array_equal(restored, mask)
    assert app.unpack_marks(packed, expected_shape=(10, 10)) is None
    assert app.unpack_marks(None) is None


def _assert_png_has_no_exif(source):
    if isinstance(source, (bytes, bytearray)):
        handle = io.BytesIO(source)
    else:
        handle = source
    with Image.open(handle) as img:
        exif = img.getexif()
        assert dict(exif) == {}
        assert dict(exif.get_ifd(0x8825)) == {}
        assert "exif" not in img.info


def test_stored_and_download_pngs_drop_jpeg_exif():
    """GPS and camera tags on a JPEG do not survive the session PNG or the download PNG."""
    img = Image.new("RGB", (64, 48), (20, 80, 180))
    exif = img.getexif()
    exif[271] = "SecretCamera"
    gps = exif.get_ifd(0x8825)
    gps[1] = "N"
    gps[2] = (40.0, 26.0, 46.0)
    gps[3] = "W"
    gps[4] = (79.0, 58.0, 56.0)

    handle, path = tempfile.mkstemp(suffix=".jpg", dir=tempfile.gettempdir())
    os.close(handle)
    temp_id = None
    try:
        img.save(path, format="JPEG", exif=exif)
        with Image.open(path) as opened:
            assert opened.getexif().get(271) == "SecretCamera"
            assert opened.getexif().get_ifd(0x8825).get(1) == "N"
            stored = app.encode_stored_image(ImageOps.exif_transpose(opened))
        _assert_png_has_no_exif(stored)

        source = app.decode_stored_image(stored)
        mask = np.zeros((source.height, source.width), dtype=np.uint8)
        mask[4:20, 4:20] = 1
        output, _status, _download, temp_id, _preview, _flag, *_refreshed = app.handle_blur_click(
            _editor(source),
            stored,
            app.pack_marks(mask),
            True,
            None,
            app.DEFAULT_BLUR_STRENGTH,
        )
        assert output is not None
        assert dict(output.getexif()) == {}
        with app._output_files_lock:
            download_path = app._output_files[temp_id]
        _assert_png_has_no_exif(download_path)
    finally:
        try:
            os.remove(path)
        except OSError:
            pass
        if temp_id:
            app.remove_temp_file(temp_id)


def test_editor_preview_caps_long_side():
    img = Image.new("RGB", (2560, 1920), (1, 2, 3))
    preview = app.editor_preview(img)
    assert max(preview.size) == app.MAX_EDITOR_SIDE
    assert abs(preview.size[0] / preview.size[1] - img.size[0] / img.size[1]) < 0.02
    small = Image.new("RGB", (64, 48), (4, 5, 6))
    assert app.editor_preview(small).size == (64, 48)
    screen = app.screen_preview(img)
    assert max(screen.size) == app.MAX_SCREEN_SIDE
    assert screen.mode == "RGB"
    rgba = Image.new("RGBA", (64, 48), (4, 5, 6, 128))
    assert app.screen_preview(rgba).mode == "RGB"


def _update_field(update, name):
    if isinstance(update, dict):
        return update.get(name)
    value = getattr(update, name, None)
    if value is not None:
        return value
    args = getattr(update, "constructor_args", None)
    if isinstance(args, dict):
        return args.get(name)
    return None


def _save_png(img):
    handle, path = tempfile.mkstemp(suffix=".png", dir=tempfile.gettempdir())
    os.close(handle)
    img.save(path, "PNG")
    return path


def test_phone_user_agent_detection():
    assert app.is_phone_user_agent(
        "Mozilla/5.0 (iPhone; CPU iPhone OS 17_0 like Mac OS X) AppleWebKit/605.1.15"
    )
    assert app.is_phone_user_agent(
        "Mozilla/5.0 (Linux; Android 14; Pixel 8) AppleWebKit/537.36 Mobile Safari/537.36"
    )
    assert app.is_phone_user_agent(
        "Mozilla/5.0 (iPad; CPU OS 17_0 like Mac OS X) AppleWebKit/605.1.15"
    )
    assert not app.is_phone_user_agent(
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/129.0.0.0"
    )
    assert not app.is_phone_user_agent("")
    assert not app.is_phone_user_agent(None)


def test_detect_device_layout_picks_phone_or_computer():
    class _Request:
        def __init__(self, ua):
            self.headers = {"user-agent": ua}

    phone_mode, editor_panel, uploaded, status, phone_tools = app.detect_device_layout(
        _Request("Mozilla/5.0 (iPhone; CPU iPhone OS 17_0 like Mac OS X)")
    )
    assert phone_mode == app.MODE_PHONE
    assert _update_field(editor_panel, "visible") is False
    assert _update_field(phone_tools, "visible") is True
    assert "tap the photo" in _status_text(status).lower()

    computer_mode, editor_panel, uploaded, status, phone_tools = app.detect_device_layout(
        _Request("Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/129.0.0.0")
    )
    assert computer_mode == app.MODE_COMPUTER
    assert _update_field(editor_panel, "visible") is False               # Shown once there is a photo
    assert _update_field(phone_tools, "visible") is False
    assert "ready" in _status_text(status).lower()


def test_drawing_limitation_is_stated():
    text = app.PHONE_DRAWING_LIMITATION.lower()
    assert "tap the photo" in text
    assert "privacy suggestions" in text
    how_to = app.how_to_use_markdown()
    assert "tap" in how_to.lower()
    assert app.MODE_PHONE in how_to or "Phone" in how_to


def test_phone_upload_shows_preview_and_skips_editor():
    img = Image.new("RGB", (app.MAX_EDITOR_SIDE * 2, app.MAX_EDITOR_SIDE), (20, 80, 180))
    path = _save_png(img)
    try:
        result = app.handle_file_upload(path, None, app.MODE_PHONE)
    finally:
        try:
            os.remove(path)
        except OSError:
            pass
    editor_update, status, _download, _output, _temp_id, stored, marks, _preview, flag, uploaded_view, editor_panel, editor_synced, taps, editor_photo = result
    assert "successfully" in _status_text(status).lower()
    assert "computer" in _status_text(status).lower() or "phone" in _status_text(status).lower()
    display = _update_field(uploaded_view, "value")
    assert max(display.size) == app.MAX_SCREEN_SIDE
    assert _update_field(uploaded_view, "visible") is True
    assert _update_field(editor_panel, "visible") is False
    original = app.decode_stored_image(stored)
    assert original.size == img.size
    assert marks is app.NO_SUGGESTIONS
    assert flag is False


def test_computer_upload_loads_drawing_editor():
    img = Image.new("RGB", (app.MAX_EDITOR_SIDE * 2, app.MAX_EDITOR_SIDE), (20, 80, 180))
    path = _save_png(img)
    try:
        result = app.handle_file_upload(path, None, app.MODE_COMPUTER)
    finally:
        try:
            os.remove(path)
        except OSError:
            pass
    editor_update, status, _download, _output, _temp_id, stored, marks, _preview, flag, uploaded_view, editor_panel, editor_synced, taps, editor_photo = result
    assert "successfully" in _status_text(status).lower()
    assert "draw" in _status_text(status).lower()
    editor_img = _update_field(editor_update, "value")
    assert max(editor_img.size) == app.MAX_EDITOR_SIDE
    assert _update_field(editor_panel, "visible") is True
    assert _update_field(uploaded_view, "visible") is False
    assert app.decode_stored_image(stored).size == img.size
    assert marks is app.NO_SUGGESTIONS
    assert flag is False


def test_switch_to_computer_loads_editor_after_phone_upload():
    img = _solid_image((80, 60))
    encoded = app.encode_stored_image(img)
    panel, editor, uploaded, status, editor_synced, phone_tools, editor_photo = app.handle_layout_change(app.MODE_COMPUTER, encoded)
    assert _update_field(panel, "visible") is True
    assert _update_field(editor, "visible") is True
    assert _update_field(editor, "value") is not None
    assert _update_field(uploaded, "visible") is False
    assert "draw" in _status_text(status).lower()

    panel, editor, uploaded, status, editor_synced, phone_tools, editor_photo = app.handle_layout_change(app.MODE_PHONE, encoded)
    assert _update_field(panel, "visible") is False
    assert _update_field(uploaded, "visible") is True
    assert "tap the photo" in _status_text(status).lower()


def test_blur_scales_preview_brush_onto_original(monkeypatch):
    monkeypatch.setattr(app, "MAX_EDITOR_SIDE", 100)                     # The editor gets a half-size copy
    original = _solid_image((200, 100), color=(8, 16, 32))
    preview = original.resize((100, 50), Image.Resampling.NEAREST)
    encoded = app.encode_stored_image(original)
    result = app.handle_blur_click(
        _editor(preview, [_brush_layer((100, 50), (4, 4, 14, 14))]),
        encoded,
        None,
        False,
        None,
        app.DEFAULT_BLUR_STRENGTH,
    )
    output, status, _download, temp_id, *_rest = result
    assert output is not None
    assert "successfully" in _status_text(status).lower()
    assert output.size == original.size
    out_np = np.array(output.convert("RGB"))
    src_np = np.array(original)
    assert not np.array_equal(out_np[16, 16], src_np[16, 16])
    assert np.array_equal(out_np[90, 180], src_np[90, 180])
    app.remove_temp_file(temp_id)


def test_stored_image_uses_rgb_when_opaque():
    img = Image.new("RGBA", (16, 16), (10, 20, 30, 255))
    encoded = app.encode_stored_image(img)
    decoded = app.decode_stored_image(encoded)
    assert decoded.mode == "RGB"
    assert decoded.size == (16, 16)


def test_blur_changes_pixels_at_every_slider_value():
    img = _solid_image((80, 80))
    source = np.array(img.convert("RGB"))
    mask = np.zeros((80, 80), dtype=np.uint8)
    mask[10:50, 10:50] = 1
    for strength in range(app.MIN_BLUR_STRENGTH, app.MAX_BLUR_STRENGTH + 1, 5):
        blurred = app.apply_gaussian_blur(source.copy(), mask, strength)
        assert not np.array_equal(blurred[mask == 1], source[mask == 1]), strength
        assert np.array_equal(blurred[mask == 0], source[mask == 0]), strength


def test_blur_sigma_scales_with_image_size():
    small = app.blur_sigma_for_image(app.MAX_BLUR_STRENGTH, 100, 80)
    large = app.blur_sigma_for_image(app.MAX_BLUR_STRENGTH, 4000, 3000)
    assert small >= 2.0
    assert large > small * 10


@pytest.mark.parametrize("size, font_size, text", [
    ((900, 44), 32, "4929 1734 8605 2217 pat@example.com"),
    ((320, 30), 14, "4929 1734 8605 2217 pat@example.com"),
    ((300, 60), 40, "PIN 8306"),
    ((500, 110), 90, "AB12 CDE"),
    ((400, 176), 128, "8306"),
    ((1000, 160), 32, "4929 1734 8605 2217 pat@example.com"),
    ((1280, 90), 60, "4929 1734 8605 2217 pat@example.com"),
    ((640, 480), 40, "4929 1734 PIN 8306"),
    ((1280, 720), 32, "4929 1734 8605 2217 pat@example.com"),
])
def test_marked_text_is_unreadable_at_the_default_strength(size, font_size, text):
    img = Image.new("RGB", size, "white")
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default(font_size)
    center = (size[0] // 2, size[1] // 2)
    draw.text(center, text, font=font, fill="black", anchor="mm")
    box = [int(v) for v in draw.textbbox(center, text, font=font, anchor="mm")]
    box = (max(0, box[0] - 3), max(0, box[1] - 3), min(size[0], box[2] + 3), min(size[1], box[3] + 3))
    output, _status, download, temp_id, *_rest = app.handle_blur_click(
        _editor(img, [_brush_layer(size, box)]), app.encode_stored_image(img), None, False, None, app.DEFAULT_BLUR_STRENGTH)
    assert output is not None
    with Image.open(_update_field(download, "value")["path"]) as result:
        blurred = np.array(result.convert("L").crop(box))
    app.remove_temp_file(temp_id)
    assert blurred.std() < 0.2 * np.array(img.convert("L").crop(box)).std()


def test_marks_do_not_change_the_blur_of_ordinary_photos():
    for height, width in ((600, 800), (1080, 1920), (3000, 4000)):
        mask = np.ones((height, width), dtype=np.uint8)
        assert app.blur_sigma_for_image(50, height, width, mask) == app.blur_sigma_for_image(50, height, width)
    # A small mark in a long screenshot doesn't need more blur than usual either
    mask = np.zeros((6000, 1080), dtype=np.uint8)
    mask[100:160, 100:900] = 1
    assert app.blur_sigma_for_image(50, 6000, 1080, mask) == app.blur_sigma_for_image(50, 6000, 1080)


def test_validate_requires_original_and_matching_sizes(monkeypatch):
    img = _solid_image()
    encoded = app.encode_stored_image(img)

    source, layers, error = app.validate_editor_payload(None, None)
    assert source is None and "expired" in error.lower()

    source, layers, error = app.validate_editor_payload(None, encoded)
    assert error is None
    assert source.size == img.size
    assert layers == []

    other = img.resize((32, 32))
    source, layers, error = app.validate_editor_payload(_editor(other), encoded)
    assert source is None and "match" in error.lower()

    preview = img.resize((32, 24))
    with monkeypatch.context() as small_editor:
        small_editor.setattr(app, "MAX_EDITOR_SIDE", 32)
        source, layers, error = app.validate_editor_payload(
            _editor(preview, [_brush_layer((32, 24))]), encoded
        )
    assert error is None
    assert source.size == img.size

    too_many = [_brush_layer(img.size) for _ in range(app.MAX_EDITOR_LAYERS + 1)]
    source, layers, error = app.validate_editor_payload(_editor(img, too_many), encoded)
    assert source is None and "layers" in error.lower()

    source, layers, error = app.validate_editor_payload(_editor(img, [_brush_layer(img.size)]), encoded)
    assert error is None
    assert source.size == img.size
    assert len(layers) == 1


def test_layers_to_mask_ignores_mismatched_size():
    img = _solid_image((40, 30))
    good = _brush_layer((40, 30), (0, 0, 10, 10))
    bad = _brush_layer((20, 20), (0, 0, 10, 10))
    mask = app.layers_to_mask([good, bad], img.size)
    assert mask.shape == (30, 40)
    assert mask[5, 5] == 1
    assert int(mask.sum()) == 11 * 11


def test_refuse_blur_when_suggestion_marks_missing():
    img = _solid_image()
    encoded = app.encode_stored_image(img)
    result = app.handle_blur_click(
        _editor(img, [_brush_layer(img.size)]),
        encoded,
        None,
        True,
        None,
        app.DEFAULT_BLUR_STRENGTH,
    )
    output, status, _download, temp_id, preview, flag, *_refreshed = result
    assert output is None
    assert "expired" in _status_text(status).lower()
    assert temp_id is None
    assert flag is True
    assert preview is not None


def test_blur_without_editor_uses_suggestion_marks():
    img = _solid_image((64, 64), color=(8, 16, 32))
    encoded = app.encode_stored_image(img)
    mask = np.zeros((64, 64), dtype=np.uint8)
    mask[8:28, 8:28] = 1
    result = app.handle_blur_click(
        None,
        encoded,
        app.pack_marks(mask),
        True,
        None,
        app.DEFAULT_BLUR_STRENGTH,
    )
    output, status, _download, temp_id, *_rest = result
    assert output is not None
    assert "successfully" in _status_text(status).lower()
    out_np = np.array(output.convert("RGB"))
    src_np = np.array(img)
    assert not np.array_equal(out_np[mask == 1], src_np[mask == 1])
    assert np.array_equal(out_np[mask == 0], src_np[mask == 0])
    app.remove_temp_file(temp_id)


def test_blur_screen_preview_is_smaller_than_download():
    original = Image.new("RGB", (app.MAX_EDITOR_SIDE * 2, app.MAX_EDITOR_SIDE), (8, 16, 32))
    encoded = app.encode_stored_image(original)
    mask = np.zeros((original.height, original.width), dtype=np.uint8)
    mask[10:40, 10:40] = 1
    result = app.handle_blur_click(
        None, encoded, app.pack_marks(mask), True, None, app.DEFAULT_BLUR_STRENGTH
    )
    output, status, _download, temp_id, *_rest = result
    assert "successfully" in _status_text(status).lower()
    assert max(output.size) == app.MAX_SCREEN_SIDE
    with app._output_files_lock:
        download_path = app._output_files[temp_id]
    with Image.open(download_path) as saved:
        assert saved.size == original.size
    app.remove_temp_file(temp_id)


def test_successful_blur_uses_suggestion_marks():
    img = _solid_image((64, 64), color=(8, 16, 32))
    encoded = app.encode_stored_image(img)
    mask = np.zeros((64, 64), dtype=np.uint8)
    mask[8:28, 8:28] = 1
    result = app.handle_blur_click(
        _editor(img),
        encoded,
        app.pack_marks(mask),
        True,
        None,
        app.DEFAULT_BLUR_STRENGTH,
    )
    output, status, _download, temp_id, _preview, _flag, *_refreshed = result
    assert output is not None
    assert "successfully" in _status_text(status).lower()
    assert isinstance(temp_id, str)
    out_np = np.array(output.convert("RGB"))
    src_np = np.array(img)
    assert not np.array_equal(out_np[mask == 1], src_np[mask == 1])
    assert np.array_equal(out_np[mask == 0], src_np[mask == 0])
    app.remove_temp_file(temp_id)


def test_blur_rejects_missing_original_instead_of_background_fallback():
    img = _solid_image()
    result = app.handle_blur_click(
        _editor(img, [_brush_layer(img.size)]),
        None,
        None,
        False,
        None,
        app.DEFAULT_BLUR_STRENGTH,
    )
    output, status, *_ = result
    assert output is None
    assert "expired" in _status_text(status).lower() or "upload" in _status_text(status).lower()


def test_clear_marks_clears_pending_flag():
    preview, status, marks, flag = app.handle_clear_marks()
    assert marks is app.NO_SUGGESTIONS
    assert flag is False
    assert "removed" in _status_text(status).lower()
    assert preview is not None


def test_upload_stores_compact_bytes_and_clears_marks():
    img = _solid_image()
    handle, path = tempfile.mkstemp(suffix=".png", dir=tempfile.gettempdir())
    os.close(handle)
    try:
        img.save(path, "PNG")
        result = app.handle_file_upload(path, None, app.MODE_PHONE)
    finally:
        try:
            os.remove(path)
        except OSError:
            pass
    _editor_update, status, _download, _output, temp_id, stored, marks, _preview, flag, _uploaded, _panel, _editor_synced, taps, _editor_photo = result
    assert taps == []
    assert "successfully" in _status_text(status).lower()
    assert isinstance(stored, (bytes, bytearray))
    assert app.decode_stored_image(stored).size == img.size
    assert marks is app.NO_SUGGESTIONS
    assert flag is False
    assert temp_id is None


def test_exercise_upload_suggest_blur_on_synthetic_image():
    """Build Blocks and run the real upload / suggest / refuse / success handlers."""
    assert app.demo is not None
    img = _solid_image((96, 72), color=(12, 40, 90))
    handle, path = tempfile.mkstemp(suffix=".png", dir=tempfile.gettempdir())
    os.close(handle)
    try:
        img.save(path, "PNG")
        upload = app.handle_file_upload(path, None, app.MODE_PHONE)
    finally:
        try:
            os.remove(path)
        except OSError:
            pass

    stored = upload[5]
    assert isinstance(stored, (bytes, bytearray))
    source = app.decode_stored_image(stored)
    editor = _editor(source)

    suggest = app.handle_suggest_click(editor, stored, app.MODE_OBJECTS)
    suggest_status = _status_text(suggest[0]).lower()
    packed_marks = suggest[2]
    pending = suggest[4]
    assert "error loading image" not in suggest_status
    assert "does not match" not in suggest_status
    assert suggest[5] is stored  # Re-saved so the session's 30-minute expiry restarts

    refused = app.handle_blur_click(
        editor, stored, None, True, None, app.DEFAULT_BLUR_STRENGTH
    )
    assert refused[0] is None
    assert "expired" in _status_text(refused[1]).lower()

    if pending is True and packed_marks is not None:
        marks = packed_marks
    else:
        mask = np.zeros((source.height, source.width), dtype=np.uint8)
        mask[8:28, 8:28] = 1
        marks = app.pack_marks(mask)
        pending = True

    success = app.handle_blur_click(
        editor, stored, marks, pending, None, app.DEFAULT_BLUR_STRENGTH
    )
    assert success[0] is not None
    assert "successfully" in _status_text(success[1]).lower()
    app.remove_temp_file(success[3])


def _upload(img, mode):
    handle, path = tempfile.mkstemp(suffix=".png", dir=tempfile.gettempdir())
    os.close(handle)
    try:
        img.save(path, "PNG")
        return app.handle_file_upload(path, None, mode)
    finally:
        try:
            os.remove(path)
        except OSError:
            pass


def test_upload_and_layout_record_whether_editor_holds_the_upload():
    img = _solid_image()
    assert _upload(img, app.MODE_COMPUTER)[11] is True
    phone = _upload(img, app.MODE_PHONE)
    assert phone[11] is False
    assert app.handle_layout_change(app.MODE_COMPUTER, phone[5])[4] is True
    assert app.handle_layout_change(app.MODE_PHONE, phone[5])[4] == app.gr.skip()


def test_phone_upload_ignores_strokes_left_in_hidden_editor():
    """Strokes drawn on an earlier image must not be blurred onto a new Phone upload."""
    old_image = _solid_image(color=(200, 200, 200))
    new_stored = app.encode_stored_image(_solid_image(color=(10, 10, 10)))
    stale_editor = _editor(old_image, [_brush_layer(old_image.size)])

    # Editor known to hold another image: its strokes are ignored, so nothing is marked
    ignored = app.handle_blur_click(stale_editor, new_stored, None, False, None, app.DEFAULT_BLUR_STRENGTH, False)
    assert ignored[0] is None
    assert "no areas marked" in _status_text(ignored[1]).lower()

    # Suggestion marks still blur on the Phone layout
    mask = np.zeros((48, 64), dtype=np.uint8)
    mask[30:40, 40:60] = 1
    blurred = app.handle_blur_click(stale_editor, new_stored, app.pack_marks(mask), True, None,
                                    app.DEFAULT_BLUR_STRENGTH, False)
    assert blurred[0] is not None
    app.remove_temp_file(blurred[3])

    # Unknown sync state (expired or never set) keeps using the strokes rather than dropping them
    kept = app.handle_blur_click(_editor(app.decode_stored_image(new_stored), [_brush_layer((64, 48))]),
                                 new_stored, None, False, None, app.DEFAULT_BLUR_STRENGTH, None)
    assert kept[0] is not None
    app.remove_temp_file(kept[3])


def test_successful_blur_refreshes_session_expiry():
    """Re-saving the original, marks and editor flag restarts their 30-minute time_to_live."""
    img = _solid_image()
    stored = app.encode_stored_image(img)
    mask = np.zeros((48, 64), dtype=np.uint8)
    mask[8:28, 8:28] = 1
    marks = app.pack_marks(mask)
    result = app.handle_blur_click(_editor(img), stored, marks, True, None, app.DEFAULT_BLUR_STRENGTH, True)
    assert result[0] is not None
    assert result[6] is stored and result[7] is marks and result[8] is True
    app.remove_temp_file(result[3])

    # Failures leave the session data alone
    failed = app.handle_blur_click(_editor(img), None, marks, True, None, app.DEFAULT_BLUR_STRENGTH, True)
    assert failed[6] == app.gr.skip()


def test_non_numeric_blur_strength_is_rejected_cleanly():
    img = _solid_image()
    stored = app.encode_stored_image(img)
    for bad in (None, "abc", [1]):
        result = app.handle_blur_click(_editor(img, [_brush_layer(img.size)]), stored, None, False, None, bad)
        assert result[0] is None
        assert "blur strength must be a number" in _status_text(result[1]).lower()


def test_transparent_palette_and_grayscale_pngs_keep_transparency():
    palette = Image.new("P", (32, 32), 0)
    palette.putpalette([0, 0, 0, 255, 0, 0] + [0] * 762)
    ImageDraw.Draw(palette).rectangle([8, 8, 24, 24], fill=1)
    palette.info["transparency"] = 0
    gray_alpha = Image.new("LA", (32, 32), (128, 0))
    ImageDraw.Draw(gray_alpha).rectangle([8, 8, 24, 24], fill=(200, 255))
    for img in (palette, gray_alpha):
        stored = app.decode_stored_image(app.encode_stored_image(img))
        assert stored.mode == "RGBA"
        assert stored.getpixel((0, 0))[3] == 0      # Transparent corner stays transparent
        assert stored.getpixel((16, 16))[3] == 255  # Drawn square stays opaque


def test_session_cap_leaves_room_for_passive_visitors():
    assert app.MAX_STORED_SESSIONS >= 100


class _Tap:
    """Stand-in for gr.SelectData: index is the tapped (x, y) in screen-preview pixels."""
    def __init__(self, x, y):
        self.index = [x, y]


def test_phone_tap_maps_preview_pixels_to_the_original_photo():
    big = Image.new("RGB", (2000, 1000), (40, 90, 160))
    stored = app.encode_stored_image(big)
    preview_w, preview_h = app.screen_size(big.size)
    assert (preview_w, preview_h) == (960, 480)

    view, taps, status = app.handle_phone_tap(stored, None, 10, _Tap(480, 240))
    assert len(taps) == 1
    x, y, radius = taps[0]
    assert abs(x - 1000) < 3 and abs(y - 500) < 3      # Preview center -> photo center
    assert abs(radius - 50) < 1                         # 10% of the 1000 px short side, as a diameter
    assert "1 tapped area" in _status_text(status).lower()
    shown = _update_field(view, "value")
    assert shown.size == (preview_w, preview_h)         # Same size, so later taps map the same way
    assert shown.getpixel((480, 240))[0] > 100          # Tinted red where tapped

    _view, taps, _status = app.handle_phone_tap(stored, taps, 10, _Tap(5000, -20))
    x, y, _r = taps[1]
    assert x == 1999 and y == 0                         # Off-image taps are clamped onto the photo


def test_phone_tap_size_is_clamped_and_bad_input_rejected():
    img = _solid_image((200, 100))
    stored = app.encode_stored_image(img)
    _v, taps, _s = app.handle_phone_tap(stored, None, 999, _Tap(10, 10))
    assert abs(taps[0][2] - app.MAX_TAP_SIZE / 100 * 100 / 2) < 0.01
    _v, taps, _s = app.handle_phone_tap(stored, None, "abc", _Tap(10, 10))
    assert abs(taps[0][2] - app.DEFAULT_TAP_SIZE / 100 * 100 / 2) < 0.01
    view, taps, status = app.handle_phone_tap(None, None, 10, _Tap(10, 10))
    assert "expired" in _status_text(status).lower()
    view, taps, status = app.handle_phone_tap(stored, None, 10, object())
    assert "could not read" in _status_text(status).lower()


def test_undo_and_clear_taps():
    img = _solid_image((200, 100))
    stored = app.encode_stored_image(img)
    taps = [(10.0, 10.0, 5.0), (50.0, 50.0, 5.0)]
    _v, after_undo, status = app.handle_undo_tap(stored, taps)
    assert after_undo == [(10.0, 10.0, 5.0)]
    assert "1 tapped area" in _status_text(status).lower()
    _v, cleared, status = app.handle_clear_taps(stored)
    assert cleared == []
    assert "cleared" in _status_text(status).lower()


def test_blur_uses_phone_taps():
    img = Image.new("RGB", (200, 100), (0, 0, 0))
    ImageDraw.Draw(img).rectangle([90, 0, 110, 100], fill=(255, 255, 255))   # Sharp edge to blur
    stored = app.encode_stored_image(img)
    taps = [(100.0, 50.0, 30.0)]
    result = app.handle_blur_click(None, stored, None, False, None, app.DEFAULT_BLUR_STRENGTH, False, taps)
    assert result[0] is not None
    assert result[9] == taps                                                 # Re-saved with the session
    blurred = np.array(Image.open(app._output_files[result[3]]).convert("L")).astype(int)
    original = np.array(img.convert("L")).astype(int)
    assert (blurred[50, 85:95] != original[50, 85:95]).any()                 # Inside the tap: changed
    assert (blurred[50, 0:40] == original[50, 0:40]).all()                   # Far from the tap: unchanged
    app.remove_temp_file(result[3])

    # Malformed tap data is ignored rather than crashing
    junk = app.handle_blur_click(None, stored, None, False, None, app.DEFAULT_BLUR_STRENGTH, False, ["x", (1, 2), None])
    assert "no areas marked" in _status_text(junk[1]).lower()


def test_layout_switch_shows_taps_on_phone():
    img = _solid_image((200, 100))
    stored = app.encode_stored_image(img)
    phone = app.handle_layout_change(app.MODE_PHONE, stored, [(100.0, 50.0, 20.0)])
    assert _update_field(phone[5], "visible") is True
    assert _update_field(phone[2], "value").getpixel((100, 50))[0] > 100
    computer = app.handle_layout_change(app.MODE_COMPUTER, stored, [(100.0, 50.0, 20.0)])
    assert _update_field(computer[5], "visible") is False


def test_switching_layouts_keeps_brush_strokes():
    """Reloading an editor that already holds the photo would erase its strokes."""
    stored = app.encode_stored_image(_solid_image())
    kept = app.handle_layout_change(app.MODE_COMPUTER, stored, None, True)
    assert _update_field(kept[1], "visible") is True
    assert not (isinstance(kept[1], dict) and "value" in kept[1])
    assert kept[4] is True
    # An editor holding an older photo still has to load the current one
    assert _update_field(app.handle_layout_change(app.MODE_COMPUTER, stored, None, False)[1], "value") is not None


def test_blur_hides_text_drawn_by_transparency():
    """Black text on transparent black exists only in the alpha channel."""
    img = Image.new("RGBA", (120, 80), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    for x in range(10, 110, 8):
        draw.rectangle([x, 20, x + 3, 60], fill=(0, 0, 0, 255))
    source = np.array(img)
    mask = np.zeros((80, 120), dtype=np.uint8)
    mask[10:70, :60] = 1
    blurred = app.apply_gaussian_blur(source, mask, app.MAX_BLUR_STRENGTH)
    assert blurred.shape == source.shape
    inside = blurred[40, 15:50, 3].astype(int)
    assert inside.max() - inside.min() < 60                              # Was 0 to 255: the bars are gone
    assert np.array_equal(blurred[mask == 0], source[mask == 0])         # Unmarked transparency is untouched


def test_exact_outlines_cover_a_margin_around_the_shape():
    size = (500, 500)
    square = np.array([[200, 200], [300, 200], [300, 300], [200, 300]], dtype=float)
    result = SimpleNamespace(
        names={0: "person"},
        boxes=SimpleNamespace(cls=np.array([0]), conf=np.array([0.9])),
        masks=SimpleNamespace(xy=[square]),
    )
    layer = Image.new("RGBA", size, (0, 0, 0, 0))
    assert app.draw_object_outlines(ImageDraw.Draw(layer), result, size) == 1
    mask = app.layers_to_mask([layer], size)
    assert mask[250, 250] == 1
    for y, x in ((250, 198), (250, 302), (198, 250), (302, 250), (199, 199)):
        assert mask[y, x] == 1, (x, y)
    assert mask[250, 190] == 0


def test_wide_panorama_is_accepted_in_the_drawing_editor():
    for size in ((10000, 1005), (12000, 1000), (1005, 10000)):
        original = Image.new("RGB", size, (20, 80, 180))
        _source, _layers, error = app.validate_editor_payload(_editor(app.editor_preview(original)), original)
        assert error is None, size
    other = Image.new("RGB", (1280, 160))
    assert "match" in app.validate_editor_payload(_editor(other), Image.new("RGB", (10000, 1005)))[2]


def test_sixteen_bit_grayscale_keeps_its_detail():
    gradient = np.linspace(0, 65535, 64).astype(np.uint16)[np.newaxis].repeat(48, axis=0)
    stored = app.decode_stored_image(_upload(Image.fromarray(gradient), app.MODE_COMPUTER)[5])
    assert stored.mode == "RGB"
    row = np.array(stored.convert("L"))[0].astype(int)
    assert row[0] == 0 and row[-1] == 255
    assert abs(row[32] - 128) < 6


def test_sixteen_bit_grayscale_keeps_its_transparency(tmp_path):
    samples = np.full((48, 64), 40000, dtype=np.uint16)
    samples[:, :32] = 1234
    path = str(tmp_path / "gray.png")
    Image.fromarray(samples).save(path, transparency=1234)
    stored = app.decode_stored_image(app.handle_file_upload(path, None, app.MODE_COMPUTER)[5])
    assert stored.mode == "RGBA"
    assert stored.getpixel((5, 5))[3] == 0
    assert stored.getpixel((50, 5)) == (156, 156, 156, 255)


def test_mismatched_mask_is_never_returned_as_a_blurred_image():
    with pytest.raises(ValueError):
        app.apply_gaussian_blur(np.zeros((10, 10, 3), dtype=np.uint8), np.ones((5, 5), dtype=np.uint8), 50)


def test_failed_save_leaves_no_partial_file(monkeypatch):
    stored = app.encode_stored_image(_solid_image())
    before = set(os.listdir(app.OUTPUT_DIR))
    real_save = Image.Image.save

    def disk_full(self, fp, *args, **kwargs):
        if isinstance(fp, str):
            with open(fp, "wb") as partial:
                partial.write(b"partial")
            raise OSError("No space left on device")
        return real_save(self, fp, *args, **kwargs)

    monkeypatch.setattr(Image.Image, "save", disk_full)
    result = app.handle_blur_click(None, stored, None, False, None, app.DEFAULT_BLUR_STRENGTH, False, [(20.0, 20.0, 9.0)])
    assert "error" in _status_text(result[1]).lower()
    assert set(os.listdir(app.OUTPUT_DIR)) == before


def test_failed_blur_is_reported_and_hides_the_download(monkeypatch):
    def out_of_memory(*_args, **_kwargs):
        raise MemoryError

    monkeypatch.setattr(app.cv2, "GaussianBlur", out_of_memory)
    stored = app.encode_stored_image(_solid_image())
    result = app.handle_blur_click(None, stored, None, False, None, app.DEFAULT_BLUR_STRENGTH, False, [(20.0, 20.0, 9.0)])
    assert result[0] is None
    assert "error" in _status_text(result[1]).lower()
    assert _update_field(result[2], "visible") is False


def test_shared_link_visitors_are_told_where_the_photo_goes():
    for text in (app.privacy_notice_html(on_space=False), app.processing_location_line(on_space=False)):
        assert "link someone shared" in text
        assert "uploaded to their computer" in text


class _Session:
    """A visitor of the running app: sends real events and can look at that visitor's server-side state."""

    def __init__(self, url):
        self.client = Client(url, verbose=False)
        self.holder = app.demo.state_holder

    def index(self, name, trigger=None):
        for index, fn in app.demo.fns.items():
            if fn.name == name and (trigger is None or trigger in fn.targets):
                return index
        raise AssertionError(name)

    def submit(self, name, *args, trigger=None):
        return self.client.submit(*args, fn_index=self.index(name, trigger))

    def queued(self, name=None):
        """This visitor's events that reached the server but have not started."""
        return [event for event in app._waiting_events()
                if event.session_hash == self.client.session_hash and name in (None, event.fn.name)]

    def submit_during(self, name, *args, trigger=None):
        """Submits an event while an earlier one is still running. The server has it when this returns: waiting
        its turn, or done if nothing held it back (a free event starts within a fraction of the second given)."""
        job = self.submit(name, *args, trigger=trigger)
        _until(lambda: self.queued(name) or job.done())
        give_up = time.monotonic() + 1
        while self.queued(name) and time.monotonic() < give_up:
            time.sleep(0.02)
        if not self.queued(name):
            job.result(timeout=30)
        return job

    def run(self, name, *args, trigger=None):
        return self.submit(name, *args, trigger=trigger).result(timeout=30)

    def tap(self, x, y):
        """Taps the photo. The Python client cannot send a tap position, so this asks the server directly."""
        taps = len(self.state[app.tap_marks_state._id] or [])
        reply = httpx.post(f"{self.client.src_prefixed}queue/join", json={
            "fn_index": self.index("handle_phone_tap"), "session_hash": self.client.session_hash,
            "data": [None, None, app.DEFAULT_TAP_SIZE, None], "event_data": {"index": [x, y], "value": None},
        })
        reply.raise_for_status()
        _until(lambda: len(self.state[app.tap_marks_state._id] or []) > taps)

    def upload(self, path, mode=app.MODE_PHONE):
        return self.submit("handle_file_upload", handle_file(path), mode, trigger=(app.file_uploader._id, "upload"))

    def blur(self, pending=False, editor_photo=""):
        return self.submit("handle_blur_click", None, pending, app.DEFAULT_BLUR_STRENGTH, editor_photo)

    @property
    def state(self):
        return self.holder[self.client.session_hash]

    def download(self):
        return np.array(Image.open(app._output_files[self.state[app.temp_file_path_for_download_state._id]]))

    def age(self, seconds):
        """Moves this visitor's stored data back in time, then drops what has expired."""
        for key, (ttl, saved_at) in list(self.state._state_ttl.items()):
            self.state._state_ttl[key] = (ttl, saved_at - datetime.timedelta(seconds=seconds))
        self.holder.delete_state(self.client.session_hash, expired_only=True)


@pytest.fixture(scope="module")
def app_url():
    _app, url, _share = app.demo.launch(server_name="127.0.0.1", prevent_thread_lock=True, quiet=True)
    yield url
    app.demo.close(verbose=False)


@pytest.fixture
def session(app_url):
    return _Session(app_url)


@pytest.fixture
def photos(tmp_path):
    """Two photos of the same size with fine stripes, one in shades of red and one in shades of blue."""
    paths = []
    for name, channel in (("red", 0), ("blue", 2)):
        pixels = np.zeros((100, 200, 3), dtype=np.uint8)
        pixels[:, ::4, channel] = 255
        pixels[:, 1::4, channel] = 255
        paths.append(str(tmp_path / f"{name}.png"))
        Image.fromarray(pixels).save(paths[-1])
    return paths


@pytest.fixture
def slow_model(monkeypatch):
    """A detector that finds one person at (10, 10)-(40, 40) once `release` is set."""
    model = SimpleNamespace(started=threading.Event(), release=threading.Event())

    def detect(_image, **_kwargs):
        model.started.set()
        assert model.release.wait(20)
        boxes = SimpleNamespace(cls=np.array([0]), conf=np.array([0.9]), xyxy=np.array([[10, 10, 40, 40]]))
        return [SimpleNamespace(names={0: "person"}, boxes=boxes)]

    monkeypatch.setitem(app.yolo_models, app.MODE_OBJECTS, detect)
    yield model
    model.release.set()


def _until(condition):
    deadline = time.monotonic() + 20
    while not condition():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.02)


def test_slow_suggestions_do_not_bring_back_an_older_photo(session, photos, slow_model):
    red, blue = photos
    session.upload(red).result(timeout=30)
    suggest = session.submit("handle_suggest_click", None, app.MODE_OBJECTS)
    assert slow_model.started.wait(20)
    upload = session.submit_during(
        "handle_file_upload", handle_file(blue), app.MODE_PHONE, trigger=(app.file_uploader._id, "upload"))
    assert not upload.done()                                             # Waits for the suggestions
    slow_model.release.set()
    suggest.result(timeout=30)
    upload.result(timeout=30)
    current = np.array(app.decode_stored_image(session.state[app.original_image_state._id]))
    assert current[:, :, 2].any() and not current[:, :, 0].any()
    assert session.state[app.marks_state._id] is app.NO_SUGGESTIONS      # Found on the older photo


@pytest.fixture
def during_blur(session, photos, monkeypatch):
    """Runs one event while Apply Blur is still working on two tapped areas, then waits for both."""
    session.upload(photos[0]).result(timeout=30)
    session.state[app.tap_marks_state._id] = [(30.0, 30.0, 15.0), (150.0, 50.0, 15.0)]
    started, release = threading.Event(), threading.Event()
    real_blur = app.apply_gaussian_blur

    def slow_blur(*args):
        started.set()
        assert release.wait(20)
        return real_blur(*args)

    monkeypatch.setattr(app, "apply_gaussian_blur", slow_blur)

    def run(name):
        blur = session.blur()
        assert started.wait(20)
        event = session.submit_during(name)
        release.set()
        event.result(timeout=30)
        return blur.result(timeout=30)

    yield run
    release.set()


def test_marks_changed_during_a_blur_are_kept(session, during_blur):
    during_blur("handle_undo_tap")
    assert session.state[app.tap_marks_state._id] == [(30.0, 30.0, 15.0)]


def test_result_of_a_blur_is_removed_if_the_marks_changed_meanwhile(session, during_blur):
    result, status, download, *_rest = during_blur("handle_undo_tap")
    assert result is None and download["visible"] is False               # Never shown, not even for a moment
    assert "press apply blur" in str(status).lower()
    assert session.state[app.temp_file_path_for_download_state._id] is None


def test_result_of_a_blur_stays_if_only_the_layout_changed_meanwhile(session, during_blur):
    result, _status, _download, *_rest = during_blur("handle_layout_change")
    assert result is not None
    assert session.download().shape == (100, 200, 3)


@pytest.mark.parametrize("name, kept", [("handle_undo_tap", False), ("handle_layout_change", True)])
def test_marks_changed_while_the_result_is_saved(session, photos, monkeypatch, name, kept):
    session.upload(photos[0]).result(timeout=30)
    session.state[app.tap_marks_state._id] = [(30.0, 30.0, 15.0), (150.0, 50.0, 15.0)]
    before = set(os.listdir(app.OUTPUT_DIR))
    saved, release = threading.Event(), threading.Event()
    real_save = Image.Image.save

    def slow_save(self, fp, *args, **kwargs):
        real_save(self, fp, *args, **kwargs)
        if str(fp).startswith(app.OUTPUT_DIR):
            saved.set()
            assert release.wait(20)

    monkeypatch.setattr(Image.Image, "save", slow_save)
    blur = session.blur()
    try:
        assert saved.wait(20)
        event = session.submit_during(name)
    finally:
        release.set()
    event.result(timeout=30)
    result, status, download, *_rest = blur.result(timeout=30)
    assert download["visible"] is kept
    assert (result is not None) is kept
    assert ("press apply blur" in str(status).lower()) is not kept
    assert len(set(os.listdir(app.OUTPUT_DIR)) - before) == (1 if kept else 0)


def test_one_visitor_does_not_hold_up_another(app_url, photos, slow_model):
    first, second = _Session(app_url), _Session(app_url)
    first.upload(photos[0]).result(timeout=30)
    suggest = first.submit("handle_suggest_click", None, app.MODE_OBJECTS)
    assert slow_model.started.wait(20)
    waiting = first.submit_during("handle_undo_tap")
    second.upload(photos[1]).result(timeout=10)
    second.state[app.tap_marks_state._id] = [(150.0, 50.0, 15.0), (30.0, 30.0, 15.0)]
    second.submit("handle_undo_tap").result(timeout=10)
    second.blur().result(timeout=10)
    pixels = second.download()
    assert pixels[:, :, 2].any() and not pixels[:, :, 0].any()           # Their own photo
    assert not suggest.done() and not waiting.done()
    slow_model.release.set()
    suggest.result(timeout=30)
    waiting.result(timeout=30)


def test_one_visitor_cannot_fill_the_queue(app_url, photos, slow_model):
    first, second = _Session(app_url), _Session(app_url)
    first.upload(photos[0]).result(timeout=30)
    first.submit("handle_suggest_click", None, app.MODE_OBJECTS)
    assert slow_model.started.wait(20)
    jobs = [first.submit("handle_undo_tap") for _ in range(app.MAX_QUEUED_REQUESTS + 5)]
    _until(lambda: len(first.queued()) + sum(job.done() for job in jobs) == len(jobs))
    assert len(first.queued()) == app.MAX_QUEUED_PER_VISITOR
    second.upload(photos[1]).result(timeout=10)
    slow_model.release.set()


def test_taps_do_not_expire_before_the_photo(session, photos, slow_model):
    slow_model.release.set()
    session.upload(photos[0]).result(timeout=30)
    session.state[app.tap_marks_state._id] = [(150.0, 50.0, 15.0)]
    session.age(25 * 60)
    session.run("handle_suggest_click", None, app.MODE_OBJECTS)
    session.age(10 * 60)
    session.blur(pending=True).result(timeout=30)
    stripes = session.download()[50, 145:155, 0].astype(int)
    assert stripes.max() - stripes.min() < 200                           # Was 0 to 255 where tapped


def test_changing_marks_or_strength_removes_the_old_download(session, photos, slow_model):
    slow_model.release.set()
    changes = [
        (app.uploaded_view, "select"), (app.undo_tap_button, "click"), (app.clear_taps_button, "click"),
        (app.suggest_button, "click"), (app.clear_marks_button, "click"),
        (app.image_editor, "input"), (app.blur_strength_slider, "change"),
    ]
    session.upload(photos[0]).result(timeout=30)
    download_id = app.temp_file_path_for_download_state._id
    for component, event in changes:
        session.state[app.tap_marks_state._id] = [(150.0, 50.0, 15.0)]
        session.blur().result(timeout=30)
        old_file = app._output_files[session.state[download_id]]
        assert os.path.exists(old_file)
        name = f"{component.label or component.value} {event}"
        direct = [index for index, fn in app.demo.fns.items() if (component._id, event) in fn.targets]
        # At once in the browser, without waiting for the server
        first = app.demo.fns[min(direct)]
        assert first.js == app.HIDE_RESULT_JS and first.outputs == [app.download_button, app.output_image], name
        # Then on the server, by the event itself or right after it
        handlers = [
            index for index, fn in app.demo.fns.items()
            if (index in direct or fn.trigger_after in direct)
            and {app.download_button, app.output_image, app.temp_file_path_for_download_state} <= set(fn.outputs)
        ]
        assert handlers, name
        for index in handlers:
            if component is app.uploaded_view:
                session.tap(30, 30)
                continue
            inputs = (None, app.MODE_OBJECTS) if component is app.suggest_button else ()
            hidden = session.client.submit(*inputs, fn_index=index).result(timeout=30)
            assert hidden[0]["visible"] is False and hidden[1] is None
        assert session.state[download_id] is None
        assert not os.path.exists(old_file)


def test_expired_result_is_still_cleared_from_the_page():
    """The browser keeps showing a result after the server has dropped its file."""
    for cleared in (app.discard_outdated_result(None), app.handle_drawing_or_strength_change(None)):
        assert _update_field(cleared[0], "visible") is False
        assert cleared[1] is None
    assert app.handle_drawing_or_strength_change(None)[3] == app.gr.skip()


def test_preview_shows_text_drawn_by_transparency():
    """Black text on transparent black is readable in the download, so the preview has to show it too."""
    img = Image.new("RGBA", (120, 80), (0, 0, 0, 0))
    ImageDraw.Draw(img).rectangle([40, 20, 80, 60], fill=(0, 0, 0, 255))
    pixels = np.array(app.screen_preview(img)).astype(int)
    assert pixels.shape == (80, 120, 3)
    assert pixels[25:55, 45:75].max() == 0
    assert pixels[:, :35].min() >= 200


def test_quick_taps_are_all_kept():
    tap = next(fn for fn in app.demo.fns.values() if fn.name == "handle_phone_tap")
    assert tap.trigger_mode == "multiple"
    assert tap.show_progress == "hidden"                                 # Its overlay would block the next tap


def test_editor_cannot_crop_or_resize_the_photo():
    """A cropped or resized canvas no longer says where on the photo a stroke belongs."""
    assert not app.image_editor.transforms


def test_strokes_on_a_cropped_photo_are_refused():
    """A crop with the photo's own shape must not be stretched back over the whole photo."""
    photo = Image.new("RGB", (400, 400), (90, 90, 90))
    ImageDraw.Draw(photo).rectangle([80, 80, 119, 119], fill=(255, 255, 255))
    stored = app.encode_stored_image(photo)
    strokes = _brush_layer((200, 200), (80, 80, 119, 119))
    cropped = app.handle_blur_click(
        _editor(photo.crop((0, 0, 200, 200)), [strokes]), stored, None, False, None, app.DEFAULT_BLUR_STRENGTH, True)
    assert cropped[0] is None and cropped[3] is None
    assert "does not match" in _status_text(cropped[1]).lower()

    # The same strokes on the whole photo are blurred where they were drawn
    whole = app.handle_blur_click(
        _editor(photo, [_brush_layer((400, 400), (80, 80, 119, 119))]), stored, None, False, None,
        app.DEFAULT_BLUR_STRENGTH, True)
    changed = np.array(Image.open(app._output_files[whole[3]])) != np.array(photo)
    assert changed[80:120, 80:120].any() and not changed[160:, 160:].any()
    app.remove_temp_file(whole[3])


def _cutout():
    """A photo with its left half made invisible, although its colors are still in the file."""
    pixels = np.full((60, 80, 4), 255, dtype=np.uint8)
    pixels[:, :40] = (200, 30, 90, 0)
    pixels[:, 40:60] = (10, 120, 60, 255)
    pixels[:, 60:] = (10, 120, 60, 128)
    return pixels


def test_download_does_not_contain_colors_hidden_by_transparency():
    pixels = _cutout()
    stored = _upload(Image.fromarray(pixels), app.MODE_PHONE)[5]
    result = app.handle_blur_click(None, stored, None, False, None, app.DEFAULT_BLUR_STRENGTH, False, [(65.0, 30.0, 5.0)])
    saved = np.array(Image.open(app._output_files[result[3]]))
    app.remove_temp_file(result[3])
    assert saved.shape == pixels.shape
    assert not saved[:, :40].any()
    assert np.array_equal(saved[:20, 40:], pixels[:20, 40:])             # Everything visible is unchanged


def test_clearing_the_upload_removes_the_photo_and_its_marks(session, photos):
    session.upload(photos[0]).result(timeout=30)
    session.state[app.tap_marks_state._id] = [(30.0, 30.0, 15.0)]
    session.blur().result(timeout=30)
    session.run("handle_file_upload", None, app.MODE_PHONE, trigger=(app.file_uploader._id, "clear"))
    for state in (app.original_image_state, app.marks_state, app.tap_marks_state, app.temp_file_path_for_download_state):
        assert not session.state[state._id]
    result, status, *_rest = session.blur().result(timeout=30)
    assert result is None and "upload" in str(status).lower()
    # The next photo works as usual
    session.upload(photos[1]).result(timeout=30)
    session.state[app.tap_marks_state._id] = [(30.0, 30.0, 15.0)]
    assert session.blur().result(timeout=30)[0] is not None


def test_clearing_the_upload_takes_the_photo_off_the_page():
    cleared = app.handle_file_upload(None, None, app.MODE_COMPUTER)
    assert _update_field(cleared[9], "visible") is False                 # Phone preview
    assert _update_field(cleared[10], "visible") is False                # Drawing editor
    assert "cleared" in _status_text(cleared[1]).lower()
    # The editor still holds the cleared photo, so switching layouts must not bring it back
    assert cleared[11] is False
    switched = app.handle_layout_change(app.MODE_COMPUTER, None, [], False)
    assert _update_field(switched[0], "visible") is False
    assert "upload an image" in _status_text(switched[3]).lower()
    # Not even after the server has forgotten that the photo was cleared
    expired = app.handle_layout_change(app.MODE_COMPUTER, None, None, None)
    assert _update_field(expired[0], "visible") is False
    assert "upload an image" in _status_text(expired[3]).lower()
    # With a photo, the editor is shown
    stored = app.encode_stored_image(_solid_image())
    assert _update_field(app.handle_layout_change(app.MODE_COMPUTER, stored, None, None)[0], "visible") is True


def test_rejected_upload_keeps_the_current_photo(session, photos, tmp_path):
    session.upload(photos[0]).result(timeout=30)
    session.state[app.tap_marks_state._id] = [(30.0, 30.0, 15.0)]
    broken = tmp_path / "broken.png"
    broken.write_bytes(b"not an image")
    session.upload(str(broken)).result(timeout=30)
    assert session.state[app.tap_marks_state._id] == [(30.0, 30.0, 15.0)]
    assert session.blur().result(timeout=30)[0] is not None


@pytest.mark.parametrize("name", ["handle_suggest_click", "handle_undo_tap", "handle_clear_marks"])
def test_blur_pressed_before_a_mark_change_finishes_keeps_its_result(session, photos, slow_model, monkeypatch, name):
    """The change removes the older result itself, never the one made after it."""
    session.upload(photos[0]).result(timeout=30)
    session.state[app.tap_marks_state._id] = [(150.0, 50.0, 15.0), (30.0, 30.0, 15.0)]
    session.blur().result(timeout=30)
    download_id = app.temp_file_path_for_download_state._id
    old_id = session.state[download_id]
    suggest = session.submit("handle_suggest_click", None, app.MODE_OBJECTS)   # Keeps the visitor's queue busy
    assert slow_model.started.wait(20)
    last = suggest if name == "handle_suggest_click" else session.submit_during(name)
    blur = session.submit_during("handle_blur_click", None, False, app.DEFAULT_BLUR_STRENGTH, "")
    slow_model.release.set()
    last.result(timeout=30)
    # What the page does next: the events that Gradio starts after the change
    for index, fn in app.demo.fns.items():
        if fn.trigger_after == session.index(name):
            session.client.submit(fn_index=index).result(timeout=30)
    assert blur.result(timeout=30)[0] is not None
    assert session.state[download_id] not in (None, old_id)
    assert session.download().shape == (100, 200, 3)                     # The new file is still there
    assert old_id not in app._output_files


def test_suggestions_work_again_after_a_failed_model_download(monkeypatch):
    attempts = []

    def load(weights):
        attempts.append(weights)
        if len(attempts) == 1:
            raise ConnectionError("Download failure")
        return "model"

    monkeypatch.setattr(app, "YOLO", load)
    monkeypatch.setattr(app, "yolo_models", {})
    unavailable = app.handle_suggest_click(None, app.encode_stored_image(_solid_image()), app.MODE_FACES)
    assert "try again" in _status_text(unavailable[0]).lower()
    assert app.get_yolo_model(app.MODE_FACES) == "model"
    assert app.get_yolo_model(app.MODE_FACES) == "model"
    assert len(attempts) == 2                                            # A loaded model is not loaded again
    assert app.get_yolo_model("no such mode") is None


@pytest.mark.parametrize("size", [(100, 20000), (20000, 100), (1080, 20000), (2000, 1000), (200, 100)])
def test_tap_preview_shows_what_will_be_blurred(size):
    photo = Image.new("RGB", size, (0, 0, 0))
    preview_w, preview_h = app.screen_size(size)
    column, row = int(preview_w * 0.5), int(preview_h * 0.9)
    view, taps, _status = app.handle_phone_tap(
        app.encode_stored_image(photo), None, app.MIN_TAP_SIZE, _Tap(column, row))
    red = np.array(_update_field(view, "value"))[:, :, 0] > 50
    assert red[row, column]
    rows, columns = np.nonzero(red)
    assert abs(rows.mean() - row) <= 1 and abs(columns.mean() - column) <= 1
    # Every red pixel stands for an area that is at least mostly blurred
    mask = app.taps_to_mask(taps, size)
    across, down = size[0] / preview_w, size[1] / preview_h
    for y, x in zip(rows, columns):
        area = mask[int(y * down):max(int((y + 1) * down), int(y * down) + 1),
                    int(x * across):max(int((x + 1) * across), int(x * across) + 1)]
        assert area.mean() > 0.4, (x, y)


def test_first_phone_preview_shows_transparency_from_a_color_key(tmp_path):
    """Nearly white text on transparent white is readable in the download, so the preview has to show it."""
    img = Image.new("RGB", (64, 48), (255, 255, 255))
    ImageDraw.Draw(img).rectangle([20, 10, 40, 30], fill=(252, 252, 252))
    path = str(tmp_path / "key.png")
    img.save(path, transparency=(255, 255, 255))
    shown = np.array(_update_field(app.handle_file_upload(path, None, app.MODE_PHONE)[9], "value"))
    assert (shown[15:25, 25:35] == 252).all()
    assert (shown[:8] == 200).any()                                      # Checkerboard, not plain white
    # Without a color key nothing changes
    img.save(path)
    assert np.array_equal(_update_field(app.handle_file_upload(path, None, app.MODE_PHONE)[9], "value"), img)


@pytest.mark.parametrize("size", [(120, 80), (1200, 800)])
def test_blurred_edges_of_a_transparent_picture_keep_their_color(size):
    """Transparent pixels have no color to add, whether the blur runs at full size or scaled down."""
    width, height = size
    pixels = np.zeros((height, width, 4), dtype=np.uint8)
    pixels[:, :, 0] = 255                                                # Red, but fully transparent
    pixels[:, width // 2:] = (255, 255, 255, 255)
    blurred = app.apply_gaussian_blur(pixels, np.ones((height, width), dtype=np.uint8), app.DEFAULT_BLUR_STRENGTH)
    edge = (blurred[:, :, 3] > 30) & (blurred[:, :, 3] < 225)
    assert edge.any()
    assert blurred[edge][:, :3].min() >= 245                             # White all the way
    assert not blurred[blurred[:, :, 3] == 0].any()


def test_blur_of_opaque_pixels_is_the_same_with_an_alpha_channel():
    pixels = np.random.default_rng(1).integers(0, 256, (300, 400, 3), dtype=np.uint8)
    opaque = np.dstack([pixels, np.full((300, 400), 255, dtype=np.uint8)])
    mask = np.ones((300, 400), dtype=np.uint8)
    plain = app.apply_gaussian_blur(pixels, mask, app.DEFAULT_BLUR_STRENGTH).astype(int)
    with_alpha = app.apply_gaussian_blur(opaque, mask, app.DEFAULT_BLUR_STRENGTH).astype(int)
    assert abs(with_alpha[:, :, :3] - plain).max() <= 2
    assert (with_alpha[:, :, 3] == 255).all()


def test_animated_png_is_refused(tmp_path):
    frames = [_solid_image(color=(shade, 0, 0)) for shade in (10, 90, 170)]
    path = str(tmp_path / "moving.png")
    frames[0].save(path, save_all=True, append_images=frames[1:])
    result = app.handle_file_upload(path, None, app.MODE_PHONE)
    assert "animated" in _status_text(result[1]).lower()
    assert result[5] == app.gr.skip()


def test_phone_photo_with_an_extra_picture_inside_is_accepted(tmp_path):
    """Many phones store a second picture in a JPEG. That is not an animation."""
    path = str(tmp_path / "phone.jpg")
    _solid_image().save(path, "MPO", save_all=True, append_images=[_solid_image()])
    with Image.open(path) as opened:
        assert opened.is_animated
    assert app.decode_stored_image(app.handle_file_upload(path, None, app.MODE_PHONE)[5]).size == (64, 48)


def test_suggestions_look_at_the_picture_the_user_sees(monkeypatch):
    seen = []

    def detect(image, **_kwargs):
        seen.append(np.array(image).astype(int))
        return [SimpleNamespace(names={}, boxes=None)]

    monkeypatch.setitem(app.yolo_models, app.MODE_OBJECTS, detect)
    # A black shape on transparent black: only the transparency shows it
    img = Image.new("RGBA", (80, 60), (0, 0, 0, 0))
    ImageDraw.Draw(img).rectangle([20, 20, 40, 40], fill=(0, 0, 0, 255))
    app.handle_suggest_click(None, app.encode_stored_image(img), app.MODE_OBJECTS)
    assert seen[0].shape == (60, 80, 3)
    assert (seen[0][30, 30] == 0).all() and (seen[0][5, 5] > 80).all()
    # What transparency hides is not looked at
    app.handle_suggest_click(None, Image.fromarray(_cutout()), app.MODE_OBJECTS)
    assert np.ptp(seen[1][:, :40]) == 0
    # A photo without transparency reaches the detector as it is
    photo = _solid_image()
    app.handle_suggest_click(None, app.encode_stored_image(photo), app.MODE_OBJECTS)
    assert np.array_equal(seen[2], np.array(photo))


def _stand_in_model(photo_size, fails):
    """A detector that keeps its last photo in the same places as an Ultralytics model."""
    predictor = SimpleNamespace(model="weights", dataset=None, batch=None, results=None, plotted_img=None)

    def model(image, **_kwargs):
        pixels = np.array(image)
        assert pixels.shape[:2] == photo_size[::-1]
        predictor.dataset = SimpleNamespace(im0=[pixels])
        predictor.batch = (["image0.jpg"], [pixels], [""])
        predictor.plotted_img = pixels
        boxes = SimpleNamespace(cls=np.array([0]), conf=np.array([0.9]), xyxy=np.array([[10, 10, 40, 40]]))
        predictor.results = [SimpleNamespace(names={0: "person"}, boxes=boxes, orig_img=pixels)]
        if fails:
            raise RuntimeError("out of memory")
        return predictor.results

    model.predictor = predictor
    return model


@pytest.mark.parametrize("fails", [False, True])
def test_model_does_not_keep_the_photo(monkeypatch, fails):
    img = _solid_image()
    model = _stand_in_model(img.size, fails)
    predictor = model.predictor
    monkeypatch.setitem(app.yolo_models, app.MODE_OBJECTS, model)
    status, _download, marks, *_rest = app.handle_suggest_click(None, app.encode_stored_image(img), app.MODE_OBJECTS)
    assert ("error" in _status_text(status).lower()) is fails
    if not fails:
        assert app.unpack_marks(marks).any()                             # The detections are still used
    assert [predictor.dataset, predictor.batch, predictor.results, predictor.plotted_img] == [None] * 4
    # The loaded model stays ready for the next photo
    assert app.yolo_models[app.MODE_OBJECTS] is model
    assert model.predictor is predictor and predictor.model == "weights"


def test_ultralytics_model_does_not_keep_the_photo(monkeypatch):
    """The same with the installed Ultralytics and an untrained model, which needs no download."""
    model = app.YOLO("yolo26n.yaml")
    photos = []
    model.add_callback("on_predict_batch_start", lambda predictor: photos.append(weakref.ref(predictor.batch[1][0])))
    monkeypatch.setitem(app.yolo_models, app.MODE_OBJECTS, model)
    stored = app.encode_stored_image(_solid_image())
    loaded = []
    for _ in range(2):
        status = app.handle_suggest_click(None, stored, app.MODE_OBJECTS)[0]
        assert "error" not in _status_text(status).lower()
        loaded.append(model.predictor.model)
    gc.collect()
    assert [photo() is None for photo in photos] == [True, True]
    assert loaded[0] is loaded[1]


@pytest.mark.parametrize("name", ["handle_clear_marks", "handle_suggest_click", "handle_file_upload"])
def test_blur_pressed_while_suggestions_are_removed_does_not_call_them_expired(session, photos, monkeypatch, name):
    """The page still says suggestions are expected when the button is pressed."""
    started, release = threading.Event(), threading.Event()
    found = [1]

    def detect(_image, **_kwargs):
        if not found:
            started.set()
            assert release.wait(20)
        boxes = SimpleNamespace(cls=np.array([0] * len(found)), conf=np.array([0.9] * len(found)),
                                xyxy=np.array([[10, 10, 40, 40]] * len(found)))
        return [SimpleNamespace(names={0: "person"}, boxes=boxes)]

    monkeypatch.setitem(app.yolo_models, app.MODE_OBJECTS, detect)
    session.upload(photos[0]).result(timeout=30)
    session.run("handle_suggest_click", None, app.MODE_OBJECTS)
    assert app.unpack_marks(session.state[app.marks_state._id]).any()
    found.clear()
    session.state[app.tap_marks_state._id] = [(150.0, 50.0, 15.0)]
    if name == "handle_suggest_click":
        last = session.submit(name, None, app.MODE_OBJECTS)
        assert started.wait(20)
    elif name == "handle_clear_marks":
        last = session.submit(name)
        last.result(timeout=30)
    else:
        last = session.upload(photos[1])
        last.result(timeout=30)
    blur = session.submit_during("handle_blur_click", None, True, app.DEFAULT_BLUR_STRENGTH, "") \
        if name == "handle_suggest_click" else session.blur(pending=True)
    release.set()
    last.result(timeout=30)
    result, status, *_rest = blur.result(timeout=30)
    assert "expired" not in str(status).lower()
    if name == "handle_file_upload":
        assert "no areas marked" in str(status).lower()                  # Nothing is marked on the new photo
        return
    assert result is not None
    saved = session.download().astype(int)
    assert np.ptp(saved[50, 145:155, 0]) < 200                           # The tap is blurred
    assert np.ptp(saved[20:30, 15:35, 0]) == 255                         # The removed suggestion is not


def test_blur_is_still_refused_when_suggestions_really_expired(session, photos, slow_model):
    slow_model.release.set()
    session.upload(photos[0]).result(timeout=30)
    session.run("handle_clear_marks")
    session.run("handle_suggest_click", None, app.MODE_OBJECTS)
    marks_id = app.marks_state._id
    _ttl, saved_at = session.state._state_ttl[marks_id]
    session.state._state_ttl[marks_id] = (_ttl, saved_at - datetime.timedelta(hours=1))
    session.holder.delete_state(session.client.session_hash, expired_only=True)
    session.state[app.tap_marks_state._id] = [(150.0, 50.0, 15.0)]
    result, status, *_rest = session.blur(pending=True).result(timeout=30)
    assert result is None and "expired" in str(status).lower()


def test_strokes_drawn_on_the_previous_photo_are_refused():
    """Apply Blur pressed while another photo of the same size is loading sends the old photo's strokes."""
    old, new = _solid_image(color=(200, 200, 200)), _solid_image(color=(10, 10, 10))
    first, second = _upload(old, app.MODE_COMPUTER), _upload(new, app.MODE_COMPUTER)
    strokes = _editor(old, [_brush_layer(old.size)])

    def blur(editor, editor_photo, taps=None):
        return app.handle_blur_click(
            editor, second[5], second[6], False, None, app.DEFAULT_BLUR_STRENGTH, second[11], taps, editor_photo)

    refused = blur(strokes, first[13])
    assert refused[0] is None and refused[3] is None
    assert "another photo" in _status_text(refused[1]).lower()
    # Strokes on the current photo are blurred, and so are taps when the editor sent no strokes
    for done in (blur(_editor(new, [_brush_layer(new.size)]), second[13]), blur(_editor(old), first[13], [(20.0, 20.0, 9.0)])):
        assert done[0] is not None
        app.remove_temp_file(done[3])


def test_editor_photo_is_recorded_whenever_the_editor_is_loaded():
    stored = app.encode_stored_image(_solid_image())
    uploaded = _upload(_solid_image(), app.MODE_COMPUTER)
    assert uploaded[13] == app.photo_id(uploaded[5])
    assert app.handle_layout_change(app.MODE_COMPUTER, stored, None, False)[6] == app.photo_id(stored)
    # These leave the editor's contents alone
    assert _upload(_solid_image(), app.MODE_PHONE)[13] == app.gr.skip()
    assert app.handle_layout_change(app.MODE_COMPUTER, stored, None, True)[6] == app.gr.skip()
    assert app.handle_layout_change(app.MODE_PHONE, stored, None, True)[6] == app.gr.skip()
    # The page gets it together with the photo, and sends it back with the strokes
    for name in ("handle_file_upload", "handle_layout_change"):
        for fn in (fn for fn in app.demo.fns.values() if fn.name == name):
            assert {app.image_editor, app.editor_photo_id} <= set(fn.outputs)
    blur = next(fn for fn in app.demo.fns.values() if fn.name == "handle_blur_click")
    assert blur.inputs[-1] is app.editor_photo_id


def _wide_gamut_profile():
    """A minimal ICC profile like Display P3: same curve as a plain 2.2 gamma, wider primaries."""
    def tag(kind, data):
        return kind + b"\0\0\0\0" + data

    def xyz(*values):
        return tag(b"XYZ ", b"".join(struct.pack(">i", round(v * 65536)) for v in values))

    curve = tag(b"curv", struct.pack(">IH", 1, round(2.2 * 256)) + b"\0\0")
    tags = {
        b"desc": tag(b"desc", struct.pack(">I", 5) + b"Wide\0" + bytes(78)) + b"\0\0\0",
        b"wtpt": xyz(0.9642, 1.0, 0.8249),
        b"rXYZ": xyz(0.5151, 0.2412, -0.0011),
        b"gXYZ": xyz(0.2920, 0.6922, 0.0419),
        b"bXYZ": xyz(0.1571, 0.0666, 0.7841),
        b"rTRC": curve, b"gTRC": curve, b"bTRC": curve,
    }
    table, body, offset = struct.pack(">I", len(tags)), b"", 128 + 4 + 12 * len(tags)
    for name, data in tags.items():
        data += bytes(-len(data) % 4)
        table += name + struct.pack(">II", offset + len(body), len(data))
        body += data
    header = struct.pack(">I4sI4s4s4s", offset + len(body), b"\0\0\0\0", 0x02400000, b"mntr", b"RGB ", b"XYZ ")
    header += bytes(12) + b"acsp" + bytes(28) + struct.pack(">3i", 63190, 65536, 54061)
    return header + bytes(128 - len(header)) + table + body


def test_wide_gamut_photo_keeps_its_colors(tmp_path):
    photo = Image.new("RGB", (64, 48), (180, 90, 60))
    path = str(tmp_path / "wide.png")
    photo.save(path, icc_profile=_wide_gamut_profile())
    stored = app.handle_file_upload(path, None, app.MODE_PHONE)[5]
    result = app.handle_blur_click(None, stored, None, False, None, app.DEFAULT_BLUR_STRENGTH, False, [(50.0, 30.0, 5.0)])
    with Image.open(app._output_files[result[3]]) as saved:
        assert "icc_profile" not in saved.info                           # Can name the camera or the screen
        red, green, blue = saved.getpixel((5, 5))
    app.remove_temp_file(result[3])
    assert red > 186 and green < 88 and blue < 56                        # The same color written as sRGB


def test_photos_without_a_usable_color_profile_keep_their_pixels():
    photo = _solid_image()
    srgb = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    for profile in (None, srgb, b"broken"):
        if profile:
            photo.info["icc_profile"] = profile
        stored = app.decode_stored_image(app.encode_stored_image(photo))
        assert np.array_equal(stored, photo)


def test_tap_position_still_reaches_the_server_and_removes_the_result(session, photos):
    session.upload(photos[0]).result(timeout=30)
    session.state[app.tap_marks_state._id] = [(30.0, 30.0, 15.0)]
    session.blur().result(timeout=30)
    session.tap(150, 50)
    assert [tap[:2] for tap in session.state[app.tap_marks_state._id]] == [(30.0, 30.0), (150.0, 50.0)]
    assert session.state[app.temp_file_path_for_download_state._id] is None
    tapped = app.with_result_removed(app.handle_phone_tap)(session.state[app.original_image_state._id], [], 10, _Tap(5, 5), None)
    assert _update_field(tapped[0], "visible") is False and tapped[1] is None


def test_the_page_links_to_its_source_code():
    texts = [c["props"].get("value") for c in app.demo.config["components"] if c["type"] == "markdown"]
    assert "[Source code](https://github.com/MRFrazer25/Blur-Tool) (AGPL-3.0)" in texts
