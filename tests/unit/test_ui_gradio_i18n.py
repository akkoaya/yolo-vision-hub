from __future__ import annotations

from app.ui.gradio_i18n import UI_I18N, localize_choices, localize_headers, normalize_localized_value, t, zh


def test_ui_i18n_contains_simplified_chinese_translations() -> None:
    assert UI_I18N.translations_dict["zh-CN"]["Dashboard"] == "总览"
    assert UI_I18N.translations_dict["zh-CN"]["Start Training"] == "开始训练"


def test_localize_choices_preserves_backend_values() -> None:
    choices = localize_choices(["detect", "segment", ""])
    assert choices[0][1] == "detect"
    assert choices[1][1] == "segment"
    assert choices[2] == ""
    assert choices[0][0] == "检测"
    assert choices[1][0] == "分割"


def test_localize_headers_return_chinese_strings() -> None:
    headers = localize_headers(["status", "created_at"])
    assert headers == ["状态", "创建时间"]
    assert t("Dashboard").to_dict()["key"] == "Dashboard"
    assert zh("completed") == "已完成"


def test_normalize_localized_value_maps_zh_labels_back_to_keys() -> None:
    assert normalize_localized_value("检测", ["detect", "segment"]) == "detect"
    assert normalize_localized_value("云端", ["disabled", "local", "cloud"]) == "cloud"
    assert normalize_localized_value("detect", ["detect"]) == "detect"
