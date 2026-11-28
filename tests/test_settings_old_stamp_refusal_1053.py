"""Item 1053: a settings file stamped older than the current schema is refused.

Unless replay is explicit (``ops_replay_old_settings``). A file with no stamp
or a current stamp runs as before.
"""
from __future__ import annotations

import pytest

from spacr import settings as st
from spacr.cli import SettingsError, resolve_settings, resolve_module

OLD = 931


def _write(tmp_path, stamp, extra=""):
    lines = ["Key,Value"]
    if stamp is not None:
        lines.append(f"{st.SETTINGS_VERSION_KEY},{stamp}")
    if extra:
        lines.append(extra)
    path = tmp_path / "s.csv"
    path.write_text("\n".join(lines) + "\n")
    return str(path)


def _module():
    return resolve_module("ops")


def test_old_stamp_is_refused_naming_both_stamps_and_keys(tmp_path):
    path = _write(tmp_path, OLD)
    with pytest.raises(SettingsError) as err:
        resolve_settings(_module(), path, [])
    text = str(err.value)
    assert str(OLD) in text and str(st.SETTINGS_SCHEMA_VERSION) in text
    assert "ops_align_model" in text and "ops_replay_old_settings" in text


def test_old_stamp_with_replay_runs_with_old_defaults(tmp_path):
    path = _write(tmp_path, OLD, "ops_replay_old_settings,True")
    resolved = resolve_settings(_module(), path, [])
    assert resolved["ops_align_model"] == "similarity"
    path = _write(tmp_path, OLD)
    resolved = resolve_settings(_module(), path, ["ops_replay_old_settings=true"])
    assert resolved["ops_align_model"] == "similarity"


def test_current_stamp_runs(tmp_path):
    path = _write(tmp_path, st.SETTINGS_SCHEMA_VERSION)
    assert resolve_settings(_module(), path, [])


def test_no_stamp_runs(tmp_path):
    path = _write(tmp_path, None)
    assert resolve_settings(_module(), path, [])


def test_the_shared_check_on_a_mapping():
    st.check_settings_stamp({})
    st.check_settings_stamp({st.SETTINGS_VERSION_KEY: st.SETTINGS_SCHEMA_VERSION})
    st.check_settings_stamp({st.SETTINGS_VERSION_KEY: OLD}, replay=True)
    with pytest.raises(st.OldSettingsStampError):
        st.check_settings_stamp({st.SETTINGS_VERSION_KEY: OLD})
    with pytest.raises(st.OldSettingsStampError):
        st.check_settings_stamp({st.SETTINGS_VERSION_KEY: str(OLD),
                                 "ops_replay_old_settings": "false"})


def test_run_ops_refuses_an_old_stamp():
    from spacr.ops_engine import run_ops

    with pytest.raises(st.OldSettingsStampError):
        run_ops({st.SETTINGS_VERSION_KEY: OLD})
