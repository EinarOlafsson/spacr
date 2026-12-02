"""Settings replay rules that need no image stack (item 1119).

The rules that keep an older settings file on the layout it ran with live
here, apart from :mod:`spacr.core`, so reading or validating settings (the
CLI, the Job queue) does not import torch or cellpose. :mod:`spacr.core`
re-exports every name, so existing callers are unchanged.
"""


def _watch_truthy(value):
    """Read a settings switch that may arrive as a bool or as text.

    :param value: the stored value.
    :returns: True for True and for the words true, yes, on and 1.
    """
    if isinstance(value, str):
        return value.strip().lower() in ('true', 'yes', 'on', '1')
    return bool(value)


#: The settings version from which watch mode keeps fields in fov.ome.zarr
#: (item 1080). A watch settings file stamped lower, with no explicit
#: ``mask_image_format``, keeps the NPY layout it ran with. Provisional;
#: renumbered when the item lands.
WATCH_STORE_VERSION = 997


def _watch_replay_format(settings, version):
    """Keep an older watch settings file on NPY unless it chose a format.

    Watch mode forced NPY before item 1080, so a file stamped below
    :data:`WATCH_STORE_VERSION` that does not set ``mask_image_format``
    must not switch to the store layout without anyone noticing. An
    unstamped file (a fresh GUI or CLI run) and one stamped at or above the
    constant use the store; a format the file sets always wins.

    :param settings: the settings mapping, edited in place.
    :param version: the file's stamp as a whole number, 0 when unstamped.
    :returns: True when ``mask_image_format='npy'`` was filled in.
    """
    if (not _watch_truthy(settings.get('watch_folder', False))
            or not 0 < int(version) < WATCH_STORE_VERSION
            or 'mask_image_format' in settings):
        return False
    settings['mask_image_format'] = 'npy'
    import logging

    logging.getLogger(__name__).warning(
        "These watch settings predate the store layout (settings version "
        "%s); they keep writing NPY folders. Set mask_image_format='ome-zarr' "
        "to use it.", version)
    return True


#: The settings version from which a volumetric z run (``z_stack`` with
#: ``z_segmentation_mode='volumetric'``) stages its stack in fov.ome.zarr
#: (item 1082). A volumetric settings file stamped lower, with no explicit
#: ``mask_image_format``, keeps the NPY staging it ran with. Provisional;
#: renumbered when the item lands.
VOLUME_STORE_VERSION = 1000


def _volume_replay_format(settings, version):
    """Keep an older volumetric settings file on NPY unless it chose a format.

    Volumetric staging wrote ``stack/*.npy`` before item 1082, so a file
    stamped below :data:`VOLUME_STORE_VERSION` that does not set
    ``mask_image_format`` must not switch to fov.ome.zarr unnoticed. An
    unstamped file and one stamped at or above the constant use the store;
    a format the file sets always wins; other runs are never touched.

    :param settings: the settings mapping, edited in place.
    :param version: the file's stamp as a whole number, 0 when unstamped.
    :returns: True when ``mask_image_format='npy'`` was filled in.
    """
    if (not _watch_truthy(settings.get('z_stack', False))
            or settings.get('z_segmentation_mode') != 'volumetric'
            or not 0 < int(version) < VOLUME_STORE_VERSION
            or 'mask_image_format' in settings):
        return False
    settings['mask_image_format'] = 'npy'
    import logging

    logging.getLogger(__name__).warning(
        "These volumetric settings predate the store layout (settings version "
        "%s); they keep staging NPY stacks. Set mask_image_format='ome-zarr' "
        "to use it.", version)
    return True
