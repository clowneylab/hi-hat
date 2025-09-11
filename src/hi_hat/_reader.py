"""
This module is an example of a barebones numpy reader plugin for napari.

It implements the Reader specification, but your plugin may choose to
implement multiple readers or even other plugin contributions. see:
https://napari.org/stable/plugins/building_a_plugin/guides.html#readers
"""

import nrrd
import numpy as np
import tifffile
from napari.utils.notifications import show_info
import SimpleITK as sitk
import os
import tempfile


def napari_get_reader(path):
    """A basic implementation of a Reader contribution.

    Args:
        path (str or list of str): Path to file, or list of paths.

    Returns:
        function or None: If the path is a recognized format, return a function
            that accepts the same path or list of paths, and returns a list
            of layer data tuples.
    """
    if not isinstance(path, str):
        # handle single path only
        return None

    # If we know we cannot read the file, we immediately return None.
    if not path.endswith((".nrrd", ".tiff", ".tif")):
        return None

    # otherwise we return the *function* that can read ``path``.
    return reader_function


def _resample_nrrd(input_path, new_size, units):
    """
    Resamples an NRRD image and adds unit information to the header.
    Returns the path to a temporary file with the resampled image.
    """
    image = sitk.ReadImage(input_path, sitk.sitkFloat32)

    original_size = image.GetSize()
    original_spacing = image.GetSpacing()

    new_spacing = [
        original_spacing[0] * (original_size[0] / new_size[0]),
        original_spacing[1] * (original_size[1] / new_size[1]),
        original_spacing[2] * (original_size[2] / new_size[2])
    ]

    resampler = sitk.ResampleImageFilter()
    resampler.SetOutputSpacing(new_spacing)
    resampler.SetSize(new_size)
    resampler.SetOutputDirection(image.GetDirection())
    resampler.SetOutputOrigin(image.GetOrigin())
    resampler.SetTransform(sitk.Transform())
    resampler.SetDefaultPixelValue(image.GetPixelIDValue())
    resampler.SetInterpolator(sitk.sitkLinear)

    resampled_image = resampler.Execute(image)
    resampled_image = sitk.Cast(resampled_image, sitk.sitkUInt16)

    # Create a temporary file to save the resampled image
    temp_dir = tempfile.gettempdir()
    temp_sitk_path = os.path.join(temp_dir, "resampled_temp.nrrd")
    
    sitk.WriteImage(resampled_image, temp_sitk_path, True)

    # Use pynrrd to add units and save to another temp file
    data, header = nrrd.read(temp_sitk_path)
    header['space units'] = units
    
    final_temp_path = os.path.join(temp_dir, "final_resampled_temp.nrrd")
    nrrd.write(final_temp_path, data, header=header, compression_level=1)
    
    # Clean up the intermediate temporary file
    os.remove(temp_sitk_path)
    
    return final_temp_path


def reader_function(path):
    """Takes a path and returns a list of LayerData tuples.

    Readers are expected to return data as a list of tuples, where each tuple
    is (data, [add_kwargs, [layer_type]]), "add_kwargs" and "layer_type" are
    both optional.

    Args:
        path (str or list of str): Path to file, or list of paths.

    Returns:
        list[tuple]: A list of LayerData tuples where each tuple in the list
            contains (data, metadata, layer_type), where data is a numpy array,
            metadata is a dict of keyword arguments for the corresponding
            viewer.add_* method in napari, and layer_type is a lower-case
            string naming the type of layer.
    """
    # handle both a string and a list of strings
    paths = [path] if isinstance(path, str) else path
    
    # Define target properties
    target_shape = (1652, 773, 456)
    target_units = ['microns', 'microns', 'microns']

    # load all files into array
    data, header = nrrd.read(paths[0])
    
    image_path = paths[0]
    resampled = False

    # Check if the data is in the expected shape or has the correct units
    if data.shape != target_shape or header.get('space units') != target_units:
        show_info(f"Image shape {data.shape} or units are not standard. Resampling to {target_shape} with {target_units}.")
        image_path = _resample_nrrd(paths[0], target_shape, target_units)
        resampled = True

    # Load the (potentially resampled) data
    data, header = nrrd.read(image_path)

    if resampled:
        # Clean up the final temporary file after reading
        os.remove(image_path)

    # from https://github.com/SainsburyWellcomeCentre/amap-python
    data = np.transpose(data, (2, 1, 0))

    # optional kwargs for the corresponding viewer.add_* method
    add_kwargs = {
        "name": "query_image",
        "axis_labels": ("x", "y", "z"),
        "scale": (0.38, 0.38, 0.38),
        "units": ("micron", "micron", "micron"),
        "metadata": {
            "path": path,
        },
    }

    layer_type = "image"  # optional, default is "image"
    return [(data, add_kwargs, layer_type)]
