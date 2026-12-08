"""Read acquisition-specific Gen5 calibration from TIFF headers, without pixels."""
from pathlib import Path
import math
import xml.etree.ElementTree as ET
import tifffile

def read_cytation_calibration(path):
    path = Path(path)
    if path.suffix.lower() not in ('.tif', '.tiff'):
        return None
    with tifffile.TiffFile(path) as tif:
        page = tif.pages[0]
        description = page.description or ''
        if '<BTIImageMetaData' not in description:
            return None
        if len(description) > 1024 * 1024:
            raise ValueError('Unexpectedly large Gen5 metadata')
        try:
            root = ET.fromstring(description)
        except ET.ParseError as exc:
            raise ValueError(f'{path.name}: Invalid Gen5 metadata XML') from exc
        def number(name):
            text = root.findtext('.//' + name)
            return float(text) if text else None
        width, height = number('PixelWidth'), number('PixelHeight')
        physical_width, physical_height = number('ImageWidthMicrons'), number('ImageHeightMicrons')
        if any(v is None or not math.isfinite(v) or v <= 0
               for v in (width, height, physical_width, physical_height)):
            raise ValueError(f'{path.name}: Missing or invalid Gen5 image dimensions')
        if (height, width) != page.shape[-2:]:
            raise ValueError(f'{path.name}: Gen5 calibration dimensions do not match TIFF pixels')
        x, y = physical_width / width, physical_height / height
        if not all(math.isfinite(v) and v > 0 for v in (x, y)):
            raise ValueError('Invalid Gen5 pixel calibration')
        if abs(x-y) / max(x,y) > .01:
            raise ValueError('Anisotropic Gen5 pixels require separate x/y handling')
        ceiling = number('SaturationLevel')
        if ceiling is not None and (not math.isfinite(ceiling) or ceiling <= 0):
            raise ValueError('Invalid Gen5 detector ceiling')
        return dict(micron_per_pixel=(x+y)/2, x_um_per_pixel=x, y_um_per_pixel=y,
                    source='Gen5 TIFF ImageWidthMicrons/PixelWidth and ImageHeightMicrons/PixelHeight',
                    objective_magnification=number('ObjectiveSize'),
                    binning=root.findtext('.//Binning'), saturation_level=ceiling,
                    camera=root.findtext('.//Camera/Model'))

def folder_cytation_calibration(directory):
    entries = []
    for path in sorted(Path(directory).glob('*')):
        if path.is_file():
            record = read_cytation_calibration(path)
            if record is not None: entries.append(record)
    if not entries:
        return None
    first = entries[0]
    if any(abs(item['micron_per_pixel']/first['micron_per_pixel']-1) > .001
           or item['saturation_level'] != first['saturation_level'] for item in entries):
        raise ValueError('Mixed Gen5 pixel calibrations or detector ceilings; split acquisitions before measurement')
    return dict(first, files_checked=len(entries))
