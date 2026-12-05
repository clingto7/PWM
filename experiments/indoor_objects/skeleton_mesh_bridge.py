"""In-memory RGB plus selected-mask crop shared with the skeleton mesh stage."""
import importlib.util
import math
from pathlib import Path

import numpy as np
from PIL import Image


def _subject_mesh_module():
    source=Path(__file__).resolve().parents[1]/'skeleton'/'subject_mesh.py'
    spec=importlib.util.spec_from_file_location('pwm_subject_mesh',source)
    module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def prepare_rgba(image, mask):
    """Build the subject_mesh.py crop from paths and an in-memory binary mask."""
    rgb=Image.open(image).convert('RGB')
    alpha=Image.fromarray(np.asarray(mask,dtype=np.uint8)*255)
    if alpha.size!=rgb.size:
        raise ValueError('selected mask must match original image')
    alpha,cleanup=_subject_mesh_module().isolate_selected_mask(alpha)
    bbox=alpha.getbbox()
    if bbox is None:
        raise ValueError('selected subject mask is empty')
    left,top,right,bottom=bbox
    side=max(1,math.ceil(max(right-left,bottom-top)*1.15))
    cx,cy=(left+right)/2,(top+bottom)/2
    x0,y0=math.floor(cx-side/2),math.floor(cy-side/2)
    crop=(x0,y0,x0+side,y0+side)
    rgb_crop=Image.new('RGB',(side,side)); alpha_crop=Image.new('L',(side,side))
    rgb_crop.paste(rgb.crop(crop),(0,0)); alpha_crop.paste(alpha.crop(crop),(0,0))
    rgba=rgb_crop.convert('RGBA'); rgba.putalpha(alpha_crop)
    metadata={'selected_mask_bbox_xyxy':list(bbox),'crop_xyxy':list(crop),
              'mask_cleanup':cleanup,'padding_fraction':.15,
              'source_image_size_xy':list(rgb.size)}
    return rgba,metadata


def prepare_input(image, mask, output):
    """Compatibility wrapper that writes only the requested output artifact."""
    rgba,metadata=prepare_rgba(image,mask)
    rgba.save(output)
    return metadata
