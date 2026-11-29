"""Launch EdenLive with the observed A800 torchvision NMS import workaround.

All inference arguments are forwarded to the pinned vendor CLI. The schema is
registered only when this host's torchvision binary lacks its NMS operator.
"""

import sys


def main():
    import torch
    try:
        import torchvision
    except RuntimeError as exc:
        if 'operator torchvision::nms does not exist' not in str(exc):
            raise
        for name in list(sys.modules):
            if name == 'torchvision' or name.startswith('torchvision.'):
                del sys.modules[name]
        # Keep the Library alive through the vendor import and inference run.
        nms_schema = torch.library.Library('torchvision', 'FRAGMENT')
        nms_schema.define('nms(Tensor dets, Tensor scores, float iou_threshold) -> Tensor')
        import torchvision
    from edenlive.scripts.infer import main as vendor_main
    vendor_main()


if __name__ == '__main__':
    main()
