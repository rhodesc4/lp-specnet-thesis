"""Fixed eight-fit KTH-TIPS2-b specimen transfer protocol."""
from collections import Counter
from pathlib import Path
import re
from PIL import Image
from lpspecnet import matched as m
from lpspecnet.data.kth import discover_dataset

MATERIALS = sorted(['aluminium_foil', 'brown_bread', 'corduroy', 'cork', 'cotton',
                    'cracker', 'lettuce_leaf', 'linen', 'white_bread', 'wood', 'wool'])


def validate_protocol(config, smoke):
    expected = dict(dataset='kth_tips2b', representations=['spatial_linearpolar', 'spatial_logpolar'],
                    seeds=[42], folds=list('abcd'), image_size=200, epochs=150, batch_size=32,
                    learning_rate=.0003, weight_decay=.0001, rotation_degrees=list(range(0,181,15)),
                    translations=[[0,0]], exact_roll_bins=[0])
    if smoke:
        for key in ('image_size', 'epochs', 'batch_size', 'rotation_degrees'):
            expected[key] = config[key]
    if config != expected:
        raise ValueError('KTH is a fixed eight-fit protocol; settings differ from the registered design.')


def inspect_data(data_root, smoke=False):
    root = Path(data_root).resolve()
    names, index = discover_dataset(root)
    if not names or (not smoke and names != MATERIALS):
        raise ValueError('Expected the KTH-TIPS2-b root containing the 11 material directories (not a cache or enclosing folder).')
    records, ids, hashes = [], set(), {}
    for label, name in enumerate(names):
        for specimen in 'abcd':
            paths = index.get((name, specimen), [])
            if not paths or (not smoke and len(paths) != 108):
                raise ValueError(f'Expected 108 raw images for {name}/sample_{specimen}; found {len(paths)}.')
            acquisitions = []
            for path in paths:
                resolved = path.resolve()
                if not resolved.is_relative_to(root):
                    raise ValueError(f'Image escapes dataset root: {path}')
                identity = str(resolved.relative_to(root))
                if identity in ids:
                    raise ValueError(f'Duplicate image ID: {identity}')
                ids.add(identity)
                match = re.search(r'scale_(\d+)_im_(\d+)_col\.', path.name)
                if match is None:
                    raise ValueError(f'Unknown acquisition filename: {identity}')
                scale, acquisition = map(int, match.groups())
                acquisitions.append((scale, acquisition))
                sha = m.digest(resolved.read_bytes())
                if sha in hashes and hashes[sha] != (label, specimen):
                    raise ValueError(f'Byte-identical image crosses specimens/classes: {identity}')
                hashes[sha] = (label, specimen)
                with Image.open(resolved) as image:
                    image.load()
                    if min(image.size) < 32:
                        raise ValueError(f'Unexpected image size: {identity}')
                records.append(dict(id=identity, label=label, class_name=name, specimen=specimen,
                                    acquisition_scale=scale, acquisition_index=acquisition,
                                    acquisition_angle=-1, sha256=sha))
            if len(set(acquisitions)) != len(acquisitions):
                raise ValueError(f'Duplicate acquisition in {name}/sample_{specimen}')
            if not smoke and set(acquisitions) != {(s,i) for s in range(2,11) for i in range(1,13)}:
                raise ValueError(f'Incomplete scale/pose/illumination grid: {name}/sample_{specimen}')
    return dict(classes=names, records=records, specimen_counts=dict(Counter(r['specimen'] for r in records)),
                duplicate_bytes_within_specimen=len(records)-len(hashes),
                native_angle_convention='-1: no single in-plane acquisition angle inferred from KTH filenames')
