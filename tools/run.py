from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from lpspecnet.features.spectral_stats import extract_all_features


def main():
    with Image.open("./textures_processed/grass_1.jpg") as img:
        image_np = np.array(img)

    features = extract_all_features(image_np)

    radial = features[0:32]
    bands = features[32:35]
    peaks = features[35:38]
    ang_dist = features[38:74]
    scalars = features[74:80]

    print("radial energy profile:\n", radial)
    print("band energy ratio:    ", bands)
    print("dominant peak freq:   ", peaks)
    print("angular energy dist:  \n", ang_dist)
    print("centroid:             ", scalars[0])
    print("spread:               ", scalars[1])
    print("flatness:             ", scalars[2])
    print("peak to average:      ", scalars[3])
    print("isotropy:             ", scalars[4])
    print("dominant orientation: ", scalars[5])

    print("\nfull shape:", features.shape)
    print("any nans:  ", np.isnan(features).any())


if __name__ == "__main__":
    main()
